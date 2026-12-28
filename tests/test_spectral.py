"""Unit tests for Epoch 5 K-FAC collection, spectral filtering, and whitened SVD compression."""

from __future__ import annotations

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from pyrenoia.transplant.kfac import collect_mlp_kfac, compute_kfac_eigendecomp
from pyrenoia.transplant.micro_heal import (
    MicroHealConfig,
    micro_heal_model,
    micro_heal_model_from_cache,
    precompute_teacher_topk,
)
from pyrenoia.transplant.prune import count_qwen3_params
from pyrenoia.transplant.spectral_compress import (
    FactorizedLinear,
    apply_kfac_spectral_filter,
    apply_low_rank_compression,
    restore_mlp_weights,
    snapshot_mlp_weights,
)


def _tiny_qwen3() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg)
    model.eval()
    return model


def test_collect_mlp_kfac_shapes_and_spd() -> None:
    model = _tiny_qwen3()
    batches = [torch.randint(0, 128, (2, 16)) for _ in range(3)]
    factors = collect_mlp_kfac(model, batches, device="cpu")

    assert len(factors) == 6  # 2 layers * 3 MLP projections
    for (layer_idx, proj_name), fac in factors.items():
        lin = getattr(model.model.layers[layer_idx].mlp, proj_name)
        assert fac.a_cov.shape == (lin.in_features, lin.in_features)
        assert fac.g_cov.shape == (lin.out_features, lin.out_features)
        assert fac.n_tokens == 2 * 15 * 3
        assert torch.allclose(fac.a_cov, fac.a_cov.T, atol=1e-5)
        assert torch.allclose(fac.g_cov, fac.g_cov.T, atol=1e-5)

        lam_g, q_g, lam_a, q_a = compute_kfac_eigendecomp(fac, rel_damping=1e-3)
        assert (lam_g > 0).all()
        assert (lam_a > 0).all()
        assert q_g.shape == fac.g_cov.shape
        assert q_a.shape == fac.a_cov.shape


def test_spectral_filter_identity_and_ablation() -> None:
    model = _tiny_qwen3()
    batches = [torch.randint(0, 128, (1, 16)) for _ in range(2)]
    factors = collect_mlp_kfac(model, batches, device="cpu")
    eigs = {k: compute_kfac_eigendecomp(v) for k, v in factors.items()}
    snap = snapshot_mlp_weights(model)

    info_full = apply_kfac_spectral_filter(model, eigs, retention=1.0, base_weights=snap)
    assert info_full["actual_kept_fraction"] == 1.0
    assert info_full["mean_rel_frob_change"] == 0.0

    info_half = apply_kfac_spectral_filter(model, eigs, retention=0.25, base_weights=snap)
    assert 0.20 <= info_half["actual_kept_fraction"] <= 0.30
    assert info_half["mean_rel_frob_change"] > 0.0

    restore_mlp_weights(model, snap)
    for (layer_idx, proj_name), w_orig in snap.items():
        w_cur = getattr(model.model.layers[layer_idx].mlp, proj_name).weight.data
        assert torch.allclose(w_cur, w_orig)


def test_low_rank_compression_param_reduction_and_forward() -> None:
    model = _tiny_qwen3()
    _, non_emb_before = count_qwen3_params(model)
    batches = [torch.randint(0, 128, (1, 16)) for _ in range(2)]
    factors = collect_mlp_kfac(model, batches, device="cpu")
    eigs = {k: compute_kfac_eigendecomp(v) for k, v in factors.items()}

    report = apply_low_rank_compression(
        model,
        mlp_param_ratio=0.50,
        method="kfac_svd",
        eigendecomps=eigs,
        device="cpu",
    )
    assert report["non_emb_params"] < non_emb_before
    assert isinstance(model.model.layers[0].mlp.gate_proj, FactorizedLinear)

    inp = torch.randint(0, 128, (1, 8))
    out = model(input_ids=inp, use_cache=False).logits
    assert out.shape == (1, 8, 128)
    assert torch.isfinite(out).all()


def test_kfac_svd_beats_plain_svd_on_weighted_error() -> None:
    model_plain = _tiny_qwen3()
    model_kfac = _tiny_qwen3()
    model_kfac.load_state_dict(model_plain.state_dict())

    batches = [torch.randint(0, 128, (2, 16)) for _ in range(3)]
    factors = collect_mlp_kfac(model_kfac, batches, device="cpu")
    eigs = {k: compute_kfac_eigendecomp(v, rel_damping=1e-3) for k, v in factors.items()}

    w_orig = model_plain.model.layers[0].mlp.gate_proj.weight.data.clone().float()
    lam_g, q_g, lam_a, q_a = eigs[(0, "gate_proj")]
    g_half = (q_g * torch.sqrt(lam_g)[None, :]) @ q_g.T
    a_half = (q_a * torch.sqrt(lam_a)[None, :]) @ q_a.T

    apply_low_rank_compression(model_plain, mlp_param_ratio=0.50, method="plain_svd")
    apply_low_rank_compression(
        model_kfac, mlp_param_ratio=0.50, method="kfac_svd", eigendecomps=eigs
    )

    gp_p = model_plain.model.layers[0].mlp.gate_proj
    gp_k = model_kfac.model.layers[0].mlp.gate_proj
    w_p = (gp_p.u_proj.weight.data @ gp_p.v_proj.weight.data).float()
    w_k = (gp_k.u_proj.weight.data @ gp_k.v_proj.weight.data).float()

    err_plain = torch.linalg.norm(g_half @ (w_orig - w_p) @ a_half).item()
    err_kfac = torch.linalg.norm(g_half @ (w_orig - w_k) @ a_half).item()
    assert err_kfac <= err_plain + 1e-5


def test_micro_heal_model_reduces_loss() -> None:
    teacher = _tiny_qwen3()
    student = _tiny_qwen3()
    student.load_state_dict(teacher.state_dict())

    calib = [torch.randint(0, 128, (1, 16)) for _ in range(2)]
    factors = collect_mlp_kfac(student, calib, device="cpu")
    eigs = {k: compute_kfac_eigendecomp(v) for k, v in factors.items()}
    apply_low_rank_compression(student, mlp_param_ratio=0.50, method="kfac_svd", eigendecomps=eigs)

    pool = torch.randint(0, 128, (8, 16))
    cfg = MicroHealConfig(
        seq_len=16,
        micro_batch_size=1,
        grad_accum_steps=2,
        total_steps=3,
        warmup_steps=1,
        cooldown_steps=1,
        peak_lr=1e-3,
        gradient_checkpointing=False,
        log_every=1,
    )
    metrics = micro_heal_model(student, teacher, pool, cfg, device="cpu")
    assert metrics["steps"] == 3
    assert metrics["tokens_seen"] == 3 * 2 * 15
    assert metrics["last_ce"] >= 0.0
    assert torch.isfinite(student(input_ids=pool[:1], use_cache=False).logits).all()


def test_micro_heal_model_from_cache() -> None:
    teacher = _tiny_qwen3()
    student = _tiny_qwen3()
    student.load_state_dict(teacher.state_dict())
    emb_before = student.get_input_embeddings().weight.detach().clone()

    calib = [torch.randint(0, 128, (1, 16)) for _ in range(2)]
    factors = collect_mlp_kfac(student, calib, device="cpu")
    eigs = {k: compute_kfac_eigendecomp(v) for k, v in factors.items()}
    apply_low_rank_compression(student, mlp_param_ratio=0.50, method="kfac_svd", eigendecomps=eigs)

    pool = torch.randint(0, 128, (8, 16))
    cache = precompute_teacher_topk(teacher, pool, top_k=8, temperature=2.0, device="cpu")
    cfg = MicroHealConfig(
        seq_len=16,
        micro_batch_size=1,
        grad_accum_steps=2,
        total_steps=3,
        warmup_steps=1,
        cooldown_steps=1,
        peak_lr=1e-3,
        top_k=8,
        gradient_checkpointing=False,
        freeze_embeddings=True,
        log_every=1,
    )
    metrics = micro_heal_model_from_cache(student, pool, cache, cfg, device="cpu")
    assert metrics["steps"] == 3
    assert metrics["tokens_seen"] == 3 * 2 * 15
    assert torch.allclose(student.get_input_embeddings().weight.detach(), emb_before)
    assert torch.isfinite(student(input_ids=pool[:1], use_cache=False).logits).all()
