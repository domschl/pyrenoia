"""CPU unit tests for Epoch 4 Qwen3 weight-space pruning and Gate 1 metrics."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from pyrenoia.transplant import (
    compute_layer_and_mlp_importance,
    compute_pca_and_width_importance,
    count_qwen3_params,
    exact_match,
    prune_qwen3_model,
    prune_qwen3_width_pca,
    token_f1,
)
from pyrenoia.transplant.heal import _compute_heal_loss_from_topk


def _tiny_qwen3() -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    return Qwen3ForCausalLM(cfg)


def test_importance_and_prune_roundtrip(tmp_path: Path) -> None:
    model = _tiny_qwen3()
    orig_total, orig_non_emb = count_qwen3_params(model)
    calib = [torch.randint(0, 128, (2, 16)) for _ in range(3)]

    layer_scores, mlp_scores = compute_layer_and_mlp_importance(model, calib, device="cpu")
    assert len(layer_scores) == 4
    assert len(mlp_scores) == 4
    assert all(len(s) == 64 for s in mlp_scores)

    pruned, report = prune_qwen3_model(
        model,
        target_layers=2,
        target_intermediate=32,
        layer_scores=layer_scores,
        mlp_scores=mlp_scores,
        keep_first_last=True,
    )
    assert report["kept_layers"] == [0, 3]
    assert report["new_non_emb_params"] < orig_non_emb
    assert report["new_total_params"] < orig_total
    assert pruned.config.num_hidden_layers == 2
    assert pruned.config.intermediate_size == 32
    assert [layer.self_attn.layer_idx for layer in pruned.model.layers] == [0, 1]

    # Forward pass sanity
    x = torch.randint(0, 128, (2, 12))
    logits = pruned(input_ids=x, use_cache=False).logits
    assert logits.shape == (2, 12, 128)

    # save_pretrained / from_pretrained round-trip
    save_dir = tmp_path / "pruned"
    pruned.save_pretrained(save_dir)
    reloaded = Qwen3ForCausalLM.from_pretrained(save_dir)
    assert reloaded.config.num_hidden_layers == 2
    assert reloaded.config.intermediate_size == 32
    with torch.no_grad():
        logits2 = reloaded(input_ids=x, use_cache=False).logits
    assert torch.allclose(logits, logits2, atol=1e-5)


def test_token_f1_and_exact_match() -> None:
    assert exact_match("The quick brown fox.", "quick brown fox") == 1.0
    assert exact_match("cat", "dog") == 0.0
    assert token_f1("the red apple", "red apple pie") > 0.7
    assert token_f1("", "") == 1.0
    assert token_f1("abc", "") == 0.0


def test_width_pca_prune_and_gram_loss(tmp_path: Path) -> None:
    # 1. Exact invariance check when target dims == original dims
    model_eq = _tiny_qwen3()
    calib = [torch.randint(0, 128, (2, 16)) for _ in range(3)]
    x = torch.randint(0, 128, (2, 12))
    with torch.no_grad():
        ref_logits = model_eq(input_ids=x, use_cache=False).logits.clone()

    pca_eq, kv_eq, mlp_eq = compute_pca_and_width_importance(model_eq, calib, device="cpu")
    assert pca_eq.shape == (32, 32)
    assert len(kv_eq) == 4 and all(len(s) == 2 for s in kv_eq)
    assert len(mlp_eq) == 4 and all(len(s) == 64 for s in mlp_eq)

    model_rot, rep_eq = prune_qwen3_width_pca(
        model_eq,
        target_hidden=32,
        target_intermediate=64,
        target_q_heads=4,
        target_kv_heads=2,
        pca_basis=pca_eq,
        kv_group_scores=kv_eq,
        mlp_scores=mlp_eq,
    )
    assert rep_eq["mode"] == "width_pca"
    with torch.no_grad():
        rot_logits = model_rot(input_ids=x, use_cache=False).logits
    assert torch.allclose(ref_logits, rot_logits, atol=1e-4)

    # 2. Actual width reduction 32->16, 64->32, 4H/2KVH->2H/1KVH + round-trip
    model = _tiny_qwen3()
    orig_total, orig_non_emb = count_qwen3_params(model)
    pca_basis, kv_scores, mlp_scores = compute_pca_and_width_importance(model, calib, device="cpu")
    pruned, report = prune_qwen3_width_pca(
        model,
        target_hidden=16,
        target_intermediate=32,
        target_q_heads=2,
        target_kv_heads=1,
        pca_basis=pca_basis,
        kv_group_scores=kv_scores,
        mlp_scores=mlp_scores,
    )
    assert report["new_non_emb_params"] < orig_non_emb
    assert report["new_total_params"] < orig_total
    assert pruned.config.hidden_size == 16
    assert pruned.config.intermediate_size == 32
    assert pruned.config.num_attention_heads == 2
    assert pruned.config.num_key_value_heads == 1

    with torch.no_grad():
        out = pruned(input_ids=x, output_hidden_states=True, use_cache=False)
    assert out.logits.shape == (2, 12, 128)
    assert out.hidden_states[-1].shape == (2, 12, 16)

    save_dir = tmp_path / "pruned_pca"
    pruned.save_pretrained(save_dir)
    reloaded = Qwen3ForCausalLM.from_pretrained(save_dir)
    assert reloaded.config.hidden_size == 16
    assert reloaded.config.num_attention_heads == 2
    with torch.no_grad():
        logits2 = reloaded(input_ids=x, use_cache=False).logits
    assert torch.allclose(out.logits, logits2, atol=1e-5)

    # 3. Gram-matrix loss with mismatched student (d=16) vs teacher (d=32) hidden dims
    t_probs = torch.softmax(torch.randn(2, 12, 8), dim=-1)
    t_idx = torch.randint(0, 128, (2, 12, 8))
    t_hid = torch.randn(2, 12, 32)
    targets = torch.randint(0, 128, (2, 12))
    total_loss, ce_v, kl_v, hid_v = _compute_heal_loss_from_topk(
        out.logits,
        out.hidden_states[-1],
        t_probs,
        t_idx,
        t_hid,
        targets,
        alpha_kl=0.5,
        lambda_hid=0.2,
        temperature=2.0,
        hid_loss_mode="gram",
    )
    assert torch.isfinite(total_loss)
    assert ce_v >= 0.0 and kl_v >= 0.0 and hid_v >= 0.0


def test_is_echo_does_not_penalize_short_extracted_answers() -> None:
    from pyrenoia.transplant.eval_english import _is_echo

    prompt = (
        "Because the valve froze overnight, the water pressure fell to zero in the main pipe. "
        "What happened as a result?"
    )
    assert _is_echo("The water pressure fell to zero", prompt) is False
    assert (
        _is_echo(
            "Because the valve froze overnight, the water pressure fell to zero in the main pipe",
            prompt,
        )
        is True
    )
