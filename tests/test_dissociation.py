"""Unit tests for Epoch 8 contrastive circuit dissociation and asymmetric compression."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from pyrenoia.harness.runner import load_any_model
from pyrenoia.transplant.dissociation import (
    apply_circuit_dial,
    build_asymmetric_mlp_ratios,
    collect_circuit_importance,
    rank_contrastive_circuits,
    restore_dial_weights,
    snapshot_dial_weights,
)
from pyrenoia.transplant.engram import EngramBridge, InMemoryEngramTable
from pyrenoia.transplant.spectral_compress import FactorizedLinear, apply_low_rank_compression


def _make_tiny_qwen3(num_layers: int = 6) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg)
    model.eval()
    return model


def test_collect_circuit_importance_shapes_and_nonzero() -> None:
    model = _make_tiny_qwen3(num_layers=6)
    batches_a = [torch.randint(0, 256, (1, 16)) for _ in range(3)]
    imp = collect_circuit_importance(model, batches_a, device="cpu")

    assert imp.n_tokens == 3 * 15
    assert len(imp.mlp_neuron_imp) == 6
    assert len(imp.attn_head_imp) == 6
    for l in range(6):
        m = imp.mlp_neuron_imp[l]
        h = imp.attn_head_imp[l]
        assert m.shape == (128,)
        assert h.shape == (4,)
        assert torch.isfinite(m).all()
        assert torch.isfinite(h).all()
        assert float(m.sum().item()) > 0.0
        assert float(h.sum().item()) > 0.0


def test_rank_contrastive_circuits_disjoint_and_protected() -> None:
    model = _make_tiny_qwen3(num_layers=6)
    torch.manual_seed(1)
    batches_mem = [torch.randint(0, 128, (1, 16)) for _ in range(3)]
    batches_reas = [torch.randint(128, 256, (1, 16)) for _ in range(3)]

    mem_imp = collect_circuit_importance(model, batches_mem, device="cpu")
    reas_imp = collect_circuit_importance(model, batches_reas, device="cpu")
    sel = rank_contrastive_circuits(
        mem_imp,
        reas_imp,
        pct_mem_mlp=0.10,
        pct_mem_heads=0.10,
        pct_reas_mlp=0.10,
        pct_reas_heads=0.10,
        lambda_prot=1.0,
    )

    assert sel["protected_layers"] == [0, 1, 5]
    assert sel["overlap_stats"]["overlap_count"] == 0
    for l, _ in sel["mem_mlp"] + sel["reas_mlp"] + sel["mem_heads"] + sel["reas_heads"]:
        assert l not in {0, 1, 5}

    q_mem = sel["quartiles"]["mem_mlp"]
    assert abs(sum(q_mem.values()) - 100.0) < 0.1 or sum(q_mem.values()) == 0.0


def test_apply_circuit_dial_and_restore() -> None:
    model = _make_tiny_qwen3(num_layers=6)
    snap = snapshot_dial_weights(model)
    selection = {
        "mem_mlp": [(2, 3), (3, 7)],
        "mem_heads": [(2, 1)],
        "reas_mlp": [(3, 4)],
        "reas_heads": [(3, 2)],
    }
    orig_mem_col = model.model.layers[2].mlp.down_proj.weight.data[:, 3].clone()
    orig_reas_col = model.model.layers[3].mlp.down_proj.weight.data[:, 4].clone()
    orig_reas_head = model.model.layers[3].self_attn.o_proj.weight.data[:, 32:48].clone()

    info = apply_circuit_dial(
        model, selection, mem_scale=1.0, reas_scale=-0.25, base_snapshot=snap
    )
    assert info["mem_multiplier"] == 0.0
    assert info["reas_multiplier"] == 1.25
    assert torch.all(model.model.layers[2].mlp.down_proj.weight.data[:, 3] == 0.0)
    assert torch.all(model.model.layers[2].self_attn.o_proj.weight.data[:, 16:32] == 0.0)
    assert torch.allclose(
        model.model.layers[3].mlp.down_proj.weight.data[:, 4], orig_reas_col * 1.25, atol=1e-6
    )
    assert torch.allclose(
        model.model.layers[3].self_attn.o_proj.weight.data[:, 32:48],
        orig_reas_head * 1.25,
        atol=1e-6,
    )

    restore_dial_weights(model, snap)
    assert torch.equal(model.model.layers[2].mlp.down_proj.weight.data[:, 3], orig_mem_col)
    assert torch.equal(model.model.layers[3].mlp.down_proj.weight.data[:, 4], orig_reas_col)


def test_build_asymmetric_mlp_ratios() -> None:
    r28 = build_asymmetric_mlp_ratios(28, mode="bookend_strip")
    assert len(r28) == 28
    assert r28[0] == 1.00 and r28[1] == 1.00
    assert r28[2] == 0.30 and r28[6] == 0.30
    assert r28[7] == 0.65 and r28[20] == 0.65
    assert r28[21] == 0.20 and r28[26] == 0.20
    assert r28[27] == 0.50
    mean28 = sum(r28) / len(r28)
    assert 0.50 <= mean28 <= 0.52

    anatomy = [
        {
            "layer": l,
            "n_selected_mem_mlp": 100 if l in (2, 22, 23, 24) else 5,
            "n_selected_mem_heads": 0,
            "n_selected_reas_mlp": 100 if 10 <= l <= 18 else 5,
            "n_selected_reas_heads": 2 if 10 <= l <= 18 else 0,
        }
        for l in range(28)
    ]
    rg = build_asymmetric_mlp_ratios(28, mode="anatomy_guided", anatomy=anatomy, target_mean=0.50)
    assert len(rg) == 28
    assert rg[0] == 1.00 and rg[1] == 1.00 and rg[27] == 0.50
    assert rg[14] > rg[23]
    assert abs((sum(rg) / len(rg)) - 0.50) < 0.02


def test_per_layer_compression_and_manifest_roundtrip(tmp_path: Path) -> None:
    model = _make_tiny_qwen3(num_layers=6)
    ratios = [1.0, 1.0, 0.30, 0.65, 0.25, 0.50]
    info = apply_low_rank_compression(
        model,
        mlp_param_ratio=0.50,
        per_layer_ratios=ratios,
        method="plain_svd",
        device="cpu",
    )
    assert info["per_layer_ratios"] == ratios
    assert isinstance(model.model.layers[0].mlp.gate_proj, nn.Linear)
    assert isinstance(model.model.layers[1].mlp.down_proj, nn.Linear)
    assert isinstance(model.model.layers[2].mlp.gate_proj, FactorizedLinear)
    assert isinstance(model.model.layers[3].mlp.up_proj, FactorizedLinear)
    assert isinstance(model.model.layers[4].mlp.down_proj, FactorizedLinear)
    assert isinstance(model.model.layers[5].mlp.gate_proj, FactorizedLinear)

    # Round-trip through engram_core.json + load_any_model
    ckpt_dir = tmp_path / "engram_asym"
    ckpt_dir.mkdir()
    model.config.save_pretrained(ckpt_dir)
    torch.save(model.state_dict(), ckpt_dir / "core_state_dict.pt")

    table = InMemoryEngramTable(
        ngram_size=3, heads_per_ngram=2, head_dim=8, head_vocab_size=64
    )
    bridge = EngramBridge(engram_dim=table.engram_dim, hidden_size=64, conv_kernel=4)
    torch.save(bridge.state_dict(), ckpt_dir / "bridge_state_dict.pt")

    manifest = {
        "base_model": "Qwen/Qwen3-0.6B",
        "mlp_param_ratio": 0.50,
        "per_layer_mlp_ratios": ratios,
        "insert_layer": 1,
        "conv_kernel": 4,
        "in_memory_test": True,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "head_dim": 8,
        "head_vocab_size": 64,
    }
    (ckpt_dir / "engram_core.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Copy tokenizer from a dummy local file? Skip if offline — test loading directly
    # using Qwen3Config + state_dict when tokenizer isn't cached, or test load_any_model
    # if Qwen/Qwen3-0.6B tokenizer is available locally.
    try:
        adapter, _, meta = load_any_model(ckpt_dir, device=torch.device("cpu"))
        assert isinstance(adapter.model.model.layers[0].mlp.gate_proj, nn.Linear)
        assert isinstance(adapter.model.model.layers[2].mlp.gate_proj, FactorizedLinear)
        assert meta["backend"] == "engram_core"
    except OSError:
        # Offline fallback: confirm manifest JSON structure matches runner expectations
        loaded = json.loads((ckpt_dir / "engram_core.json").read_text(encoding="utf-8"))
        assert loaded["per_layer_mlp_ratios"] == ratios
