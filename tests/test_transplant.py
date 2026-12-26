"""CPU unit tests for Epoch 4 Qwen3 weight-space pruning and Gate 1 metrics."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from pyrenoia.transplant import (
    compute_layer_and_mlp_importance,
    count_qwen3_params,
    exact_match,
    prune_qwen3_model,
    token_f1,
)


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
