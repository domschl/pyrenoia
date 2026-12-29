"""Unit tests for Epoch 6 IQ4_NL Engram dequantizer, hashing, bridge, and KV-cache wrapper."""

from __future__ import annotations

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from pyrenoia.transplant.engram import (
    _KVALUES_IQ4NL,
    EngramBridge,
    EngramGraftedQwen3,
    InMemoryEngramTable,
    compute_engram_ngram_hashes,
    dequantize_iq4_nl_rows,
    dequantize_q5_0_rows,
)


def _tiny_qwen3() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg)
    model.eval()
    return model


def test_iq4_nl_dequantization_exact() -> None:
    scale = np.array([0.5], dtype=np.float16)
    raw = np.zeros((1, 18), dtype=np.uint8)
    raw[0, :2] = scale.view(np.uint8)
    # Byte j packs lo=j (elem j) and hi=(15-j) (elem j+16)
    for j in range(16):
        raw[0, 2 + j] = j | ((15 - j) << 4)

    out = dequantize_iq4_nl_rows(raw)
    assert out.shape == (1, 32)
    expected_lo = _KVALUES_IQ4NL[np.arange(16)] * 0.5
    expected_hi = _KVALUES_IQ4NL[15 - np.arange(16)] * 0.5
    assert np.allclose(out[0, :16], expected_lo, atol=1e-5)
    assert np.allclose(out[0, 16:], expected_hi, atol=1e-5)


def test_q5_0_dequantization_exact() -> None:
    scale = np.array([0.25], dtype=np.float16)
    qh = np.array([0xAAAA5555], dtype=np.uint32)
    raw = np.zeros((1, 22), dtype=np.uint8)
    raw[0, :2] = scale.view(np.uint8)
    raw[0, 2:6] = qh.view(np.uint8)
    for j in range(16):
        raw[0, 6 + j] = j | ((15 - j) << 4)

    out = dequantize_q5_0_rows(raw)
    assert out.shape == (1, 32)
    js = np.arange(16, dtype=np.uint32)
    lo_expected = (((js) | (((qh[0] >> js) & 1) << 4)).astype(np.int32) - 16) * 0.25
    hi_expected = (((15 - js) | (((qh[0] >> (js + 16)) & 1) << 4)).astype(np.int32) - 16) * 0.25
    assert np.allclose(out[0, :16], lo_expected, atol=1e-5)
    assert np.allclose(out[0, 16:], hi_expected, atol=1e-5)


def test_engram_hash_eos_reset_and_ranges() -> None:
    mults = np.array([23703573157769, 20109073645365, 8052911324071], dtype=np.uint64)
    offsets = np.array([0, 100, 200, 300], dtype=np.int64)
    vsizes = np.array([100, 100, 100, 100], dtype=np.uint64)
    eos = 99

    # Two sequences differing before EOS should produce identical hashes right after EOS
    toks_a = np.array([[10, 20, eos, 5, 6]], dtype=np.int64)
    toks_b = np.array([[77, 88, eos, 5, 6]], dtype=np.int64)
    idx_a, prev_a = compute_engram_ngram_hashes(
        toks_a,
        ngram_size=3,
        heads_per_ngram=2,
        layer_multipliers=mults,
        head_offsets=offsets,
        head_vocab_sizes=vsizes,
        eos_token_id=eos,
    )
    idx_b, _ = compute_engram_ngram_hashes(
        toks_b,
        ngram_size=3,
        heads_per_ngram=2,
        layer_multipliers=mults,
        head_offsets=offsets,
        head_vocab_sizes=vsizes,
        eos_token_id=eos,
    )
    assert idx_a.shape == (1, 5, 4)
    assert prev_a.shape == (1, 2)
    assert np.array_equal(idx_a[:, 3:, :], idx_b[:, 3:, :])
    for h in range(4):
        assert (idx_a[:, :, h] >= offsets[h]).all()
        assert (idx_a[:, :, h] < offsets[h] + int(vsizes[h])).all()


def test_engram_bridge_zero_init_identity_and_grad() -> None:
    torch.manual_seed(0)
    bridge = EngramBridge(engram_dim=32, hidden_size=16, conv_kernel=4)
    h = torch.randn(2, 6, 16, requires_grad=True)
    e = torch.randn(2, 6, 32)

    out, state = bridge(h, e)
    assert torch.allclose(out, h, atol=1e-7)
    assert state.shape == (2, 16, 3)

    # Set non-zero gamma and verify gradients flow into gamma, w_k, w_v, conv1d
    with torch.no_grad():
        bridge.gamma.fill_(0.1)
    out2, _ = bridge(h, e)
    loss = out2.pow(2).mean()
    loss.backward()
    assert bridge.gamma.grad is not None and bridge.gamma.grad.abs().sum() > 0
    assert bridge.w_v.weight.grad is not None and bridge.w_v.weight.grad.abs().sum() > 0
    assert bridge.w_k.weight.grad is not None and bridge.w_k.weight.grad.abs().sum() > 0
    assert bridge.conv1d.weight.grad is not None and bridge.conv1d.weight.grad.abs().sum() > 0


def test_engram_grafted_qwen3_cached_decode_matches_full_forward() -> None:
    model = _tiny_qwen3()
    table = InMemoryEngramTable(ngram_size=3, heads_per_ngram=2, head_dim=8, head_vocab_size=64)
    bridge = EngramBridge(engram_dim=table.engram_dim, hidden_size=32, conv_kernel=4)
    with torch.no_grad():
        bridge.gamma.fill_(0.25)

    grafted = EngramGraftedQwen3(model, table, bridge, insert_layer=1)
    inp = torch.randint(1, 128, (1, 7))

    with torch.no_grad():
        full_logits = grafted(input_ids=inp, use_cache=False).logits

        # Prefill first 4 tokens, then decode 1-by-1 for last 3 tokens with KV cache
        prefill_out = grafted(input_ids=inp[:, :4], use_cache=True)
        past = prefill_out.past_key_values
        step_logits = [prefill_out.logits]
        for t in range(4, 7):
            step_out = grafted(input_ids=inp[:, t : t + 1], past_key_values=past, use_cache=True)
            past = step_out.past_key_values
            step_logits.append(step_out.logits)
        cached_logits = torch.cat(step_logits, dim=1)

    grafted.remove_hooks()
    assert torch.allclose(full_logits, cached_logits, atol=1e-4, rtol=1e-4)


def test_load_any_model_engram_core_dir(tmp_path) -> None:
    import json

    from pyrenoia.harness.runner import load_any_model
    from pyrenoia.transplant.spectral_compress import apply_low_rank_compression

    model = _tiny_qwen3()
    apply_low_rank_compression(model, mlp_param_ratio=0.50, method="plain_svd", device="cpu")
    table = InMemoryEngramTable(ngram_size=3, heads_per_ngram=2, head_dim=8, head_vocab_size=64)
    bridge = EngramBridge(engram_dim=table.engram_dim, hidden_size=32, conv_kernel=4)

    ckpt_dir = tmp_path / "engram_core_test"
    ckpt_dir.mkdir()
    model.config.save_pretrained(ckpt_dir)
    torch.save(model.state_dict(), ckpt_dir / "core_state_dict.pt")
    torch.save(bridge.state_dict(), ckpt_dir / "bridge_state_dict.pt")
    (ckpt_dir / "engram_core.json").write_text(
        json.dumps(
            {
                "base_model": "Qwen/Qwen3-0.6B",
                "mlp_param_ratio": 0.50,
                "insert_layer": 1,
                "in_memory_test": True,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "head_dim": 8,
                "head_vocab_size": 64,
            }
        ),
        encoding="utf-8",
    )

    adapter, _tok, meta = load_any_model(ckpt_dir, device=torch.device("cpu"))
    assert meta["backend"] == "engram_core"
    with torch.no_grad():
        logits = adapter.model(input_ids=torch.randint(1, 128, (1, 4)), use_cache=False).logits
    assert logits.shape == (1, 4, 128)
    assert torch.isfinite(logits).all()
    adapter._engram_grafted.remove_hooks()
