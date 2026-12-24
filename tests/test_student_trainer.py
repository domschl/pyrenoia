"""Unit tests for Epoch 3 Stage 1.1 student model, WSD trainer, shard loader, and distillation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from pyrenoia.harness import LocalRetrieverSource, SourceRegistry, run_harness_rollout
from pyrenoia.model import StudentConfig, StudentModelAdapter, StudentTransformer
from pyrenoia.tools import Document, InMemoryBM25Retriever, ToolExecutor
from pyrenoia.train import (
    DistillConfig,
    MixedDomainBatcher,
    OnlineLogitDistiller,
    PackedShardDataset,
    TrainConfig,
    WSDConfig,
    train_student,
    wsd_lr_multiplier,
)


def _write_dummy_shard(path: Path, n_tokens: int, vocab_size: int, seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    dtype = np.uint16 if vocab_size <= 65535 else np.uint32
    data = rng.integers(0, vocab_size, size=n_tokens, dtype=dtype)
    data.tofile(path)


class _DummyTeacher(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 16)
        self.head = nn.Linear(16, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        return self.head(self.emb(input_ids))


class _TinyTokenizer:
    eos_token_id = 1

    def encode(self, text: str) -> list[int]:
        return [min(15, (ord(c) % 14) + 2) for c in text] or [2]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "ok"


def test_student_param_counts_standard_and_factorized() -> None:
    std_cfg = StudentConfig(vocab_size=16384, d_model=512, n_layers=16, n_heads=8, n_kv_heads=4, d_ff=1536)
    std_model = StudentTransformer(std_cfg)
    non_emb = std_model.num_parameters(non_embedding=True)
    assert 49_000_000 <= non_emb <= 52_000_000, f"Unexpected non-emb params: {non_emb}"
    assert std_model.num_parameters(non_embedding=False) > non_emb

    fac_cfg = StudentConfig(
        vocab_size=151936,
        d_model=512,
        n_layers=16,
        n_heads=8,
        n_kv_heads=4,
        d_ff=1536,
        d_emb=128,
    )
    fac_model = StudentTransformer(fac_cfg)
    fac_non_emb = fac_model.num_parameters(non_embedding=True)
    fac_total = fac_model.num_parameters(non_embedding=False)
    assert 49_000_000 <= fac_non_emb <= 52_000_000
    # Factorized Qwen-scale embeddings must stay ~19.6M (far below 151936 * 512 = 77.8M)
    assert fac_total < fac_non_emb + 21_000_000


def test_student_forward_backward_standard_and_factorized() -> None:
    for d_emb in (None, 8):
        cfg = StudentConfig(
            vocab_size=64,
            d_model=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            max_seq_len=32,
            d_emb=d_emb,
        )
        model = StudentTransformer(cfg)
        x = torch.randint(0, 64, (2, 16))
        logits, loss = model(x, labels=x)
        assert logits is not None and logits.shape == (2, 16, 64)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        assert model.tok_emb.weight.grad is not None


def test_student_adapter_integrates_with_harness() -> None:
    cfg = StudentConfig(vocab_size=32, d_model=16, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=32, max_seq_len=64)
    model = StudentTransformer(cfg)
    adapter = StudentModelAdapter(model, _TinyTokenizer(), device=torch.device("cpu"))
    reg = SourceRegistry([LocalRetrieverSource(InMemoryBM25Retriever([Document("d1", "T", "Body")]))])
    trace = run_harness_rollout(
        adapter,
        adapter.tokenizer,
        "Hello?",
        ToolExecutor(reg),
        torch.device("cpu"),
        max_tool_turns=1,
        max_new_tokens_per_turn=4,
    )
    assert trace.final_answer


@pytest.mark.parametrize("vocab_size", [1024, 151936])
def test_packed_shard_dataset_and_mixed_batcher(tmp_path: Path, vocab_size: int) -> None:
    _write_dummy_shard(tmp_path / "dom_a" / "train_0000.bin", 200, vocab_size, seed=1)
    _write_dummy_shard(tmp_path / "dom_b" / "train_0000.bin", 200, vocab_size, seed=2)

    ds_a = PackedShardDataset(tmp_path / "dom_a", split="train", vocab_size=vocab_size)
    ds_b = PackedShardDataset(tmp_path / "dom_b", split="train", vocab_size=vocab_size)
    expected_dtype = np.uint16 if vocab_size <= 65535 else np.uint32
    assert ds_a.dtype == expected_dtype

    batcher = MixedDomainBatcher({"dom_a": ds_a, "dom_b": ds_b}, {"dom_a": 0.7, "dom_b": 0.3}, seed=7)
    batch = batcher.next_batch(4, 16)
    assert batch.shape == (4, 17)
    assert batch.dtype == torch.int64
    assert int(batch.max()) < vocab_size

    batcher.set_weights({"dom_a": 0.0, "dom_b": 1.0})
    assert batcher.domain_names == ["dom_b"]


def test_wsd_lr_multiplier_curves() -> None:
    plat = WSDConfig(phase="plateau", warmup_steps=10, total_steps=100)
    assert math.isclose(wsd_lr_multiplier(0, plat), 0.1)
    assert math.isclose(wsd_lr_multiplier(9, plat), 1.0)
    assert math.isclose(wsd_lr_multiplier(50, plat), 1.0)
    assert math.isclose(wsd_lr_multiplier(500, plat), 1.0)

    cool = WSDConfig(phase="cooldown", cooldown_steps=20, min_lr_ratio=0.1)
    assert math.isclose(wsd_lr_multiplier(0, cool), 1.0)
    assert math.isclose(wsd_lr_multiplier(20, cool), 0.1)
    assert 0.5 < wsd_lr_multiplier(10, cool) < 0.6


def test_online_logit_distiller_sparse_kl_and_grads() -> None:
    vocab_size = 64
    cfg = StudentConfig(vocab_size=vocab_size, d_model=16, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=32, max_seq_len=16)
    student = StudentTransformer(cfg)
    teacher = _DummyTeacher(vocab_size)
    distiller = OnlineLogitDistiller(
        DistillConfig(alpha=0.5, temperature=2.0, top_k=8, dtype="float32"),
        device=torch.device("cpu"),
        teacher=teacher,
    )

    x = torch.randint(0, vocab_size, (2, 10))
    logits, ce = student(x, labels=x, return_logits=True)
    assert logits is not None and ce is not None
    kl = distiller.compute_kl_loss(x, logits, labels=x)
    assert torch.isfinite(kl) and float(kl.item()) >= 0.0

    (0.5 * ce + 0.5 * kl).backward()
    assert student.tok_emb.weight.grad is not None
    assert all(p.grad is None for p in teacher.parameters())


def test_train_student_plateau_resume_cooldown_cpu(tmp_path: Path) -> None:
    vocab_size = 64
    shard_root = tmp_path / "shards"
    _write_dummy_shard(shard_root / "d1" / "train_0000.bin", 400, vocab_size, seed=11)
    _write_dummy_shard(shard_root / "d1" / "val_0000.bin", 200, vocab_size, seed=12)

    model_cfg = StudentConfig(
        vocab_size=vocab_size,
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        d_ff=32,
        max_seq_len=32,
    )
    out_plat = tmp_path / "plat"
    res1 = train_student(
        TrainConfig(
            model=model_cfg,
            wsd=WSDConfig(phase="plateau", peak_lr=1e-3, warmup_steps=1, total_steps=2),
            shard_root=str(shard_root),
            domain_weights={"d1": 1.0},
            out_dir=str(out_plat),
            seq_len=16,
            micro_batch_size=2,
            grad_accum_steps=1,
            eval_every=2,
            eval_batches=2,
            save_every=2,
            log_every=1,
        ),
        device=torch.device("cpu"),
    )
    assert res1["step"] == 2
    assert res1["val_loss"] is not None
    assert (out_plat / "latest.pt").is_file()

    out_cool = tmp_path / "cool"
    res2 = train_student(
        TrainConfig(
            model=model_cfg,
            wsd=WSDConfig(phase="cooldown", peak_lr=1e-3, cooldown_steps=2, min_lr_ratio=0.1),
            shard_root=str(shard_root),
            domain_weights={"d1": 1.0},
            out_dir=str(out_cool),
            seq_len=16,
            micro_batch_size=2,
            grad_accum_steps=1,
            resume_from=str(out_plat / "latest.pt"),
            eval_every=2,
            eval_batches=2,
            save_every=2,
            log_every=1,
        ),
        device=torch.device("cpu"),
    )
    assert res2["phase"] == "cooldown"
    assert res2["tokens_seen"] > res1["tokens_seen"]
    assert (out_cool / "latest.pt").is_file()


def test_offline_topk_distillation_cpu(tmp_path: Path) -> None:
    from pyrenoia.train import compute_offline_topk_kl

    vocab_size = 64
    top_k = 8
    n_tok = 200
    shard_dir = tmp_path / "shards" / "d1"
    _write_dummy_shard(shard_dir / "train_0000.bin", n_tok, vocab_size, seed=21)

    rng = np.random.default_rng(22)
    idx = rng.integers(0, vocab_size, size=(n_tok, top_k), dtype=np.uint32)
    val = rng.normal(0.0, 1.0, size=(n_tok, top_k)).astype(np.float16)
    idx.tofile(shard_dir / "train_0000.topk_idx.bin")
    val.tofile(shard_dir / "train_0000.topk_val.bin")

    ds = PackedShardDataset(shard_dir, split="train", vocab_size=vocab_size, load_teacher_topk=True, top_k=top_k)
    toks, t_idx, t_val = ds.sample_sequences_with_logits(2, 16, np.random.default_rng(3))
    assert toks.shape == (2, 17)
    assert t_idx.shape == (2, 15, top_k)
    assert t_val.shape == (2, 15, top_k)

    model_cfg = StudentConfig(
        vocab_size=vocab_size,
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        d_ff=32,
        max_seq_len=32,
    )
    student = StudentTransformer(model_cfg)
    inp = toks[:, :16]
    logits, ce = student(inp, labels=inp, return_logits=True)
    assert logits is not None and ce is not None
    kl = compute_offline_topk_kl(logits, t_idx, t_val, temperature=2.0, labels=inp)
    assert torch.isfinite(kl) and float(kl.item()) >= 0.0
    (0.5 * ce + 0.5 * kl).backward()
    assert student.tok_emb.weight.grad is not None

    out_dir = tmp_path / "offline_run"
    res = train_student(
        TrainConfig(
            model=model_cfg,
            wsd=WSDConfig(phase="plateau", peak_lr=1e-3, warmup_steps=1, total_steps=2),
            distill=DistillConfig(offline_cache=True, alpha=0.5, temperature=2.0, top_k=top_k),
            shard_root=str(tmp_path / "shards"),
            domain_weights={"d1": 1.0},
            out_dir=str(out_dir),
            seq_len=16,
            micro_batch_size=2,
            grad_accum_steps=1,
            eval_every=2,
            save_every=2,
            log_every=1,
        ),
        device=torch.device("cpu"),
    )
    assert res["step"] == 2
    assert res["kl_loss"] > 0.0
