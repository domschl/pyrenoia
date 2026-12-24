"""Memory-mapped packed binary shard loader and dynamic mixed-domain batcher."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class PackedShardDataset:
    """Memory-maps headerless raw .bin token shards (uint16 for vocab <= 65535, else uint32).

    When `load_teacher_topk=True`, also memory-maps companion `{stem}.topk_idx.bin` (uint32)
    and `{stem}.topk_val.bin` (float16) arrays shaped `(N_tokens, top_k)` for offline KL distillation.
    """

    def __init__(
        self,
        shard_dir: str | Path,
        *,
        split: str = "train",
        vocab_size: int = 16384,
        load_teacher_topk: bool = False,
        top_k: int = 16,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        self.split = split
        self.dtype = np.uint16 if vocab_size <= 65535 else np.uint32
        self.load_teacher_topk = load_teacher_topk
        self.top_k = int(top_k)

        paths = sorted(p for p in self.shard_dir.glob(f"{split}_*.bin") if ".topk_" not in p.name)
        if not paths:
            raise FileNotFoundError(f"No {split}_*.bin shards found in {self.shard_dir}")

        self.arrays: list[np.ndarray] = [np.memmap(p, dtype=self.dtype, mode="r") for p in paths]
        self.lengths = [int(a.shape[0]) for a in self.arrays]
        self.total_tokens = sum(self.lengths)
        self.cum_lengths = np.cumsum(self.lengths)

        self.topk_idx_arrays: list[np.ndarray] = []
        self.topk_val_arrays: list[np.ndarray] = []
        if load_teacher_topk:
            for p, length in zip(paths, self.lengths, strict=True):
                idx_path = p.with_name(f"{p.stem}.topk_idx.bin")
                val_path = p.with_name(f"{p.stem}.topk_val.bin")
                if not idx_path.is_file() or not val_path.is_file():
                    raise FileNotFoundError(
                        f"Missing offline teacher logit cache for {p}: expected {idx_path.name} and {val_path.name}"
                    )
                self.topk_idx_arrays.append(
                    np.memmap(idx_path, dtype=np.uint32, mode="r", shape=(length, self.top_k))
                )
                self.topk_val_arrays.append(
                    np.memmap(val_path, dtype=np.float16, mode="r", shape=(length, self.top_k))
                )

    def sample_sequences(
        self,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator,
    ) -> torch.Tensor:
        """Sample batch_size contiguous token sequences of length seq_len + 1."""
        need = seq_len + 1
        valid_shards = [i for i, length in enumerate(self.lengths) if length >= need]
        if not valid_shards:
            raise ValueError(
                f"No shard in {self.shard_dir} ({self.split}) is long enough for seq_len+1={need}"
            )
        valid_weights = np.array([self.lengths[i] - need + 1 for i in valid_shards], dtype=np.float64)
        valid_weights /= valid_weights.sum()

        buf = np.empty((batch_size, need), dtype=np.int64)
        for b in range(batch_size):
            shard_idx = int(rng.choice(valid_shards, p=valid_weights))
            arr = self.arrays[shard_idx]
            start = int(rng.integers(0, self.lengths[shard_idx] - need + 1))
            buf[b] = arr[start : start + need]
        return torch.from_numpy(buf)

    def sample_sequences_with_logits(
        self,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample token sequences alongside shifted teacher top-k indices/values."""
        if not self.load_teacher_topk:
            raise RuntimeError("Dataset was initialized without load_teacher_topk=True")
        need = seq_len + 1
        valid_shards = [i for i, length in enumerate(self.lengths) if length >= need]
        if not valid_shards:
            raise ValueError(
                f"No shard in {self.shard_dir} ({self.split}) is long enough for seq_len+1={need}"
            )
        valid_weights = np.array([self.lengths[i] - need + 1 for i in valid_shards], dtype=np.float64)
        valid_weights /= valid_weights.sum()

        shift_len = seq_len - 1
        tok_buf = np.empty((batch_size, need), dtype=np.int64)
        idx_buf = np.empty((batch_size, shift_len, self.top_k), dtype=np.int64)
        val_buf = np.empty((batch_size, shift_len, self.top_k), dtype=np.float16)

        for b in range(batch_size):
            shard_idx = int(rng.choice(valid_shards, p=valid_weights))
            arr = self.arrays[shard_idx]
            start = int(rng.integers(0, self.lengths[shard_idx] - need + 1))
            tok_buf[b] = arr[start : start + need]
            idx_buf[b] = self.topk_idx_arrays[shard_idx][start : start + shift_len]
            val_buf[b] = self.topk_val_arrays[shard_idx][start : start + shift_len]

        return torch.from_numpy(tok_buf), torch.from_numpy(idx_buf), torch.from_numpy(val_buf)


class MixedDomainBatcher:
    """Samples sequences across named domains using dynamically adjustable weights."""

    def __init__(
        self,
        datasets: dict[str, PackedShardDataset],
        domain_weights: dict[str, float],
        *,
        seed: int = 42,
    ) -> None:
        if not datasets:
            raise ValueError("MixedDomainBatcher requires at least one domain dataset")
        self.datasets = datasets
        self.rng = np.random.default_rng(seed)
        self.domain_names: list[str] = []
        self.probs: np.ndarray = np.array([], dtype=np.float64)
        self.set_weights(domain_weights)

    def set_weights(self, domain_weights: dict[str, float]) -> None:
        """Update domain sampling probabilities (e.g., between WSD adaptive curriculum rounds)."""
        names: list[str] = []
        raw_w: list[float] = []
        for name, weight in domain_weights.items():
            if name not in self.datasets:
                raise KeyError(f"Domain {name!r} missing from loaded datasets: {sorted(self.datasets)}")
            w = float(weight)
            if w > 0.0:
                names.append(name)
                raw_w.append(w)
        if not names:
            raise ValueError("At least one domain must have a positive weight")
        total = sum(raw_w)
        self.domain_names = names
        self.probs = np.array([w / total for w in raw_w], dtype=np.float64)

    def next_batch(self, batch_size: int, seq_len: int) -> torch.Tensor:
        """Return a LongTensor of shape (batch_size, seq_len + 1) sampled across domains."""
        chosen = self.rng.choice(len(self.domain_names), size=batch_size, p=self.probs)
        rows: list[torch.Tensor] = []
        for idx in chosen:
            ds = self.datasets[self.domain_names[int(idx)]]
            rows.append(ds.sample_sequences(1, seq_len, self.rng))
        return torch.cat(rows, dim=0)

    def next_batch_with_logits(
        self,
        batch_size: int,
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (tokens [B, seq_len+1], topk_idx [B, seq_len-1, K], topk_val [B, seq_len-1, K])."""
        chosen = self.rng.choice(len(self.domain_names), size=batch_size, p=self.probs)
        toks: list[torch.Tensor] = []
        idxs: list[torch.Tensor] = []
        vals: list[torch.Tensor] = []
        for idx in chosen:
            ds = self.datasets[self.domain_names[int(idx)]]
            t, i, v = ds.sample_sequences_with_logits(1, seq_len, self.rng)
            toks.append(t)
            idxs.append(i)
            vals.append(v)
        return torch.cat(toks, dim=0), torch.cat(idxs, dim=0), torch.cat(vals, dim=0)


def load_domain_datasets(
    shard_root: str | Path,
    domain_weights: dict[str, float],
    *,
    split: str = "train",
    vocab_size: int = 16384,
    load_teacher_topk: bool = False,
    top_k: int = 16,
) -> dict[str, PackedShardDataset]:
    """Load PackedShardDataset for every domain present in domain_weights."""
    root = Path(shard_root)
    return {
        name: PackedShardDataset(
            root / name,
            split=split,
            vocab_size=vocab_size,
            load_teacher_topk=load_teacher_topk,
            top_k=top_k,
        )
        for name in domain_weights
    }
