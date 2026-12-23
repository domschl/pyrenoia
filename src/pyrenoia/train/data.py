"""Memory-mapped packed binary shard loader and dynamic mixed-domain batcher."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class PackedShardDataset:
    """Memory-maps headerless raw .bin token shards (uint16 for vocab <= 65535, else uint32)."""

    def __init__(
        self,
        shard_dir: str | Path,
        *,
        split: str = "train",
        vocab_size: int = 16384,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        self.split = split
        self.dtype = np.uint16 if vocab_size <= 65535 else np.uint32

        paths = sorted(self.shard_dir.glob(f"{split}_*.bin"))
        if not paths:
            raise FileNotFoundError(f"No {split}_*.bin shards found in {self.shard_dir}")

        self.arrays: list[np.ndarray] = [np.memmap(p, dtype=self.dtype, mode="r") for p in paths]
        self.lengths = [int(a.shape[0]) for a in self.arrays]
        self.total_tokens = sum(self.lengths)
        self.cum_lengths = np.cumsum(self.lengths)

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


def load_domain_datasets(
    shard_root: str | Path,
    domain_weights: dict[str, float],
    *,
    split: str = "train",
    vocab_size: int = 16384,
) -> dict[str, PackedShardDataset]:
    """Load PackedShardDataset for every domain present in domain_weights."""
    root = Path(shard_root)
    return {
        name: PackedShardDataset(root / name, split=split, vocab_size=vocab_size)
        for name in domain_weights
    }
