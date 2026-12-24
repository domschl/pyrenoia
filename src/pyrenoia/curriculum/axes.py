"""7-axis cognitive core taxonomy and adaptive weakness-weighted curriculum mixer."""

from __future__ import annotations

COGNITIVE_AXES: tuple[str, ...] = (
    "syntax_semantics",
    "extract_1hop",
    "multihop",
    "coreference",
    "formal_logic",
    "symbolic_dsl",
    "epistemic",
)


def uniform_axis_weights() -> dict[str, float]:
    w = 1.0 / float(len(COGNITIVE_AXES))
    return {axis: w for axis in COGNITIVE_AXES}


def _normalize(weights: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, float(v)) for v in weights.values())
    if total <= 0.0:
        return uniform_axis_weights()
    return {k: max(0.0, float(v)) / total for k, v in weights.items()}


def compute_adaptive_weights(
    axis_scores: dict[str, float],
    prev_weights: dict[str, float] | None = None,
    *,
    replay_ratio: float = 0.60,
    power: float = 1.5,
    min_weight: float = 0.04,
) -> dict[str, float]:
    """Compute next-round domain weights blending replay + weakness-targeted emphasis.

    Weakness for axis a is max(0.05, 1 - clamp(score_a, 0, 1)) ** power.
    Blends replay_ratio * prev_norm + (1 - replay_ratio) * weakness_norm, enforces min_weight,
    and re-normalizes so weights sum to 1.0.
    """
    if not 0.0 <= replay_ratio <= 1.0:
        raise ValueError(f"replay_ratio must be in [0, 1], got {replay_ratio}")
    if min_weight * len(COGNITIVE_AXES) > 1.0:
        raise ValueError(f"min_weight ({min_weight}) too large for {len(COGNITIVE_AXES)} axes")

    weakness_raw: dict[str, float] = {}
    for axis in COGNITIVE_AXES:
        score = float(axis_scores.get(axis, 0.5))
        clamped = min(1.0, max(0.0, score))
        weakness_raw[axis] = max(0.05, 1.0 - clamped) ** power
    weakness_norm = _normalize(weakness_raw)

    prev_raw = {axis: float((prev_weights or {}).get(axis, 1.0)) for axis in COGNITIVE_AXES}
    prev_norm = _normalize(prev_raw)

    blended = {
        axis: replay_ratio * prev_norm[axis] + (1.0 - replay_ratio) * weakness_norm[axis]
        for axis in COGNITIVE_AXES
    }
    floored = {axis: max(min_weight, w) for axis, w in blended.items()}
    return _normalize(floored)


def combine_two_stage_scores(
    probe_scores: dict[str, float],
    axis_val_losses: dict[str, float] | None = None,
    *,
    probe_ramp_start: float = 0.02,
    probe_ramp_full: float = 0.25,
) -> tuple[dict[str, float], float]:
    """Blend early continuous per-axis val_loss mastery with late generative probe scores.

    Returns (combined_scores, gamma) where gamma in [0, 1] is the probe weight.
    When probe_mean <= probe_ramp_start, gamma=0.0 (pure val_loss sensor avoids blind 0% probes).
    When probe_mean >= probe_ramp_full, gamma=1.0 (pure generative probe accuracy).
    """
    if not axis_val_losses:
        return dict(probe_scores), 1.0

    probe_mean = sum(float(probe_scores.get(a, 0.0)) for a in COGNITIVE_AXES) / float(len(COGNITIVE_AXES))
    span = max(1e-6, probe_ramp_full - probe_ramp_start)
    gamma = min(1.0, max(0.0, (probe_mean - probe_ramp_start) / span))

    max_loss = max(1e-6, max(float(v) for v in axis_val_losses.values()))
    combined: dict[str, float] = {}
    for axis in COGNITIVE_AXES:
        loss_val = float(axis_val_losses.get(axis, max_loss))
        loss_weakness = min(1.0, max(0.0, loss_val / max_loss))
        loss_mastery = 1.0 - 0.8 * loss_weakness
        p_score = min(1.0, max(0.0, float(probe_scores.get(axis, 0.0))))
        combined[axis] = (1.0 - gamma) * loss_mastery + gamma * p_score
    return combined, gamma
