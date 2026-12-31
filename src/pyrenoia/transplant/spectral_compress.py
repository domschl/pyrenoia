"""In-place K-FAC spectral filtering and K-FAC-whitened SVD compression for Qwen3 MLPs."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers import Qwen3ForCausalLM

from pyrenoia.transplant.prune import count_qwen3_params


class FactorizedLinear(nn.Module):
    """Rank-``r`` factorization of a linear layer: ``u_proj(v_proj(x))``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        *,
        bias: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.v_proj = nn.Linear(in_features, rank, bias=False, dtype=dtype, device=device)
        self.u_proj = nn.Linear(rank, out_features, bias=bias, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.u_proj(self.v_proj(x))


def snapshot_mlp_weights(
    model: Qwen3ForCausalLM,
    target_projections: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj"),
) -> dict[tuple[int, str], torch.Tensor]:
    """Clone MLP projection weights to CPU for fast restoration across spectral sweeps."""
    snap: dict[tuple[int, str], torch.Tensor] = {}
    for layer_idx, layer in enumerate(model.model.layers):
        for proj_name in target_projections:
            lin = getattr(layer.mlp, proj_name)
            if not isinstance(lin, nn.Linear):
                raise TypeError(
                    f"Expected nn.Linear at layers[{layer_idx}].mlp.{proj_name}, got {type(lin)}"
                )
            snap[(layer_idx, proj_name)] = lin.weight.detach().clone().cpu()
    return snap


@torch.no_grad()
def restore_mlp_weights(
    model: Qwen3ForCausalLM,
    snapshot: dict[tuple[int, str], torch.Tensor],
) -> None:
    """Restore MLP projection weights from a CPU snapshot."""
    for (layer_idx, proj_name), w_cpu in snapshot.items():
        lin = getattr(model.model.layers[layer_idx].mlp, proj_name)
        lin.weight.data.copy_(w_cpu.to(device=lin.weight.device, dtype=lin.weight.dtype))


@torch.no_grad()
def apply_kfac_spectral_filter(
    model: Qwen3ForCausalLM,
    eigendecomps: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    retention: float,
    base_weights: dict[tuple[int, str], torch.Tensor] | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Filter MLP weights in the K-FAC curvature eigenbasis, keeping top ``retention`` entries.

    Transforms ``W_tilde = Q_G^T W Q_A``, ranks entries by ``lam_g * lam_a``, zeroes the
    bottom ``(1 - retention)`` tail using ``torch.kthvalue`` (safe for tensors > 2^24 elements),
    and transforms back to weight space.
    """
    if not (0.0 < retention <= 1.0):
        raise ValueError(f"retention must be in (0, 1], got {retention}")

    dev = torch.device(device)
    total_entries = 0
    kept_entries = 0
    rel_frob_changes: list[float] = []

    for (layer_idx, proj_name), (lam_g_cpu, q_g_cpu, lam_a_cpu, q_a_cpu) in eigendecomps.items():
        lin = getattr(model.model.layers[layer_idx].mlp, proj_name)
        w_src = base_weights[(layer_idx, proj_name)] if base_weights is not None else lin.weight.data
        w = w_src.to(device=dev, dtype=torch.float32)

        if retention >= 1.0:
            lin.weight.data.copy_(w.to(device=lin.weight.device, dtype=lin.weight.dtype))
            total_entries += w.numel()
            kept_entries += w.numel()
            rel_frob_changes.append(0.0)
            continue

        lam_g = lam_g_cpu.to(device=dev, dtype=torch.float32)
        q_g = q_g_cpu.to(device=dev, dtype=torch.float32)
        lam_a = lam_a_cpu.to(device=dev, dtype=torch.float32)
        q_a = q_a_cpu.to(device=dev, dtype=torch.float32)

        w_tilde = q_g.T @ w @ q_a
        scores = (lam_g[:, None] * lam_a[None, :]).reshape(-1)
        n_elem = int(scores.numel())
        n_drop = max(1, min(n_elem - 1, round((1.0 - retention) * n_elem)))
        thresh = torch.kthvalue(scores, n_drop).values
        mask = (scores > thresh).reshape(w_tilde.shape)

        w_filt = w_tilde * mask.to(w_tilde.dtype)
        w_new = q_g @ w_filt @ q_a.T

        orig_norm = float(torch.linalg.norm(w).item())
        diff_norm = float(torch.linalg.norm(w_new - w).item())
        rel_frob_changes.append(diff_norm / max(1e-12, orig_norm))

        total_entries += n_elem
        kept_entries += int(mask.sum().item())
        lin.weight.data.copy_(w_new.to(device=lin.weight.device, dtype=lin.weight.dtype))

    return {
        "retention": round(retention, 4),
        "actual_kept_fraction": round(kept_entries / max(1, total_entries), 6),
        "mean_rel_frob_change": round(
            sum(rel_frob_changes) / max(1, len(rel_frob_changes)), 6
        ),
    }


def _choose_rank(d_out: int, d_in: int, mlp_param_ratio: float) -> int:
    raw = mlp_param_ratio * float(d_out * d_in) / float(d_out + d_in)
    r = max(8, round(raw / 8.0) * 8)
    return min(r, d_out, d_in)


@torch.no_grad()
def apply_low_rank_compression(
    model: Qwen3ForCausalLM,
    *,
    mlp_param_ratio: float,
    per_layer_ratios: dict[int, float] | list[float] | None = None,
    method: str = "kfac_svd",
    eigendecomps: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
    | None = None,
    target_projections: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj"),
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Replace Qwen3 MLP projections with rank-``r`` ``FactorizedLinear`` modules.

    Supports ``method="plain_svd"`` (unweighted SVD of ``W``) and ``method="kfac_svd"``
    (SVD of K-FAC-whitened ``G^{1/2} W A^{1/2}``, un-whitened into ``u_proj`` and ``v_proj``).
    When ``per_layer_ratios`` is provided, layers with ``ratio >= 1.0`` are kept intact
    as original ``nn.Linear`` modules.
    """
    if method not in ("plain_svd", "kfac_svd"):
        raise ValueError(f"Unsupported compression method: {method}")
    if method == "kfac_svd" and eigendecomps is None:
        raise ValueError("eigendecomps is required when method='kfac_svd'")

    dev = torch.device(device)
    ranks: dict[str, int | None] = {}
    orig_mlp_params = 0
    new_mlp_params = 0

    for layer_idx, layer in enumerate(model.model.layers):
        layer_ratio = (
            float(per_layer_ratios[layer_idx])
            if per_layer_ratios is not None
            else float(mlp_param_ratio)
        )
        for proj_name in target_projections:
            lin = getattr(layer.mlp, proj_name)
            if not isinstance(lin, nn.Linear):
                raise TypeError(
                    f"Expected nn.Linear at layers[{layer_idx}].mlp.{proj_name}, got {type(lin)}"
                )
            d_out, d_in = lin.out_features, lin.in_features
            orig_mlp_params += d_out * d_in
            if layer_ratio >= 1.0:
                ranks[f"L{layer_idx}.{proj_name}"] = None
                new_mlp_params += d_out * d_in
                continue

            r = _choose_rank(d_out, d_in, layer_ratio)
            ranks[f"L{layer_idx}.{proj_name}"] = r
            new_mlp_params += r * (d_out + d_in)

            w = lin.weight.data.to(device=dev, dtype=torch.float32)

            if method == "plain_svd":
                u, s, vh = torch.linalg.svd(w, full_matrices=False)
                s_sqrt = torch.sqrt(s[:r].clamp_min(1e-12))
                w_u = u[:, :r] * s_sqrt[None, :]
                w_v = s_sqrt[:, None] * vh[:r, :]
            else:
                assert eigendecomps is not None
                lam_g_cpu, q_g_cpu, lam_a_cpu, q_a_cpu = eigendecomps[(layer_idx, proj_name)]
                lam_g = lam_g_cpu.to(device=dev, dtype=torch.float32)
                q_g = q_g_cpu.to(device=dev, dtype=torch.float32)
                lam_a = lam_a_cpu.to(device=dev, dtype=torch.float32)
                q_a = q_a_cpu.to(device=dev, dtype=torch.float32)

                g_sqrt_eig = torch.sqrt(lam_g)
                a_sqrt_eig = torch.sqrt(lam_a)
                g_half = (q_g * g_sqrt_eig[None, :]) @ q_g.T
                g_inv_half = (q_g / g_sqrt_eig[None, :]) @ q_g.T
                a_half = (q_a * a_sqrt_eig[None, :]) @ q_a.T
                a_inv_half = (q_a / a_sqrt_eig[None, :]) @ q_a.T

                m = g_half @ w @ a_half
                u, s, vh = torch.linalg.svd(m, full_matrices=False)
                s_sqrt = torch.sqrt(s[:r].clamp_min(1e-12))
                w_u = g_inv_half @ (u[:, :r] * s_sqrt[None, :])
                w_v = (s_sqrt[:, None] * vh[:r, :]) @ a_inv_half

            has_bias = lin.bias is not None
            fac = FactorizedLinear(
                d_in,
                d_out,
                r,
                bias=has_bias,
                dtype=lin.weight.dtype,
                device=lin.weight.device,
            )
            fac.u_proj.weight.data.copy_(w_u.to(device=lin.weight.device, dtype=lin.weight.dtype))
            fac.v_proj.weight.data.copy_(w_v.to(device=lin.weight.device, dtype=lin.weight.dtype))
            if has_bias and lin.bias is not None and fac.u_proj.bias is not None:
                fac.u_proj.bias.data.copy_(lin.bias.data)

            setattr(layer.mlp, proj_name, fac)

    total_params, non_emb_params = count_qwen3_params(model)
    out: dict[str, Any] = {
        "method": method,
        "mlp_param_ratio": round(mlp_param_ratio, 4),
        "actual_mlp_param_ratio": round(new_mlp_params / max(1, orig_mlp_params), 4),
        "orig_mlp_params": orig_mlp_params,
        "new_mlp_params": new_mlp_params,
        "total_params": total_params,
        "non_emb_params": non_emb_params,
        "sample_ranks": {k: v for k, v in list(ranks.items())[:3]},
    }
    if per_layer_ratios is not None:
        if isinstance(per_layer_ratios, dict):
            out["per_layer_ratios"] = [
                round(float(per_layer_ratios[i]), 4) for i in range(len(model.model.layers))
            ]
        else:
            out["per_layer_ratios"] = [round(float(x), 4) for x in per_layer_ratios]
    return out
