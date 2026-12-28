"""Online damped K-FAC covariance collection and eigendecomposition for Qwen3 MLPs."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3ForCausalLM


@dataclass
class KFACFactors:
    """Population K-FAC Kronecker factors (A = E[a a^T], G = E[g g^T]) for one linear layer."""

    a_cov: torch.Tensor
    g_cov: torch.Tensor
    n_tokens: int


def collect_mlp_kfac(
    model: Qwen3ForCausalLM,
    calib_batches: Iterable[torch.Tensor],
    device: torch.device | str,
    *,
    target_projections: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj"),
) -> dict[tuple[int, str], KFACFactors]:
    """Accumulate per-token K-FAC factors for Qwen3 MLP linear projections.

    Uses ``cross_entropy(..., reduction="sum")`` so per-token backpropagated gradients
    are unscaled by sequence length, accumulating ``A`` and ``G`` covariances in ``fp32``
    on CPU to minimize GPU VRAM usage.
    """
    dev = torch.device(device)
    was_training = model.training
    model.eval()

    layers = model.model.layers
    targets: dict[tuple[int, str], nn.Linear] = {}
    orig_req_grad: dict[nn.Parameter, bool] = {}

    for p in model.parameters():
        orig_req_grad[p] = p.requires_grad
        p.requires_grad_(False)

    for layer_idx, layer in enumerate(layers):
        for proj_name in target_projections:
            lin = getattr(layer.mlp, proj_name)
            if not isinstance(lin, nn.Linear):
                raise TypeError(
                    f"Expected nn.Linear at layers[{layer_idx}].mlp.{proj_name}, got {type(lin)}"
                )
            targets[(layer_idx, proj_name)] = lin
            lin.weight.requires_grad_(True)
            if lin.bias is not None:
                lin.bias.requires_grad_(True)

    a_sums: dict[tuple[int, str], torch.Tensor] = {
        key: torch.zeros((lin.in_features, lin.in_features), dtype=torch.float32)
        for key, lin in targets.items()
    }
    g_sums: dict[tuple[int, str], torch.Tensor] = {
        key: torch.zeros((lin.out_features, lin.out_features), dtype=torch.float32)
        for key, lin in targets.items()
    }
    token_counts: dict[tuple[int, str], int] = {key: 0 for key in targets}

    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def make_pre_hook(key: tuple[int, str]):
        def _pre_hook(mod: nn.Module, inputs: tuple[Any, ...]) -> None:
            x = inputs[0].detach()
            if x.ndim > 2:
                x = x.reshape(-1, x.shape[-1])
            x_f = x.float()
            a_sums[key] += (x_f.T @ x_f).cpu()
            token_counts[key] += int(x_f.shape[0])

        return _pre_hook

    def make_bwd_hook(key: tuple[int, str]):
        def _bwd_hook(
            _mod: nn.Module,
            _grad_input: tuple[torch.Tensor | None, ...],
            grad_output: tuple[torch.Tensor | None, ...],
        ) -> None:
            g = grad_output[0]
            if g is None:
                return
            g_d = g.detach()
            if g_d.ndim > 2:
                g_d = g_d.reshape(-1, g_d.shape[-1])
            g_f = g_d.float()
            g_sums[key] += (g_f.T @ g_f).cpu()

        return _bwd_hook

    for key, lin in targets.items():
        hooks.append(lin.register_forward_pre_hook(make_pre_hook(key)))
        hooks.append(lin.register_full_backward_hook(make_bwd_hook(key)))

    use_bf16 = dev.type == "cuda"
    try:
        for batch in calib_batches:
            seqs = batch.to(dev, non_blocking=True)
            if seqs.ndim == 1:
                seqs = seqs.unsqueeze(0)
            if seqs.shape[1] < 2:
                continue
            x = seqs[:, :-1]
            y = seqs[:, 1:]

            model.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(input_ids=x, use_cache=False).logits
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    y.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
            loss.backward()
            model.zero_grad(set_to_none=True)
    finally:
        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)
        for p, req in orig_req_grad.items():
            p.requires_grad_(req)
        if was_training:
            model.train()

    factors: dict[tuple[int, str], KFACFactors] = {}
    for key in targets:
        n = max(1, token_counts[key])
        a_cov = a_sums[key] / float(n)
        g_cov = g_sums[key] / float(n)
        a_cov = 0.5 * (a_cov + a_cov.T)
        g_cov = 0.5 * (g_cov + g_cov.T)
        factors[key] = KFACFactors(a_cov=a_cov, g_cov=g_cov, n_tokens=token_counts[key])

    return factors


def compute_kfac_eigendecomp(
    factors: KFACFactors,
    *,
    rel_damping: float = 1e-3,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute damped eigendecompositions of ``G`` and ``A``.

    Returns ``(lam_g, q_g, lam_a, q_a)`` on CPU in ``fp32`` with eigenvalues clamped >= 1e-12.
    """
    dev = torch.device(device)

    def _eigh_damped(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = mat.to(device=dev, dtype=torch.float32)
        m = 0.5 * (m + m.T)
        dim = m.shape[0]
        trace_mean = float(torch.trace(m).item()) / max(1, dim)
        delta = max(1e-6, rel_damping * max(0.0, trace_mean))
        idx = torch.arange(dim, device=dev)
        m[idx, idx] += delta
        lam, q = torch.linalg.eigh(m)
        lam = lam.clamp_min(1e-12)
        return lam.cpu(), q.cpu()

    lam_g, q_g = _eigh_damped(factors.g_cov)
    lam_a, q_a = _eigh_damped(factors.a_cov)
    return lam_g, q_g, lam_a, q_a
