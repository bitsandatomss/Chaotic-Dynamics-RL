"""Autoregressive rollouts and behavioural metrics."""

from __future__ import annotations

from typing import Callable

import torch

from .data import RuleDataset, transition_pairs
from .eca import rule_table


def _predict_step(model: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Predict a next state, accepting either logits or probabilities."""
    if hasattr(model, "predict"):
        return model.predict(x)  # type: ignore[no-any-return]
    out = model(x)
    if out.dtype.is_floating_point and (out.min() < 0 or out.max() > 1):
        out = torch.sigmoid(out)
    return out >= 0.5


@torch.no_grad()
def rollout(
    model: Callable[[torch.Tensor], torch.Tensor],
    initial: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    """Roll a surrogate forward from exact initial states.

    Returns a boolean tensor ``(n, steps + 1, length)``.
    """
    x = initial.to(torch.bool)
    out = [x]
    for _ in range(steps):
        x = _predict_step(model, x).to(torch.bool)
        out.append(x)
    return torch.stack(out, dim=-2)


@torch.no_grad()
def one_step_accuracy(
    model: Callable[[torch.Tensor], torch.Tensor], trajectories: torch.Tensor
) -> float:
    x, y = transition_pairs(trajectories)
    pred = _predict_step(model, x)
    return float((pred == y.to(torch.bool)).float().mean())


@torch.no_grad()
def rule_table_accuracy(model: Callable[[torch.Tensor], torch.Tensor], rule: int) -> float:
    """Query the learned rule on all 8 possible neighbourhoods."""
    states = torch.zeros((8, 3), dtype=torch.bool, device=_model_device(model))
    for n in range(8):
        states[n, 0] = bool((n >> 2) & 1)
        states[n, 1] = bool((n >> 1) & 1)
        states[n, 2] = bool(n & 1)
    pred = _predict_step(model, states)[:, 1]
    truth = rule_table(rule, device=pred.device)[torch.arange(8, device=pred.device)]
    return float((pred == truth).float().mean())


def _model_device(model: object) -> torch.device:
    if hasattr(model, "parameters"):
        try:
            return next(iter(model.parameters())).device  # type: ignore[attr-defined]
        except StopIteration:
            pass
    return torch.device("cpu")


def block_entropy_per_time(traj: torch.Tensor) -> torch.Tensor:
    """Entropy (bits) of 3-cell block distribution at each time, per sample."""
    x = traj.to(torch.int64)
    left = torch.roll(x, 1, dims=-1)
    right = torch.roll(x, -1, dims=-1)
    code = 4 * left + 2 * x + right  # (n, t, L)
    n, t, length = code.shape
    counts = torch.zeros((n, t, 8), dtype=torch.float32, device=x.device)
    flat = code.reshape(-1)
    offsets = torch.arange(n * t, device=x.device).repeat_interleave(length) * 8
    counts.reshape(-1).scatter_add_(0, offsets + flat, torch.ones_like(flat, dtype=torch.float32))
    p = counts / length
    return -(p * (p + 1e-12).log2()).sum(dim=-1)


def _first_horizon(mask: torch.Tensor, horizon: int) -> torch.Tensor:
    """First index where mask is true, or horizon if never true.

    ``mask`` has shape (n, t).  Index 0 is the exact initial state and is
    ignored by the caller.
    """
    if not bool(mask.any()):
        return torch.full((mask.shape[0],), horizon, dtype=torch.float32, device=mask.device)
    any_true = mask.any(dim=1)
    idx = mask.float().argmax(dim=1).to(torch.float32)
    return torch.where(any_true, idx, torch.full_like(idx, float(horizon)))


def evaluate_rollout(
    pred: torch.Tensor,
    exact: torch.Tensor,
    *,
    cell_tol: float = 0.05,
    density_tol: float = 0.05,
    include_curves: bool = False,
) -> dict[str, float | list[float]]:
    """Compare a predicted and exact space-time diagram.

    Two horizons are reported:

    * ``exact_horizon``: first step with *any* wrong cell (strict);
    * ``error_horizon``: first step where the fraction of wrong cells exceeds
      ``cell_tol`` (a graded predictability horizon).
    """
    if pred.shape != exact.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {exact.shape}")
    horizon = pred.shape[1] - 1
    err = (pred.to(torch.bool) != exact.to(torch.bool)).float().mean(dim=-1)  # (n,t)
    any_err = err[:, 1:] > 0
    over_tol = err[:, 1:] > cell_tol

    exact_h = _first_horizon(any_err, horizon)
    error_h = _first_horizon(over_tol, horizon)

    dp = pred.to(torch.float32)
    de = exact.to(torch.float32)
    density_pred = dp.mean(dim=-1)
    density_exact = de.mean(dim=-1)
    density_mae = (density_pred - density_exact).abs()

    ent_pred = block_entropy_per_time(pred)
    ent_exact = block_entropy_per_time(exact)
    entropy_mae = (ent_pred - ent_exact).abs()

    out: dict[str, float | list[float]] = {
        "exact_horizon_mean": float(exact_h.mean()),
        "exact_horizon_median": float(exact_h.median()),
        "error_horizon_mean": float(error_h.mean()),
        "error_horizon_median": float(error_h.median()),
        "cell_accuracy_final": float(1.0 - err[:, -1].mean()),
        "cell_accuracy_mean": float(1.0 - err[:, 1:].mean()),
        "density_mae": float(density_mae[:, 1:].mean()),
        "entropy_mae": float(entropy_mae[:, 1:].mean()),
        "density_horizon_mean": float(
            _first_horizon(density_mae[:, 1:] > density_tol, horizon).mean()
        ),
    }
    if include_curves:
        out["cell_accuracy_curve"] = (1.0 - err.mean(dim=0)).cpu().tolist()
        out["density_pred_curve"] = density_pred.mean(dim=0).cpu().tolist()
        out["density_exact_curve"] = density_exact.mean(dim=0).cpu().tolist()
        out["entropy_pred_curve"] = ent_pred.mean(dim=0).cpu().tolist()
        out["entropy_exact_curve"] = ent_exact.mean(dim=0).cpu().tolist()
    return out


def evaluate_model_on_dataset(
    model: Callable[[torch.Tensor], torch.Tensor],
    dataset: RuleDataset,
    *,
    split: str = "test",
    include_curves: bool = False,
    cell_tol: float = 0.05,
) -> dict[str, float | list[float]]:
    traj = getattr(dataset, split)
    initial = traj[:, 0]
    exact = traj
    pred = rollout(model, initial.to(_model_device(model)), traj.shape[1] - 1)
    if exact.device != pred.device:
        exact = exact.to(pred.device)
    metrics = evaluate_rollout(pred, exact, cell_tol=cell_tol, include_curves=include_curves)
    metrics["one_step_accuracy"] = one_step_accuracy(model, traj.to(pred.device))
    metrics["rule_table_accuracy"] = rule_table_accuracy(model, dataset.rule)
    metrics["coverage"] = dataset.coverage
    return metrics
