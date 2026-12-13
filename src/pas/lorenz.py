"""Lorenz-96 surrogate and adaptive-exact scheduling demo.

Lorenz-96 is a continuous chaotic ODE with nearest-neighbour coupling:

    du_i/dt = (u_{i+1} - u_{i-2}) * u_{i-1} - u_i + F

It is used here as a second testbed beyond ECA: exact RK4 integration is the
oracle, a learned one-step map is the surrogate, and an uncertainty-based
scheduler decides when to pay for exact integration.

This is a methodological prototype, not a production weather model.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn

from .models import TrainConfig, resolve_device


def lorenz_rhs(u: torch.Tensor, F: float) -> torch.Tensor:
    """Right-hand side of Lorenz-96 with periodic boundaries."""
    u_minus2 = torch.roll(u, 2, dims=-1)
    u_minus1 = torch.roll(u, 1, dims=-1)
    u_plus1 = torch.roll(u, -1, dims=-1)
    return (u_plus1 - u_minus2) * u_minus1 - u + F


@torch.no_grad()
def lorenz_rk4_step(u: torch.Tensor, F: float, dt: float) -> torch.Tensor:
    """One classical RK4 step of Lorenz-96."""
    k1 = lorenz_rhs(u, F)
    k2 = lorenz_rhs(u + 0.5 * dt * k1, F)
    k3 = lorenz_rhs(u + 0.5 * dt * k2, F)
    k4 = lorenz_rhs(u + dt * k3, F)
    return u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


@torch.no_grad()
def lorenz_run(u0: torch.Tensor, F: float, dt: float, steps: int) -> torch.Tensor:
    """Integrate Lorenz-96 for ``steps`` steps. Returns ``(n, steps+1, d)``."""
    x = u0 if u0.is_floating_point() else u0.float()
    out = [x]
    for _ in range(steps):
        x = lorenz_rk4_step(x, F, dt)
        out.append(x)
    return torch.stack(out, dim=1)


@dataclass
class LorenzConfig:
    """Configuration for the Lorenz-96 experiment."""

    n_vars: int = 40
    F: float = 8.0
    dt: float = 0.05
    train_ics: int = 4
    val_ics: int = 2
    test_ics: int = 8
    train_steps: int = 200
    test_steps: int = 400
    train_scale: float = 1.0
    test_scale: float = 2.0
    seed: int = 0

    def to_dict(self) -> dict:
        return {
            "n_vars": self.n_vars,
            "F": self.F,
            "dt": self.dt,
            "train_ics": self.train_ics,
            "val_ics": self.val_ics,
            "test_ics": self.test_ics,
            "train_steps": self.train_steps,
            "test_steps": self.test_steps,
            "train_scale": self.train_scale,
            "test_scale": self.test_scale,
            "seed": self.seed,
        }


def make_lorenz_ics(n: int, d: int, *, scale: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn((n, d), generator=g) * scale


def build_lorenz_dataset(config: LorenzConfig) -> dict:
    """Generate train/validation/test trajectories for Lorenz-96."""
    train_ics = make_lorenz_ics(
        config.train_ics, config.n_vars, scale=config.train_scale, seed=config.seed + 11
    )
    val_ics = make_lorenz_ics(
        config.val_ics, config.n_vars, scale=config.train_scale, seed=config.seed + 1007
    )
    test_ics = make_lorenz_ics(
        config.test_ics, config.n_vars, scale=config.test_scale, seed=config.seed + 2011
    )

    train_traj = lorenz_run(train_ics, config.F, config.dt, config.train_steps)
    val_traj = lorenz_run(val_ics, config.F, config.dt, config.train_steps)
    test_traj = lorenz_run(test_ics, config.F, config.dt, config.test_steps)

    def pairs(traj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = traj[:, :-1, :].reshape(-1, config.n_vars)
        y = traj[:, 1:, :].reshape(-1, config.n_vars)
        return x, y

    x_train, y_train = pairs(train_traj)
    x_val, y_val = pairs(val_traj)
    return {
        "train": (x_train, y_train),
        "val": (x_val, y_val),
        "test_ics": test_ics,
        "test_traj": test_traj,
        "F": config.F,
        "dt": config.dt,
    }


class LorenzSurrogate(nn.Module):
    """Normalised MLP one-step map: ``state_t -> state_{t+1}``.

    The network predicts in standardised space.  Without this, a ``tanh``
    output layer cannot represent states near ``F = 8`` and the model collapses
    to a near-constant predictor.
    """

    def __init__(self, d: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, d),
        )
        self.register_buffer("x_mean", torch.zeros(d))
        self.register_buffer("x_std", torch.ones(d))

    def set_normalization(self, x: torch.Tensor) -> None:
        self.x_mean.copy_(x.mean(dim=0))
        self.x_std.copy_(x.std(dim=0, unbiased=False).clamp_min(1e-6))

    def forward_norm(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.x_mean) / self.x_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_norm(x) * self.x_std + self.x_mean

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)


class LorenzEnsemble:
    """Ensemble of independently seeded Lorenz-96 surrogates."""

    def __init__(self, members: list[LorenzSurrogate]) -> None:
        if not members:
            raise ValueError("ensemble needs at least one member")
        self.members = nn.ModuleList(members)

    @torch.no_grad()
    def stats(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        preds = torch.stack([m(x) for m in self.members], dim=0)  # (M, B, d)
        mean = preds.mean(dim=0)
        std = preds.std(dim=0, unbiased=False)
        return {"mean": mean, "std": std, "member_preds": preds}

    def to(self, device: torch.device) -> LorenzEnsemble:
        for m in self.members:
            m.to(device)
        return self


def train_lorenz_surrogate(
    dataset: dict, config: TrainConfig, seed_offset: int = 0
) -> tuple[LorenzSurrogate, dict]:
    """Train one normalised Lorenz-96 one-step surrogate."""
    device = resolve_device(config.device)
    torch.manual_seed(config.seed + seed_offset)
    d = dataset["train"][0].shape[-1]
    model = LorenzSurrogate(d, hidden=config.hidden).to(device)

    x_train, y_train = dataset["train"]
    x_val, y_val = dataset["val"]
    x_train, y_train = x_train.to(device), y_train.to(device)
    x_val, y_val = x_val.to(device), y_val.to(device)
    model.set_normalization(x_train)

    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    loss_fn = nn.MSELoss()
    n = x_train.shape[0]
    batch_size = max(1, min(config.batch_size, n))
    best_val = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    patience = max(8, config.epochs // 4)
    bad = 0
    history = {"train_loss": [], "val_loss": []}
    t0 = time.perf_counter()

    def normalise(y: torch.Tensor) -> torch.Tensor:
        return (y - model.x_mean) / model.x_std

    for epoch in range(config.epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        total = 0.0
        count = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = x_train[idx], y_train[idx]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model.forward_norm(xb), normalise(yb))
            loss.backward()
            opt.step()
            total += float(loss.detach()) * xb.shape[0]
            count += xb.shape[0]
        train_loss = total / max(count, 1)
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model.forward_norm(x_val), normalise(y_val)))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-9:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= patience and epoch > config.epochs // 3:
            break

    model.load_state_dict(best_state)
    model.eval()
    elapsed = time.perf_counter() - t0
    info = {
        "train_seconds": elapsed,
        "best_val_loss": best_val,
        "n_params": sum(p.numel() for p in model.parameters()),
        "history": history,
    }
    return model, info


def train_lorenz_ensemble(
    dataset: dict, config: TrainConfig, members: int = 5
) -> tuple[LorenzEnsemble, list[dict]]:
    results = [
        train_lorenz_surrogate(dataset, config, seed_offset=i * 1000) for i in range(members)
    ]
    ensemble = LorenzEnsemble([r[0] for r in results])
    return ensemble, [r[1] for r in results]


def _topk_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    flat = scores.reshape(-1)
    k = max(0, min(int(k), flat.numel()))
    mask = torch.zeros_like(flat, dtype=torch.bool)
    if k:
        idx = torch.topk(flat, k, largest=True, sorted=False).indices
        mask[idx] = True
    return mask.reshape(scores.shape)


@torch.no_grad()
def rollout_lorenz(
    model: LorenzSurrogate,
    u0: torch.Tensor,
    F: float,
    dt: float,
    steps: int,
) -> torch.Tensor:
    """Surrogate-only rollout; returns ``(n, steps+1, d)``."""
    device = next(model.parameters()).device
    x = u0.to(torch.float32)
    out = [x]
    for _ in range(steps):
        x = model(x.to(device)).to(u0.device)
        out.append(x)
    return torch.stack(out, dim=1)


@torch.no_grad()
def rollout_lorenz_policy(
    ensemble: LorenzEnsemble,
    u0: torch.Tensor,
    F: float,
    dt: float,
    steps: int,
    *,
    policy: str,
    budget: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, float]:
    """Roll out with a per-step whole-state oracle budget.

    At each step a fraction ``budget`` of the test samples may be integrated
    exactly.  ``uncertainty`` selects the samples with the largest ensemble
    disagreement; ``random`` selects samples uniformly at random.
    """
    if not 0.0 <= budget <= 1.0:
        raise ValueError("budget must be in [0, 1]")
    x = u0.to(torch.float32)
    n = x.shape[0]
    device = next(iter(ensemble.members.parameters())).device
    out = [x]
    spent = 0

    if policy not in {"exact", "surrogate", "random", "uncertainty"}:
        raise ValueError(f"unknown policy {policy!r}")
    fraction = {"exact": 1.0, "surrogate": 0.0}.get(policy, budget)
    for t in range(1, steps + 1):
        # Carry fractional credits forward, never borrow from future steps.
        k = int(fraction * (n * t)) - spent
        if k == n:
            x = lorenz_rk4_step(x, F, dt)
        else:
            stats = ensemble.stats(x.to(device))
            nxt = stats["mean"].to(x.device)
            if k:
                scores = (
                    torch.rand(n, device=device, generator=generator)
                    if policy == "random"
                    else stats["std"].mean(dim=-1)
                )
                mask = _topk_mask(scores, k).to(x.device)
                nxt[mask] = lorenz_rk4_step(x[mask], F, dt)
            x = nxt
        spent += k
        out.append(x)

    return torch.stack(out, dim=1), spent / max(n * steps, 1)


@torch.no_grad()
def evaluate_lorenz(
    ensemble: LorenzEnsemble,
    dataset: dict,
    *,
    policy: str,
    budget: float,
    tol: float = 1.0,
    seed: int = 0,
) -> dict:
    """Evaluate one policy/budget pair on the held-out Lorenz-96 trajectories."""
    test_traj = dataset["test_traj"]
    test_ics = dataset["test_ics"]
    steps = test_traj.shape[1] - 1
    device = next(iter(ensemble.members.parameters())).device
    generator = torch.Generator(device=device).manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    pred, realised = rollout_lorenz_policy(
        ensemble,
        test_ics.to(device),
        dataset["F"],
        dataset["dt"],
        steps,
        policy=policy,
        budget=budget,
        generator=generator,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    exact = test_traj.to(pred.device)
    errors = pred[:, 1:] - exact[:, 1:]
    if not torch.isfinite(errors).all():
        raise FloatingPointError("non-finite Lorenz rollout")
    rmse = errors.square().mean(dim=-1).sqrt()
    over = rmse > tol
    any_over = over.any(dim=1)
    horizon = over.float().argmax(dim=1)
    horizon = torch.where(any_over, horizon, torch.full_like(horizon, steps)).float()
    return {
        "rmse_final": float(rmse[:, -1].mean()),
        "rmse_mean": float(rmse.mean()),
        "rollout_seconds": elapsed,
        "oracle_updates": round(realised * steps * len(test_ics)),
        "error_horizon_mean": float(horizon.mean()),
        "oracle_fraction": realised,
        "policy": policy,
        "budget": budget,
    }


def run_lorenz(
    config: LorenzConfig | None = None,
    train_config: TrainConfig | None = None,
    members: int = 5,
    budgets: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 1.0),
    policies: tuple[str, ...] = ("surrogate", "random", "uncertainty", "exact"),
    out_dir: str | Path = "runs/lorenz",
    verbose: bool = True,
) -> dict:
    """Train a Lorenz-96 ensemble and evaluate oracle-scheduling policies."""
    config = config or LorenzConfig()
    train_config = train_config or TrainConfig(epochs=200, hidden=64, batch_size=1024)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lorenz_config.json").write_text(
        json.dumps(
            {
                "data": config.to_dict(),
                "train": asdict(train_config),
                "resolved_device": str(resolve_device(train_config.device)),
                "protocol": 2,
                "members": members,
                "budgets": list(budgets),
                "policies": list(policies),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    start = time.perf_counter()
    dataset = build_lorenz_dataset(config)
    data_seconds = time.perf_counter() - start
    start = time.perf_counter()
    ensemble, infos = train_lorenz_ensemble(dataset, train_config, members=members)
    train_seconds = time.perf_counter() - start
    if verbose:
        print(
            f"trained {members} Lorenz-96 surrogates; "
            f"best val loss={min(i['best_val_loss'] for i in infos):.4e}"
        )

    rows = []
    for policy in policies:
        if policy == "surrogate":
            pb: tuple[float, ...] = (0.0,)
        elif policy == "exact":
            pb = (1.0,)
        else:
            pb = budgets
        for budget in pb:
            m = evaluate_lorenz(ensemble, dataset, policy=policy, budget=budget, seed=config.seed)
            rows.append(m)
            if verbose:
                print(
                    f"{policy:12s} budget={budget:.2f} "
                    f"rmse_mean={m['rmse_mean']:.4f} "
                    f"horizon={m['error_horizon_mean']:6.1f} "
                    f"spent={m['oracle_fraction']:.3f}"
                )

    (out / "lorenz_results.json").write_text(
        json.dumps(
            {
                "config": config.to_dict(),
                "results": rows,
                "training": infos,
                "data_seconds": data_seconds,
                "train_seconds": train_seconds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"config": config.to_dict(), "results": rows}
