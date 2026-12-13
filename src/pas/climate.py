"""Learn local Lorenz-96 laws and evaluate autonomous dynamics at unseen forcing."""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from .lorenz import lorenz_run


@dataclass(frozen=True)
class ClimateConfig:
    train: tuple[float, ...] = (4.0, 6.0, 8.0)
    test: tuple[float, ...] = (2.0, 3.0, 5.0, 7.0, 9.0, 10.0)
    seeds: tuple[int, ...] = (0, 1, 2)
    size: int = 40
    dt: float = 0.025
    spinup: int = 400
    train_steps: int = 300
    steps: int = 1200
    ridge: float = 1e-5
    tolerance: float = 1.0

    def __post_init__(self):
        for values in (self.train, self.test, self.seeds):
            if not values or len(set(values)) != len(values):
                raise ValueError("supply distinct values in each sweep list")
        if set(self.train) & set(self.test):
            raise ValueError("training and evaluation forcing must be disjoint")
        if min(self.steps, self.train_steps, self.size) < 4 or self.spinup < 0:
            raise ValueError("need at least four steps and sites, and nonnegative spinup")
        import math

        if (
            not all(
                map(math.isfinite, (*self.train, *self.test, self.dt, self.ridge, self.tolerance))
            )
            or min(self.dt, self.ridge, self.tolerance) <= 0
        ):
            raise ValueError("use finite forcing and positive dt, ridge and tolerance")


def reference(cfg, forces, seed, steps):
    f = torch.tensor(forces, dtype=torch.float64)[:, None]
    x = torch.randn(len(f), cfg.size, generator=torch.Generator().manual_seed(seed), dtype=f.dtype)
    path = lorenz_run(x, f, cfg.dt, cfg.spinup + steps)[:, cfg.spinup :]
    if not path.isfinite().all():
        raise FloatingPointError("reference integration failed, reduce dt")
    return path, f


# Same quadratic library for both fits. No simulator derivatives or labels at test F.
def features(x, f):
    z = torch.stack([x.roll(2, -1), x.roll(1, -1), x, x.roll(-1, -1), f.expand_as(x)], -1)
    return z


def fit(path, f, cfg, kind):
    if kind == "field":
        x = path[:, 1:-1]
        target = (path[:, 2:] - path[:, :-2]) / (2 * cfg.dt)
    elif kind == "increment":
        x = path[:, :-1]
        target = path[:, 1:] - x
    else:
        raise ValueError(kind)
    z = features(x, f[:, None]).reshape(-1, 5)
    i, j = torch.triu_indices(5, 5)
    design = torch.cat([torch.ones_like(z[:, :1]), z, z[:, i] * z[:, j]], 1)
    gram = design.T @ design
    weights = torch.linalg.solve(
        gram + cfg.ridge * torch.eye(len(gram), dtype=z.dtype), design.T @ target.flatten()
    )
    return weights


def simulate(initial, f, w, cfg, kind):
    # Evaluate the fitted polynomial as a quadratic form.
    q = w.new_zeros(5, 5)
    q[tuple(torch.triu_indices(5, 5))] = w[6:]

    def law(x):
        z = features(x, f)
        return w[0] + ((z @ q + w[1:6]) * z).sum(-1)

    x = initial
    out = []
    h = cfg.dt
    for _ in range(cfg.steps):
        if kind == "field":
            a = law(x)
            b = law(x + h * a / 2)
            c = law(x + h * b / 2)
            d = law(x + h * c)
            x = x + h * (a + 2 * b + 2 * c + d) / 6
        else:
            x = x + law(x)
        out.append(x)
    return torch.stack(out, 1)


def score(pred, truth, tolerance):
    """Score a single (time, space) path, excluding the shared initial frame."""
    rmse = (pred - truth).square().mean(-1).sqrt()
    failed = (~rmse.isfinite() | (rmse > tolerance)).nonzero()
    horizon = int(failed[0, 0]) if len(failed) else len(pred)
    row = dict(
        horizon=horizon,
        unstable=not bool(rmse.isfinite().all()),
        one_step_rmse=float(rmse[0]),
        reference_std=float(truth[len(truth) // 2 :].std()),
    )
    if row["unstable"]:
        return row
    p, t = pred[len(pred) // 2 :], truth[len(truth) // 2 :]

    def spectrum(x):
        power = torch.fft.rfft(x.contiguous(), dim=-1).abs().square().mean(0)
        power[1 : (-1 if x.shape[-1] % 2 == 0 else None)] *= 2
        return power / power.sum().clamp_min(1e-20)

    return dict(
        **row,
        final_rmse=float(rmse[-1]),
        predicted_std=float(p.std()),
        mean_error=float((p.mean() - t.mean()).abs()),
        marginal_w1=float((p.flatten().sort().values - t.flatten().sort().values).abs().mean()),
        spectrum_tv=float((spectrum(p) - spectrum(t)).abs().sum() / 2),
        tail_rate_error=float(
            ((p > t.quantile(0.99)).double().mean() - (t > t.quantile(0.99)).double().mean()).abs()
        ),
    )


@torch.no_grad()
def run_climate(cfg: ClimateConfig, out_dir: str | Path):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, costs, models = [], [], {}
    for seed in cfg.seeds:
        start = perf_counter()
        train, f = reference(cfg, cfg.train, 2 * seed, cfg.train_steps)
        train_time = perf_counter() - start
        start = perf_counter()
        test, g = reference(cfg, cfg.test, 2 * seed + 1, cfg.steps)
        test_time = perf_counter() - start
        models[seed] = {}
        for kind in ("persistence", "increment", "field"):
            start = perf_counter()
            if kind != "persistence":
                w = fit(train, f, cfg, kind)
                models[seed][kind] = w.tolist()
            fit_time = perf_counter() - start
            start = perf_counter()
            pred = (
                test[:, :1].expand_as(test[:, 1:])
                if kind == "persistence"
                else simulate(test[:, 0], g, w, cfg, kind)
            )
            costs.append(
                dict(
                    seed=seed,
                    model=kind,
                    fit_seconds=fit_time,
                    rollout_seconds=perf_counter() - start,
                    shared_train_data_seconds=train_time,
                    shared_reference_seconds=test_time,
                )
            )
            for force, p, t in zip(cfg.test, pred, test[:, 1:]):
                split = (
                    "interpolation" if min(cfg.train) < force < max(cfg.train) else "extrapolation"
                )
                rows.append(
                    dict(
                        seed=seed,
                        model=kind,
                        forcing=force,
                        split=split,
                        **score(p, t, cfg.tolerance),
                    )
                )
    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["model", "forcing", "split"])
        .agg(
            trials=("seed", "size"),
            failures=("unstable", "sum"),
            horizon=("horizon", "mean"),
            horizon_sd=("horizon", "std"),
            marginal_w1=("marginal_w1", "mean"),
            marginal_w1_sd=("marginal_w1", "std"),
            spectrum_tv=("spectrum_tv", "mean"),
            tail_rate_error=("tail_rate_error", "mean"),
            reference_std=("reference_std", "mean"),
            predicted_std=("predicted_std", "mean"),
        )
        .reset_index()
    )
    df.to_csv(out / "trials.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(costs).to_csv(out / "timings.csv", index=False)
    (out / "study.json").write_text(
        json.dumps(
            dict(
                protocol=1,
                config=asdict(cfg),
                torch=torch.__version__,
                python=platform.python_version(),
                threads=torch.get_num_threads(),
                device="cpu",
                dtype="float64",
                coefficients=models,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    plot(summary, cfg, out)
    return summary


def plot(summary, cfg, out):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 4.4), layout="constrained")
    axes = fig.subplots(1, 3)
    fig.suptitle(
        f"Lorenz-96   /   Unseen forcing   ·   {len(cfg.seeds)} seeds   ·   shaded training range",
        fontsize=15,
    )
    for ax, key, title in zip(
        axes,
        ("horizon", "marginal_w1", "spectrum_tv"),
        ("Valid steps ↑", "Marginal Wasserstein distance ↓", "Spatial spectrum distance ↓"),
    ):
        ax.axvspan(min(cfg.train), max(cfg.train), color="#e7edf3")
        for (name, data), color in zip(summary.groupby("model"), ("#037d77", "#d15b31", "#535a83")):
            ax.plot(data.forcing, data[key], ".-", label=name, color=color, lw=2, ms=9)
        ax.set(title=title, xlabel="Forcing F", ylim=(0, None))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.savefig(out / "climate.png", dpi=150)
