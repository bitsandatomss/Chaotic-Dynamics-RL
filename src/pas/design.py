"""Exact Bayesian experiment design for a deterministic eight-bit rule family."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .data import DataConfig
from .delay import codes, initial_states, observed_bits

RULES = np.arange(256, dtype=np.uint8)


def futures(initial, steps, boundary):
    """Forecast per-sample population density under every possible hypothesis."""
    x = np.broadcast_to(initial, (256, *initial.shape))
    density = np.empty((256, steps, len(initial)))
    for t in range(steps):
        x = (RULES[:, None, None] >> codes(x, boundary)) & 1
        density[:, t] = x.mean(-1)
    return density.reshape(256, -1)


def select_query(candidates, predictions, frequency, policy, rng):
    """Select without access to the latent rule or the future observations."""
    bits = ((candidates[:, None] >> np.arange(8)) & 1).astype(float)
    unknown = np.flatnonzero(bits.max(0) != bits.min(0))
    if not len(unknown):
        raise ValueError("no unidentified bits")
    if policy == "random":
        return int(rng.choice(unknown))
    if policy == "frequency":
        return int(unknown[frequency[unknown].argmax()])
    if policy != "variance":
        raise ValueError(policy)
    # Candidates form a uniform Boolean subcube. Each unknown bit splits it
    # in half. The between-group variance equals squared covariance with ±1.
    contrast = (2 * bits[:, unknown] - 1).T @ predictions[candidates] / len(candidates)
    gain = np.mean(contrast**2, axis=1)
    return int(unknown[gain.argmax()])


def probe(rule, mask, predictions, frequency, policy, rng):
    """Observe one new bit at a time and stop as soon as the rule is unique."""
    candidates = RULES[(RULES & mask) == (rule & mask)]
    history = []
    while True:
        pred = predictions[candidates].mean(0)
        history.append(
            dict(
                rule=rule,
                policy=policy,
                budget=len(history),
                remaining=len(candidates),
                mse=float(np.mean((pred - predictions[rule]) ** 2)),
                expected_mse=float(np.mean((predictions[candidates] - pred) ** 2)),
            )
        )
        if len(candidates) == 1:
            return history
        bit = select_query(candidates, predictions, frequency, policy, rng)
        history[-1]["next_bit"] = bit
        answer = (rule >> bit) & 1
        candidates = candidates[((candidates >> bit) & 1) == answer]


def run_design(out_dir, seeds=(0, 1, 2), data=None):
    """Average over the entire rule family with shared held-out initial states."""
    data = data or DataConfig(train_ics=1, train_steps=8, test_steps=64, test_ics=16)
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("provide distinct nonnegative seeds")
    out = Path(out_dir)
    out.mkdir(exist_ok=True, parents=True)
    support = observed_bits(
        RULES, initial_states(data, True, data.seed + 11), data.train_steps, data.boundary
    )
    rows = []
    costs = []
    for seed in seeds:
        start = perf_counter()
        x = initial_states(data, False, seed + 20011)
        predictions = futures(x, data.test_steps, data.boundary)
        frequency = np.bincount(codes(x, data.boundary).ravel(), minlength=8)
        shared = perf_counter() - start
        for policy in ("random", "frequency", "variance"):
            start = perf_counter()
            for rule, mask in enumerate(support):
                history = probe(
                    rule,
                    int(mask),
                    predictions,
                    frequency,
                    policy,
                    # Identical evidence must give identical random decisions.
                    np.random.default_rng([seed, int(mask), rule & int(mask)]),
                )
                for row in history:
                    rows.append(dict(seed=seed, **row))
            costs.append(
                dict(
                    seed=seed,
                    policy=policy,
                    shared_future_seconds=shared,
                    policy_seconds=perf_counter() - start,
                )
            )
    trials = pd.DataFrame(rows)
    # Solved rules contribute zero at larger caps. Keep the denominator fixed.
    summary = (
        trials.groupby(["policy", "seed", "budget"])
        .agg(
            mse=("mse", "sum"),
            expected_mse=("expected_mse", "sum"),
            unresolved=("remaining", lambda s: int((s > 1).sum())),
        )
        .reset_index()
    )
    summary[["mse", "expected_mse"]] /= len(RULES)
    summary["rmse"] = np.sqrt(summary.mse)
    summary["queries"] = summary.groupby(["policy", "seed"]).unresolved.transform(
        lambda s: s.shift(fill_value=0).cumsum()
    )
    trials.to_csv(out / "trials.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(costs).to_csv(out / "timings.csv", index=False)
    (out / "design.json").write_text(
        json.dumps(
            dict(
                protocol=1,
                data=data.to_dict(),
                seeds=seeds,
                hypothesis_cell_updates_per_seed=len(RULES)
                * data.test_steps
                * data.test_ics
                * data.length,
            ),
            indent=2,
        )
    )
    fig = Figure(figsize=(7.8, 4.3), layout="constrained")
    ax = fig.subplots()
    for policy, color in zip(
        ("random", "frequency", "variance"), ("#666080", "#c85b28", "#007369")
    ):
        part = summary[summary.policy == policy].pivot(
            index="budget", columns="seed", values="rmse"
        )
        ax.plot(part.index, part.mean(axis=1), "o-", label=policy, color=color, lw=2)
        ax.fill_between(part.index, part.min(axis=1), part.max(axis=1), alpha=0.15, color=color)
    ax.set(
        title="Forecasting population density across 256 rules",
        xlabel="Maximum additional labels per rule",
        ylabel="Density RMSE",
        ylim=(0, None),
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(out / "design.png", dpi=160)
    return summary
