"""Matched-label experiment for the cost of delayed rule identification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .data import DataConfig, make_initial_states


def codes(x, boundary):
    left, right = np.roll(x, 1, -1), np.roll(x, -1, -1)
    if boundary in {"fixed", "zero"}:
        left[..., 0] = right[..., -1] = 0
    elif boundary != "periodic":
        raise ValueError(boundary)
    return 4 * left + 2 * x + right


def observed_bits(rules, initial, steps, boundary):
    """Pack training input support into one byte per rule."""
    support = np.zeros(len(rules), dtype=np.uint8)
    x = np.broadcast_to(initial, (len(rules), *initial.shape))
    for _ in range(steps):
        c = codes(x, boundary)
        support |= np.bitwise_or.reduce(np.uint8(1) << c, axis=(1, 2))
        x = (rules[:, None, None] >> c) & 1
    return support


def initial_states(data, training, seed):
    return (
        make_initial_states(
            data.train_ics if training else data.test_ics,
            data.length,
            p=data.p_train if training else data.p_test,
            kind=data.kind_train if training else data.kind_test,
            seed=seed,
        )
        .numpy()
        .astype(np.uint8)
    )


def replay(rules, learned, support, initial, steps, delays, boundary):
    """Same missing bits for all delays. No reset when the responses arrive."""
    if any(d < 0 or d >= steps for d in delays) or len(set(delays)) != len(delays):
        raise ValueError("delays must be distinct and in [0, test_steps)")
    if not delays or 0 not in delays:
        raise ValueError("include delay zero as a control")
    # A memorization baseline always uses observed labels. The raw neural
    # baseline independently checks the exported decision table.
    base = (learned & ~support) | (rules & support)
    policies = ["neural", "memory", *(f"delay_{d}" for d in delays)]
    maps = np.stack([learned, base, *[base.copy() for _ in delays]])
    shape = (len(policies), len(rules), *initial.shape)
    x = np.broadcast_to(initial, shape)
    truth = np.broadcast_to(initial, shape[1:])
    errors = np.empty((steps, *shape[:2]), dtype=float)
    density = np.empty_like(errors)
    for t in range(steps):
        for j, d in enumerate(delays):
            if t == d:
                # One new label per unseen neighbourhood. All later lookups are free.
                maps[j + 2] = (base & support) | (rules & ~support)
        x = (maps[:, :, None, None] >> codes(x, boundary)) & 1
        truth = (rules[:, None, None] >> codes(truth, boundary)) & 1
        errors[t] = (x != truth).mean(axis=(-2, -1))
        density[t] = np.abs(x.mean(-1) - truth.mean(-1)).mean(-1)
    rows = []
    for j, name in enumerate(policies):
        delay = delays[j - 2] if j >= 2 else None
        start = delay or 0
        rows.append(
            pd.DataFrame(
                dict(
                    rule=rules,
                    policy=name,
                    queries=[8 - int(m).bit_count() if j >= 2 else 0 for m in support],
                    accuracy=1 - errors[:, j].mean(0),
                    final_accuracy=1 - errors[-1, j],
                    post_accuracy=1 - errors[start:, j].mean(0),
                    density_mae=density[:, j].mean(0),
                    exact_path=(errors[:, j] == 0).all(0),
                    exact_final=errors[-1, j] == 0,
                )
            )
        )
    return pd.concat(rows, ignore_index=True)


def run_delay(atlas_dir, out_dir, delays=(0, 1, 2, 4, 8, 16, 32), seeds=(0, 1, 2)):
    source, out = Path(atlas_dir), Path(out_dir)
    config = json.loads((source / "atlas_config.json").read_text())
    data = DataConfig(**config["data"])
    path = source / "atlas.csv"
    frame = pd.read_csv(path)
    if config.get("protocol") != 3 or "learned_rule" not in frame:
        raise ValueError("regenerate atlas with protocol 3")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("provide distinct test seeds")
    for col in ("rule", "learned_rule"):
        if not frame[col].isin(range(256)).all():
            raise ValueError(f"invalid {col}")
    if frame.rule.duplicated().any() or frame.empty:
        raise ValueError("expected one row per rule")
    rules, learned = (frame[k].to_numpy(dtype=np.uint8) for k in ("rule", "learned_rule"))
    support = observed_bits(
        rules, initial_states(data, True, data.seed + 11), data.train_steps, data.boundary
    )
    missing = np.array([8 - int(m).bit_count() for m in support])
    if not np.array_equal(8 - missing, frame.pattern_count):
        raise ValueError("training support disagrees with atlas")
    trials = []
    for seed in seeds:
        x = initial_states(data, False, seed + 20011)
        trial = replay(rules, learned, support, x, data.test_steps, delays, data.boundary)
        if seed == data.seed and not np.allclose(
            trial.loc[trial.policy == "neural", "accuracy"],
            frame.ood_cell_accuracy_mean,
            atol=1e-6,
            rtol=0,
        ):
            raise ValueError("compiled neural replay disagrees with atlas")
        trial["seed"] = seed
        trial["missing"] = np.tile(missing, 2 + len(delays))
        trials.append(trial)
    df = pd.concat(trials, ignore_index=True)
    summary = (
        df.groupby(["policy", "seed"], sort=False)
        .agg(
            rules=("rule", "size"),
            queries=("queries", "sum"),
            accuracy=("accuracy", "mean"),
            final_accuracy=("final_accuracy", "mean"),
            post_accuracy=("post_accuracy", "mean"),
            density_mae=("density_mae", "mean"),
            exact_paths=("exact_path", "sum"),
            exact_final=("exact_final", "sum"),
        )
        .reset_index()
    )
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "trials.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    (out / "experiment.json").write_text(
        json.dumps(
            dict(
                delays=delays,
                seeds=seeds,
                atlas_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                atlas_config=config,
            ),
            indent=2,
        )
    )
    plot(df, delays, out)
    payload = {
        "steps": data.test_steps,
        "periodic": data.boundary == "periodic",
        "initial": initial_states(data, False, data.seed + 20011).tolist(),
        "rules": {
            int(rule): [int(model), int(mask), float(acc)]
            for rule, model, mask, acc in zip(
                rules, learned, support, frame.ood_cell_accuracy_mean
            )
        },
    }
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
    (out / "explorer.html").write_text(
        template.replace("__ATLAS_JSON__", json.dumps(payload, allow_nan=False)), encoding="utf-8"
    )
    return summary


def plot(df, delays, out):
    fig = Figure(figsize=(10, 4), layout="constrained")
    axes = fig.subplots(1, 2)
    order = [f"delay_{d}" for d in sorted(delays)]
    for ax, key, title in zip(
        axes,
        ("final_accuracy", "exact_final"),
        ("Correct cells at final step", "Rules with every final cell correct"),
    ):
        for subset, color, label in [
            (df, "#10645b", "All rules"),
            (df[df.missing > 0], "#bd4a26", "Incomplete training coverage"),
        ]:
            if subset.empty:
                continue
            samples = subset.groupby(["policy", "seed"])[key].mean().unstack().loc[order] * 100
            ax.plot(range(len(order)), samples.mean(axis=1), "o-", color=color, label=label)
            ax.fill_between(
                range(len(order)), samples.min(axis=1), samples.max(axis=1), color=color, alpha=0.2
            )
        ax.set_xticks(range(len(order)), sorted(delays))
        ax.set(
            title=title,
            xlabel="Steps before missing labels arrive",
            ylabel="Percent",
            ylim=(0, 104),
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False, loc="lower left")
    fig.savefig(out / "delay.png", dpi=160)
