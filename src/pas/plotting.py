"""Figures for the atlas, hybrid scheduler and Lorenz experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .atlas import AtlasConfig
from .data import build_dataset
from .eca import run
from .rollout import evaluate_rollout, rollout
from .train import train_surrogate

CLASS_COLORS = {"I": "#4C72B0", "II": "#55A868", "III": "#C44E52", "IV": "#8172B2"}


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _jitter(n: int, width: float = 0.08, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-width, width, n)


def plot_class_horizons(df: pd.DataFrame, out_dir: str | Path) -> None:
    out = Path(out_dir)
    classes = ["I", "II", "III", "IV"]
    # Restrict to incomplete-coverage rules: full-coverage rules are all
    # recoverable, so including them would make class IV look easy simply
    # because class-IV dynamics visit more local patterns.
    sub = df[df["coverage"] < 1]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    specs = [
        ("ood_cell_accuracy_mean", "OOD mean rollout accuracy"),
        ("ood_one_step_accuracy", "OOD one-step accuracy"),
        ("ood_rule_table_accuracy", "Recovered local rule (accuracy)"),
    ]
    for ax, (col, label) in zip(axes, specs):
        data = [sub.loc[sub["wolfram_class"] == c, col].to_numpy() for c in classes]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False)
        for patch, c in zip(bp["boxes"], classes):
            patch.set_facecolor(CLASS_COLORS[c])
            patch.set_alpha(0.55)
        for i, (vals, c) in enumerate(zip(data, classes), start=1):
            ax.scatter(i + _jitter(len(vals)), vals, s=13, color=CLASS_COLORS[c], alpha=0.8)
        ax.set_xticks(range(1, 5), [f"Class {c}\n(n={len(d)})" for c, d in zip(classes, data)])
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Extrapolation by Wolfram class, restricted to incomplete local coverage", y=1.03)
    _save(fig, out / "class_horizons.png")


def plot_coverage(df: pd.DataFrame, out_dir: str | Path) -> None:
    out = Path(out_dir)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), sharey=True)
    for ax, col, title in [
        (axes[0], "ood_cell_accuracy_mean", "Distribution-shifted test (p=0.5)"),
        (axes[1], "iid_cell_accuracy_mean", "IID test (same sparse distribution)"),
    ]:
        for cls in ["I", "II", "III", "IV"]:
            sub = df[df["wolfram_class"] == cls]
            ax.scatter(
                sub["coverage"] + _jitter(len(sub), 0.012),
                sub[col],
                s=22,
                alpha=0.75,
                color=CLASS_COLORS[cls],
                label=f"Class {cls}",
            )
        rho = df[["coverage", col]].corr(method="spearman").iloc[0, 1]
        ax.set_xlabel("Fraction of the 8 local neighbourhoods observed")
        ax.set_ylabel("Mean rollout cell accuracy")
        ax.set_title(f"{title}\nSpearman rho = {rho:.2f}")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Observation coverage is the dominant limit on extrapolation", y=1.03)
    _save(fig, out / "coverage_vs_accuracy.png")


def plot_spectral(df: pd.DataFrame, out_dir: str | Path) -> None:
    out = Path(out_dir)
    sub = df[df["coverage"] < 1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, xcol, xlabel in [
        (axes[0], "low_degree_weight", "Low-degree Fourier weight (W0 + W1)"),
        (axes[1], "spatial_entropy", "Exact spatial entropy (bits/cell)"),
    ]:
        for cls in ["I", "II", "III", "IV"]:
            part = sub[sub["wolfram_class"] == cls]
            ax.scatter(
                part[xcol],
                part["ood_cell_accuracy_mean"],
                s=24,
                alpha=0.8,
                color=CLASS_COLORS[cls],
                label=f"Class {cls}",
            )
        rho = sub[[xcol, "ood_cell_accuracy_mean"]].corr(method="spearman").iloc[0, 1]
        ax.set_xlabel(xlabel)
        ax.set_ylabel("OOD mean rollout accuracy")
        ax.set_title(f"Spearman rho = {rho:.2f}")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Conditional on incomplete coverage, simpler / calmer rules extrapolate better", y=1.03
    )
    _save(fig, out / "spectral_learnability.png")


def plot_heatmap(df: pd.DataFrame, out_dir: str | Path) -> None:
    out = Path(out_dir)
    vals = np.full(256, np.nan)
    for _, row in df.iterrows():
        vals[int(row["rule"])] = row["ood_cell_accuracy_mean"]
    grid = vals.reshape(16, 16)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(grid, cmap="magma", interpolation="nearest", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(0, 16, 2), range(0, 16, 2))
    ax.set_yticks(range(0, 16, 2), [f"{r * 16}" for r in range(0, 16, 2)])
    ax.set_xlabel("low nibble")
    ax.set_ylabel("high nibble (rule = 16*row + col)")
    ax.set_title("OOD mean rollout accuracy of every elementary rule")
    for r in [0, 30, 54, 90, 110, 150, 184, 255]:
        row, col = divmod(r, 16)
        ax.text(col, row, str(r), ha="center", va="center", color="white", fontsize=6.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("mean rollout cell accuracy")
    _save(fig, out / "atlas_heatmap.png")


def plot_correlations(df: pd.DataFrame, out_dir: str | Path) -> None:
    out = Path(out_dir)
    sub = df[df["coverage"] < 1]
    features = [
        "coverage",
        "low_degree_weight",
        "fourier_degree",
        "average_sensitivity",
        "anf_degree",
        "lambda",
        "activity",
        "spatial_entropy",
        "compressibility",
        "damage_slope",
        "density_std",
        "class_number",
    ]
    features = [f for f in features if f in sub.columns]
    targets = ["ood_cell_accuracy_mean", "ood_rule_table_accuracy"]
    labels = ["OOD rollout accuracy", "local-rule recovery"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, target, label in zip(axes, targets, labels):
        corrs = []
        for f in features:
            corrs.append(sub[[f, target]].corr(method="spearman").iloc[0, 1])
        order = np.argsort(corrs)
        ax.barh(np.array(features)[order], np.array(corrs)[order], color="#4C72B0")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlim(-1, 1)
        ax.set_xlabel(f"Spearman correlation with {label}")
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_title("Partial-coverage rules: what predicts extrapolation?")
    axes[1].set_title("Partial-coverage rules: what predicts rule recovery?")
    _save(fig, out / "feature_correlations.png")


def plot_examples(
    rules: list[int],
    config: AtlasConfig,
    out_dir: str | Path,
    *,
    learned: dict[int, int] | None = None,
) -> None:
    out = Path(out_dir)
    n = len(rules)
    fig, axes = plt.subplots(n, 2, figsize=(8.2, 2.1 * n), squeeze=False)
    for row, rule in enumerate(rules):
        dataset = build_dataset(rule, config.data)
        steps = config.data.test_steps
        initial = dataset.test[:, 0]
        exact = dataset.test
        if learned is not None:
            pred = run(initial, learned[rule], steps, dataset.boundary)
        else:
            model = train_surrogate(dataset, config.train).model
            pred = rollout(model, initial.to(next(model.parameters()).device), steps)
        m = evaluate_rollout(pred, exact.to(pred.device), cell_tol=config.cell_tol)
        axes[row, 0].imshow(
            exact[0].cpu().numpy(), aspect="auto", cmap="binary", interpolation="nearest"
        )
        axes[row, 0].set_title(f"Rule {rule} exact", fontsize=9)
        axes[row, 1].imshow(
            pred[0].cpu().numpy(), aspect="auto", cmap="binary", interpolation="nearest"
        )
        axes[row, 1].set_title(f"surrogate (err horizon {m['error_horizon_mean']:.0f})", fontsize=9)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Exact vs learned rollout from an unseen initial condition", y=1.0)
    fig.tight_layout()
    _save(fig, out / "examples.png")


POLICY_STYLE = {
    "surrogate": ("#222222", "o", "-"),
    "random": ("#999999", "s", "--"),
    "uncertainty": ("#4C72B0", "^", "-"),
    "cell_uncertainty": ("#DD8452", "D", "-"),
    "hybrid": ("#55A868", "P", "-"),
    "cache": ("#087E8B", "D", "--"),
    "exact": ("#C44E52", "*", ":"),
}


def plot_hybrid_curves(df: pd.DataFrame, out_dir: str | Path) -> None:
    out = Path(out_dir)
    rules = sorted(df["rule"].unique())
    ncols = min(4, len(rules))
    nrows = int(np.ceil(len(rules) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.0 * nrows), squeeze=False)
    for ax, rule in zip(axes.ravel(), rules):
        sub = df[df["rule"] == rule]
        for policy, (color, marker, ls) in POLICY_STYLE.items():
            part = sub[sub["policy"] == policy].sort_values("budget")
            if part.empty:
                continue
            ax.plot(
                part["budget"],
                part["cell_accuracy_mean"],
                marker=marker,
                color=color,
                ls=ls,
                lw=1.5,
                ms=4,
                label=policy,
            )
        ax.set_title(f"rule {rule}", fontsize=9)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(0.45, 1.01)
        ax.grid(alpha=0.25)
    for ax in axes.ravel()[len(rules) :]:
        ax.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=8)
    fig.suptitle("Accuracy vs per-step exact-oracle budget, selected rules", y=1.0)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    _save(fig, out / "hybrid_curves.png")


def plot_hybrid_summary(df: pd.DataFrame, out_dir: str | Path) -> None:
    out = Path(out_dir)
    base = (
        df[df["policy"] == "surrogate"][["rule", "cell_accuracy_mean"]]
        .rename(columns={"cell_accuracy_mean": "base"})
        .drop_duplicates("rule")
    )
    merged = df.merge(base, on="rule", how="left")
    denom = (1.0 - merged["base"]).clip(lower=1e-6)
    merged["normalised_gain"] = (merged["cell_accuracy_mean"] - merged["base"]) / denom
    # Rules already solved by the surrogate have no headroom and would make the
    # normalised average look artificially low.
    merged = merged[merged["base"] < 0.95]
    if merged.empty:
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.axis("off")
        ax.text(0.5, 0.5, "No surrogate baseline below 95% accuracy in this run.",
                ha="center", va="center")
        _save(fig, out / "hybrid_summary.png")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))
    ax = axes[0]
    for policy, (color, marker, ls) in POLICY_STYLE.items():
        part = (
            merged[merged["policy"] == policy]
            .groupby("budget")["normalised_gain"]
            .agg(["mean", "std"])
            .reset_index()
        )
        if part.empty:
            continue
        ax.plot(
            part["budget"],
            part["mean"],
            marker=marker,
            color=color,
            ls=ls,
            label=policy,
        )
        ax.fill_between(
            part["budget"],
            part["mean"] - part["std"].fillna(0),
            part["mean"] + part["std"].fillna(0),
            color=color,
            alpha=0.12,
        )
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Per-step oracle budget")
    ax.set_ylabel("Normalised accuracy gain over surrogate")
    ax.set_title("How much of the achievable accuracy is recovered?")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    budget = 0.1
    closest = min(merged["budget"].unique(), key=lambda b: abs(float(b) - budget))
    near = merged[merged["budget"] == closest]
    pivot = near.pivot_table(
        index="rule", columns="policy", values="cell_accuracy_mean", aggfunc="mean"
    )
    policies = [p for p in POLICY_STYLE if p in pivot.columns]
    pivot = pivot[policies]
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="magma", vmin=0.45, vmax=1.0)
    ax.set_xticks(range(len(policies)), policies, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(pivot)), [str(r) for r in pivot.index], fontsize=8)
    ax.set_ylabel("rule")
    ax.set_title(f"Mean cell accuracy at budget {closest:.0%}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    _save(fig, out / "hybrid_summary.png")


def make_hybrid_figures(df: pd.DataFrame, out_dir: str | Path) -> None:
    plot_hybrid_curves(df, out_dir)
    plot_hybrid_summary(df, out_dir)


def make_atlas_figures(
    df: pd.DataFrame,
    out_dir: str | Path,
    *,
    example_rules: list[int] | None = None,
    example_config: AtlasConfig | None = None,
) -> None:
    out = Path(out_dir)
    plot_class_horizons(df, out)
    plot_coverage(df, out)
    if "spatial_entropy" in df:
        plot_spectral(df, out)
    plot_heatmap(df, out)
    plot_correlations(df, out)
    if example_rules:
        selected = [rule for rule in example_rules if rule in set(df.rule)]
        learned = dict(zip(df.rule, df.learned_rule)) if "learned_rule" in df else None
        if selected:
            plot_examples(selected, example_config or AtlasConfig(), out, learned=learned)
