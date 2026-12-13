"""Evaluate the same learned rules on periodic rings of different lengths."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .data import DataConfig
from .delay import initial_states, observed_bits, replay


def sweep(source, output, widths=(63, 64, 65, 96, 127, 128, 129), seeds=(0, 1, 2)):
    source, output = Path(source), Path(output)
    cfg = DataConfig(**json.loads((source / "atlas_config.json").read_text())["data"])
    if cfg.boundary != "periodic" or min(widths) < 3 or len(set(widths)) != len(widths):
        raise ValueError("use distinct periodic ring lengths of at least three")
    atlas = pd.read_csv(source / "atlas.csv")
    rules = atlas.rule.to_numpy(dtype="uint8")
    learned = atlas.learned_rule.to_numpy(dtype="uint8")
    support = observed_bits(
        rules, initial_states(cfg, True, cfg.seed + 11), cfg.train_steps, cfg.boundary
    )
    rows = []
    for seed in seeds:
        # Use a common prefix for every test state at each length.
        x = initial_states(replace(cfg, length=max(widths)), False, seed + 20011)
        for width in widths:
            trial = replay(
                rules, learned, support, x[:, :width], cfg.test_steps, (0, 1), cfg.boundary
            )
            trial["width"] = width
            trial["seed"] = seed
            rows.append(trial)
    df = pd.concat(rows, ignore_index=True)
    summary = (
        df.groupby(["policy", "width"])
        .agg(
            trials=("rule", "size"),
            accuracy=("accuracy", "mean"),
            final_accuracy=("final_accuracy", "mean"),
            exact_final_rate=("exact_final", "mean"),
            exact_path_rate=("exact_path", "mean"),
        )
        .reset_index()
    )
    output.mkdir(parents=True, exist_ok=True)
    df.to_csv(output / "trials.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", default="docs/atlas-v3")
    parser.add_argument("--out", default="runs/widths")
    args = parser.parse_args()
    results = sweep(args.atlas, args.out)
    print(
        results.query("rule == 90 and policy == 'delay_1'")
        .groupby("width")[["accuracy", "final_accuracy"]]
        .mean()
    )
