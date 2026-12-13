"""The Predictability Atlas experiment.

For each elementary rule we:

1. generate a deliberately limited observation set (sparse/mixed initial
   conditions, short trajectories);
2. train a small local surrogate on the observed transitions;
3. evaluate one-step accuracy, recovery of the 8-entry rule table, and
   autonomous rollout fidelity on held-out, distribution-shifted initial
   conditions;
4. measure exact rule/dynamical features and Wolfram class.

The result is a map of *where learned dynamics works*, not a claim that a
neural network replaces a known automaton.
"""

from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
import torch

from .classes import class_number, wolfram_class
from .data import DataConfig, build_dataset
from .eca import rule_number
from .features import dynamical_features, rule_features
from .models import TrainConfig
from .rollout import evaluate_model_on_dataset
from .train import train_surrogate


@dataclass
class AtlasConfig:
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    cell_tol: float = 0.05
    compute_dynamics: bool = True
    keep_models: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["protocol"] = 3
        d["data"]["boundary"] = self.data.boundary
        return d


@dataclass
class RuleResult:
    rule: int
    metrics: dict
    model: object | None = None


def run_rule(rule: int, config: AtlasConfig) -> RuleResult:
    dataset = build_dataset(rule, config.data)
    result = train_surrogate(dataset, config.train)
    test = evaluate_model_on_dataset(
        result.model,
        dataset,
        split="test",
        include_curves=False,
        cell_tol=config.cell_tol,
    )
    iid = evaluate_model_on_dataset(
        result.model,
        dataset,
        split="test_iid",
        include_curves=False,
        cell_tol=config.cell_tol,
    )
    # Compile the learned local map so later experiments can replay it without retraining.
    codes = torch.arange(8, device=next(result.model.parameters()).device)[:, None]
    triples = (codes >> codes.new_tensor([2, 1, 0])) & 1
    learned_rule = rule_number(result.model.predict(triples)[:, 1].cpu())
    row: dict = {
        "learned_rule": learned_rule,
        "rule": int(rule),
        "wolfram_class": wolfram_class(rule),
        "class_number": class_number(rule),
        **rule_features(rule),
        "coverage": dataset.coverage,
        "pattern_count": int((dataset.pattern_counts > 0).sum()),
        "train_seconds": result.train_seconds,
        "n_params": result.n_params,
        "best_val_loss": result.best_val_loss,
    }
    # Prefix OOD and IID metrics to keep the flat CSV unambiguous.
    for k, v in test.items():
        row[f"ood_{k}"] = v
    for k, v in iid.items():
        row[f"iid_{k}"] = v
    if config.compute_dynamics:
        row.update(
            dynamical_features(
                rule,
                length=128,
                n_ics=32,
                steps=128,
                seed=config.data.seed,
                boundary=config.data.boundary,
            )
        )
    return RuleResult(rule=rule, metrics=row, model=result.model if config.keep_models else None)


def _parse_rules(rules: str | list[int] | tuple[int, ...]) -> list[int]:
    if isinstance(rules, str):
        if rules.strip().lower() == "all":
            return list(range(256))
        rules = [int(part) for part in rules.split(",") if part.strip()]
    out = sorted({int(r) for r in rules})
    for r in out:
        if not 0 <= r <= 255:
            raise ValueError(f"rule out of range: {r}")
    return out


def run_atlas(
    rules: str | list[int] | tuple[int, ...] = "all",
    config: AtlasConfig | None = None,
    out_dir: str | Path = "runs/atlas",
    *,
    resume: bool = True,
    save_every: int = 8,
    verbose: bool = True,
) -> pd.DataFrame:
    config = config or AtlasConfig()
    rule_list = _parse_rules(rules)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "atlas.csv"
    config_path = out / "atlas_config.json"
    if not rule_list or save_every < 1:
        raise ValueError("provide rules and a positive save interval")
    if resume and csv_path.exists():
        if not config_path.exists() or json.loads(config_path.read_text()) != config.to_dict():
            raise ValueError("atlas protocol or configuration changed; choose a new output directory")
    if not resume and csv_path.exists():
        csv_path.replace(out / "atlas.previous.csv")
    config_path.write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")

    rows: list[dict] = []
    done: set[int] = set()
    if resume and csv_path.exists():
        old = pd.read_csv(csv_path)
        rows = old.to_dict(orient="records")
        done = {int(r) for r in old["rule"].tolist()}
        if verbose:
            print(f"resuming: {len(done)} rules already in {csv_path}")

    todo = [r for r in rule_list if r not in done]
    t0 = time.perf_counter()
    for i, rule in enumerate(todo, start=1):
        rr = run_rule(rule, config)
        rows.append(rr.metrics)
        if verbose:
            elapsed = time.perf_counter() - t0
            eta = elapsed / i * (len(todo) - i)
            m = rr.metrics
            print(
                f"[{i:3d}/{len(todo)}] rule {rule:3d} "
                f"class {m['wolfram_class']:>3s} "
                f"cov={m['coverage']:.2f} "
                f"ood_h={m['ood_error_horizon_mean']:6.1f} "
                f"iid_h={m['iid_error_horizon_mean']:6.1f} "
                f"table={m['ood_rule_table_accuracy']:.2f} "
                f"({elapsed:.1f}s, eta {eta:.0f}s)"
            )
        if rr.model is not None:
            del rr.model
        if i % save_every == 0 or i == len(todo):
            pd.DataFrame(rows).sort_values("rule").to_csv(csv_path, index=False)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df = pd.DataFrame(rows).sort_values("rule").reset_index(drop=True)
    df.to_csv(csv_path, index=False)
    return df
