"""Adaptive exact-oracle scheduling for learned ECA surrogates.

The exact simulator is treated as an expensive oracle.  At every rollout step
we may spend a fixed per-step budget on exact cell updates:

* ``surrogate``: never query the oracle;
* ``random``: spend the budget on random cells;
* ``uncertainty``: query whole states whose ensemble disagreement is largest;
* ``cell_uncertainty``: query the individual cells with largest disagreement;
* ``hybrid``: split the budget between whole-state and cell-level queries;
* ``exact``: query every cell.

The cache policy reuses deterministic labels across the batch. Its unit of
cost is one new label. Always compare realised fractions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch

from .data import DataConfig, RuleDataset, build_dataset
from .eca import neighbours, run, step
from .models import Ensemble, TrainConfig
from .rollout import evaluate_rollout
from .train import train_ensemble


def _hybrid_data() -> DataConfig:
    return DataConfig(
        length=64,
        train_ics=1,
        val_ics=1,
        test_ics=16,
        train_steps=8,
        test_steps=64,
        p_train=0.1,
        p_test=0.5,
        kind_train="mixture",
        kind_test="bernoulli",
    )


@dataclass
class HybridConfig:
    data: DataConfig = field(default_factory=_hybrid_data)
    train: TrainConfig = field(default_factory=lambda: TrainConfig(epochs=300, batch_size=512))
    members: int = 5
    budgets: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.4, 1.0)
    policies: tuple[str, ...] = (
        "surrogate",
        "random",
        "uncertainty",
        "cell_uncertainty",
        "hybrid",
        "exact",
    )
    split: str = "test"
    cell_tol: float = 0.05

    def to_dict(self) -> dict:
        d = {
            "protocol": 2,
            "data": self.data.to_dict(),
            "train": {
                "epochs": self.train.epochs,
                "batch_size": self.train.batch_size,
                "lr": self.train.lr,
                "weight_decay": self.train.weight_decay,
                "hidden": self.train.hidden,
                "activation": self.train.activation,
                "seed": self.train.seed,
                "device": self.train.device,
            },
            "members": self.members,
            "budgets": list(self.budgets),
            "policies": list(self.policies),
            "split": self.split,
            "cell_tol": self.cell_tol,
        }
        return d


@dataclass
class HybridResult:
    rule: int
    policy: str
    budget: float
    metrics: dict
    model: Ensemble | None = None


def _topk_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Boolean mask selecting the k largest entries; ties broken arbitrarily."""
    flat = scores.reshape(-1)
    k = max(0, min(int(k), flat.numel()))
    mask = torch.zeros_like(flat, dtype=torch.bool)
    if k:
        idx = torch.topk(flat, k, largest=True, sorted=False).indices
        mask[idx] = True
    return mask.reshape(scores.shape)


def query_labels(rule: int, codes: torch.Tensor) -> torch.Tensor:
    """Evaluate just the selected local transitions."""
    return (rule >> codes) & 1


@torch.no_grad()
def rollout_policy(
    ensemble: Ensemble,
    rule: int,
    initial: torch.Tensor,
    steps: int,
    *,
    policy: str,
    budget: float,
    boundary: str = "periodic",
    generator: torch.Generator | None = None,
    training: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Roll out with a per-step oracle budget.

    Budget is measured in cell queries: ``budget=0.1`` means that, on average,
    10% of the cells are updated by the exact rule at each step.  A whole-state
    query costs ``length`` cell queries.

    Returns ``(trajectory, realised_oracle_fraction)``.
    """
    if not 0.0 <= budget <= 1.0:
        raise ValueError("budget must be in [0, 1]")
    x = initial.to(torch.bool)
    n, length = x.shape
    out = [x]
    spent = 0
    possible = n * length * max(steps, 1)

    if policy not in {
        "surrogate",
        "exact",
        "random",
        "uncertainty",
        "cell_uncertainty",
        "hybrid",
        "cache",
    }:
        raise ValueError(f"unknown policy {policy!r}")
    cache = torch.full((8,), -1, device=x.device, dtype=torch.long)
    if policy == "cache" and training is not None:
        codes = neighbours(training[:, :-1].to(x.device), boundary)
        cache[codes] = training[:, 1:].to(device=x.device, dtype=torch.long)
    for t in range(1, steps + 1):
        capacity = int(budget * (n * length * t)) - spent
        if policy == "uncertainty":
            capacity = (int(budget * (n * t)) * length) - spent
        if policy == "exact" or (capacity == n * length and policy not in {"cache", "surrogate"}):
            x = step(x, rule, boundary)
            spent += n * length
        elif policy == "cache":
            codes = neighbours(x, boundary)
            counts = torch.bincount(codes.flatten(), minlength=8)
            unknown = ((cache < 0) & (counts > 0)).nonzero().flatten()
            query = unknown[counts[unknown].argsort(descending=True)[:capacity]]
            if query.numel():
                cache[query] = query_labels(rule, query)
                spent += query.numel()
            labels = cache[codes]
            x = (
                torch.where(labels < 0, ensemble.stats(x)["pred"], labels.bool())
                if (labels < 0).any()
                else labels.bool()
            )
        else:
            stats = ensemble.stats(x)
            nxt = stats["pred"].clone()
            if policy != "surrogate" and capacity:
                if policy == "random":
                    scores = torch.rand(x.shape, device=x.device, generator=generator)
                else:
                    scores = stats["std"]
                states = 0
                if policy == "uncertainty":
                    states = capacity // length
                elif policy == "hybrid":
                    states = capacity // (2 * length)
                mask = _topk_mask(scores.mean(-1), states)[:, None].expand_as(x).clone()
                extra = capacity - states * length
                if extra:
                    mask |= _topk_mask(scores.masked_fill(mask, -torch.inf), extra)
                nxt[mask] = query_labels(rule, neighbours(x, boundary)[mask]).bool()
                spent += capacity
            x = nxt
        out.append(x)

    return torch.stack(out, dim=-2), spent / max(possible, 1)


def evaluate_policy(
    ensemble: Ensemble,
    dataset: RuleDataset,
    *,
    policy: str,
    budget: float,
    split: str = "test",
    steps: int | None = None,
    cell_tol: float = 0.05,
    seed: int = 0,
) -> dict:
    traj = getattr(dataset, split)
    steps = steps or (traj.shape[1] - 1)
    initial = traj[:, 0]
    exact = (
        traj[:, : steps + 1]
        if steps < traj.shape[1]
        else run(initial, dataset.rule, steps, dataset.boundary)
    )
    device = next(iter(ensemble.parameters())).device
    generator = torch.Generator(device=device).manual_seed(seed)
    pred, realised = rollout_policy(
        ensemble,
        dataset.rule,
        initial.to(device),
        steps,
        policy=policy,
        budget=budget,
        boundary=dataset.boundary,
        generator=generator,
        training=dataset.train,
    )
    metrics = evaluate_rollout(pred, exact.to(pred.device), cell_tol=cell_tol)
    metrics.update(
        {
            "rule": dataset.rule,
            "policy": policy,
            "budget": budget,
            "oracle_fraction": realised,
            "oracle_queries": round(realised * initial.numel() * steps),
        }
    )
    return metrics


def run_hybrid(
    rules: list[int],
    config: HybridConfig | None = None,
    out_dir: str | Path = "runs/hybrid",
    *,
    verbose: bool = True,
) -> pd.DataFrame:
    config = config or HybridConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "hybrid_config.json").write_text(
        json.dumps(config.to_dict(), indent=2), encoding="utf-8"
    )

    rows: list[dict] = []
    for i, rule in enumerate(rules, start=1):
        dataset = build_dataset(rule, config.data)
        ensemble, _ = train_ensemble(dataset, config.train, members=config.members, bootstrap=True)
        for policy in config.policies:
            if policy == "surrogate":
                budgets = (0.0,)
            elif policy == "exact":
                budgets = (1.0,)
            else:
                budgets = config.budgets
            for budget in budgets:
                m = evaluate_policy(
                    ensemble,
                    dataset,
                    policy=policy,
                    budget=budget,
                    split=config.split,
                    cell_tol=config.cell_tol,
                    seed=config.train.seed + rule,
                )
                rows.append(m)
                if verbose:
                    print(
                        f"[{i}/{len(rules)}] rule {rule:3d} {policy:16s} "
                        f"budget={budget:g} acc={m['cell_accuracy_mean']:.3f} "
                        f"horizon={m['error_horizon_mean']:5.1f} "
                        f"spent={m['oracle_fraction']:.6g} queries={m['oracle_queries']}"
                    )
        pd.DataFrame(rows).to_csv(out / "hybrid.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out / "hybrid.csv", index=False)
    return df
