"""Trajectory generation and train/test splits for ECA surrogates."""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import torch

from .eca import neighbours, run


@dataclass
class DataConfig:
    length: int = 64
    train_ics: int = 8
    val_ics: int = 4
    test_ics: int = 32
    train_steps: int = 24
    test_steps: int = 128
    p_train: float = 0.1
    p_test: float = 0.5
    kind_train: str = "mixture"  # "bernoulli", "single", "mixture"
    kind_test: str = "bernoulli"
    seed: int = 0
    boundary: str = "periodic"

    def to_dict(self) -> dict:
        return asdict(self)


def make_initial_states(
    n: int,
    length: int,
    *,
    p: float = 0.5,
    kind: str = "bernoulli",
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Create initial states.

    ``mixture`` uses half Bernoulli(p) states and half single-seed states.  The
    single-seed states are important: they are a sparse, structured observation
    regime in which many local neighbourhoods are never visited.
    """
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    if kind == "bernoulli":
        x = torch.rand((n, length), generator=g) < p
    elif kind == "single":
        x = torch.zeros((n, length), dtype=torch.bool)
        idx = torch.randint(0, length, (n,), generator=g)
        x[torch.arange(n), idx] = True
    elif kind == "mixture":
        n_b = n // 2
        xb = torch.rand((n_b, length), generator=g) < p
        xs = torch.zeros((n - n_b, length), dtype=torch.bool)
        idx = torch.randint(0, length, (n - n_b,), generator=g)
        xs[torch.arange(n - n_b), idx] = True
        x = torch.cat([xb, xs], dim=0)
        # Shuffle so the two families are interleaved.
        perm = torch.randperm(n, generator=g)
        x = x[perm]
    else:
        raise ValueError(f"unknown initial-state kind {kind!r}")
    return x.to(device)


def make_trajectories(
    rule: int,
    n_ics: int,
    *,
    config: DataConfig,
    steps: int,
    p: float,
    kind: str,
    seed_offset: int = 0,
) -> torch.Tensor:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x0 = make_initial_states(
        n_ics,
        config.length,
        p=p,
        kind=kind,
        seed=config.seed + seed_offset,
        device=device,
    )
    return run(x0, rule, steps, config.boundary)


@dataclass
class RuleDataset:
    rule: int
    train: torch.Tensor
    val: torch.Tensor
    test: torch.Tensor
    test_iid: torch.Tensor
    coverage: float
    pattern_counts: np.ndarray
    boundary: str = "periodic"

    def to_metadata(self) -> dict:
        return {
            "rule": self.rule,
            "coverage": self.coverage,
            "pattern_counts": self.pattern_counts.tolist(),
            "boundary": self.boundary,
        }


def build_dataset(rule: int, config: DataConfig) -> RuleDataset:
    """Generate train/validation/test trajectories for one rule.

    Training and validation come from the same (deliberately limited)
    distribution.  ``test`` is distribution-shifted (by default dense random
    initial conditions), while ``test_iid`` is drawn from the training
    distribution and is useful for separating coverage from chaos.
    """
    train = make_trajectories(
        rule,
        config.train_ics,
        config=config,
        steps=config.train_steps,
        p=config.p_train,
        kind=config.kind_train,
        seed_offset=11,
    )
    val = make_trajectories(
        rule,
        config.val_ics,
        config=config,
        steps=config.train_steps,
        p=config.p_train,
        kind=config.kind_train,
        seed_offset=10_007,
    )
    test = make_trajectories(
        rule,
        config.test_ics,
        config=config,
        steps=config.test_steps,
        p=config.p_test,
        kind=config.kind_test,
        seed_offset=20_011,
    )
    test_iid = make_trajectories(
        rule,
        config.test_ics,
        config=config,
        steps=config.test_steps,
        p=config.p_train,
        kind=config.kind_train,
        seed_offset=30_013,
    )
    codes = neighbours(train[:, :-1], config.boundary).reshape(-1).cpu().numpy()
    counts = np.bincount(codes, minlength=8).astype(np.int64)
    coverage = float((counts > 0).mean())
    return RuleDataset(
        rule=rule,
        train=train,
        val=val,
        test=test,
        test_iid=test_iid,
        coverage=coverage,
        pattern_counts=counts,
        boundary=config.boundary,
    )


def transition_pairs(trajectories: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten a trajectory tensor into (state, next_state) pairs."""
    states = trajectories[..., :-1, :].reshape(-1, trajectories.shape[-1])
    next_states = trajectories[..., 1:, :].reshape(-1, trajectories.shape[-1])
    return states.to(torch.float32), next_states.to(torch.float32)


def samples_to_device(
    x: torch.Tensor, y: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.to(device), y.to(device)
