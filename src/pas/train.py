"""Training utilities for ECA surrogates."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import torch

from .data import RuleDataset, transition_pairs
from .models import (
    Ensemble,
    LocalSurrogate,
    TrainConfig,
    make_model,
    resolve_device,
)


@dataclass
class TrainResult:
    model: LocalSurrogate
    history: dict[str, list[float]]
    train_seconds: float
    n_params: int
    best_val_loss: float


def _flip_noise(x: torch.Tensor, p: float, generator: torch.Generator | None) -> torch.Tensor:
    if p <= 0:
        return x
    mask = torch.rand(x.shape, device=x.device, generator=generator) < p
    return torch.where(mask, 1.0 - x, x)


def train_surrogate(
    dataset: RuleDataset,
    config: TrainConfig,
    *,
    seed_offset: int = 0,
    bootstrap: bool = False,
) -> TrainResult:
    """Train a local surrogate on one rule's observed transitions."""
    device = resolve_device(config.device)
    torch.manual_seed(config.seed + seed_offset)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed + seed_offset)

    model = make_model(config).to(device)
    model.boundary = dataset.boundary
    x_train, y_train = transition_pairs(dataset.train)
    x_val, y_val = transition_pairs(dataset.val)
    x_train, y_train = x_train.to(device), y_train.to(device)
    x_val, y_val = x_val.to(device), y_val.to(device)

    if bootstrap:
        g = torch.Generator(device="cpu").manual_seed(config.seed + seed_offset + 99)
        idx = torch.randint(0, x_train.shape[0], (x_train.shape[0],), generator=g)
        x_train, y_train = x_train[idx], y_train[idx]

    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    n = x_train.shape[0]
    batch_size = min(config.batch_size, n)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience = max(8, config.epochs // 4)
    bad = 0

    t0 = time.perf_counter()
    for epoch in range(config.epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        total = 0.0
        count = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = _flip_noise(x_train[idx], config.input_noise, None)
            yb = y_train[idx]
            if config.label_noise > 0:
                flip = torch.rand(yb.shape, device=device) < config.label_noise
                yb = torch.where(flip, 1.0 - yb, yb)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * xb.shape[0]
            count += xb.shape[0]
        train_loss = total / max(count, 1)

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_val), y_val))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
        if config.verbose and (epoch + 1) % 10 == 0:
            print(
                f"  epoch {epoch + 1:3d}/{config.epochs} train={train_loss:.5f} val={val_loss:.5f}"
            )
        if bad >= patience and epoch > config.epochs // 3:
            break
    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    return TrainResult(
        model=model,
        history=history,
        train_seconds=elapsed,
        n_params=model.n_params(),
        best_val_loss=best_val,
    )


def train_ensemble(
    dataset: RuleDataset,
    config: TrainConfig,
    members: int = 5,
    *,
    bootstrap: bool = True,
) -> tuple[Ensemble, list[TrainResult]]:
    results = [
        train_surrogate(
            dataset,
            config,
            seed_offset=i * 1_000,
            bootstrap=bootstrap and i > 0,
        )
        for i in range(members)
    ]
    ensemble = Ensemble([r.model for r in results])
    return ensemble, results
