"""Learned surrogates for local cellular-automaton dynamics."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


class LocalSurrogate(nn.Module):
    """A learned local transition rule for elementary cellular automata.

    The input is presented as three shifted bit planes ``(left, centre, right)``
    and passed through a small pointwise MLP.  This is exactly the information
    available to an ECA cell, so the model is a learned 3-input Boolean
    function rather than a sequence model with a wider receptive field.  Raw
    bits (rather than one-hot neighbourhoods) let the network interpolate
    between observed patterns, which is what makes finite-coverage
    generalisation interesting.
    """

    def __init__(self, hidden: int = 32, activation: str = "relu") -> None:
        super().__init__()
        act: nn.Module
        if activation == "relu":
            act = nn.ReLU()
        elif activation == "gelu":
            act = nn.GELU()
        elif activation == "tanh":
            act = nn.Tanh()
        else:
            raise ValueError(f"unknown activation {activation!r}")
        self.act = act
        self.boundary = "periodic"
        self.inp = nn.Conv1d(3, hidden, kernel_size=1, bias=True)
        self.mid = nn.Conv1d(hidden, hidden, kernel_size=1, bias=True)
        self.head = nn.Conv1d(hidden, 1, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., length) -> (..., length) logits
        shape = x.shape
        z = x.reshape(-1, shape[-1]).to(torch.float32)
        left = torch.roll(z, 1, dims=-1)
        right = torch.roll(z, -1, dims=-1)
        if self.boundary in {"fixed", "zero"}:
            left[:,0] = 0
            right[:,-1] = 0
        z = torch.stack([left, z, right], dim=1)
        z = self.act(self.inp(z))
        z = self.act(self.mid(z))
        z = self.head(z).reshape(shape)
        return z

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))

    @torch.no_grad()
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        return self.predict_proba(x) >= threshold

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class Ensemble(nn.Module):
    """A collection of independently trained surrogates."""

    def __init__(self, members: list[LocalSurrogate]) -> None:
        super().__init__()
        if not members:
            raise ValueError("ensemble needs at least one member")
        self.members = nn.ModuleList(members)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([m(x) for m in self.members], dim=0)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))

    @torch.no_grad()
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        # Majority vote is more robust than thresholding the mean probability
        # when members are individually confident but disagree on a few cells.
        votes = (self.predict_proba(x) >= threshold).to(torch.float32).mean(dim=0)
        return votes >= 0.5

    @torch.no_grad()
    def stats(self, x: torch.Tensor, threshold: float = 0.5) -> dict[str, torch.Tensor]:
        """Return mean prediction, per-cell standard deviation and entropy.

        All tensors have shape ``(..., length)`` except ``entropy`` which is
        the binary entropy of the mean probability.
        """
        p = self.predict_proba(x)
        mean = p.mean(dim=0)
        std = p.std(dim=0, unbiased=False)
        eps = 1e-7
        entropy = -(mean * (mean + eps).log() + (1 - mean) * (1 - mean + eps).log())
        return {
            "prob": mean,
            "std": std,
            "entropy": entropy,
            "pred": mean >= threshold,
            "member_probs": p,
        }

    def n_params(self) -> int:
        return sum(m.n_params() for m in self.members)


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 2048
    lr: float = 3e-3
    weight_decay: float = 1e-4
    hidden: int = 32
    activation: str = "relu"
    input_noise: float = 0.0
    label_noise: float = 0.0
    seed: int = 0
    device: str = "auto"
    verbose: bool = False


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def make_model(config: TrainConfig) -> LocalSurrogate:
    return LocalSurrogate(hidden=config.hidden, activation=config.activation)


class Persistence:
    """Trivial baseline: predict that the next state equals the current state."""

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(torch.float32)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        return x.to(torch.bool)
