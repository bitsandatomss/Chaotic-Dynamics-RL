"""Exact elementary cellular automata (ECA).

Conventions
-----------
A rule is a Wolfram code 0..255.  The lookup table is indexed by
``n = 4 * left + 2 * center + right`` with bit ``n`` of the rule number as the
output.  This is the standard Wolfram ordering (111, 110, ..., 000).

States have shape ``(..., length)`` and use periodic (circular) boundaries by
default.  All functions are PyTorch operations so the same exact simulator can
run on CPU or GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch


def _as_tensor(rule: int | torch.Tensor, device: torch.device | None = None) -> torch.Tensor:
    if isinstance(rule, torch.Tensor):
        return rule.to(device=device, dtype=torch.int64)
    if not 0 <= int(rule) <= 255:
        raise ValueError(f"elementary rule must be in 0..255, got {rule}")
    shifts = torch.arange(8, dtype=torch.int64, device=device)
    return ((int(rule) >> shifts) & 1).to(torch.int64)


def rule_table(rule: int | torch.Tensor, device: torch.device | None = None) -> torch.Tensor:
    """Return the 8-entry Wolfram lookup table, ordered by neighbourhood code."""
    return _as_tensor(rule, device)


def rule_number(table: Iterable[int] | torch.Tensor) -> int:
    """Inverse of :func:`rule_table`."""
    t = torch.as_tensor(list(table) if not isinstance(table, torch.Tensor) else table)
    t = t.to(torch.int64).flatten()
    if t.numel() != 8:
        raise ValueError("an elementary rule table must contain 8 bits")
    shifts = torch.arange(8, dtype=torch.int64)
    return int((t * (1 << shifts)).sum().item())


def neighbours(states: torch.Tensor, boundary: str = "periodic") -> torch.Tensor:
    """Return neighbourhood codes of shape ``states.shape``.

    ``boundary='periodic'`` wraps; ``boundary='zero'`` pads with zeros.
    """
    x = states.to(torch.int64)
    if boundary == "periodic":
        left = torch.roll(x, 1, dims=-1)
        right = torch.roll(x, -1, dims=-1)
    elif boundary in {"zero", "fixed"}:
        left = torch.nn.functional.pad(x, (1, 0))[..., :-1]
        right = torch.nn.functional.pad(x, (0, 1))[..., 1:]
    else:
        raise ValueError(f"unknown boundary {boundary!r}")
    return 4 * left + 2 * x + right


def step(
    states: torch.Tensor,
    rule: int | torch.Tensor,
    boundary: str = "periodic",
) -> torch.Tensor:
    """Apply one exact ECA update.  Returns a boolean tensor."""
    table = rule_table(rule, device=states.device)
    return table[neighbours(states, boundary)].to(torch.bool)


def run(
    initial: torch.Tensor,
    rule: int | torch.Tensor,
    steps: int,
    boundary: str = "periodic",
) -> torch.Tensor:
    """Run ``steps`` exact updates.

    Returns an array of shape ``(..., steps + 1, length)``.  The leading
    dimensions of ``initial`` are preserved.
    """
    initial = initial.to(torch.bool)
    out = [initial]
    x = initial
    for _ in range(steps):
        x = step(x, rule, boundary)
        out.append(x)
    return torch.stack(out, dim=-2)


def run_flat(
    initial: torch.Tensor,
    rule: int | torch.Tensor,
    steps: int,
    boundary: str = "periodic",
) -> torch.Tensor:
    """Run updates and return only the final state."""
    x = initial.to(torch.bool)
    for _ in range(steps):
        x = step(x, rule, boundary)
    return x


def mirror_rule(rule: int) -> int:
    """Left-right mirror of a Wolfram rule."""
    t = rule_table(rule).tolist()
    out = [0] * 8
    for n, bit in enumerate(t):
        left, centre, right = (n >> 2) & 1, (n >> 1) & 1, n & 1
        m = (right << 2) | (centre << 1) | left
        out[m] = bit
    return sum(bit << n for n, bit in enumerate(out))


def complement_rule(rule: int) -> int:
    """0/1 complement of a Wolfram rule."""
    t = rule_table(rule).tolist()
    out = [0] * 8
    for n, bit in enumerate(t):
        out[7 - n] = 1 - bit
    return sum(bit << n for n, bit in enumerate(out))


def mirror_complement_rule(rule: int) -> int:
    return complement_rule(mirror_rule(rule))


def rule_orbit(rule: int) -> set[int]:
    """All rules equivalent under reflection and/or colour complement."""
    return {
        rule,
        mirror_rule(rule),
        complement_rule(rule),
        mirror_complement_rule(rule),
    }


@dataclass(frozen=True)
class ECARule:
    """Thin convenience wrapper around a Wolfram code."""

    number: int

    def __post_init__(self) -> None:
        if not 0 <= self.number <= 255:
            raise ValueError("rule number must be in 0..255")

    @property
    def table(self) -> torch.Tensor:
        return rule_table(self.number)

    @property
    def table_list(self) -> list[int]:
        return self.table.tolist()

    def step(self, states: torch.Tensor, boundary: str = "periodic") -> torch.Tensor:
        return step(states, self.number, boundary)

    def run(self, initial: torch.Tensor, steps: int, boundary: str = "periodic") -> torch.Tensor:
        return run(initial, self.number, steps, boundary)

    def __int__(self) -> int:
        return self.number

    def __str__(self) -> str:
        return f"rule {self.number}"
