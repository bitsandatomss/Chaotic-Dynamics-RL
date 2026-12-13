"""Static and dynamical descriptors of elementary cellular automata.

The static descriptors are exact properties of the 3-input Boolean local rule:
Hamming weight (Langton's lambda), Fourier/Walsh spectrum by interaction
degree, average sensitivity/influence, and algebraic normal form (ANF) degree
and sparsity.

The dynamical descriptors are measured from exact trajectories: activity,
spatial entropy, compressibility, and a damage-spreading growth rate.  These
are proxies for predictability and complexity, not substitutes for the
Lyapunov exponent of a continuous system.
"""

from __future__ import annotations

import gzip
import math

import numpy as np
import torch

from .eca import rule_table, run

# ---------------------------------------------------------------------------
# Boolean-rule features
# ---------------------------------------------------------------------------


def _truth(rule: int) -> np.ndarray:
    return rule_table(rule).cpu().numpy().astype(np.int64)


def _inputs() -> np.ndarray:
    n = np.arange(8, dtype=np.int64)
    return np.stack([(n >> 2) & 1, (n >> 1) & 1, n & 1], axis=1)


def rule_spectrum(rule: int) -> dict[str, float | list[float] | int]:
    """Exact Walsh/Fourier spectrum of a 3-input Boolean local rule.

    The function is converted from ``{0,1}`` to ``{+1,-1}``.  Parseval gives
    ``sum_k W_k = 1``, so ``W_k`` is the fraction of squared Fourier weight
    carried by interactions of exactly ``k`` variables.  ``low_degree_weight``
    is ``W_0 + W_1``: the part of the rule expressible as constant plus
    single-variable terms.  This is the ECA analogue of the "junta" quantity
    used by Disselhoff & Wand (ICML 2026) to predict CA learnability.
    """
    f = _truth(rule)
    bits = _inputs()
    signs = 1.0 - 2.0 * bits  # {0,1} -> {+1,-1}
    g = 1.0 - 2.0 * f
    coeff = np.zeros(8, dtype=np.float64)
    for mask in range(8):
        chi = np.ones(8, dtype=np.float64)
        for i in range(3):
            if (mask >> i) & 1:
                chi = chi * signs[:, i]
        coeff[mask] = float(np.mean(g * chi))
    weights = [0.0, 0.0, 0.0, 0.0]
    for mask in range(8):
        weights[mask.bit_count()] += float(coeff[mask] ** 2)
    influence = [0.0, 0.0, 0.0]
    for i in range(3):
        influence[i] = float(sum(coeff[m] ** 2 for m in range(8) if (m >> i) & 1))
    degree = max((m.bit_count() for m in range(8) if abs(coeff[m]) > 1e-12), default=0)
    return {
        "fourier_degree": int(degree),
        "fourier_w0": weights[0],
        "fourier_w1": weights[1],
        "fourier_w2": weights[2],
        "fourier_w3": weights[3],
        "low_degree_weight": float(weights[0] + weights[1]),
        "high_degree_weight": float(weights[2] + weights[3]),
        "spectral_entropy": float(-sum(w * math.log2(w) for w in weights if w > 0) / math.log2(4))
        if sum(weights) > 0
        else 0.0,
        "influence_l": influence[0],
        "influence_c": influence[1],
        "influence_r": influence[2],
        "total_influence": float(sum(influence)),
        "average_sensitivity": float(sum(influence) / 3.0),
        "max_influence": float(max(influence)),
    }


def _anf(rule: int) -> np.ndarray:
    """Algebraic normal form coefficients over GF(2), indexed by monomial."""
    f = _truth(rule).copy()
    a = f.copy()
    for i in range(3):
        step = 1 << i
        for mask in range(8):
            if (mask >> i) & 1:
                a[mask] ^= a[mask ^ step]
    return a


def rule_features(rule: int) -> dict[str, float | int | str]:
    """All static features for one rule."""
    t = _truth(rule)
    a = _anf(rule)
    spec = rule_spectrum(rule)
    degree = max((m.bit_count() for m in range(8) if a[m]), default=0)
    # Hamming weight of the rule table = Langton's lambda for binary ECA.
    lam = float(t.mean())
    out: dict[str, float | int | str] = {
        "rule": int(rule),
        "lambda": lam,
        "table_weight": int(t.sum()),
        "anf_degree": int(degree),
        "anf_terms": int(a.sum()),
        "anf_sparsity": float(a.sum() / 8.0),
        "is_linear": int(degree <= 1),
        "is_constant": int(t.min() == t.max()),
        **spec,
    }
    return out


# ---------------------------------------------------------------------------
# Dynamical descriptors
# ---------------------------------------------------------------------------


def _entropy(counts: np.ndarray) -> float:
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts / total
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def spatial_entropy(traj: torch.Tensor) -> float:
    """Mean Shannon entropy (bits) of 3-cell blocks over a space-time diagram."""
    x = traj.cpu().numpy().astype(np.int64)
    if x.ndim == 2:
        x = x[None, ...]
    vals = []
    for sample in x:
        left = np.roll(sample, 1, axis=1)
        right = np.roll(sample, -1, axis=1)
        code = 4 * left + 2 * sample + right
        counts = np.bincount(code.ravel(), minlength=8)
        vals.append(_entropy(counts))
    return float(np.mean(vals))


def compressibility(traj: torch.Tensor) -> float:
    """gzip size / raw size of the packed space-time diagram.

    Values near 1 indicate little compressibility; values above 1 are possible
    for tiny inputs because of gzip framing overhead.
    """
    x = traj.cpu().numpy().astype(np.uint8)
    packed = np.packbits(x.reshape(-1)).tobytes()
    if not packed:
        return 0.0
    comp = gzip.compress(packed, compresslevel=9)
    return float(len(comp) / len(packed))


def damage_growth(
    rule: int,
    length: int = 128,
    n_ics: int = 16,
    steps: int = 64,
    seed: int = 0,
    boundary: str = "periodic",
) -> tuple[float, float]:
    """Estimate damage-spreading exponent from single-cell perturbations.

    Returns ``(slope, final_damage_fraction)`` where slope is a least-squares
    fit of ``log2(d_t + 1)`` against time for non-zero damage.  This is a
    discrete analogue of a finite-time Lyapunov exponent: positive values mean
    perturbations expand, zero/negative means they die or stay localized.
    """
    g = torch.Generator().manual_seed(seed)
    init = (torch.rand((n_ics, length), generator=g) < 0.5).to(torch.bool)
    perturbed = init.clone()
    idx = torch.randint(0, length, (n_ics,), generator=g)
    perturbed[torch.arange(n_ics), idx] = ~perturbed[torch.arange(n_ics), idx]
    a = run(init, rule, steps, boundary)
    b = run(perturbed, rule, steps, boundary)
    d = (a ^ b).sum(dim=-1).float().cpu().numpy()  # (n_ics, steps+1)
    # Average over initial conditions, then fit log2(d+1) vs t.
    mean_d = d.mean(axis=0)
    t = np.arange(mean_d.shape[0], dtype=np.float64)
    y = np.log2(mean_d + 1.0)
    if mean_d[-1] <= 0:
        slope = 0.0
    else:
        # Use all times; early zero-damage points are informative (flat).
        slope = float(np.polyfit(t, y, 1)[0])
    final = float(d[:, -1].mean() / length)
    return slope, final


def dynamical_features(
    rule: int,
    length: int = 128,
    n_ics: int = 32,
    steps: int = 128,
    seed: int = 0,
    boundary: str = "periodic",
) -> dict[str, float]:
    """Measure activity, entropy, compressibility and damage growth exactly."""
    g = torch.Generator().manual_seed(seed + 7919)
    init = (torch.rand((n_ics, length), generator=g) < 0.5).to(torch.bool)
    traj = run(init, rule, steps, boundary)
    x = traj.to(torch.float64)
    density = x.mean(dim=-1)  # (n_ics, steps+1)
    flip_rate = (traj[:, 1:] ^ traj[:, :-1]).to(torch.float64).mean().item()
    slope, final_damage = damage_growth(
        rule, length=length, n_ics=max(8, n_ics // 2), steps=steps, seed=seed, boundary=boundary
    )
    return {
        "activity": float(flip_rate),
        "density_mean": float(density.mean()),
        "density_std": float(density.std()),
        "spatial_entropy": spatial_entropy(traj),
        "compressibility": compressibility(traj),
        "damage_slope": slope,
        "final_damage_fraction": final_damage,
    }
