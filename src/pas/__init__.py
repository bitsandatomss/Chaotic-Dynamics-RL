"""Predictability-Aware Surrogate Science (PAS).

A small, reproducible research platform for studying when learned dynamical
surrogates are useful, when they fail, and how to allocate exact computation.

The first testbed is elementary cellular automata (ECA), where the exact rule
is known but the *behaviour* can range from fixed points to universal
computation.  The same interfaces are used by the Lorenz/reservoir demo.
"""

from .eca import ECARule, step, run, rule_table, mirror_rule, complement_rule
from .features import rule_features, rule_spectrum

__all__ = [
    "ECARule",
    "step",
    "run",
    "rule_table",
    "mirror_rule",
    "complement_rule",
    "rule_features",
    "rule_spectrum",
]

__version__ = "0.1.0"
