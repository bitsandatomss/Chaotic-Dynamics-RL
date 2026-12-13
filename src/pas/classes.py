"""Wolfram classes for elementary cellular automata.

The table below records the 88 inequivalent representative rules and their
qualitative class, following the updated Wolfram classification tabulated by
Martínez (2013, *A Note on Elementary Cellular Automata Classification*,
J. Cellular Automata 8:233-259), which in turn follows Wolfram (1984, 2002).
Classes are extended to all 256 rules using the two exact symmetries of ECA:
left-right reflection and 0/1 complementation.

Caveat: Wolfram classes are asymptotic, qualitative and partially
initial-condition dependent.  Some rules (e.g. 232, 62, 73) are borderline or
reported differently in different sources.  The atlas therefore treats class
as a coarse label and also measures dynamics directly.
"""

from __future__ import annotations

from .eca import mirror_rule, complement_rule, mirror_complement_rule

# The 88 representative rules (one per reflection/complement orbit).
REPRESENTATIVES: dict[int, str] = {}

_CLASS_I = [0, 8, 32, 40, 128, 136, 160, 168]
_CLASS_II = [
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    19,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    33,
    34,
    35,
    36,
    37,
    38,
    42,
    43,
    44,
    46,
    50,
    51,
    56,
    57,
    58,
    62,
    72,
    73,
    74,
    76,
    77,
    78,
    94,
    104,
    108,
    130,
    132,
    134,
    138,
    140,
    142,
    152,
    154,
    156,
    162,
    164,
    170,
    172,
    178,
    184,
    200,
    204,
    232,
]
_CLASS_III = [18, 22, 30, 45, 60, 90, 105, 122, 126, 146, 150]
_CLASS_IV = [41, 54, 106, 110]

for _r in _CLASS_I:
    REPRESENTATIVES[_r] = "I"
for _r in _CLASS_II:
    REPRESENTATIVES[_r] = "II"
for _r in _CLASS_III:
    REPRESENTATIVES[_r] = "III"
for _r in _CLASS_IV:
    REPRESENTATIVES[_r] = "IV"

if len(REPRESENTATIVES) != 88:  # pragma: no cover - defensive
    raise RuntimeError(f"expected 88 representative rules, got {len(REPRESENTATIVES)}")


def _expand() -> dict[int, str]:
    out: dict[int, str] = {}
    for rule, cls in REPRESENTATIVES.items():
        for r in (
            rule,
            mirror_rule(rule),
            complement_rule(rule),
            mirror_complement_rule(rule),
        ):
            out.setdefault(r, cls)
    if len(out) != 256:  # pragma: no cover - defensive
        missing = sorted(set(range(256)) - set(out))
        raise RuntimeError(f"class table does not cover all rules; missing {missing[:20]}")
    return out


WOLFRAM_CLASS: dict[int, str] = _expand()
CLASS_NUMBER: dict[str, int] = {"I": 1, "II": 2, "III": 3, "IV": 4}


def wolfram_class(rule: int) -> str:
    return WOLFRAM_CLASS[int(rule)]


def class_number(rule: int) -> int:
    return CLASS_NUMBER[WOLFRAM_CLASS[int(rule)]]


def class_counts() -> dict[str, int]:
    counts = {"I": 0, "II": 0, "III": 0, "IV": 0}
    for cls in WOLFRAM_CLASS.values():
        counts[cls] += 1
    return counts
