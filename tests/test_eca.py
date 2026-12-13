import torch

from pas.classes import class_counts, class_number, wolfram_class
from pas.eca import (
    complement_rule,
    mirror_complement_rule,
    mirror_rule,
    neighbours,
    rule_orbit,
    rule_table,
    run,
    step,
)


def test_rule_tables_extremes():
    assert rule_table(0).sum().item() == 0
    assert rule_table(255).sum().item() == 8
    assert rule_table(30).tolist() == [0, 1, 1, 1, 1, 0, 0, 0]


def test_neighbours_encoding():
    x = torch.tensor([[0, 1, 0, 1]])
    assert neighbours(x).tolist() == [[5, 2, 5, 2]]


def test_rule_symmetries():
    assert mirror_rule(30) == 86
    assert complement_rule(30) == 135
    assert mirror_complement_rule(30) == 149
    assert rule_orbit(30) == {30, 86, 135, 149}
    assert rule_orbit(86) == rule_orbit(30)


def test_step_and_run_shapes():
    x = torch.zeros((2, 5), dtype=torch.bool)
    x[:, 2] = True
    y = step(x, 90)
    assert y.tolist() == [[False, True, False, True, False], [False, True, False, True, False]]
    traj = run(x, 90, 4)
    assert traj.shape == (2, 5, 5)
    assert torch.equal(traj[:, 0], x)


def test_class_table():
    assert class_counts() == {"I": 24, "II": 192, "III": 26, "IV": 14}
    assert sum(class_counts().values()) == 256
    assert wolfram_class(0) == "I"
    assert wolfram_class(30) == "III"
    assert wolfram_class(110) == "IV"
    assert class_number(0) == 1
    assert class_number(110) == 4
