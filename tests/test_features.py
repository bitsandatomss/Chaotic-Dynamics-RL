import math

import torch

from pas.features import (
    compressibility,
    damage_growth,
    dynamical_features,
    rule_features,
    spatial_entropy,
)


def test_constant_rules():
    f0 = rule_features(0)
    assert f0["lambda"] == 0
    assert f0["fourier_degree"] == 0
    assert f0["low_degree_weight"] == 1.0
    assert f0["anf_degree"] == 0
    assert f0["average_sensitivity"] == 0

    f255 = rule_features(255)
    assert f255["lambda"] == 1
    assert f255["fourier_degree"] == 0
    assert f255["low_degree_weight"] == 1.0
    assert f255["anf_degree"] == 0
    assert f255["average_sensitivity"] == 0


def test_rule_90_is_linear_xor():
    f = rule_features(90)
    assert f["fourier_degree"] == 2
    assert f["anf_degree"] == 1
    assert math.isclose(f["average_sensitivity"], 2 / 3)


def test_rule_150_is_xor_of_three_bits():
    f = rule_features(150)
    assert f["anf_degree"] == 1
    assert math.isclose(f["average_sensitivity"], 1.0)


def test_spatial_entropy():
    uniform = torch.zeros((1, 1, 8), dtype=torch.bool)
    assert spatial_entropy(uniform) == 0.0
    assert 0.0 < spatial_entropy(torch.tensor([[[0, 1] * 4]])) <= 3.0


def test_compressibility_and_damage():
    g = torch.Generator().manual_seed(0)
    traj = (torch.rand((2, 8, 16), generator=g) < 0.5).to(torch.bool)
    assert compressibility(traj) > 0.0
    slope, final = damage_growth(90, length=64, n_ics=4, steps=16)
    assert isinstance(slope, float)
    assert 0.0 <= final <= 1.0


def test_dynamical_features_keys():
    d = dynamical_features(30, length=32, n_ics=4, steps=16, seed=1)
    for key in ["activity", "spatial_entropy", "compressibility", "damage_slope", "density_std"]:
        assert key in d
