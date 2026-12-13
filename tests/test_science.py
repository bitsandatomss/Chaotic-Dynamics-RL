import json

import pandas as pd
import pytest
import torch

from pas import hybrid, lorenz
from pas.atlas import run_atlas
from pas.climate import ClimateConfig, run_climate, score
from pas.data import DataConfig, build_dataset
from pas.eca import run
from pas.models import Ensemble, LocalSurrogate


def test_atlas_resume_rejects_incompatible_results(tmp_path):
    config = tmp_path / "atlas_config.json"
    config.write_text("{}")
    (tmp_path / "atlas.csv").write_text("rule\n0\n")
    with pytest.raises(ValueError, match="protocol"):
        run_atlas([0], out_dir=tmp_path)
    assert config.read_text() == "{}"


@pytest.mark.parametrize("boundary", ["fixed", "periodic"])
def test_cache_learns_once_and_counts_only_training_inputs(boundary, monkeypatch):
    ds = build_dataset(90, DataConfig(length=16, train_steps=1, train_ics=1, boundary=boundary))
    assert ds.pattern_counts.sum() == 16
    x = ds.test[:, 0]
    labels = hybrid.query_labels
    seen = []

    def track(rule, codes):
        seen.extend(codes.tolist())
        return labels(rule, codes)

    monkeypatch.setattr(hybrid, "query_labels", track)
    pred, fraction = hybrid.rollout_policy(
        Ensemble([LocalSurrogate()]),
        90,
        x,
        8,
        policy="cache",
        budget=0.1,
        boundary=boundary,
        training=ds.train,
    )
    assert torch.equal(pred, run(x, 90, 8, boundary))
    assert len(seen) == len(set(seen)) == fraction * x.numel() * 8
    assert all(ds.pattern_counts[i] == 0 for i in seen)


@pytest.mark.parametrize(
    "policy", ["surrogate", "random", "uncertainty", "cell_uncertainty", "hybrid"]
)
def test_eca_oracle_cost(monkeypatch, policy):
    x = torch.zeros(5, 8, dtype=torch.bool)
    labels = hybrid.query_labels
    calls = []

    def track(rule, codes):
        calls.append(codes.numel())
        return labels(rule, codes)

    monkeypatch.setattr(hybrid, "query_labels", track)
    _, frac = hybrid.rollout_policy(
        Ensemble([LocalSurrogate()]), 30, x, 10, policy=policy, budget=0.1
    )
    assert sum(calls) == frac * 400 == (0 if policy == "surrogate" else 40)


def test_lorenz_cost(monkeypatch):
    model = lorenz.LorenzEnsemble([lorenz.LorenzSurrogate(5)])
    original = lorenz.lorenz_rk4_step
    calls = []

    def track(x, F, dt):
        calls.append(len(x))
        return original(x, F, dt)

    monkeypatch.setattr(lorenz, "lorenz_rk4_step", track)
    for policy, expected in [("surrogate", 0), ("uncertainty", 2), ("random", 2), ("exact", 20)]:
        calls.clear()
        _, fraction = lorenz.rollout_lorenz_policy(
            model, torch.zeros(2, 5), 8, 0.01, 10, policy=policy, budget=0.1
        )
        assert sum(calls) == fraction * 20 == expected


def test_rmse_excludes_initial(monkeypatch):
    model = lorenz.LorenzEnsemble([lorenz.LorenzSurrogate(4)])
    truth = torch.zeros(1, 2, 4)
    pred = truth.clone()
    pred[0, 1, 0] = 4.0
    monkeypatch.setattr(lorenz, "rollout_lorenz_policy", lambda *a, **kw: (pred, 0.0))
    result = lorenz.evaluate_lorenz(
        model,
        dict(test_ics=truth[:, 0], test_traj=truth, F=8.0, dt=0.01),
        policy="surrogate",
        budget=0.0,
    )
    assert result["rmse_mean"] == result["rmse_final"] == 2
    assert result["error_horizon_mean"] == 0


def test_climate_metrics():
    x = torch.arange(40, dtype=torch.float64).reshape(10, 4)
    row = score(x.roll(1, -1), x, 0.1)
    assert row["horizon"] == 0
    assert row["marginal_w1"] == row["spectrum_tv"] == 0
    y = x.clone()
    y[5] = torch.nan
    assert score(y, x, 0.1)["horizon"] == 5
    assert score(y, x, 0.1)["unstable"]


def test_climate_study(tmp_path):
    with pytest.raises(ValueError, match="disjoint"):
        ClimateConfig(test=(4.0,))
    cfg = ClimateConfig(seeds=(1, 2), test=(5.0, 9.0), spinup=5, steps=10, train_steps=20, size=8)
    summary = run_climate(cfg, tmp_path)
    assert len(summary) == 6 and (summary.trials == 2).all()
    assert set(summary.split) == {"interpolation", "extrapolation"}
    assert len(pd.read_csv(tmp_path / "trials.csv")) == 12
    assert len(json.loads((tmp_path / "study.json").read_text())["coefficients"]) == 2
    assert (tmp_path / "climate.png").is_file()
