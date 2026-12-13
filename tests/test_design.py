import numpy as np
import pytest

from pas.data import DataConfig
from pas.design import RULES, probe, run_design, select_query


def test_variance_query_ignores_frequent_irrelevant_bit():
    predictions = ((RULES >> 7) & 1).astype(float)[:, None]
    freq = np.arange(8)[::-1]
    rng = np.random.default_rng(0)
    assert select_query(RULES, predictions, freq, "frequency", rng) == 0
    assert select_query(RULES, predictions, freq, "variance", rng) == 7
    with pytest.raises(ValueError):
        select_query(RULES[:1], predictions, freq, "variance", rng)


def test_indistinguishable_rules_receive_same_first_query():
    predictions = np.random.default_rng(17).random((256, 20))
    histories = [probe(r, 252, predictions, np.ones(8), "variance", None) for r in range(4)]
    assert len({h[0]["next_bit"] for h in histories}) == 1
    for h in histories:
        assert [r["remaining"] for r in h] == [4, 2, 1]
        assert h[0]["next_bit"] != h[1]["next_bit"]
        assert h[-1]["mse"] == 0


def test_design_fixed_denominator_and_greedy_gain(tmp_path):
    cfg = DataConfig(length=8, train_ics=1, train_steps=2, test_ics=3, test_steps=4)
    summary = run_design(tmp_path, seeds=(0,), data=cfg)
    mse = summary.pivot(index="budget", columns="policy", values="mse")
    assert mse.iloc[0].nunique() == 1
    assert mse.loc[1, "variance"] <= mse.loc[1, "frequency"] + 1e-12
    assert (mse.iloc[-1] == 0).all()
    assert (summary.groupby("budget").queries.nunique() == 1).all()
    assert np.allclose(summary.mse, summary.expected_mse)
    assert (tmp_path / "design.png").exists()
