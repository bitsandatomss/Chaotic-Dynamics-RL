import numpy as np
import pytest
import torch

from pas.atlas import AtlasConfig, run_atlas
from pas.data import DataConfig
from pas.delay import codes, observed_bits, replay, run_delay
from pas.eca import neighbours, run
from pas.models import TrainConfig
from pas.rollout import evaluate_rollout


def test_forecast_accuracy_excludes_known_frame():
    truth = torch.zeros(1, 2, 5, dtype=torch.bool)
    pred = truth.clone()
    pred[:, 1] = True
    result = evaluate_rollout(pred, truth)
    assert result["cell_accuracy_mean"] == 0
    assert result["density_mae"] == 1


@pytest.mark.parametrize("boundary", ["periodic", "fixed"])
def test_compiled_transitions(boundary):
    rules = np.arange(256, dtype=np.uint8)
    initial = np.array([[1, 0, 1, 1, 1, 0, 0, 1]], dtype=np.uint8)
    c = codes(initial, boundary)
    assert np.array_equal(c, neighbours(torch.tensor(initial), boundary))
    observed = observed_bits(rules, initial, 3, boundary)
    for rule in range(256):
        traj = run(torch.tensor(initial), rule, 3, boundary)
        seen = neighbours(traj[:, :-1], boundary).unique().tolist()
        assert observed[rule] == sum(1 << i for i in seen)


def test_delay_does_not_reset_state():
    # Identity cannot restore a bit erased on the first step.
    rules = np.array([204], dtype=np.uint8)
    zeros = np.zeros_like(rules)
    x = np.ones((2, 8), dtype=np.uint8)
    df = replay(rules, zeros, zeros, x, 4, (0, 1, 2), "periodic").set_index("policy")
    assert df.loc["delay_0", "accuracy"] == 1
    assert df.loc["delay_1", "post_accuracy"] == 0
    assert df.loc["delay_2", "final_accuracy"] == 0
    assert df.loc["delay_0", "queries"] == df.loc["delay_1", "queries"] == 8
    with pytest.raises(ValueError):
        replay(rules, zeros, zeros, x, 4, (0, 4), "periodic")


def test_atlas_delay_end_to_end(tmp_path):
    cfg = AtlasConfig(
        data=DataConfig(train_ics=1, train_steps=3, length=12, test_steps=5, test_ics=2),
        train=TrainConfig(epochs=2, hidden=4, device="cpu"),
        compute_dynamics=False,
    )
    df = run_atlas([90, 110], cfg, tmp_path)
    assert all(df.learned_rule.between(0, 255))
    summary = run_delay(tmp_path, tmp_path / "delay", (0, 1, 4), (0, 1))
    assert len(summary) == 10
    assert summary.loc[summary.policy == "delay_0", "exact_paths"].tolist() == [2, 2]
    assert (tmp_path / "delay" / "delay.png").exists()
    html = (tmp_path / "delay" / "explorer.html").read_text(encoding="utf-8")
    assert "__ATLAS_JSON__" not in html and '"90":' in html
    df.loc[0, "ood_cell_accuracy_mean"] = -1
    df.to_csv(tmp_path / "atlas.csv", index=False)
    with pytest.raises(ValueError, match="disagrees"):
        run_delay(tmp_path, tmp_path / "delay", (0, 1), (0,))
