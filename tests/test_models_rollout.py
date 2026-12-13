import torch

from pas.data import DataConfig, build_dataset, transition_pairs
from pas.hybrid import evaluate_policy
from pas.models import Persistence, TrainConfig
from pas.rollout import evaluate_model_on_dataset, rollout, rule_table_accuracy
from pas.train import train_ensemble, train_surrogate


def small_dataset(rule: int = 90):
    cfg = DataConfig(
        length=16,
        train_ics=2,
        val_ics=1,
        test_ics=2,
        train_steps=4,
        test_steps=6,
        p_train=0.5,
        p_test=0.5,
        kind_train="mixture",
        seed=0,
    )
    return build_dataset(rule, cfg)


def test_dataset_shapes():
    ds = small_dataset()
    assert ds.train.shape == (2, 5, 16)
    assert ds.val.shape == (1, 5, 16)
    assert ds.test.shape == (2, 7, 16)
    assert ds.test_iid.shape == (2, 7, 16)
    assert ds.boundary == "periodic"
    assert 0.0 <= ds.coverage <= 1.0
    x, y = transition_pairs(ds.train)
    assert x.shape == y.shape == (8, 16)


def test_persistence_is_identity():
    model = Persistence()
    x = torch.randint(0, 2, (3, 8), generator=torch.Generator().manual_seed(0)).bool()
    pred = rollout(model, x, 5)
    expected = x[:, None, :].expand(-1, 6, -1)
    assert torch.equal(pred, expected)
    assert rule_table_accuracy(model, 204) == 1.0


def test_train_and_evaluate_surrogate():
    ds = small_dataset()
    result = train_surrogate(
        ds, TrainConfig(epochs=3, hidden=8, batch_size=32, device="cpu", seed=0)
    )
    assert result.model is not None
    assert result.n_params > 0
    metrics = evaluate_model_on_dataset(result.model, ds, split="test")
    for key in [
        "cell_accuracy_mean",
        "cell_accuracy_final",
        "error_horizon_mean",
        "one_step_accuracy",
        "rule_table_accuracy",
        "coverage",
    ]:
        assert key in metrics
    assert 0.0 <= metrics["cell_accuracy_mean"] <= 1.0
    assert 0.0 <= metrics["one_step_accuracy"] <= 1.0


def test_ensemble_and_hybrid_policy():
    ds = small_dataset()
    ensemble, results = train_ensemble(
        ds,
        TrainConfig(epochs=2, hidden=8, batch_size=32, device="cpu", seed=0),
        members=2,
        bootstrap=False,
    )
    assert len(results) == 2
    stats = ensemble.stats(ds.test[:, 0].cpu())
    assert stats["prob"].shape == stats["std"].shape == (2, 16)
    assert stats["member_probs"].shape == (2, 2, 16)
    metrics = evaluate_policy(ensemble, ds, policy="hybrid", budget=0.2, split="test", seed=0)
    assert 0.0 <= metrics["cell_accuracy_mean"] <= 1.0
    assert 0.0 <= metrics["oracle_fraction"] <= 1.0
    assert "rule" in metrics and "policy" in metrics and "budget" in metrics
