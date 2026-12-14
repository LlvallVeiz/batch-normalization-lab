import numpy as np

from batchnorm_lab.data import make_blobs, make_moons, train_test_split
from batchnorm_lab.network import MLP
from batchnorm_lab.train import run_experiment, train_model


def test_moons_shapes_and_balance():
    x, y = make_moons(400, noise=0.1, seed=0)
    assert x.shape == (400, 2) and y.shape == (400,)
    assert set(np.unique(y)) == {0, 1}
    assert abs(y.mean() - 0.5) < 0.01


def test_blobs_separable():
    x, y = make_blobs(400, seed=0)
    assert x[y == 0, 0].mean() < x[y == 1, 0].mean()


def test_bn_network_learns_moons():
    x, y = make_moons(800, noise=0.18, seed=0)
    x_train, y_train, x_test, y_test = train_test_split(x, y, seed=1)
    model = MLP(use_bn=True, seed=0)
    hist = train_model(model, x_train, y_train, x_test, y_test, epochs=30, lr=0.1)
    assert hist["test_acc"][-1] > 0.95
    assert hist["loss"][-1] < hist["loss"][0]


def test_bn_robust_to_tiny_init_unlike_plain():
    x, y = make_moons(800, noise=0.18, seed=0)
    x_train, y_train, x_test, y_test = train_test_split(x, y, seed=1)
    results = {}
    for use_bn in (False, True):
        model = MLP(use_bn=use_bn, init_scale=0.01, seed=0)
        hist = train_model(model, x_train, y_train, x_test, y_test, epochs=60, lr=0.1)
        results[use_bn] = hist["test_acc"][-1]
    assert results[True] > 0.95
    assert results[False] < 0.80  # vanishing activations without BN


def test_experiment_table_complete():
    rows = run_experiment(epochs=5)
    assert len(rows) == 8
    assert all(0.0 <= r["final_test_acc"] <= 1.0 for r in rows)
