"""Training loop and the with/without-BN comparison experiment."""
from __future__ import annotations

import numpy as np

from .data import make_moons, train_test_split
from .network import MLP


def train_model(model: MLP, x_train, y_train, x_test, y_test,
                epochs=60, lr=0.1, batch_size=32, seed=0, target_acc=0.95):
    """Mini-batch SGD. Returns history dict including epochs-to-target."""
    rng = np.random.default_rng(seed)
    history = {"loss": [], "train_acc": [], "test_acc": [], "epochs_to_target": None}
    n = len(x_train)
    for epoch in range(1, epochs + 1):
        idx = rng.permutation(n)
        losses = []
        for start in range(0, n, batch_size):
            batch = idx[start:start + batch_size]
            losses.append(model.loss_and_grads(x_train[batch], y_train[batch]))
            model.step(lr)
        history["loss"].append(float(np.mean(losses)))
        history["train_acc"].append(model.accuracy(x_train, y_train))
        history["test_acc"].append(model.accuracy(x_test, y_test))
        if history["epochs_to_target"] is None and history["test_acc"][-1] >= target_acc:
            history["epochs_to_target"] = epoch
    return history


def run_experiment(epochs=60, seed=0):
    """Compare BN vs no-BN across learning rates and a bad initialization.

    Same data, same seed, same architecture; only the BN layers, the
    learning rate, or the init scale change.
    """
    x, y = make_moons(n_samples=800, noise=0.18, seed=seed)
    x_train, y_train, x_test, y_test = train_test_split(x, y, seed=seed + 1)
    configs = [
        ("no BN, lr=0.1,  good init", False, 0.1, 1.0),
        ("BN,    lr=0.1,  good init", True, 0.1, 1.0),
        ("no BN, lr=5.0,  good init", False, 5.0, 1.0),
        ("BN,    lr=5.0,  good init", True, 5.0, 1.0),
        ("no BN, lr=0.1,  tiny init x0.01", False, 0.1, 0.01),
        ("BN,    lr=0.1,  tiny init x0.01", True, 0.1, 0.01),
        ("no BN, lr=0.1,  huge init x20", False, 0.1, 20.0),
        ("BN,    lr=0.1,  huge init x20", True, 0.1, 20.0),
    ]
    rows = []
    for name, use_bn, lr, scale in configs:
        model = MLP(use_bn=use_bn, init_scale=scale, seed=seed)
        hist = train_model(model, x_train, y_train, x_test, y_test,
                           epochs=epochs, lr=lr, seed=seed)
        rows.append({
            "config": name, "use_bn": use_bn, "lr": lr, "init_scale": scale,
            "final_loss": hist["loss"][-1],
            "final_test_acc": hist["test_acc"][-1],
            "epochs_to_95": hist["epochs_to_target"],
            "history": hist,
        })
    return rows
