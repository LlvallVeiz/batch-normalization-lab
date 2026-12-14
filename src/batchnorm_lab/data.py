"""Synthetic datasets generated manually with NumPy (no sklearn)."""
from __future__ import annotations

import numpy as np


def make_moons(n_samples: int = 600, noise: float = 0.18, seed: int = 0):
    """Two interleaving half-circles, the classic make_moons geometry."""
    rng = np.random.default_rng(seed)
    n_out = n_samples // 2
    n_in = n_samples - n_out
    theta_out = rng.uniform(0, np.pi, n_out)
    theta_in = rng.uniform(0, np.pi, n_in)
    outer = np.column_stack([np.cos(theta_out), np.sin(theta_out)])
    inner = np.column_stack([1.0 - np.cos(theta_in), 0.5 - np.sin(theta_in)])
    x = np.vstack([outer, inner]) + rng.normal(0, noise, (n_samples, 2))
    y = np.concatenate([np.zeros(n_out, dtype=int), np.ones(n_in, dtype=int)])
    idx = rng.permutation(n_samples)
    return x[idx], y[idx]


def make_blobs(n_samples: int = 600, seed: int = 0, separation: float = 2.2):
    rng = np.random.default_rng(seed)
    n0 = n_samples // 2
    n1 = n_samples - n0
    x0 = rng.normal([-separation / 2, 0.0], 0.7, (n0, 2))
    x1 = rng.normal([separation / 2, 0.0], 0.7, (n1, 2))
    x = np.vstack([x0, x1])
    y = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
    idx = rng.permutation(n_samples)
    return x[idx], y[idx]


def train_test_split(x, y, test_frac: float = 0.25, seed: int = 1):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    n_test = int(len(x) * test_frac)
    test, train = idx[:n_test], idx[n_test:]
    return x[train], y[train], x[test], y[test]
