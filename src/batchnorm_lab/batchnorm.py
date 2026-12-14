"""Batch Normalization from scratch (Ioffe & Szegedy, 2015).

For a mini-batch X of shape (N, D), per feature d:

    mu_d    = (1/N) * sum_i x_id
    var_d   = (1/N) * sum_i (x_id - mu_d)^2          (biased, as in the paper)
    xhat_id = (x_id - mu_d) / sqrt(var_d + eps)
    y_id    = gamma_d * xhat_id + beta_d

Backward (derived by hand, verified by numerical gradient check in tests):
Given upstream dy:

    dbeta_d  = sum_i dy_id
    dgamma_d = sum_i dy_id * xhat_id
    dxhat_id = dy_id * gamma_d
    dvar_d   = sum_i dxhat_id * (x_id - mu_d) * (-1/2) * (var_d+eps)^(-3/2)
    dmu_d    = sum_i dxhat_id * (-1/sqrt(var_d+eps))
               + dvar_d * (1/N) * sum_i (-2)(x_id - mu_d)   [second term is 0]
    dx_id    = dxhat_id / sqrt(var_d+eps)
               + dvar_d * 2 (x_id - mu_d) / N
               + dmu_d / N

Running statistics for inference use the *unbiased* variance estimate
(N/(N-1) * var) following the original paper, updated with momentum.
"""
from __future__ import annotations

import numpy as np


class BatchNorm:
    """Batch normalization layer over the feature axis of a 2-D batch."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.9):
        if num_features <= 0:
            raise ValueError("num_features must be positive")
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        self.num_features = num_features
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.gamma = np.ones(num_features)
        self.beta = np.zeros(num_features)
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)
        self.dgamma = np.zeros(num_features)
        self.dbeta = np.zeros(num_features)
        self._cache: dict | None = None
        self.training = True

    def train(self) -> None:
        self.training = True

    def eval(self) -> None:
        self.training = False

    def forward(self, x: np.ndarray, training: bool | None = None) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.num_features:
            raise ValueError(f"expected shape (N, {self.num_features}), got {x.shape}")
        use_train = self.training if training is None else training

        if not use_train:
            xhat = (x - self.running_mean) / np.sqrt(self.running_var + self.eps)
            self._cache = {"training": False}
            return self.gamma * xhat + self.beta

        n = x.shape[0]
        mu = x.mean(axis=0)
        xc = x - mu
        var = (xc ** 2).mean(axis=0)  # biased variance, as in the paper
        inv_std = 1.0 / np.sqrt(var + self.eps)
        xhat = xc * inv_std
        y = self.gamma * xhat + self.beta

        # Running stats: unbiased variance for inference (paper, Algorithm 2).
        unbiased_var = var * n / (n - 1) if n > 1 else var
        self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mu
        self.running_var = self.momentum * self.running_var + (1 - self.momentum) * unbiased_var

        self._cache = {
            "training": True, "x": x, "xc": xc, "mu": mu, "var": var,
            "inv_std": inv_std, "xhat": xhat,
        }
        return y

    def backward(self, dy: np.ndarray) -> np.ndarray:
        """Return dx and store dgamma/dbeta. Only valid after a training forward."""
        if self._cache is None or not self._cache["training"]:
            raise RuntimeError("backward requires a preceding training-mode forward")
        dy = np.asarray(dy, dtype=float)
        xc, var, inv_std, xhat = (self._cache[k] for k in ("xc", "var", "inv_std", "xhat"))
        n = dy.shape[0]

        self.dbeta = dy.sum(axis=0)
        self.dgamma = (dy * xhat).sum(axis=0)

        dxhat = dy * self.gamma
        dvar = (dxhat * xc).sum(axis=0) * (-0.5) * (var + self.eps) ** (-1.5)
        dmu = (dxhat * -inv_std).sum(axis=0) + dvar * (-2.0 * xc).mean(axis=0)
        dx = dxhat * inv_std + dvar * (2.0 * xc / n) + dmu / n
        return dx

    def params_and_grads(self):
        return [(self.gamma, self.dgamma), (self.beta, self.dbeta)]
