"""Small MLP with optional BatchNorm, manual backprop throughout.

Architecture: Linear -> [BatchNorm] -> ReLU -> Linear -> [BatchNorm] -> ReLU -> Linear
Loss: softmax cross-entropy. ``init_scale`` multiplies the He-initialized
weights, which lets us simulate deliberately bad initialization.
"""
from __future__ import annotations

import numpy as np

from .batchnorm import BatchNorm


def _relu(z):
    return np.maximum(0.0, z)


class MLP:
    def __init__(self, in_dim=2, hidden=32, out_dim=2, use_bn=True,
                 init_scale=1.0, seed=0):
        rng = np.random.default_rng(seed)
        self.use_bn = use_bn
        dims = [in_dim, hidden, hidden, out_dim]
        self.weights, self.biases = [], []
        self.dweights, self.dbiases = [], []
        for fan_in, fan_out in zip(dims[:-1], dims[1:]):
            w = rng.normal(0, np.sqrt(2.0 / fan_in), (fan_in, fan_out)) * init_scale
            self.weights.append(w)
            self.biases.append(np.zeros(fan_out))
            self.dweights.append(np.zeros_like(w))
            self.dbiases.append(np.zeros(fan_out))
        self.bns = [BatchNorm(hidden), BatchNorm(hidden)] if use_bn else [None, None]

    # -- forward ---------------------------------------------------------
    def _forward(self, x, training):
        caches = []
        h = x
        for layer in range(2):
            z = h @ self.weights[layer] + self.biases[layer]
            bn = self.bns[layer]
            pre = bn.forward(z, training=training) if bn is not None else z
            a = _relu(pre)
            caches.append({"h_in": h, "pre": pre})
            h = a
        logits = h @ self.weights[2] + self.biases[2]
        caches.append({"h_in": h})
        return logits, caches

    def predict(self, x):
        logits, _ = self._forward(x, training=False)
        return logits.argmax(axis=1)

    def accuracy(self, x, y):
        return float((self.predict(x) == y).mean())

    # -- loss + gradients ------------------------------------------------
    def loss_and_grads(self, x, y):
        n = len(x)
        logits, caches = self._forward(x, training=True)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()

        dlogits = probs.copy()
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n

        # Output layer.
        self.dweights[2] = caches[2]["h_in"].T @ dlogits
        self.dbiases[2] = dlogits.sum(axis=0)
        dh = dlogits @ self.weights[2].T

        # Hidden layers, back to front.
        for layer in (1, 0):
            dpre = dh * (caches[layer]["pre"] > 0)
            bn = self.bns[layer]
            dz = bn.backward(dpre) if bn is not None else dpre
            self.dweights[layer] = caches[layer]["h_in"].T @ dz
            self.dbiases[layer] = dz.sum(axis=0)
            dh = dz @ self.weights[layer].T
        return float(loss)

    def step(self, lr: float):
        for w, dw in zip(self.weights, self.dweights):
            w -= lr * dw
        for b, db in zip(self.biases, self.dbiases):
            b -= lr * db
        for bn in self.bns:
            if bn is None:
                continue
            bn.gamma -= lr * bn.dgamma
            bn.beta -= lr * bn.dbeta
