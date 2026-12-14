"""Demo: (1) what BN does to one batch, (2) MLP with vs without BN.

Run from the repo root:  PYTHONPATH=src python examples/demo.py
"""
import numpy as np

from batchnorm_lab.batchnorm import BatchNorm
from batchnorm_lab.train import run_experiment


def main():
    rng = np.random.default_rng(0)
    # Activations with wildly different scales per feature.
    x = rng.normal(loc=[10.0, -5.0], scale=[30.0, 0.2], size=(1000, 2))
    bn = BatchNorm(2)
    y = bn.forward(x, training=True)
    print("One batch through BatchNorm (gamma=1, beta=0):")
    print(f"  before: mean={x.mean(axis=0).round(3)}  std={x.std(axis=0).round(3)}")
    print(f"  after : mean={y.mean(axis=0).round(6)}  std={y.std(axis=0).round(6)}")
    print()

    rows = run_experiment(epochs=60, seed=0)
    print("MLP 2-32-32-2 on two-moons (800 samples, batch=32, 60 epochs, seed=0):")
    print(f"{'config':34s} {'final loss':>10s} {'test acc':>9s} {'epochs to 95%':>14s}")
    print("-" * 71)
    for r in rows:
        e95 = str(r["epochs_to_95"]) if r["epochs_to_95"] is not None else "never"
        print(f"{r['config']:34s} {r['final_loss']:10.4f} {r['final_test_acc']:9.4f} {e95:>14s}")


if __name__ == "__main__":
    main()
