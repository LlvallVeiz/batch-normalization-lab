"""CLI: python -m batchnorm_lab.cli [--epochs N] [--seed S]"""
from __future__ import annotations

import argparse

from .train import run_experiment


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="MLP with vs without BatchNorm on two-moons data")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    rows = run_experiment(epochs=args.epochs, seed=args.seed)
    print(f"Two-moons MLP (2-32-32-2), {args.epochs} epochs, batch=32, seed={args.seed}")
    print(f"{'config':34s} {'final loss':>10s} {'test acc':>9s} {'epochs to 95%':>14s}")
    print("-" * 71)
    for r in rows:
        e95 = str(r["epochs_to_95"]) if r["epochs_to_95"] is not None else "never"
        print(f"{r['config']:34s} {r['final_loss']:10.4f} {r['final_test_acc']:9.4f} {e95:>14s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
