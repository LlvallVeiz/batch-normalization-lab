# Research notes: Batch Normalization

## Primary source

**Ioffe, S. & Szegedy, C. (2015).** *Batch Normalization: Accelerating Deep
Network Training by Reducing Internal Covariate Shift.* Proceedings of
ICML 2015. arXiv:1502.03167 — https://arxiv.org/abs/1502.03167

Key points used in this implementation:

- Normalize each feature over the mini-batch (mean 0, variance 1), using the
  **biased** variance estimate `1/N * sum (x - mu)^2` during training.
- Follow with learned scale `gamma` and shift `beta` so the layer can
  represent the identity if normalization is not helpful.
- At inference, replace batch statistics with running averages; the running
  variance uses the **unbiased** estimate `N/(N-1) * var` (Algorithm 2 of
  the paper). This repo follows that exactly (`momentum=0.9`).
- Reported benefits: much higher usable learning rates, less sensitivity to
  initialization, faster training, and a mild regularization effect from
  batch-statistic noise.

## Why does it actually help?

**Santurkar, S., Tsipras, D., Ilyas, A. & Madry, A. (2018).** *How Does
Batch Normalization Help Optimization?* NeurIPS 2018. arXiv:1805.11604 —
https://arxiv.org/abs/1805.11604

Santurkar et al. show that networks with BN can train well even when
covariate shift is deliberately reintroduced, and that BN's benefit tracks
better with a smoother loss landscape (more Lipschitz gradients, better
conditioning) than with reduced covariate shift. That framing matches this
repo's experiment: the clearest wins are tolerance to a 50× larger learning
rate and to init scales from ×0.01 to ×20, i.e. optimization robustness,
plus 10× faster time-to-95%-accuracy at a sane learning rate.

## Design choices in this lab

- **Placement:** Linear → BN → ReLU, as in the original paper (normalizing
  the pre-activation). Modern practice often keeps this order.
- **Backward pass** is derived by hand (see README) and verified against
  central-difference numerical gradients rather than trusting the algebra.
- **No momentum/Adam:** plain mini-batch SGD isolates BN's effect from the
  optimizer's.
- **Synthetic two-moons data** generated manually, so the only dependency is
  NumPy and every number in the README reproduces from `examples/demo.py`.

## Limitations

- Batch statistics couple examples within a batch: very small batches give
  noisy estimates, which is why later methods (LayerNorm, GroupNorm) exist.
- Train/eval behavior differs (batch stats vs running stats); forgetting
  `eval()` is a classic source of bugs, and the tests here pin down that
  inference output is independent of batch composition.
- The lr=5.0 experiment row is chaotic and its exact endpoint varies
  slightly across NumPy versions; the qualitative conclusion does not.
