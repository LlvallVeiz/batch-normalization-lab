# Batch Normalization Lab

Batch Normalization implemented from scratch in Python + NumPy — forward pass,
hand-derived backward pass (verified by numerical gradient check), running
statistics with a separate inference mode, and a controlled experiment
training the same MLP with and without BN under good/bad initialization and
sane/insane learning rates. No autograd, no ML library: every gradient is
derived and coded manually.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## Why batch normalization?

As a network trains, the distribution of each layer's inputs keeps shifting
because the layers below it keep changing — Ioffe & Szegedy (2015) called this
*internal covariate shift*. BatchNorm counters it by re-normalizing every
mini-batch's activations per feature, then letting the network learn how much
scale and shift it actually wants back:

```
mu_d    = (1/N) * sum_i x_id
var_d   = (1/N) * sum_i (x_id - mu_d)^2
xhat_id = (x_id - mu_d) / sqrt(var_d + eps)
y_id    = gamma_d * xhat_id + beta_d
```

`gamma` and `beta` are learned parameters, so the layer can undo the
normalization if that is optimal. At inference time there is no batch to
normalize with, so the layer switches to running averages of the mean and
(unbiased) variance collected during training.

Later work (Santurkar et al., 2018) argues the real benefit is not covariate
shift per se but a smoother loss landscape that tolerates much larger
learning rates. The experiment below shows both effects in miniature:
faster convergence, and far less sensitivity to initialization and step size.
See [docs/RESEARCH.md](docs/RESEARCH.md) for sources and discussion.

## What's inside

| Path | Contents |
|---|---|
| `src/batchnorm_lab/batchnorm.py` | `BatchNorm` layer: forward, manual backward, running stats, train/eval modes |
| `src/batchnorm_lab/network.py` | MLP `2-32-32-2` (Linear → [BN] → ReLU → …), manual backprop, softmax cross-entropy |
| `src/batchnorm_lab/data.py` | Two-moons and blobs datasets generated manually (no sklearn) |
| `src/batchnorm_lab/train.py` | Mini-batch SGD loop + the with/without-BN comparison experiment |
| `src/batchnorm_lab/cli.py` | `python -m batchnorm_lab.cli` |
| `tests/` | Gradient check, normalization invariants, inference-mode behavior, learning tests |
| `examples/demo.py` | Runnable demo producing the results below |
| `docs/RESEARCH.md` | Paper notes and references |

## The backward pass

Given upstream gradient `dy`, the hand derivation implemented in
`batchnorm.py` is:

```
dbeta  = sum_i dy_i
dgamma = sum_i dy_i * xhat_i
dxhat  = dy * gamma
dvar   = sum_i dxhat_i * (x_i - mu) * (-1/2) * (var + eps)^(-3/2)
dmu    = sum_i dxhat_i * (-1 / sqrt(var + eps))
dx     = dxhat / sqrt(var + eps) + dvar * 2(x - mu)/N + dmu/N
```

`tests/test_batchnorm.py` verifies `dx`, `dgamma`, and `dbeta` against
central-difference numerical gradients (relative tolerance 1e-5).

## Results (real run)

`PYTHONPATH=src python examples/demo.py` — Python 3.12, NumPy 1.26.4,
seed 0, 800 two-moons samples, batch size 32, 60 epochs. Same data, seed,
and architecture in every row; only BN, learning rate, or init scale changes.

```
One batch through BatchNorm (gamma=1, beta=0):
  before: mean=[ 9.102 -5.005]  std=[30.578  0.196]
  after : mean=[0. 0.]  std=[1.      0.99987]

MLP 2-32-32-2 on two-moons (800 samples, batch=32, 60 epochs, seed=0):
config                             final loss  test acc  epochs to 95%
-----------------------------------------------------------------------
no BN, lr=0.1,  good init              0.0451    0.9800             20
BN,    lr=0.1,  good init              0.0749    0.9800              2
no BN, lr=5.0,  good init              0.9614    0.5750          never
BN,    lr=5.0,  good init              0.3935    0.9250             58
no BN, lr=0.1,  tiny init x0.01        0.6927    0.4250          never
BN,    lr=0.1,  tiny init x0.01        0.0771    0.9850              3
no BN, lr=0.1,  huge init x20          0.4043    0.7500          never
BN,    lr=0.1,  huge init x20          0.0956    0.9850              1
```

Reading the table:

- **Convergence speed:** with good init and lr=0.1 both reach 98.0% test
  accuracy, but BN crosses 95% at epoch 2 vs epoch 20 — 10× faster. BN's
  final training loss is higher (0.075 vs 0.045); its win here is speed and
  robustness, not a lower loss floor.
- **Learning-rate sensitivity:** at lr=5.0 the plain MLP diverges to 57.5%
  (barely above chance) and never recovers. BN still struggles — it only
  reaches 95% at epoch 58 — but ends at 92.5%. BN widens the usable
  learning-rate range; it does not make any rate safe.
- **Initialization sensitivity:** tiny init (×0.01) kills the plain network
  (42.5%, vanishing activations) and huge init (×20) caps it at 75.0%. With
  BN both reach 98.5%, because each layer re-normalizes whatever scale the
  previous layer hands it.

Caveat: the lr=5.0 row is chaotic — its exact numbers shift slightly across
NumPy versions (92.5% here; 90.5% under NumPy 2.5.5), while the qualitative
gap vs the plain network's 57.5% is stable. All other rows reproduce exactly.

## Run it

```bash
pip install -r requirements.txt
make test     # 13 tests: gradient check, invariants, learning behavior
make demo     # the experiment above
make cli      # same table via the CLI (--epochs / --seed options)
```

## Skills

Python, NumPy, deep learning fundamentals, batch normalization, manual
backpropagation, numerical gradient checking, neural network training,
optimization robustness, experiment design, pytest.

## References

- Ioffe, S. & Szegedy, C. (2015). *Batch Normalization: Accelerating Deep
  Network Training by Reducing Internal Covariate Shift.* arXiv:1502.03167.
- Santurkar, S., Tsipras, D., Ilyas, A. & Madry, A. (2018). *How Does Batch
  Normalization Help Optimization?* arXiv:1805.11604.

## License

MIT — see [LICENSE](LICENSE).
