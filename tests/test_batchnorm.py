import numpy as np
import pytest

from batchnorm_lab.batchnorm import BatchNorm


def test_normalized_mean_zero_var_one():
    rng = np.random.default_rng(0)
    x = rng.normal(loc=[5.0, -3.0, 100.0], scale=[2.0, 0.5, 40.0], size=(256, 3))
    bn = BatchNorm(3)
    y = bn.forward(x, training=True)
    # gamma=1, beta=0 initially, so y itself is the normalized batch.
    assert np.allclose(y.mean(axis=0), 0.0, atol=1e-10)
    assert np.allclose(y.var(axis=0), 1.0, atol=1e-4)  # eps perturbs slightly


def test_scale_and_shift_applied():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(128, 2))
    bn = BatchNorm(2)
    bn.gamma = np.array([2.0, 0.5])
    bn.beta = np.array([1.0, -1.0])
    y = bn.forward(x, training=True)
    assert np.allclose(y.mean(axis=0), bn.beta, atol=1e-10)
    assert np.allclose(y.std(axis=0), bn.gamma, atol=1e-4)


def test_hand_computed_small_case():
    # One feature, values [1, 2, 3]: mu=2, var=2/3, xhat = [-1,0,1]/sqrt(2/3+eps)
    bn = BatchNorm(1, eps=0.0)
    y = bn.forward(np.array([[1.0], [2.0], [3.0]]), training=True)
    expected = np.array([[-1.0], [0.0], [1.0]]) / np.sqrt(2.0 / 3.0)
    assert np.allclose(y, expected)
    # gamma=2, beta=1 -> y = 2*xhat + 1
    bn.gamma = np.array([2.0])
    bn.beta = np.array([1.0])
    y2 = bn.forward(np.array([[1.0], [2.0], [3.0]]), training=True)
    assert np.allclose(y2, 2.0 * expected + 1.0)


def test_running_stats_and_inference_mode():
    bn = BatchNorm(1, eps=0.0, momentum=0.9)
    # Batch [1,2,3]: mu=2, biased var=2/3, unbiased var=1.
    bn.forward(np.array([[1.0], [2.0], [3.0]]), training=True)
    assert np.allclose(bn.running_mean, [0.1 * 2.0])
    assert np.allclose(bn.running_var, [0.9 * 1.0 + 0.1 * 1.0])
    # Inference must use running stats, not the batch's own mean/var:
    # a single sample (batch var would be 0) still normalizes finitely.
    out = bn.forward(np.array([[0.2]]), training=False)
    assert np.allclose(out, [[0.0]])  # x == running_mean -> xhat = 0
    out2 = bn.forward(np.array([[1.2]]), training=False)
    assert np.allclose(out2, [[1.0]])  # (1.2-0.2)/sqrt(1) = 1


def test_inference_ignores_batch_composition():
    rng = np.random.default_rng(2)
    bn = BatchNorm(2)
    for _ in range(20):
        bn.forward(rng.normal(loc=3.0, scale=2.0, size=(64, 2)), training=True)
    probe = np.array([[3.0, 3.0]])
    alone = bn.forward(probe, training=False)
    in_batch = bn.forward(np.vstack([probe, [[100.0, -100.0]]]), training=False)[0]
    assert np.allclose(alone[0], in_batch)


def _numeric_grad(bn, x, dy, attr, index, h=1e-6):
    param = getattr(bn, attr)
    orig = param[index]
    param[index] = orig + h
    plus = (bn.forward(x, training=True) * dy).sum()
    param[index] = orig - h
    minus = (bn.forward(x, training=True) * dy).sum()
    param[index] = orig
    return (plus - minus) / (2 * h)


def test_backward_matches_numerical_gradient():
    rng = np.random.default_rng(3)
    x = rng.normal(loc=1.0, scale=2.0, size=(8, 3))
    dy = rng.normal(size=(8, 3))
    bn = BatchNorm(3)
    bn.gamma = rng.normal(1.0, 0.3, 3)
    bn.beta = rng.normal(0.0, 0.3, 3)

    bn.forward(x, training=True)
    dx = bn.backward(dy)

    for j in range(3):
        assert bn.dgamma[j] == pytest.approx(
            _numeric_grad(bn, x, dy, "gamma", j), rel=1e-5, abs=1e-7)
        assert bn.dbeta[j] == pytest.approx(
            _numeric_grad(bn, x, dy, "beta", j), rel=1e-5, abs=1e-7)

    h = 1e-6
    dx_numeric = np.zeros_like(x)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            xp = x.copy(); xp[i, j] += h
            xm = x.copy(); xm[i, j] -= h
            dx_numeric[i, j] = ((bn.forward(xp, training=True) * dy).sum()
                                - (bn.forward(xm, training=True) * dy).sum()) / (2 * h)
    assert np.allclose(dx, dx_numeric, rtol=1e-5, atol=1e-7)


def test_backward_requires_training_forward():
    bn = BatchNorm(2)
    with pytest.raises(RuntimeError):
        bn.backward(np.ones((4, 2)))
    bn.forward(np.ones((4, 2)), training=False)
    with pytest.raises(RuntimeError):
        bn.backward(np.ones((4, 2)))


def test_shape_validation():
    bn = BatchNorm(3)
    with pytest.raises(ValueError):
        bn.forward(np.ones((4, 2)), training=True)
