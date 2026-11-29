"""Classifier derivative and metric apparatus tests; no data or model evaluation."""
import numpy as np
import pytest

from geolip.prime_lens.classifiers.core import (
    direction,
    fit_metric,
    forward,
    init_params,
    logits_jacobian,
    loss_grad,
)
from geolip.prime_lens.metric import make_clock, metric_direction, modulation

BLOCKS = ((0, 130), (130, 260), (260, 390), (390, 460))


@pytest.fixture(scope="module")
def small_classifier():
    rng = np.random.default_rng(7)
    theta = init_params(7)
    X = rng.normal(scale=0.3, size=(3, 64))
    labels = np.array([0, 3, 8], dtype=np.int64)
    return theta, X, labels


@pytest.fixture(scope="module")
def prepared_classifier(small_classifier):
    theta, X, labels = small_classifier
    cache, diagnostics = fit_metric(theta, X, rho=0.1)
    _, g = loss_grad(theta, X, labels)
    return theta, X, g, cache, diagnostics, make_clock(len(X) * 10, 7007)


def _probabilities(logits):
    exponential = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exponential / exponential.sum(axis=1, keepdims=True)


def test_parameter_layout_shapes_and_seed_reproduction(small_classifier):
    theta, X, _ = small_classifier
    assert theta.shape == (460,)
    np.testing.assert_array_equal(theta, init_params(7))
    assert not np.array_equal(theta, init_params(8))
    logits, hidden = forward(theta, X)
    assert logits.shape == (3, 10)
    assert hidden.shape == (3, 6)
    assert np.all(np.isfinite(logits))
    assert np.all(np.abs(hidden) <= 1.0)


def test_all_analytic_logit_and_loss_derivatives_by_finite_difference(small_classifier):
    theta, X, labels = small_classifier
    _, gradient = loss_grad(theta, X, labels)
    logits, J = logits_jacobian(theta, X)
    np.testing.assert_allclose(logits, forward(theta, X)[0], rtol=0, atol=0)
    assert J.shape == (3, 10, 460)
    numerical_J = np.empty_like(J)
    numerical_gradient = np.empty_like(theta)
    for index in range(theta.size):
        h = 2e-6 * max(1.0, abs(theta[index]))
        delta = np.zeros_like(theta)
        delta[index] = h
        numerical_J[:, :, index] = (
            forward(theta + delta, X)[0] - forward(theta - delta, X)[0]
        ) / (2 * h)
        numerical_gradient[index] = (
            loss_grad(theta + delta, X, labels)[0]
            - loss_grad(theta - delta, X, labels)[0]
        ) / (2 * h)
    np.testing.assert_allclose(J, numerical_J, rtol=2e-6, atol=2e-9)
    np.testing.assert_allclose(gradient, numerical_gradient, rtol=2e-5, atol=2e-9)


def test_centered_consumer_removes_input_dependent_common_logit_shift(small_classifier):
    theta, X, labels = small_classifier
    shift = np.array([0.2, -0.1, 0.3, -0.2, 0.1, 0.4, -0.3])
    shifted = theta.copy()
    shifted[390:] += np.tile(shift, 10)
    raw, _ = logits_jacobian(theta, X)
    raw_shifted, _ = logits_jacobian(shifted, X)
    assert np.linalg.norm(raw_shifted - raw) > 1e-3
    centered, J = logits_jacobian(theta, X, center=True)
    centered_shifted, J_shifted = logits_jacobian(shifted, X, center=True)
    np.testing.assert_allclose(centered_shifted, centered, rtol=2e-13, atol=2e-14)
    np.testing.assert_allclose(J_shifted, J, rtol=2e-13, atol=2e-14)
    np.testing.assert_allclose(centered.sum(axis=1), 0.0, rtol=0, atol=3e-14)
    np.testing.assert_allclose(J.sum(axis=1), 0.0, rtol=0, atol=3e-14)
    loss, gradient = loss_grad(theta, X, labels)
    shifted_loss, shifted_gradient = loss_grad(shifted, X, labels)
    np.testing.assert_allclose(shifted_loss, loss, rtol=2e-13, atol=2e-14)
    np.testing.assert_allclose(shifted_gradient, gradient, rtol=2e-12, atol=2e-14)


def test_block_ggn_equals_direct_model_label_expected_fisher(prepared_classifier):
    theta, X, _, cache, _, _ = prepared_classifier
    logits, J = logits_jacobian(theta, X)
    probabilities = _probabilities(logits)
    fisher = np.zeros((theta.size, theta.size))
    for sample in range(len(X)):
        for label in range(10):
            residual = probabilities[sample].copy()
            residual[label] -= 1.0
            label_gradient = residual @ J[sample]
            fisher += probabilities[sample, label] * np.outer(label_gradient, label_gradient) / len(X)

    assert cache["parameter_count"] == 460
    assert cache["probe_count"] == len(X)
    assert [(block["start"], block["stop"]) for block in cache["blocks"]] == list(BLOCKS)
    # Cross-block information exists in the full Fisher but is intentionally omitted.
    assert np.linalg.norm(fisher[:130, 390:]) > 1e-8
    for block in cache["blocks"]:
        start, stop = block["start"], block["stop"]
        d = stop - start
        direct = fisher[start:stop, start:stop]
        np.testing.assert_allclose(block["raw_G"], direct, rtol=3e-11, atol=3e-14)
        damping = 0.1 * max(np.trace(direct) / d, 1e-6)
        eigenvalues, eigenvectors = np.linalg.eigh(direct)
        damped = np.clip(eigenvalues + damping, 1e-10, 1e6)
        expected_B = (eigenvectors * damped) @ eigenvectors.T
        np.testing.assert_allclose(block["B"], expected_B, rtol=3e-10, atol=3e-13)
        assert block["B"].shape == (d, d)
        assert np.linalg.eigvalsh(block["B"]).min() > 0
        identity = block["inverse_root"] @ block["B"] @ block["inverse_root"]
        np.testing.assert_allclose(identity, np.eye(d), rtol=3e-10, atol=3e-10)


def test_lens_is_ordinary_damped_block_solve(prepared_classifier):
    theta, X, g, cache, _, clock = prepared_classifier
    actual, _ = direction(theta, g, X, cache, step=4, arm="lens", clock=clock)
    expected = np.zeros_like(g)
    for block in cache["blocks"]:
        sl = slice(block["start"], block["stop"])
        expected[sl] = np.linalg.solve(block["B"], g[sl])
    np.testing.assert_allclose(actual, expected, rtol=5e-10, atol=5e-11)
    assert g @ actual > 0
    assert np.all(np.isfinite(actual))


@pytest.mark.parametrize("arm", ["prime", "nonprime", "scrambled"])
def test_cached_modulation_matches_standalone_v1_metric(prepared_classifier, arm):
    theta, X, g, cache, _, clock = prepared_classifier
    actual, _ = direction(theta, g, X, cache, step=4, arm=arm, clock=clock)
    z, J = logits_jacobian(theta, X, center=True)
    z, J = z.reshape(-1), J.reshape(-1, theta.size)
    expected = np.zeros_like(g)
    for block in cache["blocks"]:
        sl = slice(block["start"], block["stop"])
        S, _ = modulation(z, J[:, sl], 4, clock, mode=arm)
        assert abs(np.trace(S)) < 2e-13
        assert np.linalg.norm(S, 2) <= 1.0 + 2e-13
        np.testing.assert_allclose(np.linalg.norm(S, "fro"), 1.0, rtol=3e-12, atol=3e-13)
        expected[sl] = metric_direction(g[sl], block["B"], S, alpha=0.2).direction
    np.testing.assert_allclose(actual, expected, rtol=5e-10, atol=5e-11)
    assert np.all(np.isfinite(actual))
    assert np.linalg.norm(actual) > 0
    assert g @ actual > 0


def test_global_scalar_control_matches_prime_linear_improvement(prepared_classifier):
    theta, X, g, cache, _, clock = prepared_classifier
    lens, _ = direction(theta, g, X, cache, step=4, arm="lens", clock=clock)
    prime, _ = direction(theta, g, X, cache, step=4, arm="prime", clock=clock)
    scalar, _ = direction(theta, g, X, cache, step=4, arm="scalar", clock=clock)
    factor = (g @ prime) / (g @ lens)
    assert factor > 0
    np.testing.assert_allclose(scalar, factor * lens, rtol=5e-10, atol=5e-11)
    np.testing.assert_allclose(g @ scalar, g @ prime, rtol=5e-12, atol=5e-12)


@pytest.mark.parametrize("arm", ["lens", "prime", "nonprime", "scrambled", "scalar"])
def test_zero_gradient_is_stationary_and_finite(prepared_classifier, arm):
    theta, X, g, cache, _, clock = prepared_classifier
    result, _ = direction(theta, np.zeros_like(g), X, cache, step=4, arm=arm, clock=clock)
    np.testing.assert_array_equal(result, np.zeros_like(g))
    assert np.all(np.isfinite(result))
