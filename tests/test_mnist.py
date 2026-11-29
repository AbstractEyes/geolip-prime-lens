"""Exact reduced MNIST metric apparatus checks on small synthetic models only."""
import numpy as np
import pytest

from geolip.prime_lens.metric import make_clock, modulation
from geolip.prime_lens.mnist.core import Model


def _matrix_function(matrix, function):
    values, vectors = np.linalg.eigh((matrix + matrix.T) * 0.5)
    return (vectors * function(values)) @ vectors.T


def _probabilities(logits):
    ex = np.exp(logits - logits.max(axis=1, keepdims=True))
    return ex / ex.sum(axis=1, keepdims=True)


@pytest.fixture(scope="module")
def apparatus():
    rng = np.random.default_rng(7)
    model = Model(input_dim=9, hidden=4, classes=3, pair_size=2)
    probe_X = rng.normal(scale=0.3, size=(3, 9))
    train_X = rng.normal(scale=0.3, size=(5, 9))
    labels = np.array([0, 1, 2, 1, 0], dtype=np.int64)
    old = model.init_params(7)
    current = old + rng.normal(scale=0.035, size=old.shape)
    cache, _ = model.fit_metric(old, probe_X, rho=0.1)
    loss, gradient = model.loss_grad(current, train_X, labels)
    return dict(model=model, X=probe_X, train_X=train_X, y=labels, old=old,
                current=current, cache=cache, g=gradient, loss=loss,
                clock=make_clock(9, 7007))


def _dense_base(model, cache, index):
    block = cache["blocks"][index]
    Q = model.block_basis(index, cache["basis"])
    complement = np.eye(Q.shape[0]) - Q @ Q.T
    return Q @ block["B"] @ Q.T + block["background_eigenvalue"] * complement


def _dense_direction(a, arm, alpha=0.2, step=4):
    model, g, cache = a["model"], a["g"], a["cache"]
    z, J = model.dense_logits_jacobian(a["current"], a["X"], center=True)
    z, J = z.reshape(-1), J.reshape(-1, model.parameter_count)
    prime = np.empty_like(g)
    lens = np.empty_like(g)
    for index, (first, last) in enumerate(model.blocks):
        sl = slice(first, last)
        B = a["dense_bases"][index] if "dense_bases" in a else _dense_base(model, cache, index)
        lens[sl] = np.linalg.solve(B, g[sl])
        if arm == "lens" or alpha == 0:
            prime[sl] = lens[sl]
            continue
        mode = "prime" if arm == "scalar" else arm
        S, _ = modulation(z, J[:, sl], step, a["clock"], mode=mode)
        root = _matrix_function(B, np.sqrt)
        M = root @ _matrix_function(S, lambda values: np.exp(alpha * values)) @ root
        prime[sl] = np.linalg.solve(M, g[sl])
    if arm == "scalar" and np.any(g != 0):
        return ((g @ prime) / (g @ lens)) * lens
    return prime


def test_default_mnist_capacity_and_fixed_pair_partition():
    model = Model()
    assert model.parameter_count == 6370
    assert tuple(model.blocks) == (
        (0, 1570), (1570, 3140), (3140, 4710), (4710, 6280), (6280, 6370)
    )


def test_forward_loss_and_all_derivatives_against_direct_reference(apparatus):
    a = apparatus
    model, theta, X, y = a["model"], a["current"], a["train_X"], a["y"]
    U, V = theta[:40].reshape(4, 10), theta[40:].reshape(3, 5)
    augmented = np.column_stack((X, np.ones(len(X))))
    hidden = np.tanh(augmented @ U.T)
    expected_logits = np.column_stack((hidden, np.ones(len(X)))) @ V.T
    logits, actual_hidden = model.forward(theta, X)
    np.testing.assert_allclose(logits, expected_logits, rtol=0, atol=0)
    np.testing.assert_allclose(actual_hidden, hidden, rtol=0, atol=0)
    shifted = expected_logits - expected_logits.max(axis=1, keepdims=True)
    expected_loss = np.mean(np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(y)), y])
    loss, gradient = model.loss_grad(theta, X, y)
    np.testing.assert_allclose(loss, expected_loss, rtol=2e-14, atol=2e-14)
    returned_logits, J = model.dense_logits_jacobian(theta, X)
    np.testing.assert_allclose(returned_logits, logits, rtol=0, atol=0)
    numerical_J = np.empty_like(J)
    numerical_g = np.empty_like(theta)
    for coordinate in range(theta.size):
        epsilon = 2e-6 * max(1.0, abs(theta[coordinate]))
        offset = np.zeros_like(theta)
        offset[coordinate] = epsilon
        numerical_J[:, :, coordinate] = (
            model.forward(theta + offset, X)[0] - model.forward(theta - offset, X)[0]
        ) / (2 * epsilon)
        numerical_g[coordinate] = (
            model.loss_grad(theta + offset, X, y)[0] - model.loss_grad(theta - offset, X, y)[0]
        ) / (2 * epsilon)
    np.testing.assert_allclose(J, numerical_J, rtol=2e-6, atol=2e-9)
    np.testing.assert_allclose(gradient, numerical_g, rtol=2e-5, atol=2e-9)


@pytest.mark.parametrize("center", [False, True])
def test_reduced_jacobians_reconstruct_complete_dense_jacobian(apparatus, center):
    a = apparatus
    model, cache = a["model"], a["cache"]
    logits, pieces = model.logits_jacobian(
        a["current"], a["X"], basis=cache["basis"], center=center
    )
    dense_logits, dense_J = model.dense_logits_jacobian(a["current"], a["X"], center=center)
    np.testing.assert_allclose(logits, dense_logits, rtol=0, atol=0)
    for index, (first, last) in enumerate(model.blocks):
        Q = model.block_basis(index, cache["basis"])
        np.testing.assert_allclose(Q.T @ Q, np.eye(Q.shape[1]), rtol=0, atol=2e-14)
        reconstructed = pieces[index] @ Q.T
        np.testing.assert_allclose(reconstructed, dense_J[:, :, first:last], rtol=3e-12, atol=3e-14)
    if center:
        np.testing.assert_allclose(dense_logits.sum(axis=1), 0.0, rtol=0, atol=2e-14)
        np.testing.assert_allclose(dense_J.sum(axis=1), 0.0, rtol=0, atol=2e-14)


def test_full_dimension_damping_and_reduced_fisher_equal_dense_reference(apparatus):
    a = apparatus
    model, cache = a["model"], a["cache"]
    logits, J = model.dense_logits_jacobian(a["old"], a["X"])
    probability = _probabilities(logits)
    fisher = np.zeros((model.parameter_count, model.parameter_count))
    for i in range(len(a["X"])):
        for label in range(3):
            residual = probability[i].copy()
            residual[label] -= 1.0
            gradient = residual @ J[i]
            fisher += probability[i, label] * np.outer(gradient, gradient) / len(a["X"])
    for index, (first, last) in enumerate(model.blocks):
        block = cache["blocks"][index]
        Q = model.block_basis(index, cache["basis"])
        ambient = last - first
        expected_G = fisher[first:last, first:last]
        np.testing.assert_allclose(Q @ block["raw_G"] @ Q.T, expected_G, rtol=5e-11, atol=5e-14)
        expected_damping = 0.1 * max(np.trace(expected_G) / ambient, 1e-6)
        np.testing.assert_allclose(block["damping"], expected_damping, rtol=5e-12, atol=5e-15)
        values, vectors = np.linalg.eigh(expected_G)
        dense_B = (vectors * np.clip(values + expected_damping, 1e-10, 1e6)) @ vectors.T
        np.testing.assert_allclose(_dense_base(model, cache, index), dense_B, rtol=5e-10, atol=5e-13)
        assert np.linalg.eigvalsh(dense_B).min() > 0
    assert np.linalg.norm(fisher[:20, 40:]) > 1e-8  # The block approximation is intentional.


@pytest.mark.parametrize("arm", ["lens", "prime", "nonprime", "scrambled", "scalar"])
def test_stale_base_current_structure_inverse_action_and_full_update(apparatus, arm):
    a = apparatus
    model = a["model"]
    assert np.linalg.norm(a["current"] - a["old"]) > 1e-3
    expected = _dense_direction(a, arm)
    actual, _ = model.direction(
        a["current"], a["g"], a["X"], a["cache"], 4, arm, a["clock"], alpha=0.2
    )
    np.testing.assert_allclose(actual, expected, rtol=8e-10, atol=8e-10)
    assert np.all(np.isfinite(actual))
    assert a["g"] @ actual > 0
    learning_rate = 0.003
    actual_theta = a["current"] - learning_rate * actual
    expected_theta = a["current"] - learning_rate * expected
    np.testing.assert_allclose(actual_theta, expected_theta, rtol=8e-11, atol=8e-11)
    actual_loss, actual_gradient = model.loss_grad(actual_theta, a["train_X"], a["y"])
    expected_loss, expected_gradient = model.loss_grad(expected_theta, a["train_X"], a["y"])
    np.testing.assert_allclose(actual_loss, expected_loss, rtol=2e-11, atol=2e-11)
    np.testing.assert_allclose(actual_gradient, expected_gradient, rtol=2e-10, atol=2e-11)


def test_alpha_zero_equals_damped_lens_and_scalar_is_global(apparatus):
    a = apparatus
    model = a["model"]
    args = (a["current"], a["g"], a["X"], a["cache"], 4)
    lens, _ = model.direction(*args, "lens", a["clock"])
    zero, _ = model.direction(*args, "prime", a["clock"], alpha=0.0)
    np.testing.assert_allclose(zero, lens, rtol=5e-12, atol=5e-12)
    prime, _ = model.direction(*args, "prime", a["clock"])
    scalar, _ = model.direction(*args, "scalar", a["clock"])
    factor = (a["g"] @ prime) / (a["g"] @ lens)
    np.testing.assert_allclose(scalar, factor * lens, rtol=5e-12, atol=5e-12)
    np.testing.assert_allclose(a["g"] @ scalar, a["g"] @ prime, rtol=5e-12)


def test_centering_norm_and_exponential_preserve_orthogonal_complement(apparatus):
    a = apparatus
    model, cache = a["model"], a["cache"]
    clock = dict(a["clock"])
    clock["phase"] = np.zeros_like(clock["phase"])  # Positive crowding weights at step zero.
    z, J = model.dense_logits_jacobian(a["current"], a["X"], center=True)
    z, J = z.reshape(-1), J.reshape(-1, model.parameter_count)
    first, last = model.blocks[0]
    Q = model.block_basis(0, cache["basis"])
    block = cache["blocks"][0]
    rng = np.random.default_rng(7011)
    v = rng.normal(size=last - first)
    v -= Q @ (Q.T @ v)
    v /= np.linalg.norm(v)
    g = np.zeros(model.parameter_count)
    g[first:last] = v
    S, _ = modulation(z, J[:, first:last], 0, clock)
    S_reduced = Q.T @ S @ Q
    complement_value = float(v @ S @ v)
    ambient, reduced = Q.shape
    np.testing.assert_allclose(
        np.linalg.norm(S, "fro")**2,
        np.linalg.norm(S_reduced, "fro")**2 + (ambient - reduced) * complement_value**2,
        rtol=5e-12, atol=5e-13,
    )
    assert abs(complement_value) > 1e-4
    actual, _ = model.direction(a["current"], g, a["X"], cache, 0, "prime", clock)
    expected = np.exp(-0.2 * complement_value) * v / block["background_eigenvalue"]
    np.testing.assert_allclose(actual[first:last], expected, rtol=8e-10, atol=8e-10)
    # Omitting the centered exponential on Q-perp must be detected.
    wrong = v / block["background_eigenvalue"]
    assert np.linalg.norm(expected - wrong) / np.linalg.norm(expected) > 1e-4


@pytest.mark.parametrize("nearly_dependent", [False, True])
def test_fixed_qr_basis_keeps_all_probe_directions_without_energy_cutoff(nearly_dependent):
    model = Model(input_dim=9, hidden=4, classes=3, pair_size=2)
    rng = np.random.default_rng(7021)
    X = rng.normal(scale=0.2, size=(3, 9))
    X[1] = X[0]
    if nearly_dependent:
        X[1, 3] += 1e-9
    basis = model.prepare_basis(X)
    Qx = basis["input_q"]
    assert Qx.shape == (10, 3)  # No rank/energy threshold changes the fixed dimension.
    augmented = np.column_stack((X, np.ones(len(X))))
    np.testing.assert_allclose(Qx.T @ Qx, np.eye(3), rtol=0, atol=2e-14)
    np.testing.assert_allclose(augmented @ Qx @ Qx.T, augmented, rtol=3e-14, atol=3e-14)
    theta = model.init_params(7)
    logits, reduced = model.logits_jacobian(theta, X, basis=basis, center=True)
    dense_logits, dense = model.dense_logits_jacobian(theta, X, center=True)
    np.testing.assert_allclose(logits, dense_logits, rtol=0, atol=0)
    for index, (first, last) in enumerate(model.blocks):
        Q = model.block_basis(index, basis)
        np.testing.assert_allclose(reduced[index] @ Q.T, dense[:, :, first:last], rtol=5e-12, atol=5e-14)
    cache, _ = model.fit_metric(theta, X, basis=basis)
    assert cache["blocks"][0]["reduced_dim"] == 6


@pytest.mark.parametrize("arm", ["prime", "nonprime", "scrambled"])
def test_probe_relabeling_transports_stable_anchor_ids(apparatus, arm):
    a = apparatus
    model = a["model"]
    perm = np.array([2, 0, 1])
    permuted_X = a["X"][perm]
    permuted_cache, _ = model.fit_metric(a["old"], permuted_X, rho=0.1)
    clock = dict(a["clock"])
    clock["ids"] = a["clock"]["ids"].reshape(3, 3)[perm].reshape(-1)
    original, _ = model.direction(a["current"], a["g"], a["X"], a["cache"], 4, arm, a["clock"])
    permuted, _ = model.direction(a["current"], a["g"], permuted_X, permuted_cache, 4, arm, clock)
    np.testing.assert_allclose(permuted, original, rtol=8e-10, atol=8e-10)


def test_input_coordinate_rotation_preserves_model_gradient_and_metric(apparatus):
    a = apparatus
    model = a["model"]
    R, _ = np.linalg.qr(np.random.default_rng(7031).normal(size=(9, 9)))

    def transport(vector):
        result = vector.copy()
        incoming = result[:40].reshape(4, 10)
        incoming[:, :9] = incoming[:, :9] @ R
        return result

    old, current = transport(a["old"]), transport(a["current"])
    X, train_X = a["X"] @ R, a["train_X"] @ R
    cache, _ = model.fit_metric(old, X, rho=0.1)
    loss, g = model.loss_grad(current, train_X, a["y"])
    np.testing.assert_allclose(model.forward(current, train_X)[0], model.forward(a["current"], a["train_X"])[0], rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(loss, a["loss"], rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(g, transport(a["g"]), rtol=3e-12, atol=3e-13)
    original, _ = model.direction(a["current"], a["g"], a["X"], a["cache"], 4, "prime", a["clock"])
    rotated, _ = model.direction(current, g, X, cache, 4, "prime", a["clock"])
    np.testing.assert_allclose(rotated, transport(original), rtol=8e-10, atol=8e-10)


@pytest.mark.parametrize("arm", ["lens", "prime", "nonprime", "scrambled", "scalar"])
def test_zero_gradient_remains_finite_stationary(apparatus, arm):
    a = apparatus
    zero = np.zeros_like(a["g"])
    result, diagnostics = a["model"].direction(a["current"], zero, a["X"], a["cache"], 4, arm, a["clock"])
    np.testing.assert_array_equal(result, zero)
    if arm == "scalar":
        assert diagnostics["scalar_zero_gradient"] is True
        assert diagnostics["scalar_numerator"] is None
        assert diagnostics["scalar_denominator"] is None


@pytest.mark.parametrize("output_scale", [0.0, 1e-20])
def test_zero_and_subfloor_incoming_pullbacks_match_dense_formula(apparatus, output_scale):
    a = dict(apparatus)
    a["current"] = a["current"].copy()
    a["current"][40:] *= output_scale
    expected = _dense_direction(a, "prime")
    actual, _ = a["model"].direction(
        a["current"], a["g"], a["X"], a["cache"], 4, "prime", a["clock"]
    )
    np.testing.assert_allclose(actual, expected, rtol=8e-10, atol=8e-10)
    assert np.all(np.isfinite(actual))


def test_tiny_scalar_gradient_preserves_unfloored_positive_ratio(apparatus):
    a = dict(apparatus)
    unit = a["g"] / np.linalg.norm(a["g"])
    tiny = unit * 1e-150
    args = (a["current"], tiny, a["X"], a["cache"], 4)
    prime, _ = a["model"].direction(*args, "prime", a["clock"])
    lens, _ = a["model"].direction(*args, "lens", a["clock"])
    scalar, diagnostics = a["model"].direction(*args, "scalar", a["clock"])
    numerator, denominator = float(tiny @ prime), float(tiny @ lens)
    assert np.isfinite(numerator) and numerator > 0
    assert np.isfinite(denominator) and denominator > 0
    np.testing.assert_allclose(diagnostics["scalar_numerator"] / numerator, 1.0, rtol=3e-12)
    np.testing.assert_allclose(diagnostics["scalar_denominator"] / denominator, 1.0, rtol=3e-12)
    np.testing.assert_allclose(diagnostics["scalar_multiplier"], numerator / denominator, rtol=3e-12)
    np.testing.assert_allclose(
        scalar / 1e-150, ((numerator / denominator) * lens) / 1e-150,
        rtol=5e-12, atol=5e-12,
    )
    a["g"] = unit
    np.testing.assert_allclose(scalar / 1e-150, _dense_direction(a, "scalar"), rtol=8e-10, atol=8e-10)


@pytest.mark.parametrize("arm", ["lens", "prime", "scalar"])
def test_underflowed_nonzero_descent_is_explicit_failure(apparatus, arm):
    a = apparatus
    tiny = a["g"] / np.linalg.norm(a["g"]) * 1e-200
    assert np.any(tiny != 0)
    with pytest.raises(ValueError, match="descent|underflow"):
        a["model"].direction(a["current"], tiny, a["X"], a["cache"], 4, arm, a["clock"])


def _independent_dense_bases(model, theta, X):
    logits, J = model.dense_logits_jacobian(theta, X)
    probability = _probabilities(logits)
    result = []
    for first, last in model.blocks:
        d = last - first
        G = np.zeros((d, d))
        for row in range(len(X)):
            C = np.diag(probability[row]) - np.outer(probability[row], probability[row])
            Ji = J[row, :, first:last]
            G += Ji.T @ C @ Ji / len(X)
        G = (G + G.T) * 0.5
        damping = 0.1 * max(np.trace(G) / d, 1e-6)
        values, vectors = np.linalg.eigh(G)
        result.append((vectors * np.clip(values + damping, 1e-10, 1e6)) @ vectors.T)
    return result


@pytest.mark.parametrize("arm", ["lens", "prime", "nonprime", "scrambled", "scalar"])
def test_five_step_dense_reduced_trajectory_with_stale_geometry(apparatus, arm):
    a = apparatus
    model = a["model"]
    reduced_theta = a["current"].copy()
    dense_theta = a["current"].copy()
    learning_rate = 1e-4
    reduced_cache = None
    dense_bases = None
    for step in range(5):
        if step % 3 == 0:
            reduced_cache, _ = model.fit_metric(reduced_theta, a["X"], rho=0.1)
            dense_bases = _independent_dense_bases(model, dense_theta, a["X"])
        reduced_loss, reduced_g = model.loss_grad(reduced_theta, a["train_X"], a["y"])
        dense_loss, dense_g = model.loss_grad(dense_theta, a["train_X"], a["y"])
        np.testing.assert_allclose(reduced_loss, dense_loss, rtol=2e-10, atol=2e-11)
        np.testing.assert_allclose(reduced_g, dense_g, rtol=2e-9, atol=2e-10)
        reduced_direction, _ = model.direction(
            reduced_theta, reduced_g, a["X"], reduced_cache, step, arm, a["clock"]
        )
        reference = dict(a, current=dense_theta, g=dense_g, cache=reduced_cache,
                         dense_bases=dense_bases)
        dense_direction = _dense_direction(reference, arm, step=step)
        np.testing.assert_allclose(reduced_direction, dense_direction, rtol=5e-9, atol=5e-9)
        reduced_theta -= learning_rate * reduced_direction
        dense_theta -= learning_rate * dense_direction
        np.testing.assert_allclose(reduced_theta, dense_theta, rtol=2e-9, atol=2e-10)
        np.testing.assert_allclose(
            model.forward(reduced_theta, a["train_X"])[0],
            model.forward(dense_theta, a["train_X"])[0],
            rtol=2e-9, atol=2e-10,
        )