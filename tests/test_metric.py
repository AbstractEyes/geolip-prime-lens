"""Scientific apparatus checks; no tuning or held evaluation is performed here."""
import numpy as np
import pytest

from geolip.prime_lens.metric import (
    crowding,
    make_clock,
    metric_direction,
    modulation,
    normalized_pullback,
)


def _symmetric_function(matrix, function):
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    return (eigenvectors * function(eigenvalues)) @ eigenvectors.T


@pytest.fixture
def apparatus():
    rng = np.random.default_rng(7001)
    p, n = 5, 11
    q, _ = np.linalg.qr(rng.normal(size=(p, p)))
    B = (q * np.geomspace(0.2, 30.0, p)) @ q.T
    raw = rng.normal(size=(p, p))
    S = (raw + raw.T) / 2
    S -= np.trace(S) * np.eye(p) / p
    S /= np.linalg.norm(S, "fro")
    return {
        "B": B,
        "S": S,
        "g": rng.normal(size=p),
        "z": rng.normal(size=n),
        "J": rng.normal(size=(n, p)),
        "clock": make_clock(n, 7021),
        "rotation": np.linalg.qr(rng.normal(size=(p, p)))[0],
        "permutation": rng.permutation(n),
    }


def test_alpha_zero_is_exact_lens(apparatus):
    a = apparatus
    result = metric_direction(a["g"], a["B"], a["S"], alpha=0.0)
    np.testing.assert_array_equal(result.direction, np.linalg.solve(a["B"], a["g"]))


@pytest.mark.parametrize("alpha", [-0.2, 0.2])
def test_noncommuting_metric_solve_spd_bounds_and_descent(apparatus, alpha):
    a = apparatus
    B, S, g = a["B"], a["S"], a["g"]
    assert np.linalg.norm(B @ S - S @ B) > 0.1
    root = _symmetric_function(B, np.sqrt)
    exponential = _symmetric_function(S, lambda v: np.exp(alpha * v))
    M = root @ exponential @ root
    result = metric_direction(g, B, S, alpha=alpha)

    np.testing.assert_allclose(result.direction, np.linalg.solve(M, g), rtol=3e-12, atol=3e-12)
    np.testing.assert_allclose(M @ result.direction, g, rtol=3e-12, atol=3e-12)
    assert np.all(np.isfinite(result.direction))
    assert np.linalg.norm(result.direction) > 0
    assert g @ result.direction > 0  # Caller subtracts this direction.
    assert np.linalg.eigvalsh(M).min() > 0
    tolerance = 2e-12 * np.linalg.norm(B, 2)
    assert np.linalg.eigvalsh(M - np.exp(-abs(alpha)) * B).min() >= -tolerance
    assert np.linalg.eigvalsh(np.exp(abs(alpha)) * B - M).min() >= -tolerance

    # The test must reject treating B and S as commuting matrices.
    wrong = np.linalg.solve(B @ exponential, g)
    assert np.linalg.norm(wrong - result.direction) / np.linalg.norm(result.direction) > 1e-3


def test_scalar_control_matches_linear_improvement_and_lens_direction(apparatus):
    a = apparatus
    prime = metric_direction(a["g"], a["B"], a["S"])
    scalar = metric_direction(a["g"], a["B"], a["S"], scalar=True)
    lens = np.linalg.solve(a["B"], a["g"])
    expected_scale = (a["g"] @ prime.direction) / (a["g"] @ lens)
    np.testing.assert_allclose(scalar.direction, expected_scale * lens, rtol=3e-12, atol=3e-12)
    np.testing.assert_allclose(a["g"] @ scalar.direction, a["g"] @ prime.direction, rtol=3e-12)
    assert expected_scale > 0


def test_zero_gradient_is_finite_stationary_direction(apparatus):
    a = apparatus
    for scalar in (False, True):
        result = metric_direction(np.zeros(5), a["B"], a["S"], scalar=scalar)
        np.testing.assert_array_equal(result.direction, np.zeros(5))


def test_normalized_pullback_preserves_parameter_dimension_and_floor():
    J = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0], [1e-14, 0.0, 0.0]])
    U, diagnostics = normalized_pullback(J)
    assert U.shape == J.shape
    np.testing.assert_allclose(U[0], [0.6, 0.8, 0.0], rtol=0, atol=1e-15)
    np.testing.assert_array_equal(U[1], np.zeros(3))
    np.testing.assert_allclose(U[2], [0.01, 0.0, 0.0], rtol=1e-14)
    assert isinstance(diagnostics, dict)
    assert np.all(np.isfinite(U))


def test_crowding_excludes_self_and_retains_continuous_weights():
    z = np.array([0.0, 0.5, 2.0])
    expected = np.array([
        (np.exp(-0.5) + np.exp(-8.0)) / 2,
        (np.exp(-0.5) + np.exp(-4.5)) / 2,
        (np.exp(-8.0) + np.exp(-4.5)) / 2,
    ])
    np.testing.assert_allclose(crowding(z), expected, rtol=2e-14, atol=2e-14)
    perturbation = crowding(z + np.array([0.0, 1e-7, 0.0])) - crowding(z)
    assert 0 < np.linalg.norm(perturbation) < 1e-5


@pytest.mark.parametrize("n", [6, 11, 32])
def test_nonprime_clock_matches_range_mean_rms_and_is_seed_deterministic(n):
    first = make_clock(n, 7301)
    second = make_clock(n, 7301)
    for key in ("prime", "nonprime", "phase", "ids", "scramble"):
        np.testing.assert_array_equal(first[key], second[key])
    prime, nonprime = first["prime"], first["nonprime"]
    np.testing.assert_allclose(
        [prime.min(), prime.max(), prime.mean(), np.mean(prime**2)],
        [nonprime.min(), nonprime.max(), nonprime.mean(), np.mean(nonprime**2)],
        rtol=3e-13,
        atol=3e-14,
    )
    assert np.linalg.norm(prime - nonprime) > 1e-6
    assert np.array_equal(np.sort(first["ids"]), np.arange(n))
    assert np.array_equal(np.sort(first["scramble"]), np.arange(n))
    assert not np.array_equal(first["phase"], make_clock(n, 7302)["phase"])


@pytest.mark.parametrize("mode", ["prime", "nonprime", "scrambled", "monotone"])
def test_modulation_is_centered_symmetric_bounded_and_relabel_equivariant(apparatus, mode):
    a = apparatus
    S, diagnostics = modulation(a["z"], a["J"], 7, a["clock"], mode=mode)
    np.testing.assert_allclose(S, S.T, rtol=0, atol=2e-14)
    assert abs(np.trace(S)) < 2e-14
    assert np.linalg.norm(S, 2) <= 1 + 2e-14
    np.testing.assert_allclose(np.linalg.norm(S, "fro"), 1.0, rtol=3e-13, atol=3e-14)
    assert isinstance(diagnostics, dict)

    perm = a["permutation"]
    permuted, _ = modulation(
        a["z"][perm], a["J"][perm], 7, a["clock"], mode=mode,
        ids=a["clock"]["ids"][perm],
    )
    np.testing.assert_allclose(permuted, S, rtol=3e-13, atol=3e-14)


def test_relabel_parity_test_detects_omitted_id_permutation(apparatus):
    a = apparatus
    original, _ = modulation(a["z"], a["J"], 7, a["clock"])
    perm = a["permutation"]
    faulty, _ = modulation(a["z"][perm], a["J"][perm], 7, a["clock"])
    assert np.linalg.norm(faulty - original) > 1e-3


@pytest.mark.parametrize("mode", ["prime", "nonprime", "scrambled", "monotone"])
def test_parameter_rotation_transforms_modulation_and_step(apparatus, mode):
    a = apparatus
    R = a["rotation"]
    S, _ = modulation(a["z"], a["J"], 9, a["clock"], mode=mode)
    rotated_S, _ = modulation(a["z"], a["J"] @ R, 9, a["clock"], mode=mode)
    np.testing.assert_allclose(rotated_S, R.T @ S @ R, rtol=3e-12, atol=3e-13)
    original = metric_direction(a["g"], a["B"], S)
    rotated = metric_direction(R.T @ a["g"], R.T @ a["B"] @ R, rotated_S)
    np.testing.assert_allclose(rotated.direction, R.T @ original.direction, rtol=5e-12, atol=5e-12)


def test_zero_pullbacks_produce_no_modulation(apparatus):
    a = apparatus
    S, _ = modulation(a["z"], np.zeros_like(a["J"]), 3, a["clock"])
    np.testing.assert_array_equal(S, np.zeros((5, 5)))


@pytest.mark.parametrize("fault", ["shape", "nan_gradient", "indefinite", "nonsymmetric", "nan_modulation"])
def test_metric_refuses_invalid_inputs(apparatus, fault):
    a = apparatus
    g, B, S = a["g"].copy(), a["B"].copy(), a["S"].copy()
    if fault == "shape":
        g = g[:-1]
    elif fault == "nan_gradient":
        g[0] = np.nan
    elif fault == "indefinite":
        B = np.diag([1.0, 1.0, 1.0, 1.0, -1.0])
    elif fault == "nonsymmetric":
        B[0, 1] += 0.1
    elif fault == "nan_modulation":
        S[0, 0] = np.nan
    with pytest.raises(ValueError):
        metric_direction(g, B, S)


def test_pullback_refuses_consumer_dimension_injection(apparatus):
    a = apparatus
    with pytest.raises(ValueError):
        modulation(a["z"], a["J"].T, 1, a["clock"])


@pytest.mark.parametrize("task", ["quadratic", "nonlinear"])
def test_problem_gradient_and_consumer_jacobian_against_finite_differences(task):
    from geolip.prime_lens.problems import make_problem

    problem = make_problem(task, 7)
    x = problem.x0.copy()
    loss, gradient = problem.loss_grad(x)
    z, J = problem.consumer(x)
    approximate_gradient = np.empty_like(x)
    approximate_J = np.empty_like(J)
    for i in range(x.size):
        h = 1e-6 * max(1.0, abs(x[i]))
        offset = np.zeros_like(x)
        offset[i] = h
        approximate_gradient[i] = (
            problem.loss_grad(x + offset)[0] - problem.loss_grad(x - offset)[0]
        ) / (2 * h)
        approximate_J[:, i] = (
            problem.consumer(x + offset)[0] - problem.consumer(x - offset)[0]
        ) / (2 * h)
    assert np.isfinite(loss) and loss > 0
    np.testing.assert_allclose(gradient, approximate_gradient, rtol=2e-6, atol=1e-8)
    np.testing.assert_allclose(J, approximate_J, rtol=3e-7, atol=1e-8)
    assert z.size == J.shape[0] and x.size == J.shape[1]


@pytest.mark.parametrize("task", ["quadratic", "nonlinear"])
def test_problem_seed_reproduction_known_solution_and_curvature(task):
    from geolip.prime_lens.problems import make_problem

    problem = make_problem(task, 7)
    duplicate = make_problem(task, 7)
    np.testing.assert_array_equal(problem.x0, duplicate.x0)
    np.testing.assert_array_equal(problem.star, duplicate.star)
    np.testing.assert_array_equal(problem.A, duplicate.A)
    loss, gradient = problem.loss_grad(problem.star)
    assert abs(loss) < 1e-25
    assert np.linalg.norm(gradient) < 1e-12
    assert problem.error(problem.star) == 0.0
    assert problem.error(problem.x0) > 1e-3
    raw = problem.raw_curvature(problem.x0)
    np.testing.assert_allclose(raw, raw.T, rtol=0, atol=1e-12)
    assert np.linalg.eigvalsh(raw).min() > 0
    if task == "quadratic":
        np.testing.assert_allclose(np.linalg.cond(problem.H), 1e4, rtol=1e-10)
    else:
        np.testing.assert_allclose(np.linalg.cond(problem.A), 30.0, rtol=1e-12)
        np.testing.assert_allclose(np.max(np.abs(problem.A @ problem.star)), 1.0, rtol=1e-12)
        np.testing.assert_allclose(problem.y, np.tanh(problem.A @ problem.star), rtol=0, atol=0)