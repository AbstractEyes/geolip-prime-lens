"""Analytic 64 -> 6 tanh -> 10 classifier and cached block metric actions.

All 460 parameters are trained. Theta packs U(6,65), with an incoming bias
column, followed by V(10,7), with an output bias column. Parameter blocks group
pairs of incoming neurons (three blocks of 130) and the full output layer (70).

Loss is mean, unregularized softmax cross-entropy. Curvature is the expected-label
Fisher/GGN on the caller's fixed training probes, with cross-block entries dropped.
The alpha-zero Lens action is precisely this damped, stale block-Fisher action,
not a distinct optimizer. Positive directions are returned; callers subtract them.
"""
from __future__ import annotations

from time import perf_counter
from typing import Any, Mapping

import numpy as np

from ..metric import crowding, normalized_pullback

INPUT_DIM = 64
HIDDEN = 6
CLASSES = 10
PARAMETERS = 460
BLOCKS = ((0, 130), (130, 260), (260, 390), (390, 460))
ALPHA = 0.2

__all__ = ["init_params", "forward", "loss_grad", "metrics", "logits_jacobian",
           "fit_metric", "direction"]


def _array(value: Any, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a real numeric array") from exc
    if shape is not None and result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite")
    return result


def _inputs(theta: Any, X: Any) -> tuple[np.ndarray, np.ndarray]:
    parameters = _array(theta, "theta", (PARAMETERS,))
    data = _array(X, "X")
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] != INPUT_DIM:
        raise ValueError("X must have nonempty shape (n,64)")
    return parameters, data


def _labels(y: Any, n: int) -> np.ndarray:
    labels = np.asarray(y)
    if labels.shape != (n,) or labels.dtype.kind not in "iu":
        raise ValueError("y must contain one integer class per example")
    if np.any(labels < 0) or np.any(labels >= CLASSES):
        raise ValueError("y classes must be between zero and nine")
    return labels.astype(np.int64, copy=False)


def init_params(seed: int, input_dim: int = 64, hidden: int = 6,
                classes: int = 10) -> np.ndarray:
    """Deterministic Gaussian weights and zero biases.

    This experiment deliberately supports only the fixed 64/6/10 architecture.
    Dimensions are explicit arguments to make unsupported capacity changes fail.
    """
    if (input_dim, hidden, classes) != (INPUT_DIM, HIDDEN, CLASSES):
        raise ValueError("the preregistered architecture is fixed at 64/6/10")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = np.random.default_rng(int(seed))
    U = np.zeros((HIDDEN, INPUT_DIM + 1), dtype=np.float64)
    V = np.zeros((CLASSES, HIDDEN + 1), dtype=np.float64)
    std_u = np.sqrt(2.0 / (INPUT_DIM + HIDDEN))
    std_v = np.sqrt(2.0 / (HIDDEN + CLASSES))
    U[:, :INPUT_DIM] = rng.normal(0.0, std_u, (HIDDEN, INPUT_DIM))
    V[:, :HIDDEN] = rng.normal(0.0, std_v, (CLASSES, HIDDEN))
    return np.concatenate((U.ravel(), V.ravel()))


def _state(theta: Any, X: Any) -> tuple[np.ndarray, ...]:
    parameters, data = _inputs(theta, X)
    U = parameters[:390].reshape(HIDDEN, INPUT_DIM + 1)
    V = parameters[390:].reshape(CLASSES, HIDDEN + 1)
    augmented = np.concatenate((data, np.ones((data.shape[0], 1))), axis=1)
    with np.errstate(over="raise", invalid="raise"):
        try:
            preactivation = augmented @ U.T
            hidden = np.tanh(preactivation)
            hidden_augmented = np.concatenate((hidden, np.ones((data.shape[0], 1))), axis=1)
            logits = hidden_augmented @ V.T
        except FloatingPointError as exc:
            raise ValueError("model forward computation overflowed") from exc
    if not np.all(np.isfinite(logits)):
        raise ValueError("model logits must be finite")
    return U, V, augmented, hidden, hidden_augmented, logits


def forward(theta: Any, X: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return uncentered logits (n,10) and hidden activations (n,6)."""
    _, _, _, hidden, _, logits = _state(theta, X)
    return logits, hidden


def _probabilities(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    with np.errstate(under="ignore"):
        exponent = np.exp(shifted)
    sums = np.sum(exponent, axis=1, keepdims=True)
    probability = exponent / sums
    return probability, shifted, np.log(sums[:, 0])


def loss_grad(theta: Any, X: Any, y: Any) -> tuple[float, np.ndarray]:
    """Mean stable softmax CE and the analytic gradient of all 460 parameters."""
    _, V, augmented, hidden, hidden_augmented, logits = _state(theta, X)
    n = logits.shape[0]
    labels = _labels(y, n)
    probability, shifted, logsum = _probabilities(logits)
    loss = float(np.mean(logsum - shifted[np.arange(n), labels]))
    delta = probability.copy()
    delta[np.arange(n), labels] -= 1.0
    grad_v = delta.T @ hidden_augmented / n
    grad_u = ((delta @ V[:, :HIDDEN]) * (1.0 - hidden * hidden)).T @ augmented / n
    gradient = np.concatenate((grad_u.ravel(), grad_v.ravel()))
    if not np.isfinite(loss) or not np.all(np.isfinite(gradient)):
        raise ValueError("loss and gradient must be finite")
    return loss, gradient


def metrics(theta: Any, X: Any, y: Any) -> tuple[float, float]:
    """Return mean CE and accuracy as a fraction, without computing gradients."""
    logits, _ = forward(theta, X)
    labels = _labels(y, logits.shape[0])
    _, shifted, logsum = _probabilities(logits)
    loss = float(np.mean(logsum - shifted[np.arange(logits.shape[0]), labels]))
    accuracy = float(np.mean(np.argmax(logits, axis=1) == labels))
    if not np.isfinite(loss):
        raise ValueError("metric CE must be finite")
    return loss, accuracy


def _timed_jacobian(theta: Any, X: Any, center: bool) -> tuple[np.ndarray, np.ndarray, float, float]:
    start = perf_counter()
    _, V, augmented, hidden, hidden_augmented, logits = _state(theta, X)
    probe_seconds = perf_counter() - start
    start = perf_counter()
    n = logits.shape[0]
    jacobian = np.zeros((n, CLASSES, PARAMETERS), dtype=np.float64)
    coefficients = V[None, :, :HIDDEN] * (1.0 - hidden * hidden)[:, None, :]
    jacobian[:, :, :390] = (
        coefficients[:, :, :, None] * augmented[:, None, None, :]
    ).reshape(n, CLASSES, 390)
    for class_id in range(CLASSES):
        start_v = 390 + class_id * (HIDDEN + 1)
        jacobian[:, class_id, start_v:start_v + HIDDEN + 1] = hidden_augmented
    if center:
        logits = logits - np.mean(logits, axis=1, keepdims=True)
        jacobian -= np.mean(jacobian, axis=1, keepdims=True)
    if not np.all(np.isfinite(jacobian)):
        raise ValueError("logit Jacobian must be finite")
    jacobian_seconds = perf_counter() - start
    return logits, jacobian, probe_seconds, jacobian_seconds


def logits_jacobian(theta: Any, X: Any, center: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return logits and their analytic (n,10,460) Jacobian.

    center=True subtracts the per-example class mean from both logits and J.
    This removes the softmax-invariant common-logit gauge from the consumers.
    No gradient is stopped through the consumer map.
    """
    if not isinstance(center, (bool, np.bool_)):
        raise ValueError("center must be boolean")
    logits, jacobian, _, _ = _timed_jacobian(theta, X, bool(center))
    return logits, jacobian


def _diagnostics() -> dict[str, Any]:
    return {
        "probe_seconds": 0.0, "jacobian_seconds": 0.0,
        "curvature_seconds": 0.0, "factor_seconds": 0.0,
        "modulation_seconds": 0.0, "solve_seconds": 0.0,
        "probe_forward_passes": 0, "probe_examples": 0,
        "jacobian_evaluations": 0, "curvature_refreshes": 0,
        "factorizations": 0, "metric_solves": 0,
        "zero_pullbacks": 0, "pullback_floor_hits": 0,
        "norm_floor_hits": 0, "fallbacks": 0, "blocks": [],
    }


def fit_metric(theta: Any, Xprobe: Any, rho: float = 0.1) -> tuple[dict[str, Any], dict[str, Any]]:
    """Cache the four damped expected-Fisher/GGN principal block factors.

    G = mean_examples J.T [diag(p)-p p.T] J. Damping per block is
    rho * max(trace(G)/d,1e-6). Eigenvalues are clipped to [1e-10,1e6]
    AFTER damping. Substantive negative raw curvature is refused. Tiny raw
    negative eigenvalues are reported, not silently changed before damping.

    The fixed probes must be training examples. Cache reuse means stale
    geometry by design; no current theta comparison invalidates the cache.
    """
    if isinstance(rho, (bool, np.bool_)) or not np.isscalar(rho):
        raise ValueError("rho must be finite and positive")
    try:
        rho = float(rho)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("rho must be finite and positive") from exc
    if not np.isfinite(rho) or rho <= 0.0:
        raise ValueError("rho must be finite and positive")
    logits, jacobian, probe_time, jacobian_time = _timed_jacobian(theta, Xprobe, False)
    probability, _, _ = _probabilities(logits)
    n = logits.shape[0]
    diagnostic = _diagnostics()
    diagnostic.update(probe_seconds=probe_time, jacobian_seconds=jacobian_time,
                      probe_forward_passes=1, probe_examples=n,
                      jacobian_evaluations=n, curvature_refreshes=1)
    cached = []
    for first, last in BLOCKS:
        start = perf_counter()
        d = last - first
        J = jacobian[:, :, first:last]
        weighted = (J * np.sqrt(probability)[:, :, None]).reshape(n * CLASSES, d)
        mean_jacobian = np.sum(probability[:, :, None] * J, axis=1)
        raw = (weighted.T @ weighted - mean_jacobian.T @ mean_jacobian) / n
        raw = 0.5 * (raw + raw.T)
        if not np.all(np.isfinite(raw)):
            raise ValueError("raw GGN must be finite")
        damping = rho * max(float(np.trace(raw)) / d, 1e-6)
        diagnostic["curvature_seconds"] += perf_counter() - start
        start = perf_counter()
        try:
            raw_values, vectors = np.linalg.eigh(raw)
        except np.linalg.LinAlgError as exc:
            raise ValueError("GGN eigendecomposition failed") from exc
        negative_limit = -1e-8 * max(1.0, float(raw_values[-1]))
        if raw_values[0] < negative_limit:
            raise ValueError("substantive negative raw GGN curvature")
        damped_values = raw_values + damping
        values = np.clip(damped_values, 1e-10, 1e6)
        clipped = int(np.count_nonzero(values != damped_values))
        raw_negative = int(np.count_nonzero(raw_values < 0.0))
        base = (vectors * values) @ vectors.T
        inverse_root = (vectors * (1.0 / np.sqrt(values))) @ vectors.T
        base = 0.5 * (base + base.T)
        inverse_root = 0.5 * (inverse_root + inverse_root.T)
        if not np.all(np.isfinite(base)) or not np.all(np.isfinite(inverse_root)):
            raise ValueError("cached metric factors must be finite")
        diagnostic["factor_seconds"] += perf_counter() - start
        diagnostic["factorizations"] += 1
        cached.append({
            "start": first, "stop": last, "B": base, "inverse_root": inverse_root,
            "eigenvalues": values, "eigenvectors": vectors, "raw_G": raw,
            "damping": damping,
        })
        diagnostic["blocks"].append({
            "start": first, "stop": last, "damping": damping,
            "raw_eigenvalue_min": float(raw_values[0]),
            "raw_eigenvalue_max": float(raw_values[-1]),
            "raw_negative_roundoff_count": raw_negative,
            "eigenvalue_clips": clipped,
            "roundoff_clipping_count": int(np.count_nonzero(
                (values != damped_values) & (raw_values < 0.0))),
            "eigenvalue_min": float(values[0]), "eigenvalue_max": float(values[-1]),
        })
    diagnostic["raw_negative_roundoff_count"] = sum(
        b["raw_negative_roundoff_count"] for b in diagnostic["blocks"])
    diagnostic["eigenvalue_clips"] = sum(b["eigenvalue_clips"] for b in diagnostic["blocks"])
    diagnostic["roundoff_clipping_count"] = sum(
        b["roundoff_clipping_count"] for b in diagnostic["blocks"])
    cache = {"blocks": cached, "rho": rho, "parameter_count": PARAMETERS, "probe_count": n}
    return cache, diagnostic


def _cached_blocks(cache: Any, n: int) -> list[dict[str, Any]]:
    if not isinstance(cache, Mapping) or cache.get("parameter_count") != PARAMETERS:
        raise ValueError("cache must be returned by fit_metric")
    if cache.get("probe_count") != n:
        raise ValueError("cache and current probes must have the same example count")
    blocks = cache.get("blocks")
    if not isinstance(blocks, list) or len(blocks) != len(BLOCKS):
        raise ValueError("cache must contain four blocks")
    for block, (first, last) in zip(blocks, BLOCKS):
        if not isinstance(block, Mapping) or block.get("start") != first or block.get("stop") != last:
            raise ValueError("cache block partition does not match the model")
        d = last - first
        for key in ("B", "inverse_root", "eigenvectors"):
            if key not in block:
                raise ValueError(f"cache block is missing {key}")
            _array(block[key], f"cache {key}", (d, d))
        if "eigenvalues" not in block:
            raise ValueError("cache block is missing eigenvalues")
        values = _array(block["eigenvalues"], "cache eigenvalues", (d,))
        if np.any(values <= 0.0):
            raise ValueError("cached eigenvalues must be positive")
    return blocks


def _permutation(value: Any, n: int, name: str) -> np.ndarray:
    result = np.asarray(value)
    if result.shape != (n,) or result.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer permutation")
    if not np.array_equal(np.sort(result), np.arange(n)):
        raise ValueError(f"{name} must permute all anchor IDs")
    return result.astype(np.int64, copy=False)


def _weights(z: np.ndarray, step: int, arm: str, clock: Any) -> np.ndarray:
    if not isinstance(clock, Mapping):
        raise ValueError("clock must be returned by make_clock")
    n = z.size
    try:
        ids = _permutation(clock["ids"], n, "clock IDs")
        phase = _array(clock["phase"], "clock phase", (n,))
        frequency = _array(clock["nonprime"] if arm == "nonprime" else clock["prime"],
                           "clock frequency", (n,))
        density = crowding(z)
        if arm == "scrambled":
            scramble = _permutation(clock["scramble"], n, "clock scramble")
            by_id = np.empty(n, dtype=np.float64)
            by_id[ids] = density
            density = by_id[scramble[ids]]
    except KeyError as exc:
        raise ValueError(f"clock is missing {exc.args[0]}") from exc
    with np.errstate(over="raise", invalid="raise"):
        try:
            argument = int(step) * frequency[ids] + phase[ids]
            result = density * np.cos(argument)
        except FloatingPointError as exc:
            raise ValueError("clock computation overflowed") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError("clock weights must be finite")
    return result


def _lens_action(block: Mapping[str, Any], g: np.ndarray) -> np.ndarray:
    Q = block["eigenvectors"]
    return Q @ ((Q.T @ g) / block["eigenvalues"])


def direction(theta: Any, g: Any, Xprobe: Any, cache: Any, step: int,
              arm: str, clock: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Return a positive cached block direction and all component diagnostics.

    Modes: lens, prime, nonprime, scrambled, scalar. Alpha is fixed at 0.2.
    Modulated arms use current centered probe logits and analytic centered J,
    flattened into n_probe*10 anchors with shared stable IDs and one crowding
    calculation. Each block independently uses the preregistered Frobenius rule.

    scalar uses the GLOBAL multiplier (g.T d_prime)/(g.T d_lens), preserving
    the complete Lens direction. Prime computation is still charged. There
    are no line searches, anchor selection, gradient clipping, or fallback.
    """
    parameters, probes = _inputs(theta, Xprobe)
    gradient = _array(g, "g", (PARAMETERS,))
    if arm not in {"lens", "prime", "nonprime", "scrambled", "scalar"}:
        raise ValueError("unsupported classifier metric arm")
    if isinstance(step, (bool, np.bool_)) or not isinstance(step, (int, np.integer)) or step < 0:
        raise ValueError("step must be a nonnegative integer")
    blocks = _cached_blocks(cache, probes.shape[0])
    diagnostic = _diagnostics()
    diagnostic.update(arm=arm, alpha=0.0 if arm == "lens" else ALPHA)
    result = np.empty_like(gradient)
    lens_result = np.empty_like(gradient) if arm == "scalar" else None
    if arm == "lens":
        for block in blocks:
            first, last = block["start"], block["stop"]
            start = perf_counter()
            result[first:last] = _lens_action(block, gradient[first:last])
            diagnostic["solve_seconds"] += perf_counter() - start
            diagnostic["metric_solves"] += 1
    else:
        logits, J, probe_time, jacobian_time = _timed_jacobian(parameters, probes, True)
        diagnostic.update(probe_seconds=probe_time, jacobian_seconds=jacobian_time,
                          probe_forward_passes=1, probe_examples=probes.shape[0],
                          jacobian_evaluations=probes.shape[0])
        start = perf_counter()
        z = logits.reshape(-1)
        J = J.reshape(-1, PARAMETERS)
        weights = _weights(z, int(step), arm, clock)
        diagnostic["modulation_seconds"] += perf_counter() - start
        for block in blocks:
            first, last = block["start"], block["stop"]
            d = last - first
            start = perf_counter()
            U, pullback_diag = normalized_pullback(J[:, first:last])
            raw = U.T @ (weights[:, None] * U) / z.size
            raw = 0.5 * (raw + raw.T)
            centered = raw - np.trace(raw) / d * np.eye(d)
            raw_norm = float(np.linalg.norm(centered, ord="fro"))
            if not np.isfinite(raw_norm):
                raise ValueError("block modulation norm must be finite")
            S = centered / max(raw_norm, 1e-12)
            diagnostic["modulation_seconds"] += perf_counter() - start
            start = perf_counter()
            try:
                values, vectors = np.linalg.eigh(S)
            except np.linalg.LinAlgError as exc:
                raise ValueError("block modulation eigendecomposition failed") from exc
            spectral = float(np.max(np.abs(values)))
            if spectral > 1.0 + 1e-10:
                raise ValueError("block modulation exceeded its spectral bound")
            diagnostic["factor_seconds"] += perf_counter() - start
            diagnostic["factorizations"] += 1
            start = perf_counter()
            g_block = gradient[first:last]
            R = block["inverse_root"]
            result[first:last] = R @ (vectors @ (
                np.exp(-ALPHA * values) * (vectors.T @ (R @ g_block))))
            diagnostic["metric_solves"] += 1
            if lens_result is not None:
                lens_result[first:last] = _lens_action(block, g_block)
                diagnostic["metric_solves"] += 1
            diagnostic["solve_seconds"] += perf_counter() - start
            floor_hit = int(raw_norm < 1e-12)
            diagnostic["zero_pullbacks"] += pullback_diag["zero_pullbacks"]
            diagnostic["pullback_floor_hits"] += pullback_diag["pullback_floor_hits"]
            diagnostic["norm_floor_hits"] += floor_hit
            diagnostic["blocks"].append({
                "start": first, "stop": last,
                "raw_frobenius_norm": raw_norm,
                "frobenius_norm": float(np.linalg.norm(S, ord="fro")),
                "spectral_norm": spectral, "trace": float(np.trace(S)),
                "norm_floor_hits": floor_hit, **pullback_diag,
            })
    if not np.all(np.isfinite(result)):
        raise ValueError("metric direction must be finite")
    start = perf_counter()
    prime_slope = float(np.dot(gradient, result))
    nonzero = bool(np.any(gradient != 0.0))
    if not np.isfinite(prime_slope) or (nonzero and prime_slope <= 0.0):
        raise ValueError("metric direction failed finite strict-descent guard")
    multiplier = 1.0
    if lens_result is not None:
        if nonzero:
            denominator = float(np.dot(gradient, lens_result))
            if not np.isfinite(denominator) or denominator <= 0.0:
                raise ValueError("global scalar control denominator is invalid")
            multiplier = prime_slope / denominator
            result = multiplier * lens_result
        else:
            result = np.zeros_like(gradient)
    final_slope = float(np.dot(gradient, result))
    if not np.all(np.isfinite(result)) or not np.isfinite(final_slope) or (nonzero and final_slope <= 0.0):
        raise ValueError("final direction failed finite strict-descent guard")
    diagnostic["solve_seconds"] += perf_counter() - start
    diagnostic.update(predicted_decrease=final_slope,
                      prime_predicted_decrease=prime_slope,
                      scalar_multiplier=float(multiplier),
                      zero_gradient=not nonzero, finite=True)
    return result, diagnostic
