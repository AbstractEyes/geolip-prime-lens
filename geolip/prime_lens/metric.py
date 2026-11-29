"""Dense float64 metric primitives for the preregistered PrimeLens toys.

Returned directions are positive preconditioned gradients: subtract learning_rate
times result.direction. The caller supplies an already damped SPD B. This module
does not clip gradients, select anchors, estimate curvature, adjust learning rates,
or silently fall back. M = B^(1/2) exp(alpha*S) B^(1/2); inverse action is
B^(-1/2) exp(-alpha*S) B^(-1/2) g. The factors need not commute.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping
import numpy as np

__all__ = ["MetricResult", "normalized_pullback", "crowding", "make_clock",
           "modulation", "metric_direction"]

_PULLBACK_FLOOR = 1e-12
_MODULATION_FLOOR = 1e-12
_BANDWIDTH = 0.5
_CLOCK_RATE = 0.2


@dataclass(frozen=True)
class MetricResult:
    """Positive update direction, supplied matrices, and numerical diagnostics."""
    direction: np.ndarray
    B: np.ndarray
    S: np.ndarray
    diagnostics: dict[str, Any]


def _array(value: Any, name: str, ndim: int) -> np.ndarray:
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a real numeric array") from exc
    if result.ndim != ndim or any(size == 0 for size in result.shape):
        raise ValueError(f"{name} must be a nonempty {ndim}D array")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def _permutation(value: Any, n: int, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.shape != (n,) or raw.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer permutation of range({n})")
    result = raw.astype(np.int64)
    if not np.array_equal(np.sort(result), np.arange(n)):
        raise ValueError(f"{name} must be an integer permutation of range({n})")
    return result


def _symmetric(value: Any, name: str, p: int) -> tuple[np.ndarray, float]:
    matrix = _array(value, name, 2)
    if matrix.shape != (p, p):
        raise ValueError(f"{name} must have shape ({p}, {p})")
    scale = max(1.0, float(np.max(np.abs(matrix))))
    residual = float(np.max(np.abs(matrix - matrix.T)))
    if residual > 1e-12 * scale:
        raise ValueError(f"{name} must be symmetric")
    return matrix, residual


def normalized_pullback(J: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Return U[i] = J[i] / max(norm(J[i]), 1e-12) and floor diagnostics.

    J has shape (n_anchors, n_parameters). Zero rows remain zero; nonzero rows
    below the floor retain continuous subunit magnitude rather than being dropped
    or promoted to unit vectors. For tanh(A theta), rows above the floor normalize
    to fixed A-row directions because the positive scalar derivative cancels.
    """
    jacobian = _array(J, "J", 2)
    with np.errstate(over="ignore", invalid="ignore"):
        norms = np.linalg.norm(jacobian, axis=1)
    if not np.all(np.isfinite(norms)):
        raise ValueError("J row norms must be finite")
    result = jacobian / np.maximum(norms, _PULLBACK_FLOOR)[:, None]
    return result, {
        "zero_pullbacks": int(np.count_nonzero(norms == 0.0)),
        "pullback_floor_hits": int(np.count_nonzero(norms < _PULLBACK_FLOOR)),
        "pullback_norm_min": float(np.min(norms)),
        "pullback_norm_max": float(np.max(norms)),
        "pullback_floor": _PULLBACK_FLOOR,
    }


def crowding(z: Any) -> np.ndarray:
    """Mean Gaussian proximity with bandwidth 0.5, excluding self.

    Every other anchor contributes continuously. There is no nearest-neighbor
    selection, rank truncation, or learned bandwidth.
    """
    coordinates = _array(z, "z", 1)
    n = coordinates.size
    if n < 2:
        raise ValueError("crowding requires at least two anchors")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        distance = (coordinates[:, None] - coordinates[None, :]) / _BANDWIDTH
        affinity = np.exp(-0.5 * np.square(distance))
    np.fill_diagonal(affinity, 0.0)
    result = np.sum(affinity, axis=1) / (n - 1)
    if not np.all(np.isfinite(result)):
        raise ValueError("crowding calculation produced nonfinite values")
    return result


def _first_primes(n: int) -> np.ndarray:
    primes: list[int] = []
    candidate = 2
    while len(primes) < n:
        is_prime = True
        for divisor in primes:
            if divisor * divisor > candidate:
                break
            if candidate % divisor == 0:
                is_prime = False
                break
        if is_prime:
            primes.append(candidate)
        candidate = 3 if candidate == 2 else candidate + 2
    return np.asarray(primes, dtype=np.int64)


def _clock_stats(values: np.ndarray) -> dict[str, float]:
    return {"min": float(np.min(values)), "max": float(np.max(values)),
            "mean": float(np.mean(values)),
            "rms": float(np.sqrt(np.mean(np.square(values))))}


def make_clock(n: int, seed: int) -> dict[str, Any]:
    """Return seeded clocks, phases, stable IDs, and matching diagnostics.

    prime and nonprime contain angular frequencies in radians/update:
    prime = 0.2 * log(first_n_primes), already including the clock rate.
    ids maps initial anchor order to stable IDs. scramble maps a stable ID
    to the stable ID supplying its scrambled crowding.

    The nonprime interior vector is rotated in its centered zero-sum subspace,
    preserving endpoints, mean, and RMS mathematically. Floating-point matching
    residuals are reported. Start at angle 0.3 radians and repeatedly halve until
    interiors remain within the original range. Shared endpoints match bandwidth;
    interiors are generally nonprime logs, not an arithmetic compositeness claim.

    At least five entries are required for a nontrivial continuous rotation
    preserving endpoints, sum, and squared norm. Independent SeedSequence children
    generate phases, initial IDs, the scramble, and the nonprime rotation.
    """
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 5:
        raise ValueError("n must be an integer >= 5 for the matched clock")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    n, seed = int(n), int(seed)
    children = np.random.SeedSequence(seed).spawn(4)
    phase_rng, ids_rng, scramble_rng, rotation_rng = [
        np.random.default_rng(child) for child in children]
    primes = _first_primes(n)
    frequencies = _CLOCK_RATE * np.log(primes.astype(np.float64))
    interior = frequencies[1:-1]
    mean = float(np.mean(interior))
    centered = interior - mean
    length = float(np.linalg.norm(centered))
    tangent = None
    for _ in range(16):
        candidate = rotation_rng.normal(size=n - 2)
        for _ in range(2):
            candidate -= np.mean(candidate)
            candidate -= centered * (np.dot(candidate, centered) / np.dot(centered, centered))
        candidate_norm = float(np.linalg.norm(candidate))
        if candidate_norm > 1e-12:
            tangent = candidate / candidate_norm
            break
    if tangent is None:
        raise ValueError("could not construct a nonprime clock tangent")
    angle = 0.3
    nonprime = frequencies.copy()
    for reductions in range(64):
        trial = mean + np.cos(angle) * centered + np.sin(angle) * length * tangent
        if np.all(trial > frequencies[0]) and np.all(trial < frequencies[-1]):
            nonprime[1:-1] = trial
            break
        angle *= 0.5
    else:
        raise ValueError("could not bound the matched nonprime clock")
    if np.allclose(nonprime, frequencies, rtol=0.0, atol=1e-14):
        raise ValueError("matched nonprime clock is numerically indistinguishable")
    prime_stats = _clock_stats(frequencies)
    nonprime_stats = _clock_stats(nonprime)
    mean_error = nonprime_stats["mean"] - prime_stats["mean"]
    rms_error = nonprime_stats["rms"] - prime_stats["rms"]
    tolerance = 128 * np.finfo(np.float64).eps * max(1.0, prime_stats["rms"])
    if abs(mean_error) > tolerance or abs(rms_error) > tolerance:
        raise ValueError("matched clock failed mean/RMS preservation")
    return {
        "prime": frequencies, "nonprime": nonprime, "primes": primes,
        "phase": phase_rng.uniform(-np.pi, np.pi, size=n),
        "ids": ids_rng.permutation(n), "scramble": scramble_rng.permutation(n),
        "diagnostics": {
            "seed": seed, "clock_rate": _CLOCK_RATE,
            "frequency_units": "radians_per_update",
            "prime": prime_stats, "nonprime": nonprime_stats,
            "mean_matching_error": mean_error, "rms_matching_error": rms_error,
            "endpoint_matching_error": float(np.max(np.abs(nonprime[[0, -1]] - frequencies[[0, -1]]))),
            "rotation_angle": float(angle), "rotation_halvings": int(reductions),
        },
    }


def modulation(z: Any, J: Any, step: int, clock: Mapping[str, Any],
               mode: str = "prime", ids: Any = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Return centered, Frobenius-normalized S and diagnostic counters.

    Modes: prime, nonprime, scrambled, monotone. Scrambling permutes crowding by
    stable ID while retaining each anchor's direction and phase. Relabel anchors
    by applying the same permutation to z, J, and ids.

    T = mean_i(w_i u_i u_i.T); H = T - trace(T)/p I;
    S = H / max(norm(H, 'fro'), 1e-12). Thus norm(S,2) <= norm(S,'fro') <= 1.
    """
    coordinates = _array(z, "z", 1)
    jacobian = _array(J, "J", 2)
    n, p = jacobian.shape
    if coordinates.size != n:
        raise ValueError("z length must equal the number of J rows")
    if isinstance(step, (bool, np.bool_)) or not isinstance(step, (int, np.integer)) or step < 0:
        raise ValueError("step must be a nonnegative integer")
    if mode not in {"prime", "nonprime", "scrambled", "monotone"}:
        raise ValueError("mode must be prime, nonprime, scrambled, or monotone")
    if not isinstance(clock, Mapping):
        raise ValueError("clock must be a mapping returned by make_clock")
    try:
        stable_ids = _permutation(clock["ids"] if ids is None else ids, n, "ids")
        phase = _array(clock["phase"], "clock phase", 1)
        frequency = _array(clock["nonprime"] if mode == "nonprime" else clock["prime"],
                           "clock frequency", 1)
        scramble = _permutation(clock["scramble"], n, "clock scramble")
    except KeyError as exc:
        raise ValueError(f"clock is missing {exc.args[0]}") from exc
    if phase.shape != (n,) or frequency.shape != (n,):
        raise ValueError("clock phase/frequency length must equal anchor count")
    unit_rows, diagnostics = normalized_pullback(jacobian)
    density = crowding(coordinates)
    effective_density = density
    if mode == "scrambled":
        density_by_id = np.empty(n, dtype=np.float64)
        density_by_id[stable_ids] = density
        effective_density = density_by_id[scramble[stable_ids]]
    if mode == "monotone":
        weights = effective_density
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            arguments = int(step) * frequency[stable_ids] + phase[stable_ids]
        if not np.all(np.isfinite(arguments)):
            raise ValueError("clock arguments must be finite")
        weights = effective_density * np.cos(arguments)
    raw = unit_rows.T @ (weights[:, None] * unit_rows) / n
    # Remove only roundoff asymmetry before the symmetric solver.
    raw = 0.5 * (raw + raw.T)
    centered = raw - np.trace(raw) / p * np.eye(p)
    raw_norm = float(np.linalg.norm(centered, ord="fro"))
    if not np.isfinite(raw_norm):
        raise ValueError("modulation norm must be finite")
    result = centered / max(raw_norm, _MODULATION_FLOOR)
    eigenvalues = np.linalg.eigvalsh(result)
    diagnostics.update({
        "mode": mode, "step": int(step),
        "crowding_min": float(np.min(density)), "crowding_max": float(np.max(density)),
        "weight_min": float(np.min(weights)), "weight_max": float(np.max(weights)),
        "raw_frobenius_norm": raw_norm, "modulation_floor": _MODULATION_FLOOR,
        "modulation_floor_hits": int(raw_norm < _MODULATION_FLOOR),
        "frobenius_norm": float(np.linalg.norm(result, ord="fro")),
        "spectral_norm": float(np.max(np.abs(eigenvalues))),
        "trace": float(np.trace(result)), "finite": bool(np.all(np.isfinite(result))),
        "fallback_count": 0,
    })
    return result, diagnostics


def metric_direction(g: Any, B: Any, S: Any, alpha: float = 0.2,
                     scalar: bool = False) -> MetricResult:
    """Apply inverse metric or its matched predicted-decrease scalar control.

    B is already damped/clipped by the caller. Invalid SPD inputs raise ValueError;
    they are never repaired. Alpha zero returns exactly np.linalg.solve(B, g).
    For nonzero alpha, symmetric principal roots are used, averaging only
    sub-tolerance roundoff asymmetry before eigendecomposition.

    scalar=True returns c * solve(B,g), c = (g.T M^-1 g)/(g.T B^-1 g).
    All PrimeLens computation is still performed and must be charged to this arm.
    A zero gradient returns zero with a recorded undefined-ratio special case.
    """
    gradient = _array(g, "g", 1)
    p = gradient.size
    base, base_symmetry_error = _symmetric(B, "B", p)
    structure, structure_symmetry_error = _symmetric(S, "S", p)
    if isinstance(alpha, (bool, np.bool_)) or not np.isscalar(alpha):
        raise ValueError("alpha must be a finite real scalar")
    try:
        alpha = float(alpha)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("alpha must be a finite real scalar") from exc
    if not np.isfinite(alpha):
        raise ValueError("alpha must be a finite real scalar")
    if not isinstance(scalar, (bool, np.bool_)):
        raise ValueError("scalar must be boolean")
    try:
        base_values, base_vectors = np.linalg.eigh(0.5 * (base + base.T))
        structure_values, structure_vectors = np.linalg.eigh(0.5 * (structure + structure.T))
    except np.linalg.LinAlgError as exc:
        raise ValueError("metric eigendecomposition failed") from exc
    if base_values[0] <= 0.0:
        raise ValueError("B must be positive definite")
    spectral_norm = float(np.max(np.abs(structure_values)))
    if spectral_norm > 1.0 + 1e-10:
        raise ValueError("S spectral norm must not exceed one")
    try:
        if alpha == 0.0:
            direction = np.linalg.solve(base, gradient)
        else:
            inverse_root = (base_vectors * (1.0 / np.sqrt(base_values))) @ base_vectors.T
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                exponent = np.exp(-alpha * structure_values)
                direction = inverse_root @ (
                    structure_vectors @ (
                        exponent * (structure_vectors.T @ (inverse_root @ gradient))))
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        raise ValueError("metric inverse action failed") from exc
    if not np.all(np.isfinite(direction)):
        raise ValueError("metric direction must be finite")
    prime_decrease = float(np.dot(gradient, direction))
    if not np.isfinite(prime_decrease):
        raise ValueError("predicted decrease must be finite")
    nonzero_gradient = bool(np.any(gradient != 0.0))
    if nonzero_gradient and prime_decrease <= 0.0:
        raise ValueError("metric failed the strict descent-direction check")
    scalar_multiplier = 1.0
    scalar_zero_gradient = False
    if scalar:
        if not nonzero_gradient:
            direction = np.zeros_like(gradient)
            scalar_zero_gradient = True
        else:
            try:
                lens_direction = np.linalg.solve(base, gradient)
            except np.linalg.LinAlgError as exc:
                raise ValueError("scalar control Lens solve failed") from exc
            denominator = float(np.dot(gradient, lens_direction))
            if not np.isfinite(denominator) or denominator <= 0.0:
                raise ValueError("scalar control denominator must be finite and positive")
            scalar_multiplier = prime_decrease / denominator
            direction = scalar_multiplier * lens_direction
    if not np.all(np.isfinite(direction)):
        raise ValueError("final direction must be finite")
    diagnostics = {
        "alpha": alpha, "scalar": bool(scalar),
        "scalar_multiplier": float(scalar_multiplier),
        "scalar_zero_gradient": scalar_zero_gradient,
        "prime_predicted_decrease": prime_decrease,
        "predicted_decrease": float(np.dot(gradient, direction)),
        "base_eigenvalue_min": float(base_values[0]),
        "base_eigenvalue_max": float(base_values[-1]),
        "base_condition": float(base_values[-1] / base_values[0]),
        "spectral_norm": spectral_norm,
        "frobenius_norm": float(np.linalg.norm(structure, ord="fro")),
        "trace": float(np.trace(structure)),
        "base_symmetry_error": base_symmetry_error,
        "modulation_symmetry_error": structure_symmetry_error,
        "finite": True, "zero_gradient": not nonzero_gradient, "fallback_count": 0,
    }
    return MetricResult(direction, base.copy(), structure.copy(), diagnostics)
