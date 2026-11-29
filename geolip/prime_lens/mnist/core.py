"""Exact subspace actions for the v2 block PrimeLens metric on a larger MLP.

Production Model(784,8,10) trains all 6,370 parameters. Incoming parameters are
grouped in pairs of neurons, followed by one complete readout block. For fixed
probes, every incoming-pair Jacobian row belongs to diag(Qx,Qx), where Qx is the
FULL reduced QR basis of the augmented probe-input transpose. No singular-value
threshold or rank truncation changes the model or the metric.

Curvature and structural matrices are formed in this subspace. Damping, spectral
clipping, trace centering, Frobenius normalization, and the orthogonal-complement
action all use the ORIGINAL ambient block dimension. The full minibatch gradient
is updated, including its component outside the probe subspace.

Macro timers cover phases; micro timers (gemm/eigh/exp/qr/allocation/assembly/clock)
are measurements WITHIN those phases and must not be added to macro totals.
"""
from __future__ import annotations

from time import perf_counter
from typing import Any, Mapping

import numpy as np

from ..classifiers.core import _weights as _v2_clock_weights
from ..metric import normalized_pullback

__all__ = ["Model", "fit_metric", "direction"]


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


def _positive_integer(value: Any, name: str, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _real(value: Any, name: str, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value) or np.iscomplexobj(value):
        raise ValueError(f"{name} must be a finite real scalar")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real scalar") from exc
    if not np.isfinite(result) or (positive and result <= 0.0):
        raise ValueError(f"{name} must be finite" + (" and positive" if positive else ""))
    return result


def _diagnostics() -> dict[str, Any]:
    return {
        "probe_seconds": 0.0, "jacobian_seconds": 0.0, "curvature_seconds": 0.0,
        "factor_seconds": 0.0, "modulation_seconds": 0.0, "solve_seconds": 0.0,
        "basis_seconds": 0.0, "gemm_seconds": 0.0, "eigh_seconds": 0.0,
        "exp_seconds": 0.0, "qr_seconds": 0.0, "allocation_seconds": 0.0,
        "assembly_seconds": 0.0, "clock_seconds": 0.0,
        "basis_builds": 0, "probe_forward_passes": 0, "probe_examples": 0,
        "jacobian_evaluations": 0, "curvature_refreshes": 0, "factorizations": 0,
        "metric_solves": 0, "zero_pullbacks": 0, "pullback_floor_hits": 0,
        "norm_floor_hits": 0, "fallbacks": 0, "blocks": [],
    }


def _elapsed(diag: dict[str, Any] | None, key: str, start: float) -> None:
    if diag is not None:
        diag[key] += perf_counter() - start


def _matmul(a: np.ndarray, b: np.ndarray, diag: dict[str, Any] | None) -> np.ndarray:
    start = perf_counter()
    result = a @ b
    _elapsed(diag, "gemm_seconds", start)
    return result


class Model:
    """Generic testable MLP with paired incoming blocks and a full output block."""

    def __init__(self, input_dim: int = 784, hidden: int = 8,
                 classes: int = 10, pair_size: int = 2):
        self.input_dim = _positive_integer(input_dim, "input_dim")
        self.hidden = _positive_integer(hidden, "hidden")
        self.classes = _positive_integer(classes, "classes", 2)
        self.pair_size = _positive_integer(pair_size, "pair_size")
        self.input_width = self.input_dim + 1
        self.output_width = self.hidden + 1
        self.incoming_size = self.hidden * self.input_width
        self.parameter_count = self.incoming_size + self.classes * self.output_width
        self.model_shape = (self.input_dim, self.hidden, self.classes, self.pair_size)
        self.neuron_groups = tuple(
            (start, min(start + self.pair_size, self.hidden))
            for start in range(0, self.hidden, self.pair_size))
        self.blocks = tuple((a * self.input_width, b * self.input_width)
                            for a, b in self.neuron_groups) + (
                                (self.incoming_size, self.parameter_count),)

    def _inputs(self, theta: Any, X: Any) -> tuple[np.ndarray, np.ndarray]:
        parameters = _array(theta, "theta", (self.parameter_count,))
        data = _array(X, "X")
        if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] != self.input_dim:
            raise ValueError(f"X must have nonempty shape (n,{self.input_dim})")
        return parameters, data

    def _data(self, X: Any) -> np.ndarray:
        data = _array(X, "X")
        if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] != self.input_dim:
            raise ValueError(f"X must have nonempty shape (n,{self.input_dim})")
        return data

    def _labels(self, y: Any, n: int) -> np.ndarray:
        labels = np.asarray(y)
        if labels.shape != (n,) or labels.dtype.kind not in "iu":
            raise ValueError("y must contain one integer class per example")
        if np.any(labels < 0) or np.any(labels >= self.classes):
            raise ValueError("y has an out-of-range class")
        return labels.astype(np.int64, copy=False)

    def init_params(self, seed: int) -> np.ndarray:
        """Gaussian fan-average initialization, matching v2; biases are zero."""
        seed = _positive_integer(seed, "seed", 0)
        rng = np.random.default_rng(seed)
        U = np.zeros((self.hidden, self.input_width), dtype=np.float64)
        V = np.zeros((self.classes, self.output_width), dtype=np.float64)
        U[:, :self.input_dim] = rng.normal(
            0.0, np.sqrt(2.0 / (self.input_dim + self.hidden)),
            (self.hidden, self.input_dim))
        V[:, :self.hidden] = rng.normal(
            0.0, np.sqrt(2.0 / (self.hidden + self.classes)),
            (self.classes, self.hidden))
        return np.concatenate((U.ravel(), V.ravel()))

    def _state(self, theta: Any, X: Any, diag: dict[str, Any] | None = None) -> tuple[np.ndarray, ...]:
        parameters, data = self._inputs(theta, X)
        U = parameters[:self.incoming_size].reshape(self.hidden, self.input_width)
        V = parameters[self.incoming_size:].reshape(self.classes, self.output_width)
        start = perf_counter()
        augmented = np.concatenate((data, np.ones((data.shape[0], 1))), axis=1)
        _elapsed(diag, "allocation_seconds", start)
        preactivation = _matmul(augmented, U.T, diag)
        if not np.all(np.isfinite(preactivation)):
            raise ValueError("hidden preactivations must be finite")
        start = perf_counter()
        hidden = np.tanh(preactivation)
        _elapsed(diag, "assembly_seconds", start)
        start = perf_counter()
        hidden_augmented = np.concatenate((hidden, np.ones((data.shape[0], 1))), axis=1)
        _elapsed(diag, "allocation_seconds", start)
        logits = _matmul(hidden_augmented, V.T, diag)
        if not np.all(np.isfinite(logits)):
            raise ValueError("model logits must be finite")
        return U, V, augmented, hidden, hidden_augmented, logits

    def forward(self, theta: Any, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return logits (n,classes) and tanh activations (n,hidden)."""
        _, _, _, hidden, _, logits = self._state(theta, X)
        return logits, hidden

    @staticmethod
    def _probabilities(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            try:
                shifted = logits - np.max(logits, axis=1, keepdims=True)
                exponent = np.exp(shifted)
                denominator = np.sum(exponent, axis=1, keepdims=True)
                probability = exponent / denominator
                logsum = np.log(denominator[:, 0])
            except FloatingPointError as exc:
                raise ValueError("softmax computation failed") from exc
        return probability, shifted, logsum

    def loss_grad(self, theta: Any, X: Any, y: Any) -> tuple[float, np.ndarray]:
        """Mean unregularized softmax CE and the gradient of EVERY parameter."""
        _, V, augmented, hidden, hidden_augmented, logits = self._state(theta, X)
        n = logits.shape[0]
        labels = self._labels(y, n)
        probability, shifted, logsum = self._probabilities(logits)
        loss = float(np.mean(logsum - shifted[np.arange(n), labels]))
        delta = probability.copy()
        delta[np.arange(n), labels] -= 1.0
        grad_v = delta.T @ hidden_augmented / n
        grad_u = ((delta @ V[:, :self.hidden]) * (1.0 - hidden * hidden)).T @ augmented / n
        gradient = np.concatenate((grad_u.ravel(), grad_v.ravel()))
        if not np.isfinite(loss) or not np.all(np.isfinite(gradient)):
            raise ValueError("loss and full gradient must be finite")
        return loss, gradient

    def metrics(self, theta: Any, X: Any, y: Any) -> tuple[float, float]:
        logits, _ = self.forward(theta, X)
        labels = self._labels(y, logits.shape[0])
        _, shifted, logsum = self._probabilities(logits)
        loss = float(np.mean(logsum - shifted[np.arange(logits.shape[0]), labels]))
        if not np.isfinite(loss):
            raise ValueError("CE must be finite")
        return loss, float(np.mean(np.argmax(logits, axis=1) == labels))

    def prepare_basis(self, Xprobe: Any) -> dict[str, Any]:
        """Build fixed FULL reduced QR; no numerical rank cutoff is applied.

        Charge this construction once per run. The returned diagnostics record
        its cost. When fit_metric builds the basis itself it includes these
        diagnostics automatically; passing an existing basis does not recharge it.
        Extra QR completion vectors for dependent probes are deliberately kept.
        """
        diag = _diagnostics()
        whole = perf_counter()
        data = self._data(Xprobe)
        start = perf_counter()
        augmented = np.concatenate((data, np.ones((data.shape[0], 1))), axis=1)
        saved_data = data.copy()
        _elapsed(diag, "allocation_seconds", start)
        start = perf_counter()
        try:
            Q, R = np.linalg.qr(augmented.T, mode="reduced")
        except np.linalg.LinAlgError as exc:
            raise ValueError("fixed probe QR failed") from exc
        _elapsed(diag, "qr_seconds", start)
        start = perf_counter()
        coordinates = R.T.copy()
        _elapsed(diag, "allocation_seconds", start)
        gram = _matmul(Q.T, Q, diag)
        reconstructed = _matmul(coordinates, Q.T, diag)
        start = perf_counter()
        orthogonality_error = float(np.linalg.norm(gram - np.eye(Q.shape[1]), ord="fro"))
        reconstruction_error = float(np.linalg.norm(reconstructed - augmented, ord="fro")
                                     / max(np.linalg.norm(augmented, ord="fro"), 1e-300))
        _elapsed(diag, "assembly_seconds", start)
        if not np.all(np.isfinite(Q)) or orthogonality_error > 1e-10 or reconstruction_error > 1e-10:
            raise ValueError("fixed probe QR failed orthogonality/reconstruction checks")
        diag["basis_seconds"] = perf_counter() - whole
        diag["basis_builds"] = 1
        return {
            "input_q": Q, "input_coordinates": coordinates, "probe_X": saved_data,
            "probe_count": data.shape[0], "input_dim": self.input_dim,
            "input_subspace_dim": Q.shape[1],
            "orthogonality_error": orthogonality_error,
            "reconstruction_relative_error": reconstruction_error,
            "diagnostics": diag,
        }

    def _basis(self, Xprobe: np.ndarray, basis: Any) -> Mapping[str, Any]:
        if not isinstance(basis, Mapping) or basis.get("input_dim") != self.input_dim:
            raise ValueError("basis must be returned by this model's prepare_basis")
        n = Xprobe.shape[0]
        k = min(n, self.input_width)
        if basis.get("probe_count") != n:
            raise ValueError("basis probe count differs")
        for key, shape in (("input_q", (self.input_width, k)),
                           ("input_coordinates", (n, k)), ("probe_X", Xprobe.shape)):
            if key not in basis:
                raise ValueError(f"basis is missing {key}")
            _array(basis[key], f"basis {key}", shape)
        if not np.array_equal(Xprobe, basis["probe_X"]):
            raise ValueError("fixed probe values/order differ from the cached basis")
        return basis

    def block_basis(self, index: int, basis: Mapping[str, Any]) -> np.ndarray:
        """Materialize ONLY the thin block basis for verification, never d-by-d B."""
        index = _positive_integer(index, "index", 0)
        if index >= len(self.blocks):
            raise ValueError("block index out of range")
        if index == len(self.neuron_groups):
            return np.eye(self.classes * self.output_width)
        first, last = self.neuron_groups[index]
        return np.kron(np.eye(last - first), basis["input_q"])

    def project_block(self, value: Any, index: int, basis: Mapping[str, Any],
                      diag: dict[str, Any] | None = None) -> np.ndarray:
        first, last = self.blocks[index]
        vector = _array(value, "block vector", (last - first,))
        if index == len(self.neuron_groups):
            return vector.copy()
        a, b = self.neuron_groups[index]
        return _matmul(vector.reshape(b - a, self.input_width),
                       basis["input_q"], diag).ravel()

    def lift_block(self, value: Any, index: int, basis: Mapping[str, Any],
                   diag: dict[str, Any] | None = None) -> np.ndarray:
        if index == len(self.neuron_groups):
            first, last = self.blocks[index]
            return _array(value, "reduced block vector", (last - first,)).copy()
        a, b = self.neuron_groups[index]
        r = basis["input_q"].shape[1]
        vector = _array(value, "reduced block vector", ((b - a) * r,))
        return _matmul(vector.reshape(b - a, r), basis["input_q"].T, diag).ravel()

    def _reduced_jacobian(self, theta: Any, Xprobe: Any, basis: Mapping[str, Any],
                          center: bool, diag: dict[str, Any]) -> tuple[np.ndarray, list[np.ndarray]]:
        start = perf_counter()
        _, V, _, hidden, hidden_augmented, logits = self._state(theta, Xprobe, diag)
        diag["probe_seconds"] += perf_counter() - start
        n = logits.shape[0]
        diag["probe_forward_passes"] += 1
        diag["probe_examples"] += n
        diag["jacobian_evaluations"] += n
        whole = perf_counter()
        start = perf_counter()
        coefficients = V[None, :, :self.hidden] * (1.0 - hidden * hidden)[:, None, :]
        _elapsed(diag, "assembly_seconds", start)
        coordinates = basis["input_coordinates"]
        reduced = []
        for a, b in self.neuron_groups:
            start = perf_counter()
            J = (coefficients[:, :, a:b, None] * coordinates[:, None, None, :]).reshape(
                n, self.classes, (b - a) * coordinates.shape[1])
            _elapsed(diag, "assembly_seconds", start)
            reduced.append(J)
        start = perf_counter()
        output_J = np.zeros((n, self.classes, self.classes * self.output_width), dtype=np.float64)
        _elapsed(diag, "allocation_seconds", start)
        start = perf_counter()
        for c in range(self.classes):
            output_J[:, c, c * self.output_width:(c + 1) * self.output_width] = hidden_augmented
        reduced.append(output_J)
        if center:
            logits = logits - np.mean(logits, axis=1, keepdims=True)
            for J in reduced:
                J -= np.mean(J, axis=1, keepdims=True)
        _elapsed(diag, "assembly_seconds", start)
        if any(not np.all(np.isfinite(J)) for J in reduced):
            raise ValueError("reduced logit Jacobians must be finite")
        diag["jacobian_seconds"] += perf_counter() - whole
        return logits, reduced

    def logits_jacobian(self, theta: Any, Xprobe: Any, basis: Any = None,
                        center: bool = False) -> tuple[np.ndarray, list[np.ndarray]]:
        """Return logits and a list of reduced block Jacobians (n,classes,k_b)."""
        _, data = self._inputs(theta, Xprobe)
        if not isinstance(center, (bool, np.bool_)):
            raise ValueError("center must be boolean")
        basis = self.prepare_basis(data) if basis is None else self._basis(data, basis)
        return self._reduced_jacobian(theta, data, basis, bool(center), _diagnostics())

    def dense_logits_jacobian(self, theta: Any, X: Any,
                              center: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Independent analytic dense reference for SMALL verification cases only."""
        _, data = self._inputs(theta, X)
        if data.shape[0] * self.classes * self.parameter_count > 2_000_000:
            raise ValueError("dense Jacobian reference exceeds the verification memory guard")
        if not isinstance(center, (bool, np.bool_)):
            raise ValueError("center must be boolean")
        _, V, augmented, hidden, hidden_augmented, logits = self._state(theta, data)
        n = data.shape[0]
        J = np.zeros((n, self.classes, self.parameter_count), dtype=np.float64)
        coefficient = V[None, :, :self.hidden] * (1.0 - hidden * hidden)[:, None, :]
        J[:, :, :self.incoming_size] = (
            coefficient[:, :, :, None] * augmented[:, None, None, :]
        ).reshape(n, self.classes, self.incoming_size)
        for c in range(self.classes):
            first = self.incoming_size + c * self.output_width
            J[:, c, first:first + self.output_width] = hidden_augmented
        if center:
            logits -= np.mean(logits, axis=1, keepdims=True)
            J -= np.mean(J, axis=1, keepdims=True)
        return logits, J

    def fit_metric(self, theta: Any, Xprobe: Any, rho: float = 0.1,
                   basis: Any = None) -> tuple[dict[str, Any], dict[str, Any]]:
        """Fit exact reduced principal blocks and the clipped complement metric.

        Delta=rho*max(trace(G)/AMBIENT_dimension,1e-6). Raw G must be PSD up
        to the v2 tolerance. Clip eigenvalues AFTER damping, including the
        ambient complement eigenvalue delta with its full multiplicity.
        """
        _, data = self._inputs(theta, Xprobe)
        rho = _real(rho, "rho", positive=True)
        diag = _diagnostics()
        if basis is None:
            basis = self.prepare_basis(data)
            for key, value in basis["diagnostics"].items():
                if isinstance(value, (int, float)) and key in diag:
                    diag[key] += value
        else:
            basis = self._basis(data, basis)
        logits, jacobians = self._reduced_jacobian(theta, data, basis, False, diag)
        probability, _, _ = self._probabilities(logits)
        n = data.shape[0]
        cached = []
        diag["curvature_refreshes"] = 1
        for (first, last), J in zip(self.blocks, jacobians):
            whole = perf_counter()
            d, k = last - first, J.shape[2]
            start = perf_counter()
            weighted = (J * np.sqrt(probability)[:, :, None]).reshape(n * self.classes, k)
            mean_J = np.sum(probability[:, :, None] * J, axis=1)
            _elapsed(diag, "assembly_seconds", start)
            left = _matmul(weighted.T, weighted, diag)
            right = _matmul(mean_J.T, mean_J, diag)
            start = perf_counter()
            raw = (left - right) / n
            raw = 0.5 * (raw + raw.T)
            damping = rho * max(float(np.trace(raw)) / d, 1e-6)
            _elapsed(diag, "assembly_seconds", start)
            if not np.all(np.isfinite(raw)):
                raise ValueError("reduced raw GGN must be finite")
            diag["curvature_seconds"] += perf_counter() - whole
            whole = perf_counter()
            start = perf_counter()
            try:
                raw_values, vectors = np.linalg.eigh(raw)
            except np.linalg.LinAlgError as exc:
                raise ValueError("reduced GGN eigendecomposition failed") from exc
            _elapsed(diag, "eigh_seconds", start)
            if raw_values[0] < -1e-8 * max(1.0, float(raw_values[-1])):
                raise ValueError("substantive negative reduced GGN curvature")
            start = perf_counter()
            damped_values = raw_values + damping
            values = np.clip(damped_values, 1e-10, 1e6)
            background = float(np.clip(damping, 1e-10, 1e6))
            negative_roundoff = int(np.count_nonzero(raw_values < 0.0))
            clips = int(np.count_nonzero(values != damped_values)) + (
                d - k if background != damping else 0)
            inverse_values = 1.0 / np.sqrt(values)
            _elapsed(diag, "assembly_seconds", start)
            base = _matmul(vectors * values, vectors.T, diag)
            inverse_root = _matmul(vectors * inverse_values, vectors.T, diag)
            start = perf_counter()
            base = 0.5 * (base + base.T)
            inverse_root = 0.5 * (inverse_root + inverse_root.T)
            _elapsed(diag, "assembly_seconds", start)
            if not np.all(np.isfinite(base)) or not np.all(np.isfinite(inverse_root)):
                raise ValueError("reduced metric factors must be finite")
            diag["factor_seconds"] += perf_counter() - whole
            diag["factorizations"] += 1
            cached.append({
                "start": first, "stop": last, "ambient_dim": d, "reduced_dim": k,
                "raw_G": raw, "B": base, "inverse_root": inverse_root,
                "eigenvalues": values, "eigenvectors": vectors,
                "background_eigenvalue": background, "damping": damping,
            })
            diag["blocks"].append({
                "start": first, "stop": last, "ambient_dim": d, "reduced_dim": k,
                "complement_dim": d - k, "damping": damping,
                "raw_eigenvalue_min": min(float(raw_values[0]), 0.0) if d > k else float(raw_values[0]),
                "raw_eigenvalue_max": max(float(raw_values[-1]), 0.0) if d > k else float(raw_values[-1]),
                "raw_negative_roundoff_count": negative_roundoff,
                "eigenvalue_clips": clips,
                "roundoff_clipping_count": int(np.count_nonzero(
                    (values != damped_values) & (raw_values < 0.0))),
                "eigenvalue_min": min(float(values[0]), background) if d > k else float(values[0]),
                "eigenvalue_max": max(float(values[-1]), background) if d > k else float(values[-1]),
            })
        for key in ("raw_negative_roundoff_count", "eigenvalue_clips", "roundoff_clipping_count"):
            diag[key] = sum(b[key] for b in diag["blocks"])
        cache = {
            "model_shape": self.model_shape, "basis": basis, "probe_count": n,
            "parameter_count": self.parameter_count, "rho": rho, "blocks": cached,
        }
        return cache, diag

    def _cache(self, cache: Any, probes: np.ndarray) -> tuple[Mapping[str, Any], list[Any]]:
        if not isinstance(cache, Mapping) or tuple(cache.get("model_shape", ())) != self.model_shape:
            raise ValueError("metric cache does not match this model")
        basis = self._basis(probes, cache.get("basis"))
        blocks = cache.get("blocks")
        if not isinstance(blocks, list) or len(blocks) != len(self.blocks):
            raise ValueError("metric cache has an invalid block partition")
        for index, ((first, last), block) in enumerate(zip(self.blocks, blocks)):
            if not isinstance(block, Mapping) or block.get("start") != first or block.get("stop") != last:
                raise ValueError("metric cache block slice mismatch")
            k = (self.neuron_groups[index][1] - self.neuron_groups[index][0]) * basis["input_q"].shape[1] if index < len(self.neuron_groups) else last - first
            if block.get("ambient_dim") != last - first or block.get("reduced_dim") != k:
                raise ValueError("metric cache block dimension mismatch")
            for key in ("B", "inverse_root", "eigenvectors"):
                _array(block.get(key), f"cache {key}", (k, k))
            values = _array(block.get("eigenvalues"), "cache eigenvalues", (k,))
            if np.any(values <= 0.0):
                raise ValueError("cached eigenvalues must be positive")
            _real(block.get("background_eigenvalue"), "background eigenvalue", positive=True)
        return basis, blocks

    @staticmethod
    def _reduced_lens(block: Mapping[str, Any], projected: np.ndarray,
                      diag: dict[str, Any]) -> np.ndarray:
        Q = block["eigenvectors"]
        coordinates = _matmul(Q.T, projected, diag)
        return _matmul(Q, coordinates / block["eigenvalues"], diag)

    def direction(self, theta: Any, g: Any, Xprobe: Any, cache: Any, step: int,
                  arm: str, clock: Any, alpha: float = 0.2) -> tuple[np.ndarray, dict[str, Any]]:
        """Exact full-space inverse action using reduced factors plus complement.

        Within Q, apply B_r^-1/2 exp(-alpha*S_r) B_r^-1/2 in that order.
        Outside Q, apply exp(-alpha*s_perp)/b_perp. No component of g is dropped.
        scalar matches the GLOBAL predicted decrease and retains the whole Lens
        direction. Alpha zero uses exactly the same cached Lens computation path.
        """
        parameters, probes = self._inputs(theta, Xprobe)
        gradient = _array(g, "g", (self.parameter_count,))
        step = _positive_integer(step, "step", 0)
        alpha = _real(alpha, "alpha")
        if arm not in {"lens", "prime", "nonprime", "scrambled", "scalar"}:
            raise ValueError("unsupported metric arm")
        basis, blocks = self._cache(cache, probes)
        diag = _diagnostics()
        effective_alpha = 0.0 if arm == "lens" else alpha
        diag.update(arm=arm, alpha=effective_alpha)
        use_modulation = effective_alpha != 0.0
        start = perf_counter()
        result = np.empty_like(gradient)
        lens_result = np.empty_like(gradient) if arm == "scalar" and use_modulation else None
        _elapsed(diag, "allocation_seconds", start)
        if use_modulation:
            logits, jacobians = self._reduced_jacobian(parameters, probes, basis, True, diag)
            start = perf_counter()
            # Identical v2 clock, density, self-exclusion, IDs and scramble semantics.
            weights = _v2_clock_weights(logits.reshape(-1), step, arm, clock)
            clock_elapsed = perf_counter() - start
            diag["clock_seconds"] += clock_elapsed
            diag["modulation_seconds"] += clock_elapsed
        else:
            jacobians = [None] * len(blocks)
        for index, (block, J) in enumerate(zip(blocks, jacobians)):
            first, last = block["start"], block["stop"]
            d, k = block["ambient_dim"], block["reduced_dim"]
            background = block["background_eigenvalue"]
            whole = perf_counter()
            g_block = gradient[first:last]
            projected = self.project_block(g_block, index, basis, diag)
            # Preserve the full ambient gradient, including unseen probe directions.
            complement = g_block - self.lift_block(projected, index, basis, diag)
            diag["solve_seconds"] += perf_counter() - whole
            if not use_modulation:
                whole = perf_counter()
                reduced_action = self._reduced_lens(block, projected, diag)
                result[first:last] = (self.lift_block(reduced_action, index, basis, diag)
                                      + complement / background)
                diag["solve_seconds"] += perf_counter() - whole
                diag["metric_solves"] += 1
                continue
            whole = perf_counter()
            start = perf_counter()
            U, pullback = normalized_pullback(J.reshape(-1, k))
            weighted = weights[:, None] * U
            _elapsed(diag, "assembly_seconds", start)
            T = _matmul(U.T, weighted, diag) / U.shape[0]
            start = perf_counter()
            T = 0.5 * (T + T.T)
            tau = float(np.trace(T)) / d
            centered_reduced = T - tau * np.eye(k)
            # This stable sum includes ALL d-k complement eigenvalues.
            raw_norm = float(np.hypot(np.linalg.norm(centered_reduced, ord="fro"),
                                      np.sqrt(d - k) * abs(tau)))
            if not np.isfinite(raw_norm):
                raise ValueError("ambient centered modulation norm must be finite")
            divisor = max(raw_norm, 1e-12)
            S_reduced = centered_reduced / divisor
            S_complement = -tau / divisor
            floor_hit = int(raw_norm < 1e-12)
            _elapsed(diag, "assembly_seconds", start)
            diag["modulation_seconds"] += perf_counter() - whole
            whole = perf_counter()
            start = perf_counter()
            try:
                values, vectors = np.linalg.eigh(S_reduced)
            except np.linalg.LinAlgError as exc:
                raise ValueError("reduced modulation eigendecomposition failed") from exc
            _elapsed(diag, "eigh_seconds", start)
            spectral = max(float(np.max(np.abs(values))), abs(S_complement) if d > k else 0.0)
            if not np.isfinite(spectral) or spectral > 1.0 + 1e-10:
                raise ValueError("ambient modulation violated its spectral bound")
            diag["factor_seconds"] += perf_counter() - whole
            diag["factorizations"] += 1
            whole = perf_counter()
            start = perf_counter()
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                try:
                    exponent = np.exp(-effective_alpha * values)
                    complement_exponent = float(np.exp(-effective_alpha * S_complement))
                except FloatingPointError as exc:
                    raise ValueError("metric exponential failed") from exc
            _elapsed(diag, "exp_seconds", start)
            root = block["inverse_root"]
            left = _matmul(root, projected, diag)
            eigen_coordinates = _matmul(vectors.T, left, diag)
            middle = _matmul(vectors, exponent * eigen_coordinates, diag)
            reduced_action = _matmul(root, middle, diag)
            result[first:last] = (
                self.lift_block(reduced_action, index, basis, diag)
                + (complement_exponent / background) * complement)
            diag["metric_solves"] += 1
            if lens_result is not None:
                lens_reduced = self._reduced_lens(block, projected, diag)
                lens_result[first:last] = (
                    self.lift_block(lens_reduced, index, basis, diag) + complement / background)
                diag["metric_solves"] += 1
            diag["solve_seconds"] += perf_counter() - whole
            diag["zero_pullbacks"] += pullback["zero_pullbacks"]
            diag["pullback_floor_hits"] += pullback["pullback_floor_hits"]
            diag["norm_floor_hits"] += floor_hit
            diag["blocks"].append({
                "start": first, "stop": last, "ambient_dim": d, "reduced_dim": k,
                "complement_dim": d - k, "raw_frobenius_norm": raw_norm,
                "frobenius_norm": float(np.hypot(np.linalg.norm(S_reduced, ord="fro"),
                                                np.sqrt(d - k) * abs(S_complement))),
                "trace": float(np.trace(S_reduced) + (d - k) * S_complement),
                "spectral_norm": spectral, "complement_S_eigenvalue": S_complement,
                "norm_floor_hits": floor_hit, **pullback,
            })
        start = perf_counter()
        if not np.all(np.isfinite(result)):
            raise ValueError("metric action must be finite")
        slope = float(np.dot(gradient, result))
        nonzero = bool(np.any(gradient != 0.0))
        if not np.isfinite(slope) or (nonzero and slope <= 0.0):
            raise ValueError("metric action failed the strict-descent guard")
        multiplier = 1.0
        if lens_result is not None:
            if nonzero:
                denominator = float(np.dot(gradient, lens_result))
                if not np.isfinite(denominator) or denominator <= 0.0:
                    raise ValueError("global scalar denominator must be finite and positive")
                multiplier = slope / denominator
                result = multiplier * lens_result
            else:
                result = np.zeros_like(gradient)
        final_slope = float(np.dot(gradient, result))
        if not np.all(np.isfinite(result)) or not np.isfinite(final_slope) or (nonzero and final_slope <= 0.0):
            raise ValueError("final action failed the finite strict-descent guard")
        diag["solve_seconds"] += perf_counter() - start
        # Diagnostics only: no artificial scalar-denominator or gradient floor.
        # Alpha-zero scalar follows the same Lens path, so its ratio is exactly one.
        scalar_numerator = slope if arm == "scalar" and nonzero else None
        scalar_denominator = (
            float(np.dot(gradient, lens_result)) if lens_result is not None and nonzero
            else slope if arm == "scalar" and nonzero else None)
        norm_scale = float(np.max(np.abs(gradient)))
        gradient_norm = (
            norm_scale * float(np.linalg.norm(gradient / norm_scale))
            if norm_scale > 0.0 else 0.0)
        diag.update(prime_predicted_decrease=slope, predicted_decrease=final_slope,
                    scalar_multiplier=float(multiplier), zero_gradient=not nonzero,
                    scalar_numerator=scalar_numerator, scalar_denominator=scalar_denominator,
                    scalar_zero_gradient=bool(arm == "scalar" and not nonzero),
                    gradient_norm=gradient_norm, finite=True)
        return result, diag


def fit_metric(model: Model, theta: Any, Xprobe: Any, rho: float = 0.1,
               basis: Any = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convenience wrapper for Model.fit_metric."""
    return model.fit_metric(theta, Xprobe, rho=rho, basis=basis)


def direction(model: Model, theta: Any, g: Any, Xprobe: Any, cache: Any, step: int,
              arm: str, clock: Any, alpha: float = 0.2) -> tuple[np.ndarray, dict[str, Any]]:
    """Convenience wrapper for Model.direction."""
    return model.direction(theta, g, Xprobe, cache, step, arm, clock, alpha=alpha)
