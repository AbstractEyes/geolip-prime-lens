"""Bounded synthetic profiling; no MNIST data or model publication.

run_profile is invoked by the installed MNIST runner. A single owned child makes
the 120-second wall limit enforceable even while a native eigensolver is blocked.
Only scalar diagnostics/curves cross the pipe; no arrays or weights are saved.
"""
from __future__ import annotations

import cProfile
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import platform
import pstats
import re
import statistics
import time

import numpy as np
import psutil
from threadpoolctl import threadpool_info, threadpool_limits

from ..metric import make_clock, modulation, normalized_pullback
from ..classifiers.core import _weights
from .core import Model

BUDGET_SECONDS = 120.0
MEMORY_LIMIT = 1024 ** 3
SEED = 7331
STEPS = 20
REPEATS = 3
PROFILE_LR = 1e-5
MACRO = ("basis_seconds", "probe_seconds", "jacobian_seconds", "curvature_seconds",
         "factor_seconds", "modulation_seconds", "solve_seconds")
MICRO = ("gemm_seconds", "eigh_seconds", "exp_seconds", "qr_seconds",
         "allocation_seconds", "assembly_seconds", "clock_seconds")
COUNTS = ("basis_builds", "probe_forward_passes", "probe_examples",
          "jacobian_evaluations", "curvature_refreshes", "factorizations",
          "metric_solves", "zero_pullbacks", "pullback_floor_hits",
          "norm_floor_hits", "fallbacks", "raw_negative_roundoff_count",
          "eigenvalue_clips", "roundoff_clipping_count")


def _merge(totals, diagnostics):
    for key in MACRO + MICRO + COUNTS:
        totals[key] = totals.get(key, 0) + diagnostics.get(key, 0)


def _trajectory(X, y, probes):
    """Same synthetic 20-step workload for each repeat and the cProfile pass."""
    began = time.perf_counter()
    model = Model()
    theta = model.init_params(SEED + 110000)
    mark = time.perf_counter()
    clock = make_clock(320, SEED + 310000)
    clock_setup = time.perf_counter() - mark
    basis = model.prepare_basis(probes)
    totals = {}
    _merge(totals, basis["diagnostics"])
    gradient_seconds = metrics_seconds = 0.0
    curves = []
    cache = None
    for step in range(STEPS):
        mark = time.perf_counter()
        loss, gradient = model.loss_grad(theta, X, y)
        gradient_seconds += time.perf_counter() - mark
        if step % 5 == 0:
            cache, diagnostics = model.fit_metric(theta, probes, basis=basis)
            _merge(totals, diagnostics)
        action, diagnostics = model.direction(
            theta, gradient, probes, cache, step, "prime", clock, alpha=0.2)
        _merge(totals, diagnostics)
        theta = theta - PROFILE_LR * action
        mark = time.perf_counter()
        ce, accuracy = model.metrics(theta, X, y)
        metrics_seconds += time.perf_counter() - mark
        if not np.isfinite(ce) or not np.all(np.isfinite(theta)):
            raise ValueError("synthetic profiling trajectory became nonfinite")
        curves.append({"step": step + 1, "seconds": time.perf_counter() - began,
                       "ce_before": loss, "ce_after": ce, "accuracy": accuracy})
    seconds = time.perf_counter() - began
    macro = {key: totals[key] for key in MACRO}
    return {
        "seconds": seconds, "seconds_per_update": seconds / STEPS,
        "gradient_seconds": gradient_seconds, "metrics_seconds": metrics_seconds,
        "clock_setup_seconds": clock_setup, "macro_seconds": macro,
        "nested_micro_seconds": {key: totals[key] for key in MICRO},
        "counts": {**{key: int(totals[key]) for key in COUNTS},
                   "gradient_calls": STEPS, "gradient_examples": STEPS * len(X),
                   "metrics_calls": STEPS, "metrics_examples": STEPS * len(X)},
        "unallocated_seconds": seconds - gradient_seconds - metrics_seconds
                               - clock_setup - sum(macro.values()),
        "curves": curves,
    }


def _stats(samples):
    return {"samples_seconds": samples, "mean_seconds": statistics.fmean(samples),
            "median_seconds": statistics.median(samples),
            "min_seconds": min(samples), "max_seconds": max(samples)}


def _bench(name, operation, shape, inner=1):
    samples = []
    for _ in range(REPEATS):
        began = time.perf_counter()
        for _ in range(inner):
            value = operation()
        elapsed = time.perf_counter() - began
        samples.append(elapsed / inner)
        # Consume a scalar outside the timer; NumPy operations are synchronous.
        if isinstance(value, tuple):
            value = value[0]
        if not np.isfinite(np.asarray(value).flat[0]):
            raise ValueError("nonfinite synthetic kernel result")
    return {"name": name, "shape": shape, "repetitions": REPEATS,
            "calls_per_repetition": inner, **_stats(samples)}


def _profile_summary(profiler):
    stats = pstats.Stats(profiler)
    rows = []
    categories = {}
    for (filename, line, name), (primitive, total, own, cumulative, _) in stats.stats.items():
        base = filename.replace("\\", "/").rsplit("/", 1)[-1]
        text = name.lower()
        if filename == "~":
            category = ("visible_native_numpy_call" if any(
                token in text for token in ("numpy", "ndarray", "ufunc", "_linalg"))
                else "other_builtin_call")
        elif base in {"linalg.py", "_linalg.py", "lapack_lite.py"}:
            category = "numpy_linalg_wrapper_mixed_self"
        else:
            category = "python_frame_mixed_self"
        categories[category] = categories.get(category, 0.0) + own
        rows.append({"file": base, "line": line, "function": name,
                     "primitive_calls": primitive, "total_calls": total,
                     "self_seconds": own, "cumulative_seconds": cumulative,
                     "category": category})
    own = sorted(rows, key=lambda row: row["self_seconds"], reverse=True)[:30]
    cumulative = sorted(rows, key=lambda row: row["cumulative_seconds"], reverse=True)[:30]
    result = {"total_calls": stats.total_calls, "primitive_calls": stats.prim_calls,
              "total_self_seconds": stats.total_tt,
              "self_time_categories_seconds": categories,
              "top30_self": own, "top30_cumulative": cumulative}
    lines = [
        "Synthetic MNIST-shape PrimeLens workload: 20 updates, stale B refreshed every 5.",
        "cProfile adds overhead. These times must not replace unprofiled wall times.",
        "Python-frame self time includes native work that cProfile cannot expose.",
        "In particular @/ufunc work can be attributed to its Python caller.",
        "Category shares are not a pure Python/native CPU decomposition.",
        "",
        "Self seconds | cumulative seconds | primitive/total calls | basename:line(function)",
    ]
    for row in own:
        lines.append(
            f'{row["self_seconds"]:.9f} | {row["cumulative_seconds"]:.9f} | '
            f'{row["primitive_calls"]}/{row["total_calls"]} | '
            f'{row["file"]}:{row["line"]}({row["function"]})')
    lines.extend(("", "Self-time categories (observational, mixed):"))
    lines.extend(f"{key}: {value:.9f}" for key, value in sorted(categories.items()))
    return result, "\n".join(lines) + "\n"


def _first_block_jacobian(model, theta, probes, coordinates=None):
    """Independent analytic first-pair J, avoiding the full-J verification guard."""
    U = theta[:model.incoming_size].reshape(model.hidden, model.input_width)
    V = theta[model.incoming_size:].reshape(model.classes, model.output_width)
    augmented = np.column_stack((probes, np.ones(len(probes))))
    hidden = np.tanh(augmented @ U.T)
    logits = np.column_stack((hidden, np.ones(len(probes)))) @ V.T
    coefficients = V[None, :, :2] * (1.0 - hidden[:, None, :2] ** 2)
    inputs = augmented if coordinates is None else coordinates
    J = (coefficients[:, :, :, None] * inputs[:, None, None, :]).reshape(
        len(probes), model.classes, -1)
    J -= J.mean(axis=1, keepdims=True)
    logits -= logits.mean(axis=1, keepdims=True)
    return logits.reshape(-1), J.reshape(len(probes) * model.classes, -1)


def _reduced_block(model, theta, gradient, probes, cache, clock):
    block, basis = cache["blocks"][0], cache["basis"]
    z, J = _first_block_jacobian(model, theta, probes, basis["input_coordinates"])
    weights = _weights(z, 3, "prime", clock)
    unit, _ = normalized_pullback(J)
    T = unit.T @ (weights[:, None] * unit) / len(unit)
    T = 0.5 * (T + T.T)
    dimension, rank = block["ambient_dim"], block["reduced_dim"]
    tau = np.trace(T) / dimension
    centered = T - tau * np.eye(rank)
    norm = np.hypot(np.linalg.norm(centered, ord="fro"),
                    np.sqrt(dimension - rank) * abs(tau))
    divisor = max(float(norm), 1e-12)
    S = centered / divisor
    eigenvalues, vectors = np.linalg.eigh(S)
    projected = model.project_block(gradient, 0, basis)
    complement = gradient - model.lift_block(projected, 0, basis)
    root = block["inverse_root"]
    action = root @ (vectors @ (np.exp(-0.2 * eigenvalues) * (vectors.T @ (root @ projected))))
    return (model.lift_block(action, 0, basis)
            + np.exp(0.2 * tau / divisor) / block["background_eigenvalue"] * complement)


def _dense_comparison(rng, probes, X, y, send, deadline):
    """One 1570-coordinate block; same cached B, current J, clock and full g.

    Dense reconstruction/factor setup is measured separately. The per-action
    comparison includes current analytic J, pullback, modulation and inverse
    action in BOTH representations; it is not an optimizer superiority test.
    """
    model = Model()
    old = model.init_params(SEED + 110000)
    current = old + rng.normal(scale=1e-4, size=old.shape)
    clock = make_clock(320, SEED + 310000)
    setup = time.perf_counter()
    cache, _ = model.fit_metric(old, probes)
    _, full_gradient = model.loss_grad(current, X, y)
    gradient = full_gradient[:1570]
    cache_setup = time.perf_counter() - setup
    setup = time.perf_counter()
    Q = model.block_basis(0, cache["basis"])
    block = cache["blocks"][0]
    B = Q @ block["B"] @ Q.T + block["background_eigenvalue"] * (
        np.eye(1570) - Q @ Q.T)
    bvalues, bvectors = np.linalg.eigh((B + B.T) * 0.5)
    if bvalues[0] <= 0:
        raise ValueError("dense reference base is not SPD")
    root = (bvectors * np.sqrt(bvalues)) @ bvectors.T
    dense_setup = time.perf_counter() - setup
    actual, _ = model.direction(current, full_gradient, probes, cache, 3, "prime", clock)
    rows = []
    send("dense_comparison", {"status": "running", "repetitions": rows,
                             "cache_setup_seconds": cache_setup,
                             "dense_factor_setup_seconds": dense_setup})
    for repetition in range(REPEATS):
        if time.perf_counter() >= deadline - 2:
            break
        mark = time.perf_counter()
        reduced = _reduced_block(model, current, gradient, probes, cache, clock)
        reduced_time = time.perf_counter() - mark
        mark = time.perf_counter()
        z, J = _first_block_jacobian(model, current, probes)
        S, _ = modulation(z, J, 3, clock, mode="prime")
        values, vectors = np.linalg.eigh((S + S.T) * 0.5)
        exponential = (vectors * np.exp(0.2 * values)) @ vectors.T
        M = root @ exponential @ root
        dense = np.linalg.solve(M, gradient)
        dense_time = time.perf_counter() - mark
        difference = dense - reduced
        error = float(np.linalg.norm(difference) / max(np.linalg.norm(dense), 1e-300))
        core_error = float(np.max(np.abs(reduced - actual[:1570])))
        passed = bool(np.allclose(dense, reduced, rtol=2e-7, atol=2e-8)
                      and np.allclose(reduced, actual[:1570], rtol=2e-10, atol=2e-9))
        rows.append({"repeat": repetition, "dense_seconds": dense_time,
                     "reduced_seconds": reduced_time, "relative_l2_error": error,
                     "max_abs_error": float(np.max(np.abs(difference))),
                     "reduced_vs_core_max_abs_error": core_error, "parity_pass": passed})
        send("dense_comparison", {
            "status": "running", "repetitions": rows,
            "cache_setup_seconds": cache_setup, "dense_factor_setup_seconds": dense_setup,
            "ambient_dimension": 1570, "reduced_dimension": 64,
            "dense_tolerance": {"rtol": 2e-7, "atol": 2e-8},
            "core_tolerance": {"rtol": 2e-10, "atol": 2e-9}})
        if not passed:
            raise ValueError("dense/reduced representative action parity failed")
    return {
        "status": "complete" if len(rows) == REPEATS else "resource_stop",
        "repetitions": rows, "ambient_dimension": 1570, "reduced_dimension": 64,
        "cache_setup_seconds": cache_setup, "dense_factor_setup_seconds": dense_setup,
        "dense_mean_seconds": statistics.fmean(row["dense_seconds"] for row in rows) if rows else None,
        "reduced_mean_seconds": statistics.fmean(row["reduced_seconds"] for row in rows) if rows else None,
        "all_parity_pass": bool(rows) and all(row["parity_pass"] for row in rows),
        "scope": "First incoming pair only; stale B/current structure; full complement retained. "
                 "Both action timers exclude cached-base setup. Dense factor construction is listed separately.",
        "dense_tolerance": {"rtol": 2e-7, "atol": 2e-8},
        "core_tolerance": {"rtol": 2e-10, "atol": 2e-9},
    }


def _worker(connection, deadline):
    def send(key, value):
        connection.send((key, value))
    try:
        with threadpool_limits(limits=1):
            pools = [{key: item.get(key) for key in
                      ("internal_api", "num_threads", "prefix", "version")}
                     for item in threadpool_info()]
            if not pools or any(item["num_threads"] != 1 for item in pools):
                raise RuntimeError("profiling requires verified one-thread native pools")
            send("environment", {"python": platform.python_version(),
                                 "numpy": np.__version__, "platform": platform.system(),
                                 "threadpools": pools})
            rng = np.random.default_rng(SEED)
            X = rng.random((256, 784), dtype=np.float64)
            probes = X[:32].copy()
            y = rng.integers(0, 10, size=256, dtype=np.int64)
            repeats = []
            for repetition in range(REPEATS):
                result = _trajectory(X, y, probes)
                result["repeat"] = repetition
                repeats.append(result)
                send("trajectory_repeats", repeats)
            mean = {key: statistics.fmean(row[key] for row in repeats)
                    for key in ("seconds", "seconds_per_update", "gradient_seconds",
                                "metrics_seconds", "clock_setup_seconds", "unallocated_seconds")}
            mean["macro_seconds"] = {key: statistics.fmean(
                row["macro_seconds"][key] for row in repeats) for key in MACRO}
            mean["nested_micro_seconds"] = {key: statistics.fmean(
                row["nested_micro_seconds"][key] for row in repeats) for key in MICRO}
            send("trajectory_mean", mean)
            profiler = cProfile.Profile()
            profiler.enable()
            profiled_trajectory = _trajectory(X, y, probes)
            profiler.disable()
            summary, readable = _profile_summary(profiler)
            summary["trajectory"] = profiled_trajectory
            send("cprofile", summary)
            send("cprofile_text", readable)
            kernels = []
            def add(result):
                kernels.append(result)
                send("kernel_microbenchmarks", kernels)
            right = rng.normal(size=(784, 8))
            add(_bench("gemm", lambda: X @ right, [[256, 784], [784, 8]], inner=32))
            U = rng.normal(size=(320, 64))
            weights = rng.uniform(-1, 1, size=320)
            add(_bench("weighted_gram_including_weight_assembly",
                       lambda: U.T @ (weights[:, None] * U), [[320, 64], [320]], inner=16))
            for dimension in (64, 90):
                A = rng.normal(size=(dimension, dimension))
                symmetric = (A + A.T) / np.sqrt(2 * dimension)
                values, vectors = np.linalg.eigh(symmetric)
                vector = rng.normal(size=dimension)
                add(_bench("eigh", lambda S=symmetric: np.linalg.eigh(S),
                           [dimension, dimension]))
                add(_bench("exp_elementwise_only", lambda v=values: np.exp(-0.2 * v),
                           [dimension], inner=256))
                add(_bench("exp_action_given_eigenbasis",
                           lambda v=values, Q=vectors, g=vector:
                           Q @ (np.exp(-0.2 * v) * (Q.T @ g)),
                           [dimension, dimension], inner=64))
            if time.perf_counter() < deadline - 20:
                A = rng.normal(size=(1570, 1570))
                symmetric = (A + A.T) / np.sqrt(2 * 1570)
                add(_bench("eigh", lambda: np.linalg.eigh(symmetric), [1570, 1570]))
                del A, symmetric
            else:
                send("large_kernel_skip", "Insufficient remaining budget for 1570 eigh.")
            if time.perf_counter() < deadline - 20:
                send("dense_comparison", _dense_comparison(rng, probes, X, y, send, deadline))
            else:
                send("dense_comparison", {"status": "skipped_budget",
                     "reason": "Less than 20 seconds remain; use the independent small-model parity suite."})
            send("worker_peak_process_bytes", _peak_bytes(psutil.Process()))
            send("worker_complete", True)
    except Exception as exc:
        send("worker_error", {"type": type(exc).__name__, "message": str(exc)})
    finally:
        connection.close()


def _peak_bytes(process):
    memory = process.memory_info()
    return int(max(memory.rss, getattr(memory, "peak_wset", 0)))


def _drain_pipe(connection, report):
    """Retain every complete queued message; closed Windows pipes are normal EOF."""
    while True:
        try:
            if not connection.poll():
                return True
            key, value = connection.recv()
        except (EOFError, OSError):
            # Windows may raise BrokenPipeError(109) in poll(), not recv().
            return False
        report[key] = value


def run_profile(out, source):
    """Write profile.json and cprofile.txt; return the full scalar-only report.

    Call through the installed module entry point (spawn-safe main guard).
    A timeout kills only the child created by this function and retains all
    already-received sections. It never launches training or accesses datasets.
    """
    if not isinstance(source, str) or re.fullmatch(r"[0-9a-fA-F]{7,64}", source) is None:
        raise ValueError("source must be the hexadecimal source revision")
    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("profile.json", "cprofile.txt"):
        if (directory / name).exists():
            raise FileExistsError(f"Profile output already exists: {name}; use a fresh output directory.")
    began = time.perf_counter()
    deadline = began + BUDGET_SECONDS
    report = {
        "schema_version": 1, "source_sha": source, "synthetic_only": True,
        "official_test_accessed": False, "dataset_accessed": False,
        "budget_seconds": BUDGET_SECONDS, "memory_limit_bytes": MEMORY_LIMIT,
        "seed": SEED, "model": [784, 8, 10], "parameter_count": 6370,
        "probe_count": 32, "batch_size": 256, "steps_per_trajectory": STEPS,
        "repetitions": REPEATS, "learning_rate": PROFILE_LR, "alpha": 0.2,
        "curvature_refresh_interval": 5,
        "profile_implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "interpretation": [
            "Synthetic workload profiles cost, not MNIST accuracy or optimizer superiority.",
            "Macro timers and nested micro timers overlap; never sum the two groups.",
            "Unallocated wall time includes dispatch, validation, updates and bookkeeping.",
            "Named GEMM/eigh/QR/exp timers include Python call and timing overhead.",
            "Gradient time contains GEMM; its kernels are not fully attributed by core micro timers.",
            "cProfile Python-frame self time can contain invisible BLAS/ufunc work; "
            "category shares cannot establish a Python-versus-native percentage.",
            "Native microbenchmarks exclude setup and report three raw samples; "
            "small kernels batch calls within each sample to reduce timer noise.",
            "The dense reference verifies one 1570-coordinate block; its timing is a "
            "representation comparison, not a trained optimizer baseline.",
        ],
    }
    receive = transmit = process = None
    peak = 0
    status, reason = "incomplete", ""
    try:
        context = mp.get_context("spawn")
        receive, transmit = context.Pipe(duplex=False)
        process = context.Process(target=_worker, args=(transmit, deadline - 1),
                                  name="prime-lens-synthetic-profile")
        process.start()
        transmit.close()
        monitored = psutil.Process(process.pid)
        while True:
            pipe_open = _drain_pipe(receive, report)
            if not pipe_open:
                report["pipe_closed"] = True
            if report.get("worker_complete"):
                status = "complete"
                break
            if report.get("worker_error"):
                status, reason = "failed", report["worker_error"]["type"]
                break
            if not pipe_open or not process.is_alive():
                # A final drain closes the exit-versus-poll race.
                _drain_pipe(receive, report)
                if report.get("worker_complete"):
                    status = "complete"
                elif report.get("worker_error"):
                    status, reason = "failed", report["worker_error"]["type"]
                else:
                    status, reason = "failed", "profiling child closed before completion"
                break
            try:
                peak = max(peak, _peak_bytes(monitored))
            except psutil.NoSuchProcess:
                pass
            if peak > MEMORY_LIMIT:
                status, reason = "resource_stop", "owned profiling child exceeded 1 GiB"
                break
            if time.perf_counter() >= deadline - 0.25:
                status, reason = "resource_stop", "120-second profile wall deadline"
                break
            time.sleep(0.02)
    except BaseException as exc:
        status, reason = "failed", type(exc).__name__
        report["controller_error"] = {"type": type(exc).__name__, "message": str(exc)}
        if not isinstance(exc, Exception):
            raise
    finally:
        try:
            if receive is not None:
                _drain_pipe(receive, report)
            if process is not None and process.is_alive():
                if status == "complete":
                    process.join(timeout=0.1)
                if process.is_alive():
                    process.terminate()
            if process is not None and process.pid is not None:
                process.join(timeout=0.1)
            if receive is not None:
                _drain_pipe(receive, report)
        except Exception as exc:
            report["cleanup_error"] = {"type": type(exc).__name__, "message": str(exc)}
        finally:
            for connection in (receive, transmit):
                if connection is not None:
                    try:
                        connection.close()
                    except OSError:
                        pass
            peak = max(peak, report.get("worker_peak_process_bytes", 0))
            report.update(status=status, reason=reason,
                          child_exitcode=process.exitcode if process is not None else None,
                          peak_process_bytes=peak,
                          phase_wall_seconds=time.perf_counter() - began)
            readable = report.pop(
                "cprofile_text",
                "No completed cProfile pass; see profile.json for retained partial data.\n")
            # Preserve JSON first even if the optional human-readable write fails.
            (directory / "profile.json").write_text(
                json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8", newline="\n")
            (directory / "cprofile.txt").write_text(
                readable, encoding="utf-8", newline="\n")
    print(json.dumps({"phase": "profile", "status": status,
                      "seconds": report["phase_wall_seconds"],
                      "peak_process_bytes": peak}), flush=True)
    return report
