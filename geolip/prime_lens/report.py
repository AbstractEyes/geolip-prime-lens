"""Analyze saved PrimeLens toy artifacts without running experiments.

Reads only evaluation/repeat summary.json and evaluation curves.csv.gz.
Uses the standard library; no NumPy, network, plotting package, or Hub access.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import html
import json
import math
from pathlib import Path
import statistics

ARMS = ("adam", "gd", "lens", "prime", "nonprime", "scrambled",
        "monotone", "scalar", "prime_identity")
TASKS = ("quadratic", "nonlinear")
SEEDS = (201, 202, 203, 204, 205)
CONTROLS = ("lens", "nonprime", "scrambled", "monotone", "scalar", "adam")
COLORS = ("#64748b", "#b45309", "#2563eb", "#dc2626", "#7c3aed",
          "#db2777", "#059669", "#0891b2", "#57534e")
LABELS = {"adam": "Adam", "gd": "GD", "lens": "Lens", "prime": "PrimeLens",
          "nonprime": "Nonprime", "scrambled": "Scrambled", "monotone": "Monotone",
          "scalar": "Scalar control", "prime_identity": "PrimeLens (B=I)"}


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def median(values):
    values = [v for v in values if finite(v)]
    return statistics.median(values) if values else None


def range_spread(values):
    values = [v for v in values if finite(v)]
    return max(values) - min(values) if values else None


def relative_range(values):
    center = median(values)
    if center == 0 and all(v == 0 for v in values):
        return 0.0
    return range_spread(values) / center if center is not None and center > 0 else None


def succeeded(row):
    return (row is not None and row.get("status") == "converged"
            and finite(row.get("relative_loss")) and 0 <= row["relative_loss"] <= 1e-6
            and finite(row.get("parameter_error")) and 0 <= row["parameter_error"] <= 1e-3
            and finite(row.get("total_seconds")) and row["total_seconds"] > 0
            and finite(row.get("updates")) and row["updates"] >= 0)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_summary(directory, phase):
    path = Path(directory) / "summary.json"
    if phase == "repeat" and not path.is_file():
        return [], {}
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a JSON array")
    index = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{path}: summary rows must be objects")
        task, arm, seed = row.get("task"), row.get("arm"), row.get("seed")
        repeat = row.get("repeat", 0)
        if task not in TASKS or arm not in ARMS:
            raise ValueError(f"{path}: unexpected task/arm {task}/{arm}")
        if phase == "evaluation" and (seed not in SEEDS or repeat != 0):
            raise ValueError(f"{path}: expected held seeds and repeat zero")
        if phase == "repeat" and (seed != 201 or repeat not in (1, 2)):
            raise ValueError(f"{path}: expected held seed 201 and repeats one/two")
        key = (task, arm, seed, repeat)
        if key in index:
            raise ValueError(f"{path}: duplicate run {key}")
        index[key] = row
    return rows, index


def row_summary(task, arm, index):
    rows = [index[(task, arm, seed, 0)] for seed in SEEDS
            if (task, arm, seed, 0) in index]
    good = [r for r in rows if succeeded(r)]
    component_names = sorted({k for r in rows for k in r.get("components", {})})
    count_names = sorted({k for r in rows for k in r.get("counts", {})})
    def overhead(row):
        total = row.get("total_seconds")
        components = list(row.get("components", {}).values())
        if not finite(total) or any(not finite(x) for x in components):
            return None
        return total - sum(components)
    return {
        "task": task, "arm": arm, "expected": 5, "present": len(rows),
        "converged": len(good), "failed_or_censored": len(rows) - len(good),
        "missing": 5 - len(rows),
        "median_updates_to_target": median([r["updates"] for r in good]),
        "median_ms_to_target": median([1000 * r["total_seconds"] for r in good]),
        "median_final_relative_loss_all_finite": median([r.get("relative_loss") for r in rows]),
        "median_final_parameter_error_all_finite": median([r.get("parameter_error") for r in rows]),
        "median_final_loss_all_finite": median([r.get("final_loss") for r in rows]),
        "median_total_ms_all": median([1000 * r["total_seconds"] for r in rows
                                      if finite(r.get("total_seconds"))]),
        "component_median_ms_all": {key: median([
            1000 * r["components"][key] for r in rows
            if finite(r.get("components", {}).get(key))]) for key in component_names},
        "median_unallocated_ms_all": median([
            1000 * overhead(r) for r in rows if overhead(r) is not None]),
        "counts_median_all": {key: median([r.get("counts", {}).get(key) for r in rows])
                              for key in count_names},
        "counts_sum_all": {key: sum(r.get("counts", {}).get(key, 0) for r in rows
                                    if finite(r.get("counts", {}).get(key, 0)))
                           for key in count_names},
        "statuses": {status: sum(r.get("status") == status for r in rows)
                     for status in sorted({str(r.get("status")) for r in rows})},
    }


def repeat_summary(task, arm, evaluation, repeats):
    rows = [evaluation.get((task, arm, 201, 0)),
            repeats.get((task, arm, 201, 1)), repeats.get((task, arm, 201, 2))]
    available = [r for r in rows if r is not None]
    same_problem = (len(available) == 3
                    and len({r.get("data_sha256") for r in available}) == 1
                    and bool(available[0].get("data_sha256")))
    same_lr = len(available) == 3 and len({r.get("lr") for r in available}) == 1
    valid = len(available) == 3 and all(succeeded(r) for r in available) and same_problem and same_lr
    return {
        "task": task, "arm": arm, "present": len(available),
        "converged": sum(succeeded(r) for r in available),
        "same_problem": same_problem, "same_learning_rate": same_lr,
        "valid": valid,
        "updates": [r.get("updates") if r else None for r in rows],
        "total_seconds": [r.get("total_seconds") if r else None for r in rows],
        "update_relative_range": relative_range([r["updates"] for r in available]) if valid else None,
        "time_relative_range": relative_range([r["total_seconds"] for r in available]) if valid else None,
        "final_relative_loss_range": range_spread([r.get("relative_loss") for r in available]),
        "final_parameter_error_range": range_spread([r.get("parameter_error") for r in available]),
    }


def compare(task, treatment, control, evaluation, repeat_stats):
    pairs = []
    for seed in SEEDS:
        a, b = evaluation.get((task, treatment, seed, 0)), evaluation.get((task, control, seed, 0))
        record = {
            "seed": seed, "treatment_status": a.get("status") if a else "missing",
            "control_status": b.get("status") if b else "missing",
            "both_converged": succeeded(a) and succeeded(b), "paired": False,
            "update_gain": None, "time_gain": None, "wins_both_10_percent": False,
        }
        if record["both_converged"]:
            same_data = bool(a.get("data_sha256")) and a.get("data_sha256") == b.get("data_sha256")
            positive_denominators = b["updates"] > 0 and b["total_seconds"] > 0
            record["same_problem"] = same_data
            if same_data and positive_denominators:
                record["paired"] = True
                record["update_gain"] = 1 - a["updates"] / b["updates"]
                record["time_gain"] = 1 - a["total_seconds"] / b["total_seconds"]
                record["wins_both_10_percent"] = (
                    a["updates"] <= 0.9 * b["updates"] and a["total_seconds"] <= 0.9 * b["total_seconds"])
        pairs.append(record)
    paired = [p for p in pairs if p["paired"]]
    gains_u, gains_t = [p["update_gain"] for p in paired], [p["time_gain"] for p in paired]
    a_repeat, b_repeat = repeat_stats[f"{task}/{treatment}"], repeat_stats[f"{task}/{control}"]
    repeat_valid = a_repeat["valid"] and b_repeat["valid"]
    repeat_u = max(a_repeat["update_relative_range"], b_repeat["update_relative_range"]) if repeat_valid else None
    repeat_t = max(a_repeat["time_relative_range"], b_repeat["time_relative_range"]) if repeat_valid else None
    seed_u, seed_t = range_spread(gains_u), range_spread(gains_t)
    bar_u = max(repeat_u, seed_u) if repeat_u is not None and seed_u is not None else None
    bar_t = max(repeat_t, seed_t) if repeat_t is not None and seed_t is not None else None
    gain_u, gain_t = median(gains_u), median(gains_t)
    wins = sum(p["wins_both_10_percent"] for p in pairs)
    enough = len(paired) >= 4
    noise_pass = (bar_u is not None and bar_t is not None
                  and gain_u > bar_u and gain_t > bar_t)
    passed = enough and repeat_valid and wins >= 4 and noise_pass
    if passed:
        verdict, reason = "supported", "At least four paired wins exceed both the practical and noise bars."
    elif not enough:
        verdict, reason = "inconclusive", "Fewer than four converged, same-problem pairs; no ratio is assigned to failed pairs."
    elif not repeat_valid:
        verdict, reason = "inconclusive", "Three valid same-setting seed-201 repeats are unavailable for one or both arms."
    else:
        verdict, reason = "not_supported", "The practical win count or conservative noise bar was not met."
    return {
        "task": task, "treatment": treatment, "control": control,
        "paired_converged": len(paired), "unpaired_or_failed": 5 - len(paired),
        "wins_both_10_percent": wins, "median_update_gain": gain_u, "median_time_gain": gain_t,
        "repeat_valid": repeat_valid, "repeat_update_relative_range": repeat_u,
        "repeat_time_relative_range": repeat_t, "paired_update_gain_range": seed_u,
        "paired_time_gain_range": seed_t, "update_noise_bar": bar_u, "time_noise_bar": bar_t,
        "noise_bar_passed": noise_pass, "gate_passed": passed,
        "verdict": verdict, "reason": reason, "pairs": pairs,
    }


def fmt(value, digits=4):
    return f"{value:.{digits}g}" if finite(value) else "—"


def pct(value):
    return f"{100 * value:.2f}%" if finite(value) else "—"


def escape_cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def write_svg(path, curves, time_axis=False):
    width, height = 1100, 640
    left, top, plot_w, plot_h = 82, 78, 730, 460
    all_points, series = [], {}
    for arm in ARMS:
        points = []
        for row in curves.get(arm, []):
            x = row["seconds"] if time_axis else row["step"]
            y = row["relative_loss"]
            if not finite(x) or not finite(y) or y < 0 or (time_axis and x <= 0):
                continue
            point = (math.log10(x) if time_axis else x, math.log10(max(y, 1e-16)))
            points.append(point)
            all_points.append(point)
        series[arm] = points
    if not all_points:
        return False
    xmin, xmax = min(p[0] for p in all_points), max(p[0] for p in all_points)
    ymin = min(-6, math.floor(min(p[1] for p in all_points)))
    ymax = max(0, math.ceil(max(p[1] for p in all_points)))
    if xmax <= xmin:
        xmax = xmin + 1
    if ymax <= ymin:
        ymax = ymin + 1
    def sx(x):
        return left + plot_w * (x - xmin) / (xmax - xmin)
    def sy(y):
        return top + plot_h * (ymax - y) / (ymax - ymin)
    title = "Nonlinear task, held seed 201: relative loss"
    axis = "Cumulative full-loop seconds (log scale)" if time_axis else "Parameter updates"
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial,sans-serif" fill="#172033">',
        f'<text x="{left}" y="30" font-size="21">{title}</text>',
        '<text x="82" y="53" font-size="12">Individual trajectories; no seed averaging. Failures and unfinished runs remain visible.</text>',
    ]
    for i in range(7):
        y = ymin + (ymax - ymin) * i / 6
        pos = sy(y)
        svg.extend([f'<line x1="{left}" y1="{pos:.2f}" x2="{left+plot_w}" y2="{pos:.2f}" stroke="#e2e8f0"/>',
                    f'<text x="{left-12}" y="{pos+4:.2f}" text-anchor="end" font-size="11">1e{y:.1f}</text>'])
    for i in range(6):
        x = xmin + (xmax - xmin) * i / 5
        pos = sx(x)
        label = f"{10**x:.3g}" if time_axis else f"{x:.0f}"
        svg.extend([f'<line x1="{pos:.2f}" y1="{top}" x2="{pos:.2f}" y2="{top+plot_h}" stroke="#f1f5f9"/>',
                    f'<text x="{pos:.2f}" y="{top+plot_h+23}" text-anchor="middle" font-size="11">{label}</text>'])
    if ymin <= -6 <= ymax:
        svg.append(f'<line x1="{left}" y1="{sy(-6):.2f}" x2="{left+plot_w}" y2="{sy(-6):.2f}" stroke="#94a3b8" stroke-dasharray="5 5"/>')
    for index, arm in enumerate(ARMS):
        points = series[arm]
        if not points:
            continue
        coords = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in points)
        color = COLORS[index]
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{coords}"/>')
        label_y = top + index * 27
        svg.extend([f'<line x1="843" y1="{label_y}" x2="865" y2="{label_y}" stroke="{color}" stroke-width="3"/>',
                    f'<text x="875" y="{label_y+4}" font-size="13">{html.escape(LABELS[arm])}</text>'])
    svg.extend([
        f'<text x="{left+plot_w/2}" y="588" text-anchor="middle" font-size="13">{axis}</text>',
        '<text x="82" y="616" font-size="12">Loss threshold: 1e-6. Convergence also requires normalized parameter error ≤ 1e-3.</text>',
        '</g></svg>',
    ])
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")
    return True


def markdown(report):
    lines = [
        "# Windows toy report", "",
        f"Prime-specific nonlinear gate: **{report['prime_specific_verdict']}**. "
        f"Lens-only nonlinear gate: **{report['lens_only_verdict']}**.", "",
        report["progression"], "",
        "The exact-Hessian quadratic is an apparatus check only. Its optimizer advantage "
        "does not establish a product or neural-network improvement.", "",
        "## Held results", "",
        "Updates and time-to-target medians include only converged runs satisfying both solution "
        "constraints. Failures and budget exhaustion are censored, not assigned a synthetic "
        "time-to-target. Final residual and parameter-error medians use all finite endpoints.", "",
        "| Task | Arm | Converged / 5 | Failed / missing | Median updates | Median ms | Final relative loss | Final parameter error |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["arm_summaries"]:
        lines.append(f"| {row['task']} | {LABELS[row['arm']]} | {row['converged']}/5 | "
                     f"{row['failed_or_censored']}/{row['missing']} | {fmt(row['median_updates_to_target'])} | "
                     f"{fmt(row['median_ms_to_target'])} | {fmt(row['median_final_relative_loss_all_finite'])} | "
                     f"{fmt(row['median_final_parameter_error_all_finite'])} |")
    lines.extend([
        "", "## Paired gates", "",
        "A gain is 1 − treatment/control, computed only when both runs converge on the same "
        "problem. At least four of the five pairs must improve both updates and full time by "
        "at least 10%; any failed or missing pair is nonwinning. A comparison with fewer than "
        "four usable pairs is inconclusive.", "",
        "For each axis, the repeat spread is (maximum − minimum)/median across the evaluation "
        "run and two repeats of seed 201; take the larger spread of the two arms. The paired-seed "
        "spread is maximum − minimum of the available paired gains. The median gain must "
        "strictly exceed the larger of these two spreads. Missing or failed repeats make "
        "the comparison inconclusive. This range-based noise bar is intentionally conservative.", "",
        "| Task | Comparison | Paired / 5 | ≥10% joint wins | Median update gain | Update noise bar | Median time gain | Time noise bar | Verdict |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for row in report["comparisons"]:
        lines.append(f"| {row['task']} | {LABELS[row['treatment']]} / {LABELS[row['control']]} | "
                     f"{row['paired_converged']}/5 | {row['wins_both_10_percent']}/5 | "
                     f"{pct(row['median_update_gain'])} | {pct(row['update_noise_bar'])} | "
                     f"{pct(row['median_time_gain'])} | {pct(row['time_noise_bar'])} | {row['verdict']} |")
    lines.extend(["", "## Timing and evaluations", "",
        "Component medians below include all completed runs, including failures. Median columns "
        "do not add to a median total. Unallocated time retains initialization, validation, "
        "diagnostics, bookkeeping, parameter updates, and other work outside the timed component "
        "buckets; no cost is subtracted from the full-loop comparison.", "",
        "| Task | Arm | Full loop ms | Loss/gradient ms | Consumer ms | Curvature ms | Pullback/modulation ms | Solve ms | Unallocated ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for row in report["arm_summaries"]:
        c = row["component_median_ms_all"]
        values = [row["median_total_ms_all"], c.get("loss_gradient_seconds"),
                  c.get("consumer_seconds"), c.get("curvature_seconds"),
                  c.get("pullback_modulation_seconds"), c.get("metric_solve_seconds"),
                  row["median_unallocated_ms_all"]]
        lines.append(f"| {row['task']} | {LABELS[row['arm']]} | " + " | ".join(fmt(v) for v in values) + " |")
    lines.extend(["", "Median evaluation/refresh/solve counts and count totals are in "
                  "report.json under arm_summaries; component times cover all actual work, "
                  "including scalar-control computation.", "", "## Curves", ""])
    if report["plots"]:
        for name in report["plots"]:
            lines.append(f"![Held nonlinear seed 201, {name}]({name})")
    else:
        lines.append("No valid seed-201 nonlinear curve data were available; no curve was invented.")
    lines.extend(["", "## Failures and interpretation", "",
        "A missing convergence comparison cannot establish either a speedup or a loss. "
        "A completed contrast that misses the bar is not supported at this configuration. "
        "Neither outcome refutes every possible structural metric or prime construction.", ""])
    if report["failures"]:
        lines.extend(["| Task | Arm | Seed | Status | Updates | Final relative loss | Final parameter error | Reason |",
                      "| --- | --- | ---: | --- | ---: | ---: | ---: | --- |"])
        for row in report["failures"]:
            lines.append(f"| {row['task']} | {LABELS[row['arm']]} | {row['seed']} | "
                         f"{escape_cell(row['status'])} | {fmt(row.get('updates'))} | "
                         f"{fmt(row.get('relative_loss'))} | {fmt(row.get('parameter_error'))} | "
                         f"{escape_cell(row.get('reason', ''))} |")
    else:
        lines.append("All expected held runs met the recorded solution constraints.")
    if report["warnings"]:
        lines.extend(["", "Input/accounting notes:", ""])
        lines.extend(f"- {escape_cell(w)}" for w in report["warnings"])
    lines.extend(["", "## Provenance", "",
        "This report reads the two saved summaries and the evaluation curves only. It does not "
        "retune settings, rerun an optimizer, or infer cross-platform replication. Summary and "
        "curve SHA-256 values are preserved in report.json. Source/protocol/environment and "
        "complete phase wall times remain in the original run artifacts and handoff.", "",
        "Primary context: [Adam](https://arxiv.org/abs/1412.6980), "
        "[Shampoo](https://arxiv.org/abs/1802.09568), [K-FAC](https://arxiv.org/abs/1503.05671), "
        "[SOAP](https://arxiv.org/abs/2409.11321). Their headline results are not matched "
        "comparators for these toys.", ""])
    return "\n".join(lines)


def analyze(evaluation_directory, repeat_directory, output_directory):
    evaluation_directory, repeat_directory = Path(evaluation_directory), Path(repeat_directory)
    evaluation_rows, evaluation = load_summary(evaluation_directory, "evaluation")
    repeat_rows, repeats = load_summary(repeat_directory, "repeat")
    warnings = []
    expected_evaluation, expected_repeat = len(TASKS) * len(ARMS) * 5, len(TASKS) * len(ARMS) * 2
    if len(evaluation_rows) != expected_evaluation:
        warnings.append(f"Evaluation has {len(evaluation_rows)}/{expected_evaluation} expected runs.")
    if len(repeat_rows) != expected_repeat:
        warnings.append(f"Repeat has {len(repeat_rows)}/{expected_repeat} expected runs.")
    arm_summaries = [row_summary(t, a, evaluation) for t in TASKS for a in ARMS]
    repeat_stats = {f"{t}/{a}": repeat_summary(t, a, evaluation, repeats) for t in TASKS for a in ARMS}
    comparisons = [compare(t, "prime", c, evaluation, repeat_stats) for t in TASKS for c in CONTROLS]
    lens_comparison = compare("nonlinear", "lens", "adam", evaluation, repeat_stats)
    comparisons.append(lens_comparison)
    primary = [r for r in comparisons if r["task"] == "nonlinear" and r["treatment"] == "prime"]
    if all(r["gate_passed"] for r in primary):
        prime_verdict = "supported"
    elif any(r["verdict"] == "not_supported" for r in primary):
        prime_verdict = "not_supported"
    else:
        prime_verdict = "inconclusive"
    failures = []
    for task in TASKS:
        for arm in ARMS:
            for seed in SEEDS:
                row = evaluation.get((task, arm, seed, 0))
                if row is None:
                    failures.append({"task": task, "arm": arm, "seed": seed, "status": "missing",
                                     "reason": "Expected evaluation row is absent."})
                elif not succeeded(row):
                    failures.append({k: row.get(k) for k in ("task", "arm", "seed", "status",
                                     "updates", "relative_loss", "parameter_error", "reason")})
                    if row.get("status") == "converged":
                        warnings.append(f"{task}/{arm}/seed {seed}: converged label contradicts usable endpoint constraints.")
    for row in arm_summaries:
        if finite(row["median_unallocated_ms_all"]) and row["median_unallocated_ms_all"] < -1e-6:
            warnings.append(f"{row['task']}/{row['arm']}: timed components exceed full loop time.")
    curves, plots = {}, []
    curve_path = evaluation_directory / "curves.csv.gz"
    repeat_path = repeat_directory / "summary.json"
    sources = {"evaluation_summary_sha256": digest(evaluation_directory / "summary.json"),
               "repeat_summary_sha256": digest(repeat_path) if repeat_path.is_file() else None}
    if curve_path.is_file():
        sources["evaluation_curves_sha256"] = digest(curve_path)
        valid_run_ids = {r.get("run_id") for r in evaluation_rows
                         if r["task"] == "nonlinear" and r["seed"] == 201}
        with gzip.open(curve_path, "rt", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if (row["task"] == "nonlinear" and int(row["seed"]) == 201
                        and int(row["repeat"]) == 0 and row["run_id"] in valid_run_ids):
                    curves.setdefault(row["arm"], []).append(
                        {key: float(row[key]) for key in ("step", "seconds", "relative_loss")})
        for values in curves.values():
            values.sort(key=lambda r: r["step"])
    else:
        warnings.append("Evaluation curves.csv.gz is absent; trajectory plots are unavailable.")
    if prime_verdict == "supported":
        progression = ("The Windows prime-specific criterion is met. Classifier progression remains stopped "
                       "pending independent Mac reproduction; miniature-LM progression also requires "
                       "subsequent robust classifier evidence.")
    else:
        progression = ("The Windows prime-specific advancement gate is not met. Classifier and miniature-LM "
                       "progression remains stopped. A Lens-only outcome is reported separately; "
                       "independent Mac replication is not established by this report.")
    report = {
        "schema_version": 1, "analysis": "preregistered_v1_conservative_range_gate",
        "input_sha256": sources, "expected_evaluation_runs": expected_evaluation,
        "evaluation_runs": len(evaluation_rows), "expected_repeat_runs": expected_repeat,
        "repeat_runs": len(repeat_rows), "arm_summaries": arm_summaries,
        "repeat_statistics": repeat_stats, "comparisons": comparisons, "failures": failures,
        "prime_specific_verdict": prime_verdict, "lens_only_verdict": lens_comparison["verdict"],
        "progression": progression, "cross_platform_verified": False,
        "noise_definition": {"repeat": "(max-min)/median across three seed-201 runs, maximum of either arm",
                             "paired_seeds": "max-min of converged paired fractional gains",
                             "bar": "maximum of repeat relative range and paired gain range, per axis",
                             "gate": ">=4/5 joint >=10% wins; median gain strictly greater than bar on each axis"},
        "warnings": warnings, "plots": plots,
    }
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    for name, time_axis in (("nonlinear-seed201-updates.svg", False),
                            ("nonlinear-seed201-time.svg", True)):
        if write_svg(output / name, curves, time_axis):
            plots.append(name)
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (output / "REPORT.md").write_text(markdown(report), encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--repeat", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    result = analyze(args.evaluation, args.repeat, args.out)
    print(json.dumps({"prime_specific_verdict": result["prime_specific_verdict"],
                      "lens_only_verdict": result["lens_only_verdict"],
                      "output": str(args.out)}, sort_keys=True))


if __name__ == "__main__":
    main()
