"""Analyze MNIST v3 summaries; never read or copy weights or datasets."""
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

ARMS = ("adam", "lens", "prime", "nonprime", "scrambled", "scalar")
SEEDS = (601, 602, 603, 604, 605)
HORIZON = None
MACRO_CORE_TIMERS = frozenset(("probe_seconds", "jacobian_seconds",
    "curvature_seconds", "factor_seconds", "modulation_seconds", "solve_seconds", "basis_seconds"))
MICRO_TIMERS = ("gemm_seconds", "eigh_seconds", "exp_seconds", "qr_seconds",
    "allocation_seconds", "assembly_seconds", "clock_seconds")
PRIMARY_CONTROLS = ("lens", "nonprime", "scrambled", "scalar")
LABELS = dict(adam="Adam", lens="Lens", prime="PrimeLens", nonprime="Nonprime",
              scrambled="Scrambled", scalar="Scalar")
COLORS = ("#64748b", "#2563eb", "#dc2626", "#7c3aed", "#db2777", "#0891b2")


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def median(values):
    values = [x for x in values if finite(x)]
    return statistics.median(values) if values else None


def spread(values):
    values = [x for x in values if finite(x)]
    return max(values) - min(values) if values else None


def relative_spread(values):
    mid = median(values)
    if mid == 0 and all(x == 0 for x in values):
        return 0.0
    return spread(values) / mid if mid is not None and mid > 0 else None


def at_least(value, boundary):
    # Inclusive probability/CE boundaries tolerate only binary arithmetic roundoff.
    tolerance = 8 * math.ulp(max(1.0, abs(value), abs(boundary)))
    return value >= boundary or math.isclose(value, boundary, rel_tol=0.0, abs_tol=tolerance)


def at_most(value, boundary):
    tolerance = 8 * math.ulp(max(1.0, abs(value), abs(boundary)))
    return value <= boundary or math.isclose(value, boundary, rel_tol=0.0, abs_tol=tolerance)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def complete(row):
    return row is not None and row.get("status") == "complete" and HORIZON is not None and row.get("updates") == HORIZON


def target_valid(row):
    return (complete(row) and row.get("target_reached") is True
            and finite(row.get("target_updates")) and 0 <= row["target_updates"] <= HORIZON
            and finite(row.get("target_seconds")) and row["target_seconds"] > 0)


def quality_valid(row):
    return (complete(row) and finite(row.get("final_test_accuracy"))
            and 0 <= row["final_test_accuracy"] <= 1
            and finite(row.get("final_test_ce")) and row["final_test_ce"] >= 0)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_summary(directory, repeat=False):
    path = Path(directory) / "summary.json"
    if repeat and not path.is_file():
        return [], {}
    rows = read_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected an array")
    index = {}
    for row in rows:
        arm, seed, rep = row.get("arm"), row.get("seed"), row.get("repeat", 0)
        allowed = seed == 601 and rep in (1, 2) if repeat else seed in SEEDS and rep == 0
        if arm not in ARMS or not allowed:
            raise ValueError(f"{path}: unexpected arm/seed/repeat")
        key = (arm, seed, rep)
        if key in index:
            raise ValueError(f"{path}: duplicate {key}")
        index[key] = row
    return rows, index


def aggregate(arm, evaluation):
    rows = [evaluation[(arm, s, 0)] for s in SEEDS if (arm, s, 0) in evaluation]
    finished = [r for r in rows if complete(r)]
    targets = [r for r in rows if target_valid(r)]
    metrics = ("final_train_ce", "final_train_accuracy", "final_dev_ce",
               "final_dev_accuracy", "final_test_ce", "final_test_accuracy")
    counters, times = {}, {}
    for group in ("counts", "core_cost", "timing"):
        keys = sorted({k for r in rows for k in r.get(group, {})})
        for key in keys:
            values = [r.get(group, {}).get(key) for r in rows]
            values = [v for v in values if finite(v)]
            if key.endswith("_seconds"):
                times[f"{group}.{key}"] = median(values)
            else:
                counters[f"{group}.{key}"] = {"median": median(values), "sum": sum(values)}
    unallocated = []
    for r in rows:
        total = r.get("total_seconds")
        buckets = [v for group in ("timing", "core_cost") for k, v in r.get(group, {}).items()
                   if k.endswith("_seconds") and finite(v)
                   and (group == "timing" or k in MACRO_CORE_TIMERS)]
        if finite(total):
            unallocated.append(total - sum(buckets))
    return {
        "arm": arm, "present": len(rows), "complete_at_horizon": len(finished),
        "failed_or_incomplete": len(rows) - len(finished), "missing": 5 - len(rows),
        "target_reached": len(targets), "target_censored_or_missing": 5 - len(targets),
        "median_target_updates": median([r["target_updates"] for r in targets]),
        "median_target_seconds": median([r["target_seconds"] for r in targets]),
        "fixed_endpoint_medians": {k: median([r.get(k) for r in finished]) for k in metrics},
        "fixed_endpoint_valid_counts": {k: sum(finite(r.get(k)) for r in finished) for k in metrics},
        "median_training_seconds_all": median([r.get("training_seconds") for r in rows]),
        "median_total_seconds_all": median([r.get("total_seconds") for r in rows]),
        "median_unallocated_seconds_all": median(unallocated),
        "component_seconds_median_all": times, "counts_all": counters,
        "peak_process_bytes_max": max((r["peak_process_bytes"] for r in rows
                                       if finite(r.get("peak_process_bytes"))), default=None),
    }


def repeat_stats(arm, evaluation, repeated):
    rows = [evaluation.get((arm, 601, 0)), repeated.get((arm, 601, 1)),
            repeated.get((arm, 601, 2))]
    available = [r for r in rows if r is not None]
    same_lr = len(available) == 3 and len({r.get("lr") for r in available}) == 1
    valid = len(available) == 3 and same_lr and all(target_valid(r) for r in available)
    return {
        "present": len(available), "same_learning_rate": same_lr, "valid": valid,
        "target_updates": [r.get("target_updates") if r else None for r in rows],
        "target_seconds": [r.get("target_seconds") if r else None for r in rows],
        "update_relative_range": relative_spread([r["target_updates"] for r in available]) if valid else None,
        "time_relative_range": relative_spread([r["target_seconds"] for r in available]) if valid else None,
        "final_test_accuracy_range": spread([r.get("final_test_accuracy") for r in available]),
        "final_test_ce_range": spread([r.get("final_test_ce") for r in available]),
    }


def compare(treatment, control, evaluation, repetitions):
    speed_pairs, quality_pairs = [], []
    for seed in SEEDS:
        a, b = evaluation.get((treatment, seed, 0)), evaluation.get((control, seed, 0))
        pair = {
            "seed": seed, "treatment_status": a.get("status") if a else "missing",
            "control_status": b.get("status") if b else "missing",
            "paired": False, "update_gain": None, "time_gain": None, "joint_win": False,
        }
        if target_valid(a) and target_valid(b) and b["target_updates"] > 0:
            pair.update(paired=True, update_gain=1-a["target_updates"]/b["target_updates"],
                        time_gain=1-a["target_seconds"]/b["target_seconds"],
                        joint_win=(a["target_updates"] <= .9*b["target_updates"]
                                   and a["target_seconds"] <= .9*b["target_seconds"]))
        speed_pairs.append(pair)
        quality = {"seed": seed, "paired": False, "accuracy_difference": None,
                   "ce_ratio": None, "within_one_point": False}
        if quality_valid(a) and quality_valid(b):
            ratio = a["final_test_ce"]/b["final_test_ce"] if b["final_test_ce"] > 0 else (
                1.0 if a["final_test_ce"] == 0 else None)
            difference = a["final_test_accuracy"]-b["final_test_accuracy"]
            quality.update(paired=ratio is not None, accuracy_difference=difference,
                           ce_ratio=ratio,
                           within_one_point=at_least(difference, -.01))
        quality_pairs.append(quality)
    paired = [p for p in speed_pairs if p["paired"]]
    gu, gt = [p["update_gain"] for p in paired], [p["time_gain"] for p in paired]
    ra, rb = repetitions[treatment], repetitions[control]
    repeat_valid = ra["valid"] and rb["valid"]
    ru = max(ra["update_relative_range"], rb["update_relative_range"]) if repeat_valid else None
    rt = max(ra["time_relative_range"], rb["time_relative_range"]) if repeat_valid else None
    su, st = spread(gu), spread(gt)
    bu = max(ru, su) if ru is not None and su is not None else None
    bt = max(rt, st) if rt is not None and st is not None else None
    mu, mt = median(gu), median(gt)
    wins = sum(p["joint_win"] for p in speed_pairs)
    noise_pass = bu is not None and bt is not None and mu > bu and mt > bt
    speed_pass = len(paired) >= 4 and wins >= 4 and repeat_valid and noise_pass
    qpaired = [p for p in quality_pairs if p["paired"]]
    qcomplete = len(qpaired) == 5
    qmean = statistics.fmean(p["accuracy_difference"] for p in qpaired) if qpaired else None
    qce = median([p["ce_ratio"] for p in qpaired])
    qwins = sum(p["within_one_point"] for p in qpaired)
    quality_pass = (qcomplete and qwins >= 4 and at_least(qmean, -.005)
                    and at_most(qce, 1.02))
    support_complete = len(paired) >= 4 and repeat_valid and qcomplete
    if not support_complete:
        verdict, reason = "inconclusive", "Insufficient target pairs, three-run repeat support, or all-five fixed endpoint support."
    elif speed_pass and quality_pass:
        verdict, reason = "supported", "Both the target-speed and fixed-endpoint quality gates passed."
    else:
        verdict, reason = "not_supported", "Target-speed, conservative noise, or fixed-endpoint quality gate failed."
    return {
        "treatment": treatment, "control": control, "verdict": verdict, "reason": reason,
        "gate_passed": speed_pass and quality_pass and support_complete,
        "speed": {"paired_targets": len(paired), "censored_or_unpaired": 5-len(paired),
                  "joint_10_percent_wins": wins, "median_update_gain": mu, "median_time_gain": mt,
                  "repeat_valid": repeat_valid, "repeat_update_relative_range": ru,
                  "repeat_time_relative_range": rt, "paired_update_gain_range": su,
                  "paired_time_gain_range": st, "update_noise_bar": bu, "time_noise_bar": bt,
                  "noise_passed": noise_pass, "passed": speed_pass, "pairs": speed_pairs},
        "quality": {"paired_fixed_endpoints": len(qpaired), "within_one_point": qwins,
                    "mean_accuracy_difference": qmean, "median_ce_ratio": qce,
                    "passed": quality_pass, "pairs": quality_pairs},
    }


def number(x):
    return f"{x:.5g}" if finite(x) else "—"


def percent(x):
    return f"{100*x:.2f}%" if finite(x) else "—"


def cell(x):
    return str(x).replace("|", "/").replace("\n", " ").replace("\r", " ")


def draw_svg(path, curves, timed):
    points = {}
    for arm in ARMS:
        points[arm] = [(math.log10(r["seconds"]) if timed else r["step"], math.log10(r["dev_ce"]))
                       for r in curves.get(arm, [])
                       if finite(r["dev_ce"]) and r["dev_ce"] > 0 and finite(r["seconds"])
                       and (not timed or r["seconds"] > 0)]
    all_points = [p for series in points.values() for p in series]
    if not all_points:
        return False
    lo_x, hi_x = min(x for x, y in all_points), max(x for x, y in all_points)
    lo_y = min(math.floor(min(y for x, y in all_points)), -1)
    hi_y = max(math.ceil(max(y for x, y in all_points)), 1)
    if hi_x <= lo_x:
        hi_x = lo_x+1
    sx = lambda x: 80+700*(x-lo_x)/(hi_x-lo_x)
    sy = lambda y: 70+420*(hi_y-y)/(hi_y-lo_y)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="590" viewBox="0 0 1080 590">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Arial,sans-serif" fill="#172033">',
           '<text x="80" y="30" font-size="21">MNIST held seed 601: development cross-entropy</text>',
           f'<text x="80" y="52" font-size="12">Individual curves; all six arms. Fixed horizon {HORIZON} updates; failed runs may end earlier.</text>']
    for i in range(6):
        y = lo_y+(hi_y-lo_y)*i/5
        x = lo_x+(hi_x-lo_x)*i/5
        svg.extend([
            f'<line x1="80" y1="{sy(y):.2f}" x2="780" y2="{sy(y):.2f}" stroke="#e2e8f0"/>',
            f'<text x="68" y="{sy(y)+4:.2f}" text-anchor="end" font-size="11">{10**y:.3g}</text>',
            f'<text x="{sx(x):.2f}" y="514" text-anchor="middle" font-size="11">{10**x if timed else x:.3g}</text>'])
    target_y = sy(math.log10(.35))
    svg.append(f'<line x1="80" y1="{target_y:.2f}" x2="780" y2="{target_y:.2f}" stroke="#94a3b8" stroke-dasharray="5 5"/>')
    for i, arm in enumerate(ARMS):
        if not points[arm]:
            continue
        coordinates = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in points[arm])
        svg.extend([f'<polyline fill="none" stroke="{COLORS[i]}" stroke-width="2" points="{coordinates}"/>',
                    f'<line x1="815" y1="{85+i*28}" x2="838" y2="{85+i*28}" stroke="{COLORS[i]}" stroke-width="3"/>',
                    f'<text x="848" y="{89+i*28}" font-size="13">{html.escape(LABELS[arm])}</text>'])
    xlabel = "Cumulative training/metric/dev seconds (log scale)" if timed else "Parameter updates"
    svg.extend([f'<text x="430" y="548" text-anchor="middle" font-size="13">{xlabel}</text>',
                '<text x="80" y="575" font-size="12">CE uses a log scale. Target also requires development accuracy &gt;= 90%; dashed line: CE = 0.35.</text>',
                '</g></svg>'])
    path.write_text("\n".join(svg)+"\n", encoding="utf-8")
    return True


def markdown(report):
    lines = ["# MNIST v3 report", "",
             f"Lens/Adam: **{report['lens_vs_adam_verdict']}**. Prime-specific controls: "
             f"**{report['prime_specific_verdict']}**. Prime/Adam: **{report['prime_vs_adam_verdict']}**.", "",
             "These are results for the declared 6,370-parameter 784-to-8-to-10 tanh MLP on official MNIST: "
             "54,000 training examples, 6,000 development examples, and the official 10,000-example test set. "
             "The 54,000/6,000 split is drawn from the official 60,000-example training set. "
             "Comparisons are matched within this experiment, not claims of matching published benchmark settings. "
             "A classifier win does not authorize a miniature LM; LM and paid/cloud progression remain stopped.", "",
             "## Fixed endpoints and target times", "",
             "Target medians use only complete runs that reached the development target. "
             "Misses, failures, and missing runs have no assigned time-to-target. "
             f"Endpoint medians use complete runs at {report['horizon']} updates, even if they never reached the target. "
             "The test set is read after training and does not select updates or settings.", "",
             "| Arm | Complete / 5 | Target / 5 | Target updates | Target seconds | Test accuracy | Test CE | Dev CE | Train CE | Peak process MiB |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in report["arms"]:
        e = r["fixed_endpoint_medians"]
        peak = r["peak_process_bytes_max"]
        lines.append(f"| {LABELS[r['arm']]} | {r['complete_at_horizon']}/5 | {r['target_reached']}/5 | "
                     f"{number(r['median_target_updates'])} | {number(r['median_target_seconds'])} | "
                     f"{percent(e['final_test_accuracy'])} | {number(e['final_test_ce'])} | "
                     f"{number(e['final_dev_ce'])} | {number(e['final_train_ce'])} | "
                     f"{number(peak/2**20 if finite(peak) else None)} |")
    lines.extend(["", "## Paired speed and quality gates", "",
        "At least four of five paired targets must improve both updates and measured target time "
        "by at least 10%. Failed/missing pairs are nonwinning and have no speedup ratio. "
        "For each axis the noise bar is max(repeat relative range, paired-gain range). "
        "Repeat relative range is (max-min)/median over all three seed-601 runs, taking the larger "
        "value of either arm; paired-gain range is max-min over usable paired gains. Median gains "
        "must strictly exceed both bars.", "",
        "Quality uses all five completed fixed endpoints, whether or not the target was reached: "
        "accuracy must be within one percentage point of control on at least four seeds, "
        "mean accuracy difference must be at least -0.5 percentage points, and median test-CE "
        "ratio must be at most 1.02. Inclusive quality boundaries allow eight floating-point ULPs "
        "of arithmetic roundoff; the strict noise bar is unchanged. Missing endpoint or repeat support is inconclusive.", "",
        "| Comparison | Target pairs | Joint ≥10% wins | Update gain / bar | Time gain / bar | Quality seeds within 1 pp | Mean accuracy Δ pp | CE ratio | Verdict |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
    for r in report["comparisons"]:
        s, q = r["speed"], r["quality"]
        lines.append(f"| {LABELS[r['treatment']]} / {LABELS[r['control']]} | {s['paired_targets']}/5 | "
                     f"{s['joint_10_percent_wins']}/5 | {percent(s['median_update_gain'])} / {percent(s['update_noise_bar'])} | "
                     f"{percent(s['median_time_gain'])} / {percent(s['time_noise_bar'])} | {q['within_one_point']}/5 | "
                     f"{number(100*q['mean_accuracy_difference'] if finite(q['mean_accuracy_difference']) else None)} | "
                     f"{number(q['median_ce_ratio'])} | {r['verdict']} |")
    lines.extend(["", "Prime-specific support requires all four contrasts against Lens, Nonprime, "
                  "Scrambled, and Scalar. Prime/Adam alone does not establish prime specificity.", "",
                  "## Tuning limits", ""])
    selection = report["selection"]
    if selection is None:
        lines.append("No selection file was supplied; grid-boundary status was not assessed by this report.")
    else:
        lines.append("Locked learning rates: " + ", ".join(f"{LABELS[a]}={number(selection['settings'].get(a))}" for a in ARMS) + ".")
        lines.append("Common tested grid: " + ", ".join(number(x) for x in selection["grid"]) + ".")
        boundaries = selection["boundary_arms"]
        lines.append("Remaining boundary choices: " + (", ".join(LABELS.get(a, a) for a in boundaries) if boundaries else "none recorded") + ".")
    lines.append("All verdicts are limited to this model, split, tuning budget, and horizon. A remaining "
                 "grid boundary is a limitation; no setting is called a global optimum.")
    lines.extend(["", "## Work and overhead", "",
        "Medians below include all present runs, including failures. Counts show actual reported "
        "work, not an inferred replacement. Full run time includes post-training held reads; target "
        "time includes all preceding model/optimizer initialization, training, metrics, and validation. "
        "Component medians need not add to median total time. Nested kernel microtimers are reported "
        "separately and are not subtracted again from full run time.", "",
        "| Arm | Training s | Full run s | Gradient s | Probe/Jacobian s | Curvature s | Factor s | Modulation s | Solve s | Unallocated s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for r in report["arms"]:
        t = r["component_seconds_median_all"]
        probe = [t.get("core_cost.probe_seconds"), t.get("core_cost.jacobian_seconds")]
        probe_sum = sum(probe) if all(finite(x) for x in probe) else None
        vals = [r["median_training_seconds_all"], r["median_total_seconds_all"],
                t.get("timing.gradient_seconds"), probe_sum, t.get("core_cost.curvature_seconds"),
                t.get("core_cost.factor_seconds"), t.get("core_cost.modulation_seconds"),
                t.get("core_cost.solve_seconds"), r["median_unallocated_seconds_all"]]
        lines.append(f"| {LABELS[r['arm']]} | "+" | ".join(number(x) for x in vals)+" |")
    lines.extend(["", "| Arm | Gradient examples | Probe examples | Probe forwards | Jacobian evaluations | Curvature refreshes | Factorizations | Metric solves |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for r in report["arms"]:
        c = r["counts_all"]
        keys = ("counts.gradient_examples", "core_cost.probe_examples", "core_cost.probe_forward_passes",
                "core_cost.jacobian_evaluations", "counts.curvature_refreshes",
                "core_cost.factorizations", "core_cost.metric_solves")
        lines.append(f"| {LABELS[r['arm']]} | "+" | ".join(number(c.get(k, {}).get("median")) for k in keys)+" |")
    lines.extend(["", "Counter sums, validation/test examples, fallbacks, floor/clip counts, and all timing "
        "buckets are preserved in report.json. Process peak memory may include the process high-water "
        "mark from earlier arms; it is not isolated incremental memory per model. Complete phase wall "
        "times, when available, are in report.json and include shared setup and serialization.", "",
        "## Curves", ""])
    if report["plots"]:
        lines.extend(f"![Seed 601 development curve]({name})" for name in report["plots"])
    else:
        lines.append("No valid curve artifact was available; no trajectory was invented.")
    lines.extend(["", "## Failures and censored targets", ""])
    if report["failures_or_target_misses"]:
        lines.extend(["| Arm | Seed | Status | Updates | Target reached | Final test accuracy | Final test CE | Reason |",
                      "| --- | ---: | --- | ---: | --- | ---: | ---: | --- |"])
        for r in report["failures_or_target_misses"]:
            lines.append(f"| {LABELS[r['arm']]} | {r['seed']} | {cell(r.get('status'))} | "
                         f"{number(r.get('updates'))} | {r.get('target_reached', False)} | "
                         f"{percent(r.get('final_test_accuracy'))} | {number(r.get('final_test_ce'))} | {cell(r.get('reason', ''))} |")
    else:
        lines.append("All expected held runs completed and reached the development target.")
    lines.extend(["", "A supported gate is scoped evidence. A completed contrast missing the bar is "
        "not supported; missing paired/repeat evidence is inconclusive. Neither is a universal "
        "statement about every curvature or prime construction.", "", "## Provenance and local artifacts", "",
        "Input hashes, source/protocol identifiers, and local manifest references are in report.json. "
        "The analyzer never opens, copies, or publishes weight files or dataset arrays. "
        "Final/target weights remain in each local run directory; the report contains relative "
        "references only. Independent Mac replication is not asserted here.", ""])
    if report["warnings"]:
        lines.extend(["Input/accounting notes:", ""])
        lines.extend("- "+cell(w) for w in report["warnings"])
    lines.extend(extra_sections(report))
    return "\n".join(lines)+"\n"


def analyze(evaluation_dir, repeat_dir, output_dir, selection_path=None, profile_path=None):
    global HORIZON
    evaluation_dir, repeat_dir = Path(evaluation_dir), Path(repeat_dir)
    HORIZON = read_horizon(evaluation_dir, repeat_dir, selection_path)
    rows, evaluation = load_summary(evaluation_dir)
    repeat_rows, repeated = load_summary(repeat_dir, repeat=True)
    warnings = []
    if len(rows) != 30:
        warnings.append(f"Evaluation contains {len(rows)}/30 expected runs.")
    if len(repeat_rows) != 12:
        warnings.append(f"Repeat contains {len(repeat_rows)}/12 expected runs.")
    arms = [aggregate(a, evaluation) for a in ARMS]
    repetitions = {a: repeat_stats(a, evaluation, repeated) for a in ARMS}
    comparisons = [compare("lens", "adam", evaluation, repetitions)]
    comparisons += [compare("prime", c, evaluation, repetitions) for c in (*PRIMARY_CONTROLS, "adam")]
    primary = [r for r in comparisons if r["treatment"] == "prime" and r["control"] in PRIMARY_CONTROLS]
    prime_verdict = ("supported" if all(r["gate_passed"] for r in primary) else
                     "not_supported" if any(r["verdict"] == "not_supported" for r in primary) else "inconclusive")
    sources, provenance, phase_completion = {}, {}, {}
    for phase, directory in (("evaluation", evaluation_dir), ("repeat", repeat_dir)):
        for name in ("summary.json", "environment.json", "completion.json", "model.json"):
            path = directory/name
            if path.is_file():
                sources[f"{phase}/{name}"] = digest(path)
                if name == "environment.json":
                    environment = read_json(path)
                    provenance[phase] = {k: environment.get(k) for k in
                        ("phase", "source_sha", "protocol_sha256", "implementation_sha256",
                         "split_sha256", "selection_sha256", "python", "platform", "packages",
                         "scalar_addendum_sha256", "config_sha256", "updates", "parameter_count")}
                elif name == "completion.json":
                    completion = read_json(path)
                    phase_completion[phase] = {k: completion.get(k) for k in
                        ("complete", "completed_runs", "expected_runs", "phase_wall_seconds", "max_process_bytes")}
    mismatches = []
    if "evaluation" in provenance and "repeat" in provenance:
        for key in ("source_sha", "protocol_sha256", "implementation_sha256", "split_sha256", "selection_sha256",
                    "scalar_addendum_sha256", "config_sha256", "updates", "parameter_count"):
            if provenance["evaluation"].get(key) != provenance["repeat"].get(key):
                mismatches.append(key)
    if mismatches:
        warnings.append("Evaluation/repeat provenance mismatch: "+", ".join(mismatches)+". Gates are inconclusive.")
        prime_verdict = "inconclusive"
        for comparison in comparisons:
            comparison.update(gate_passed=False, verdict="inconclusive",
                              reason="Evaluation/repeat provenance mismatch.")
    selection = None
    if selection_path is not None:
        selected = read_json(selection_path)
        sources["selection.json"] = digest(selection_path)
        selection = {k: selected.get(k, {} if k == "settings" else []) for k in
                     ("settings", "grid", "boundary_arms")}
        locked_hashes = [v.get("selection_sha256") for v in provenance.values()
                         if v.get("selection_sha256")]
        if any(h != sources["selection.json"] for h in locked_hashes):
            raise ValueError("Supplied selection does not match the evaluation/repeat selection hash")
    curves = {}
    curve_path = evaluation_dir/"curves.csv.gz"
    if curve_path.is_file():
        sources["evaluation/curves.csv.gz"] = digest(curve_path)
        run_ids = {r.get("run_id") for r in rows if r["seed"] == 601}
        with gzip.open(curve_path, "rt", encoding="utf-8", newline="") as stream:
            for r in csv.DictReader(stream):
                if int(r["seed"]) == 601 and int(r["repeat"]) == 0 and r["run_id"] in run_ids:
                    curves.setdefault(r["arm"], []).append({k: float(r[k]) for k in ("step", "seconds", "dev_ce")})
        for series in curves.values():
            series.sort(key=lambda p: p["step"])
    else:
        warnings.append("Evaluation curves.csv.gz is unavailable.")
    failures = []
    for arm in ARMS:
        for seed in SEEDS:
            row = evaluation.get((arm, seed, 0))
            if row is None:
                failures.append(dict(arm=arm, seed=seed, status="missing", reason="Expected held row absent."))
            elif not target_valid(row):
                failures.append({k: row.get(k) for k in
                    ("arm", "seed", "status", "updates", "target_reached", "final_test_accuracy", "final_test_ce", "reason")})
    for a in arms:
        if a["arm"] != "adam":
            missing = [k for k in ("core_cost.factorizations", "core_cost.metric_solves",
                                   "core_cost.probe_forward_passes", "core_cost.jacobian_evaluations")
                       if k not in a["counts_all"]]
            if missing and a["present"]:
                warnings.append(a["arm"]+": counters absent: "+", ".join(missing))
        value = a["median_unallocated_seconds_all"]
        if finite(value) and value < -1e-6:
            warnings.append(a["arm"]+": component timers exceed total time; inspect accounting.")
    weight_references = [{"phase": phase, "run_id": r.get("run_id"), "relative_path": r.get("weights")}
                         for phase, group in (("evaluation", rows), ("repeat", repeat_rows))
                         for r in group if r.get("weights")]
    report = {
        "schema_version": 1, "stage": "mnist_v3", "horizon": HORIZON, "arms": arms,
        "model": {"input_features": 784, "hidden": 8, "classes": 10, "parameters": 6370},
        "dataset": {"name": "official MNIST", "train": 54000, "dev": 6000, "test": 10000},
        "comparisons": comparisons, "repeat_statistics": repetitions,
        "lens_vs_adam_verdict": comparisons[0]["verdict"],
        "prime_specific_verdict": prime_verdict,
        "prime_vs_adam_verdict": comparisons[-1]["verdict"],
        "input_sha256": sources, "provenance": provenance, "phase_completion": phase_completion,
        "selection": selection, "failures_or_target_misses": failures, "warnings": warnings,
        "local_weight_references": weight_references,
        "local_weight_manifest_references": ["evaluation/manifest.json", "repeat/manifest.json"],
        "weights_or_dataset_copied": False, "independent_mac_replication_verified": False,
        "miniature_lm_progression": "stopped", "paid_or_cloud_progression": "stopped",
        "plots": [],
        "gate_definition": {"target": "dev accuracy >=.90 and CE <=.35; first recorded crossing",
            "speed": ">=4/5 paired joint >=10% wins; median gains strictly exceed per-axis max repeat/seed range",
            "repeat_range": "(max-min)/median across 3 seed601 target runs, larger of either arm",
            "seed_range": "max-min of available paired fractional gains",
            "quality": "all5 complete endpoints; >=4/5 accuracy differences >=-.01; mean >=-.005; median CE ratio <=1.02",
            "inclusive_quality_roundoff": "8 ULP at scale max(1, abs(value), abs(boundary)); strict noise comparisons unchanged"},
    }
    report["scalar_sensitivity"] = scalar_summary(rows, repeat_rows)
    warnings.extend(report["scalar_sensitivity"]["warnings"])
    report["raw_runs"] = raw_runs(rows, repeat_rows)
    report["profile"] = load_profile(profile_path, sources)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    for filename, timed in (("seed601-dev-ce-updates.svg", False), ("seed601-dev-ce-time.svg", True)):
        if draw_svg(output/filename, curves, timed):
            report["plots"].append(filename)
    (output/"report.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
    (output/"REPORT.md").write_text(markdown(report), encoding="utf-8")
    return report



def read_horizon(evaluation_dir, repeat_dir, selection_path=None):
    """Resolve the locked horizon from model/environment metadata, never run success."""
    values = []
    for directory in (Path(evaluation_dir), Path(repeat_dir)):
        for filename, key in (("model.json", "steps"), ("environment.json", "updates")):
            path = directory / filename
            if not path.is_file():
                continue
            data = read_json(path)
            value = data.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{path}: missing/invalid locked horizon {key}")
            values.append(value)
            count = data.get("parameters" if filename == "model.json" else "parameter_count")
            if count != 6370:
                raise ValueError(f"{path}: expected 6370 model parameters")
    if not values:
        raise ValueError("Locked horizon requires model.json or environment.json metadata")
    if selection_path is not None:
        selected = read_json(selection_path)
        if "steps" in selected:
            value = selected["steps"]
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError("Selection contains invalid locked horizon")
            values.append(value)
    if len(set(values)) != 1:
        raise ValueError("Evaluation/repeat/selection locked horizons disagree")
    return values[0]


def raw_runs(rows, repeat_rows):
    """Preserve safe per-run scalar tables, never load weight or dataset paths."""
    fields = ("run_id", "arm", "seed", "repeat", "lr", "status", "reason", "updates",
              "target_reached", "target_updates", "target_seconds", "training_seconds",
              "total_seconds", "final_train_ce", "final_train_accuracy", "final_dev_ce",
              "final_dev_accuracy", "final_test_ce", "final_test_accuracy", "peak_process_bytes",
              "counts", "core_cost", "timing")
    return [{"phase": phase, **{k: r.get(k) for k in fields}} for phase, group in
            (("evaluation", rows), ("repeat", repeat_rows)) for r in group]


def value_range(values):
    items = list(values)
    valid = [v for v in items if finite(v)]
    positive = [v for v in valid if v > 0]
    return {"count": len(valid), "missing_or_nonfinite": len(items)-len(valid),
            "min": min(valid, default=None), "max": max(valid, default=None),
            "min_positive": min(positive, default=None)}


def scalar_summary(rows, repeat_rows):
    """Summarize every retained scalar step, including failed/partial runs.

    Numerator/denominator are the raw global dot products, without a new floor.
    Explicit stationary zero-gradient records legitimately contain null products.
    Missing records and inconsistencies remain visible rather than being imputed.
    """
    runs, all_records, warnings = [], [], []
    fields = ("scalar_numerator", "scalar_denominator", "scalar_multiplier", "gradient_norm")
    floor_keys = ("pullback_floor_hits", "norm_floor_hits", "zero_pullbacks")
    for phase, group in (("evaluation", rows), ("repeat", repeat_rows)):
        for row in group:
            if row.get("arm") != "scalar":
                continue
            trace = row.get("scalar_trace", [])
            if not isinstance(trace, list) or any(not isinstance(x, dict) for x in trace):
                raise ValueError("Scalar trace must be an array of step records")
            all_records.extend(trace)
            steps = [x.get("step") for x in trace]
            valid_steps = [x for x in steps if isinstance(x, int) and not isinstance(x, bool)]
            update_count = row.get("updates")
            expected = update_count if isinstance(update_count, int) and update_count >= 0 else None
            unique = set(valid_steps)
            missing = sorted(set(range(expected))-unique) if expected is not None else []
            duplicate = len(valid_steps)-len(unique)
            invalid_steps = len(steps)-len(valid_steps)
            pending = [x for x in valid_steps if expected is not None and x == expected
                       and row.get("status") != "complete"]
            outside = [x for x in valid_steps if x < 0 or
                       (expected is not None and x >= expected and x not in pending)]
            zero_records = [x for x in trace if x.get("scalar_zero_gradient") is True]
            nonzero_records = [x for x in trace if x.get("scalar_zero_gradient") is not True]
            invalid_products = 0
            ratio_errors = []
            for record in nonzero_records:
                num, den, multiplier = (record.get(k) for k in fields[:3])
                if not all(finite(v) for v in (num, den, multiplier)) or num <= 0 or den <= 0:
                    invalid_products += 1
                    continue
                ratio = num/den
                if not finite(ratio):
                    invalid_products += 1
                else:
                    ratio_errors.append(abs(multiplier-ratio))
            zero_inconsistencies = sum(
                x.get("gradient_norm") != 0 or x.get("scalar_numerator") is not None
                or x.get("scalar_denominator") is not None for x in zero_records)
            floors = {k: sum(x[k] for x in trace if finite(x.get(k))) for k in floor_keys}
            summary = {"phase": phase, "run_id": row.get("run_id"), "seed": row.get("seed"),
                       "repeat": row.get("repeat", 0), "status": row.get("status"),
                       "records": len(trace), "expected_completed_updates": expected,
                       "missing_completed_steps": missing, "duplicate_steps": duplicate,
                       "invalid_step_count": invalid_steps, "steps_outside_completed_updates": outside,
                       "attempted_step_not_completed": pending, "step_indexing": "zero-based pre-update",
                       "ranges": {k: value_range(x.get(k) for x in trace) for k in fields},
                       "zero_gradient_records": len(zero_records),
                       "zero_rule_inconsistencies": zero_inconsistencies,
                       "invalid_nonzero_products_or_ratio": invalid_products,
                       "max_absolute_ratio_reconstruction_error": max(ratio_errors, default=None),
                       "floor_and_zero_pullback_sums": floors,
                       "missing_floor_fields": {k: sum(not finite(x.get(k)) for x in trace) for k in floor_keys}}
            runs.append(summary)
            if missing or duplicate or invalid_steps or outside or invalid_products or zero_inconsistencies:
                warnings.append(f"Scalar {phase} seed {row.get('seed')} repeat {row.get('repeat', 0)}: "
                                "incomplete/inconsistent step diagnostics; inspect scalar_sensitivity.")
            if not trace and expected:
                warnings.append(f"Scalar {phase} seed {row.get('seed')}: no retained scalar step records.")
    return {"records": len(all_records), "runs": runs,
            "ranges": {k: value_range(x.get(k) for x in all_records) for k in fields},
            "floor_and_zero_pullback_sums": {k: sum(x[k] for x in all_records if finite(x.get(k)))
                                             for k in floor_keys},
            "zero_gradient_records": sum(r["zero_gradient_records"] for r in runs),
            "warnings": warnings,
            "interpretation": "All retained scalar steps; raw products and global ratio, no artificial scalar floor. "
                              "Stationary zero-gradient products are null. Small positive products alone do not prove drift."}


def load_profile(profile_path, sources):
    if profile_path is None:
        return None
    path = Path(profile_path)
    if path.is_dir():
        path = path / "profile.json"
    if path.name != "profile.json":
        raise ValueError("--profile must name a profile directory or profile.json")
    data = read_json(path)
    if not isinstance(data, dict) or data.get("synthetic_only") is not True:
        raise ValueError("Expected a synthetic-only profiling artifact")
    if data.get("dataset_accessed") is not False or data.get("official_test_accessed") is not False:
        raise ValueError("Profile must explicitly record no dataset/test access")
    sources["profile/profile.json"] = digest(path)
    return data


def range_text(value):
    return number(value.get("min"))+" .. "+number(value.get("max"))


def extra_sections(report):
    lines = ["", "## Raw per-run results", "",
             "Each present held and repeat run is retained. Censored targets have no fabricated time. "
             "Per-run counters and all macro/micro timers are preserved in report.json.", "",
             "| Phase | Arm | Seed | Repeat | LR | Status | Updates | Target updates | Target s | Full s | Test accuracy | Test CE |",
             "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in report["raw_runs"]:
        reached = target_valid(row)
        vals = [number(row.get("seed")), number(row.get("repeat")), number(row.get("lr")),
                cell(row.get("status")), number(row.get("updates")),
                number(row.get("target_updates")) if reached else "censored",
                number(row.get("target_seconds")) if reached else "censored",
                number(row.get("total_seconds")), percent(row.get("final_test_accuracy")),
                number(row.get("final_test_ce"))]
        lines.append(f"| {row['phase']} | {LABELS[row['arm']]} | "+" | ".join(vals)+" |")
    lines.extend(["", "## Nested kernel timing", "",
                  "These medians are nested within the macro timings, so they must not be summed with them. "
                  "Basis time is an additional macro bucket; GEMM/eigh/exp/QR/allocation/assembly/clock are micro buckets.", "",
                  "| Arm | Basis s | GEMM s | Eigh s | Exp s | QR s | Allocation s | Assembly s | Clock s |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for arm in report["arms"]:
        times = arm["component_seconds_median_all"]
        values = [times.get("core_cost."+k) for k in ("basis_seconds", *MICRO_TIMERS)]
        lines.append(f"| {LABELS[arm['arm']]} | "+" | ".join(number(v) for v in values)+" |")
    scalar = report["scalar_sensitivity"]
    lines.extend(["", "## Scalar sensitivity across every retained update", "",
                  scalar["interpretation"], "",
                  f"Retained step records: {scalar['records']}. Explicit zero-gradient rules: {scalar['zero_gradient_records']}.", "",
                  "| Phase | Seed | Repeat | Records / completed updates | Numerator range | Denominator range | Multiplier range | Pullback / norm floors | Zero pullbacks | Zero gradients |",
                  "| --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: |"])
    for row in scalar["runs"]:
        floors, ranges = row["floor_and_zero_pullback_sums"], row["ranges"]
        lines.append(f"| {row['phase']} | {row['seed']} | {row['repeat']} | "
                     f"{row['records']} / {number(row['expected_completed_updates'])} | "
                     f"{range_text(ranges['scalar_numerator'])} | {range_text(ranges['scalar_denominator'])} | "
                     f"{range_text(ranges['scalar_multiplier'])} | {number(floors['pullback_floor_hits'])} / "
                     f"{number(floors['norm_floor_hits'])} | {number(floors['zero_pullbacks'])} | {row['zero_gradient_records']} |")
    lines.extend(["", "Gradient ranges, positive product minima, missing/duplicate steps, zero-rule consistency, "
                  "and ratio reconstruction errors are in report.json. These diagnostics do not change any metric, "
                  "normalization, gradient, or decision gate. Failed runs retain their available records."])
    profile = report["profile"]
    lines.extend(["", "## Optional synthetic cost profile", ""])
    if profile is None:
        lines.append("No synthetic profile was supplied.")
    else:
        lines.extend([f"Status: **{cell(profile.get('status'))}**. Wall time: {number(profile.get('phase_wall_seconds'))} s. "
                      f"Peak process MiB: {number(profile.get('peak_process_bytes')/2**20 if finite(profile.get('peak_process_bytes')) else None)}.", "",
                      "Synthetic profiling measures implementation cost, not MNIST accuracy. Macro and microtimers overlap. "
                      "Python profiler self-time can contain native calls, so it does not establish a Python/native percentage. "
                      "The one-block dense comparison measures representations, not a trained optimizer baseline.", "",
                      "| Kernel | Shape | Raw sample seconds | Median seconds | Min seconds | Max seconds |",
                      "| --- | --- | --- | ---: | ---: | ---: |"])
        for item in profile.get("kernel_microbenchmarks", []):
            samples = item.get("samples_seconds", item.get("samples", []))
            lines.append(f"| {cell(item.get('name'))} | {cell(item.get('shape'))} | "
                         f"{cell(samples)} | {number(item.get('median_seconds'))} | "
                         f"{number(item.get('min_seconds'))} | {number(item.get('max_seconds'))} |")
        if profile.get("reason"):
            lines.append("Profile reason: "+cell(profile["reason"])+".")
        lines.append("The complete safe scalar profile and its input hash are retained in report.json.")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--repeat", required=True, type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--profile", type=Path, help="Optional synthetic profile directory or profile.json")
    args = parser.parse_args(argv)
    report = analyze(args.evaluation, args.repeat, args.out, args.selection, args.profile)
    print(json.dumps({k: report[k] for k in
        ("lens_vs_adam_verdict", "prime_specific_verdict", "prime_vs_adam_verdict")}, sort_keys=True))


if __name__ == "__main__":
    main()
