# Windows toy report

Prime-specific nonlinear gate: **not_supported**. Lens-only nonlinear gate: **supported**.

The Windows prime-specific advancement gate is not met. Classifier and miniature-LM progression remains stopped. A Lens-only outcome is reported separately; independent Mac replication is not established by this report.

The exact-Hessian quadratic is an apparatus check only. Its optimizer advantage does not establish a product or neural-network improvement.

## Held results

Updates and time-to-target medians include only converged runs satisfying both solution constraints. Failures and budget exhaustion are censored, not assigned a synthetic time-to-target. Final residual and parameter-error medians use all finite endpoints.

| Task | Arm | Converged / 5 | Failed / missing | Median updates | Median ms | Final relative loss | Final parameter error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| quadratic | Adam | 0/5 | 5/0 | — | — | 5.415e-06 | 0.03253 |
| quadratic | GD | 0/5 | 5/0 | — | — | 8.363e-05 | 0.1712 |
| quadratic | Lens | 5/5 | 0/0 | 2 | 0.4533 | 1.926e-09 | 0.0001925 |
| quadratic | PrimeLens | 5/5 | 0/0 | 3 | 1.963 | 5.627e-08 | 0.0002845 |
| quadratic | Nonprime | 5/5 | 0/0 | 3 | 2.107 | 5.751e-08 | 0.0003017 |
| quadratic | Scrambled | 5/5 | 0/0 | 3 | 1.826 | 7.818e-08 | 0.0002817 |
| quadratic | Monotone | 5/5 | 0/0 | 3 | 1.757 | 3.376e-07 | 0.0004659 |
| quadratic | Scalar control | 5/5 | 0/0 | 3 | 1.754 | 6.573e-09 | 0.0001886 |
| quadratic | PrimeLens (B=I) | 0/5 | 5/0 | — | — | 8.305e-05 | 0.1712 |
| nonlinear | Adam | 5/5 | 0/0 | 177 | 8.019 | 2.317e-07 | 0.000973 |
| nonlinear | GD | 0/5 | 5/0 | — | — | 0.003425 | 0.1466 |
| nonlinear | Lens | 5/5 | 0/0 | 6 | 1.095 | 8.427e-09 | 4.034e-05 |
| nonlinear | PrimeLens | 5/5 | 0/0 | 6 | 3.5 | 5.563e-08 | 0.0001519 |
| nonlinear | Nonprime | 5/5 | 0/0 | 6 | 3.348 | 3.289e-08 | 0.0001568 |
| nonlinear | Scrambled | 5/5 | 0/0 | 6 | 3.3 | 2.206e-07 | 0.0003807 |
| nonlinear | Monotone | 5/5 | 0/0 | 6 | 3.252 | 1.818e-08 | 0.0001462 |
| nonlinear | Scalar control | 5/5 | 0/0 | 6 | 3.363 | 9.388e-09 | 0.0001238 |
| nonlinear | PrimeLens (B=I) | 0/5 | 5/0 | — | — | 0.003398 | 0.1477 |

## Paired gates

A gain is 1 − treatment/control, computed only when both runs converge on the same problem. At least four of the five pairs must improve both updates and full time by at least 10%; any failed or missing pair is nonwinning. A comparison with fewer than four usable pairs is inconclusive.

For each axis, the repeat spread is (maximum − minimum)/median across the evaluation run and two repeats of seed 201; take the larger spread of the two arms. The paired-seed spread is maximum − minimum of the available paired gains. The median gain must strictly exceed the larger of these two spreads. Missing or failed repeats make the comparison inconclusive. This range-based noise bar is intentionally conservative.

| Task | Comparison | Paired / 5 | ≥10% joint wins | Median update gain | Update noise bar | Median time gain | Time noise bar | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| quadratic | PrimeLens / Lens | 5/5 | 0/5 | -50.00% | 100.00% | -314.49% | 213.23% | not_supported |
| quadratic | PrimeLens / Nonprime | 5/5 | 0/5 | 0.00% | 0.00% | 1.83% | 21.58% | not_supported |
| quadratic | PrimeLens / Scrambled | 5/5 | 0/5 | 0.00% | 33.33% | -4.51% | 23.04% | not_supported |
| quadratic | PrimeLens / Monotone | 5/5 | 1/5 | -33.33% | 75.00% | -17.89% | 61.47% | not_supported |
| quadratic | PrimeLens / Scalar control | 5/5 | 0/5 | -33.33% | 50.00% | -14.32% | 30.30% | not_supported |
| quadratic | PrimeLens / Adam | 0/5 | 0/5 | — | — | — | — | inconclusive |
| nonlinear | PrimeLens / Lens | 5/5 | 0/5 | 0.00% | 33.33% | -220.79% | 41.34% | not_supported |
| nonlinear | PrimeLens / Nonprime | 5/5 | 0/5 | 0.00% | 0.00% | 0.86% | 6.32% | not_supported |
| nonlinear | PrimeLens / Scrambled | 5/5 | 0/5 | 0.00% | 14.29% | -2.06% | 10.16% | not_supported |
| nonlinear | PrimeLens / Monotone | 5/5 | 2/5 | 0.00% | 41.67% | -6.72% | 44.33% | not_supported |
| nonlinear | PrimeLens / Scalar control | 5/5 | 0/5 | -14.29% | 33.33% | -6.16% | 18.67% | not_supported |
| nonlinear | PrimeLens / Adam | 5/5 | 5/5 | 97.64% | 2.95% | 67.63% | 31.06% | supported |
| nonlinear | Lens / Adam | 5/5 | 5/5 | 97.64% | 2.26% | 89.61% | 8.80% | supported |

## Timing and evaluations

Component medians below include all completed runs, including failures. Median columns do not add to a median total. Unallocated time retains initialization, validation, diagnostics, bookkeeping, parameter updates, and other work outside the timed component buckets; no cost is subtracted from the full-loop comparison.

| Task | Arm | Full loop ms | Loss/gradient ms | Consumer ms | Curvature ms | Pullback/modulation ms | Solve ms | Unallocated ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| quadratic | Adam | 25.78 | 4.838 | 0 | 0 | 0 | 8.281 | 12.6 |
| quadratic | GD | 18.2 | 4.775 | 0 | 0 | 0 | 0 | 13.38 |
| quadratic | Lens | 0.4533 | 0.026 | 0 | 0.0481 | 0 | 0.2593 | 0.1042 |
| quadratic | PrimeLens | 1.963 | 0.0348 | 0.0105 | 0.0546 | 0.6866 | 0.4714 | 0.6758 |
| quadratic | Nonprime | 2.107 | 0.0418 | 0.0104 | 0.0673 | 0.6993 | 0.5373 | 0.7235 |
| quadratic | Scrambled | 1.826 | 0.0352 | 0.0088 | 0.0663 | 0.5718 | 0.4507 | 0.671 |
| quadratic | Monotone | 1.757 | 0.0336 | 0.0081 | 0.0505 | 0.5101 | 0.4496 | 0.6685 |
| quadratic | Scalar control | 1.754 | 0.0339 | 0.0081 | 0.05 | 0.54 | 0.4948 | 0.5981 |
| quadratic | PrimeLens (B=I) | 332.6 | 5.827 | 2.055 | 0 | 137.1 | 113.1 | 74.2 |
| nonlinear | Adam | 8.019 | 3.058 | 0 | 0 | 0 | 1.91 | 3.052 |
| nonlinear | GD | 27.33 | 13.21 | 0 | 0 | 0 | 0 | 14.12 |
| nonlinear | Lens | 1.095 | 0.1583 | 0 | 0.1119 | 0 | 0.6296 | 0.1952 |
| nonlinear | PrimeLens | 3.5 | 0.1742 | 0.0531 | 0.1141 | 1.153 | 0.9524 | 1.017 |
| nonlinear | Nonprime | 3.348 | 0.1719 | 0.0531 | 0.1191 | 1.128 | 0.8763 | 0.9802 |
| nonlinear | Scrambled | 3.3 | 0.1685 | 0.0521 | 0.1143 | 1.148 | 0.857 | 0.9605 |
| nonlinear | Monotone | 3.252 | 0.1842 | 0.0532 | 0.1342 | 1.057 | 0.8738 | 0.9588 |
| nonlinear | Scalar control | 3.363 | 0.1699 | 0.0517 | 0.1152 | 1.132 | 0.9595 | 0.9173 |
| nonlinear | PrimeLens (B=I) | 358 | 18.92 | 6.919 | 0 | 145.6 | 112.3 | 74.58 |

Median evaluation/refresh/solve counts and count totals are in report.json under arm_summaries; component times cover all actual work, including scalar-control computation.

## Curves

![Held nonlinear seed 201, nonlinear-seed201-updates.svg](nonlinear-seed201-updates.svg)
![Held nonlinear seed 201, nonlinear-seed201-time.svg](nonlinear-seed201-time.svg)

## Failures and interpretation

A missing convergence comparison cannot establish either a speedup or a loss. A completed contrast that misses the bar is not supported at this configuration. Neither outcome refutes every possible structural metric or prime construction.

| Task | Arm | Seed | Status | Updates | Final relative loss | Final parameter error | Reason |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| quadratic | Adam | 201 | budget_exhausted | 800 | 5.415e-06 | 0.06066 |  |
| quadratic | Adam | 202 | budget_exhausted | 800 | 2.529e-06 | 0.03253 |  |
| quadratic | Adam | 203 | budget_exhausted | 800 | 0.0001308 | 0.04801 |  |
| quadratic | Adam | 204 | budget_exhausted | 800 | 8.46e-06 | 0.02202 |  |
| quadratic | Adam | 205 | budget_exhausted | 800 | 2.087e-07 | 0.007288 |  |
| quadratic | GD | 201 | budget_exhausted | 800 | 4.389e-05 | 0.1712 |  |
| quadratic | GD | 202 | budget_exhausted | 800 | 2.916e-05 | 0.09883 |  |
| quadratic | GD | 203 | budget_exhausted | 800 | 0.0163 | 0.2989 |  |
| quadratic | GD | 204 | budget_exhausted | 800 | 0.005514 | 0.2283 |  |
| quadratic | GD | 205 | budget_exhausted | 800 | 8.363e-05 | 0.05992 |  |
| quadratic | PrimeLens (B=I) | 201 | budget_exhausted | 800 | 4.388e-05 | 0.1712 |  |
| quadratic | PrimeLens (B=I) | 202 | budget_exhausted | 800 | 2.912e-05 | 0.09876 |  |
| quadratic | PrimeLens (B=I) | 203 | budget_exhausted | 800 | 0.01623 | 0.2985 |  |
| quadratic | PrimeLens (B=I) | 204 | budget_exhausted | 800 | 0.005491 | 0.2279 |  |
| quadratic | PrimeLens (B=I) | 205 | budget_exhausted | 800 | 8.305e-05 | 0.05972 |  |
| nonlinear | GD | 201 | budget_exhausted | 800 | 0.0002928 | 0.1466 |  |
| nonlinear | GD | 202 | budget_exhausted | 800 | 0.0005004 | 0.1095 |  |
| nonlinear | GD | 203 | budget_exhausted | 800 | 0.2074 | 0.457 |  |
| nonlinear | GD | 204 | budget_exhausted | 800 | 0.08375 | 0.3312 |  |
| nonlinear | GD | 205 | budget_exhausted | 800 | 0.003425 | 0.11 |  |
| nonlinear | PrimeLens (B=I) | 201 | budget_exhausted | 800 | 0.0002966 | 0.1477 |  |
| nonlinear | PrimeLens (B=I) | 202 | budget_exhausted | 800 | 0.0004971 | 0.1095 |  |
| nonlinear | PrimeLens (B=I) | 203 | budget_exhausted | 800 | 0.2074 | 0.457 |  |
| nonlinear | PrimeLens (B=I) | 204 | budget_exhausted | 800 | 0.08367 | 0.331 |  |
| nonlinear | PrimeLens (B=I) | 205 | budget_exhausted | 800 | 0.003398 | 0.1099 |  |

## Provenance

This report reads the two saved summaries and the evaluation curves only. It does not retune settings, rerun an optimizer, or infer cross-platform replication. Summary and curve SHA-256 values are preserved in report.json. Source/protocol/environment and complete phase wall times remain in the original run artifacts and handoff.

Primary context: [Adam](https://arxiv.org/abs/1412.6980), [Shampoo](https://arxiv.org/abs/1802.09568), [K-FAC](https://arxiv.org/abs/1503.05671), [SOAP](https://arxiv.org/abs/2409.11321). Their headline results are not matched comparators for these toys.
