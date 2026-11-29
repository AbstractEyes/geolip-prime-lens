# MNIST v3 report

Lens/Adam: **inconclusive**. Prime-specific controls: **inconclusive**. Prime/Adam: **inconclusive**.

These are results for the declared 6,370-parameter 784-to-8-to-10 tanh MLP on official MNIST: 54,000 training examples, 6,000 development examples, and the official 10,000-example test set. The 54,000/6,000 split is drawn from the official 60,000-example training set. Comparisons are matched within this experiment, not claims of matching published benchmark settings. A classifier win does not authorize a miniature LM; LM and paid/cloud progression remain stopped.

## Fixed endpoints and target times

Target medians use only complete runs that reached the development target. Misses, failures, and missing runs have no assigned time-to-target. Endpoint medians use complete runs at 1000 updates, even if they never reached the target. The test set is read after training and does not select updates or settings.

| Arm | Complete / 5 | Target / 5 | Target updates | Target seconds | Test accuracy | Test CE | Dev CE | Train CE | Peak process MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adam | 5/5 | 5/5 | 450 | 1.4479 | 91.06% | 0.32029 | 0.34583 | 0.27973 | 194.61 |
| Lens | 5/5 | 0/5 | â€” | â€” | 89.81% | 0.34653 | 0.3723 | 0.31167 | 193.66 |
| PrimeLens | 5/5 | 0/5 | â€” | â€” | 89.81% | 0.34648 | 0.37232 | 0.31162 | 194.61 |
| Nonprime | 5/5 | 0/5 | â€” | â€” | 89.81% | 0.34647 | 0.37231 | 0.31161 | 192.48 |
| Scrambled | 5/5 | 0/5 | â€” | â€” | 89.81% | 0.34649 | 0.37233 | 0.31161 | 195.94 |
| Scalar | 5/5 | 0/5 | â€” | â€” | 89.81% | 0.34653 | 0.3723 | 0.31167 | 194.61 |

## Paired speed and quality gates

At least four of five paired targets must improve both updates and measured target time by at least 10%. Failed/missing pairs are nonwinning and have no speedup ratio. For each axis the noise bar is max(repeat relative range, paired-gain range). Repeat relative range is (max-min)/median over all three seed-601 runs, taking the larger value of either arm; paired-gain range is max-min over usable paired gains. Median gains must strictly exceed both bars.

Quality uses all five completed fixed endpoints, whether or not the target was reached: accuracy must be within one percentage point of control on at least four seeds, mean accuracy difference must be at least -0.5 percentage points, and median test-CE ratio must be at most 1.02. Inclusive quality boundaries allow eight floating-point ULPs of arithmetic roundoff; the strict noise bar is unchanged. Missing endpoint or repeat support is inconclusive.

| Comparison | Target pairs | Joint â‰¥10% wins | Update gain / bar | Time gain / bar | Quality seeds within 1 pp | Mean accuracy Î” pp | CE ratio | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Lens / Adam | 0/5 | 0/5 | â€” / â€” | â€” / â€” | 2/5 | -1.092 | 1.0973 | inconclusive |
| PrimeLens / Lens | 0/5 | 0/5 | â€” / â€” | â€” / â€” | 5/5 | -0.002 | 0.99998 | inconclusive |
| PrimeLens / Nonprime | 0/5 | 0/5 | â€” / â€” | â€” / â€” | 5/5 | 0 | 1 | inconclusive |
| PrimeLens / Scrambled | 0/5 | 0/5 | â€” / â€” | â€” / â€” | 5/5 | 0.004 | 1 | inconclusive |
| PrimeLens / Scalar | 0/5 | 0/5 | â€” / â€” | â€” / â€” | 5/5 | -0.002 | 0.99999 | inconclusive |
| PrimeLens / Adam | 0/5 | 0/5 | â€” / â€” | â€” / â€” | 2/5 | -1.094 | 1.0972 | inconclusive |

Prime-specific support requires all four contrasts against Lens, Nonprime, Scrambled, and Scalar. Prime/Adam alone does not establish prime specificity.

## Tuning limits

Locked learning rates: Adam=0.01, Lens=0.01, PrimeLens=0.01, Nonprime=0.01, Scrambled=0.01, Scalar=0.01.
Common tested grid: 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03.
Remaining boundary choices: none recorded.
All verdicts are limited to this model, split, tuning budget, and horizon. A remaining grid boundary is a limitation; no setting is called a global optimum.

## Work and overhead

Medians below include all present runs, including failures. Counts show actual reported work, not an inferred replacement. Full run time includes post-training held reads; target time includes all preceding model/optimizer initialization, training, metrics, and validation. Component medians need not add to median total time. Nested kernel microtimers are reported separately and are not subtracted again from full run time.

| Arm | Training s | Full run s | Gradient s | Probe/Jacobian s | Curvature s | Factor s | Modulation s | Solve s | Unallocated s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adam | 3.3007 | 3.8196 | 1.7882 | â€” | â€” | â€” | â€” | â€” | 0.04818 |
| Lens | 4.8643 | 5.3265 | 1.7323 | 0.076312 | 0.18588 | 0.54323 | 0 | 0.43677 | 0.51403 |
| PrimeLens | 11.416 | 11.833 | 1.9166 | 0.78402 | 0.20731 | 2.7402 | 2.9256 | 0.64222 | 0.81159 |
| Nonprime | 11.509 | 11.876 | 1.8932 | 0.79013 | 0.20757 | 2.7385 | 2.9797 | 0.6453 | 0.81852 |
| Scrambled | 12.047 | 12.511 | 1.973 | 0.82798 | 0.21289 | 2.8511 | 3.1377 | 0.67838 | 0.85586 |
| Scalar | 11.684 | 12.114 | 1.8754 | 0.79762 | 0.20616 | 2.7522 | 2.9568 | 0.85474 | 0.821 |

| Arm | Gradient examples | Probe examples | Probe forwards | Jacobian evaluations | Curvature refreshes | Factorizations | Metric solves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adam | 2.5594e+05 | â€” | â€” | â€” | 0 | â€” | â€” |
| Lens | 2.5594e+05 | 6400 | 200 | 6400 | 200 | 1000 | 5000 |
| PrimeLens | 2.5594e+05 | 38400 | 1200 | 38400 | 200 | 6000 | 5000 |
| Nonprime | 2.5594e+05 | 38400 | 1200 | 38400 | 200 | 6000 | 5000 |
| Scrambled | 2.5594e+05 | 38400 | 1200 | 38400 | 200 | 6000 | 5000 |
| Scalar | 2.5594e+05 | 38400 | 1200 | 38400 | 200 | 6000 | 10000 |

Counter sums, validation/test examples, fallbacks, floor/clip counts, and all timing buckets are preserved in report.json. Process peak memory may include the process high-water mark from earlier arms; it is not isolated incremental memory per model. Complete phase wall times, when available, are in report.json and include shared setup and serialization.

## Curves

![Seed 601 development curve](seed601-dev-ce-updates.svg)
![Seed 601 development curve](seed601-dev-ce-time.svg)

## Failures and censored targets

| Arm | Seed | Status | Updates | Target reached | Final test accuracy | Final test CE | Reason |
| --- | ---: | --- | ---: | --- | ---: | ---: | --- |
| Lens | 601 | complete | 1000 | False | 89.71% | 0.34635 |  |
| Lens | 602 | complete | 1000 | False | 89.91% | 0.3551 |  |
| Lens | 603 | complete | 1000 | False | 89.81% | 0.34653 |  |
| Lens | 604 | complete | 1000 | False | 90.63% | 0.33338 |  |
| Lens | 605 | complete | 1000 | False | 89.55% | 0.36191 |  |
| PrimeLens | 601 | complete | 1000 | False | 89.72% | 0.34639 |  |
| PrimeLens | 602 | complete | 1000 | False | 89.90% | 0.35517 |  |
| PrimeLens | 603 | complete | 1000 | False | 89.81% | 0.34648 |  |
| PrimeLens | 604 | complete | 1000 | False | 90.63% | 0.33336 |  |
| PrimeLens | 605 | complete | 1000 | False | 89.54% | 0.36191 |  |
| Nonprime | 601 | complete | 1000 | False | 89.72% | 0.34637 |  |
| Nonprime | 602 | complete | 1000 | False | 89.90% | 0.35516 |  |
| Nonprime | 603 | complete | 1000 | False | 89.81% | 0.34647 |  |
| Nonprime | 604 | complete | 1000 | False | 90.63% | 0.33335 |  |
| Nonprime | 605 | complete | 1000 | False | 89.54% | 0.36192 |  |
| Scrambled | 601 | complete | 1000 | False | 89.71% | 0.34635 |  |
| Scrambled | 602 | complete | 1000 | False | 89.90% | 0.35516 |  |
| Scrambled | 603 | complete | 1000 | False | 89.81% | 0.34649 |  |
| Scrambled | 604 | complete | 1000 | False | 90.63% | 0.33336 |  |
| Scrambled | 605 | complete | 1000 | False | 89.53% | 0.36189 |  |
| Scalar | 601 | complete | 1000 | False | 89.71% | 0.34635 |  |
| Scalar | 602 | complete | 1000 | False | 89.91% | 0.3551 |  |
| Scalar | 603 | complete | 1000 | False | 89.81% | 0.34653 |  |
| Scalar | 604 | complete | 1000 | False | 90.63% | 0.33338 |  |
| Scalar | 605 | complete | 1000 | False | 89.55% | 0.36191 |  |

A supported gate is scoped evidence. A completed contrast missing the bar is not supported; missing paired/repeat evidence is inconclusive. Neither is a universal statement about every curvature or prime construction.

## Provenance and local artifacts

Input hashes, source/protocol identifiers, and local manifest references are in report.json. The analyzer never opens, copies, or publishes weight files or dataset arrays. Final/target weights remain in each local run directory; the report contains relative references only. Independent Mac replication is not asserted here.


## Raw per-run results

Each present held and repeat run is retained. Censored targets have no fabricated time. Per-run counters and all macro/micro timers are preserved in report.json.

| Phase | Arm | Seed | Repeat | LR | Status | Updates | Target updates | Target s | Full s | Test accuracy | Test CE |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| evaluation | Scrambled | 601 | 0 | 0.01 | complete | 1000 | censored | censored | 12.742 | 89.71% | 0.34635 |
| evaluation | Scalar | 604 | 0 | 0.01 | complete | 1000 | censored | censored | 12.129 | 90.63% | 0.33338 |
| evaluation | Scrambled | 602 | 0 | 0.01 | complete | 1000 | censored | censored | 11.992 | 89.90% | 0.35516 |
| evaluation | Nonprime | 603 | 0 | 0.01 | complete | 1000 | censored | censored | 12.011 | 89.81% | 0.34647 |
| evaluation | Lens | 602 | 0 | 0.01 | complete | 1000 | censored | censored | 5.4655 | 89.91% | 0.3551 |
| evaluation | Adam | 605 | 0 | 0.01 | complete | 1000 | 925 | 3.0907 | 3.888 | 91.06% | 0.32029 |
| evaluation | Scrambled | 603 | 0 | 0.01 | complete | 1000 | censored | censored | 13.136 | 89.81% | 0.34649 |
| evaluation | Nonprime | 604 | 0 | 0.01 | complete | 1000 | censored | censored | 12.14 | 90.63% | 0.33335 |
| evaluation | Lens | 605 | 0 | 0.01 | complete | 1000 | censored | censored | 5.7351 | 89.55% | 0.36191 |
| evaluation | Nonprime | 605 | 0 | 0.01 | complete | 1000 | censored | censored | 11.876 | 89.54% | 0.36192 |
| evaluation | Lens | 604 | 0 | 0.01 | complete | 1000 | censored | censored | 5.2081 | 90.63% | 0.33338 |
| evaluation | Scalar | 605 | 0 | 0.01 | complete | 1000 | censored | censored | 11.861 | 89.55% | 0.36191 |
| evaluation | PrimeLens | 602 | 0 | 0.01 | complete | 1000 | censored | censored | 11.582 | 89.90% | 0.35517 |
| evaluation | Lens | 601 | 0 | 0.01 | complete | 1000 | censored | censored | 5.0592 | 89.71% | 0.34635 |
| evaluation | PrimeLens | 604 | 0 | 0.01 | complete | 1000 | censored | censored | 11.457 | 90.63% | 0.33336 |
| evaluation | PrimeLens | 601 | 0 | 0.01 | complete | 1000 | censored | censored | 11.993 | 89.72% | 0.34639 |
| evaluation | Nonprime | 602 | 0 | 0.01 | complete | 1000 | censored | censored | 11.402 | 89.90% | 0.35516 |
| evaluation | Scrambled | 605 | 0 | 0.01 | complete | 1000 | censored | censored | 11.48 | 89.53% | 0.36189 |
| evaluation | Scalar | 601 | 0 | 0.01 | complete | 1000 | censored | censored | 11.775 | 89.71% | 0.34635 |
| evaluation | Adam | 602 | 0 | 0.01 | complete | 1000 | 575 | 1.8584 | 3.6737 | 90.81% | 0.33136 |
| evaluation | Adam | 603 | 0 | 0.01 | complete | 1000 | 450 | 1.4313 | 3.7263 | 91.13% | 0.305 |
| evaluation | Nonprime | 601 | 0 | 0.01 | complete | 1000 | censored | censored | 11.633 | 89.72% | 0.34637 |
| evaluation | PrimeLens | 603 | 0 | 0.01 | complete | 1000 | censored | censored | 11.833 | 89.81% | 0.34648 |
| evaluation | Lens | 603 | 0 | 0.01 | complete | 1000 | censored | censored | 5.3265 | 89.81% | 0.34653 |
| evaluation | Scalar | 603 | 0 | 0.01 | complete | 1000 | censored | censored | 12.114 | 89.81% | 0.34653 |
| evaluation | Scalar | 602 | 0 | 0.01 | complete | 1000 | censored | censored | 12.14 | 89.91% | 0.3551 |
| evaluation | Adam | 601 | 0 | 0.01 | complete | 1000 | 425 | 1.4479 | 3.8196 | 90.91% | 0.33165 |
| evaluation | Adam | 604 | 0 | 0.01 | complete | 1000 | 375 | 1.2933 | 3.8204 | 91.16% | 0.30383 |
| evaluation | PrimeLens | 605 | 0 | 0.01 | complete | 1000 | censored | censored | 12.249 | 89.54% | 0.36191 |
| evaluation | Scrambled | 604 | 0 | 0.01 | complete | 1000 | censored | censored | 12.511 | 90.63% | 0.33336 |
| repeat | Scrambled | 601 | 2 | 0.01 | complete | 1000 | censored | censored | 12.646 | 89.71% | 0.34635 |
| repeat | Adam | 601 | 1 | 0.01 | complete | 1000 | 425 | 1.5964 | 4.3488 | 90.91% | 0.33165 |
| repeat | Adam | 601 | 2 | 0.01 | complete | 1000 | 425 | 1.6332 | 4.2562 | 90.91% | 0.33165 |
| repeat | PrimeLens | 601 | 1 | 0.01 | complete | 1000 | censored | censored | 13.367 | 89.72% | 0.34639 |
| repeat | Lens | 601 | 1 | 0.01 | complete | 1000 | censored | censored | 6.1827 | 89.71% | 0.34635 |
| repeat | Nonprime | 601 | 1 | 0.01 | complete | 1000 | censored | censored | 12.031 | 89.72% | 0.34637 |
| repeat | Nonprime | 601 | 2 | 0.01 | complete | 1000 | censored | censored | 11.912 | 89.72% | 0.34637 |
| repeat | Scrambled | 601 | 1 | 0.01 | complete | 1000 | censored | censored | 11.149 | 89.71% | 0.34635 |
| repeat | PrimeLens | 601 | 2 | 0.01 | complete | 1000 | censored | censored | 11.586 | 89.72% | 0.34639 |
| repeat | Scalar | 601 | 2 | 0.01 | complete | 1000 | censored | censored | 11.834 | 89.71% | 0.34635 |
| repeat | Lens | 601 | 2 | 0.01 | complete | 1000 | censored | censored | 5.4007 | 89.71% | 0.34635 |
| repeat | Scalar | 601 | 1 | 0.01 | complete | 1000 | censored | censored | 12.084 | 89.71% | 0.34635 |

## Nested kernel timing

These medians are nested within the macro timings, so they must not be summed with them. Basis time is an additional macro bucket; GEMM/eigh/exp/QR/allocation/assembly/clock are micro buckets.

| Arm | Basis s | GEMM s | Eigh s | Exp s | QR s | Allocation s | Assembly s | Clock s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adam | â€” | â€” | â€” | â€” | â€” | â€” | â€” | â€” |
| Lens | 0.0006897 | 0.35742 | 0.4132 | 0 | 0.0004871 | 0.011304 | 0.18969 | 0 |
| PrimeLens | 0.0006716 | 0.90734 | 2.527 | 0.075031 | 0.0004383 | 0.078264 | 1.6566 | 1.4805 |
| Nonprime | 0.0007991 | 0.90922 | 2.5276 | 0.074234 | 0.0005304 | 0.080112 | 1.6754 | 1.507 |
| Scrambled | 0.0007919 | 0.94663 | 2.6266 | 0.078663 | 0.0004933 | 0.08489 | 1.7322 | 1.629 |
| Scalar | 0.0007876 | 1.0159 | 2.5409 | 0.076447 | 0.0005494 | 0.080478 | 1.6719 | 1.4965 |

## Scalar sensitivity across every retained update

All retained scalar steps; raw products and global ratio, no artificial scalar floor. Stationary zero-gradient products are null. Small positive products alone do not prove drift.

Retained step records: 7000. Explicit zero-gradient rules: 0.

| Phase | Seed | Repeat | Records / completed updates | Numerator range | Denominator range | Multiplier range | Pullback / norm floors | Zero pullbacks | Zero gradients |
| --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: |
| evaluation | 604 | 0 | 1000 / 1000 | 3.8878 .. 288.78 | 3.889 .. 288.73 | 0.99943 .. 1.0006 | 0 / 0 | 0 | 0 |
| evaluation | 605 | 0 | 1000 / 1000 | 3.9956 .. 274.8 | 3.9968 .. 274.83 | 0.99939 .. 1.0006 | 0 / 0 | 0 | 0 |
| evaluation | 601 | 0 | 1000 / 1000 | 3.621 .. 362.52 | 3.62 .. 362.55 | 0.99917 .. 1.0008 | 0 / 0 | 0 | 0 |
| evaluation | 603 | 0 | 1000 / 1000 | 4.3615 .. 359.21 | 4.3623 .. 359.19 | 0.99915 .. 1.0009 | 0 / 0 | 0 | 0 |
| evaluation | 602 | 0 | 1000 / 1000 | 3.7614 .. 273.74 | 3.7603 .. 273.73 | 0.99932 .. 1.0006 | 0 / 0 | 0 | 0 |
| repeat | 601 | 2 | 1000 / 1000 | 3.621 .. 362.52 | 3.62 .. 362.55 | 0.99917 .. 1.0008 | 0 / 0 | 0 | 0 |
| repeat | 601 | 1 | 1000 / 1000 | 3.621 .. 362.52 | 3.62 .. 362.55 | 0.99917 .. 1.0008 | 0 / 0 | 0 | 0 |

Gradient ranges, positive product minima, missing/duplicate steps, zero-rule consistency, and ratio reconstruction errors are in report.json. These diagnostics do not change any metric, normalization, gradient, or decision gate. Failed runs retain their available records.

## Optional synthetic cost profile

Status: **complete**. Wall time: 28.4 s. Peak process MiB: 333.6.

Synthetic profiling measures implementation cost, not MNIST accuracy. Macro and microtimers overlap. Python profiler self-time can contain native calls, so it does not establish a Python/native percentage. The one-block dense comparison measures representations, not a trained optimizer baseline.

| Kernel | Shape | Raw sample seconds | Median seconds | Min seconds | Max seconds |
| --- | --- | --- | ---: | ---: | ---: |
| gemm | [[256, 784], [784, 8]] | [0.0002389656256127637, 0.0002073468749586027, 0.00024892500005080365] | 0.00023897 | 0.00020735 | 0.00024893 |
| weighted_gram_including_weight_assembly | [[320, 64], [320]] | [0.00011778124462580308, 0.00010158750228583813, 0.0001109750010073185] | 0.00011098 | 0.00010159 | 0.00011778 |
| eigh | [64, 64] | [0.0005173999816179276, 0.0005154999671503901, 0.0005311999702826142] | 0.0005174 | 0.0005155 | 0.0005312 |
| exp_elementwise_only | [64] | [3.1953122743288986e-06, 3.3042965696949977e-06, 3.46718752552988e-06] | 3.3043e-06 | 3.1953e-06 | 3.4672e-06 |
| exp_action_given_eigenbasis | [64, 64] | [1.1245312634855509e-05, 1.080625042959582e-05, 9.220311767421663e-06] | 1.0806e-05 | 9.2203e-06 | 1.1245e-05 |
| eigh | [90, 90] | [0.0009944000048562884, 0.0009592999704182148, 0.0009725000709295273] | 0.0009725 | 0.0009593 | 0.0009944 |
| exp_elementwise_only | [90] | [3.608202860050369e-06, 2.2828126020613126e-06, 2.3082034203980584e-06] | 2.3082e-06 | 2.2828e-06 | 3.6082e-06 |
| exp_action_given_eigenbasis | [90, 90] | [7.901562639744952e-06, 7.137499778764322e-06, 1.2017188055324368e-05] | 7.9016e-06 | 7.1375e-06 | 1.2017e-05 |
| eigh | [1570, 1570] | [0.6771106999367476, 0.7004970000125468, 0.7149610000196844] | 0.7005 | 0.67711 | 0.71496 |
The complete safe scalar profile and its input hash are retained in report.json.
