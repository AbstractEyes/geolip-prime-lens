# Classifier v2 report

Lens/Adam: **not_supported**. Prime-specific controls: **not_supported**. Prime/Adam: **not_supported**.

These are results for the declared 460-parameter MLP and the custom split of scikit-learn's packaged digits subset. They are not MNIST or original-UCI benchmark numbers. A classifier win does not authorize a miniature LM; LM and paid/cloud progression remain stopped.

## Fixed endpoints and target times

Target medians use only complete runs that reached the development target. Misses, failures, and missing runs have no assigned time-to-target. Endpoint medians use complete runs at 240 updates, even if they never reached the target. The test set is read after training and does not select updates or settings.

| Arm | Complete / 5 | Target / 5 | Target updates | Target seconds | Test accuracy | Test CE | Dev CE | Train CE | Peak process MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adam | 5/5 | 5/5 | 70 | 0.024919 | 94.17% | 0.20337 | 0.25444 | 0.097865 | 109.64 |
| Lens | 5/5 | 5/5 | 60 | 0.15551 | 93.33% | 0.25937 | 0.31459 | 0.070089 | 109.64 |
| PrimeLens | 5/5 | 5/5 | 60 | 0.77849 | 93.33% | 0.25819 | 0.31743 | 0.068874 | 109.64 |
| Nonprime | 5/5 | 5/5 | 60 | 0.77083 | 93.33% | 0.25835 | 0.31738 | 0.068822 | 108.87 |
| Scrambled | 5/5 | 5/5 | 60 | 0.78535 | 93.33% | 0.2574 | 0.31734 | 0.068469 | 108.66 |
| Scalar | 5/5 | 5/5 | 70 | 0.93719 | 90.28% | 0.48045 | 0.50421 | 0.13778 | 108.87 |

## Paired speed and quality gates

At least four of five paired targets must improve both updates and measured target time by at least 10%. Failed/missing pairs are nonwinning and have no speedup ratio. For each axis the noise bar is max(repeat relative range, paired-gain range). Repeat relative range is (max-min)/median over all three seed-401 runs, taking the larger value of either arm; paired-gain range is max-min over usable paired gains. Median gains must strictly exceed both bars.

Quality uses all five completed fixed endpoints, whether or not the target was reached: accuracy must be within one percentage point of control on at least four seeds, mean accuracy difference must be at least -0.5 percentage points, and median test-CE ratio must be at most 1.02. Inclusive quality boundaries allow eight floating-point ULPs of arithmetic roundoff; the strict noise bar is unchanged. Missing endpoint or repeat support is inconclusive.

| Comparison | Target pairs | Joint ≥10% wins | Update gain / bar | Time gain / bar | Quality seeds within 1 pp | Mean accuracy Δ pp | CE ratio | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Lens / Adam | 5/5 | 0/5 | 16.67% / 12.50% | -520.72% / 159.45% | 3/5 | -0.66667 | 1.2754 | not_supported |
| PrimeLens / Lens | 5/5 | 0/5 | 0.00% / 14.29% | -407.99% / 123.41% | 4/5 | -0.27778 | 1.0106 | not_supported |
| PrimeLens / Nonprime | 5/5 | 0/5 | 0.00% / 0.00% | -0.99% / 10.09% | 5/5 | 0 | 1.0001 | not_supported |
| PrimeLens / Scrambled | 5/5 | 0/5 | 0.00% / 0.00% | 1.79% / 10.09% | 5/5 | -0.055556 | 1.0031 | not_supported |
| PrimeLens / Scalar | 5/5 | 2/5 | 0.00% / 104.17% | 1.68% / 108.42% | 5/5 | 2.8333 | 0.53656 | not_supported |
| PrimeLens / Adam | 5/5 | 0/5 | 16.67% / 25.00% | -2733.35% / 735.76% | 3/5 | -0.94444 | 1.2696 | not_supported |

Prime-specific support requires all four contrasts against Lens, Nonprime, Scrambled, and Scalar. Prime/Adam alone does not establish prime specificity.

## Tuning limits

Locked learning rates: Adam=0.03, Lens=0.03, PrimeLens=0.03, Nonprime=0.03, Scrambled=0.03, Scalar=0.1.
Common tested grid: 0.001, 0.003, 0.01, 0.03, 0.1, 0.3.
Remaining boundary choices: none recorded.
All verdicts are limited to this model, split, tuning budget, and horizon. A remaining grid boundary is a limitation; no setting is called a global optimum.

## Work and overhead

Medians below include all present runs, including failures. Counts show actual reported work, not an inferred replacement. Full run time includes post-training held reads; target time includes all preceding model/optimizer initialization, training, metrics, and validation. Component medians need not add to median total time.

| Arm | Training s | Full run s | Gradient s | Probe/Jacobian s | Curvature s | Factor s | Modulation s | Solve s | Unallocated s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adam | 0.085523 | 0.087876 | 0.062154 | — | — | — | — | — | 0.0080657 |
| Lens | 0.64148 | 0.64427 | 0.069043 | 0.052746 | 0.096575 | 0.26036 | 0 | 0.020817 | 0.12126 |
| PrimeLens | 3.1171 | 3.1195 | 0.078328 | 0.32414 | 0.082601 | 1.2085 | 1.164 | 0.046949 | 0.19522 |
| Nonprime | 3.1864 | 3.1889 | 0.079258 | 0.33366 | 0.084206 | 1.2175 | 1.1859 | 0.047209 | 0.19956 |
| Scrambled | 3.1741 | 3.1761 | 0.083787 | 0.3313 | 0.086508 | 1.2184 | 1.1995 | 0.048515 | 0.20557 |
| Scalar | 3.2576 | 3.2602 | 0.082151 | 0.35114 | 0.086788 | 1.197 | 1.2382 | 0.070352 | 0.20843 |

| Arm | Gradient examples | Probe examples | Probe forwards | Jacobian evaluations | Curvature refreshes | Factorizations | Metric solves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adam | 15220 | — | — | — | 0 | — | — |
| Lens | 15220 | 1536 | 48 | 1536 | 48 | 192 | 960 |
| PrimeLens | 15220 | 9216 | 288 | 9216 | 48 | 1152 | 960 |
| Nonprime | 15220 | 9216 | 288 | 9216 | 48 | 1152 | 960 |
| Scrambled | 15220 | 9216 | 288 | 9216 | 48 | 1152 | 960 |
| Scalar | 15220 | 9216 | 288 | 9216 | 48 | 1152 | 1920 |

Counter sums, validation/test examples, fallbacks, floor/clip counts, and all timing buckets are preserved in report.json. Process peak memory may include the process high-water mark from earlier arms; it is not isolated incremental memory per model. Complete phase wall times, when available, are in report.json and include shared setup and serialization.

## Curves

![Seed 401 development curve](seed401-dev-ce-updates.svg)
![Seed 401 development curve](seed401-dev-ce-time.svg)

## Failures and censored targets

All expected held runs completed and reached the development target.

A supported gate is scoped evidence. A completed contrast missing the bar is not supported; missing paired/repeat evidence is inconclusive. Neither is a universal statement about every curvature or prime construction.

## Provenance and local artifacts

Input hashes, source/protocol identifiers, and local manifest references are in report.json. The analyzer never opens, copies, or publishes weight files or dataset arrays. Final/target weights remain in each local run directory; the report contains relative references only. Independent Mac replication is not asserted here.
