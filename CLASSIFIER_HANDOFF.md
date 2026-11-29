# Classifier v2 Windows checkpoint and Mac handoff

Date: 2026-11-29. Windows stage complete; independent Mac classifier replication pending.
The immutable v1 toy checkpoint remains c0bf1c3d2291ba9a4e7efaa7dc990f04815c6c81
and HANDOFF.md. The classifier expansion was separately authorized.

## Result and stop decision

Neither Lens/Adam nor PrimeLens's registered contrasts passed. All 30 held and 12
repeat runs completed and reached the dev target. Median target updates / seconds /
fixed-endpoint test accuracy: Adam 70 / .024919 / 94.17%; Lens 60 / .15551 / 93.33%;
PrimeLens 60 / .77849 / 93.33%; Nonprime 60 / .77083 / 93.33%.
The full six-arm tables and paired gates are in reports/classifiers-v2/REPORT.md.

Lens's median paired update gain was 16.67%, but its paired target time was 6.21x
Adam's. Mean test accuracy fell .667 percentage points and median paired CE ratio
was 1.2754. PrimeLens had identical target-update counts and final test accuracies
to Nonprime on every held seed. Their timing difference was below repeat noise.
Seed 401 target counts and test CE/accuracy reproduced exactly across three runs.

The scoped diagnosis is that block curvature saves some updates, but curvature
construction/factorization costs overwhelm that saving. Prime modulation adds
cost without a demonstrated prime-specific benefit. This does not disprove all
curvature or prime constructions. Do not advance to miniature LMs or tune against
these held seeds. No new refactor or second classifier bed followed this null.

## Immutable source and integrity

Repository: https://github.com/AbstractEyes/geolip-prime-lens
Experiment source: 8d545a4974dc246013e8c45611437d9864c1a98c
Reporting source: 5b52184379f40fdda72d7daa3ae1eb5bec8a9220
The later reporter and documentation do not change the experimental kernel.

| Item | SHA-256 |
| --- | --- |
| protocols/2026-11-29-classifiers-v2.md | b9dd076e370e2b6a544fd910e494ee5e9944a971074bdc169e6c9b285e6f4f2a |
| protocols/2026-11-29-classifiers-artifact-boundary.md | 89ceb0e2a278672678e8633674e58cdd480b7fcd87d8f099160d73cd69e5b57f |
| LF-normalized core.py + data.py + runner.py + metric.py | 755acb1fa3437c4e3167e187ac16f7559c5dac24dc762679923c3ff371f93551 |
| Locked selected.json | 2a6ed1584d4368d32f57a38ff6b29033d3c9d83749424f45b7ac15f5e7e3ae7b |
| Dataset numeric-content digest | 5889d26819cf830d070975af3c711419825fa0a078137b3d80b8e7d06bd58da0 |
| Logical split digest | 6a4dcf585dc6188bc603d67dfc018aa0de04e5b1b74c196bda3fc4a0b8c171e8 |
| artifacts/geolip_prime_lens-0.2.0-py3-none-any.whl | 9618db6335e8a43dbc060e9b3ca28c522105252b2ab3c714676d56252dce5535 |
| artifacts/classifiers-v2-metrics.zip | 49db54817f75e032e04f46643a07c1d8a527891757bbafb396c2b20724183ab1 |

The 1,340,709-byte metrics ZIP contains 33 original files. Per-file hashes are in
artifacts/classifiers-v2-metrics-manifest.json. It includes run tables, compressed
raw curves, split indices, configs, environment, completion and selection records,
with no image arrays or trained weights. Original phase manifests retain hashes
for local-only weight files intentionally absent from this public archive.
Do not re-save selected.json or its tuning inputs; the runner validates bytes.

## Exact bed and settings

Packaged sklearn digits, 1,797 8x8 grayscale images, ten classes. This is not MNIST
and not the original UCI benchmark split. Stratified train/dev/test 1078/359/360
with split seeds 314159 and 314160; 32 fixed train probes, seed 24680.
Input is raw pixels/16; float64 MLP 64 -> 6 tanh -> 10, all 460 parameters trained.
Batch 64, final short batch retained; 240 fixed updates. Dev checks at 0 and every
10 updates. Target: dev accuracy >= .85 and CE <= .5; continue to fixed endpoint.
Pure Adam uses .9/.999 moments, epsilon 1e-8, no decay or clipping.
Lens is the ordinary damped block expected-label Fisher/GGN comparator itself,
with blocks 130/130/130/70 and refresh every five updates. Do not count an identical
curvature comparator twice. Prime, Nonprime, Scrambled and Scalar share its base;
their current structural modulation is fully charged. Alpha .2, bandwidth .5.
See protocol/design for damping, normalized pullback and scalar-control equations.

Tuning seeds 301,302; held 401..405; repeat 401 twice. Initialization seed+110000,
shuffle seed+210000, clock seed+310000. Common LR grid .001,.003,.01,.03,.1,.3.
Selected Adam/Lens/Prime/Nonprime/Scrambled=.03; Scalar=.1. No edge won and no
extension was needed. Ten failed tuning trials are retained, not discarded.

## Reference platform and replay

Windows 10 build 19045, AMD64 Family 25 Model 33 Stepping 2, Python 3.11.4.
NumPy 1.26.4, SciPy 1.11.4, sklearn 1.5.1, joblib 1.4.2,
threadpoolctl 3.5.0, psutil 5.9.6. Exact pins: requirements-classifiers.txt.
OpenBLAS/MKL/OpenMP were constrained and verified to one thread. CPU only.
The project venv reused already installed libraries; no global environment changed.
All four phases took 225.96 seconds combined; maximum process peak was 113.28 MiB.
Per-run target timing charges setup, minibatches, gradients, probes, metrics,
factorizations, solves and dev checks. Shared data loading and disk saving are
excluded from per-run clocks but included in phase wall time.

Start with wheel import/tests and locked held replay; no tuning is needed to
replicate the Windows claim. Example POSIX commands from a fresh checkout:

    python3.11 -m venv .venv-mac-classifiers
    . .venv-mac-classifiers/bin/activate
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    python -m pip install -r requirements-classifiers.txt
    python -m pip install --no-deps artifacts/geolip_prime_lens-0.2.0-py3-none-any.whl
    python -I -m pytest tests --import-mode=importlib -q
    python -m zipfile -e artifacts/classifiers-v2-metrics.zip ../classifier-evidence
    cd ../classifier-evidence
    python -I -c "import geolip.prime_lens as p; print(p.__file__)"
    geolip-prime-lens-classifiers evaluate --selection results/classifier-v2-tune/selected.json --out results/mac-classifier-v2-eval --source-sha 8d545a4974dc246013e8c45611437d9864c1a98c
    geolip-prime-lens-classifiers repeat --selection results/classifier-v2-tune/selected.json --out results/mac-classifier-v2-repeat --source-sha 8d545a4974dc246013e8c45611437d9864c1a98c
    python -I -m geolip.prime_lens.classifiers.report --evaluation results/mac-classifier-v2-eval --repeat results/mac-classifier-v2-repeat --selection results/classifier-v2-tune/selected.json --out reports/mac-classifier-v2

Use a new output directory each time. The source-sha above is the experiment's
locked provenance; the wheel has the identical checked implementation digest.
Report missing pins or changed BLAS rather than silently substitute. Mac wall
times require fresh within-machine paired comparisons, not Windows speed ratios.
Preserve all rows, failures, raw curves, hashes, threadpool details and weights.
Compare numerical trajectories and gates; bitwise cross-BLAS parity is not assumed.
A full dev replay can run pilot/tune with the same source and fresh directories;
keep it separate from the locked replication.

## Local trained checkpoints

Windows root: E:\mirel\geolip-prime-lens\results.
Each classifier-v2-{pilot,tune,eval,repeat}/weights directory contains one numeric
NPZ plus JSON sidecar per run. Each phase model.json gives layout and preprocessing.
NPZ loading explicitly disables pickle. Checkpoints contain final parameters and
the first target state when produced, never a post hoc selected winning seed.

| Phase | NPZ files | Target states | NPZ bytes |
| --- | ---: | ---: | ---: |
| Synthetic timing pilot | 6 | 0 | 22,622 |
| Dev tuning | 72 | 35 | 404,627 |
| Held | 30 | 30 | 226,630 |
| Repeats | 12 | 12 | 90,624 |
| Total | 120 | 77 | 744,503 |

All 42 held/repeat files contain both states. Reloaded final and target test CE
and accuracy agree with recorded metrics within 1e-12. Hidden-layer parameters
changed in every held/repeat run. Sidecars retain run/seed, split/data, source,
protocol, weight SHA-256 and paired metrics; summaries retain identical hashes.
The local audit is verification/classifier-v2-checkpoint-inventory.json.

To use a local file, pass its exact path and an (N,64) raw-pixel array:

    from geolip.prime_lens.classifiers.checkpoint import load_checkpoint, predict_raw
    theta = load_checkpoint(checkpoint_path, which="final")
    predictions = predict_raw(checkpoint_path, raw_pixels, which="final")

These trained states remain local; neither GitHub nor Hugging Face received them.
No Hub token was accessed. The public wheel contains code only. Mac reruns will
produce their own corresponding states. Any later artifact publication is separate.
