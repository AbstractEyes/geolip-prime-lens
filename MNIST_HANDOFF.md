# MNIST v3 Windows result and Mac handoff

Date: 2026-11-29. Windows experiment complete. Independent Mac v3 replication pending.
Preserve the v2 checkpoint 6de4f5eaf1687dfe525ea48af01e9bb1f0824155 and its Mac
environment. This handoff uses a separate environment and experiment module.

## Result

All 30 held and 12 repeat runs completed at 1,000 updates. Adam reached the dev
target on 5/5 held seeds; every geometry arm reached it on 0/5. Median endpoint
test accuracy / CE / training seconds: Adam 91.06% / .320287 / 3.300736;
Lens 89.81% / .346531 / 4.864264; PrimeLens 89.81% / .346477 / 11.415526;
Nonprime 89.81% / .346467 / 11.508761. Full tables include Scrambled and Scalar.

Adam median target was 450 updates / 1.447854 seconds. Geometry target times remain
censored; no speedup ratios are assigned to misses. Registered combined labels
remain inconclusive because zero paired target crossings exist. This does not
supply evidence of a gain. Completed Lens/Adam and Prime/Adam quality checks fail:
mean accuracy differences -1.092 and -1.094 percentage points; paired median CE
ratios about 1.0973 and 1.0972. Prime and Nonprime accuracies match on every seed;
maximum absolute test-CE difference is .000018335.

Seed 601 endpoint CE and accuracy reproduce exactly across all three Windows runs
for every arm. Adam target is 425 updates each time; target-time relative spread
is 11.61%. All 7,000 Scalar records have positive numerator/denominator, multiplier
range .999148955..1.000932868, and zero recorded normalization-floor/zero events.
The earlier v2 Mac Scalar drift remains a separate unresolved observation.

See reports/mnist-v3/REPORT.md and report.json. No LM or post-result retuning.
The post-hoc training-probe description is explicitly separate in POSTHOC.md; it
does not establish saturation as the cause or alter any gate.

## Exact source, locks and artifacts

Repository: https://github.com/AbstractEyes/geolip-prime-lens
Experiment source: 0e06dc41abda4c268f63302bc160d63135991464
Reporting source: 2623d2518ee2abdeb1a311a1fc4eda979e2ef47a
Later report/docs commits do not alter the locked scientific implementation.

| Item | SHA-256 |
| --- | --- |
| protocols/2026-11-29-mnist-v3.md | f1f5d5d88abddf698d56785104d40e584d04204f1bfd16bfd4eb4b1246e0077a |
| protocols/2026-11-29-mnist-v3-scalar-addendum.md | 5dde027801c4f1035ce6761d9ea4fcf2fd1ddc61d11e9472563029386d1831e8 |
| Scientific implementation digest | d17e7af57437b5452b423a83ae1c5fc78785af73be229e60cfc4b834cb30c668 |
| Pilot config.json | 14792f6974186ba92ad0b40c4651693c75db0798ca128fa0efa13f5e0440fa49 |
| Locked selected.json | a0d1cb5630f16c97b28c4a4ccefaa34d246fe84502ce930e30bb1ae4a50d3d66 |
| Full training/dev split digest | 8415dda24cef66f37c293912a775926a44b1f8f419dfbea871dea01a2617887a |
| Training data digest | d18cfd466eb143ac1097fde604dba9eec4116885869d04cc648b510949f9e88c |
| Official test data digest | a0863a96c44e5666edbb30c4071ee79ca0514c621e6349c5967fc78e7305c891 |
| artifacts/mnist-v3/geolip_prime_lens-0.2.0-py3-none-any.whl | fa9537287bd30ef322ede1219c9bbdcad1965d501dd6ddf1b110daa449673f4a |
| artifacts/mnist-v3-metrics.zip | 108bb5e6115b8e16120fd429357173b2f5356bd2ebb816308acab9ab57045486 |

The 91,485-byte experimental wheel retains package metadata 0.2.0. Identify it by
source and hash, not version alone; use a new environment. The original v2 wheel
under artifacts/ is unchanged. The new entry point is the installed Python module.

The metrics ZIP is 5,560,802 bytes with 39 original files, CRC and per-file SHA-256
verified. It includes both profile attempts, pilot/config, every tuning trial,
held/repeat rows and curves, model/split/test provenance, completion and manifests.
All weights directories, image arrays and dataset cache are excluded. Original
phase manifests retain hashes for local-only weights intentionally absent from
this public archive. Do not re-save config/selection/science JSON; byte locks apply.

Implementation digest concatenates LF-normalized mnist/core.py, data.py, runner.py,
metric.py, classifiers/core.py and classifiers/runner.py, in that order.

## Data, model and controls

Official MNIST: 60,000 train, 10,000 test, grayscale 28x28. Training-only stratified
split seed 314161 gives 54,000 train / 6,000 dev. Thirty-two fixed stratified training
probes use seed 24681. The timing pilot alone used 6,000 training rows, seed 24682.
Primary tuning and held training use all 54,000 rows, not the pilot subset.
Keep uint8 raw storage; batches convert to float64 / 255. No PCA, pooling,
augmentation, dropout, batch normalization, gradient clipping or weight decay.

MLP 784 -> 8 tanh -> 10, all 6,370 parameters trained. U(8,785) followed by V(10,9),
row-major, last columns biases. Gaussian weight scales sqrt(2/(784+8)) and
sqrt(2/(8+10)); zero biases. Batch 256, short last batch retained, 1,000 updates
(255,936 gradient examples per complete primary run; about 4.74 training passes).
Dev checked at 0, every 25 updates and final. Target is accuracy >= .90 and CE <= .35.
Continue to fixed endpoint after reaching target.

Tune seeds 501,502; held 601..605; repeat 601 twice. Initialization seed+110000,
batch shuffle+210000, clock+310000. Common LR grid .0001,.0003,.001,.003,.01,.03;
all arms selected .01, interior, so no extension occurred. Pilot timing chose H=1000
before tuning; no held result altered source, model, settings, target or horizon.

Pure Adam uses .9/.999, epsilon 1e-8, wd=0. Lens is the ordinary damped block
expected-label Fisher/GGN comparator itself. Four incoming-pair blocks have ambient
dimension 1570; readout block has 90. The exact fixed-probe QR span reduces incoming
blocks to 64 dimensions, keeping every orthogonal-complement contribution.
Damping .1*max(trace(G)/ambient_d,1e-6), final eigenvalue clips [1e-10,1e6].
B refreshes every five steps; current centered-logit structural modulation every
step. Alpha .2; crowding bandwidth .5; continuous normalized pullback weights.
Prime, matched Nonprime, Scrambled and Scalar share all base geometry and budgets.
No rank cutoff, approximate matrix action, frozen hidden layer or hidden fallback.

Official torchvision compressed-file MD5s were checked. Actual file SHA-256:

| Gzip file | SHA-256 |
| --- | --- |
| train-images-idx3-ubyte.gz | 440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609 |
| train-labels-idx1-ubyte.gz | 3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c |
| t10k-images-idx3-ubyte.gz | 8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6 |
| t10k-labels-idx1-ubyte.gz | f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6 |

Total compressed download 11,594,722 bytes. Official test preparation/loading is
behind completed pilot/config/selection validation; it was absent during tuning.
Public data mirror: https://ossci-datasets.s3.amazonaws.com/mnist/
Primary checksum source: official torchvision MNIST source blob
cfa4711834cbb1f9975b71d61bce0a46fed05e11.

## Reproduce independently on Mac

Use the immutable handoff commit from this document's link to retrieve artifacts.
Reference: Python 3.11.4, NumPy 1.26.4, SciPy 1.11.4, sklearn 1.5.1, joblib 1.4.2,
threadpoolctl 3.5.0, psutil 5.9.6; pins in requirements-classifiers.txt.
Windows 10 build 19045, AMD64 Family25 Model33, CPU float64, all native pools at one
thread. No GPU/AMP, global install or paid resource. Report unavailable pins or
changed BLAS; do not silently substitute and call it identical.

From a fresh checkout, with a separate environment:

    python3.11 -m venv .venv-mac-mnist
    . .venv-mac-mnist/bin/activate
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    python -m pip install -r requirements-classifiers.txt
    python -m pip install --no-deps artifacts/mnist-v3/geolip_prime_lens-0.2.0-py3-none-any.whl
    python -I -m pytest tests --import-mode=importlib -q
    python -m zipfile -e artifacts/mnist-v3-metrics.zip ../mnist-evidence
    cd ../mnist-evidence
    python -I -c "from geolip.prime_lens.mnist.runner import implementation_hash; assert implementation_hash() == 'd17e7af57437b5452b423a83ae1c5fc78785af73be229e60cfc4b834cb30c668'"
    python -I -m geolip.prime_lens.mnist.runner prepare --cache results/mnist-cache
    python -I -m geolip.prime_lens.mnist.runner evaluate --cache results/mnist-cache --config results/mnist-v3-pilot/config.json --selection results/mnist-v3-tune/selected.json --out results/mac-mnist-v3-eval --source-sha 0e06dc41abda4c268f63302bc160d63135991464
    python -I -m geolip.prime_lens.mnist.runner repeat --cache results/mnist-cache --config results/mnist-v3-pilot/config.json --selection results/mnist-v3-tune/selected.json --out results/mac-mnist-v3-repeat --source-sha 0e06dc41abda4c268f63302bc160d63135991464
    python -I -m geolip.prime_lens.mnist.report --evaluation results/mac-mnist-v3-eval --repeat results/mac-mnist-v3-repeat --selection results/mnist-v3-tune/selected.json --out reports/mac-mnist-v3

All outputs must be new directories. No retuning is needed for locked replication.
Compare trajectories, target misses, endpoint quality, every Scalar step's products
and floor/zero rule, and independent within-Mac timings. Bitwise cross-BLAS parity
is not assumed. The Windows source contains exact dense-reference tests and the
separate profile command if a new platform profile is desired.

## Local checkpoints and verification

Windows root: E:\mirel\geolip-prime-lens\results.
Each mnist-v3-{pilot,tune,eval,repeat}/weights directory holds numeric-only NPZ and
JSON sidecars; model.json gives layout/preprocessing and every state has SHA-256.

| Phase | NPZ files | Target states | NPZ bytes |
| --- | ---: | ---: | ---: |
| Pilot | 12 | 0 | 588,824 |
| Tuning | 72 | 4 | 3,729,601 |
| Held | 30 | 5 | 1,717,728 |
| Repeats | 12 | 2 | 687,086 |
| Total | 126 | 11 | 6,723,239 |

All 42 held/repeat final states and seven actual target states reload and reproduce
their test CE/accuracy within 1e-10. Hidden parameters changed in every complete
held/repeat run. Missing geometry target states were never produced because those
runs did not cross the registered dev target; they were not dropped or selected.

Load with numpy.load(path, allow_pickle=False), require a finite (6370,) float64
array under final or target, and use Model().forward(theta, raw_pixels/255).
No remote code or pickle is needed. Keep run sidecar, phase model/split, hashes and
paired metrics with any later approved artifact transfer.

The local audit is verification/mnist-v3-checkpoint-inventory.json, SHA-256
9c63818c4767c78eb925f6ff1c55f012020fe49df9f9d30384c393a472bdcfa6.
No weights or datasets were published to GitHub or Hugging Face. No Hub token was
accessed. Public wheel and archive contain code/metrics only.

## Cost and Rust recommendation

Measured successful phases: profile 28.400s; pilot 9.778s; tuning 713.316s;
held 289.725s; repeats 119.376s. Sum 1,160.595s (19.34min).
The first profile collector failed before serializing its timing; its retained
failure is conservatively charged 120s. The checkpoint audit took 23.879s.
These measured stages and conservative allowance remain below 45 active minutes.

The first 1570-dimensional dense block action averaged 1.441679s versus .0033259s
for the exact 64-dimensional representation; relative error 2.03e-13. This 433x
microbenchmark excludes base setup and is not an optimizer speedup. Native
eigensolves and matrix work remain substantial; cProfile Python-frame self time
contains hidden native work and cannot predict a Rust gain. A full Rust rewrite
is not supported by the measured evidence. See docs/MNIST_RUST_PROFILE.md.
