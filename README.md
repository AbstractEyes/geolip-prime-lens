# GeoLIP PrimeLens

A NumPy research prototype for testing whether bounded structural
modulation improves a curvature-based optimization step.

The distribution is `geolip-prime-lens`; the import is `geolip.prime_lens`.
This is a float64 NumPy optimizer and experiment runner, not a PyTorch optimizer
or an established improvement on neural-network training.

## Windows toy status

The preregistered Windows screen is complete: 324 tuning, 90 held and 36 repeat
runs. Lens passed the nonlinear toy gate against pure Adam selected within the
registered six-rate grid. PrimeLens did not show a prime-specific benefit:
it matched Nonprime's per-seed update counts and added cost relative to Lens.
A separately authorized classifier stage is complete below. Miniature-LM
progression remains stopped.

See [full results](reports/windows-v1/REPORT.md), [verification](VERIFICATION.md),
and the [pinned Mac handoff](HANDOFF.md). The complete synthetic evidence,
including failed/budget-exhausted cases, is in [the archive](artifacts/windows-v1.zip).
These measurements are a six-parameter NumPy toy result, not neural-network or
physics evidence. All nonlinear arms selected the grid's upper learning-rate endpoint.

## Classifier stage

The preregistered digits stage completed 72 tuning, 30 held and 12 repeat runs,
plus six synthetic timing runs. It tests pure Adam, block Gauss-Newton/Fisher
(Lens), PrimeLens, matched Nonprime, scrambled attachment and a scalar control.
All 460 MLP parameters are trained. All selected learning rates were interior
to the common dev grid. All held/repeat runs completed and reached the dev target.

| Arm | Median target updates | Median target time | Median test accuracy |
| --- | ---: | ---: | ---: |
| Adam | 70 | 24.92 ms | 94.17% |
| Lens | 60 | 155.51 ms | 93.33% |
| PrimeLens | 60 | 778.49 ms | 93.33% |
| Nonprime | 60 | 770.83 ms | 93.33% |

Neither Lens nor PrimeLens passed the registered classifier gate. Lens modestly
reduced updates but cost more time and had worse held quality. PrimeLens matched
Nonprime's target-update counts on every held seed. This is one small CPU MLP
on a custom split of sklearn digits, not MNIST or general neural-network evidence.
No miniature LM was run.

See the [full classifier report](reports/classifiers-v2/REPORT.md),
[Mac handoff](CLASSIFIER_HANDOFF.md), [verification](CLASSIFIER_VERIFICATION.md),
[classifier design](docs/CLASSIFIER_DESIGN.md), and
[protocol](protocols/2026-11-29-classifiers-v2.md).
The [metrics archive](artifacts/classifiers-v2-metrics.zip) retains every trial
and raw curve, including ten failed tuning trials. Trained checkpoints stay local.

Reference setup uses Python 3.11 and requirements-classifiers.txt, followed by
installing the package with --no-deps. The entry point is
geolip-prime-lens-classifiers (or python -m geolip.prime_lens.classifiers.runner).
Run pilot, tune, evaluate and repeat in separate new output directories; each
command requires --source-sha, and held phases also require --selection.
All trained checkpoints stay local under this stage's artifact boundary.

## MNIST stage

The MNIST v3 experiment is complete: official 60,000 training images split into
54,000 train and 6,000 dev; the official 10,000-image test set stayed sealed until
settings and source were locked. All 6,370 parameters of a 784 -> 8 tanh -> 10 MLP
trained for 1,000 updates. All six arms selected LR 0.01 inside the common grid.

| Arm | Held targets reached | Median test accuracy | Median training time |
| --- | ---: | ---: | ---: |
| Adam | 5/5 | 91.06% | 3.301 s |
| Lens | 0/5 | 89.81% | 4.864 s |
| PrimeLens | 0/5 | 89.81% | 11.416 s |
| Nonprime | 0/5 | 89.81% | 11.509 s |

Geometry target times are censored. The registered combined labels remain
inconclusive because no paired target-time ratios exist; this is no support for
a gain. Lens and PrimeLens also fail endpoint quality versus Adam. PrimeLens and
Nonprime have identical test accuracies on every held seed.

An exact probe-span representation reduced one 1,570-dimensional block action
from 1.442 seconds dense to 3.326 milliseconds, with relative error about 2e-13.
That 433x microbenchmark ratio is not a whole-training or optimizer gain.
The measured profile supports representation changes before a full Rust rewrite.

See the [MNIST report](reports/mnist-v3/REPORT.md),
[profile](docs/MNIST_RUST_PROFILE.md), [verification](MNIST_VERIFICATION.md),
and [Mac handoff](MNIST_HANDOFF.md). The [metrics archive](artifacts/mnist-v3-metrics.zip)
excludes all trained weights and images. All 126 checkpoint files remain local.
No miniature LM or Hub publication was performed.

The installed entry point is
python -I -m geolip.prime_lens.mnist.runner.
Use a separate environment and the hash-pinned experimental wheel under
artifacts/mnist-v3; it retains 0.2.0 package metadata. Preserve the v2 environment.

## Install and run

Use a new environment so the tested dependencies and namespace are explicit:

```text
python -m venv .venv
# Activate .venv using your shell's usual activation command.
python -m pip install -r requirements.txt
python -m pip install --no-deps .
python -m pytest tests -q
python -m geolip.prime_lens --help
```

The console entry point is equivalent to the module entry point:

```text
geolip-prime-lens tune --out results/tune
geolip-prime-lens evaluate --selection results/tune/selected.json --out results/eval
geolip-prime-lens repeat --selection results/tune/selected.json --out results/repeat
```

Run these phases sequentially. Keep `selected.json` unchanged after tuning.
Every output directory must be new; the runners refuse to overwrite evidence.
Set BLAS/OpenMP thread counts to one before launching Python, as specified by the
protocol. No GPU, model download, or Hub credential is needed for the toy screen.

To build a wheel using the installed build dependencies:

```text
python -m pip wheel --no-deps --no-build-isolation --wheel-dir dist .
```

A release check must install the resulting wheel in a fresh environment and run
the CLI from outside the checkout. An editable import alone is insufficient.

## GeoLIP integration

The package follows the shared implicit namespace used by
[modular-diffusion](https://github.com/AbstractEyes/modular-diffusion/blob/main/pyproject.toml)
and [geolip-bytelex](https://github.com/AbstractEyes/geolip-bytelex/blob/main/pyproject.toml):

```text
geolip/
    prime_lens/
        __init__.py
        __main__.py
```

There is deliberately no `geolip/__init__.py`. Setuptools discovers
`geolip*` with `namespaces = true`; installing this distribution adds
`geolip.prime_lens` without vendoring another GeoLIP package.

A pre-existing regular package named `geolip` can hide namespace contributors
located in separate source directories, especially with editable installs.
Verify the required consumer imports together in the intended environment.
The new package does not modify another distribution's namespace root.

Namespace membership needs no umbrella repository edit. If the separate
[geolip-svae umbrella](https://github.com/AbstractEyes/geolip-svae/blob/main/pyproject.toml)
should install PrimeLens automatically, the additional change belongs in that
repository's dependency list, using the verified source revision:

```text
geolip-prime-lens @ git+https://github.com/AbstractEyes/geolip-prime-lens.git@<immutable-source-SHA>
```

That optional umbrella change is separate from this package.

## The mechanism

Let `g` be the gradient in parameter coordinates and `B` a damped,
bounded positive-definite curvature estimate. Lens uses `B^-1 g`.
PrimeLens forms

```text
M = B^(1/2) exp(alpha S) B^(1/2)
theta_next = theta - learning_rate * M^-1 g
```

Here `S` is symmetric, centered, and bounded. Alpha is 0.2 in the registered
screen; alpha zero recovers Lens. Curvature and prime modulation have separate
switches. Prime-log phases supply a clock, not loss curvature.

For a consumer `z(theta)` with Jacobian `J`, each scalar output is a toy
anchor. Its continuous crowding value is

```text
c_i = mean over j != i of exp(-(z_i-z_j)^2 / (2 * 0.5^2))
u_i = J_i^T / max(norm(J_i), 1e-12)
w_i = c_i * cos(0.2 * t * log(prime[id_i]) + phase[id_i])
T = mean_i(w_i * u_i u_i^T)
C = T - trace(T) * I / parameter_dimension
S = C / max(Frobenius_norm(C), 1e-12)
```

The normalized pullback `u_i` is in parameter space. Stable IDs and phase
assignments travel with anchors under relabeling; no consumer-space vector is
injected directly into a differently sized parameter vector. Weights remain
continuous and signed. There is no top-k selection, gradient clipping, or line
search in this screen.

Since `norm(S, 2) <= 1`,

```text
exp(-abs(alpha)) B <= M <= exp(abs(alpha)) B
```

in positive-semidefinite order. Therefore a finite SPD metric gives a strict
descent direction for a nonzero gradient. It does not guarantee that an arbitrary
finite learning rate decreases the loss. Centering also does not remove changes
in effective step size; the experiment includes a scalar-step control.

## What the experiments can establish

The dated [protocol](protocols/2026-11-29-toys-v1.md) defines the seeds,
learning-rate budget, stopping conditions, timing boundaries, failure records,
and advancement gates before evaluation.

The first task is a rotated ill-conditioned quadratic with an exact Hessian:
an apparatus check, not a product advantage. The second is noiseless nonlinear
least squares with `tanh(A theta)`, independently generated data, and
Gauss-Newton geometry refreshed every five updates. Its normalized pullback
directions are fixed away from saturation; it does not test a full Aleph
consumer or changing normalized directions.

The comparison includes tuned pure Adam, gradient descent, Lens, PrimeLens,
matched nonprime phases, scrambled structure, a monotone response, a matched
effective scalar step, and PrimeLens with curvature disabled. Matching nonprime
phases preserves frequency range, mean, and squared norm; Frobenius amplitude
matching does not imply identical modulation eigenvalues.

A practical win requires at least 10% improvement in both updates and total time
on at least four of five held seeds, exceeding the registered repeat/seed noise
bar. Prime-specific success additionally requires the registered control
comparisons. A Lens-only win is a different result. Failed or unconverged
baselines cannot supply a time-to-target speedup ratio.

The original staged plan required supported toys and Mac replication before
classifiers. A subsequent explicit authorization allowed the documented classifier
stage while independent toy replication proceeded. The classifier gates failed;
miniature language models remain stopped. Negative outcomes remain recorded.

See [precedents and mathematical scope](docs/PRECEDENTS.md) for the relationship
to existing optimizers. Published large-model numbers are contextual unless
the workload and comparison are actually matched.
