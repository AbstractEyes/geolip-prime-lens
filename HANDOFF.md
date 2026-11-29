# PrimeLens Windows checkpoint and Mac handoff
Date: 2026-11-29. Status: complete Windows toy checkpoint; independent Mac replication pending.

## Verdict and progression
The tested prime modulation did not pass its specific gate. Lens alone passed the
nonlinear toy gate against pure Adam selected within the registered six-rate grid.
All five nonlinear Adam/Lens/PrimeLens runs met the same loss and parameter-error
constraints. Median updates / total milliseconds:
Adam 177 / 8.0195; Lens 6 / 1.0950; PrimeLens 6 / 3.5005;
matched Nonprime 6 / 3.3484.
Median paired Lens gains versus Adam: 97.64% updates, 89.61% total time, 5/5 joint wins.
PrimeLens versus Lens: 0% median update gain, 220.79% time penalty, 0/5 joint wins.
PrimeLens versus Nonprime: identical update counts on all five seeds; 0.86% median
time gain is below the 6.32% noise bar. No classifier or miniature LM was run.
Do not advance those stages from this checkpoint. A separate Lens-only continuation
requires coordination after independent replication.

All nonlinear selected learning rates are 1.0, the grid's upper endpoint.
These are bounded-grid comparisons, not globally optimized baselines.
The six-parameter exact-Hessian quadratic is apparatus only; Adam did not meet
both constraints in its 800-update budget, so no quadratic Adam speedup is claimed.

## Immutable source and hashes
Repository: https://github.com/AbstractEyes/geolip-prime-lens
Experiment source commit: 5f591b572dbc6ab185165073887cb56bb88d6be9
Implementation digest (benchmark.py + metric.py + problems.py, LF normalized):
d180412c7ad4f45ee82bf62460aa60c6a6e3926b971490d06fcb03a5246c7d80
Original protocol: protocols/2026-11-29-toys-v1.md
SHA-256: b20d6839e5d79c308651787e5aab4a366c893b4e7cd642b5914133c42eece3d7
Pre-evaluation clarification: protocols/2026-11-29-v1-pre-evaluation-clarification.md
SHA-256: 3b3cc0db8f6596bd522e28a0777b8bf7cd56469a4f8bc69df4b677c289110f5a
Locked selection SHA-256:
01aa783e31f9e69e9aa2194519ccb2ef4eb5171e52c5e4bd56af9c38bb34f1eb
Wheel: artifacts/geolip_prime_lens-0.1.0-py3-none-any.whl
SHA-256: a9aab9ec954156c3ac7fd300d265045ba4979e06ddbd0ab1ee99187a4699677b
Evidence: artifacts/windows-v1.zip (14,757,036 bytes)
SHA-256: c980ee5a835e1794d652e9bcfbc687ecdae56f46795215b48d2c4b7e41638aea
The ZIP preserves original bytes, including newline conventions, for 22 files.
Its per-file hashes are in artifacts/windows-v1-manifest.json. Do not re-save
selected.json: validation checks its original bytes and the completed tuning manifest.

## Reproduce on the Mac
Use the current handoff commit to obtain artifacts; the wheel was built from the
immutable experiment source above. Later documentation/result commits do not alter
the experimental implementation. A source build can instead check out that SHA.
No model/data download or Hub secret is required. Python 3.12 and the pinned
requirements are the reference; report any unavailable dependency rather than
silently changing the scientific environment.

Example POSIX commands, starting in a new directory:
```sh
git clone https://github.com/AbstractEyes/geolip-prime-lens.git
cd geolip-prime-lens
python3.12 -m venv .venv-mac
. .venv-mac/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m pip install -r requirements.txt
python -m pip install --no-deps artifacts/geolip_prime_lens-0.1.0-py3-none-any.whl
python -m zipfile -e artifacts/windows-v1.zip ../primelens-evidence
python -I -m pytest tests --import-mode=importlib -q
cd ../primelens-evidence
python -I -c "import geolip.prime_lens as p; print(p.__file__)"
python -I -c "from geolip.prime_lens.benchmark import run_one; r,_=run_one('quadratic',7,'lens',1.0); print(r['status'],r['updates']); assert r['status']=='converged'"
geolip-prime-lens evaluate --selection results/windows-v1-tune/selected.json --out results/mac-v1-eval --source-sha 5f591b572dbc6ab185165073887cb56bb88d6be9
geolip-prime-lens repeat --selection results/windows-v1-tune/selected.json --out results/mac-v1-repeat --source-sha 5f591b572dbc6ab185165073887cb56bb88d6be9
python -I -m geolip.prime_lens.report --evaluation results/mac-v1-eval --repeat results/mac-v1-repeat --out reports/mac-v1
```
Verify ZIP and wheel SHA-256 before installing/extracting. The first import must
resolve to site-packages. Start with the tests and seed-7 positive control, then
the unchanged held settings; do not retune on Windows or Mac held seeds.
The original tuning phase can be reproduced separately with
`geolip-prime-lens tune --out results/mac-v1-tune --source-sha 5f591b572dbc6ab185165073887cb56bb88d6be9`,
but it is not needed for the first independent replication.

Expected nonlinear update sequences, seed order 201,202,203,204,205:
Adam [253,254,160,177,145]; Lens [6,6,3,4,6];
PrimeLens and Nonprime [8,6,3,4,7].
Require the mathematical tests and same-solution gates to pass. Compare first-step
values at float64 tolerance (rtol 1e-10, atol 1e-12); retain any later threshold or
trajectory differences rather than retuning them away. Times are platform-specific:
apply the registered paired/repeat gate anew, do not demand Windows milliseconds.
Report platform/BLAS/version, protocol/selection/implementation hashes, all 90 held
and 36 repeat outcomes, first disagreement if any, and the two mechanism verdicts.
Send the parent the exact Mac result location. Parent coordinates delivery and later
stages; no direct Mac target was supplied to this Windows task.

## Artifact map and verification
Each archived results/windows-v1-{tune,eval,repeat}/ contains environment.json,
problems.json (exact synthetic arrays and solution), runs.jsonl (all diagnostics,
final parameters, failures and per-component costs), summary.json, curves.csv.gz,
completion.json and manifest.json. Tuning additionally has selected.json.
The 324 / 90 / 36 run censuses are complete. Measured complete phase wall times:
35.665 / 5.099 / 2.840 seconds. These exclude environment setup, package checks,
and later reporting/archive creation; each phase includes data/serialization.
Full uncompressed evidence is 84,646,771 bytes, below the 256 MB artifact budget.
No numerical fallback or normalization-floor event occurred in held runs.
reports/windows-v1/REPORT.md and report.json contain all paired contrasts and failures;
two standalone SVGs show the seed-201 nonlinear update and total-time curves.
VERIFICATION.md records installed-wheel and namespace checks.

## Interpretation and next bounded work
Curvature off leaves both GD and PrimeLens at their nonlinear budgets; curvature on
supplies the useful conditioning. Prime and matched nonprime clocks produce the
same update counts, while modulation adds work. This identifies no numerical
defect requiring a prime-mechanism repair. Caching unchanged curvature factors is
an equivalent engineering refactor, but cannot create the missing update advantage.
A future test of partial geometry or genuinely changing normalized pullbacks would
need a new preregistration and untouched held seeds. No tuning-until-positive was done.
The scalar tanh consumer is a declared toy, not a full Aleph implementation;
its normalized row pullbacks are fixed directions away from the normalization floor.
Neither zeta nor primes supplied curvature, and no physics/ML superiority is established.

## Package integration and boundaries
Distribution geolip-prime-lens 0.1.0; import geolip.prime_lens under the implicit
namespace, with no geolip/__init__.py. Existing modular-diffusion namespace
coexistence passed. An older regular geolip package in another editable directory
can still shadow namespace contributors; it was not modified.
No parent repository needs editing for namespace membership. Optional automatic
umbrella installation would add one dependency in AbstractEyes/geolip-svae/pyproject.toml:
geolip-prime-lens @ git+https://github.com/AbstractEyes/geolip-prime-lens.git@5f591b572dbc6ab185165073887cb56bb88d6be9
That separate repository was not changed.
No mind, unrelated project, E26, model weights, or HF destination was changed.
The linked private theory conversation returned a login page, so its detailed
contents were not verified; the supplied mathematical brief defines this prototype.
Peak process RAM was not captured; phase wall time, thread settings and artifact size were recorded.
