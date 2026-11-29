# Windows verification — 2026-11-29
Experiment source: 5f591b572dbc6ab185165073887cb56bb88d6be9.
Python 3.12.10; NumPy 2.5.3; pytest 9.1.1; setuptools 81.0.0.
Built with pip wheel --no-deps --no-build-isolation. Installed the wheel in a new,
isolated venv. The import resolved to that venv's site-packages and geolip.__file__
was None. The actual console entry point ran tuning, held evaluation and repeats.

Thirty scientific tests passed in 0.40 seconds, through the installed wheel
from outside the source directory with python -I -m pytest --import-mode=importlib.
They check noncommuting metric solves, SPD bounds, exact alpha-zero recovery,
coordinate/relabel parity, scalar equality, nonfinite/shape refusal, matched clock
moments, deterministic tasks, finite-difference gradients/Jacobians, and known solutions.
Seed-7 quadratic positive controls: Lens and PrimeLens each converged in three updates.
The unchanged metric/problem modules were the same bytes in the final experiment wheel.

The new package also imported alongside the actual existing modular-diffusion
environment by adding the isolated wheel's site-packages to that test process;
both contributed to the implicit namespace. No shared environment install was changed.
The 450-run census and the evidence ZIP's bytes/CRC/per-file SHA-256 were verified.
The report's exact-10% boundary and failure censoring were independently checked.
Independent arithmetic from held/repeat summaries matched the report.

The full preregistered numerical experiment ran on CPU with single-thread BLAS/OpenMP
settings initialized before importing NumPy. No GPU or HF token was used.
Mac numerical and timing reproduction remains pending.