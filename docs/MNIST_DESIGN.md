# MNIST v3 design and current state

This is a separately authorized continuation after the v2 classifier null.
The original v2 source and published wheel are preserved at
6de4f5eaf1687dfe525ea48af01e9bb1f0824155. Its independent Mac replay is separate.

The new namespace is geolip.prime_lens.mnist, with installed module entry point:

    python -I -m geolip.prime_lens.mnist.runner --help

The experimental build retains root distribution metadata version 0.2.0.
Experimental MNIST wheels live under a separate mnist-v3 artifact directory and
must be identified by immutable source and SHA-256, not version alone. Install
them in a fresh environment; do not replace the published v2 wheel or Mac setup.

Use Python3.11 and requirements-classifiers.txt. Build into dist/mnist-v3:

    python -m pip wheel --no-deps --no-build-isolation --wheel-dir dist/mnist-v3 .
    python -m venv .venv-mnist
    # Activate the new environment and install pinned dependencies.
    python -m pip install --no-deps dist/mnist-v3/geolip_prime_lens-0.2.0-py3-none-any.whl
    python -I -m pytest tests --import-mode=importlib -q

The fully trainable MLP has 784 inputs, eight tanh hidden units and ten outputs,
6,370 parameters. Four hidden pair blocks have ambient dimension1,570, but their
GGN and structural outer products lie in a fixed64-dimensional probe-input span.
No gradient component is discarded: the1,506-dimensional complement receives
the exact damped-curvature and centered-modulation action. Readout uses full90
coordinates, avoiding any assumption that its moving feature span is fixed.

Dense/reduced forward, gradients, metrics, inverse actions, parameter updates,
short trajectories, duplicate probes and Scalar edge cases are tested. The
first installed-wheel preflight passed78 tests in3.46seconds. This establishes
the tested float64 equivalence, not practical optimization superiority.

Protocol: protocols/2026-11-29-mnist-v3.md.
Scalar sensitivity addendum: protocols/2026-11-29-mnist-v3-scalar-addendum.md.
The official60,000 training IDX files have verified published MD5s and recorded
SHA-256 values. Training/dev are54,000/6,000; official10,000test remains sealed
until complete source/config/dev-selection validation. The pilot uses a declared
6,000 training subset and only timing to choose a common full-bed horizon.
That initial code checkpoint preceded accuracy runs. The completed results and
artifact hashes are now in MNIST_HANDOFF.md and reports/mnist-v3/REPORT.md.

All trained states remain local. Public artifacts contain only code, protocol,
metrics and hashes. No HF credentials or Hub writes are involved.
