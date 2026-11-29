# Classifier v2 verification

Date: 2026-11-29. Experiment source 8d545a4974dc246013e8c45611437d9864c1a98c.

- Built and installed a noneditable 0.2.0 wheel into a separate project venv.
  The venv reused existing system packages; it was not a dependency-isolated
  network install. No global package was changed.
- The installed wheel passed all 44 tests in 1.722 seconds with Python isolated
  mode and pytest importlib mode. Tests include all logit/loss finite differences,
  expected-label Fisher/GGN equivalence, Lens/direct block solve equivalence,
  prime/nonprime/scrambled cached metric parity, scalar predicted improvement,
  stationary gradients, and v1 rotation/relabel/SPD checks.
- The classifier CLI ran every phase through the installed package outside
  the checkout: 6 synthetic timing, 72 dev, 30 held and 12 repeat runs.
  All phases completed within budget; ten dev trials failed and are retained.
- Selection lock validation rejected tampered evidence. All final chosen rates
  were interior. No held result altered settings, model, source or protocol.
- Independent read-only recalculation matched every paired speed/quality gate.
  Seed 401 target counts and final test metrics reproduced exactly three times.
- All 120 numeric-only NPZ archives pass SHA-256 checks and safe loading. All 42
  held/repeat final and target states reproduce their recorded test metrics within
  1e-12 and have changed hidden-layer weights. No head-only substitution occurred.
- The public ZIP passes CRC and byte-for-byte per-file verification. All weights
  directories and every trained parameter payload are excluded. The wheel is
  code-only. Raw images, bearer data and private mind records were not published.

[Handoff](CLASSIFIER_HANDOFF.md) contains immutable provenance, commands, exact
artifact hashes and checkpoint census. [Report](reports/classifiers-v2/REPORT.md)
contains the null results, overhead and controls. Independent Mac classifier
replication is pending; no mini-LM, GPU/AMP or second classifier bed was run.
