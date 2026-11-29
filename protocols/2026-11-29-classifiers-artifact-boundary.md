# Classifier artifact boundary — 2026-11-29
Recorded before classifier evaluation. Final and first-target checkpoints are
retained locally for every run under the same preregistered rule, in numeric
NumPy NPZ archives loaded with allow_pickle=False. Each has model/config, run/seed,
split/source/protocol identity, paired metrics and SHA-256 metadata.
No trained weights or dataset payload are included in GitHub artifacts or uploaded
to Hugging Face in this stage. Public result archives omit weights/ and retain
their checksums for later authorized delivery. No scientific setting changes.