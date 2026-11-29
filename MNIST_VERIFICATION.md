# MNIST v3 verification

Windows experiment source: 0e06dc41abda4c268f63302bc160d63135991464.

- A separate project venv installed the noneditable experimental wheel. Its
  Python module CLI ran preparation, profile, pilot, tune, evaluate and repeat
  from outside the checkout. The original v2 environment and wheel were preserved.
- 78 installed-wheel tests passed in 3.46s. New checks cover dense/reduced
  forward/gradient/Fisher/action/update equivalence, stale geometry, complement
  action, duplicate probes, five-step trajectories and adversarial Scalar gradients.
- The Windows profile collector repair passed five targeted closed-pipe/partial
  report checks. The completed rerun passed all three representative1570/64
  dense/reduced comparisons, max absolute error6.52e-12.
- Eighteen synthesized analysis checks passed before held reporting. An independent
  read-only calculation matched all final censored gates and paired quality values.
- All12 pilot,72 tuning,30 held and12 repeat runs completed. All selected rates
  were interior. Test data was absent until source/config/selection lock validation.
- All126 checkpoint files passed SHA/CRC/numeric-only checks. Every held/repeat
  final state and every produced target state (49 states) reloaded to its recorded
  test metrics within1e-10. All hidden layers changed.
- The5,560,802-byte public ZIP has39 verified original files; weights and images
  are excluded. Original science JSON bytes and their locks are preserved.
- Final reporting-wheel implementation digest matches the experiment digest
  d17e7af57437b5452b423a83ae1c5fc78785af73be229e60cfc4b834cb30c668.

The experiment demonstrates no supported Lens/PrimeLens gain on this bed.
Geometry targets remain censored, and endpoint quality versus Adam fails.
Mac v3 replication, a Rust port and any miniature LM remain unverified/not run.
See [handoff](MNIST_HANDOFF.md) for exact provenance, commands and artifact census.
