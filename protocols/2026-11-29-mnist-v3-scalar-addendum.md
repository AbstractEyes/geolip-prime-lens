# MNIST v3 preflight addendum: Scalar sensitivity

Date: 2026-11-29. Registered before any MNIST pilot, tuning or official-test read.
The independent Mac v2 replay matched all decisions and five method trajectories,
but Scalar drifted materially on seed404. Its cause is not isolated; this is not
evidence that a particular normalization floor caused the drift. V2 is unchanged.

V3 preserves the exact Scalar rule: numerator=g^T d_prime, denominator=g^T d_lens,
multiplier=numerator/denominator, update=multiplier*d_lens. Both metric directions
use the same damped base. An exactly zero gradient returns zero. There is no added
denominator floor. A nonzero gradient with underflowed/nonpositive/nonfinite
predicted decrease fails explicitly; it is not assigned a successful target time.

Synthetic preflight adds tiny-gradient, underflow, zero-gradient and short-trajectory
dense/reduced comparisons. Every Scalar step records numerator, denominator, ratio,
stable gradient norm, zero rule and normalization-floor counts; full diagnostics
and per-run summaries retain sensitivity evidence. These diagnostic additions do
not alter the optimizer. A future numerical change would need a separate revision.

The exact fixed-probe span reduction in the main protocol independently matches
the engineering option supplied after that protocol was written. The output block
uses the full90-dimensional space; no fixed moving-feature basis is assumed.
Primary matrix-function context: Fasi, Higham and Liu (2022), Theorem1.1:
https://eprints.maths.manchester.ac.uk/2842/1/fhl22.pdf

Published dataset checksums were verified in the official torchvision source blob
cfa4711834cbb1f9975b71d61bce0a46fed05e11. Real data will be checked locally against
those four MD5s and independently recorded SHA-256 values.
