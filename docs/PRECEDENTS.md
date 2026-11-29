# Precedents and mathematical scope

PrimeLens tests one intervention: bounded, structure-weighted modulation of a
positive-definite optimization metric. Dense matrix preconditioning,
curvature approximations, damping, and changing optimization bases are
established methods. The references below do not establish novelty or a
prime-specific benefit for this proposal.

| Method | Relevant established mechanism | Distinction for this experiment |
| --- | --- | --- |
| [Adam](https://arxiv.org/abs/1412.6980) | Bias-corrected first and elementwise second gradient moments. | The baseline uses pure Adam, weight decay zero, with `sqrt(v_hat) + epsilon`. These moments are not an exact Hessian. |
| [Shampoo](https://arxiv.org/abs/1802.09568) | Gradient outer-product statistics along tensor dimensions; the original matrix update uses left and right inverse fourth roots. | Non-diagonal structured preconditioning is prior art. PrimeLens's tiny dense solve is not a scalable Shampoo implementation. |
| [K-FAC](https://arxiv.org/abs/1503.05671) | Kronecker-factored approximations to Fisher blocks, with damping and step-size treatment. | Fisher, Gauss-Newton, and exact Hessian geometry are different objects. The nonlinear toy explicitly uses Gauss-Newton geometry. |
| [SOAP](https://arxiv.org/abs/2409.11321) | AdamW in a Shampoo-derived changing eigenbasis, with basis refreshes less frequent than moment updates. | Stale geometry and scalar-step matching have existing context. SOAP's large-model results cannot be treated as matched toy baselines. |

These are primary papers. Their reported model-scale results depend on their
datasets, model capacities, precision, hardware, schedules, and tuning budgets.
The registered toy screen measures its own matched Adam baseline instead of
comparing unrelated headline numbers.

## Metric and solve

For symmetric `S` and SPD `B`, define

```text
M = B^(1/2) exp(alpha S) B^(1/2)
M^-1 = B^(-1/2) exp(-alpha S) B^(-1/2)
d = M^-1 g
```

The inverse identity holds without assuming that `B` and `S` commute.
A symmetric eigendecomposition supplies the matrix square roots and
exponential in the small dense float64 prototype.

The protocol adds damping
`1e-5 * max(lambda_max(raw_curvature), 1e-10) * I`, then clips the
eigenvalues of `B` to `[1e-10, 1e6]`. These safeguards are part of the
experimental definition, not hidden implementation choices. Floor hits and
fallbacks must be recorded.

The centered modulation is normalized by its Frobenius norm, with a
`1e-12` floor. Consequently `||S||_2 <= 1` and

```text
exp(-|alpha|) B <= M <= exp(|alpha|) B.
```

For nonzero `g`, `g^T M^-1 g > 0`, so `-d` is a descent direction.
This is a local directional statement; a finite step can still increase loss.
If `trace(S)=0`, the determinant is preserved mathematically:
`det(M)=det(B)`. Neither determinant preservation nor centering fixes the
effective scalar step.

## Structure, clock, and scalar control

The consumer Jacobian pulls a direction back to the parameter coordinates.
For scalar consumer anchor `z_i`, the prototype uses normalized
`J_i^T`. This is a declared toy simplification; its geometry is not an
Aleph anchor bank. In the tanh least-squares task, normalized pullbacks are
fixed A-row directions away from saturation.

Prime frequencies enter only through `log(prime[id_i])`. They do not
supply curvature, prove a connection to zeta zeros, or establish a physical
interpretation. Phase offsets and IDs are seeded independently of task data.
Anchor relabeling must carry the IDs and phase assignments with the anchors.

The nonprime control preserves bandwidth, mean frequency, and squared norm.
The same Frobenius-normalization rule matches modulation amplitude but not
necessarily the eigenvalue spectrum; the spectral norms are reported.

The effective scalar-step control is

```text
d_lens = B^-1 g
c = (g^T M^-1 g) / (g^T B^-1 g)
d_scalar = c * d_lens
```

for nonzero gradients. It matches the proposed step's predicted linear
improvement while retaining the Lens direction. Its full PrimeLens calculation
is charged to timing. It tests whether an apparent gain can be explained by
effective step size rather than a useful directional change.

## Reading the result

The [protocol](../protocols/2026-11-29-toys-v1.md) is the authority for evaluation.
The exact-Hessian quadratic is an apparatus test. A successful nonlinear toy
does not establish neural-network superiority. A failed numerical instrument is
inconclusive; a working instrument with a failed contrast limits the tested
mechanism and configuration. A revision needs its own preregistration and fresh
held seeds.

The package preserves update curves, elapsed-time curves, final parameters,
evaluation counts, metric and solver costs, and failed trials. Timing includes
all required optimizer work; it excludes shared data generation and result-file
serialization only at the per-run level, with complete phase wall time recorded
separately.
