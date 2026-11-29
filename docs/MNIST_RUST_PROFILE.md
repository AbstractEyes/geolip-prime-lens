# MNIST exact-representation profile and Rust assessment

Synthetic CPU profile, 2026-11-29. Experiment source:
0e06dc41abda4c268f63302bc160d63135991464.
This is an implementation microbenchmark, not a training-quality comparison.

## Measured result

For the first incoming pair block (ambient1570, reduced64), three exact-action
comparisons averaged1.441679seconds dense and3.325900milliseconds reduced:433.47x.
Both exclude cached-base setup, which was measured separately. Maximum absolute
action difference was6.516565e-12 and relative L2 difference2.030815e-13.
The standalone reduced action matched production core exactly. All three passed.
The full orthogonal-complement action was retained; no gradient was projected away.
This ratio does not describe whole training or any gain over Adam.

| Native kernel | Shape | Mean milliseconds |
| --- | --- | ---: |
| Symmetric eigensolve | 64x64 | 0.521367 |
| Symmetric eigensolve | 90x90 | 0.975400 |
| Symmetric eigensolve | 1570x1570 | 697.522900 |
| GEMM | 256x784 times784x8 | 0.231746 |
| Weighted Gram, including weight assembly | 320x64 | 0.110115 |

Three synthetic20-update full-network PrimeLens trajectories averaged
262.293milliseconds, or13.115ms/update. Core eigensolves took59.477ms (22.68%);
core GEMM21.318ms (8.13%); assembly44.426ms; clock-labelled work40.388ms.
These nested microtimers overlap macro categories and must not all be added.
Full gradient29.835ms and metrics26.215ms are separate macro observations.

The clock-labelled timer includes Gaussian crowding, not just prime phases:
crowding was85.6% of _weights cumulative cProfile time. Initial clock construction
was1.251ms per trajectory, and elementwise exponential work was below1% of the
unprofiled loop. Computing primes is not the demonstrated dominant cost.

## Recommendation and limits

Use the exact representation change first. A full Rust rewrite is not supported
by this profile. Eigensolves/GEMM already execute in native numerical kernels.
Python-frame self time includes NumPy/BLAS/ufunc work hidden from cProfile; it
cannot be treated as a removable Python percentage or a predicted Rust speedup.
Equivalent batching/allocation changes could be measured separately, but no
Rust toolchain installation or Rust rewrite was performed in this experiment.

Windows10, Python3.11.4, float64, all detected native thread pools fixed at1.
Successful profile wall28.400seconds, peak333.598MiB. Raw samples, component
counts, cProfile tables and dense parity are retained in the metrics evidence.

The first profile attempt failed in Windows named-pipe result collection after
worker closure. Its failure record is retained. The repaired controller passed
five pipe/partial-output checks, then the fresh-directory profile completed.
The repair did not alter any numerical computation. No real dataset or official
test examples were accessed by either profile.
