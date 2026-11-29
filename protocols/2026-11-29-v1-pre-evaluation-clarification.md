# Pre-evaluation clarification v1 — 2026-11-29
Saved before any benchmark output. The original protocol remains immutable.
Quadratic GD and PrimeLens-with-identity need rates below 2/lambda_max=0.0002;
the generic [.01,...,1] grid would be an invalid control. Use exactly six rates
[1e-6,3e-6,1e-5,3e-5,1e-4,1.5e-4] for those two quadratic cells only.
All other grids, seeds, gates and budgets remain as in the original protocol.
For the quadratic, curvature can be refreshed at the common 5-step schedule
even though it is constant; charge that work (an explicit dense baseline).
Phases use fixed integer seeds as preregistered, rather than name-derived CRC32.
An invalid input is refused. No automatic numerical fallback silently substitutes
another optimizer; the runner retains a failed row and its reason.