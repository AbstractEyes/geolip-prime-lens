# Post-hoc training-probe description

This descriptive check was added after the held results. It changes no registered
gate, setting or result. It tests the proposed saturation explanation using only
the same 32 training probes; it is not a causal intervention.

| Arm | Median initial incoming norm | Median final incoming norm | Median final mean absolute tanh | Median fraction abs >= .99 | Median fraction abs >= 1-1e-8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| adam | 3.9934997 | 28.679652 | 0.89194784 | 0.5703125 | 0.03515625 |
| lens | 3.9934997 | 13.085512 | 0.3595556 | 0.01953125 | 0 |
| prime | 3.9934997 | 13.087969 | 0.35946752 | 0.01953125 | 0 |
| nonprime | 3.9934997 | 13.088475 | 0.35952031 | 0.01953125 | 0 |
| scrambled | 3.9934997 | 13.087222 | 0.35946539 | 0.01953125 | 0 |
| scalar | 3.9934997 | 13.085564 | 0.3595552 | 0.01953125 | 0 |

These finite-probe summaries do not establish saturation as the cause of the
optimization shortfall. They do not measure every training example. The raw
per-run scalar descriptions are in posthoc-training-probes.json; no activations
or trained parameters are published.

Reconstruction uses the fixed probe indices in split.json. With the installed
MNIST Model and a safely loaded local final checkpoint:

    X, _ = data.batch(data.probes)
    _, hidden = model.forward(theta, X)
    incoming_norm = numpy.linalg.norm(theta[:6280])
    mean_abs = numpy.mean(numpy.abs(hidden))
    fraction_099 = numpy.mean(numpy.abs(hidden) >= .99)
    fraction_extreme = numpy.mean(numpy.abs(hidden) >= 1 - 1e-8)

Initial state uses model.init_params(seed + 110000). The global Scalar multiplier
staying near one is not evidence that every directional component vanished.
