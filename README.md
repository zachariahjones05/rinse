<p align="center">
  <img src="logo.svg" alt="rinse logo" width="220">
</p>

# rinse: Rapid Importance Nested Sampler for Exploration

[![Tests](https://github.com/zachariahjones05/rinse/actions/workflows/tests.yml/badge.svg)](https://github.com/zachariahjones05/rinse/actions/workflows/tests.yml)
[![Docs](https://readthedocs.org/projects/rinse-ns/badge/?version=latest)](https://rinse-ns.readthedocs.io)

A MultiNest-style multi-ellipsoidal nested sampler that keeps every draw it
makes and uses them all as one importance sample. If properly tuned to your specific problem, the evidence comes out about
ten times more accurate than vanilla nested sampling, for the same number of
likelihood calls. Everything is compiled with numba and cached on disk for reuse in survey or data exploration-like tasks. As with MultiNest and other region nested samplers, some tuning of the
expansion factor, f, and the number of livepoints to your problem is still required. I am investigating more motivated parameters or fitting techniques to reduce the amount of tuning required.

## Install

```bash
pip install -e .
```

Requires numpy, scipy and numba (0.59 or later).

## Use

```python
import numba as nb, numpy as np
from rinse import make_sampler

@nb.njit
def loglike(theta, args):             # ln L
    x, y, sigma = args
    r = (y - theta[0] * x - theta[1]) / sigma
    return -0.5 * np.sum(r * r)

@nb.njit
def prior_transform(u, theta, args):  # unit cube -> parameters, in place
    theta[0] = -5 + 10 * u[0]
    theta[1] = -5 + 10 * u[1]

sampler = make_sampler(loglike, prior_transform, ndim=2)   # build once, reuse
_ = sampler.warm((x, y, sigma))       # optional: compile up front, ~1 min at times
res = sampler((x, y, sigma))

res.log_Z, res.log_Z_err_strat        # the evidence and its error
```

`help(make_sampler)` lists every option. The result fields are listed, with
comments, in `src/rinse/result.py`. Full documentation, with worked
examples, is at <https://rinse-ns.readthedocs.io>.

What to report:

- `log_Z` with `log_Z_err_strat`. The Eq. 20 error `log_Z_err` is kept for
  comparison, but it overstates the error.
- `log_Z_ns` is the plain nested-sampling estimate from the same run: a
  looser, independent check.
- `ess(res)` near 1 means the evidence rests on a few draws.
- Check `status`: `converged(res)` is true for status 1 and 4.

## Files

| File | What it holds | Edit here to change |
|---|---|---|
| `src/rinse/constants.py` | every tunable constant | split rules, default `min_size`, kernel switch-over |
| `src/rinse/ellipsoid.py` | volumes, containment, sampling, moments, overlap depth | single-ellipsoid geometry |
| `src/rinse/fit.py` | fitting one ellipsoid: covariance shrinkage, volume floor | how a cluster is bounded |
| `src/rinse/split.py` | k-means and quantile-cut split proposals | how a cluster is split |
| `src/rinse/merge.py` | joining ellipsoids that are better as one | when two ellipsoids are merged |
| `src/rinse/decompose.py` | the decomposition: split, prune, merge | the multi-ellipsoid bound |
| `src/rinse/replay.py` | rebuilding past bounds from the recorded history | replay bookkeeping |
| `src/rinse/evidence.py` | g(u) for every draw; evidence and error bars from weights | the estimator |
| `src/rinse/driver.py` | `run_core`: stage 0, the NS loop, evidence | the run itself |
| `src/rinse/sampler.py` | options table, compilation, `make_sampler` | adding/removing an option |
| `src/rinse/analysis.py` | status, weights, ESS, `summary`, `resample_equal` | post-processing |
| `src/rinse/result.py` | the `RinseResult` fields | result contents |
| `tests/test_rinse.py` | tests against problems with known evidence | — |
| `docs/` | the documentation site (Markdown, built with Sphinx) | see CONTRIBUTING.md |
| `docs/examples/` | example notebooks, run on every docs build | — |

To add an option: add a row to `RUN_OPTIONS` in `sampler.py`, and add the
same argument to `run_core` in `driver.py` at the same position.

## Editing

**Clear numba's cache after editing.** numba caches each compiled function
next to its source file. It does not notice changes in *other* files, so
after editing, say, `fit.py`, the cached `run_core` would still contain the
old fit. Delete the cache and let it recompile (about a minute):

```bash
find src/rinse -name '*.nbi' -delete -o -name '*.nbc' -delete
```

**Keep the bound deterministic.** The evidence pass can rebuild every past
decomposition from the recorded live-set history. So
`build_decomposition` must stay a pure function of (live set, f, X,
min_size): no random numbers and no state carried between calls. Each
rebuilt decomposition is checked against the recorded leaf count and volume,
and the run raises `RuntimeError` on a mismatch.

## Tests

```bash
pytest
```

The first run compiles for about a minute. After that the suite takes about
15 s.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setting up a development
environment, previewing the docs and adding examples.

## Citing

If you use rinse in your research, please cite it using the metadata in
[CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button).

rinse builds on the methods of MultiNest: the multi-ellipsoidal bound, the 1/q
acceptance of points in overlapping ellipsoids, and the importance nested
sampling evidence. Please cite the MultiNest papers as well:

- Feroz & Hobson (2008), *Multimodal nested sampling: an efficient and robust
  alternative to Markov Chain Monte Carlo methods for astronomical data analyses*,
  MNRAS 384, 449. [doi:10.1111/j.1365-2966.2007.12353.x](https://doi.org/10.1111/j.1365-2966.2007.12353.x),
  [arXiv:0704.3704](https://arxiv.org/abs/0704.3704)
- Feroz, Hobson & Bridges (2009), *MultiNest: an efficient and robust Bayesian
  inference tool for cosmology and particle physics*, MNRAS 398, 1601.
  [doi:10.1111/j.1365-2966.2009.14548.x](https://doi.org/10.1111/j.1365-2966.2009.14548.x),
  [arXiv:0809.3437](https://arxiv.org/abs/0809.3437)
- Feroz, Hobson, Cameron & Pettitt (2019), *Importance Nested Sampling and the
  MultiNest Algorithm*, The Open Journal of Astrophysics 2.
  [doi:10.21105/astro.1306.2144](https://doi.org/10.21105/astro.1306.2144),
  [arXiv:1306.2144](https://arxiv.org/abs/1306.2144)

rinse is a separate package, not the original MultiNest software.

## AI Disclosure

The development of this package was assisted by LLMs including the use of Anthropic's Claude Opus. This ranges from searching literature for solutions to problems and assisting in code optimisation and development. All code has been reviewed and approved by myself throughout development.

## Licence

rinse is released under the [MIT License](LICENSE).
