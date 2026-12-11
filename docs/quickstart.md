# Quickstart

Nested sampling estimates the Bayesian evidence

$$
\mathcal{Z} = \int \mathcal{L}(\theta)\,\pi(\theta)\,\mathrm{d}\theta
= \int_{[0,1]^d} \mathcal{L}(\theta(u))\,\mathrm{d}u
$$

and produces posterior samples as a by-product. rinse keeps every draw it makes
and uses them all as one importance sample. When tuned to the problem, the
evidence comes out about ten times more accurate than vanilla nested sampling for
the same number of likelihood calls.

## Defining a model

You supply two numba-compiled functions:

`loglike(theta, args) -> float`
: Returns $\ln \mathcal{L}(\theta)$. Return `-inf` to exclude a point.

`prior_transform(u, theta, args) -> None`
: Writes the physical parameters for the unit-cube point `u` into `theta`, in
  place. This defines the prior.

`args` is passed unchanged to both. A tuple of arrays lets one compiled sampler
serve every dataset with the same shapes and dtypes; pass `np.empty(0)` if there
is nothing to pass.

```python
import numba as nb
import numpy as np
from rinse import make_sampler


@nb.njit
def loglike(theta, args):
    x, y, sigma = args
    r = (y - theta[0] * x - theta[1]) / sigma
    return -0.5 * np.sum(r * r)


@nb.njit
def prior_transform(u, theta, args):
    theta[0] = -5 + 10 * u[0]  # slope     ~ U(-5, 5)
    theta[1] = -5 + 10 * u[1]  # intercept ~ U(-5, 5)
```

## Running

```python
sampler = make_sampler(loglike, prior_transform, ndim=2)  # build once, reuse
res = sampler((x, y, sigma))

res.log_Z, res.log_Z_err_strat  # the evidence and its error
```

The first call compiles the sampler for that type of `args`. Call
`sampler.warm(args)` to pay for the compilation up front, and
`sampler.for_args(args)` for a version you can call from inside other `@njit`
code. Options such as `n_live` and `seed` are keyword arguments:
`help(make_sampler)` lists them all.

## What to report

- `log_Z` with `log_Z_err_strat`. The i.i.d. error `log_Z_err` is kept for
  comparison, but it overstates the error.
- `log_Z_ns` is the plain nested-sampling estimate from the same run: a looser,
  independent check.
- `ess(res)` near 1 means the evidence rests on a few draws.
- Check the exit status: `converged(res)` is true for status 1 and 4, and
  `status_text(res)` explains it.

Posterior summaries come from {func}`rinse.summary` and equal-weight samples from
{func}`rinse.resample_equal`. Both need the physical parameters: run with
`store_theta=True`, or rebuild them from `res.u` with {func}`rinse.make_transform`.

For complete, runnable problems see the {doc}`examples/index`.
