---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# A multivariate Gaussian

A standard first test for any nested sampler: a $d$-dimensional unit Gaussian
likelihood inside a wide uniform prior. The evidence is known analytically, so we
can check rinse's estimate against it.

With a uniform prior of width $w$ in each dimension, and the likelihood fully
contained in the prior,

$$
\ln \mathcal{Z} \approx -d \ln w .
$$

## The model

Both functions are compiled with numba. `prior_transform` writes the physical
parameters for a unit-cube point `u` into `theta` in place. Here there is no data,
so `args` is an empty array.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numba as nb
import numpy as np

import rinse

ndim = 3
width = 20.0


@nb.njit
def loglike(theta, args):
    return -0.5 * np.sum(theta * theta) - 0.5 * theta.size * np.log(2 * np.pi)


@nb.njit
def prior_transform(u, theta, args):
    for i in range(u.size):
        theta[i] = width * u[i] - width / 2


log_z_true = -ndim * np.log(width)
print(f"Analytic ln Z = {log_z_true:.4f}")
```

## Running the sampler

Build the sampler once and reuse it. The first call compiles it for this type of
`args` (numba caches the result on disk, so later sessions start fast).

```{code-cell} ipython3
sampler = rinse.make_sampler(loglike, prior_transform, ndim=ndim)
res = sampler(np.empty(0), seed=1, store_theta=True)

print(rinse.status_text(res))
print(f"rinse  ln Z = {res.log_Z:.4f} ± {res.log_Z_err_strat:.4f}")
print(f"NS     ln Z = {res.log_Z_ns:.4f} ± {res.log_Z_ns_err:.4f}")
print(f"truth  ln Z = {log_z_true:.4f}")
print(f"{res.n_like} likelihood calls, ESS = {rinse.ess(res)[0]:.0f}")
```

The importance estimate `log_Z` uses every draw, so its error bar is much
smaller than that of the plain nested-sampling estimate `log_Z_ns` from the same
run.

## The posterior

```{code-cell} ipython3
samples, _ = rinse.resample_equal(res, rng=np.random.default_rng(0))

fig, ax = plt.subplots(figsize=(5, 3.5))
ax.hist(samples[:, 0], bins=60, density=True, alpha=0.6, label="rinse posterior")
x = np.linspace(-4, 4, 200)
ax.plot(x, np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi), label="true marginal")
ax.set_xlim(-4, 4)
ax.set_xlabel(r"$\theta_1$")
ax.legend()
plt.show()
```
