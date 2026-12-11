"""rinse: Rapid Importance Nested Sampler for Exploration.

Importance nested sampling (INS) for Bayesian evidence and posteriors.  A
MultiNest-style multi-ellipsoidal nested sampler that keeps every draw and
uses them all as one importance sample.  When tuned to the problem, evidences
are about an order of magnitude more accurate than vanilla nested sampling at
no extra likelihood cost.  Everything is compiled with numba and cached on disk.

Example
-------
>>> import numba as nb, numpy as np
>>> from rinse import make_sampler
>>>
>>> @nb.njit
... def loglike(theta, args):
...     x, y, sigma = args
...     r = (y - theta[0] * np.sin(2 * np.pi * x / theta[1] + theta[2])) / sigma
...     return -0.5 * np.sum(r * r)
>>>
>>> @nb.njit
... def prior_transform(u, theta, args):
...     theta[0] = 0.05 * u[0]                      # A ~ U(0, 0.05)
...     theta[1] = 10.0 * 200.0 ** u[1]             # P ~ log-uniform(10, 2000)
...     theta[2] = 2 * np.pi * u[2]                 # phase ~ U(0, 2 pi)
>>>
>>> sampler = make_sampler(loglike, prior_transform, ndim=3)   # build once, reuse
>>> res = sampler((x, y, sigma))
>>> res.log_Z, res.log_Z_err_strat

Conventions
-----------
* Sampling is on the unit cube; `prior_transform` defines the prior, so
  Z = int L(theta(u)) du.
* `loglike` returns ln L; -inf excludes a point (it stays in the estimate
  with zero weight).
* `args` is passed unchanged to both functions.  A tuple of arrays lets one
  compiled sampler serve every dataset of the same shapes and dtypes.  Pass
  ``np.empty(0)`` if there is nothing to pass.

See README.md for the file layout.

References
----------
rinse builds on the methods of MultiNest:

* Feroz & Hobson 2008, MNRAS 384, 449 (arXiv:0704.3704)
* Feroz, Hobson & Bridges 2009, MNRAS 398, 1601 (arXiv:0809.3437)
* Feroz, Hobson, Cameron & Pettitt 2019, OJAp 2 (arXiv:1306.2144)
"""

try:
    from ._version import __version__
except ImportError:  # pragma: no cover - only when not installed
    __version__ = "0.0.0+unknown"

from .analysis import (STATUS, converged, ess, posterior_weights, resample_equal, status_text,
                       summary)
from .result import RinseResult
from .sampler import RUN_OPTIONS, Sampler, make_sampler, make_transform

__all__ = ["__version__", "make_sampler", "make_transform", "Sampler", "RinseResult", "RUN_OPTIONS",
           "STATUS", "status_text", "converged", "posterior_weights", "ess", "summary",
           "resample_equal"]
