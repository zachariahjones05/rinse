"""Working with a result: exit status, weights, ESS, posterior summaries."""

import numpy as np

STATUS = {
    0: "hit max_iter before converging",
    1: "converged (L_max X < tol Z)",
    2: "ran out of draws (raise max_draws, or max_total if n_outside is large)",
    3: "stopped early: ln B can no longer reach log_b_crit (non-detection)",
    4: "all live points on one likelihood value (plateau at the peak); "
       "the remaining evidence L* X is included",
}


def status_text(result):
    """The exit status in words."""
    return STATUS.get(result.status, f"unknown status {result.status}")


def converged(result):
    """True for status 1 and 4 (the plateau exit, which MultiNest also treats
    as converged; a narrow peak on top of a plateau would be invisible, so
    check plateau_max).  Status 3 is a valid non-detection, not a converged
    evidence, and returns False."""
    return result.status in (1, 4)


def posterior_weights(result):
    """Normalised posterior weight of each draw."""
    lw = np.asarray(result.log_w)
    if lw.size == 0 or np.all(np.isnan(lw)):
        raise ValueError("no weights in this run (skip_ins=True skips the evidence pass)")
    w = np.exp(lw - lw.max())
    return w / w.sum()


def ess(result):
    """(Kish effective sample size, largest weight).

    An ESS of a few, or a max weight near 1, means the evidence rests on a
    handful of draws and its error bar is not to be trusted.  Compare log_Z
    with log_Z_ns as well: they share draws but not the estimator.
    """
    w = posterior_weights(result)
    return 1.0 / np.sum(w ** 2), float(w.max())


_NO_THETA = ("this run did not store theta (store_theta=False): pass theta=..., or "
             "column=transform_column and args=..., from make_transform(prior_transform, ndim)")


def _theta_for(result, theta, n):
    """The physical rows matching the weights (None if there are none); a
    row-count mismatch raises."""
    if theta is None:
        theta = np.asarray(result.theta)
        if theta.shape[0] == 0:
            return None
    theta = np.asarray(theta)
    if theta.shape[0] != n:
        raise ValueError(f"theta has {theta.shape[0]} rows but there are {n} draws; "
                         "build it from result.u")
    return theta


def summary(result, names=None, quantiles=(0.16, 0.5, 0.84), theta=None, column=None,
            args=None):
    """Weighted mean, sd and quantiles of each parameter, as a dict.

    Give `theta` (N x ndim) or `column` (from `make_transform`) with `args`;
    the `column` route holds one parameter at a time.
    """
    w = posterior_weights(result)
    u = np.asarray(result.u)
    theta = _theta_for(result, theta, len(w))
    if theta is None and column is None:
        raise ValueError(_NO_THETA)

    # drop zero-weight rows first: their theta may be inf, and 0 * inf = nan
    keep = w > 0.0
    if not np.all(keep):
        w = w[keep] / w[keep].sum()
        u = u[keep]
        if theta is not None:
            theta = theta[keep]

    out = {}
    for d in range(u.shape[1]):
        x = theta[:, d] if theta is not None else column(u, args, d)
        mean = np.sum(w * x)
        sd = np.sqrt(max(np.sum(w * (x - mean) ** 2), 0.0))
        order = np.argsort(x)
        cdf = np.cumsum(w[order])
        cdf /= cdf[-1]
        qs = np.interp(quantiles, cdf, x[order])
        key = names[d] if names is not None else f"p{d}"
        out[key] = dict(mean=mean, sd=sd, **{f"q{int(100 * q)}": v for q, v in zip(quantiles, qs)})
    return out


def resample_equal(result, size=None, rng=None, theta=None):
    """(equal-weight posterior samples, ESS).  `size` defaults to the ESS.

    Needs theta: from a store_theta run, or passed in (see `make_transform`).
    """
    w = posterior_weights(result)
    n_eff = 1.0 / np.sum(w ** 2)
    if size is None:
        size = int(n_eff)
    theta = _theta_for(result, theta, len(w))
    if theta is None:
        raise ValueError(_NO_THETA)
    rng = np.random.default_rng() if rng is None else rng
    idx = rng.choice(len(w), size=size, p=w)
    return theta[idx], n_eff
