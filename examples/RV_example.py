import marimo

__generated_with = "0.23.10"
app = marimo.App(width="medium")


@app.cell
def _():
    import time

    import corner
    import marimo as mo
    import matplotlib.pyplot as plt
    import numba as nb
    import numpy as np
    from astropy import constants as const
    from astropy.table import Table
    from astropy.timeseries import LombScargle

    import rinse

    return LombScargle, Table, const, corner, mo, nb, np, plt, rinse, time


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Fitting a radial-velocity orbit: HD 330075

    A planet and its star orbit their common centre of mass, so the star's velocity along
    our line of sight moves periodically. For a Keplerian orbit

    $$v(t) = \gamma + K\left[\cos(\nu(t) + \omega) + e\cos\omega\right],$$

    where $K$ is the semi-amplitude, $e$ the eccentricity, $\omega$ the argument of
    periastron, $\gamma$ the systemic velocity, and the true anomaly $\nu(t)$ follows
    from Kepler's equation $M = E - e\sin E$ with mean anomaly $M = 2\pi t / P + M_0$.

    The data are 21 HARPS velocities of HD 330075 from Pepe et al. (2004), taken from the
    NASA Exoplanet Archive. This notebook fits a one-planet Keplerian with rinse, starting
    from a wide prior on the period, and compares its evidence with a no-planet model.
    """)
    return


@app.cell
def _(Table, mo, np):
    T_REF = 2453000.0  # JD; times are measured from here, between the two runs

    _tab = Table.read(mo.notebook_dir() / "data" / "UID_0077517_RVC_001.tbl", format="ipac")
    t = np.asarray(_tab["JD"], dtype=np.float64) - T_REF
    rv = np.asarray(_tab["Radial_Velocity"], dtype=np.float64)
    rv_err = np.asarray(_tab["Radial_Velocity_Uncertainty"], dtype=np.float64)

    # Passed unchanged to loglike and prior_transform.
    args = (t, rv, rv_err)
    return T_REF, args, rv, rv_err, t


@app.cell
def _(T_REF, mo, np, plt, rv, rv_err, t):
    _i = int(np.argmax(np.diff(t))) + 1  # first point of the second run
    _fig, _axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for _ax, _sl in zip(_axes, (slice(0, _i), slice(_i, None))):
        _ax.errorbar(t[_sl], rv[_sl], yerr=rv_err[_sl], fmt="o", ms=3, capsize=2, color="k")
        _ax.set_xlabel(f"JD − {T_REF:.0f} [d]")
    _axes[0].set_ylabel("radial velocity [m/s]")
    _fig.tight_layout()
    mo.vstack([
        mo.md(f"{t.size} velocities in two runs {t[_i] - t[_i - 1]:.0f} days apart; "
              f"median uncertainty {np.median(rv_err):.1f} m/s."),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A quick look: the periodogram

    A Lomb–Scargle periodogram over the same period range as the prior below shows where
    the likelihood has its peaks. With two short runs half a year apart, each true period
    comes with a comb of aliases, and nightly sampling adds aliases near one day. rinse
    does not use the periodogram; it is only a check on what the sampler has to find.
    """)
    return


@app.cell
def _(LombScargle, np, plt, rv, rv_err, t):
    _freq = np.linspace(1.0 / 100.0, 1.0, 50_000)  # frequencies 0.01-1 per day, as in the prior
    _power = LombScargle(t, rv, rv_err).power(_freq)
    P_LS = 1.0 / _freq[np.argmax(_power)]

    _fig, _ax = plt.subplots(figsize=(8, 3))
    _ax.semilogx(1.0 / _freq, _power, color="k", lw=0.7)
    _ax.axvline(P_LS, color="C3", ls="--", lw=1, label=f"highest peak: {P_LS:.4f} d")
    _ax.set_xlabel("period [d]")
    _ax.set_ylabel("Lomb–Scargle power")
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _fig
    return (P_LS,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Parameters and prior

    | parameter | meaning | prior |
    |---|---|---|
    | $P$ | orbital period [d] | $1/P \sim U(0.01, 1)\ \mathrm{d^{-1}}$, i.e. $1 \le P \le 100$ d |
    | $K$ | semi-amplitude [m/s] | $U(0, 500)$ |
    | $\lambda_0$ | mean longitude $M_0 + \omega$ at the reference time | $U(0, 2\pi)$, periodic |
    | $h = \sqrt{e}\cos\omega$ | | $U(-1, 1)$, with $e < 1$ |
    | $k = \sqrt{e}\sin\omega$ | | $U(-1, 1)$, with $e < 1$ |
    | $\gamma$ | systemic velocity [m/s] | $U(61000, 61600)$ |
    | $s$ | jitter added in quadrature to the errors [m/s] | log-uniform(0.01, 100) |

    The period is sampled uniformly in frequency. Every likelihood peak, the true one and
    each alias, then has the same width in the sampled coordinate, about $1/T$ for a
    baseline $T$, and the peaks are evenly spaced. In $\log P$ the same peaks would
    narrow towards short periods, in proportion to $P$.

    The phase is the mean longitude rather than the mean anomaly. For a near-circular
    orbit $\omega$ and $M_0$ are each poorly defined but their sum is not, so this keeps
    the posterior compact instead of a thin diagonal band. $\lambda_0$ covers a full turn
    and is passed to rinse as a periodic dimension, so a mode across $0 = 2\pi$ is one
    region rather than two halves.

    Sampling $(h, k)$ makes the prior uniform in both $e$ and $\omega$ and avoids the
    pile-up at $e = 0$ where $\omega$ is undefined. Draws with $e \ge 1$ get
    $\ln L = -\infty$, which leaves them in the estimate with zero weight. rinse integrates
    over the unit cube, so the planet model's $\ln Z$ includes the factor $\pi/4$ for the
    excluded corners; it is removed before the Bayes factor below.

    The likelihood is Gaussian, with the jitter fitted:

    $$
    \ln L = -\frac{1}{2}\sum_i\left[\frac{(v_i - m_i)^2}{\sigma_i^2 + s^2} + \ln 2\pi(\sigma_i^2 + s^2)\right]
    $$

    The no-planet model keeps only $\gamma$ and $s$, with the same priors.
    """)
    return


@app.cell
def _(nb, np):
    PARAM_NAMES = ["P", "K", "lambda0", "h", "k", "gamma", "jitter"]

    @nb.njit()
    def true_anomaly(M, e):
        """Solve Kepler's equation by Newton's method; returns the true anomaly."""
        M = np.mod(M + np.pi, 2.0 * np.pi) - np.pi
        E = M + 0.85 * e * np.sign(np.sin(M))  # Danby's starting point, safe for e < 1
        for _ in range(50):
            dE = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
            E -= dE
            if abs(dE) < 1e-12:
                break
        return 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(0.5 * E),
                                np.sqrt(1.0 - e) * np.cos(0.5 * E))

    @nb.njit()
    def rv_model(theta, t):
        """Keplerian velocity at times t for theta = (P, K, lambda0, h, k, gamma, ...)."""
        P, K, lam, h, k, gamma = theta[0], theta[1], theta[2], theta[3], theta[4], theta[5]
        e = h * h + k * k
        w = np.arctan2(k, h)
        M0 = lam - w
        out = np.empty(t.size)
        for i in range(t.size):
            nu = true_anomaly(2.0 * np.pi * t[i] / P + M0, e)
            out[i] = gamma + K * (np.cos(nu + w) + e * np.cos(w))
        return out

    @nb.njit()
    def gaussian_log_l(y, yerr, model, jitter):
        s2 = jitter * jitter
        ll = 0.0
        for i in range(y.size):
            var = yerr[i] * yerr[i] + s2
            r = y[i] - model[i]
            ll -= 0.5 * (r * r / var + np.log(2.0 * np.pi * var))
        return ll

    # --- one-planet model ---------------------------------------------------------------
    @nb.njit()
    def prior_transform(u, theta, args):
        theta[0] = 1.0 / (0.01 + 0.99 * u[0])  # P [d]; frequency 1/P ~ U(0.01, 1) per day
        theta[1] = 500.0 * u[1]  # K [m/s]
        theta[2] = 2.0 * np.pi * u[2]  # lambda0, periodic
        theta[3] = 2.0 * u[3] - 1.0  # h = sqrt(e) cos w
        theta[4] = 2.0 * u[4] - 1.0  # k = sqrt(e) sin w
        theta[5] = 61000.0 + 600.0 * u[5]  # gamma [m/s]
        theta[6] = 0.01 * 1e4 ** u[6]  # jitter [m/s], log-uniform(0.01, 100)

    @nb.njit()
    def loglike(theta, args):
        t, y, yerr = args
        if theta[3] * theta[3] + theta[4] * theta[4] >= 1.0:
            return -np.inf  # e >= 1: not a bound orbit
        return gaussian_log_l(y, yerr, rv_model(theta, t), theta[6])

    # --- no-planet model: constant velocity plus jitter --------------------------------
    @nb.njit()
    def prior_transform0(u, theta, args):
        theta[0] = 61000.0 + 600.0 * u[0]  # gamma [m/s]
        theta[1] = 0.01 * 1e4 ** u[1]  # jitter [m/s]

    @nb.njit()
    def loglike0(theta, args):
        t, y, yerr = args
        return gaussian_log_l(y, yerr, np.full(y.size, theta[0]), theta[1])

    return (
        PARAM_NAMES,
        loglike,
        loglike0,
        prior_transform,
        prior_transform0,
        rv_model,
        true_anomaly,
    )


@app.cell
def _(args, loglike, mo, np, prior_transform, time, true_anomaly):
    # Kepler solver check: E - e sin E = M for a spread of e and M.
    _worst = 0.0
    for _e in (0.0, 0.3, 0.7, 0.95, 0.999):
        for _M in np.linspace(-np.pi, np.pi, 41):
            _nu = true_anomaly(_M, _e)
            _E = 2.0 * np.arctan2(np.sqrt(1 - _e) * np.sin(_nu / 2), np.sqrt(1 + _e) * np.cos(_nu / 2))
            _r = (_E - _e * np.sin(_E) - _M + np.pi) % (2 * np.pi) - np.pi
            _worst = max(_worst, abs(_r))

    _theta = np.empty(7)
    prior_transform(np.full(7, 0.5), _theta, args)
    loglike(_theta, args)  # compile
    _n = 20000
    _t0 = time.perf_counter()
    for _ in range(_n):
        loglike(_theta, args)
    _us = (time.perf_counter() - _t0) / _n * 1e6
    mo.md(f"""
    | check | result |
    |---|---|
    | largest Kepler-equation residual, e up to 0.999 | {_worst:.1e} |
    | one likelihood call, from Python | {_us:.2f} µs |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Running rinse

    The likelihood is fully compiled, so no `objmode` is needed. The frequency prior holds
    about $0.99\,T \approx 200$ resolution elements while the posterior peak fills one,
    and aliases make the likelihood multimodal. Two samplers are built: one for the
    planet model and one for the constant-velocity model.
    """)
    return


@app.cell
def _(args, loglike, loglike0, prior_transform, prior_transform0, rinse):
    N_LIVE = 200
    F = 0.1

    sampler = rinse.make_sampler(loglike, prior_transform, ndim=7, periodic=[2])
    sampler0 = rinse.make_sampler(loglike0, prior_transform0, ndim=2)
    sampler.warm(args)
    sampler0.warm(args)
    return F, N_LIVE, sampler, sampler0


@app.cell
def _(F, N_LIVE, args, mo, np, rinse, sampler, sampler0, time):
    _t0 = time.perf_counter()
    res = sampler(args, n_live=N_LIVE, f=F, store_theta=True, max_draws=2_000_000)
    wall = time.perf_counter() - _t0

    _t0 = time.perf_counter()
    res0 = sampler0(args, n_live=N_LIVE)
    wall0 = time.perf_counter() - _t0

    _ess, _wmax = rinse.ess(res)
    _log_z1 = res.log_Z - np.log(np.pi / 4.0)  # prior normalised over the disc e < 1
    _ln_b = _log_z1 - res0.log_Z
    _ln_b_err = np.hypot(res.log_Z_err_strat, res0.log_Z_err_strat)
    mo.md(
        f"**Status (planet):** {rinse.status_text(res)}  \n"
        f"**Status (no planet):** {rinse.status_text(res0)}\n\n"
        "| model | ln Z, importance estimate | ln Z, nested-sampling estimate "
        "| likelihood calls | wall time |\n|---|---|---|---|---|\n"
        f"| one planet | **{_log_z1:.3f} ± {res.log_Z_err_strat:.3f}** | "
        f"{res.log_Z_ns - np.log(np.pi / 4.0):.3f} | {res.n_like:,} | {wall:.2f} s |\n"
        f"| no planet | **{res0.log_Z:.3f} ± {res0.log_Z_err_strat:.3f}** | "
        f"{res0.log_Z_ns:.3f} | {res0.n_like:,} | {wall0:.2f} s |\n\n"
        f"Bayes factor for the planet: **ln B = {_ln_b:.2f} ± {_ln_b_err:.2f}**. "
        f"Information H = {res.H_ns:.1f} nats; effective sample size {_ess:,.0f} "
        f"(largest weight {_wmax:.2e}). The planet model's ln Z above has "
        "ln(4/π) added back for the corners of the $(h, k)$ square excluded by $e < 1$."
    )
    return (res,)


@app.cell
def _(PARAM_NAMES, const, mo, np, res, rinse):
    M_STAR = 0.95  # stellar mass [M_sun], assumed for m sin i; change to taste

    post_samples, _ = rinse.resample_equal(res, rng=np.random.default_rng(1), size=10_000)

    _s = rinse.summary(res, names=PARAM_NAMES)
    _labels = {"P": "$P$ [d]", "K": "$K$ [m/s]", "lambda0": r"$\lambda_0$ [deg]",
               "h": r"$\sqrt{e}\cos\omega$", "k": r"$\sqrt{e}\sin\omega$",
               "gamma": r"$\gamma$ [m/s]", "jitter": "$s$ [m/s]"}
    _rows = []
    for _k in PARAM_NAMES:
        _m, _sd = _s[_k]["mean"], _s[_k]["sd"]
        if _k == "lambda0":  # periodic: circular mean, spread about it
            _lam = post_samples[:, 2]
            _c = np.angle(np.mean(np.exp(1j * _lam)))
            _m = np.degrees(_c) % 360
            _sd = np.degrees(np.std(np.angle(np.exp(1j * (_lam - _c)))))
        _rows.append(f"| {_labels[_k]} | {_m:.7g} ± {_sd:.2g} |")

    # Derived quantities from the equal-weight samples.
    _P, _K, _h, _kk = post_samples[:, 0], post_samples[:, 1], post_samples[:, 3], post_samples[:, 4]
    _e = _h**2 + _kk**2
    _msini = (_K * np.sqrt(1 - _e**2)
              * (_P * 86400.0 * (M_STAR * const.M_sun.value) ** 2 / (2 * np.pi * const.G.value))
              ** (1 / 3) / const.M_jup.value)  # m << M_star
    _e16, _e50, _e84, _e95 = np.percentile(_e, [16, 50, 84, 95])
    _rows.append(f"| $e$ (derived) | median {_e50:.3f} (+{_e84 - _e50:.3f} / −{_e50 - _e16:.3f}), "
                 f"95% upper limit {_e95:.3f} |")
    _rows.append(f"| $m \\sin i$ [$M_J$] (derived, $M_*$ = {M_STAR} $M_\\odot$) | "
                 f"{_msini.mean():.4g} ± {_msini.std():.2g} |")
    mo.md(
        "## Posterior\n\n| parameter | mean ± sd |\n|---|---|\n" + "\n".join(_rows) + "\n\n"
        "For a near-circular orbit $\\omega$ is poorly constrained, so it is not listed; "
        "$e$ is quoted as percentiles because its posterior is one-sided near zero."
    )
    return (post_samples,)


@app.cell
def _(np, plt, post_samples, res, rv, rv_err, rv_model, t):
    _best = res.theta[np.argmax(np.where(res.valid, res.log_l, -np.inf))]
    _P, _lam, _s = _best[0], _best[2], _best[6]

    # Phase is the mean longitude of the best fit, so phase 0 is lambda = 0.
    def _phase(tt):
        return np.mod((2 * np.pi * tt / _P + _lam) / (2 * np.pi), 1.0)

    _ph = np.linspace(0.0, 1.0, 400)
    _tt = (2 * np.pi * _ph - _lam) * _P / (2 * np.pi)  # one orbit, near the reference time

    _pick = post_samples[np.random.default_rng(2).choice(len(post_samples), 300)]
    _band = np.percentile([rv_model(_th, _tt) for _th in _pick], [2.5, 16, 84, 97.5], axis=0)
    _bf_dense = rv_model(_best, _tt)
    _resid = rv - rv_model(_best, t)
    _err_tot = np.sqrt(rv_err**2 + _s**2)
    _chi2 = np.sum((_resid / _err_tot) ** 2)
    _gam = _best[5]

    _fig, (_ax, _axr) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1]})
    _ax.fill_between(_ph, _band[0] - _gam, _band[3] - _gam, color="C0", alpha=0.2,
                     label="95% posterior band")
    _ax.fill_between(_ph, _band[1] - _gam, _band[2] - _gam, color="C0", alpha=0.35,
                     label="68% posterior band")
    _ax.plot(_ph, _bf_dense - _gam, color="C0", lw=1.5, label="best fit")
    _ax.errorbar(_phase(t), rv - _gam, yerr=_err_tot, fmt="o", ms=3, capsize=2, color="k",
                 label="HARPS (errors include jitter)")
    _ax.set_ylabel(r"$v - \gamma$ [m/s]")
    _ax.set_title(f"best fit: P = {_P:.5f} d, $\\chi^2$ = {_chi2:.1f} for {t.size - 7} "
                  "degrees of freedom")
    _ax.legend(fontsize=8)
    _axr.errorbar(_phase(t), _resid, yerr=_err_tot, fmt="o", ms=3, capsize=2, color="k")
    _axr.axhline(0, color="C0")
    _axr.set_ylabel("residual [m/s]")
    _axr.set_xlabel("orbital phase (mean longitude / 2π)")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(P_LS, mo, np, post_samples):
    _P = post_samples[:, 0]
    mo.md(
        f"The posterior period is {np.median(_P):.5f} d; the highest periodogram peak was "
        f"{P_LS:.5f} d. {np.mean(np.abs(_P / np.median(_P) - 1) > 0.01):.1%} of the posterior "
        "mass lies more than 1% from the median period, i.e. on another alias."
    )
    return


@app.cell
def _(corner, np, plt, post_samples):
    _labels = [r"$P$ [d]", r"$K$ [m/s]", r"$\lambda_0$ [deg]", r"$\sqrt{e}\cos\omega$",
               r"$\sqrt{e}\sin\omega$", r"$\gamma$ [m/s]", r"$s$ [m/s]"]
    _x = post_samples.copy()
    # lambda0 is periodic: unwrap it around its circular mean so a mode at 0 = 360 deg is whole.
    _c = np.angle(np.mean(np.exp(1j * _x[:, 2])))
    _x[:, 2] = np.degrees(_c + np.angle(np.exp(1j * (_x[:, 2] - _c))))
    _fig = corner.corner(_x, labels=_labels, show_titles=True, title_fmt=".3g",
                         title_kwargs={"fontsize": 9}, label_kwargs={"fontsize": 10},
                         quantiles=[0.16, 0.5, 0.84], smooth=1)
    _fig.suptitle("rinse posterior, one-planet model", y=1.01)
    plt.gcf()
    return


if __name__ == "__main__":
    app.run()
