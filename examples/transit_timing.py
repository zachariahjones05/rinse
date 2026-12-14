import marimo

__generated_with = "0.23.10"
app = marimo.App(width="medium")

with app.setup:
    import time
    from math import acos, pi

    import marimo as mo
    import matplotlib.pyplot as plt
    import numba as nb
    import numpy as np
    from pytransit import QuadraticModel
    from pytransit.models.numba.ma_quadratic_nb import quadratic_model_s

    import rinse

    plt.rcParams.update({
            "font.family": "serif",
            "font.size": 24,
            "axes.labelsize": 24,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 16,
            "text.usetex": True,
        })


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Transit timing with PyTransit

    A planet on a strictly periodic orbit transits at $T_n = T_0 + nP$. A second planet
    tugging on it shifts each transit a little early or late: transit-timing variations
    (TTVs). They show up in an O−C diagram, the observed mid-times minus those predicted by
    the best straight-line ephemeris.

    This notebook simulates eight transits of one planet with a sinusoidal TTV of a few
    minutes and fits them with rinse in two ways:

    - **linear ephemeris**: one $T_0$ and $P$ for all transits, plus the shared transit
      shape (8 parameters);
    - **free mid-times**: a separate mid-time for every transit, plus the same shape
      (14 parameters).

    The posterior of the second model gives the measured mid-times and the O−C diagram. The
    Bayes factor between the two says whether the timing variations are real.

    The light curves come from [PyTransit](https://github.com/hpparvi/PyTransit)
    (Parviainen 2015). Its quadratic limb-darkening model is a numba kernel, so the
    likelihood calls it directly inside compiled code, with no step back into Python.
    """)
    return


@app.cell
def _():
    # Reference ephemeris, as known before these observations (say from discovery).
    T_REF, P_REF = 0.0, 3.5  # days

    # Eight observed transits; epochs 3, 6 and 9 were missed.
    EPOCHS = np.array([0, 1, 2, 4, 5, 7, 8, 10])
    N_TR = EPOCHS.size

    # Injected orbit: a slightly different linear ephemeris plus a sinusoidal TTV.
    T0_TRUE, P_TRUE = 0.0004, 3.50021
    TTV_AMP, TTV_PERIOD, TTV_PHASE = 2.0 / 1440, 6.3, 0.7  # 3 minutes; super-period in epochs
    T_TRUE = T0_TRUE + P_TRUE * EPOCHS + TTV_AMP * np.sin(2 * np.pi * EPOCHS / TTV_PERIOD + TTV_PHASE)

    # Shared transit shape and noise.
    SHAPE_NAMES = ["rp", "a", "b", "q1", "q2", "log_sigma"]
    SHAPE_TRUE = np.array([0.1, 9.0, 0.4, 0.36, 0.3, np.log10(1e-3)])

    # 2-minute cadence, 0.4 days around each predicted transit.
    _win = np.arange(-0.2, 0.2, 2.0 / 1440)
    t = np.concatenate([T_REF + P_REF * _n + _win for _n in EPOCHS])
    lcids = np.repeat(np.arange(N_TR), _win.size).astype(np.int32)
    return (
        EPOCHS,
        N_TR,
        P_REF,
        P_TRUE,
        SHAPE_NAMES,
        SHAPE_TRUE,
        T0_TRUE,
        TTV_AMP,
        TTV_PERIOD,
        TTV_PHASE,
        T_REF,
        T_TRUE,
        lcids,
        t,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## PyTransit inside numba

    `QuadraticModel.set_data` sorts the points into light curves (`lcids`, one per transit
    here) and maps each light curve to an epoch (`epids`), which picks its mid-time from the
    `t0` array the model is given. Giving every transit its own epoch lets each one have its
    own mid-time. `set_data` also builds the bookkeeping arrays the kernel needs; they are
    packed into `args` once and passed to every call.

    `quadratic_model_s` is the numba kernel behind `QuadraticModel.evaluate`. Calling it
    from an `njit` function skips the Python-level argument checks and keeps rinse's whole
    loop compiled. The orbit is circular, with the period fixed at the reference value: over
    the few hours of a transit, the shape hardly depends on it.
    """)
    return


@app.cell
def _(N_TR, P_REF, lcids, t):
    _qm = QuadraticModel()
    _qm.set_data(t, lcids=lcids, epids=np.arange(N_TR))
    PT = (_qm.pbids, _qm.nsamples, _qm.exptimes, _qm.npb, _qm.ed, _qm.ld, _qm.le, _qm.kt, _qm.zt)
    EPIDS = _qm.epids.copy()

    @nb.njit()
    def model_flux(t, lcids, epids, pt, times, rp, a, b, q1, q2):
        """Quadratic limb-darkened light curve; transit k is centred on times[epids[k]]."""
        pbids, nsamples, exptimes, npb, ed, ld, le, kt, zt = pt
        sq = np.sqrt(q1)  # Kipping (2013): (q1, q2) -> quadratic (u1, u2)
        ldc = np.array([2.0 * sq * q2, sq * (1.0 - 2.0 * q2)])
        return quadratic_model_s(t, np.array([rp]), times, P_REF, a, acos(b / a), 0.0, 0.5 * pi, ldc,
                                 lcids, pbids, epids, nsamples, exptimes, npb, ed, ld, le, kt, zt, False)

    @nb.njit()
    def gauss_log_l(y, m, log_sigma):
        sigma = 10.0**log_sigma
        s = 0.0
        for j in range(y.size):
            r = (y[j] - m[j]) / sigma
            s += r * r
        return -0.5 * s - y.size * (np.log(sigma) + 0.5 * np.log(2.0 * np.pi))

    return EPIDS, PT, gauss_log_l, model_flux


@app.cell
def _(EPIDS, PT, SHAPE_TRUE, T_TRUE, lcids, model_flux, t):
    flux_true = model_flux(t, lcids, EPIDS, PT, T_TRUE, *SHAPE_TRUE[:5])
    flux_obs = flux_true + 10 ** SHAPE_TRUE[5] * np.random.default_rng(42).standard_normal(t.size)
    return flux_obs, flux_true


@app.cell
def _(
    EPOCHS,
    N_TR,
    P_REF,
    SHAPE_TRUE,
    T_REF,
    T_TRUE,
    flux_obs,
    flux_true,
    lcids,
    t,
):
    _fig, _axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, sharey=True)
    for _k, _ax in enumerate(_axes.flat):
        _m = lcids == _k
        _ref = T_REF + P_REF * EPOCHS[_k]
        _h = (t[_m] - _ref) * 24
        _ax.plot(_h, flux_obs[_m], "k.", ms=2)
        _ax.plot(_h, flux_true[_m], color="C3", lw=1.2)
        _ax.axvline(0, color="0.6", lw=0.8, ls="--")
        _ax.set_title(f"epoch {EPOCHS[_k]}: {(T_TRUE[_k] - _ref) * 1440:+.1f} min", fontsize=14)
    for _ax in _axes[1]:
        _ax.set_xlabel("hours from reference", fontsize=16)
    for _ax in _axes[:, 0]:
        _ax.set_ylabel("relative flux", fontsize=16)
    _fig.tight_layout()
    mo.vstack([
        mo.md(f"{N_TR} transits, {t.size} points at 2-minute cadence, white noise "
              f"$\\sigma$ = {10 ** SHAPE_TRUE[5] * 1e6:.0f} ppm, depth about "
              f"{SHAPE_TRUE[0] ** 2 * 1e6:.0f} ppm. Red: injected model. Titles: injected mid-time "
              "minus the reference ephemeris, which drifts because the true period differs slightly."),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Parameters and priors

    | parameter | model | meaning | prior | injected |
    |---|---|---|---|---|
    | $T_0$ | linear | mid-time of epoch 0 [d] | $U(-0.02, 0.02)$ | 0.0004 |
    | $P$ | linear | period [d] | $U(3.498, 3.502)$ | 3.50021 |
    | $T_n$ | free | mid-time of epoch $n$ [d] | $T_\mathrm{ref} + nP_\mathrm{ref} \pm 0.02$ | see above |
    | $R_p/R_*$ | both | radius ratio | $U(0.01, 0.3)$ | 0.1 |
    | $a/R_*$ | both | orbital distance in stellar radii | $U(2, 30)$ | 9 |
    | $b$ | both | impact parameter | $U(0, 1)$ | 0.4 |
    | $q_1, q_2$ | both | limb darkening (Kipping 2013) | $U(0, 1)$ each | 0.36, 0.3 |
    | $\log_{10}\sigma$ | both | white-noise level | $U(-4, -2)$ | $-3$ |

    Each free mid-time gets a uniform prior $\pm 0.02$ d ($\pm 29$ minutes) around the
    reference prediction. That width sets the Occam penalty of the free-times model: every
    mid-time costs roughly $\ln(\text{prior width} / \text{posterior width})$, about 3.5 nats
    here, so the Bayes factor below depends on it.
    """)
    return


@app.cell
def _(
    EPIDS,
    EPOCHS,
    PT,
    P_REF,
    T_REF,
    flux_obs,
    gauss_log_l,
    lcids,
    model_flux,
    t,
):
    T_HALF, P_HALF = 0.02, 0.002
    args = (t, flux_obs, lcids, EPIDS, PT, EPOCHS.astype(np.float64))

    @nb.njit()
    def _shape_prior(u, theta, i):
        theta[i] = 0.01 + 0.29 * u[i]  # rp
        theta[i + 1] = 2.0 + 28.0 * u[i + 1]  # a / R*
        theta[i + 2] = u[i + 2]  # b
        theta[i + 3] = u[i + 3]  # q1
        theta[i + 4] = u[i + 4]  # q2
        theta[i + 5] = -4.0 + 2.0 * u[i + 5]  # log10 sigma

    @nb.njit()
    def prior_free(u, theta, args):
        epochs = args[5]
        for k in range(epochs.size):
            theta[k] = T_REF + P_REF * epochs[k] + T_HALF * (2.0 * u[k] - 1.0)
        _shape_prior(u, theta, epochs.size)

    @nb.njit()
    def loglike_free(theta, args):
        t, y, lcids, epids, pt, epochs = args
        n = epochs.size
        m = model_flux(t, lcids, epids, pt, theta[:n].copy(), theta[n], theta[n + 1], theta[n + 2],
                       theta[n + 3], theta[n + 4])
        return gauss_log_l(y, m, theta[n + 5])

    @nb.njit()
    def prior_linear(u, theta, args):
        theta[0] = T_REF + T_HALF * (2.0 * u[0] - 1.0)  # T0
        theta[1] = P_REF + P_HALF * (2.0 * u[1] - 1.0)  # P
        _shape_prior(u, theta, 2)

    @nb.njit()
    def loglike_linear(theta, args):
        t, y, lcids, epids, pt, epochs = args
        times = theta[0] + theta[1] * epochs
        m = model_flux(t, lcids, epids, pt, times, theta[2], theta[3], theta[4], theta[5], theta[6])
        return gauss_log_l(y, m, theta[7])

    return args, loglike_free, loglike_linear, prior_free, prior_linear


@app.cell
def _(
    EPOCHS,
    N_TR,
    P_REF,
    P_TRUE,
    SHAPE_TRUE,
    T0_TRUE,
    T_TRUE,
    args,
    loglike_free,
    loglike_linear,
):
    _th_free = np.concatenate([T_TRUE, SHAPE_TRUE])
    _th_lin = np.concatenate([[T0_TRUE, P_TRUE], SHAPE_TRUE])

    # Timed from compiled code, as rinse calls it.
    @nb.njit()
    def _bench(theta, args, n):
        s = 0.0
        for _ in range(n):
            s += loglike_free(theta, args)
        return s

    _n = 2000
    _bench(_th_free, args, 2)
    _t0 = time.perf_counter()
    _bench(_th_free, args, _n)
    _us = (time.perf_counter() - _t0) / _n * 1e6

    # The same light curve through PyTransit's public Python interface, for comparison.
    _t, _y, _lcids, _epids = args[:4]
    _qm = QuadraticModel()
    _qm.set_data(_t, lcids=_lcids, epids=_epids)
    _sq = np.sqrt(SHAPE_TRUE[3])
    _ldc = [2 * _sq * SHAPE_TRUE[4], _sq * (1 - 2 * SHAPE_TRUE[4])]
    _inc = np.arccos(SHAPE_TRUE[2] / SHAPE_TRUE[1])

    def _python_log_l():
        _m = _qm.evaluate(SHAPE_TRUE[0], _ldc, T_TRUE, P_REF, SHAPE_TRUE[1], _inc, 0.0, 0.5 * np.pi)
        _s = 10 ** SHAPE_TRUE[5]
        _r = (_y - _m) / _s
        return -0.5 * _r @ _r - _y.size * (np.log(_s) + 0.5 * np.log(2 * np.pi))

    _python_log_l()
    _t0 = time.perf_counter()
    for _ in range(_n):
        _v = _python_log_l()
    _us_py = (time.perf_counter() - _t0) / _n * 1e6

    mo.md(f"""
    | check | result |
    |---|---|
    | ln L at the injected parameters, free mid-times | {loglike_free(_th_free, args):.2f} |
    | ln L at the injected linear ephemeris (no TTV) | {loglike_linear(_th_lin, args):.2f} |
    | same ln L through `QuadraticModel.evaluate` from Python | {_v:.2f} |
    | one call, `njit` likelihood inside compiled code ({args[0].size} points, {N_TR} transits) | {_us:.1f} µs |
    | one call, `QuadraticModel.evaluate` plus numpy, from Python | {_us_py:.1f} µs |

    Without the TTV the best ln L would be lower by about
    {loglike_free(_th_free, args) - loglike_linear(_th_lin, args):.0f}: the signal the linear
    ephemeris cannot follow. {EPOCHS.size} transits share one light-curve call.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Running rinse

    Every extra transit adds a parameter, and the information grows with it, so the
    free-times model gets more live points than a single transit would need and a higher cap
    on stored draws.
    """)
    return


@app.cell
def _(N_TR, args, loglike_free, loglike_linear, prior_free, prior_linear):
    N_LIVE = 50
    MAX_DRAWS = 5_000_000
    SEED = 1

    sampler_free = rinse.make_sampler(loglike_free, prior_free, ndim=N_TR + 6)
    sampler_linear = rinse.make_sampler(loglike_linear, prior_linear, ndim=8)
    _ = sampler_free.warm(args)
    _ = sampler_linear.warm(args)
    return MAX_DRAWS, N_LIVE, SEED, sampler_free, sampler_linear


@app.cell
def _(MAX_DRAWS, N_LIVE, SEED, args, sampler_free, sampler_linear):
    runs = {}
    for _name, _sampler in [("linear ephemeris", sampler_linear), ("free mid-times", sampler_free)]:
        _t0 = time.perf_counter()
        _r = _sampler(args, n_live=N_LIVE, seed=SEED, max_draws=MAX_DRAWS, store_theta=True)
        runs[_name] = (_r, time.perf_counter() - _t0)
        print(f"done in {time.perf_counter() - _t0:.2f}s")
    res_linear, res_free = runs["linear ephemeris"][0], runs["free mid-times"][0]
    return res_free, res_linear, runs


@app.cell
def _(N_TR, res_free, res_linear, runs):
    _rows = []
    for _name, (_r, _wall) in runs.items():
        _rows.append(f"| {_name} | {_r.theta.shape[1]} | **{_r.log_Z:.2f} ± {_r.log_Z_err_strat:.3f}** | "
                     f"{_r.log_Z_ns:.2f} | {_r.log_l[_r.valid].max():.2f} | {_r.H_ns:.1f} | "
                     f"{_r.n_like:,} | {_wall:.0f} s | {rinse.status_text(_r)} |")
    ln_b = res_free.log_Z - res_linear.log_Z
    _err = np.hypot(res_free.log_Z_err_strat, res_linear.log_Z_err_strat)
    _verdict = "timing variations" if ln_b > 0 else "a strictly periodic orbit"
    mo.md(
        "| model | parameters | ln Z, importance | ln Z, nested sampling | best ln L | H [nats] "
        "| likelihood calls | wall time | status |\n|---|---|---|---|---|---|---|---|---|\n"
        + "\n".join(_rows) + "\n\n"
        f"**ln B = {ln_b:.2f} ± {_err:.2f}** in favour of {_verdict}. The free model fits "
        f"better by {res_free.log_l[res_free.valid].max() - res_linear.log_l[res_linear.valid].max():.0f} "
        f"in ln L and pays for its {N_TR - 2} extra parameters out of that."
    )
    return


@app.cell
def _(EPOCHS, N_TR, SHAPE_NAMES, SHAPE_TRUE, T_TRUE, res_free):
    _names = [f"T{_n}" for _n in EPOCHS] + SHAPE_NAMES
    _s = rinse.summary(res_free, names=_names)
    T_FIT = np.array([_s[_k]["mean"] for _k in _names[:N_TR]])
    T_SD = np.array([_s[_k]["sd"] for _k in _names[:N_TR]])

    # Classical check: weighted straight line through the measured mid-times.
    _A = np.vstack([np.ones(N_TR), EPOCHS]).T / T_SD[:, None]
    (T0_FIT, P_FIT), *_ = np.linalg.lstsq(_A, T_FIT / T_SD, rcond=None)
    oc = T_FIT - (T0_FIT + P_FIT * EPOCHS)
    chi2_line = np.sum((oc / T_SD) ** 2)

    _rows = [f"| $T_{{{_n}}}$ | {(_m - _tr) * 1440:+.2f} | {_sd * 1440:.2f} | {(_m - _tr) / _sd:+.1f} |"
             for _n, _m, _sd, _tr in zip(EPOCHS, T_FIT, T_SD, T_TRUE)]
    _labels = {"rp": "$R_p/R_*$", "a": "$a/R_*$", "b": "$b$", "q1": "$q_1$", "q2": "$q_2$",
               "log_sigma": r"$\log_{10}\sigma$"}
    _shape_rows = [f"| {_labels[_k]} | {_s[_k]['mean']:.4g} ± {_s[_k]['sd']:.2g} | {_tr:.4g} | "
                   f"{(_s[_k]['mean'] - _tr) / _s[_k]['sd']:+.1f} |" for _k, _tr in zip(SHAPE_NAMES, SHAPE_TRUE)]
    mo.md(
        "## Measured mid-times\n\n"
        "| transit | fitted − injected [min] | sd [min] | (fitted − injected) / sd |\n|---|---|---|---|\n"
        + "\n".join(_rows) + "\n\n"
        "| shape parameter | mean ± sd | injected | (mean − injected) / sd |\n|---|---|---|---|\n"
        + "\n".join(_shape_rows) + "\n\n"
        f"A weighted straight line through these times gives $P$ = {P_FIT:.6f} d and "
        f"$\\chi^2$ = {chi2_line:.1f} for {N_TR - 2} degrees of freedom: the classical TTV "
        "test, which agrees with the Bayes factor."
    )
    return P_FIT, T0_FIT, T_FIT, T_SD, oc


@app.cell
def _(
    EPOCHS,
    P_FIT,
    P_TRUE,
    T0_FIT,
    T0_TRUE,
    TTV_AMP,
    TTV_PERIOD,
    TTV_PHASE,
    T_SD,
    oc,
):
    _n = np.linspace(EPOCHS.min() - 0.5, EPOCHS.max() + 0.5, 500)
    _inj = (T0_TRUE + P_TRUE * _n + TTV_AMP * np.sin(2 * np.pi * _n / TTV_PERIOD + TTV_PHASE)
            - (T0_FIT + P_FIT * _n))
    _fig, _ax = plt.subplots(figsize=(8, 4))
    _ax.axhline(0, color="0.6", lw=0.8)
    _ax.plot(_n, _inj * 1440, color="C3", lw=1.5, label="injected TTV")
    _ax.errorbar(EPOCHS, oc * 1440, yerr=T_SD * 1440, fmt="o", color="k", ms=5, capsize=3,
                 label="measured (posterior mean ± sd)")
    _ax.set_xlabel("epoch")
    _ax.set_ylabel("O − C [min]")
    _ax.legend(fontsize=12)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(EPIDS, PT, T_FIT, flux_obs, lcids, model_flux, res_free, t):
    # All transits stacked on their own fitted mid-times, with the best-fit model.
    _best = res_free.theta[np.argmax(np.where(res_free.valid, res_free.log_l, -np.inf))]
    _n = T_FIT.size
    _phase = (t - T_FIT[lcids]) * 24
    _bf = model_flux(t, lcids, EPIDS, PT, _best[:_n].copy(), *_best[_n:_n + 5])
    _order = np.argsort(_phase)
    _fig, (_ax, _axr) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1]})
    _ax.plot(_phase, flux_obs, "k.", ms=2, alpha=0.5, label="all transits")
    _ax.plot(_phase[_order], _bf[_order], color="C0", lw=1.5, label="best fit")
    _ax.set_ylabel("relative flux")
    _ax.legend(fontsize=12)
    _axr.plot(_phase, (flux_obs - _bf) * 1e6, "k.", ms=2, alpha=0.5)
    _axr.axhline(0, color="C0")
    _axr.set_ylabel("residual [ppm]", fontsize=16)
    _axr.set_xlabel("hours from fitted mid-time")
    _fig.tight_layout()
    _fig
    return


if __name__ == "__main__":
    app.run()
