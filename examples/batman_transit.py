import marimo

__generated_with = "0.23.10"
app = marimo.App(width="medium")

with app.setup:
    import time

    import marimo as mo
    import matplotlib.pyplot as plt
    import numba as nb
    import numpy as np
    import batman
    import corner
    from tqdm import tqdm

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
    # Fitting a transit light curve with batman

    A planet crossing its star blocks a fraction $\approx (R_p/R_*)^2$ of the light. The
    shape of the dip also depends on the orbit (how far out the planet is, how centrally
    it crosses) and on limb darkening (the star's edge is fainter than its centre).
    [batman](https://lkreidberg.github.io/batman/) (Kreidberg 2015) computes this light
    curve analytically.

    This notebook simulates one transit of an exoplanet with batman, adds white noise,
    and fits it with rinse. The injected parameters are known, so the posterior can be
    checked against them. The orbital period is fixed and the orbit is circular, as is
    usual for a single transit.
    """)
    return


@app.cell
def _():
    # Injected planet, in the fitted parameters (see the prior table below).
    PARAM_NAMES = ["t0", "rp", "a", "b", "q1", "q2", "log_sigma"]
    TRUTH = np.array([0.0, 0.075, 9.0, 0.4, 0.36, 0.3, np.log10(8e-4)])
    PERIOD = 3.5  # days, fixed

    # 2-minute cadence, 0.3 days centred on the transit.
    t = np.arange(-0.15, 0.15, 2.0 / 60.0 / 24.0)

    # One batman model, built once for these times and updated in place per call.
    bm_params = batman.TransitParams()
    bm_params.t0, bm_params.per, bm_params.rp, bm_params.a = 0.0, PERIOD, 0.1, 10.0
    bm_params.inc, bm_params.ecc, bm_params.w = 90.0, 0.0, 90.0
    bm_params.limb_dark, bm_params.u = "quadratic", [0.3, 0.2]
    bm_model = batman.TransitModel(bm_params, t)

    def transit_flux(theta, model=bm_model, params=bm_params):
        """batman light curve for theta = (t0, rp, a, b, q1, q2, ...)."""
        t0, rp, a, b, q1, q2 = theta[:6]
        params.t0, params.rp, params.a = t0, rp, a
        params.inc = np.degrees(np.arccos(b / a))
        sq = np.sqrt(q1)  # Kipping (2013): (q1, q2) -> quadratic (u1, u2)
        params.u = [2.0 * sq * q2, sq * (1.0 - 2.0 * q2)]
        return model.light_curve(params)

    flux_obs = transit_flux(TRUTH) + 10.0**TRUTH[6] * np.random.default_rng(3329379).standard_normal(t.size)
    return PARAM_NAMES, PERIOD, TRUTH, flux_obs, t, transit_flux


@app.cell
def _(PERIOD, TRUTH, flux_obs, t, transit_flux):
    _tt = np.linspace(t.min(), t.max(), 2000)
    _fig, _ax = plt.subplots(figsize=(8, 3.2))
    _ax.plot(t * 24, flux_obs, "k.", ms=3, label="simulated data")
    _ax.plot(t * 24, transit_flux(TRUTH), color="C3", lw=1.5, label="injected model")
    _ax.set_xlabel("time from mid-transit [h]")
    _ax.set_ylabel("relative flux")
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack([
        mo.md(f"{t.size} points, period {PERIOD} d, white noise "
              f"$\\sigma$ = {10**TRUTH[6] * 1e6:.0f} ppm."),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Parameters and prior

    | parameter | meaning | prior | injected |
    |---|---|---|---|
    | $t_0$ | mid-transit time [d] | $U(-0.05, 0.05)$ | 0 |
    | $R_p/R_*$ | radius ratio | $U(0.01, 0.3)$ | 0.025 |
    | $a/R_*$ | orbital distance in stellar radii | $U(2, 30)$ | 9 |
    | $b$ | impact parameter, $a \cos i / R_*$ | $U(0, 1)$ | 0.4 |
    | $q_1, q_2$ | limb darkening (Kipping 2013) | $U(0, 1)$ each | 0.36, 0.3 |
    | $\log_{10}\sigma$ | white-noise level | $U(-4, -2)$ | $\log_{10} 8\times10^{-4}$ |

    Kipping's $(q_1, q_2)$ cover exactly the physically allowed quadratic coefficients
    $u_1 = 2\sqrt{q_1}\,q_2$, $u_2 = \sqrt{q_1}(1 - 2q_2)$ with a uniform prior, so no
    draw is wasted on a limb-darkening law that brightens towards the edge. Sampling
    $b$ rather than the inclination keeps the prior uniform over how centrally the
    planet crosses.

    The likelihood is Gaussian with the noise level fitted:

    $$\ln L = -\frac{1}{2}\sum_i \left(\frac{y_i - m_i}{\sigma}\right)^2 - N \ln \sigma -
    \frac{N}{2}\ln 2\pi .$$
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## numba wrappers around batman

    rinse runs its whole loop as compiled numba code, so `prior_transform` and `loglike`
    must be `njit` functions. The prior is a linear map and compiles directly. batman is
    a C extension driven from Python, so `loglike` uses `nb.objmode` to step back into
    Python for one call that computes the light curve and the Gaussian $\ln L$. The batman
    model is built once and its parameters are updated in place, which keeps each call
    to about ten microseconds.
    """)
    return


@app.cell
def _(flux_obs, t, transit_flux):
    @nb.njit()
    def prior_transform(u, theta, args):
        theta[0] = -0.05 + 0.1 * u[0]  # t0 [d]
        theta[1] = 0.01 + 0.29 * u[1]  # rp = Rp / R*
        theta[2] = 2.0 + 28.0 * u[2]  # a / R*
        theta[3] = u[3]  # b
        theta[4] = u[4]  # q1
        theta[5] = u[5]  # q2
        theta[6] = -4.0 + 2.0 * u[6]  # log10 sigma

    _norm = 0.5 * t.size * np.log(2.0 * np.pi)

    def _batman_log_l(theta):
        sigma = 10.0 ** theta[6]
        r = (flux_obs - transit_flux(theta)) / sigma
        return float(-0.5 * np.dot(r, r) - t.size * np.log(sigma) - _norm)

    @nb.njit()
    def loglike(theta, args):
        with nb.objmode(v="float64"):
            v = _batman_log_l(theta)
        return v

    return loglike, prior_transform


@app.cell
def _(TRUTH, loglike):
    _args = np.empty(0)
    _ll_true = loglike(TRUTH, _args)
    _n = 5000
    _t0 = time.perf_counter()
    for _ in range(_n):
        loglike(TRUTH, _args)
    _us = (time.perf_counter() - _t0) / _n * 1e6
    mo.md(f"""
    | check | result |
    |---|---|
    | ln L at the injected parameters | {_ll_true:.2f} |
    | one likelihood call, through the numba wrapper | {_us:.1f} µs |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Running rinse

    1000 live points with the default enlargement and tolerance. A few extra seeds show
    how much $\ln Z$ moves between runs, to compare with the error rinse quotes.

    Fewer live points can be risky. For a deeper transit ($R_p/R_* = 0.12$), with the bound
    rebuilt less often than it is now, 7 of 20 seeds at 400 live came out low by 0.2 to 2.7
    nats, each quoting an error of about 0.01.
    """)
    return


@app.cell
def _(loglike, prior_transform):
    N_LIVE = 400
    SEED = 1
    EXTRA_SEEDS = (2, 3, 4)

    sampler = rinse.make_sampler(loglike, prior_transform, ndim=7)
    _ = sampler.warm(np.empty(0))
    return EXTRA_SEEDS, N_LIVE, SEED, sampler


@app.cell
def _(EXTRA_SEEDS, N_LIVE, SEED, sampler):
    _t0 = time.perf_counter()
    res = sampler(np.empty(0), n_live=N_LIVE, seed=SEED, store_theta=True, f=0.1)
    wall = time.perf_counter() - _t0

    repeats = []
    for _s in tqdm(EXTRA_SEEDS):
        _t0 = time.perf_counter()
        _r = sampler(np.empty(0), n_live=N_LIVE, seed=_s, f=0.1)
        repeats.append(dict(seed=_s, log_Z=_r.log_Z, err=_r.log_Z_err_strat, log_Z_ns=_r.log_Z_ns,
                            n_like=int(_r.n_like), wall=time.perf_counter() - _t0))
    return repeats, res, wall


@app.cell
def _(N_LIVE, SEED, repeats, res, wall):
    _ess, _wmax = rinse.ess(res)
    _rows = [f"| {SEED} | **{res.log_Z:.3f} ± {res.log_Z_err_strat:.3f}** | {res.log_Z_ns:.3f} | "
             f"{res.n_like:,} | {wall:.2f} s |"]
    _rows += [f"| {_r['seed']} | {_r['log_Z']:.3f} ± {_r['err']:.3f} | {_r['log_Z_ns']:.3f} | "
              f"{_r['n_like']:,} | {_r['wall']:.2f} s |" for _r in repeats]
    _all = np.array([res.log_Z] + [_r["log_Z"] for _r in repeats])
    mo.md(
        f"**Status:** {rinse.status_text(res)}\n\n"
        "| seed | ln Z, importance estimate | ln Z, nested-sampling estimate | likelihood calls "
        "| wall time |\n|---|---|---|---|---|\n" + "\n".join(_rows) + "\n\n"
        f"With {N_LIVE} live points the importance estimates scatter by "
        f"{_all.std(ddof=1):.3f} between seeds. Information H = {res.H_ns:.1f} nats; "
        f"effective sample size {_ess:,.0f} (largest weight {_wmax:.2e})."
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Is there a transit at all?

    The null model is a flat line at the same fixed baseline, flux = 1, with the noise
    level as its only parameter and the same prior, $\log_{10}\sigma \sim U(-4, -2)$. Without
    a transit, the dip has to be absorbed as extra noise. The Bayes factor
    $\ln B = \ln Z_\mathrm{transit} - \ln Z_\mathrm{flat}$ compares the two. It already
    charges the transit model for its six extra parameters, so it depends on their prior
    ranges, above all on that of $R_p/R_*$.

    With one parameter, the null evidence is also a one-dimensional integral, which checks
    rinse's answer directly.
    """)
    return


@app.cell
def _():
    @nb.njit()
    def prior_transform_flat(u, theta, args):
        theta[0] = -4.0 + 2.0 * u[0]  # log10 sigma

    @nb.njit()
    def loglike_flat(theta, flux):
        sigma = 10.0 ** theta[0]
        chi2 = np.sum((flux - 1.0) ** 2) / sigma**2
        return -0.5 * chi2 - flux.size * (np.log(sigma) + 0.5 * np.log(2.0 * np.pi))

    sampler_flat = rinse.make_sampler(loglike_flat, prior_transform_flat, ndim=1)
    return loglike_flat, sampler_flat


@app.cell
def _(N_LIVE, SEED, flux_obs, loglike_flat, res, sampler_flat):
    res_flat = sampler_flat(flux_obs, n_live=N_LIVE, seed=SEED, store_theta=True)

    # The same evidence by quadrature over log10 sigma (prior density 1/2).
    _x = np.linspace(-4.0, -2.0, 20_001)
    _ll = np.array([loglike_flat(np.array([_v]), flux_obs) for _v in _x])
    _exact = _ll.max() + np.log(np.trapezoid(0.5 * np.exp(_ll - _ll.max()), _x))

    ln_b = res.log_Z - res_flat.log_Z
    _err = np.hypot(res.log_Z_err_strat, res_flat.log_Z_err_strat)
    _verdict = "the transit" if ln_b > 0 else "the flat line"
    _sig, _sig_flat = (np.sum(rinse.posterior_weights(_r) * 10.0 ** _r.theta[:, -1]) * 1e6
                       for _r in (res, res_flat))
    mo.md(
        f"**Status:** transit {rinse.status_text(res)}; flat line {rinse.status_text(res_flat)}\n\n"
        "| model | parameters | ln Z | best ln L | $\\sigma$ [ppm] | likelihood calls |\n"
        "|---|---|---|---|---|---|\n"
        f"| transit | 7 | **{res.log_Z:.3f} ± {res.log_Z_err_strat:.3f}** | "
        f"{res.log_l[res.valid].max():.2f} | {_sig:.0f} | {res.n_like:,} |\n"
        f"| flat line | 1 | **{res_flat.log_Z:.3f} ± {res_flat.log_Z_err_strat:.3f}** | "
        f"{res_flat.log_l[res_flat.valid].max():.2f} | {_sig_flat:.0f} | {res_flat.n_like:,} |\n"
        f"| flat line, by quadrature | 1 | {_exact:.3f} | | | |\n\n"
        f"**ln B = {ln_b:.2f} ± {_err:.2f}**, in favour of {_verdict}: odds of about "
        f"{np.exp(min(abs(ln_b), 700.0)):.2g} to 1 if both models are equally likely beforehand."
    )
    return


@app.cell
def _(PARAM_NAMES, TRUTH, flux_obs, res, transit_flux):
    post_samples, _ = rinse.resample_equal(res, rng=np.random.default_rng(1))
    _noise_ppm = np.std(flux_obs - transit_flux(TRUTH)) * 1e6

    _s = rinse.summary(res, names=PARAM_NAMES)
    _labels = {"t0": "$t_0$ [min]", "rp": "$R_p/R_*$", "a": "$a/R_*$", "b": "$b$", "q1": "$q_1$",
               "q2": "$q_2$", "log_sigma": r"$\sigma$ [ppm]"}
    _rows = []
    for _k, _true in zip(PARAM_NAMES, TRUTH):
        _m, _sd = _s[_k]["mean"], _s[_k]["sd"]
        if _k == "t0":  # show in minutes
            _m, _sd, _true = _m * 1440, _sd * 1440, _true * 1440
        if _k == "log_sigma":  # show sigma in ppm
            _sd, _m, _true = 10**_m * np.log(10) * _sd * 1e6, 10**_m * 1e6, 10**_true * 1e6
        _rows.append(f"| {_labels[_k]} | {_m:.4g} ± {_sd:.2g} | {_true:.4g} | "
                     f"{(_m - _true) / _sd:+.1f} |")

    # Derived: inclination and the quadratic limb-darkening coefficients.
    _a, _b, _q1, _q2 = post_samples[:, 2], post_samples[:, 3], post_samples[:, 4], post_samples[:, 5]
    _derived = {
        "$i$ [deg]": (np.degrees(np.arccos(_b / _a)), np.degrees(np.arccos(TRUTH[3] / TRUTH[2]))),
        "$u_1$": (2 * np.sqrt(_q1) * _q2, 2 * np.sqrt(TRUTH[4]) * TRUTH[5]),
        "$u_2$": (np.sqrt(_q1) * (1 - 2 * _q2), np.sqrt(TRUTH[4]) * (1 - 2 * TRUTH[5])),
    }
    for _k, (_x, _true) in _derived.items():
        _m, _sd = _x.mean(), _x.std()
        _rows.append(f"| {_k} (derived) | {_m:.4g} ± {_sd:.2g} | {_true:.4g} | "
                     f"{(_m - _true) / _sd:+.1f} |")
    mo.md(
        "## Posterior\n\n| parameter | mean ± sd | injected | (mean − injected) / sd |\n"
        "|---|---|---|---|\n" + "\n".join(_rows) + "\n\nThe data are one noise realisation, "
        "so offsets of one or two sd from the injected values are expected. The noise actually "
        f"drawn has a standard deviation of {_noise_ppm:.0f} ppm, which is what $\\sigma$ recovers."
    )
    return (post_samples,)


@app.cell
def _(flux_obs, post_samples, res, t, transit_flux):
    _best = res.theta[np.argmax(np.where(res.valid, res.log_l, -np.inf))]
    _pick = post_samples[np.random.default_rng(2).choice(len(post_samples), 300)]
    _band = np.percentile([transit_flux(_th) for _th in _pick], [2.5, 16, 84, 97.5], axis=0)
    _bf = transit_flux(_best)
    _sigma = 10 ** _best[6]
    _chi2 = np.sum(((flux_obs - _bf) / _sigma) ** 2)

    _fig, (_ax, _axr) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1]})
    _h = t * 24
    _ax.fill_between(_h, _band[0], _band[3], color="C0", alpha=0.2, label="95% posterior band")
    _ax.fill_between(_h, _band[1], _band[2], color="C0", alpha=0.35, label="68% posterior band")
    _ax.plot(_h, flux_obs, "k.", ms=3, label="simulated data")
    _ax.plot(_h, _bf, color="C0", lw=1.5, label="best fit")
    _ax.set_ylabel("relative flux")
    _ax.set_title(f"best fit: $\\chi^2$ = {_chi2:.1f} for {t.size - 7} degrees of freedom")
    _ax.legend(fontsize=8)
    _axr.plot(_h, (flux_obs - _bf) * 1e6, "k.", ms=3)
    _axr.axhline(0, color="C0")
    _axr.set_ylabel("residual [ppm]")
    _axr.set_xlabel("time from mid-transit [h]")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The corner plot shows the classic transit degeneracies. $a/R_*$ and $b$ are
    anti-correlated along a curved ridge: a planet further out crossing nearer the edge of
    the star gives almost the same transit duration and ingress time as one closer in
    crossing nearer the centre. $q_1$ and $q_2$ are only loosely constrained by a single
    transit at this noise level.
    """)
    return


@app.cell
def _(TRUTH, post_samples):
    _labels = [r"$t_0$ [min]", r"$R_p/R_*$", r"$a/R_*$", r"$b$", r"$q_1$", r"$q_2$",
               r"$\log_{10}\sigma$"]
    _x = post_samples.copy()
    _x[:, 0] *= 1440
    _tr = TRUTH.copy()
    _tr[0] *= 1440
    _fig = corner.corner(_x, labels=_labels, truths=_tr, truth_color="C3", show_titles=True,
                         title_fmt=".3f",
                         title_kwargs={"fontsize": 9}, label_kwargs={"fontsize": 10},
                         quantiles=[0.16, 0.5, 0.84], smooth=1)
    _fig.suptitle("rinse posterior (red: injected values)", y=1.01)
    plt.gcf()
    return


if __name__ == "__main__":
    app.run()
