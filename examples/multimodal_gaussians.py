import marimo

__generated_with = "0.23.10"
app = marimo.App(width="medium")


@app.cell
def _():
    import time

    import marimo as mo
    import matplotlib.pyplot as plt
    import numba as nb
    import numpy as np

    import rinse

    return mo, nb, np, plt, rinse, time


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The exponential wave's posterior, rebuilt from Gaussians

    The [exponential-wave notebook](exponential_wave.py) has no closed-form evidence, and
    its posterior is awkward in three ways:

    1. **Label switching.** Swapping $(n_a, f_a, p_a) \leftrightarrow (n_b, f_b, p_b)$
       leaves the model unchanged, so the posterior has two equal modes far apart:
       "$a$ slow, $b$ fast" and "$a$ fast, $b$ slow". A run that keeps only one
       reports $\ln Z$ low by $\ln 2$.
    2. **Wrapped phases.** The best-fit $p_a \approx 0.10$ rad sits next to the
       $[0, 2\pi)$ boundary, so its posterior wraps around.
    3. **Subsidiary peaks.** Runs with few live points can settle on nearby peaks that
       fit worse (larger $\sigma$) and hold far less evidence.

    Here the likelihood is replaced by a mixture of Gaussians in the same seven
    parameters, with the same prior, fitted to what rinse found on the real problem:

    * the "$a$ slow" mode from a 2000-live run that kept both labellings;
    * five subsidiary peaks, each taken from a 100-live run that got stuck on it;
    * the mirror image of every component under the label swap.

    Each component carries the evidence measured for it. A Gaussian integrates to one,
    so the evidence of the mixture is exactly the sum, and every run can be scored
    against it.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Prior

    The same uniform prior as the exponential wave, with the phases periodic.

    | parameter | prior |
    |---|---|
    | $\log_{10} n_a$, $\log_{10} f_a$, $\log_{10} n_b$, $\log_{10} f_b$ | $U(-2, 2)$ |
    | $p_a$, $p_b$ | $U(0, 2\pi)$, periodic |
    | $\log_{10} \sigma$ | $U(-2, 0)$ |
    """)
    return


@app.cell
def _(np):
    # Gaussians fitted (in the physical parameters) to the exponential-wave posterior.
    # Order: log10 n_a, log10 f_a, p_a, log10 n_b, log10 f_b, p_b, log10 sigma.
    # MODE_LNZ is the evidence rinse measured for each, in the labelling it was found in.
    # MODE_CHOL is the lower Cholesky factor of each covariance.
    MODE_NAMES = ['main', 'alias 1', 'alias 2', 'alias 3', 'alias 4', 'alias 5']
    MODE_LNZ = np.array([-5.751, -23.798, -17.589, -22.278, -13.050, -9.485])
    MODE_MU = np.array([
        [-0.11818, 0.01531, 0.10299, -0.50169, 0.61430, 2.46157, -0.71294],
        [-0.09682, 0.02421, 0.07056, -0.64675, 0.61131, 2.62437, -0.54729],
        [-0.54151, 0.61393, 2.32247, -0.12805, 0.01512, 0.11625, -0.59860],
        [-0.60869, 0.61023, 2.59894, -0.12887, 0.03473, 6.23809, -0.55155],
        [-0.10803, 0.02629, 0.00826, -0.53286, 0.61543, 2.43349, -0.61207],
        [-0.12017, 0.01715, 0.10357, -0.51388, 0.61479, 2.44033, -0.64272],
    ])
    MODE_CHOL = np.array([
        [
            [1.312e-02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.476e-03, 6.434e-03, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-9.586e-03, -4.888e-02, 2.882e-02, 0.0, 0.0, 0.0, 0.0],
            [-5.173e-03, -1.329e-02, -1.359e-03, 2.953e-02, 0.0, 0.0, 0.0],
            [6.610e-04, 1.559e-03, 8.301e-04, 3.017e-04, 4.334e-03, 0.0, 0.0],
            [-4.355e-03, -2.932e-02, -9.463e-03, 2.457e-03, -9.510e-02, 7.148e-02, 0.0],
            [-6.884e-04, 4.088e-04, -1.701e-04, -7.873e-04, -2.366e-04, -4.399e-04, 3.182e-02],
        ],
        [
            [1.254e-02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.814e-03, 6.460e-03, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-1.436e-02, -5.415e-02, 2.919e-02, 0.0, 0.0, 0.0, 0.0],
            [5.985e-03, -1.527e-02, 3.153e-03, 4.350e-02, 0.0, 0.0, 0.0],
            [2.242e-03, 1.310e-03, 1.698e-03, -2.886e-03, 8.529e-03, 0.0, 0.0],
            [-3.504e-02, -2.800e-02, -3.203e-02, 8.715e-02, -1.567e-01, 9.143e-02, 0.0],
            [-3.686e-03, -1.975e-03, -2.145e-03, 8.474e-03, 1.666e-04, -1.760e-03, 1.345e-02],
        ],
        [
            [3.280e-02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-1.391e-03, 4.751e-03, 0.0, 0.0, 0.0, 0.0, 0.0],
            [4.359e-02, -9.066e-02, 8.542e-02, 0.0, 0.0, 0.0, 0.0],
            [-4.505e-03, 3.797e-03, 4.651e-04, 1.198e-02, 0.0, 0.0, 0.0],
            [-4.106e-03, -1.086e-03, -2.407e-03, 1.147e-03, 2.901e-03, 0.0, 0.0],
            [3.509e-02, 3.625e-03, 8.349e-03, -9.795e-03, -8.018e-03, 3.219e-02, 0.0],
            [9.798e-03, -8.779e-04, 8.381e-03, 2.342e-03, 1.764e-03, 2.251e-03, 1.298e-02],
        ],
        [
            [4.563e-02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-8.331e-05, 7.766e-03, 0.0, 0.0, 0.0, 0.0, 0.0],
            [2.073e-02, -1.407e-01, 1.009e-01, 0.0, 0.0, 0.0, 0.0],
            [-1.954e-03, 5.085e-03, 1.653e-03, 1.529e-02, 0.0, 0.0, 0.0],
            [-8.288e-04, 2.760e-03, 6.982e-06, 1.464e-03, 5.793e-03, 0.0, 0.0],
            [1.595e-03, -1.628e-02, -5.392e-04, -1.380e-02, -4.942e-02, 3.219e-02, 0.0],
            [6.276e-03, 3.453e-03, -2.834e-03, 1.407e-03, -9.863e-03, -1.504e-03, 1.308e-02],
        ],
        [
            [1.417e-02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-4.865e-03, 9.987e-03, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-2.340e-02, -1.398e-04, 6.286e-02, 0.0, 0.0, 0.0, 0.0],
            [-2.648e-03, -3.336e-03, 1.377e-02, 3.386e-02, 0.0, 0.0, 0.0],
            [5.202e-03, -5.006e-03, -5.173e-03, -2.858e-04, 6.058e-03, 0.0, 0.0],
            [3.420e-02, -4.014e-02, 4.617e-03, 1.213e-02, -9.330e-02, 9.490e-02, 0.0],
            [-2.209e-03, -5.056e-03, 6.648e-03, 9.472e-04, 1.341e-03, -1.399e-03, 1.451e-02],
        ],
        [
            [1.263e-02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [2.005e-03, 6.210e-03, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-1.531e-02, -5.030e-02, 2.886e-02, 0.0, 0.0, 0.0, 0.0],
            [-2.875e-03, -9.535e-03, -1.398e-03, 3.142e-02, 0.0, 0.0, 0.0],
            [9.490e-04, 1.364e-03, 1.225e-03, 1.799e-04, 4.451e-03, 0.0, 0.0],
            [-1.252e-02, -2.440e-02, -1.534e-02, 4.481e-03, -1.028e-01, 7.478e-02, 0.0],
            [-3.718e-04, -2.072e-03, -3.885e-03, 1.937e-03, 7.608e-04, 1.862e-03, 1.614e-02],
        ],
    ])
    return MODE_CHOL, MODE_LNZ, MODE_MU, MODE_NAMES


@app.cell
def _(MODE_CHOL, MODE_LNZ, MODE_MU, MODE_NAMES, np):
    # Mirror every component under the label swap (n_a, f_a, p_a) <-> (n_b, f_b, p_b).
    SWAP = np.array([3, 4, 5, 0, 1, 2, 6])
    TWO_PI = 2.0 * np.pi
    PRIOR_VOLUME = 4.0**4 * TWO_PI**2 * 2.0

    _cov = np.einsum("kij,klj->kil", MODE_CHOL, MODE_CHOL)
    _cov_m = _cov[:, SWAP][:, :, SWAP]
    comp_mu = np.concatenate([MODE_MU, MODE_MU[:, SWAP]])
    comp_chol = np.concatenate([MODE_CHOL, np.linalg.cholesky(_cov_m)])
    comp_lnz = np.concatenate([MODE_LNZ, MODE_LNZ])
    comp_names = [f"{n}, a slow" if MODE_MU[i, 1] < MODE_MU[i, 4] else f"{n}, a fast"
                  for i, n in enumerate(MODE_NAMES)]
    comp_names += [f"{n}, a fast" if MODE_MU[i, 1] < MODE_MU[i, 4] else f"{n}, a slow"
                   for i, n in enumerate(MODE_NAMES)]

    # L(theta) = sum_k Z_k V N_wrapped(theta; mu_k, C_k): with the prior density 1 / V,
    # Z = sum_k Z_k exactly (the components sit far inside the box; checked below).
    _m = comp_lnz.max()
    LOG_Z_TRUE = float(_m + np.log(np.sum(np.exp(comp_lnz - _m))))
    comp_logc = comp_lnz + np.log(PRIOR_VOLUME) - 0.5 * 7 * np.log(TWO_PI) \
        - np.log(np.diagonal(comp_chol, axis1=1, axis2=2)).sum(1)
    return (
        LOG_Z_TRUE,
        TWO_PI,
        comp_chol,
        comp_lnz,
        comp_logc,
        comp_mu,
        comp_names,
    )


@app.cell
def _(LOG_Z_TRUE, comp_chol, comp_lnz, comp_logc, comp_mu, comp_names, mo, np):
    # How far each component sits from the box edges of the non-periodic parameters.
    _lo = np.array([-2.0, -2.0, -2.0, -2.0, -2.0])
    _hi = np.array([2.0, 2.0, 2.0, 2.0, 0.0])
    _cols = [0, 1, 3, 4, 6]
    _rows = []
    for _k, _name in enumerate(comp_names):
        _sd = np.sqrt(np.sum(comp_chol[_k] ** 2, axis=1))[_cols]
        _edge = np.min(np.minimum(comp_mu[_k, _cols] - _lo, _hi - comp_mu[_k, _cols]) / _sd)
        _rows.append(f"| {_name} | {comp_lnz[_k]:.3f} | {np.exp(comp_lnz[_k] - LOG_Z_TRUE):.2e} "
                     f"| {comp_logc[_k]:.2f} | {comp_mu[_k, 6]:.3f} | {_edge:.0f} |")
    mo.md(
        f"""
    ## The mixture

    **Analytic evidence: $\\ln Z$ = {LOG_Z_TRUE:.4f}.** The two main modes hold
    {2 * np.exp(comp_lnz[0] - LOG_Z_TRUE):.1%} of it; the subsidiary peaks share the rest.

    | component | $\\ln Z_k$ | share of $Z$ | peak $\\ln L$ | mean $\\log_{{10}}\\sigma$ | nearest box edge ($\\sigma$) |
    |---|---|---|---|---|---|
    """
        + "\n".join(_rows)
        + """

    Every component is tens of standard deviations from the edges of the non-periodic
    parameters, so truncation by the prior box is negligible and the sum is exact.
    """
    )
    return


@app.cell
def _(TWO_PI, comp_chol, comp_logc, comp_mu, nb, np):
    _mu = comp_mu.copy()
    _chol = comp_chol.copy()
    _logc = comp_logc.copy()
    _K = _mu.shape[0]

    @nb.njit(nogil=True)
    def prior_transform(u, theta, args):
        theta[0] = 4 * u[0] - 2          # log10 n_a
        theta[1] = 4 * u[1] - 2          # log10 f_a
        theta[2] = TWO_PI * u[2]         # p_a
        theta[3] = 4 * u[3] - 2          # log10 n_b
        theta[4] = 4 * u[4] - 2          # log10 f_b
        theta[5] = TWO_PI * u[5]         # p_b
        theta[6] = 2 * u[6] - 2          # log10 sigma

    @nb.njit(nogil=True)
    def loglike(theta, args):
        # log of sum_k c_k exp(-r^2 / 2), over the components and the 3 x 3 images
        # of the two phases (wrapped Gaussians).
        z = np.empty(7)
        m = -np.inf
        terms = np.empty(_K * 9)
        t = 0
        for k in range(_K):
            for i2 in range(-1, 2):
                for i5 in range(-1, 2):
                    r2 = 0.0
                    for a in range(7):
                        d = theta[a] - _mu[k, a]
                        if a == 2:
                            d += i2 * TWO_PI
                        elif a == 5:
                            d += i5 * TWO_PI
                        for b in range(a):
                            d -= _chol[k, a, b] * z[b]
                        z[a] = d / _chol[k, a, a]
                        r2 += z[a] * z[a]
                    v = _logc[k] - 0.5 * r2
                    terms[t] = v
                    t += 1
                    if v > m:
                        m = v
        s = 0.0
        for i in range(t):
            s += np.exp(terms[i] - m)
        return m + np.log(s)

    return loglike, prior_transform


@app.cell
def _(loglike, np, prior_transform, rinse):
    sampler = rinse.make_sampler(loglike, prior_transform, ndim=7, periodic=(2, 5))
    _ = sampler.warm(np.empty(0))
    return (sampler,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Runs

    Two configurations, each over the same seeds: the 100 live points the
    exponential-wave notebook uses, and 2000, which dynesty needs on the real problem.
    """)
    return


@app.cell
def _():
    CONFIGS = [  # (label, n_live, f, min_size)
        ("100 live", 100, 0.3, 9),
        ("2000 live", 2000, 0.3, 9),
    ]
    SEEDS = [1, 2, 3, 4]
    TOL = 0.1
    MAX_DRAWS = 2_000_000
    return CONFIGS, MAX_DRAWS, SEEDS, TOL


@app.cell
def _(CONFIGS, LOG_Z_TRUE, MAX_DRAWS, SEEDS, TOL, np, rinse, sampler, time):
    runs = []
    for _label, _n_live, _f, _min_size in CONFIGS:
        for _seed in SEEDS:
            _t0 = time.perf_counter()
            _r = sampler(np.empty(0), n_live=_n_live, f=_f, min_size=_min_size, seed=_seed,
                         tol=TOL, max_draws=MAX_DRAWS, store_theta=True)
            _wall = time.perf_counter() - _t0
            _w = rinse.posterior_weights(_r)
            _th = np.asarray(_r.theta)
            _slow = _th[:, 1] < _th[:, 4]
            runs.append(dict(
                config=_label, seed=_seed, result=_r, wall=_wall,
                log_z=float(_r.log_Z), err_strat=float(_r.log_Z_err_strat),
                err_eq20=float(_r.log_Z_err), log_z_ns=float(_r.log_Z_ns),
                dev=float(_r.log_Z) - LOG_Z_TRUE, a_slow=float(_w[_slow].sum() / _w.sum()),
                n_like=int(_r.n_like), status=rinse.status_text(_r),
            ))
    return (runs,)


@app.cell
def _(LOG_Z_TRUE, mo, runs):
    _rows = "\n".join(
        f"| {r['config']} | {r['seed']} | {r['log_z']:.3f} | {r['dev']:+.3f} "
        f"| {r['err_strat']:.4f} | {r['err_eq20']:.4f} | {r['dev'] / r['err_eq20']:+.1f} "
        f"| {r['log_z_ns']:.3f} | {r['a_slow']:.0%} | {r['n_like']:,} | {r['wall']:.1f} s |"
        for r in runs
    )
    mo.md(
        f"""
    Analytic $\\ln Z$ = {LOG_Z_TRUE:.4f}. "$a$ slow" is the share of the posterior on
    that labelling; the truth is 50%.

    | config | seed | $\\ln Z$ (INS) | minus truth | stratified error | Eq. 20 error | deviation / Eq. 20 | $\\ln Z$ (NS) | $a$ slow | calls | wall |
    |---|---|---|---|---|---|---|---|---|---|---|
    """
        + _rows
    )
    return


@app.cell
def _(CONFIGS, LOG_Z_TRUE, mo, np, runs):
    _lines = []
    for _label, *_ in CONFIGS:
        _rs = [r for r in runs if r["config"] == _label]
        _dev = np.array([r["dev"] for r in _rs])
        _z = _dev / np.array([r["err_eq20"] for r in _rs])
        _ns = np.array([r["log_z_ns"] for r in _rs]) - LOG_Z_TRUE
        _split = [r["a_slow"] for r in _rs]
        _lines.append(
            f"| {_label} | {np.max(np.abs(_dev)):.3f} | {np.mean(np.abs(_z) < 2):.0%} "
            f"| {min(_split):.0%}-{max(_split):.0%} | {np.mean(_ns):+.2f} |"
        )
    mo.md(
        """
    | config | largest INS miss | within 2 Eq. 20 errors | $a$-slow share | mean NS minus truth |
    |---|---|---|---|---|
    """
        + "\n".join(_lines)
    )
    return


@app.cell
def _(CONFIGS, plt, runs):
    _colors = {CONFIGS[0][0]: "#257de0", CONFIGS[1][0]: "#f47230"}
    _fig, _ax = plt.subplots(figsize=(8, 3.6))
    for _i, _r in enumerate(runs):
        _ax.errorbar(_i, _r["dev"], yerr=_r["err_eq20"], fmt="o", ms=6, lw=1.5, capsize=3,
                     color=_colors[_r["config"]],
                     label=_r["config"] if _r["seed"] == runs[0]["seed"] else None)
    _ax.axhline(0.0, color="0.35", lw=1)
    # _ax.axhline(-np.log(2.0), color="0.35", lw=1, ls=":")
    # _ax.text(len(runs) - 0.5, -np.log(2.0), " one labelling lost (−ln 2)", va="bottom", ha="right",
    #          fontsize=9, color="0.35")
    _ax.set_xticks(range(len(runs)), [f"seed {_r['seed']}" for _r in runs], rotation=45, ha="right")
    _ax.set_ylabel("ln Z − analytic ln Z")
    _ax.set_title("INS evidence against the analytic value (bars: Eq. 20 error)")
    _ax.grid(axis="y", color="0.9")
    _ax.legend(frameon=False)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Where the posterior went

    The posterior of each 2000-live run in the two frequencies, resampled to equal
    weights, with the component centres marked. A run that keeps both labellings
    shows both clusters.
    """)
    return


@app.cell
def _(comp_mu, np, plt, rinse, runs):
    _big = [r for r in runs if r["config"] == runs[-1]["config"]]
    _fig, _axes = plt.subplots(1, len(_big), figsize=(3.2 * len(_big), 3.2), sharex=True, sharey=True)
    for _ax, _r in zip(_axes, _big):
        _s, _ = rinse.resample_equal(_r["result"], size=3000, rng=np.random.default_rng(0))
        _ax.plot(_s[:, 1], _s[:, 4], ".", ms=2, alpha=0.3, color="#257de0")
        _ax.plot(comp_mu[:, 1], comp_mu[:, 4], "x", ms=8, mew=1.5, color="0.2")
        _ax.set_title(f"seed {_r['seed']}: a slow {_r['a_slow']:.0%}", fontsize=10)
        _ax.set_xlabel(r"$\log_{10} f_a$")
    _axes[0].set_ylabel(r"$\log_{10} f_b$")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Traces: the wave beside its Gaussian copy

    Why does the real exponential wave lose modes when this copy does not? The two agree
    near the peaks (both reach $\ln L \approx 26$); they differ everywhere else.

    The traces below follow every dead point of one 2000-live run of each, in the order
    nested sampling removed them: each parameter against $-\ln X$, the prior volume
    shrunk so far, coloured by posterior weight.

    * **Wave (left):** the likelihood has a wide flat plateau near $\ln L \approx -100$,
      the "flat line through the data" fit, with large $\sigma$ and any frequency or
      phase. The live points sit on it for many nats, spread over all frequencies. Then
      it splits into islands and the points snap onto a few lines at once. Each island
      keeps points in proportion to its volume at that moment, not its final evidence.
      With few live points, a labelling or the main peak can get none.
    * **Gaussian copy (right):** no plateau. $\ln L$ climbs steadily, and every
      parameter narrows smoothly onto the modes from the start. Both labellings keep
      points the whole way.
    """)
    return


@app.cell
def _(TWO_PI, nb, np, prior_transform, rinse):
    # The real exponential wave: data and likelihood as in exponential_wave.py.
    _rs = np.random.default_rng(916301)
    _x = np.sort(_rs.uniform(0, TWO_PI, size=100))
    _ypred = np.exp(0.8 * np.sin(_x * 1.05 + 0.1) + 0.3 * np.sin(_x * 4.2 + 2.4))
    wave_data = (_x, _rs.normal(_ypred, 0.2))

    @nb.njit(nogil=True)
    def wave_loglike(theta, args):
        x, y = args
        na = 10.0 ** theta[0]
        fa = 10.0 ** theta[1]
        nb_ = 10.0 ** theta[3]
        fb = 10.0 ** theta[4]
        s = 10.0 ** theta[6]
        norm = np.log(2 * np.pi * s * s)
        ll = 0.0
        for i in range(x.size):
            m = np.exp(na * np.sin(fa * x[i] + theta[2]) + nb_ * np.sin(fb * x[i] + theta[5]))
            r = (m - y[i]) / s
            ll -= 0.5 * (r * r + norm)
        return ll if np.isfinite(ll) else -np.inf

    wave_sampler = rinse.make_sampler(wave_loglike, prior_transform, ndim=7, periodic=(2, 5))
    return wave_data, wave_sampler


@app.cell
def _(MAX_DRAWS, TOL, runs, wave_data, wave_sampler):
    # One run of each at 2000 live, seed 1; the Gaussian one is reused from above.
    TRACE_N_LIVE = 2000
    TRACE_SEED = 1
    trace_wave = wave_sampler(wave_data, n_live=TRACE_N_LIVE, f=0.3, min_size=9,
                              seed=TRACE_SEED, tol=TOL, max_draws=MAX_DRAWS, store_theta=True)
    trace_gauss = next(r["result"] for r in runs
                       if r["seed"] == TRACE_SEED and r["result"].live_u.shape[0] == TRACE_N_LIVE)
    return trace_gauss, trace_wave


@app.cell
def _(np):
    def dead_trace(res):
        """Dead points in removal order, then the final live set, with -ln X and NS weights."""
        n_live = res.live_u.shape[0]
        slot = np.arange(n_live)              # initial live points are rows 0..n_live-1
        dead = np.empty(res.hist_wi.size, dtype=np.int64)
        for i in range(res.hist_wi.size):
            dead[i] = slot[res.hist_wi[i]]
            slot[res.hist_wi[i]] = res.hist_p[i]
        live = slot[np.argsort(res.log_l[slot])]
        rows = np.concatenate([dead, live])
        log_x_dead = -np.arange(1, dead.size + 1) / n_live
        log_x_live = log_x_dead[-1] + np.log((n_live - np.arange(n_live)) / n_live)
        log_x = np.concatenate([log_x_dead, log_x_live])
        log_dx = np.log(-np.diff(np.concatenate([[1.0], np.exp(log_x)])) + 1e-300)
        log_l = res.log_l[rows]
        log_w = log_l + log_dx
        return -log_x, res.theta[rows], log_l, np.exp(log_w - log_w.max())

    return (dead_trace,)


@app.cell
def _(dead_trace, np, plt, trace_gauss, trace_wave):
    from matplotlib.colors import LinearSegmentedColormap

    _cmap = LinearSegmentedColormap.from_list("weight", ["#b9d3f2", "#257de0", "#0b2f66"])
    _names = [r"$\ln L$", r"$\log_{10} n_a$", r"$\log_{10} f_a$", r"$p_a$",
              r"$\log_{10} n_b$", r"$\log_{10} f_b$", r"$p_b$", r"$\log_{10} \sigma$"]
    _lims = [(-400, 40), (-2, 2), (-2, 2), (0, 2 * np.pi), (-2, 2), (-2, 2), (0, 2 * np.pi), (-2, 0)]
    _fig, _axes = plt.subplots(8, 2, figsize=(10, 16), sharex=True, sharey="row")
    for _col, (_title, _res) in enumerate([("exponential wave", trace_wave),
                                           ("Gaussian copy", trace_gauss)]):
        _nx, _th, _ll, _w = dead_trace(_res)
        _order = np.argsort(_w)               # heaviest drawn last, on top
        _cols = np.column_stack([_ll, _th])
        for _row in range(8):
            _ax = _axes[_row, _col]
            _sc = _ax.scatter(_nx[_order], _cols[_order, _row], c=_w[_order], cmap=_cmap,
                              vmin=0, vmax=1, s=1.5, lw=0, rasterized=True)
            _ax.set_ylim(*_lims[_row])
            _ax.grid(color="0.92", lw=0.8)
            if _col == 0:
                _ax.set_ylabel(_names[_row])
        _axes[0, _col].set_title(f"{_title}: ln Z = {_res.log_Z:.3f}", fontsize=11)
        _axes[-1, _col].set_xlabel(r"$-\ln X$")
    _fig.colorbar(_sc, ax=_axes, shrink=0.25, pad=0.02, label="posterior weight / max")
    _fig
    return


if __name__ == "__main__":
    app.run()
