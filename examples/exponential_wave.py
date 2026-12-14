# Model, data and priors adapted from the dynesty "Exponential Wave" example,
# Copyright (c) 2017 - Present Josh Speagle and contributors, (c) 2014 - 2017 Kyle Barbary and contributors,
# MIT License.

import marimo

__generated_with = "0.23.10"
app = marimo.App(width="medium")

with app.setup:
    import time

    import marimo as mo
    import matplotlib.pyplot as plt
    import numba as nb
    import numpy as np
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
    # Exponential wave: the dynesty example with rinse

    This is the *Exponential Wave* toy problem from the
    [dynesty examples](https://dynesty.readthedocs.io/en/stable/examples.html),
    first suggested by Johannes Buchner, run here with rinse. The model is

    $$
    y(x) = \exp\left[ n_a \sin(f_a x + p_a) + n_b \sin(f_b x + p_b) \right],
    \qquad 0 \le x < 2\pi .
    $$

    It has six free parameters: an amplitude, frequency and phase for each component.
    The phases are periodic. A seventh parameter, $\sigma$, sets the Gaussian scatter.
    The problem is multimodal by design. Swapping components $a$ and $b$ gives the same
    likelihood, so the posterior has two equal-mass solutions.

    The data, truths and priors are the ones in the dynesty notebook, with the same
    seed (916301):

    | parameter | prior | truth |
    |---|---|---|
    | $\log_{10} n_a$, $\log_{10} n_b$ | $U(-2, 2)$ | $\log_{10} 0.8$, $\log_{10} 0.3$ |
    | $\log_{10} f_a$, $\log_{10} f_b$ | $U(-2, 2)$ | $\log_{10} 1.05$, $\log_{10} 4.2$ |
    | $p_a$, $p_b$ | $U(0, 2\pi)$, periodic | $0.1$, $2.4$ |
    | $\log_{10} \sigma$ | $U(-2, 0)$ | $\log_{10} 0.2$ |

    I (Zac) have not been able to get dynesty to converge on the correct evidence for this problem. rinse appears to converge within seconds to a believable evidence and stable posteriors.
    """)
    return


@app.cell
def _():
    # Data generated exactly as in the dynesty notebook.
    rstate = np.random.default_rng(916301)
    x = rstate.uniform(0, 2 * np.pi, size=100)
    x.sort()

    fa, fb = 4.2 / 4, 42 / 10
    na, nb_ = 0.8, 0.3
    pa, pb = 0.1, 2.4
    sigma = 0.2

    ypred = np.exp(na * np.sin(x * fa + pa) + nb_ * np.sin(x * fb + pb))
    y = rstate.normal(ypred, sigma)

    labels = [r"$\log n_a$", r"$\log f_a$", r"$p_a$",
              r"$\log n_b$", r"$\log f_b$", r"$p_b$", r"$\log \sigma$"]
    truths = np.array([np.log10(na), np.log10(fa), pa,
                       np.log10(nb_), np.log10(fb), pb, np.log10(sigma)])
    return labels, truths, x, y, ypred


@app.cell
def _(x, y, ypred):
    _fig, _ax = plt.subplots(figsize=(8, 3.2))
    _ax.plot(x, y, "kx", label="data")
    _ax.plot(x, ypred, "o", color="C3", alpha=0.6, ms=4, label="true model")
    _ax.set_xlabel("x")
    _ax.set_ylabel("y")
    _ax.legend()
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## The model in numba

    rinse needs both functions compiled with numba. `args` is the tuple `(x, y)`, so
    one compiled sampler serves any dataset with the same array types.
    """)
    return


@app.cell
def _():
    @nb.njit(nogil=True)
    def prior_transform(u, theta, args):
        theta[0] = 4 * u[0] - 2          # log10 n_a
        theta[1] = 4 * u[1] - 2          # log10 f_a
        theta[2] = 2 * np.pi * u[2]      # p_a
        theta[3] = 4 * u[3] - 2          # log10 n_b
        theta[4] = 4 * u[4] - 2          # log10 f_b
        theta[5] = 2 * np.pi * u[5]      # p_b
        theta[6] = 2 * u[6] - 2          # log10 sigma

    @nb.njit(nogil=True)
    def loglike(theta, args):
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

    return loglike, prior_transform


@app.cell
def _(loglike, prior_transform):
    sampler = rinse.make_sampler(loglike, prior_transform, ndim=7, periodic=(2, 5))
    return (sampler,)


@app.cell
def _(sampler, x, y):
    _ = sampler.warm((x, y)) # warm-up numba JIT functions
    return


@app.cell
def _(sampler, x, y):
    _t0 = time.perf_counter()

    res = sampler((x, y), n_live=500, f=0.1,store_theta=True, max_draws=2_000_000, tol=float(np.expm1(0.1)))
    wall = time.perf_counter() - _t0
    ess_val, w_max = rinse.ess(res)
    return ess_val, res, w_max, wall


@app.cell(hide_code=True)
def _(ess_val, res, w_max, wall):
    mo.md(f"""
    **Status:** {rinse.status_text(res)}

    | estimate | ln Z |
    |---|---|
    | rinse (importance) | {res.log_Z:.3f} ± {res.log_Z_err_strat:.3f} |
    | nested sampling, same run | {res.log_Z_ns:.3f} ± {res.log_Z_ns_err:.3f} |

    Difference: {res.log_Z - res.log_Z_ns:+.3f} nats. Information
    H = {res.H_ns:.2f} nats.

    {res.n_like:,} likelihood calls, {res.n_iter:,} iterations,
    {len(res.ell_vol)} ellipsoids in the final bound,
    ESS = {ess_val:,.0f} (largest weight {w_max:.2e}), {wall:.1f} s wall time.
    """)
    return


@app.cell
def _():
    mo.md(r"""
    ## The posterior

    Raw samples are bimodal because of the $a \leftrightarrow b$ symmetry, so their
    means are meaningless. The summary below relabels each sample so that
    $f_a < f_b$, and wraps the phases into $(-\pi, \pi]$ so the mode at $p_a \approx 0.1$
    is not cut in two.
    """)
    return


@app.cell
def _(ess_val, res):
    samples, n_eff = rinse.resample_equal(res, size=int(ess_val), rng=np.random.default_rng(0))

    # Canonical labelling: component a is the one with the lower frequency.
    _swap = samples[:, 1] > samples[:, 4]
    canon = samples.copy()
    canon[_swap, 0:3] = samples[_swap, 3:6]
    canon[_swap, 3:6] = samples[_swap, 0:3]
    for _j in (2, 5):
        canon[:, _j] = np.angle(np.exp(1j * canon[:, _j]))
    frac_swapped = _swap.mean()
    return canon, frac_swapped, samples


@app.cell
def _(canon, frac_swapped, labels, truths):
    _rows = []
    for _j, _lab in enumerate(labels):
        _lo, _med, _hi = np.percentile(canon[:, _j], [16, 50, 84])
        _z = (_med - truths[_j]) / (0.5 * (_hi - _lo))
        _rows.append(f"| {_lab} | {truths[_j]:.3f} | {_med:.3f} "
                     f"(+{_hi - _med:.3f} / −{_med - _lo:.3f}) | {_z:+.1f} |")
    mo.md(
        f"Fraction of posterior mass in the swapped mode ($f_a > f_b$): "
        f"**{frac_swapped:.3f}** (the two modes are exact mirror images, so 0.5 is "
        f"expected).\n\n"
        "| parameter | truth | median (68%) | offset / σ |\n|---|---|---|---|\n"
        + "\n".join(_rows)
    )
    return


@app.cell
def _(labels, samples, truths):
    _fig, _axes = plt.subplots(2, 4, figsize=(12, 5.5))
    _alt = truths.copy()          # truths with the components swapped
    _alt[0:3], _alt[3:6] = truths[3:6], truths[0:3]
    for _j, _ax in enumerate(_axes.flat[:7]):
        _ax.hist(samples[:, _j], bins=100, color="C0", alpha=0.7)
        _ax.axvline(truths[_j], color="C3")
        _ax.axvline(_alt[_j], color="C3", ls="--")
        _ax.set_xlabel(labels[_j])
        _ax.set_yticks([])
    _ax = _axes.flat[7]
    _ax.plot(samples[:, 1], samples[:, 4], ",", alpha=0.3)
    _ax.plot([truths[1], truths[4]], [truths[4], truths[1]], "r*", ms=10)
    _ax.set_xlabel(labels[1])
    _ax.set_ylabel(labels[4])
    _fig.suptitle("Raw posterior (solid: truth, dashed: truth with a and b swapped)")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(canon, x, y, ypred):
    _xx = np.linspace(0, 2 * np.pi, 400)
    _th = canon[np.random.default_rng(1).choice(len(canon), 200)]
    _curves = np.exp(10 ** _th[:, [0]] * np.sin(10 ** _th[:, [1]] * _xx + _th[:, [2]])
                     + 10 ** _th[:, [3]] * np.sin(10 ** _th[:, [4]] * _xx + _th[:, [5]]))
    _lo, _med, _hi = np.percentile(_curves, [2.5, 50, 97.5], axis=0)
    _fig, _ax = plt.subplots(figsize=(8, 3.2))
    _ax.fill_between(_xx, _lo, _hi, color="C0", alpha=0.3, label="95% band")
    _ax.plot(_xx, _med, color="C0", label="posterior median")
    _ax.plot(x, ypred, "o", color="C3", alpha=0.6, ms=4, label="true model")
    _ax.plot(x, y, "kx", label="data")
    _ax.set_xlabel("x")
    _ax.set_ylabel("y")
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Multiple Runs Compared

    Run-time for all the tests is approximately two minutes.
    """)
    return


@app.cell
def _(sampler, x, y):
    MULTI_NREPEAT = 5
    MULTI_NLIVE = [100, 200, 300, 500, 1000, 2000]
    MULTI_NLIVE_REPEAT = [n for n in MULTI_NLIVE for _ in range(MULTI_NREPEAT)]
    MULTI_EVIDENCE = []
    MULTI_EVIDENCE_ERROR = []
    for _M_NL in tqdm(MULTI_NLIVE_REPEAT):
        _M_res = sampler((x, y), n_live=_M_NL, f=0.1,store_theta=True, max_draws=2_000_000, tol=float(np.expm1(0.1)))
        MULTI_EVIDENCE.append(_M_res.log_Z)
        MULTI_EVIDENCE_ERROR.append(_M_res.log_Z_err_strat)
    return MULTI_EVIDENCE, MULTI_EVIDENCE_ERROR, MULTI_NLIVE_REPEAT


@app.cell
def _(MULTI_EVIDENCE, MULTI_EVIDENCE_ERROR, MULTI_NLIVE_REPEAT):
    plt.errorbar(MULTI_NLIVE_REPEAT+np.random.uniform(-10,10, len(MULTI_NLIVE_REPEAT)), MULTI_EVIDENCE, yerr=MULTI_EVIDENCE_ERROR, fmt="o")
    plt.xscale("log")

    _MED=np.median(MULTI_EVIDENCE)
    plt.axhline(_MED)
    plt.ylim(_MED+0.01*_MED, _MED-0.01*_MED)
    plt.show()
    return


@app.cell
def _():
    run_dynesty = mo.ui.switch(label="also run dynesty for comparison (slow: a few minutes)",
                               value=False)
    mo.vstack([
        mo.md("## Comparison with dynesty\n\nThe dynesty settings follow its example "
              "(`rslice`, `periodic=[2, 5]`), but with a static sampler and 500 live points "
              "so it finishes in reasonable time. Needs `pip install dynesty`."),
        run_dynesty,
    ])
    return (run_dynesty,)


@app.cell
def _(run_dynesty, x, y):
    mo.stop(not run_dynesty.value, mo.md("*dynesty run switched off.*"))
    import dynesty

    def _pt(u):
        v = np.empty_like(u)
        v[0] = u[0] * 4 - 2
        v[1] = u[1] * 4 - 2
        v[2] = u[2] * 2 * np.pi
        v[3] = u[3] * 4 - 2
        v[4] = u[4] * 4 - 2
        v[5] = u[5] * 2 * np.pi
        v[6] = u[6] * 2 - 2
        return v

    def _ll(v):
        na, fa, pa, nb_, fb, pb, s = (10 ** v[0], 10 ** v[1], v[2],
                                      10 ** v[3], 10 ** v[4], v[5], 10 ** v[6])
        m = np.exp(na * np.sin(x * fa + pa) + nb_ * np.sin(x * fb + pb))
        ll = -0.5 * np.sum((m - y) ** 2 / s ** 2 + np.log(2 * np.pi * s ** 2))
        return ll if np.isfinite(ll) else -1e300
    # rstate = np.random.default_rng(916301)
    _t0 = time.perf_counter()
    _ds = dynesty.NestedSampler(_ll, _pt, 7, periodic=[2, 5], nlive=2000,sample="rslice",
                                rstate=np.random.default_rng(916301))
    _ds.run_nested(print_progress=True)
    dres = _ds.results
    dyn_wall = time.perf_counter() - _t0
    return dres, dyn_wall


@app.cell
def _(dres, dyn_wall, res, wall):
    mo.md(f"""
    | sampler | ln Z | likelihood calls | wall time |
    |---|---|---|---|
    | rinse (importance) | {res.log_Z:.3f} ± {res.log_Z_err_strat:.3f} | {res.n_like:,} | {wall:.1f} s |
    | rinse (NS estimate) | {res.log_Z_ns:.3f} ± {res.log_Z_ns_err:.3f} | (same run) | |
    | dynesty | {dres.logz[-1]:.3f} ± {dres.logzerr[-1]:.3f} | {int(dres.ncall.sum()):,} | {dyn_wall:.1f} s |
    """)
    return


if __name__ == "__main__":
    app.run()
