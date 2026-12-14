# Adapted from the petitRADTRANS basic retrieval tutorial (including prt_data/hst_example_clear_spec.txt),
# Copyright (c) 2019-2024 Paul Mollière, MIT License.

import marimo

__generated_with = "0.23.10"
app = marimo.App(width="medium")

with app.setup:
    import os

    # As in the pRT tutorial: keep numpy from parallelising on its own.
    os.environ["OMP_NUM_THREADS"] = "1"

    import tempfile
    import time

    import corner
    import marimo as mo
    import matplotlib.pyplot as plt
    import numba as nb
    import numpy as np
    from petitRADTRANS import physical_constants as cst
    from petitRADTRANS.chemistry.utils import compute_mean_molar_masses
    from petitRADTRANS.fortran_rebin import fortran_rebin as frebin
    from petitRADTRANS.math import convolve
    from petitRADTRANS.physics import temperature_profile_function_isothermal
    from petitRADTRANS.retrieval import Retrieval, RetrievalConfig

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
    # petitRADTRANS basic retrieval, with rinse instead of MultiNest

    This reproduces the
    [petitRADTRANS basic retrieval tutorial](https://petitradtrans.readthedocs.io/en/latest/content/notebooks/retrieval_basic.html)
    (pRT 3.4.0): an isothermal, free-chemistry transmission spectrum of a sub-Neptune,
    fitted to simulated HST data. The configuration, model function, opacities and
    data are the tutorial's. Only the sampler changes: pRT's `retrieval.run()` calls
    MultiNest, while here rinse samples the same prior and the same likelihood through
    thin numba wrappers.

    Two small departures from the tutorial's code, neither of which changes the model:

    * `_compute_gravity` lives in `petitRADTRANS.retrieval.models`, which needs the
      optional `species` package. For a `log_g` + `planet_radius` model it returns
      $g = 10^{\log g}$ and the radius unchanged, so the model function below computes
      that directly.
    * pRT returns $-10^{99}$ for an invalid model (mass fractions summing above 1).
      The wrapper turns that into $-\infty$, which rinse treats as zero weight; for
      MultiNest the two are the same.

    Opacities: H$_2$O (POKAZATEL), CH$_4$ (HITEMP), CO$_2$ (UCL-4000) and CO (HITEMP),
    correlated-k at $R = 1000$, binned down to $R = 120$ by pRT on first use, plus
    H$_2$–H$_2$ and H$_2$–He CIA and H$_2$/He Rayleigh scattering. The data file is
    the tutorial's `hst_example_clear_spec.txt`, copied to `examples/prt_data/`.
    """)
    return


@app.function
def retrieval_model_spec_iso(prt_object, parameters, pt_plot_mode=False, amr=False):
    """The tutorial's model: isothermal profile, vertically constant (free)
    abundances, grey opaque cloud.  Returns wavelengths [micron] and
    (R_p / R_*)^2."""
    pressures = prt_object._pressures / 1e6  # cgs -> bar
    p_reference = 0.01  # bar
    temperatures = temperature_profile_function_isothermal(
        pressures, parameters["temperature"].value
    )
    if pt_plot_mode:
        return pressures, temperatures

    mass_fractions = {}
    msum = 0.0
    for species in prt_object.line_species:
        spec = species.split(".R")[0]  # binned-down tables are named e.g. 'CO2.R120'
        mass_fractions[species] = 10 ** parameters[spec].value * np.ones_like(pressures)
        msum += 10 ** parameters[spec].value
    if msum > 1.0:
        return None, None
    mass_fractions["H2"] = 0.766 * (1.0 - msum) * np.ones_like(pressures)
    mass_fractions["He"] = 0.234 * (1.0 - msum) * np.ones_like(pressures)
    mean_molar_masses = compute_mean_molar_masses(mass_fractions)

    # pRT's _compute_gravity for a log_g + planet_radius model
    gravity = 10 ** parameters["log_g"].value
    planet_radius = parameters["planet_radius"].value

    wavelengths, transit_radii, _ = prt_object.calculate_transit_radii(
        temperatures=temperatures,
        mass_fractions=mass_fractions,
        reference_gravity=gravity,
        mean_molar_masses=mean_molar_masses,
        planet_radius=planet_radius,
        reference_pressure=p_reference,
        opaque_cloud_top_pressure=1e1 ** parameters["log_Pcloud"].value,
        frequencies_to_wavelengths=True,
    )
    return wavelengths * 1e4, (transit_radii / parameters["stellar_radius"].value) ** 2.0


@app.cell
def _():
    # The tutorial's configuration, in one cell so that marimo runs it as a unit.
    retrieval_config = RetrievalConfig(
        retrieval_name="hst_example_clear_spec",
        run_mode="retrieve",
        amr=False,
        scattering_in_emission=False,
    )
    retrieval_config.add_parameter("stellar_radius", False, value=0.651 * cst.r_sun)
    retrieval_config.add_parameter(
        "log_g", True, transform_prior_cube_coordinate=lambda x: 2.0 + 3.5 * x
    )
    retrieval_config.add_parameter(
        "planet_radius",
        True,
        transform_prior_cube_coordinate=lambda x: (0.2 + 0.2 * x) * cst.r_jup_mean,
    )
    retrieval_config.add_parameter(
        "temperature", True, transform_prior_cube_coordinate=lambda x: 300.0 + 2000.0 * x
    )
    retrieval_config.add_parameter(
        "log_Pcloud", True, transform_prior_cube_coordinate=lambda x: -6.0 + 8.0 * x
    )

    retrieval_config.set_rayleigh_species(["H2", "He"])
    retrieval_config.set_continuum_opacities(["H2-H2", "H2-He"])
    retrieval_config.set_line_species(
        ["H2O__POKAZATEL", "CH4__HITEMP", "CO2", "CO-NatAbund__HITEMP"],
        eq=False,
        abund_lim=(-6.0, 0.0),
    )

    retrieval_config.add_data(
        "HST",
        str(mo.notebook_dir() / "prt_data" / "hst_example_clear_spec.txt"),
        model_generating_function=retrieval_model_spec_iso,
        line_opacity_mode="c-k",
        data_resolution=60,
        model_resolution=120,
    )
    return (retrieval_config,)


@app.cell
def _(retrieval_config):
    # pRT writes run files into output_directory; rinse needs none of them,
    # so they go to a temporary folder.
    retrieval = Retrieval(
        retrieval_config,
        output_directory=tempfile.mkdtemp(prefix="prt_rinse_"),
        use_mpi=False,
        evaluate_sample_spectra=False,
        use_prt_plot_style=False,
        ultranest=False,
    )
    free_names = [k for k, p in retrieval_config.parameters.items() if p.is_free_parameter]
    hst = retrieval_config.data["HST"]
    return free_names, hst, retrieval


@app.cell
def _():
    mo.md(r"""
    ## numba wrappers around petitRADTRANS

    rinse runs its whole loop as compiled numba code, so both model functions must be
    `njit` functions with the signatures `prior_transform(u, theta, args)` and
    `loglike(theta, args)`.

    * **Prior.** The tutorial's priors are the lambdas in `add_parameter` and the
      `abund_lim=(-6, 0)` uniform priors on the log mass fractions. They are linear
      maps, written out in numba below in pRT's parameter order and checked against
      pRT's own `Retrieval.prior`.
    * **Likelihood.** The radiative transfer is pRT's (Python driving Fortran), so it
      cannot be compiled by numba. `nb.objmode` lets the compiled `loglike` step back
      into Python for exactly one call: `Retrieval.log_likelihood`, the function
      MultiNest calls. It sets the parameters, runs the model, convolves it to the
      data's resolution ($R = 60$), rebins it to the data and returns the Gaussian
      $\ln L$ including its normalisation. rinse therefore samples exactly the
      tutorial's posterior. One call costs tens of milliseconds, so the cost of
      leaving compiled code is negligible.
    """)
    return


@app.cell
def _(retrieval):
    R_JUP = cst.r_jup_mean

    @nb.njit()
    def prior_transform(u, theta, args):
        theta[0] = 2.0 + 3.5 * u[0]  # log_g [cgs]
        theta[1] = (0.2 + 0.2 * u[1]) * R_JUP  # planet_radius [cm]
        theta[2] = 300.0 + 2000.0 * u[2]  # temperature [K]
        theta[3] = -6.0 + 8.0 * u[3]  # log_Pcloud [bar]
        for j in range(4, 8):  # log10 mass fractions: H2O, CH4, CO2, CO
            theta[j] = -6.0 + 6.0 * u[j]

    def _prt_log_l(theta):
        v = retrieval.log_likelihood(np.array(theta))
        return -np.inf if v <= -1e98 else float(v)  # pRT's invalid-model value -> -inf

    @nb.njit()
    def loglike(theta, args):
        with nb.objmode(v="float64"):
            v = _prt_log_l(theta)
        return v

    return R_JUP, loglike, prior_transform


@app.cell
def _(free_names, loglike, prior_transform, retrieval):
    # Checks: the numba prior against pRT's, and the wrapper against the
    # tutorial's best fit (MultiNest's maximum, ln L = 172.32).
    _rng = np.random.default_rng(0)
    _worst = 0.0
    for _ in range(1000):
        _u = _rng.random(8)
        _a = np.empty(8)
        prior_transform(_u, _a, np.empty(0))
        _b = retrieval.prior(_u.copy())
        _worst = max(_worst, np.max(np.abs(_a - _b) / np.abs(_b)))

    tutorial_best = np.array([2.74209718736825, 1635752360.22101, 852.6696022849248,
                              1.8713243922076401, -2.4379260627288124, -2.672435452971601,
                              -5.615758586571792, -3.1393823614914034])
    _t0 = time.perf_counter()
    _n = 20
    for _ in range(_n):
        _ll_best = loglike(tutorial_best, np.empty(0))
    _ms = (time.perf_counter() - _t0) / _n * 1e3

    mo.md(f"""
    | check | result |
    |---|---|
    | free parameters, in pRT's order | {", ".join(f"`{n}`" for n in free_names)} |
    | numba prior vs `Retrieval.prior`, 1000 random points | max relative difference {_worst:.1e} |
    | ln L at the tutorial's best fit, through the numba wrapper | {_ll_best:.4f} (tutorial: 172.32) |
    | one likelihood call | {_ms:.1f} ms |
    """)
    return (tutorial_best,)


@app.cell
def _():
    mo.md(r"""
    ## Running rinse

    The settings match the tutorial's MultiNest run as closely as the two samplers allow:

    | pRT / MultiNest | rinse |
    |---|---|
    | `n_live_points=40` | `n_live=40` |
    | `sampling_efficiency=0.8`: each ellipsoid enlarged to its volume / 0.8 | `f=0.8`: each bound enlarged to $X / 0.8$ |
    | `log_z_convergence=0.5`: stop once $\ln(Z + L_{\max} X) - \ln Z < 0.5$ | `tol` $= e^{0.5} - 1$: stop once $L_{\max} X < $ `tol` $Z$ |
    | seed 12345 | `seed=12345` |
    """)
    return


@app.cell
def _(loglike, prior_transform):
    N_LIVE = 100  # MultiNest: n_live_points=40
    F = 0.3  # MultiNest: sampling_efficiency=0.8
    TOL = float(np.expm1(0.5))  # MultiNest: log_z_convergence=0.5
    SEED = 12345
    sampler = rinse.make_sampler(loglike, prior_transform, ndim=8)
    return F, N_LIVE, SEED, TOL, sampler


@app.cell
def _(sampler):
    _ = sampler.warm(np.empty(0))
    return


@app.cell
def _(F, N_LIVE, SEED, TOL, sampler):
    _t0 = time.perf_counter()
    res = sampler(np.empty(0), n_live=N_LIVE, f=F, tol=TOL, seed=SEED, store_theta=True)
    wall = time.perf_counter() - _t0
    return res, wall


@app.cell
def _(res, wall):
    _ess, _wmax = rinse.ess(res)
    mo.md(f"""
    **Status:** {rinse.status_text(res)}

    | | rinse | MultiNest, tutorial |
    |---|---|---|
    | ln Z, importance estimate | **{res.log_Z:.3f} ± {res.log_Z_err_strat:.3f}** | 156.75 ± 0.05 (reported as 156.8 ± 0.1) |
    | ln Z, nested-sampling estimate | {res.log_Z_ns:.3f} ± {res.log_Z_ns_err:.3f} | 159.07 ± 0.53 |
    | highest ln L found | {res.log_l.max():.3f} | 172.32 |
    | likelihood calls | {res.n_like:,} | 1,752 |
    | wall time | {wall / 60:.1f} min | 2.1 min |

    Information H = {res.H_ns:.2f} nats; effective sample size {_ess:,.0f}
    (largest weight {_wmax:.2e}); {res.n_vetoed} prior draws vetoed for mass
    fractions summing above 1.
    """)
    return


@app.cell
def _(R_JUP, free_names, res):
    # The tutorial's MultiNest posterior (mean +- sd from pyMultiNest's analyser).
    _tutorial = {
        "log_g": (2.765, 0.070),
        "planet_radius": (1623579503 / R_JUP, 53304647 / R_JUP),
        "temperature": (923, 144),
        "log_Pcloud": (0.1, 1.1),
        "H2O__POKAZATEL": (-2.58, 0.57),
        "CH4__HITEMP": (-2.59, 0.45),
        "CO2": (-3.4, 1.3),
        "CO-NatAbund__HITEMP": (-3.6, 1.6),
    }
    _s = rinse.summary(res, names=free_names)
    _rows = []
    for _k in free_names:
        _scale = 1.0 / R_JUP if _k == "planet_radius" else 1.0
        _m, _sd = _s[_k]["mean"] * _scale, _s[_k]["sd"] * _scale
        _q16, _q50, _q84 = (_s[_k][q] * _scale for q in ("q16", "q50", "q84"))
        _tm, _tsd = _tutorial[_k]
        _rows.append(f"| `{_k}` | {_m:.3f} ± {_sd:.3f} | {_q50:.3f} (+{_q84 - _q50:.3f} / "
                     f"−{_q50 - _q16:.3f}) | {_tm:.3f} ± {_tsd:.3f} |")
    mo.md(
        "## Posterior\n\nPlanet radius in Jupiter radii, abundances as log10 mass "
        "fractions.\n\n| parameter | rinse mean ± sd | rinse median (68%) | "
        "MultiNest mean ± sd (tutorial) |\n|---|---|---|---|\n" + "\n".join(_rows)
    )
    return


@app.cell
def _(hst, res, retrieval):
    def binned_model(theta):
        """pRT's model for theta, convolved to R = 60 and rebinned to the data
        (what the likelihood compares), plus the unbinned model."""
        _, _wls, _specs, _, _ = retrieval.log_likelihood(np.array(theta), return_model=True)
        _wl, _sp = _wls[0], _specs[0]
        _conv = convolve(input_wavelength=_wl, input_flux=_sp, instrument_res=hst.data_resolution)
        return frebin.rebin_spectrum_bin(_wl, _conv, hst.wavelengths, hst.wavelength_bin_widths), _wl, _sp

    best_theta = res.theta[np.argmax(np.where(res.valid, res.log_l, -np.inf))]
    best_binned, best_wl, best_spec = binned_model(best_theta)

    post_samples, _ = rinse.resample_equal(res, rng=np.random.default_rng(1))
    _pick = post_samples[np.random.default_rng(2).choice(len(post_samples), 100)]
    band = np.percentile(np.array([binned_model(_t)[0] for _t in _pick]), [2.5, 16, 84, 97.5], axis=0)
    return band, best_binned, best_spec, best_wl, post_samples


@app.cell
def _(band, best_binned, best_spec, best_wl, hst):
    _chi2 = np.sum(((best_binned - hst.spectrum) / hst.uncertainties) ** 2)
    _dof = hst.spectrum.size - 8
    _fig, (_ax, _axr) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1]})
    _s = 1e6  # ppm
    _ax.fill_between(hst.wavelengths, band[0] * _s, band[3] * _s, color="C0", alpha=0.2,
                     label="95% posterior band")
    _ax.fill_between(hst.wavelengths, band[1] * _s, band[2] * _s, color="C0", alpha=0.35,
                     label="68% posterior band")
    _keep = (best_wl > hst.wavelengths.min() - 0.05) & (best_wl < hst.wavelengths.max() + 0.05)
    _ax.plot(best_wl[_keep], best_spec[_keep] * _s, color="0.5", lw=0.8, label="best fit, R = 120")
    _ax.plot(hst.wavelengths, best_binned * _s, "o-", color="C0", ms=3, label="best fit, binned")
    _ax.errorbar(hst.wavelengths, hst.spectrum * _s, hst.uncertainties * _s, fmt="ko", ms=3,
                 label="HST (simulated)")
    _ax.set_ylabel(r"$(R_{\rm P}/R_*)^2$ [ppm]")
    _ax.set_title(f"best fit: $\\chi^2$ = {_chi2:.2f}, $\\chi^2$/DoF = {_chi2 / _dof:.2f}")
    _ax.legend(fontsize=8)
    _axr.errorbar(hst.wavelengths, (hst.spectrum - best_binned) / hst.uncertainties,
                  np.ones_like(hst.wavelengths), fmt="ko", ms=3)
    _axr.axhline(0, color="C0")
    _axr.set_ylabel(r"residual / $\sigma$")
    _axr.set_xlabel("wavelength [micron]")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(R_JUP, post_samples, tutorial_best):
    _labels = [r"$\log g$", r"$R_{\rm P}$ [$R_{\rm Jup}$]", r"$T$ [K]", r"$\log P_{\rm cloud}$",
               r"H$_2$O", r"CH$_4$", r"CO$_2$", "CO"]
    _x = post_samples.copy()
    _x[:, 1] /= R_JUP
    _tb = tutorial_best.copy()
    _tb[1] /= R_JUP
    _fig = corner.corner(_x, labels=_labels, truths=_tb, truth_color="C3", show_titles=True,
                         title_kwargs={"fontsize": 9}, label_kwargs={"fontsize": 10},
                         quantiles=[0.16, 0.5, 0.84], smooth=1)
    _fig.suptitle("rinse posterior (red: the tutorial's MultiNest best fit)", y=1.01)
    plt.gcf()
    return


if __name__ == "__main__":
    app.run()
