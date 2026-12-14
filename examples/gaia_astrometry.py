import marimo

__generated_with = "0.23.10"
app = marimo.App(width="medium")

with app.setup:
    import math
    import time

    import marimo as mo
    import matplotlib.pyplot as plt
    import numba as nb
    import numpy as np
    import pandas as pd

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
    # Screening Gaia DR4 epoch astrometry for companions

    Gaia DR4 publishes epoch astrometry: for every source, the position measured along the
    scan direction at each of its field-of-view transits over 5.5 years. A star with an
    unseen companion moves around the system's centre of mass, and that small orbit is
    added to its parallax and proper motion. Whether a star has such an orbit is a model
    comparison, and the Bayes factor

    $$\ln B = \ln Z_\mathrm{orbit} - \ln Z_\mathrm{single}$$

    answers it directly. That needs one evidence per star, for up to $10^8$ stars. So the
    sampler has to be quick, and it must not be rebuilt for every star.

    This notebook runs rinse on **real DR4 epoch astrometry for 202 stars**:

    - **93 M dwarfs within 10 pc**, from the Gaia Catalogue of Nearby Stars (GCNS). Many
      of them are in binaries, and DR4 solves a few as orbits;
    - **109 field stars**, drawn at random from the GCNS (G = 10–15, RUWE < 1.4, no
      resolved neighbour). Most should have no detectable companion, so they show what
      the null looks like on real data. The draw also picked G 112-50, which is kept
      once, as a nearby M dwarf.

    The analysis is a survey in two passes:

    1. **screen** every star with a modest live set and rinse's futility exit,
       which stops a run as soon as ln B can no longer reach the detection threshold;
    2. **refine** the candidates with more live points and two seeds.

    One sampler is compiled once and reused for every star. Each star's data is passed as
    a tuple of arrays (`args`), and every star has the same array types, so they all share
    the same compiled code.
    """)
    return


@app.cell
def _():
    _dir = mo.notebook_dir() / "data"
    stars = pd.read_csv(_dir / "gaia_dr4_stars.csv", dtype={"source_id": str})
    for _c in ("name", "gaia_candidate_id", "nss_solution_type"):
        stars[_c] = stars[_c].fillna("")
    stars = stars.set_index("source_id")
    epochs = pd.read_csv(_dir / "gaia_dr4_epochs.csv", dtype={"source_id": str})

    def star_args(g):
        """(t, sin psi, cos psi, parallax factor, centred abscissa, sigma) for one star."""
        t, psi, fp, w, sg = (np.ascontiguousarray(g[_k].to_numpy(), dtype=np.float64) for _k in
                             ("t_yr", "scan_angle_rad", "parallax_factor", "abscissa_mas", "sigma_mas"))
        sp, cp = np.sin(psi), np.cos(psi)
        # Centre on the weighted 5-parameter least-squares solution: the abscissae are
        # absolute coordinates (up to 10^4 mas for fast-moving nearby stars), and only the
        # residuals about the single-star solution carry information about an orbit.
        X = np.column_stack([sp, cp, t * sp, t * cp, fp])
        beta = np.linalg.lstsq(X / sg[:, None], w / sg, rcond=None)[0]
        return (t, sp, cp, fp, w - X @ beta, sg)

    data = {_sid: star_args(_g) for _sid, _g in epochs.groupby("source_id", sort=False)}
    BASELINE = float(epochs.t_yr.max() - epochs.t_yr.min())

    def label(sid):
        """A star's common name, or its Gaia source_id."""
        return stars.loc[sid, "name"] or f"Gaia DR4 {sid}"

    return BASELINE, data, epochs, label, stars


@app.cell(hide_code=True)
def _(BASELINE, data, epochs, stars):
    _n = stars.n_transits
    mo.md(f"""
    ## The data

    | | |
    |---|---|
    | stars | {len(data)} ({(stars["sample"] == "nearby M dwarf").sum()} nearby M dwarfs, {(stars["sample"] == "field").sum()} field stars) |
    | transits | {len(epochs):,} in all; {int(_n.min())}–{int(_n.max())} per star, median {int(_n.median())} |
    | along-scan error per transit | median {epochs.sigma_mas.median():.3f} mas |
    | baseline | {BASELINE:.2f} yr |
    | DR4 astrometric orbits among them | {stars.nss_solution_type.str.contains("Orbital|AstroSpectro").sum()} |
    | DR4 acceleration solutions among them | {stars.nss_solution_type.str.contains("Jerk|Accel").sum()} |

    The files in `examples/data/` were made from the DR4 DataLink `EPOCH_ASTROMETRY`
    product, one file per source. Only the CCD measurements used by AGIS (Gaia's
    astrometric solution) are kept. The CCDs of each field-of-view transit are combined
    into one along-scan measurement by their inverse-variance mean. Times are in years
    from the DR4 reference epoch J2017.5.

    Nearby stars with a known radial velocity also show perspective acceleration: their
    distance and proper motion change over the baseline, which bends their path on the
    sky. Barnard's star bends by about 1.3 mas/yr². This is not a companion, so it was
    computed from the DR4 proper motion and parallax and the radial velocity, then
    subtracted from the abscissae. `gaia_dr4_stars.csv` also lists Gaia's own
    non-single-star (NSS) solution for each star, if it has one: an orbit, or an acceleration.

    *This work has made use of data from the European Space Agency (ESA) mission Gaia
    (<https://www.cosmos.esa.int/gaia>), processed by the Gaia Data Processing and Analysis
    Consortium (DPAC, <https://www.cosmos.esa.int/web/gaia/dpac/consortium>). Funding for
    the DPAC has been provided by national institutions, in particular the institutions
    participating in the Gaia Multilateral Agreement.*
    """)
    return


@app.cell
def _(data, label, stars):
    EXAMPLES = ["1870912806702204800", "3200303384927512960", "2079073928612821760", "1355264565043431040"]
    _fig, _axes = plt.subplots(1, 4, figsize=(18, 4.2))
    for _ax, _sid in zip(_axes, EXAMPLES):
        _t, _sp, _cp, _fp, _w, _sg = data[_sid]
        _ax.errorbar(_t, _w, _sg, fmt="o", ms=3, color="k", lw=0.8)
        _ax.axhline(0, color="0.6", lw=0.8)
        _nss = stars.loc[_sid, "nss_solution_type"]
        _ax.set_title(f"{label(_sid)}\n" + (f"DR4 NSS: {_nss}" if _nss else "no DR4 NSS solution"), fontsize=14)
        _ax.set_xlabel("$t$ [yr from J2017.5]", fontsize=16)
    _axes[0].set_ylabel("residual [mas]", fontsize=16)
    _fig.tight_layout()
    mo.vstack([
        mo.md("Along-scan residuals from each star's best single-star (5-parameter) solution, "
              "for a field star, the DR4 planet candidate LP 655-48 (Gaia-ASOI-03635), "
              "the wide binary GJ 1245 B and the 15-day binary G 203-47 A. "
              "The vertical scales run from 0.1 to 10 mas."),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Model

    Each transit $i$ measures one number: the along-scan abscissa $w_i$, with error
    $\sigma_i$, at time $t_i$, scan angle $\psi_i$ and parallax factor $f_i$. The
    photocentre's offset $(\Delta\alpha^*, \Delta\delta)$ is projected onto the scan
    direction:

    $$w_i = \underbrace{\Delta\alpha^*_0 \sin\psi_i + \Delta\delta_0 \cos\psi_i
      + t_i(\mu_{\alpha^*}\sin\psi_i + \mu_\delta \cos\psi_i) + \varpi f_i}_{\text{5 astrometric parameters}}
      + \underbrace{(BX_i + GY_i)\sin\psi_i + (AX_i + FY_i)\cos\psi_i}_{\text{orbit}}
      + \epsilon_i,$$

    where $X = \cos E - e$ and $Y = \sqrt{1 - e^2}\,\sin E$ follow from Kepler's
    equation $E - e\sin E = M_0 + 2\pi t / P$. The Thiele–Innes constants $A, B, F, G$
    hold the photocentre orbit's size and orientation. The noise is
    $\epsilon_i \sim N(0, \sigma_i^2 + J^2)$, with an excess-noise term (jitter) $J$
    for errors the pipeline does not report.

    The model is **linear** in the 5 astrometric parameters and the 4 Thiele–Innes
    constants. With Gaussian priors on them, those 9 parameters integrate out exactly:
    a 9 × 9 Cholesky factorisation per likelihood call. That leaves rinse 5 nonlinear
    parameters:

    | parameter | meaning | prior |
    |---|---|---|
    | $\ln P$ | orbital period [yr] | uniform, $P$ from 10 d to $3\times$ the baseline (16.5 yr) |
    | $e$ | eccentricity | $U(0, 0.95)$ |
    | $M_0$ | mean anomaly at J2017.5 | $U(0, 2\pi)$, periodic |
    | $\ln s$ | scale of the Thiele–Innes prior, $A, B, F, G \sim N(0, s^2)$ [mas] | uniform, $s$ from 0.01 to 100 mas |
    | $\ln J$ | excess noise [mas] | uniform, $J$ from 0.003 to 3 mas |
    | 5 astrometric | position, proper motion, parallax | $N(\hat\beta, (100\ \mathrm{mas})^2)$ each, integrated out |

    The single-star model is the same without the orbit. Its only nonlinear parameter is
    $J$, so its evidence is a one-dimensional integral, done by 64-point quadrature in
    $\ln J$. The astrometric priors are centred on the least-squares solution
    $\hat\beta$ and are the same in both models, so their Occam factors almost cancel in
    $\ln B$.

    Orbits longer than the baseline are allowed: a wide companion shows up as a curved
    path (an acceleration), which a long-period arc fits. Such a star is detected, but its
    period runs up against the prior's upper end, so the fit measures only the curvature,
    not the orbit.
    """)
    return


@app.cell
def _():
    TWO_PI = 2.0 * math.pi
    SIG_LIN = 100.0  # mas (mas/yr for proper motion): prior sd of the 5 astrometric parameters
    LNP_LO, LNP_HI = math.log(1.0 / 365.25), math.log(16.5)
    E_MAX = 0.95
    LNS_LO, LNS_HI = math.log(0.01), math.log(100.0)
    LNJ_LO, LNJ_HI = math.log(0.003), math.log(3.0)

    @nb.njit()
    def kepler_E(M, e):
        """Eccentric anomaly by Newton's method."""
        M = M % TWO_PI
        E = M + 0.85 * e * (1.0 if math.sin(M) >= 0.0 else -1.0)
        for _ in range(30):
            d = (E - e * math.sin(E) - M) / (1.0 - e * math.cos(E))
            E -= d
            if abs(d) < 1e-12:
                break
        return E

    @nb.njit()
    def log_l_marg(args, J2, P, e, M0, s):
        """ln L with the linear parameters integrated out against their Gaussian priors:
        5 astrometric parameters, plus the 4 Thiele-Innes constants when P > 0."""
        t, sp, cp, fp, w, sg = args
        p = 9 if P > 0.0 else 5
        F = np.zeros((p, p))  # posterior precision of the linear parameters
        b = np.zeros(p)
        col = np.empty(p)
        sq = math.sqrt(1.0 - e * e)
        out = 0.0
        rr = 0.0
        for i in range(t.size):
            col[0] = sp[i]
            col[1] = cp[i]
            col[2] = t[i] * sp[i]
            col[3] = t[i] * cp[i]
            col[4] = fp[i]
            if p == 9:
                E = kepler_E(M0 + TWO_PI * t[i] / P, e)
                X = math.cos(E) - e
                Y = sq * math.sin(E)
                col[5] = cp[i] * X  # A
                col[6] = sp[i] * X  # B
                col[7] = cp[i] * Y  # F
                col[8] = sp[i] * Y  # G
            v = sg[i] * sg[i] + J2
            iv = 1.0 / v
            out -= 0.5 * math.log(TWO_PI * v)
            rr += w[i] * w[i] * iv
            for j in range(p):
                cj = col[j] * iv
                b[j] += cj * w[i]
                for k in range(j + 1):
                    F[j, k] += cj * col[k]
        for j in range(p):
            lam = 1.0 / (SIG_LIN * SIG_LIN) if j < 5 else 1.0 / (s * s)
            F[j, j] += lam
            out += 0.5 * math.log(lam)
        out -= 0.5 * rr
        # Cholesky F = L L^T in place; add b' F^-1 b / 2 - ln det F / 2
        z = np.empty(p)
        for j in range(p):
            acc = F[j, j]
            for k in range(j):
                acc -= F[j, k] * F[j, k]
            if acc <= 0.0:
                return -np.inf
            L = math.sqrt(acc)
            F[j, j] = L
            out -= math.log(L)
            for i in range(j + 1, p):
                acc = F[i, j]
                for k in range(j):
                    acc -= F[i, k] * F[j, k]
                F[i, j] = acc / L
            acc = b[j]
            for k in range(j):
                acc -= F[j, k] * z[k]
            z[j] = acc / L
            out += 0.5 * z[j] * z[j]
        return out

    @nb.njit()
    def log_z_single(args):
        """ln Z of the single-star model: J integrated over its prior by the trapezoid rule."""
        n_j = 64
        h = (LNJ_HI - LNJ_LO) / (n_j - 1)
        v = np.empty(n_j)
        for k in range(n_j):
            v[k] = log_l_marg(args, math.exp(2.0 * (LNJ_LO + h * k)), -1.0, 0.0, 0.0, 1.0)
        m = v.max()
        acc = 0.0
        for k in range(n_j):
            acc += math.exp(v[k] - m) * (0.5 if (k == 0 or k == n_j - 1) else 1.0)
        return m + math.log(acc * h / (LNJ_HI - LNJ_LO))

    @nb.njit()
    def loglike(theta, args):
        return log_l_marg(args, math.exp(2.0 * theta[4]), math.exp(theta[0]), theta[1], theta[2],
                          math.exp(theta[3]))

    @nb.njit()
    def prior_transform(u, theta, args):
        theta[0] = LNP_LO + (LNP_HI - LNP_LO) * u[0]  # ln P [yr]
        theta[1] = E_MAX * u[1]  # e
        theta[2] = TWO_PI * u[2]  # M0
        theta[3] = LNS_LO + (LNS_HI - LNS_LO) * u[3]  # ln s [mas]
        theta[4] = LNJ_LO + (LNJ_HI - LNJ_LO) * u[4]  # ln J [mas]

    @nb.njit()
    def orbit_xy(t, P, e, M0):
        """X = cos E - e and Y = sqrt(1 - e^2) sin E at times t."""
        X = np.empty(t.size)
        Y = np.empty(t.size)
        for i in range(t.size):
            E = kepler_E(M0 + TWO_PI * t[i] / P, e)
            X[i] = math.cos(E) - e
            Y[i] = math.sqrt(1.0 - e * e) * math.sin(E)
        return X, Y

    return SIG_LIN, log_z_single, loglike, orbit_xy, prior_transform


@app.cell
def _(data, log_z_single, loglike):
    _a = data["3200303384927512960"]
    _theta = np.array([math.log(3.05), 0.5, 1.0, math.log(0.5), math.log(0.05)])

    @nb.njit()
    def _bench(theta, args, n):
        s = 0.0
        for _ in range(n):
            s += loglike(theta, args)
        return s

    _bench(_theta, _a, 2)
    _n = 20_000
    _t0 = time.perf_counter()
    _bench(_theta, _a, _n)
    _us = (time.perf_counter() - _t0) / _n * 1e6
    log_z_single(_a)
    _t0 = time.perf_counter()
    for _ in range(100):
        log_z_single(_a)
    _ms0 = (time.perf_counter() - _t0) / 100 * 1e3
    mo.md(f"""
    | check | result |
    |---|---|
    | one orbit-model likelihood call ({_a[0].size} transits), from compiled code | {_us:.1f} µs |
    | single-star evidence by quadrature (64 nodes) | {_ms0:.2f} ms |
    """)
    return


@app.cell
def _():
    # Survey settings: the screen runs on every star, the refinement on the candidates.
    LOG_B_CRIT = 5.0
    SCREEN = dict(n_live=100, f=0.3, log_b_crit=LOG_B_CRIT, log_x_arm=-3.0, seed=1, store_theta=True)
    REFINE = dict(n_live=500, f=0.1, store_theta=True)
    return LOG_B_CRIT, REFINE, SCREEN


@app.cell(hide_code=True)
def _(SCREEN):
    mo.md(rf"""
    ## Pass 1: screen every star

    The sampler is built once. `warm` compiles it for the type of `args`, a tuple of six
    float64 arrays, which every star shares. Each star then costs only its own run: no
    recompilation, no Python in the loop over draws.

    The screen uses {SCREEN["n_live"]} live points and the **futility exit**. Given the single-star
    evidence (`log_z_null`), rinse tracks an upper bound on the ln B it could still reach,
    and stops once that bound stays below `log_b_crit` = {SCREEN["log_b_crit"]:g} for 5 checks in a row. Stars
    without a companion are the vast majority in a survey, and this makes them cheap. A
    star that stops early only gets an upper estimate of ln B, which is all a screen
    needs. The exit is armed only once the run has shrunk the prior to
    $\ln X < {SCREEN["log_x_arm"]:g}$, so a small, narrow peak still gets the chance to be found.
    """)
    return


@app.cell
def _(data, loglike, prior_transform):
    sampler = rinse.make_sampler(loglike, prior_transform, ndim=5, periodic=[2])
    _t0 = time.perf_counter()
    _ = sampler.warm(next(iter(data.values())))
    WARM_S = time.perf_counter() - _t0
    return WARM_S, sampler


@app.cell
def _(SCREEN, data, log_z_single, sampler):
    screen = {}
    _t_all = time.perf_counter()
    for _sid, _a in data.items():
        _t0 = time.perf_counter()
        _lz0 = log_z_single(_a)
        _r = sampler(_a, log_z_null=_lz0, **SCREEN)
        screen[_sid] = dict(res=_r, log_z0=_lz0, wall=time.perf_counter() - _t0)
    SCREEN_WALL = time.perf_counter() - _t_all
    return SCREEN_WALL, screen


@app.cell
def _(LOG_B_CRIT, screen, stars):
    def ln_b(r, lz0):
        """ln B from the importance estimate, or the nested-sampling one if INS did not run."""
        lz = r.log_Z if np.isfinite(r.log_Z) else r.log_Z_ns
        return lz - lz0

    def period_days(r):
        """(16, 50, 84)% quantiles of the period in days."""
        q = rinse.summary(r, names=["lnP", "e", "M0", "lns", "lnJ"])["lnP"]
        return tuple(math.exp(q[k]) * 365.25 for k in ("q16", "q50", "q84"))

    _rows = []
    for _sid, _s in screen.items():
        _r = _s["res"]
        _p = period_days(_r)
        _rows.append(dict(source_id=_sid, lnB=ln_b(_r, _s["log_z0"]), status=int(_r.status),
                          calls=int(_r.n_like), wall_s=_s["wall"], P16=_p[0], P50=_p[1], P84=_p[2]))
    table = pd.DataFrame(_rows).set_index("source_id").join(stars)
    table["candidate"] = table.lnB >= LOG_B_CRIT
    return ln_b, period_days, table


@app.cell
def _(BASELINE, SCREEN_WALL, WARM_S, label, table):
    _fut = table.status == 3
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(19, 5.5), gridspec_kw={"width_ratios": [1, 1.5]})
    _bins = np.logspace(np.log10(table.wall_s.min() * 0.8), np.log10(table.wall_s.max() * 1.2), 30)
    _ax1.hist([table.wall_s[_fut] * 1e3, table.wall_s[~_fut] * 1e3], _bins * 1e3, stacked=True,
              color=["0.6", "C0"], label=["stopped by the futility exit", "ran to convergence"])
    _ax1.set_xscale("log")
    _ax1.set_xlabel("wall time per star [ms]")
    _ax1.set_ylabel("stars")
    _ax1.legend(fontsize=13)

    for _smp, _c, _m in (("field", "C1", "s"), ("nearby M dwarf", "C0", "o")):
        _s = table[table["sample"] == _smp]
        _ax2.scatter(_s.P50 / 365.25, _s.lnB, c=_c, marker=_m, s=36, label=_smp, zorder=3)
    _orb = table[table.nss_solution_type.str.contains("Orbital|AstroSpectro")]
    _sb = table[table.nss_solution_type.str.startswith("SB")]
    _acc = table[table.nss_solution_type.str.contains("Jerk|Accel")]
    _ax2.scatter(_orb.P50 / 365.25, _orb.lnB, s=200, facecolors="none", edgecolors="C3", lw=1.5,
                 label="DR4 astrometric orbit", zorder=4)
    _ax2.scatter(_sb.P50 / 365.25, _sb.lnB, s=170, marker="^", facecolors="none", edgecolors="C4", lw=1.2,
                 label="DR4 spectroscopic orbit", zorder=4)
    _ax2.scatter(_acc.P50 / 365.25, _acc.lnB, s=130, marker="D", facecolors="none", edgecolors="C2", lw=1.2,
                 label="DR4 acceleration solution", zorder=4)
    _ax2.axhline(5, color="k", ls="--", lw=1)
    _ax2.axvline(BASELINE, color="0.5", ls=":", lw=1.2)
    _ax2.text(BASELINE * 1.05, -8, "baseline", fontsize=13, color="0.4")
    _ax2.set_xscale("log")
    _ax2.set_yscale("symlog", linthresh=10)
    _ax2.set_xlabel("posterior median period [yr]")
    _ax2.set_ylabel(r"$\ln B$ (orbit vs single)")
    _ax2.legend(fontsize=12, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    _fig.tight_layout()

    _n = len(table)
    _per = SCREEN_WALL / _n
    mo.vstack([
        mo.md(f"""
    **{_n} stars screened in {SCREEN_WALL:.1f} s**, one core: {_per * 1e3:.0f} ms per star on
    average (median {table.wall_s.median() * 1e3:.0f} ms), {table.calls.median():,.0f}
    likelihood calls per star at the median. The one-off compilation (`warm`) took
    {WARM_S:.0f} s{" (loaded from numba's on-disk cache; compiling from scratch takes about a minute)" if WARM_S < 5 else ""}. The futility exit stopped {_fut.sum()} of {_n} runs early.
    At this rate $10^6$ stars take about {1e6 * _per / 3600:.0f} CPU-hours. Stars are
    independent, so a survey spreads them over as many cores as it has, with one sampler
    per process.

    {table.candidate.sum()} stars reach $\\ln B \\geq 5$: {(table.candidate & (table["sample"] == "nearby M dwarf")).sum()}
    nearby M dwarfs and {(table.candidate & (table["sample"] == "field")).sum()} field stars.
    Against Gaia's own non-single-star (NSS) solutions, for both samples:

    | DR4 NSS solution | stars | rinse $\\ln B \\geq 5$ |
    |---|---|---|
    | astrometric orbit (`Orbital*`, `AstroSpectroSB1`) | {len(_orb)} | {_orb.candidate.sum()} |
    | acceleration | {len(_acc)} | {_acc.candidate.sum()} |
    | spectroscopic orbit only (SB1, SB2) | {len(_sb)} | {_sb.candidate.sum()} |
    | none | {(table.nss_solution_type == "").sum()} | {(table.candidate & (table.nss_solution_type == "")).sum()} |

    {"".join(f"DR4's orbit for {label(_i)} that the screen misses has P = {_o.nss_period_d:.2f} d"
             + (" (below this prior's 10-day lower end)" if _o.nss_period_d < 10 else "")
             + f", e = {_o.nss_eccentricity:.2f} and a$_0$ = {_o.nss_a0_mas:.2f} mas. "
             for _i, _o in _orb[~_orb.candidate].iterrows())}

    The two spectroscopic binaries (GJ 867 A and B) have periods of a few days, too short
    for a photocentre orbit above the noise. GJ 867 A passes the screen for another
    reason (below). Most of the detections sit at the
    period prior's upper end: wide binaries whose orbit is much longer than the
    baseline. Their signal is the curvature of the path, which DR4 fits as an
    acceleration solution.
    """),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(REFINE, SCREEN):
    mo.md(rf"""
    ## Pass 2: refine the candidates

    The screen is tuned for speed. Its {SCREEN["n_live"]} live points can miss a narrow peak, in which
    case ln B comes out low and the period can be wrong. Each candidate is rerun with
    {REFINE["n_live"]} live points and $f = {REFINE["f"]:g}$, which enlarges the bounds further, and with two seeds,
    without the futility exit. Two seeds that agree are a cheap check that the run found
    the peak. This pass costs more per star, but it only runs on the few stars that
    passed the screen.
    """)
    return


@app.cell
def _(REFINE, data, sampler, table):
    refine = {}
    _t_all = time.perf_counter()
    for _sid in table.index[table.candidate]:
        refine[_sid] = [sampler(data[_sid], seed=_seed, **REFINE) for _seed in (1, 2)]
    REFINE_WALL = time.perf_counter() - _t_all
    return REFINE_WALL, refine


@app.cell
def _(SIG_LIN, orbit_xy):
    def linear_posterior(args, theta):
        """Design matrix, mean and covariance of the 9 linear parameters (5 astrometric +
        A, B, F, G) given the nonlinear ones: the part the likelihood integrates out."""
        t, sp, cp, fp, w, sg = args
        P, e, M0, s, J = math.exp(theta[0]), theta[1], theta[2], math.exp(theta[3]), math.exp(theta[4])
        X, Y = orbit_xy(t, P, e, M0)
        D = np.column_stack([sp, cp, t * sp, t * cp, fp, cp * X, sp * X, cp * Y, sp * Y])
        iv = 1.0 / (sg * sg + J * J)
        prec = D.T @ (D * iv[:, None]) + np.diag([SIG_LIN**-2] * 5 + [s**-2] * 4)
        cov = np.linalg.inv(prec)
        return D, cov @ (D.T @ (w * iv)), cov

    def a0_mas(A, B, F, G):
        """Photocentre semi-major axis from the Thiele-Innes constants."""
        u = 0.5 * (A * A + B * B + F * F + G * G)
        v = A * G - B * F
        return np.sqrt(u + np.sqrt(np.maximum(u * u - v * v, 0.0)))

    def posterior_draws(res, args, n, rng):
        """n equal-weight posterior draws: nonlinear theta, and the linear parameters
        drawn from their conditional Gaussian."""
        th, _ = rinse.resample_equal(res, size=n, rng=rng)
        lin = np.array([rng.multivariate_normal(*linear_posterior(args, x)[1:]) for x in th])
        return th, lin

    return a0_mas, linear_posterior, posterior_draws


@app.cell
def _(
    REFINE_WALL,
    a0_mas,
    data,
    label,
    ln_b,
    period_days,
    posterior_draws,
    refine,
    screen,
    table,
):
    _rng = np.random.default_rng(0)
    _rows, _recs = [], []
    for _sid, _runs in refine.items():
        _lz0 = screen[_sid]["log_z0"]
        _b = [ln_b(_r, _lz0) for _r in _runs]
        _best = _runs[int(np.argmax(_b))]
        _p16, _p50, _p84 = period_days(_best)
        _th, _lin = posterior_draws(_best, data[_sid], 400, _rng)
        _a0 = np.percentile(a0_mas(*_lin[:, 5:9].T), [16, 50, 84])
        _e = np.percentile(_th[:, 1], [16, 50, 84])
        _t = table.loc[_sid]
        _nss = _t.nss_solution_type
        if _nss and np.isfinite(_t.nss_period_d):
            _nss += f", P = {_t.nss_period_d:.4g} d"
        _flag = " ⚠" if abs(_b[0] - _b[1]) > 2 else ""
        _recs.append(dict(source_id=_sid, lnB_refine=max(_b), lnB_seeds=_b, P50=_p50, e50=_e[1],
                          J50=float(np.exp(np.median(_th[:, 4])))))
        _rows.append(
            f"| {label(_sid)} | {_t['sample']} | {_t.lnB:.1f} | {_b[0]:.1f}, {_b[1]:.1f}{_flag} | "
            f"{_p50:.4g} (+{_p84 - _p50:.2g} / −{_p50 - _p16:.2g}) | {_e[1]:.2f} | "
            f"{_a0[1]:.3g} (+{_a0[2] - _a0[1]:.2g} / −{_a0[1] - _a0[0]:.2g}) | {_nss} |"
        )
    refined = pd.DataFrame(_recs).set_index("source_id")
    _order = np.argsort(-refined.lnB_refine.to_numpy())
    mo.md(
        f"Refined {len(refine)} candidates (2 seeds each) in {REFINE_WALL:.0f} s.\n\n"
        "| star | sample | ln B, screen | ln B, refine (seeds 1, 2) | period [d] | $e$ | $a_0$ [mas] | DR4 NSS |\n"
        "|---|---|---|---|---|---|---|---|\n" + "\n".join(_rows[_i] for _i in _order) + "\n\n"
        "Period and $a_0$: posterior median with the 16–84% range, from the seed with the "
        "higher evidence. ⚠ marks seeds that disagree by more than 2 nats. A period near "
        f"{16.5 * 365.25:.0f} d is the prior's upper end: an acceleration, not a measured orbit."
    )
    return (refined,)


@app.cell
def _(a0_mas, data, posterior_draws, refine, stars):
    # The DR4 planet candidate: rinse's posterior against Gaia's own orbital solution.
    _sid = "3200303384927512960"
    _r = max(refine[_sid], key=lambda r: r.log_Z)
    _th, _lin = posterior_draws(_r, data[_sid], 2000, np.random.default_rng(2))
    _cols = {
        "period [d]": (np.exp(_th[:, 0]) * 365.25, stars.loc[_sid, "nss_period_d"]),
        "eccentricity": (_th[:, 1], stars.loc[_sid, "nss_eccentricity"]),
        "$a_0$ [mas]": (a0_mas(*_lin[:, 5:9].T), stars.loc[_sid, "nss_a0_mas"]),
    }
    _rows = []
    for _k, (_x, _g) in _cols.items():
        _q = np.percentile(_x, [16, 50, 84])
        _rows.append(f"| {_k} | {_q[1]:.4g} (+{_q[2] - _q[1]:.2g} / −{_q[1] - _q[0]:.2g}) | {_g:.4g} |")
    mo.md(
        f"**LP 655-48 ({stars.loc[_sid, 'gaia_candidate_id']})**, rinse posterior (median, 16–84%) "
        "against the DR4 `Orbital` solution:\n\n"
        "| | rinse | DR4 NSS |\n|---|---|---|\n" + "\n".join(_rows)
    )
    return


@app.cell(hide_code=True)
def _(SCREEN, data, label, refined, table):
    _cmp = refined.join(table[["lnB"]])
    _g = refined.loc["2400808142038361088"]  # GJ 867 A
    _t, _sp, _cp, _fp, _w, _sg = data["2400808142038361088"]
    _up = _cmp[_cmp.lnB_refine - _cmp.lnB > 2]
    _spread = _cmp.lnB_seeds.apply(lambda b: abs(b[0] - b[1]))
    mo.md(f"""
    **What the refinement changed.** For {(_cmp.lnB_refine - _cmp.lnB).abs().lt(1).sum()} of
    {len(_cmp)} candidates, the screen's ln B was already within 1 nat of the refined one:
    the long-period accelerators and LP 655-48 are easy targets. {len(_up)} stars gained
    more than 2 nats ({", ".join(label(_i) for _i in _up.index)}): the screen's
    {SCREEN["n_live"]} live points found only part of a narrow peak, so its ln B came out low.

    Seeds still disagree by more than 2 nats for {(_spread > 2).sum()} star(s)
    ({", ".join(label(_i) for _i in _spread.index[_spread > 2]) or "none"}). G 203-47 A
    is the hardest case: a 15-day orbit of about 10 mas, measured at a few
    hundred times the per-transit error. Every run finds the period, but the evidence
    scatters by tens of nats. The likelihood has a funnel: the true peak sits at small
    jitter $J$ with a very precisely fitted orbit, while a broad shelf at
    $J \\approx 1$ mas holds most of the prior volume. The live set settles on the shelf
    and does not get into the narrow throat. More live points do not cure this: 2000 live
    points still scatter. A run targeted at the peak would be needed, such as a fit
    started from the least-squares optimum. A survey can afford that for its handful of
    very high-SNR stars, which are detected however the evidence comes out.

    GJ 867 A is a caution of another kind. The refined run settles reproducibly on
    $P$ = {_g.P50:.1f} d with $e$ = {_g.e50:.2f}, while DR4 solves it as a 4.08-day
    double-lined spectroscopic binary. Its single-star residuals reach
    {np.abs(_w / _sg).max():.0f}σ and the fitted excess noise is
    $J \\approx$ {_g.J50:.2f} mas, several times the per-transit error. A very eccentric
    orbit puts nearly all its displacement into a short spike at periastron, which can
    soak up a few deviant transits. This fit is most likely that, not an orbit: ln B
    measures only how much better the orbit model does than the single-star model with
    Gaussian noise. A model with an outlier component would be the next step for such
    stars.
    """)
    return


@app.cell
def _(
    BASELINE,
    a0_mas,
    data,
    label,
    linear_posterior,
    orbit_xy,
    posterior_draws,
    refine,
    screen,
    stars,
):
    GALLERY = ["3200303384927512960", "1018729069670619520", "1355264565043431040","1852103147732862720"]# "2079073928612821760"]
    P_MAX_D = 16.5 * 365.25  # the period prior's upper end
    _rng = np.random.default_rng(1)

    def _track(P, e, M0, A, B, F, G, t):
        X, Y = orbit_xy(np.ascontiguousarray(t), P, e, M0)
        return B * X + G * Y, A * X + F * Y

    _fig, _axes = plt.subplots(2, 4, figsize=(20, 10.5), gridspec_kw={"height_ratios": [1.6, 1]})
    for _k, _sid in enumerate(GALLERY):
        _ax, _axp = _axes[0, _k], _axes[1, _k]
        _a = data[_sid]
        _t, _sp, _cp, _fp, _w, _sg = _a
        _r = max(refine[_sid], key=lambda r: r.log_Z)
        # best fit: max-likelihood nonlinear parameters, conditional-mean linear ones
        _tb = _r.theta[int(np.argmax(np.where(_r.valid, _r.log_l, -np.inf)))]
        _Pb, _eb, _M0b = math.exp(_tb[0]), _tb[1], _tb[2]
        _D, _mb, _ = linear_posterior(_a, _tb)
        # one full orbit if it fits in the baseline, else the observed arc
        _tt = np.linspace(0.0, _Pb, 400) if _Pb < BASELINE else np.linspace(_t.min(), _t.max(), 400)
        _th, _lin = posterior_draws(_r, _a, 30, _rng)
        for _x, _l in zip(_th, _lin):
            _td = np.linspace(0.0, math.exp(_x[0]), 400) if _Pb < BASELINE else _tt
            _ax.plot(*_track(math.exp(_x[0]), _x[1], _x[2], *_l[5:9], _td), color="C3", lw=0.6, alpha=0.35)
        # each transit placed on the best-fit orbit, its along-scan residual drawn along the scan
        _x, _y = _track(_Pb, _eb, _M0b, *_mb[5:9], _t)
        _res = _w - _D @ _mb
        _se = np.sqrt(_sg**2 + math.exp(2 * _tb[4]))
        for _i in range(_t.size):
            _ax.plot([_x[_i] + (_res[_i] - _se[_i]) * _sp[_i], _x[_i] + (_res[_i] + _se[_i]) * _sp[_i]],
                     [_y[_i] + (_res[_i] - _se[_i]) * _cp[_i], _y[_i] + (_res[_i] + _se[_i]) * _cp[_i]],
                     color="C0", lw=0.7, alpha=0.6)
        _bx, _by = _track(_Pb, _eb, _M0b, *_mb[5:9], _tt)
        _ax.plot(_bx, _by, color="navy", lw=1.4, ls="--", label="best fit")
        _px, _py = _x + _res * _sp, _y + _res * _cp
        _ax.plot(_px, _py, "o", color="C0", ms=3, label="transits")
        _ax.plot([], [], color="C3", label="posterior draws")
        _xs, _ys = np.concatenate([_bx, _px]), np.concatenate([_by, _py])
        _cx, _cy = 0.5 * (_xs.min() + _xs.max()), 0.5 * (_ys.min() + _ys.max())
        _h = 0.6 * max(np.ptp(_xs), np.ptp(_ys))
        _ax.set_xlim(_cx + _h, _cx - _h)  # east to the left
        _ax.set_ylim(_cy - _h, _cy + _h)
        _ax.set_aspect("equal")
        _ax.set_xlabel(r"$\Delta\alpha^*$ [mas]", fontsize=16)
        _ax.set_ylabel(r"$\Delta\delta$ [mas]", fontsize=16)
        _ax.set_title(f"{label(_sid)}\n" + r"$\ln B$ = " + f"{_r.log_Z - screen[_sid]['log_z0']:.1f}, "
                      + r"$a_0 \approx$ " + f"{a0_mas(*_mb[5:9]):.2g} mas", fontsize=15)

        # period posterior, in days, framed on the posterior (and DR4's period, if any)
        _pd = np.exp(rinse.resample_equal(_r, size=4000, rng=_rng)[0][:, 0]) * 365.25
        _nss_p = stars.loc[_sid, "nss_period_d"]
        _lo, _hi = np.percentile(_pd, [0.1, 99.9])
        if np.isfinite(_nss_p):
            _lo, _hi = min(_lo, _nss_p), max(_hi, _nss_p)
        _pad = 0.08 * (_hi - _lo)
        _axp.hist(_pd, np.linspace(_lo - _pad, _hi + _pad, 60), color="C0", alpha=0.8)
        if np.isfinite(_nss_p):
            _axp.axvline(_nss_p, color="C3", ls="--", lw=1.5, label="DR4 NSS period")
        if _hi + _pad > P_MAX_D:
            _axp.axvline(P_MAX_D, color="0.4", ls=":", lw=1.5, label="prior upper end")
        if np.isfinite(_nss_p) or _hi + _pad > P_MAX_D:
            _axp.legend(fontsize=11, loc="upper left")
        _axp.set_xlabel("$P$ [d]", fontsize=16)
        _axp.set_yticks([])
        _axp.ticklabel_format(axis="x", useOffset=False)
    _h_, _l_ = _axes[0, 0].get_legend_handles_labels()
    _fig.legend(_h_, _l_, loc="upper center", ncol=3, fontsize=14, bbox_to_anchor=(0.5, 1.01))
    _fig.tight_layout(rect=(0, 0, 1, 0.96))
    mo.vstack([
        mo.md("""
    ## Gallery

    Top: posterior photocentre orbits on the sky (red), with each transit placed on the
    best-fit orbit (blue). The bars show the along-scan error: one transit constrains
    only one direction. For an orbit longer than the baseline, only the observed arc is
    drawn. Bottom: the period posterior. From left: LP 655-48, the DR4 planet candidate;
    a 25-day orbit around a field star, which DR4 also solves (`AstroSpectroSB1`: an orbit
    Gaia's own radial velocities confirm); the 15-day binary G 203-47 A, which DR4 also solves; and the wide binary
    GJ 1245 B, whose period runs to the prior's upper end.
    """),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Summary

    - One compiled sampler serves every star. After a one-off compilation, a real DR4 star
      costs tens of milliseconds to screen, and the whole sample takes seconds on one core.
    - The screen recovers DR4's astrometric orbits within the period prior and most of
      its acceleration solutions (table above), and gives each an evidence and a posterior. For the planet candidate LP 655-48, the posterior agrees
      with DR4's orbital solution to about one standard deviation in $P$, $e$ and $a_0$.
    - A cheap second pass on the candidates fixes the screen's few underestimates, and two
      seeds expose the one star whose evidence the sampler does not pin down.

    For a real survey, the detection threshold should come from the false-alarm rate:
    the distribution of ln B over many null stars with the survey's own scanning law and
    noise. $\ln B \geq 5$ is used here only to pick candidates for the second pass. The
    model could also be extended with correlated noise, outlier transits or a second
    companion. Each would add parameters, but the screen-then-refine pattern would stay
    the same.
    """)
    return


if __name__ == "__main__":
    app.run()
