"""Tests against problems with known evidence.

The first run compiles the sampler (about a minute); numba caches it on disk.
"""

import numba as nb
import numpy as np
import pytest

import rinse
from rinse.constants import SKIP_TOL
from rinse.evidence import log_g_where_needed

G_TOL = 1e-3         # the default
NDIM = 3
WIDTH = 20.0
LOG_Z_TRUE = -NDIM * np.log(WIDTH)  # unit Gaussian well inside a uniform prior


@nb.njit
def gauss_loglike(theta, args):
    return -0.5 * np.sum(theta * theta) - 0.5 * theta.size * np.log(2 * np.pi)


@nb.njit
def uniform_prior(u, theta, args):
    for i in range(u.size):
        theta[i] = WIDTH * u[i] - WIDTH / 2


@pytest.fixture(scope="module")
def gauss_result():
    sampler = rinse.make_sampler(gauss_loglike, uniform_prior, ndim=NDIM)
    return sampler(np.empty(0), seed=1, store_theta=True)


def test_result_type(gauss_result):
    assert isinstance(gauss_result, rinse.RinseResult)


def test_converged(gauss_result):
    assert rinse.converged(gauss_result), rinse.status_text(gauss_result)


def test_evidence(gauss_result):
    r = gauss_result
    tol = max(5 * r.log_Z_err_strat, 0.05)
    assert abs(r.log_Z - LOG_Z_TRUE) < tol
    assert abs(r.log_Z_ns - LOG_Z_TRUE) < max(5 * r.log_Z_ns_err, 0.2)


def test_posterior(gauss_result):
    s = rinse.summary(gauss_result)
    for d in range(NDIM):
        assert abs(s[f"p{d}"]["mean"]) < 0.1
        assert abs(s[f"p{d}"]["sd"] - 1.0) < 0.1


def test_unknown_option():
    sampler = rinse.make_sampler(gauss_loglike, uniform_prior, ndim=NDIM)
    with pytest.raises(TypeError, match="unknown option"):
        sampler(np.empty(0), not_an_option=1)


# ---- periodic dimensions ----------------------------------------------------
# A narrow wrapped Gaussian centred on the 0/1 edge of each periodic dimension
# (a phase on [0, 2 pi)), and a unit Gaussian in a width-20 prior on the
# others.  args flags the periodic dimensions.  sd = 0.3 rad puts the
# wrap-around tail at 10 sd, so each periodic factor of Z is 1 / (2 pi).
PHASE_SD = 0.3


@nb.njit
def edge_loglike(theta, args):
    ll = 0.0
    for i in range(theta.size):
        if args[i] > 0.5:
            d = theta[i] if theta[i] <= np.pi else theta[i] - 2 * np.pi
            ll += -0.5 * (d / PHASE_SD) ** 2 - np.log(PHASE_SD * np.sqrt(2 * np.pi))
        else:
            ll += -0.5 * theta[i] ** 2 - 0.5 * np.log(2 * np.pi)
    return ll


@nb.njit
def edge_prior(u, theta, args):
    for i in range(u.size):
        theta[i] = 2 * np.pi * u[i] if args[i] > 0.5 else WIDTH * u[i] - WIDTH / 2


EDGE_CASES = {"tree": (3, (0, 1)), "flat": (6, (0, 2, 4))}   # the two log_g kernels


@pytest.fixture(scope="module", params=sorted(EDGE_CASES))
def edge_run(request):
    ndim, periodic = EDGE_CASES[request.param]
    args = np.zeros(ndim)
    args[list(periodic)] = 1.0
    sampler = rinse.make_sampler(edge_loglike, edge_prior, ndim=ndim, periodic=periodic)
    res = sampler(args, seed=3, store_theta=True)
    n_per = len(periodic)
    log_z_true = -n_per * np.log(2 * np.pi) - (ndim - n_per) * np.log(WIDTH)
    return sampler, args, res, log_z_true, periodic


def test_periodic_converged(edge_run):
    _, _, res, _, _ = edge_run
    assert rinse.converged(res), rinse.status_text(res)


def test_periodic_evidence(edge_run):
    _, _, res, log_z_true, _ = edge_run
    assert abs(res.log_Z - log_z_true) < max(5 * res.log_Z_err_strat, 0.05)
    assert abs(res.log_Z_ns - log_z_true) < max(5 * res.log_Z_ns_err, 0.2)


def test_periodic_one_region(edge_run):
    """The mode across the edge is bounded as one region, and the periodic
    dimensions lose no draws outside the cube."""
    _, _, res, _, periodic = edge_run
    assert len(res.ell_vol) == 1
    assert res.n_outside < 0.02 * res.n_draws       # about 0.35 without the wrap


def test_periodic_posterior(edge_run):
    _, _, res, _, periodic = edge_run
    w = rinse.posterior_weights(res)
    for d in periodic:
        z = np.sum(w * np.exp(1j * res.theta[:, d]))          # circular mean
        assert abs(np.angle(z)) < 0.05
        assert abs(np.sqrt(-2 * np.log(abs(z))) - PHASE_SD) < 0.03


def test_periodic_replay_matches_store(edge_run):
    """With no decomposition stored, the evidence pass rebuilds every one by
    replay; the periodic cut must come out the same, and so must log Z."""
    sampler, args, res, _, _ = edge_run
    rebuilt = sampler(args, seed=3, store_mb=0.0)
    assert rebuilt.log_Z == res.log_Z


def test_periodic_bad_dimension():
    with pytest.raises(ValueError, match="outside"):
        rinse.make_sampler(edge_loglike, edge_prior, ndim=3, periodic=(3,))


# ---- the evidence pass: skipped draws and estimated tails ----------------------

def test_fast_evidence_matches_exact(edge_run):
    """Against the exact g of every draw (g_tol = 0): no g is too large by more
    than g_tol, and the weights are off by at most SKIP_TOL + g_tol of Z in all."""
    sampler, args, res, _, _ = edge_run
    exact = sampler(args, seed=3, g_tol=0.0)
    assert np.array_equal(exact.u, res.u)
    ok = res.valid
    assert np.all(res.log_g[ok] <= exact.log_g[ok] + np.log1p(G_TOL) + 1e-9)
    assert np.mean(res.log_g[ok] < exact.log_g[ok] - 0.01) > 0.1       # some were skipped
    w, w0 = (np.exp(r.log_w[ok] - exact.log_w[ok].max()) for r in (res, exact))
    assert np.abs(w - w0).sum() < (SKIP_TOL + G_TOL) * 1.01 * w0.sum()


@pytest.mark.parametrize("off", [-1e300, -30.0, 0.0, 5.0, 1e3])
def test_evidence_robust_to_guess(edge_run, off):
    """The first guess of ln Z decides the work done, never the error."""
    _, args, res, _, periodic = edge_run
    n_live, ndim = res.live_u0.shape
    exact = edge_run[0](args, seed=3, g_tol=0.0)
    row_dec = np.searchsorted(res.dec_start, np.arange(len(res.u)), side="right") - 1
    none = np.empty(0, dtype=np.int64)
    lg, scored, bad = log_g_where_needed(
        res.log_l, row_dec, exact.log_Z + off, res.u, res.valid, res.live_u0, res.hist_wi,
        res.hist_p, res.dec_S, res.dec_n, res.dec_X, res.dec_it, res.dec_k, res.dec_m,
        len(res.dec_k), 0.3, ndim + 2, n_live // (ndim + 1) + 8, G_TOL, none,
        np.empty((0, ndim)), np.empty((0, ndim, ndim)), np.empty((0, ndim)),
        sum(1 << d for d in periodic))
    assert bad == 0 and scored.any()
    log_z = np.logaddexp.reduce((res.log_l - lg)[res.valid]) - np.log(res.n_draws)
    assert abs(log_z - exact.log_Z) < SKIP_TOL + G_TOL
