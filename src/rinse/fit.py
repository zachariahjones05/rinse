"""Fitting one bounding ellipsoid to a cluster of points.

The ellipsoid has the cluster's mean and covariance and is scaled through its
outermost point, then enlarged to a target volume (Feroz, Hobson & Bridges
2009, Sect. 5.2).  The covariance is first shrunk towards a target shape,
chosen to minimise the enclosing volume.
"""

import numba as nb
import numpy as np

from .constants import SHRINK_DIAG, SHRINK_GRID, SHRINK_PARENT
from .ellipsoid import enclosing_logvol, ellipsoid_volume, moments, unit_ball_volume


@nb.njit(cache=True)
def shrink_cov(U, mu, S, P):
    """The member of C_s = (1-s) S + s a P with the smallest enclosing volume.

    S is the cluster's sample covariance, P the target shape and
    a = tr(P^-1 S) / D the scale that matches them; s runs over SHRINK_GRID
    values in [0, 1].  s = 0 is a candidate, so the result is never larger
    than the plain fit.  (Ledoit-Wolf intensities were tried and rejected:
    when the parent spans two modes they pull the child into the gap.)
    """
    N, D = U.shape
    L = np.zeros((D, D))
    z = np.empty(D)
    # a parent with <= D points has a singular covariance: skip shrinkage
    wP = np.linalg.eigvalsh(P)
    if not (wP[0] > 1e-12 * wP[D - 1]) or not np.isfinite(wP[D - 1]):
        return S.copy()
    Pi = np.linalg.inv(P)
    a = 0.0
    for i in range(D):
        for j in range(D):
            a += Pi[i, j] * S[j, i]
    a /= D
    if not (a > 0.0) or not np.isfinite(a):
        return S.copy()
    best = S.copy()
    best_lv = enclosing_logvol(U, mu, S, L, z, np.inf)
    C = np.empty((D, D))
    for g in range(1, SHRINK_GRID):
        s = g / (SHRINK_GRID - 1.0)
        for i in range(D):
            for j in range(D):
                C[i, j] = (1.0 - s) * S[i, j] + s * a * P[i, j]
        lv = enclosing_logvol(U, mu, C, L, z, np.inf)
        if lv < best_lv:
            best_lv = lv
            for i in range(D):
                for j in range(D):
                    best[i, j] = C[i, j]
    return best


@nb.njit(cache=True)
def _floor_sphere(pVol, D):
    """Squared radius of the ball of volume pVol (tiny if pVol <= 0)."""
    if pVol > 0.0:
        return (pVol / unit_ball_volume(D)) ** (2.0 / D)
    return 1e-200


@nb.njit(cache=True)
def _add_round_point(C, n):
    """C <- ((n - 1) C + t I) / n with t = tr C / D, in place.

    For a covariance of n points that is not full rank.  The sample's n - 1
    degrees of freedom are joined by one from a round cluster of the same mean
    variance, as a conjugate prior worth one observation would do, so every
    direction gets a width as soon as two points differ.
    """
    D = C.shape[0]
    t = 0.0
    for j in range(D):
        t += C[j, j] / D
    for i in range(D):
        for j in range(D):
            C[i, j] *= (n - 1.0) / n
        C[i, i] += t / n


@nb.njit(cache=True)
def fit_ellipsoid(U, pVol, P, shrink):
    """Fit an ellipsoid to the rows of U and floor its volume at pVol.

    Returns (mu, V, el, vol, el_nat, C):
      el      squared semi-axes of the floored ellipsoid,
      el_nat  the same before flooring (through the outermost point),
      vol     its volume (= pVol if it was floored),
      C       the covariance V diagonalises (a child's shrinkage target).

    Steps:
      1. mean and sample covariance; with N <= D points it cannot have full
         rank and is completed by `_add_round_point`
      2. shrinkage towards P (shrink = SHRINK_PARENT) or towards the
         covariance's own diagonal (SHRINK_DIAG)
      3. eigendecomposition; if the result is singular to rounding, the
         eigenvalues are completed as in 1
      4. scale by the largest Mahalanobis distance of the points, so the
         outermost point sits on the boundary
      5. if vol < pVol, all axes are enlarged so that vol = pVol
    """
    N, D = U.shape
    evec = np.zeros((D, D), dtype=np.float64)
    el = np.zeros(D, dtype=np.float64)

    if N <= 1:
        # A one-point leaf (the last live point of a separate mode): a ball of
        # the target volume around it.
        mu = np.zeros(D, dtype=np.float64)
        if N == 1:
            for j in range(D):
                mu[j] = U[0, j]
        for a in range(D):
            evec[a, a] = 1.0
        r2 = _floor_sphere(pVol, D)
        for j in range(D):
            el[j] = r2
        C = np.eye(D) * r2
        return mu, evec, el, ellipsoid_volume(el), el.copy(), C

    mu, C = moments(U)
    if N <= D:
        _add_round_point(C, N)
    if shrink == SHRINK_PARENT:
        C = shrink_cov(U, mu, C, P)
    elif shrink == SHRINK_DIAG:
        Pd = np.zeros((D, D))
        for j in range(D):
            Pd[j, j] = C[j, j] if C[j, j] > 0.0 else 1.0
        C = shrink_cov(U, mu, C, Pd)

    eva, evf = np.linalg.eigh(C)
    for a in range(D):
        for b in range(D):
            evec[a, b] = evf[a, b]
    if not (eva[0] > D * 2.3e-16 * eva[D - 1]):      # singular to rounding
        t = 0.0
        for a in range(D):
            eva[a] = max(eva[a], 0.0)
            t += eva[a] / D
        for a in range(D):
            eva[a] = ((N - 1.0) * eva[a] + t) / N
    if eva[D - 1] <= 0.0:
        for a in range(D):            # all points identical: let the floor size it
            eva[a] = 1e-200

    kfac = 0.0
    for i in range(N):
        s = 0.0
        for a in range(D):
            proj = 0.0
            for b in range(D):
                proj += evec[b, a] * (U[i, b] - mu[b])
            s += proj * proj / eva[a]
        if s > kfac:
            kfac = s

    el_nat = np.empty(D, dtype=np.float64)
    for j in range(D):
        el_nat[j] = eva[j] * kfac

    # The outermost point is exactly on the boundary, so whether later tests
    # (which divide by el, not eva) see it as inside depends on the last bit.
    # One pass in that arithmetic settles it: a 1-ulp enlargement at most.
    smax = 0.0
    for i in range(N):
        s = 0.0
        for a in range(D):
            proj = 0.0
            for b in range(D):
                proj += evec[b, a] * (U[i, b] - mu[b])
            s += proj * proj / el_nat[a]
        if s > smax:
            smax = s
    if smax > 1.0:
        for j in range(D):
            el_nat[j] *= smax
    vol = ellipsoid_volume(el_nat)

    if not (vol > 0.0) or not np.isfinite(vol):
        # degenerate fit: the ball of the target volume
        for a in range(D):
            for b in range(D):
                evec[a, b] = 1.0 if a == b else 0.0
        r2 = _floor_sphere(pVol, D)
        for j in range(D):
            el[j] = r2
        return mu, evec, el, ellipsoid_volume(el), el.copy(), np.eye(D) * r2

    for j in range(D):
        el[j] = el_nat[j]
    if pVol > 0.0 and vol < pVol:
        eff = (pVol / vol) ** (2.0 / D)
        vol = pVol
        for j in range(D):
            el[j] = el_nat[j] * eff
    return mu, evec, el, vol, el_nat, C


@nb.njit(cache=True)
def refloor(out_el, out_vol, out_nat, out_cnt, k, n_live, f, X):
    """Floor each of k leaves at its share of X / f: (X / f) n_leaf / n_live.

    Applied to every decomposition after it is built, so the floor depends
    only on (X, leaf counts) and the run and the replays agree exactly.
    """
    D = out_el.shape[1]
    for e in range(k):
        vn = ellipsoid_volume(out_nat[e])
        pv = X / f * out_cnt[e] / n_live
        if pv > 0.0 and vn < pv:
            eff = (pv / vn) ** (2.0 / D)
            for j in range(D):
                out_el[e, j] = out_nat[e, j] * eff
            out_vol[e] = pv
        else:
            for j in range(D):
                out_el[e, j] = out_nat[e, j]
            out_vol[e] = vn
