"""Merging ellipsoids that are better as one.

Splitting works top-down, so two leaves from different branches can end up
covering one clump.  `merge_leaves` is agglomerative clustering with the
bound's total volume as the objective, the same quantity the prune minimises.
"""

import numba as nb
import numpy as np

from .constants import SHRINK_PARENT
from .ellipsoid import enclosing_logvol, moments, unit_ball_volume
from .fit import fit_ellipsoid


@nb.njit(cache=True)
def _gather(P, label, a, b, buf):
    """Copy the points of leaves a and b into `buf`; returns how many."""
    n = 0
    for i in range(P.shape[0]):
        if label[i] == a or label[i] == b:
            for j in range(P.shape[1]):
                buf[n, j] = P[i, j]
            n += 1
    return n


@nb.njit(cache=True)
def _pool(na, mua, Ma, nb_, mub, Mb, mu, M):
    """Mean and scatter matrix of two clusters together, from their own."""
    D = mu.shape[0]
    w = na * nb_ / (na + nb_)
    for i in range(D):
        mu[i] = (na * mua[i] + nb_ * mub[i]) / (na + nb_)
    for i in range(D):
        for j in range(D):
            M[i, j] = Ma[i, j] + Mb[i, j] + w * (mua[i] - mub[i]) * (mua[j] - mub[j])


@nb.njit(cache=True)
def _least_logvol(C, n, L):
    """Lower bound on ln(V / V_D) of the ellipsoid with shape C, the covariance
    of n points, through the outermost of them.  The largest squared
    Mahalanobis distance is at least the mean one, which is D (n - 1) / n for
    any n points, so only the determinant of C is needed (Cholesky, into L)."""
    D = C.shape[0]
    ld = 0.0
    for j in range(D):
        s = C[j, j]
        for k in range(j):
            s -= L[j, k] * L[j, k]
        if not (s > 0.0):
            return np.inf               # singular: no ellipsoid to compare
        L[j, j] = np.sqrt(s)
        ld += np.log(s)
        for i in range(j + 1, D):
            s = C[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            L[i, j] = s / L[j, j]
    return 0.5 * ld + 0.5 * D * np.log(D * (n - 1.0) / n)


@nb.njit(cache=True)
def merge_leaves(P, lf_lo, lf_hi, nleaf, pv_point, C_root,
                 out_mu, out_ev, out_el, out_vol, out_nat, out_cnt):
    """Merge leaves, cheapest pair first, while the total volume does not grow.

    Leaf e holds rows P[lf_lo[e]:lf_hi[e]] and its fit is in out_*[e];
    pv_point is the target volume per point.  The cost of a pair is
    V_ab / (V_a + V_b), V_ab being the floored volume around both leaves'
    points.  Pairs of leaves that are all at their floors cost exactly 1; among
    equal costs the ellipsoid smallest relative to its floor goes first.
    Returns the new number of leaves; the survivors are packed into out_*.

    Every merge removes a leaf and none adds volume, so it stops after at most
    nleaf - 1 merges.  All pairs are scored once, then only those of the merged
    leaf.  Most are ruled out by `_least_logvol` without touching a point.
    Scoring uses the plain covariance; the merged leaf is then shrunk like any
    other, which can only make it smaller.
    """
    N, D = P.shape
    K = nleaf
    vd = unit_ball_volume(D)
    label = np.empty(N, dtype=np.int64)
    cnt = np.empty(K, dtype=np.int64)
    cen = np.empty((K, D))
    M = np.zeros((K, D, D))             # scatter matrices
    for e in range(K):
        cnt[e] = lf_hi[e] - lf_lo[e]
        for i in range(lf_lo[e], lf_hi[e]):
            label[i] = e
        if cnt[e] > 1:
            mu, C = moments(P[lf_lo[e]:lf_hi[e]])
            for i in range(D):
                cen[e, i] = mu[i]
                for j in range(D):
                    M[e, i, j] = C[i, j] * (cnt[e] - 1.0)
        else:
            for i in range(D):
                cen[e, i] = P[lf_lo[e], i]

    alive = np.ones(K, dtype=np.bool_)
    cost = np.full((K, K), np.inf)      # a < b; +inf: would add volume
    slack = np.full((K, K), np.inf)     # natural volume / floor (tie-breaker)
    mu = np.empty(D)
    C = np.empty((D, D))
    L = np.zeros((D, D))
    z = np.empty(D)
    buf = np.empty((N, D))
    new = -1                            # the leaf merged last; -1: score every pair
    while True:
        for a in range(K):
            for b in range(a + 1, K):
                if not (alive[a] and alive[b]) or (new >= 0 and a != new and b != new):
                    continue
                cost[a, b] = np.inf
                n = cnt[a] + cnt[b]
                if n <= D:              # too few points for a shape of their own
                    continue
                both = out_vol[a] + out_vol[b]
                lcap = np.log(both / vd) + 1e-9
                _pool(cnt[a], cen[a], M[a], cnt[b], cen[b], M[b], mu, C)
                for i in range(D):
                    for j in range(D):
                        C[i, j] /= n - 1.0
                if _least_logvol(C, n, L) > lcap:
                    continue
                _gather(P, label, a, b, buf)
                lv = enclosing_logvol(buf[:n], mu, C, L, z, lcap)
                if lv < np.inf:
                    v = np.exp(lv) * vd
                    floor = pv_point * n
                    cost[a, b] = max(v, floor) / both
                    slack[a, b] = v / floor

        a = -1
        b = -1
        best = 1.0
        best_slack = np.inf
        for i in range(K):
            for j in range(i + 1, K):
                if not (alive[i] and alive[j]):
                    continue
                c = cost[i, j]
                if (c < best * (1.0 - 1e-9)
                        or (c <= best * (1.0 + 1e-9) and slack[i, j] < best_slack)):
                    best = c
                    best_slack = slack[i, j]
                    a = i
                    b = j
        if a < 0:
            break

        n = _gather(P, label, a, b, buf)
        _pool(cnt[a], cen[a], M[a], cnt[b], cen[b], M[b], mu, C)
        for i in range(D):
            cen[a, i] = mu[i]
            for j in range(D):
                M[a, i, j] = C[i, j]
        for i in range(N):
            if label[i] == b:
                label[i] = a
        cnt[a] = n
        alive[b] = False
        out_mu[a], out_ev[a], out_el[a], out_vol[a], out_nat[a], _ = fit_ellipsoid(
            buf[:n], pv_point * n, C_root, SHRINK_PARENT)
        out_cnt[a] = n
        new = a

    k = 0
    for e in range(K):
        if alive[e]:
            if k != e:
                out_mu[k] = out_mu[e]
                out_ev[k] = out_ev[e]
                out_el[k] = out_el[e]
                out_vol[k] = out_vol[e]
                out_nat[k] = out_nat[e]
                out_cnt[k] = out_cnt[e]
            k += 1
    return k
