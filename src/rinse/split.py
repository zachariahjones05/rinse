"""Choosing a two-way split of a cluster.

Candidates are the k-means partition and quantile cuts along the cluster's
longest principal axes; the one whose two fitted children have the smallest
summed (floored) volume wins.
"""

import numba as nb
import numpy as np

from .constants import KMEANS_MAXIT, SEP_PAD, SHRINK_PARENT, SPLIT_AXES, SPLIT_CUTS
from .ellipsoid import enclosing_logvol, may_intersect, moments, unit_ball_volume
from .fit import fit_ellipsoid


@nb.njit(cache=True)
def two_means(U, assign):
    """Lloyd's k-means with k = 2; writes 0/1 labels into `assign`.

    Seeded with a far-apart pair of points instead of random ones, so the
    decomposition stays a deterministic function of the live set (the evidence
    replay relies on that).  One cluster can be empty only if points coincide
    or Lloyd's iteration drains it; `best_split` then ignores the partition.
    """
    N, D = U.shape

    # seed: farthest point from row 0, then the farthest point from that
    b = 0
    bd = -1.0
    for i in range(1, N):
        d = 0.0
        for j in range(D):
            t = U[i, j] - U[0, j]
            d += t * t
        if d > bd:
            bd = d
            b = i
    p1 = b
    b = 0
    bd = -1.0
    for i in range(N):
        d = 0.0
        for j in range(D):
            t = U[i, j] - U[p1, j]
            d += t * t
        if d > bd:
            bd = d
            b = i
    p2 = b

    means = np.empty((2, D), dtype=np.float64)
    for j in range(D):
        means[0, j] = U[p1, j]
        means[1, j] = U[p2, j]
    old = np.full(N, -1, dtype=np.int64)
    cnt = np.zeros(2, dtype=np.int64)

    for _it in range(KMEANS_MAXIT):
        same = True
        for i in range(N):
            d0 = 0.0
            d1 = 0.0
            for j in range(D):
                t0 = U[i, j] - means[0, j]
                d0 += t0 * t0
                t1 = U[i, j] - means[1, j]
                d1 += t1 * t1
            assign[i] = 1 if d1 < d0 else 0      # ties go to cluster 0
            if assign[i] != old[i]:
                same = False
                old[i] = assign[i]
        if same:
            return
        cnt[:] = 0
        for i in range(N):
            cnt[assign[i]] += 1
        for k in range(2):
            if cnt[k] == 0:
                continue                         # an empty cluster keeps its mean
            for j in range(D):
                s = 0.0
                for i in range(N):
                    if assign[i] == k:
                        s += U[i, j]
                means[k, j] = s / cnt[k]


@nb.njit(cache=True)
def _split_score(U, rows, lo, hi, pv, buf, L, z, cap):
    """(floored, natural) volume / V_D of the ellipsoid around U[rows[lo:hi]].

    Both are +inf once the natural volume is known to exceed `cap`.
    """
    D = U.shape[1]
    n = hi - lo
    if not (cap > 0.0):
        return np.inf, np.inf
    for t in range(n):
        for j in range(D):
            buf[t, j] = U[rows[lo + t], j]
    sub = buf[:n]
    mu, C = moments(sub)
    lcap = np.log(cap) if cap < np.inf else np.inf
    lv = enclosing_logvol(sub, mu, C, L, z, lcap)
    vn = np.exp(lv) if lv < np.inf else np.inf
    vf = vn if vn > pv else pv
    return vf, vn


@nb.njit(cache=True)
def _apart(U, cand, n0, pv, C, cf_mu, cf_ev, cf_el, cf_nat, cf_C, cf_vol):
    """True if the two clusters labelled in `cand` are provably separate modes.

    Each is fitted as the decomposition would fit it (shrunk towards C, floored
    at its share of pv), its axes are padded by SEP_PAD, and the pair is tested
    with `may_intersect`.  The fits are left in cf_* for the caller to reuse.
    """
    N, D = U.shape
    c0 = np.empty((n0, D))
    c1 = np.empty((N - n0, D))
    p0 = 0
    p1 = 0
    for i in range(N):
        if cand[i] == 0:
            for j in range(D):
                c0[p0, j] = U[i, j]
            p0 += 1
        else:
            for j in range(D):
                c1[p1, j] = U[i, j]
            p1 += 1
    mu = np.empty((2, D))
    ev = np.empty((2, D, D))
    el = np.empty((2, D))
    rmax = np.empty(2)
    rmin = np.empty(2)
    for k in range(2):
        ck = c0 if k == 0 else c1
        m, e, l, v, nat, Cc = fit_ellipsoid(ck, ck.shape[0] * pv / N, C, SHRINK_PARENT)
        mu[k] = m
        ev[k] = e
        cf_mu[k] = m
        cf_ev[k] = e
        cf_el[k] = l
        cf_nat[k] = nat
        cf_C[k] = Cc
        cf_vol[k] = v
        for j in range(D):
            el[k, j] = l[j] * SEP_PAD * SEP_PAD
        rmax[k] = np.sqrt(el[k].max())
        rmin[k] = np.sqrt(el[k].min())
    return not may_intersect(0, 1, mu, ev, el, rmax, rmin)


@nb.njit(cache=True)
def best_split(U, pv, evec, C, min_pt, min_sep, assign,
               cf_mu, cf_ev, cf_el, cf_nat, cf_C, cf_vol):
    """Best two-way split of U; writes 0/1 labels into `assign` and returns
    the size of cluster 0 (0 if no candidate qualifies).

    Both children need min_pt points, except that the k-means split may leave
    one side with as few as min_sep when the two sides are separate modes
    (`_apart`).  A separate-mode split is taken as is, and its two children's
    fits are left in cf_* (cf_vol[0] >= 0); otherwise cf_vol[0] = -1.
    """
    N, D = U.shape
    cf_vol[0] = -1.0
    if N < min_pt + min_sep:
        return 0
    pvn = pv / unit_ball_volume(D)      # scores are in units of V_D
    buf = np.empty((N, D))
    L = np.zeros((D, D))
    z = np.empty(D)
    rows = np.empty(N, dtype=np.int64)
    cand = np.empty(N, dtype=np.int64)
    best_f = np.inf                     # floored volume of the best candidate
    best_n = np.inf                     # its natural volume (tie-breaker)
    n_best = 0

    # Candidate 0: k-means.  A side with fewer than min_pt points is kept only
    # if it is a separate mode; otherwise the partition is dropped and the
    # cuts below, which respect min_pt by construction, are the candidates.
    two_means(U, cand)
    n0 = 0
    for i in range(N):
        if cand[i] == 0:
            n0 += 1
    small = n0 if n0 < N - n0 else N - n0
    sep = (small < min_pt and small >= min_sep
           and _apart(U, cand, n0, pv, C, cf_mu, cf_ev, cf_el, cf_nat, cf_C, cf_vol))
    if not sep:
        cf_vol[0] = -1.0
    if sep:
        for i in range(N):
            assign[i] = cand[i]
        return n0
    if small >= min_pt:
        p0 = 0
        p1 = n0
        for i in range(N):
            if cand[i] == 0:
                rows[p0] = i
                p0 += 1
            else:
                rows[p1] = i
                p1 += 1
        f0, a0 = _split_score(U, rows, 0, n0, pvn * n0 / N, buf, L, z, np.inf)
        f1, a1 = _split_score(U, rows, n0, N, pvn * (N - n0) / N, buf, L, z, np.inf)
        best_f = f0 + f1
        best_n = a0 + a1
        n_best = n0
        for i in range(N):
            assign[i] = cand[i]

    # Quantile cuts along the longest principal axes (eigh is ascending, so
    # the longest axis is the last column).
    if N < 2 * min_pt:
        return n_best
    proj = np.empty(N)
    na = SPLIT_AXES if SPLIT_AXES < D else D
    for ax in range(na):
        c = D - 1 - ax
        for i in range(N):
            s = 0.0
            for j in range(D):
                s += evec[j, c] * U[i, j]
            proj[i] = s
        order = np.argsort(proj, kind="mergesort")
        last = -1
        for t in range(1, SPLIT_CUTS + 1):
            cut = (N * t) // (SPLIT_CUTS + 1)
            if cut < min_pt:
                cut = min_pt
            if cut > N - min_pt:
                cut = N - min_pt
            if cut == last:
                continue
            last = cut
            # A candidate can only win if f0 + f1 <= lim, and each f is at least
            # its floor, so each child's fit stops as soon as it cannot.
            lim = best_f * (1.0 + 1e-9)
            pc0 = pvn * cut / N
            pc1 = pvn * (N - cut) / N
            f0, a0 = _split_score(U, order, 0, cut, pc0, buf, L, z, lim - pc1)
            if f0 == np.inf:
                continue
            f1, a1 = _split_score(U, order, cut, N, pc1, buf, L, z, lim - f0)
            if f1 == np.inf:
                continue
            sf = f0 + f1
            sn = a0 + a1
            # the floored volume decides; the natural one breaks ties
            better = False
            if sf < best_f * (1.0 - 1e-9):
                better = True
            elif sf <= best_f * (1.0 + 1e-9) and sn < best_n:
                better = True
            if better:
                best_f = sf
                best_n = sn
                n_best = cut
                for i in range(cut):
                    assign[order[i]] = 0
                for i in range(cut, N):
                    assign[order[i]] = 1
    return n_best
