"""The multi-ellipsoid bound on the live set.

`build_decomposition` partitions the live points recursively in two, after
Feroz, Hobson & Bridges (2009, Algorithm 1): each part gets a target volume in
proportion to its points, and a part is split if that saves volume or if it is
far above its target.  On top of that:

* splits are proposed by `split.best_split`;
* each child's covariance is shrunk towards its parent's (`fit.shrink_cov`);
* a post-order prune collapses any subtree larger than its root ellipsoid;
* `merge.merge_leaves` joins leaves of different branches that are better as one;
* k-means is seeded deterministically, so the result is a pure function of
  (live set, f, X, min_size).  The evidence pass rebuilds
  decompositions from the recorded live-set history and depends on this.
"""

import numba as nb
import numpy as np

from .constants import SHRINK_DIAG, SHRINK_PARENT, SPLIT_BLOAT, SPLIT_GAIN
from .fit import fit_ellipsoid, refloor
from .merge import merge_leaves
from .split import best_split


@nb.njit(cache=True)
def build_decomposition(live, f, X, out_mu, out_ev, out_el, out_vol, out_nat,
                        out_cnt, min_size, max_leaves):
    """Decompose the live set into ellipsoids with total target volume X / f.

    Each node's target volume is its share (by point count) of X / f.  A split
    is taken if it makes the node SPLIT_GAIN times smaller, or if the node is
    over SPLIT_BLOAT times its target (which lets the recursion escape a local
    optimum).  Then the prune and the merge undo splits that did not pay.

    A node within SPLIT_GAIN of its target is a leaf without trying: children
    are floored at their own targets, which add up to the node's, so no split
    of it can gain enough.  So are nodes with too few points to split, and
    every node left once the leaf budget is spent.

    Writes the leaves into out_* (out_nat: unfloored axes; out_cnt: points per
    leaf) and returns their number.  Callers floor them with `refloor`.
    """
    N, D = live.shape
    min_pt = min_size if min_size >= 2 else 2
    min_sep = 1                            # a separate mode can be a single point
    P = live.copy()                        # rows are permuted in place
    pVol_root = X / f

    max_clusters = (N + min_sep - 1) // min_sep
    if max_clusters > max_leaves:
        max_clusters = max_leaves
    if max_clusters < 1:
        max_clusters = 1

    # Every node of the recursion is kept (not only the leaves) for the prune.
    max_nodes = 2 * max_leaves + 3
    nd_lo = np.empty(max_nodes, dtype=np.int64)       # rows P[lo:hi]
    nd_hi = np.empty(max_nodes, dtype=np.int64)
    nd_pv = np.empty(max_nodes, dtype=np.float64)     # target volume
    nd_kid = np.full(max_nodes, -1, dtype=np.int64)   # first child; -1 = leaf
    nd_par = np.full(max_nodes, -1, dtype=np.int64)
    nd_fit = np.zeros(max_nodes, dtype=np.bool_)      # fitted already (as a child)
    nd_vol = np.empty(max_nodes, dtype=np.float64)
    nd_mu = np.empty((max_nodes, D), dtype=np.float64)
    nd_ev = np.empty((max_nodes, D, D), dtype=np.float64)
    nd_el = np.empty((max_nodes, D), dtype=np.float64)
    nd_nat = np.empty((max_nodes, D), dtype=np.float64)
    nd_C = np.empty((max_nodes, D, D), dtype=np.float64)
    # fits of the two candidate children, filled by best_split or below
    cf_mu = np.empty((2, D), dtype=np.float64)
    cf_ev = np.empty((2, D, D), dtype=np.float64)
    cf_el = np.empty((2, D), dtype=np.float64)
    cf_nat = np.empty((2, D), dtype=np.float64)
    cf_C = np.empty((2, D, D), dtype=np.float64)
    cf_vol = np.empty(2, dtype=np.float64)
    stack = np.empty(max_leaves + 2, dtype=np.int64)

    nd_lo[0] = 0
    nd_hi[0] = N
    nd_pv[0] = pVol_root
    nn = 1
    stack[0] = 0
    sp = 1
    n_clusters = 1
    tmp = np.empty((N, D), dtype=np.float64)
    assign = np.zeros(N, dtype=np.int64)

    # ---- recursive splitting ---------------------------------------------------
    while sp > 0:
        sp -= 1
        node = stack[sp]
        lo = nd_lo[node]
        hi = nd_hi[node]
        pv = nd_pv[node]
        par = nd_par[node]
        n_pts = hi - lo
        sub = P[lo:hi]

        if not nd_fit[node]:
            if par >= 0:
                mu, ev0, el, vol0, el_nat, C0 = fit_ellipsoid(sub, pv, nd_C[par], SHRINK_PARENT)
            else:
                mu, ev0, el, vol0, el_nat, C0 = fit_ellipsoid(sub, pv, nd_C[0], SHRINK_DIAG)
            nd_vol[node] = vol0
            nd_C[node] = C0
            for j in range(D):
                nd_mu[node, j] = mu[j]
                nd_el[node, j] = el[j]
                nd_nat[node, j] = el_nat[j]
                for b in range(D):
                    nd_ev[node, j, b] = ev0[j, b]
        volE = nd_vol[node]
        ev = nd_ev[node]
        Cn = nd_C[node]

        leaf = (n_pts < min_pt + min_sep or n_clusters >= max_clusters or pv <= 0.0
                or volE <= SPLIT_GAIN * pv)

        split = False
        n1 = 0
        if not leaf and sp + 2 <= max_leaves + 1 and nn + 2 <= max_nodes:
            n1 = best_split(sub, pv, ev, Cn, min_pt, min_sep, assign[:n_pts],
                            cf_mu, cf_ev, cf_el, cf_nat, cf_C, cf_vol)
            if n1 > 0 and cf_vol[0] < 0.0:
                # fit both children as they will be kept: shrunk towards this
                # node, floored at their share of its target
                c0 = np.empty((n1, D))
                c1 = np.empty((n_pts - n1, D))
                p0 = 0
                p1 = 0
                for i in range(n_pts):
                    if assign[i] == 0:
                        for j in range(D):
                            c0[p0, j] = sub[i, j]
                        p0 += 1
                    else:
                        for j in range(D):
                            c1[p1, j] = sub[i, j]
                        p1 += 1
                for kc in range(2):
                    if kc == 0:
                        m_, e_, l_, v_, n_, C_ = fit_ellipsoid(c0, n1 * pv / n_pts, Cn, SHRINK_PARENT)
                    else:
                        m_, e_, l_, v_, n_, C_ = fit_ellipsoid(c1, (n_pts - n1) * pv / n_pts, Cn,
                                                               SHRINK_PARENT)
                    cf_mu[kc] = m_
                    cf_ev[kc] = e_
                    cf_el[kc] = l_
                    cf_nat[kc] = n_
                    cf_C[kc] = C_
                    cf_vol[kc] = v_
            if n1 > 0:
                split = ((cf_vol[0] + cf_vol[1]) * SPLIT_GAIN < volE
                         or volE > SPLIT_BLOAT * pv)

        if split:
            # reorder the node's rows so child 0 comes first
            for i in range(n_pts):
                for j in range(D):
                    tmp[i, j] = sub[i, j]
            p0 = 0
            p1 = n1
            for i in range(n_pts):
                if assign[i] == 0:
                    for j in range(D):
                        sub[p0, j] = tmp[i, j]
                    p0 += 1
                else:
                    for j in range(D):
                        sub[p1, j] = tmp[i, j]
                    p1 += 1
            mid = lo + n1
            n_clusters += 1
            a = nn
            nn += 2
            nd_kid[node] = a
            nd_lo[a] = lo
            nd_hi[a] = mid
            nd_pv[a] = n1 * pv / n_pts
            nd_par[a] = node
            nd_lo[a + 1] = mid
            nd_hi[a + 1] = hi
            nd_pv[a + 1] = (n_pts - n1) * pv / n_pts
            nd_par[a + 1] = node
            for kc in range(2):
                nd_fit[a + kc] = True
                nd_vol[a + kc] = cf_vol[kc]
                nd_mu[a + kc] = cf_mu[kc]
                nd_el[a + kc] = cf_el[kc]
                nd_nat[a + kc] = cf_nat[kc]
                nd_ev[a + kc] = cf_ev[kc]
                nd_C[a + kc] = cf_C[kc]
            # recurse into child 0 first (pushed last)
            stack[sp] = a + 1
            sp += 1
            stack[sp] = a
            sp += 1

    # ---- prune: collapse any subtree whose leaves outweigh its root -----------
    # Children have larger indices than parents, so a backward sweep is
    # post-order.  (Pairwise merging cannot undo this: on a thin shell each
    # single merge is worse even when collapsing the whole subtree is better.)
    tot = np.empty(nn, dtype=np.float64)
    for node in range(nn - 1, -1, -1):
        a = nd_kid[node]
        if a < 0:
            tot[node] = nd_vol[node]
        else:
            t = tot[a] + tot[a + 1]
            if nd_vol[node] <= t:
                nd_kid[node] = -1
                tot[node] = nd_vol[node]
            else:
                tot[node] = t

    # collect the surviving leaves depth-first, child 0 first
    lf_lo = np.empty(max_leaves, dtype=np.int64)
    lf_hi = np.empty(max_leaves, dtype=np.int64)
    nleaf = 0
    stack[0] = 0
    sp = 1
    while sp > 0:
        sp -= 1
        node = stack[sp]
        a = nd_kid[node]
        if a >= 0:
            stack[sp] = a + 1
            sp += 1
            stack[sp] = a
            sp += 1
            continue
        k = nleaf
        for j in range(D):
            out_mu[k, j] = nd_mu[node, j]
            out_el[k, j] = nd_el[node, j]
            out_nat[k, j] = nd_nat[node, j]
            for b in range(D):
                out_ev[k, j, b] = nd_ev[node, j, b]
        out_vol[k] = nd_vol[node]
        out_cnt[k] = nd_hi[node] - nd_lo[node]
        lf_lo[k] = nd_lo[node]
        lf_hi[k] = nd_hi[node]
        nleaf += 1
    if nleaf < 2:
        return nleaf
    return merge_leaves(P, lf_lo, lf_hi, nleaf, pVol_root / N, nd_C[0].copy(),
                        out_mu, out_ev, out_el, out_vol, out_nat, out_cnt)


@nb.njit(cache=True)
def periodic_cut(x):
    """Where to cut a periodic coordinate (values in [0, 1)) so that no
    cluster is split: the middle of the widest gap between neighbouring
    values, the wrap-around gap included."""
    v = np.sort(x)
    n = v.shape[0]
    best = v[0] + 1.0 - v[n - 1]        # the gap across 1 -> 0
    cut = v[n - 1] + 0.5 * best
    for i in range(n - 1):
        g = v[i + 1] - v[i]
        if g > best:
            best = g
            cut = v[i] + 0.5 * g
    return cut - np.floor(cut)


@nb.njit(cache=True)
def decomposition_at(live, f, X, it, cache, ell_mu, ell_ev, ell_el, ell_vol,
                     ell_nat, ell_cnt, min_size, max_leaves, pmask):
    """The decomposition the run used at iteration `it`: built from `live`
    with prior volume X, then floored.  Returns the number of leaves.

    Every place that needs a decomposition (the run and the evidence replay)
    goes through here, so they cannot disagree.  `cache` holds
    [it, X, k] of what is already in ell_*; a repeat request skips the build.

    Periodic dimensions (bit d of `pmask`) are first rotated so that the cut
    falls in the widest gap of the live points (`periodic_cut`): a mode
    across the 0/1 edge is then one cluster, not two halves.  The leaves are
    rotated back afterwards, so a centre may lie outside [0, 1] along a
    periodic dimension; `ellipsoid.periodic_images` handles the wrap.  The
    cut depends on the live set only, so the replay rebuilds it exactly.
    """
    if not (cache[0] == it and cache[1] == X):
        if pmask != 0:
            N, D = live.shape
            rot = live.copy()
            cut = np.zeros(D)
            for d in range(D):
                if (pmask >> d) & 1:
                    c = periodic_cut(live[:, d])
                    cut[d] = c
                    for i in range(N):
                        v = live[i, d] - c
                        rot[i, d] = v - np.floor(v)
            kb = build_decomposition(rot, f, X, ell_mu, ell_ev, ell_el, ell_vol,
                                     ell_nat, ell_cnt, min_size, max_leaves)
            for e in range(kb):
                for d in range(D):
                    ell_mu[e, d] += cut[d]
        else:
            kb = build_decomposition(live, f, X, ell_mu, ell_ev, ell_el, ell_vol,
                                     ell_nat, ell_cnt, min_size, max_leaves)
        cache[0] = it
        cache[1] = X
        cache[2] = kb
    k = int(cache[2])
    refloor(ell_el, ell_vol, ell_nat, ell_cnt, k, live.shape[0], f, X)
    return k
