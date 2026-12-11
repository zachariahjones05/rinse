"""The importance density g(u) and the evidence estimates built from it.

Every draw ever made is an importance sample (Feroz et al. 2019) from the mixture

    g(u) = (1 / N) sum_j n_j q_j(u) / S_j,

j running over the decompositions (entry 0 is the unit cube), n_j the draws
taken from j, S_j its summed ellipsoid volume and q_j(u) the number of its
ellipsoids containing u.  The evidence is Z = (1/N) sum_k L_k / g(u_k).

`log_g` evaluates g.  Decompositions are visited newest first (n_j / S_j
grows as the prior volume shrinks, so the newest terms dominate), and a draw
is settled once everything older can add at most a fraction g_tol of what it
already has.  That cap uses the recorded overlap depth m_j (a point can lie
in up to m_j ellipsoids of entry j).  The older entries are not dropped but
taken to hold the draw once each, as they nearly always do: true and assumed
remainder both lie between 0 and the cap, so g is off by at most a factor
1 + g_tol either way, and usually by far less.

`log_g_where_needed` scores only the draws that can matter.  A draw lies in
the decomposition that made it, which bounds its weight from above at no
cost; the draws whose bounds sum to less than SKIP_TOL of Z keep that bound
as their weight.  log Z is then high by at most SKIP_TOL from this step.

Leaves are read from the run's decomposition store when present; entries
not stored are rebuilt by replaying the live-set history (`replay`).
"""

import numba as nb
import numpy as np

from .constants import FLAT_MIN_D, LEAF, SKIP_TOL
from .ellipsoid import periodic_images
from .replay import backward, forward, prev_occupant, rebuild_entry


# ---------------------------------------------------------------------------
# Shared pieces of the two search kernels
# ---------------------------------------------------------------------------

@nb.njit(cache=True)
def _cube_density(dec_S, dec_n, dec_k, ndec):
    """Sum of n_j / S_j over cube entries (dec_k == 0), the same for every draw.
    Entries masked with S_j = 0 are left out."""
    g0 = 0.0
    for j in range(ndec):
        if dec_k[j] == 0 and dec_S[j] > 0.0:
            g0 += float(dec_n[j]) / dec_S[j]
    return g0


@nb.njit(cache=True)
def _remaining_cap(dec_S, dec_n, dec_k, dec_m, ndec):
    """C[j] = sum_{k <= j} m_k n_k / S_k: the most that entries 0..j can still
    add to any draw (cube entries are already in the starting value)."""
    C = np.zeros(ndec)
    run_c = 0.0
    for j in range(1, ndec):
        if dec_S[j] > 0.0 and dec_k[j] > 0:
            run_c += dec_n[j] * float(dec_m[j]) / dec_S[j]
        C[j] = run_c
    return C


@nb.njit(cache=True)
def _expected_rest(dec_S, dec_n, dec_k, ndec):
    """R[j] = sum_{k <= j} n_k / S_k: what entries 0..j add to a draw that lies
    in one ellipsoid of each (at most `_remaining_cap`, since m_k >= 1)."""
    R = np.zeros(ndec)
    run_r = 0.0
    for j in range(1, ndec):
        if dec_S[j] > 0.0 and dec_k[j] > 0:
            run_r += dec_n[j] / dec_S[j]
        R[j] = run_r
    return R


@nb.njit(cache=True)
def _replay_setup(draws, live_u0, hist_wi, hist_p, dec_S, dec_k, dec_it, ndec, st_off):
    """Live set positioned at the newest entry, ready to be replayed backwards.

    Returns (live, prev, hpos, replay); replay is False when every entry is
    in the store, and then the live set is never touched.
    """
    use_store = st_off.shape[0] > 0
    replay = not use_store
    if use_store:
        for j in range(1, ndec):
            if st_off[j] < 0 and dec_S[j] > 0.0 and dec_k[j] > 0:
                replay = True
                break
    live = live_u0.copy()
    prev = prev_occupant(hist_wi, hist_p, live_u0.shape[0])
    target = dec_it[ndec - 1] - 1 if replay else 0
    hpos = forward(live, draws, hist_wi, hist_p, 0, target)
    return live, prev, hpos, replay


# ---------------------------------------------------------------------------
# Search kernels.  Same entries, same order, same per-draw sums and the same
# truncation, so they give bit-identical results; `log_g` picks by dimension.
# ---------------------------------------------------------------------------

@nb.njit(cache=True)
def _kd_build(pts, idx, leaf_size, nd_lo, nd_hi, nd_left, nd_bl, nd_bh):
    """Median-split kd-tree over pts[idx]; idx is permuted in place.

    Node k covers idx[nd_lo[k]:nd_hi[k]] with bounding box [nd_bl, nd_bh];
    its children are nd_left[k] and nd_left[k] + 1 (-1: a leaf).  Returns
    the node count.
    """
    n = idx.shape[0]
    D = pts.shape[1]
    if n == 0:
        return 0
    st_node = np.empty(128, dtype=np.int64)
    st_lo = np.empty(128, dtype=np.int64)
    st_hi = np.empty(128, dtype=np.int64)
    nd_lo[0] = 0
    nd_hi[0] = n
    nnode = 1
    st_node[0] = 0
    st_lo[0] = 0
    st_hi[0] = n
    sp = 1

    while sp > 0:
        sp -= 1
        node = st_node[sp]
        lo = st_lo[sp]
        hi = st_hi[sp]
        for d in range(D):
            v = pts[idx[lo], d]
            mn = v
            mx = v
            for i in range(lo + 1, hi):
                v = pts[idx[i], d]
                if v < mn:
                    mn = v
                if v > mx:
                    mx = v
            nd_bl[node, d] = mn
            nd_bh[node, d] = mx

        if hi - lo <= leaf_size or sp + 2 >= 126 or nnode + 2 >= nd_lo.shape[0]:
            nd_left[node] = -1
            continue
        bd = 0                          # split the widest dimension
        bw = -1.0
        for d in range(D):
            w = nd_bh[node, d] - nd_bl[node, d]
            if w > bw:
                bw = w
                bd = d
        if bw <= 0.0:
            nd_left[node] = -1
            continue

        # quickselect the median along bd (median-of-three pivots)
        mid = (lo + hi) // 2
        a = lo
        b = hi - 1
        while a < b:
            m = (a + b) // 2
            pa = pts[idx[a], bd]
            pm = pts[idx[m], bd]
            pb = pts[idx[b], bd]
            if pa <= pm:
                if pm <= pb:
                    piv = pm
                elif pa <= pb:
                    piv = pb
                else:
                    piv = pa
            else:
                if pa <= pb:
                    piv = pa
                elif pm <= pb:
                    piv = pb
                else:
                    piv = pm
            i = a
            j = b
            while i <= j:
                while pts[idx[i], bd] < piv:
                    i += 1
                while pts[idx[j], bd] > piv:
                    j -= 1
                if i <= j:
                    t = idx[i]
                    idx[i] = idx[j]
                    idx[j] = t
                    i += 1
                    j -= 1
            if mid <= j:
                b = j
            elif mid >= i:
                a = i
            else:
                break

        lchild = nnode
        nnode += 2
        nd_left[node] = lchild
        nd_lo[lchild] = lo
        nd_hi[lchild] = mid
        nd_lo[lchild + 1] = mid
        nd_hi[lchild + 1] = hi
        st_node[sp] = lchild
        st_lo[sp] = lo
        st_hi[sp] = mid
        sp += 1
        st_node[sp] = lchild + 1
        st_lo[sp] = mid
        st_hi[sp] = hi
        sp += 1
    return nnode


@nb.njit(cache=True)
def _log_g_tree(draws, draw_in, live_u0, hist_wi, hist_p, dec_S, dec_n, dec_X,
                dec_it, dec_k, dec_m, ndec, f, min_size, max_leaves, g_tol,
                st_off, st_mu, st_ev, st_el, pmask):
    """`log_g` with a kd-tree over the draws: each ellipsoid is tested against
    tree nodes first, so whole boxes are accepted or rejected at once.
    Best below ~6 dimensions."""
    N, D = draws.shape
    Ntot = 0
    for j in range(ndec):
        Ntot += dec_n[j]
    out = np.zeros(N)
    g0 = _cube_density(dec_S, dec_n, dec_k, ndec)
    nv = 0
    for i in range(N):
        if draw_in[i]:
            nv += 1
        else:
            out[i] = np.inf
    acc = np.empty(N)
    for i in range(N):
        acc[i] = g0
    lN = np.log(float(Ntot))
    if nv == 0 or ndec <= 1:
        for i in range(N):
            if draw_in[i]:
                out[i] = np.log(acc[i]) - lN
        return out, 0

    idx = np.empty(nv, dtype=np.int64)
    p = 0
    for i in range(N):
        if draw_in[i]:
            idx[p] = i
            p += 1
    maxnode = 4 * (nv // LEAF + 2) + 16
    nd_lo = np.empty(maxnode, dtype=np.int64)
    nd_hi = np.empty(maxnode, dtype=np.int64)
    nd_left = np.empty(maxnode, dtype=np.int64)
    nd_bl = np.empty((maxnode, D))
    nd_bh = np.empty((maxnode, D))
    nnode = _kd_build(draws, idx, LEAF, nd_lo, nd_hi, nd_left, nd_bl, nd_bh)
    nd_c = np.empty((nnode, D))         # box centre
    nd_h = np.empty((nnode, D))         # box half-widths
    nd_hn = np.empty(nnode)             # |half-width vector|
    for k in range(nnode):
        s = 0.0
        for d in range(D):
            nd_c[k, d] = 0.5 * (nd_bl[k, d] + nd_bh[k, d])
            h = 0.5 * (nd_bh[k, d] - nd_bl[k, d])
            nd_h[k, d] = h
            s += h * h
        nd_hn[k] = np.sqrt(s)

    C = _remaining_cap(dec_S, dec_n, dec_k, dec_m, ndec)
    R = _expected_rest(dec_S, dec_n, dec_k, ndec)
    live, prev, hpos, replay = _replay_setup(draws, live_u0, hist_wi, hist_p, dec_S,
                                             dec_k, dec_it, ndec, st_off)
    use_store = st_off.shape[0] > 0
    ell_mu = np.zeros((max_leaves, D))
    ell_ev = np.zeros((max_leaves, D, D))
    ell_el = np.zeros((max_leaves, D))
    ell_vol = np.zeros(max_leaves)
    ell_nat = np.zeros((max_leaves, D))
    ell_cnt = np.zeros(max_leaves, dtype=np.int64)
    cache = np.array([-1.0, np.nan, 0.0])

    # done[i]: draw i's g is settled; nd_act counts unsettled draws per node
    done = np.zeros(N, dtype=np.bool_)
    nd_act = np.empty(nnode, dtype=np.int64)
    for k in range(nnode):
        nd_act[k] = nd_hi[k] - nd_lo[k]
    n_active = nv
    stack = np.empty(160, dtype=np.int64)
    A = np.empty((D, D))                # whitening map of the current ellipsoid
    Aa = np.empty((D, D))               # |A|

    bad = 0
    for j in range(ndec - 1, 0, -1):
        if n_active == 0:
            break
        if replay:
            hpos = backward(live, live_u0, draws, hist_wi, prev, hpos, dec_it[j] - 1)
        if dec_S[j] <= 0.0 or dec_k[j] == 0:
            continue                    # masked, or a cube entry (already in g0)
        if use_store and st_off[j] >= 0:
            k = dec_k[j]
            o = st_off[j]
            emu = st_mu
            eev = st_ev
            eel = st_el
        else:
            k, _S, nbad = rebuild_entry(j, live, f, min_size, max_leaves, dec_X, dec_it,
                                        dec_k, dec_S, cache, ell_mu, ell_ev, ell_el,
                                        ell_vol, ell_nat, ell_cnt, pmask)
            bad += nbad
            o = 0
            emu = ell_mu
            eev = ell_ev
            eel = ell_el
        if pmask != 0:                  # count wrapped copies; S_j is unchanged
            emu, eev, eel, k = periodic_images(emu, eev, eel, o, k, pmask)
            o = 0

        w = dec_n[j] / dec_S[j]
        for e in range(k):
            elmin = eel[o + e, 0]
            for a in range(D):
                if eel[o + e, a] < elmin:
                    elmin = eel[o + e, a]
                r = 1.0 / np.sqrt(eel[o + e, a])
                for b in range(D):
                    v = eev[o + e, b, a] * r
                    A[a, b] = v
                    Aa[a, b] = abs(v)
            sigmax = 1.0 / np.sqrt(elmin)

            stack[0] = 0
            sp = 1
            while sp > 0:
                sp -= 1
                node = stack[sp]
                if nd_act[node] == 0:
                    continue
                # bounds on the whitened squared distance over the node's box
                smin = 0.0
                smax = 0.0
                pcn2 = 0.0
                for a in range(D):
                    pcv = 0.0
                    rdv = 0.0
                    for b in range(D):
                        pcv += A[a, b] * (nd_c[node, b] - emu[o + e, b])
                        rdv += Aa[a, b] * nd_h[node, b]
                    pcn2 += pcv * pcv
                    ap = abs(pcv)
                    t = ap - rdv
                    if t > 0.0:
                        smin += t * t
                    t = ap + rdv
                    smax += t * t
                pcn = np.sqrt(pcn2)
                rad = sigmax * nd_hn[node]
                t = pcn + rad
                t = t * t
                if t < smax:
                    smax = t
                t = pcn - rad
                if t > 0.0:
                    t = t * t
                    if t > smin:
                        smin = t
                if smin > 1.0:
                    continue                    # box entirely outside
                if smax <= 1.0:                 # box entirely inside
                    for t_ in range(nd_lo[node], nd_hi[node]):
                        i = idx[t_]
                        if not done[i]:
                            acc[i] += w
                    continue
                lc = nd_left[node]
                if lc >= 0:
                    stack[sp] = lc
                    sp += 1
                    stack[sp] = lc + 1
                    sp += 1
                    continue
                for t_ in range(nd_lo[node], nd_hi[node]):
                    i = idx[t_]
                    if done[i]:
                        continue
                    s = 0.0
                    for a in range(D):
                        proj = 0.0
                        for b in range(D):
                            proj += A[a, b] * (draws[i, b] - emu[o + e, b])
                        s += proj * proj
                        if s > 1.0:
                            break
                    if s <= 1.0:
                        acc[i] += w

        # truncation: entries 0..j-1 can add at most C[j-1]; add R[j-1]
        if g_tol > 0.0:
            rem = C[j - 1]
            changed = False
            for t_ in range(nv):
                i = idx[t_]
                if not done[i] and rem <= g_tol * acc[i]:
                    acc[i] += R[j - 1]
                    done[i] = True
                    changed = True
            if changed:
                for k2 in range(nnode - 1, -1, -1):
                    lc = nd_left[k2]
                    if lc >= 0:
                        nd_act[k2] = nd_act[lc] + nd_act[lc + 1]
                    else:
                        c = 0
                        for t_ in range(nd_lo[k2], nd_hi[k2]):
                            if not done[idx[t_]]:
                                c += 1
                        nd_act[k2] = c
                n_active = nd_act[0]

    for i in range(N):
        if draw_in[i]:
            out[i] = np.log(acc[i]) - lN
    return out, bad


@nb.njit(cache=True)
def _log_g_flat(draws, draw_in, live_u0, hist_wi, hist_p, dec_S, dec_n, dec_X,
                dec_it, dec_k, dec_m, ndec, f, min_size, max_leaves, g_tol,
                st_off, st_mu, st_ev, st_el, pmask):
    """`log_g` by a flat scan of a compacted list of unsettled draws.

    In high dimensions a kd-tree box spans so much of the cube that its test
    never prunes.  Here each ellipsoid is pre-tested against its bounding and
    inscribed spheres (O(D)) and only the shell between them pays the O(D^2)
    test.  6-7x faster than the tree from 15 to 30 dimensions.
    """
    N, D = draws.shape
    Ntot = 0
    for j in range(ndec):
        Ntot += dec_n[j]
    out = np.zeros(N)
    g0 = _cube_density(dec_S, dec_n, dec_k, ndec)
    nv = 0
    for i in range(N):
        if draw_in[i]:
            nv += 1
        else:
            out[i] = np.inf
    lN = np.log(float(Ntot))
    if nv == 0 or ndec <= 1:
        for i in range(N):
            if draw_in[i]:
                out[i] = np.log(g0) - lN
        return out, 0

    idx = np.empty(nv, dtype=np.int64)
    p = 0
    for i in range(N):
        if draw_in[i]:
            idx[p] = i
            p += 1
    pts = np.empty((nv, D))             # the scored draws, contiguous
    for t in range(nv):
        for d in range(D):
            pts[t, d] = draws[idx[t], d]
    acc = np.full(nv, g0)
    act = np.arange(nv)                 # unsettled draws
    n_act = nv

    C = _remaining_cap(dec_S, dec_n, dec_k, dec_m, ndec)
    R = _expected_rest(dec_S, dec_n, dec_k, ndec)
    live, prev, hpos, replay = _replay_setup(draws, live_u0, hist_wi, hist_p, dec_S,
                                             dec_k, dec_it, ndec, st_off)
    use_store = st_off.shape[0] > 0
    ell_mu = np.zeros((max_leaves, D))
    ell_ev = np.zeros((max_leaves, D, D))
    ell_el = np.zeros((max_leaves, D))
    ell_vol = np.zeros(max_leaves)
    ell_nat = np.zeros((max_leaves, D))
    ell_cnt = np.zeros(max_leaves, dtype=np.int64)
    cache = np.array([-1.0, np.nan, 0.0])
    A = np.empty((D, D))
    xc = np.empty(D)

    bad = 0
    for j in range(ndec - 1, 0, -1):
        if n_act == 0:
            break
        if replay:
            hpos = backward(live, live_u0, draws, hist_wi, prev, hpos, dec_it[j] - 1)
        if dec_S[j] <= 0.0 or dec_k[j] == 0:
            continue
        if use_store and st_off[j] >= 0:
            k = dec_k[j]
            o = st_off[j]
            emu = st_mu
            eev = st_ev
            eel = st_el
        else:
            k, _S, nbad = rebuild_entry(j, live, f, min_size, max_leaves, dec_X, dec_it,
                                        dec_k, dec_S, cache, ell_mu, ell_ev, ell_el,
                                        ell_vol, ell_nat, ell_cnt, pmask)
            bad += nbad
            o = 0
            emu = ell_mu
            eev = ell_ev
            eel = ell_el
        if pmask != 0:                  # count wrapped copies; S_j is unchanged
            emu, eev, eel, k = periodic_images(emu, eev, eel, o, k, pmask)
            o = 0

        w = dec_n[j] / dec_S[j]
        for e in range(k):
            # squared radii of the inscribed and bounding spheres
            rmin2 = eel[o + e, 0]
            rmax2 = eel[o + e, 0]
            for a in range(D):
                if eel[o + e, a] < rmin2:
                    rmin2 = eel[o + e, a]
                if eel[o + e, a] > rmax2:
                    rmax2 = eel[o + e, a]
                r = 1.0 / np.sqrt(eel[o + e, a])
                for b in range(D):
                    A[a, b] = eev[o + e, b, a] * r
            for t in range(n_act):
                i = act[t]
                r2 = 0.0
                for b in range(D):
                    xc[b] = pts[i, b] - emu[o + e, b]
                    r2 += xc[b] * xc[b]
                if r2 > rmax2:
                    continue
                if r2 <= rmin2:
                    acc[i] += w
                    continue
                s = 0.0
                for a in range(D):
                    proj = 0.0
                    for b in range(D):
                        proj += A[a, b] * xc[b]
                    s += proj * proj
                    if s > 1.0:
                        break
                if s <= 1.0:
                    acc[i] += w

        if g_tol > 0.0:                 # same truncation as the tree kernel
            rem = C[j - 1]
            m = 0
            for t in range(n_act):
                i = act[t]
                if rem > g_tol * acc[i]:
                    act[m] = i
                    m += 1
                else:
                    acc[i] += R[j - 1]
            n_act = m

    for t in range(nv):
        out[idx[t]] = np.log(acc[t]) - lN
    return out, bad


@nb.njit(cache=True)
def log_g(draws, draw_in, live_u0, hist_wi, hist_p, dec_S, dec_n, dec_X, dec_it,
          dec_k, dec_m, ndec, f, min_size, max_leaves, g_tol, st_off, st_mu, st_ev, st_el,
          pmask):
    """log g(u) - for every row of `draws` with draw_in True (+inf otherwise).

    The record (dec_*) gives each entry's S_j, n_j, build volume and
    iteration, leaf count and overlap depth.  Set S_j = 0 to leave an entry
    out.  With a non-empty `st_off`, entry j's leaves are
    st_*[st_off[j] : st_off[j] + dec_k[j]] (st_off[j] = -1: not stored, rebuild
    it); with an empty one every entry is rebuilt.  Returns (log_g, n_mismatch);
    a non-zero n_mismatch means a rebuilt entry did not match the record.
    With periodic dimensions (bit d of `pmask`) each leaf counts through its
    wrapped copies (`ellipsoid.periodic_images`), and dec_m must bound the
    overlap depth of those copies.
    """
    if draws.shape[1] >= FLAT_MIN_D:
        return _log_g_flat(draws, draw_in, live_u0, hist_wi, hist_p, dec_S, dec_n, dec_X,
                           dec_it, dec_k, dec_m, ndec, f, min_size, max_leaves, g_tol,
                           st_off, st_mu, st_ev, st_el, pmask)
    return _log_g_tree(draws, draw_in, live_u0, hist_wi, hist_p, dec_S, dec_n, dec_X,
                       dec_it, dec_k, dec_m, ndec, f, min_size, max_leaves, g_tol,
                       st_off, st_mu, st_ev, st_el, pmask)


@nb.njit(cache=True)
def log_g_where_needed(log_l, row_dec, log_z_guess, draws, ok, live_u0, hist_wi, hist_p,
                       dec_S, dec_n, dec_X, dec_it, dec_k, dec_m, ndec, f, min_size,
                       max_leaves, g_tol, st_off, st_mu, st_ev, st_el, pmask):
    """`log_g` for the draws that can matter; a lower bound for the rest.

    Row r came from entry row_dec[r], so N g >= g0 + n_j / S_j there, which
    bounds its weight from above.  Rows are left at that bound while the
    skipped weights sum to at most SKIP_TOL of Z.  `log_z_guess` only decides
    how many are tried first: the sum is then checked against the evidence of
    the scored rows (which can only be too small), and more are scored if it
    is over.  g_tol <= 0 asks for the exact g of every row.

    Returns (log_g, scored, n_mismatch); rows with ok False get +inf.
    """
    n = log_l.shape[0]
    out = np.full(n, np.inf)
    scored = np.zeros(n, dtype=np.bool_)
    g0 = _cube_density(dec_S, dec_n, dec_k, ndec)
    Ntot = 0
    for j in range(ndec):
        Ntot += dec_n[j]
    lN = np.log(float(Ntot))
    lw = np.full(n, -np.inf)                    # upper bounds on log(L / g)
    top = -np.inf
    for r in range(n):
        if ok[r]:
            j = row_dec[r]
            own = g0
            if dec_k[j] > 0 and dec_S[j] > 0.0:
                own += dec_n[j] / dec_S[j]
            out[r] = np.log(own) - lN if own > 0.0 else -np.inf
            lw[r] = log_l[r] - out[r]
            if lw[r] > top:
                top = lw[r]
    if not (top > -np.inf):
        return out, scored, 0

    order = np.argsort(lw)                      # smallest bounds first
    start = n                                   # rows order[start:] are scored
    s = 0.0
    for r in range(n):
        s += np.exp(lw[r] - top)
    # ln sum(L / g): the guess with a nat to spare, never above the sum of bounds
    ref = min(log_z_guess + lN - 1.0, top + np.log(s))
    bad = 0
    while True:
        # keep at their bounds as many rows as the budget allows
        skip = 0
        if g_tol > 0.0 and ref > -np.inf:
            budget = SKIP_TOL * np.exp(ref - top)
            run = 0.0
            while skip < start:
                run += np.exp(lw[order[skip]] - top)
                if run > budget:
                    break
                skip += 1
        if skip == start:
            break                               # nothing (more) to score
        todo = np.zeros(n, dtype=np.bool_)
        for t in range(skip, start):
            r = order[t]
            if ok[r]:
                todo[r] = True
        lg, nbad = log_g(draws, todo, live_u0, hist_wi, hist_p, dec_S, dec_n, dec_X,
                         dec_it, dec_k, dec_m, ndec, f, min_size, max_leaves, g_tol,
                         st_off, st_mu, st_ev, st_el, pmask)
        bad += nbad
        for r in range(n):
            if todo[r]:
                out[r] = lg[r]
                scored[r] = True
        start = skip
        if start == 0:
            break
        s = 0.0                                 # evidence of the scored rows
        for r in range(n):
            if scored[r]:
                s += np.exp(log_l[r] - out[r] - top)
        ref = top + np.log(s) if s > 0.0 else -np.inf
    return out, scored, bad


# ---------------------------------------------------------------------------
# Evidence from importance weights
# ---------------------------------------------------------------------------

@nb.njit(cache=True)
def _strat_err(w, strat, strat_n, n_strata, Ntot):
    """Relative 1-sigma error of Z = sum(w) / Ntot under fixed per-batch counts.

    Batch j made strat_n[j] draws (unstored ones count as zero weights);
    strat[r] is the batch of stored row r.  The variance is
    sum_j (n_j / N)^2 var_j(w) / n_j: Eq. 20 without the between-batch term,
    which the fixed counts make deterministic.
    """
    s1 = np.zeros(n_strata)
    s2 = np.zeros(n_strata)
    for r in range(w.shape[0]):
        j = strat[r]
        if j < 0:
            continue
        s1[j] += w[r]
        s2[j] += w[r] * w[r]
    Z = 0.0
    var = 0.0
    for j in range(n_strata):
        n = float(strat_n[j])
        if n <= 0.0:
            continue
        Z += s1[j]
        if n > 1.0:
            m = s1[j] / n
            v = (s2[j] - n * m * m) / (n - 1.0)
            if v < 0.0:
                v = 0.0
            var += (n / Ntot) ** 2 * v / n
    Z /= Ntot
    if not (Z > 0.0):
        return np.nan
    return np.sqrt(var) / Z


@nb.njit(cache=True)
def weighted_evidence(log_w, ok, n_total, strat, strat_n, n_strata):
    """(log Z, Eq. 20 error, stratified error) from importance weights.

    log_w are the weights of the stored draws (used where ok), n_total
    counts every draw made, stored or not; the unstored and non-finite ones
    are zero weights.  Eq. 20 (Feroz et al. 2019) treats the draws as i.i.d.;
    the batches have fixed sizes, so the stratified error is the tighter,
    correct one (`_strat_err`).
    """
    N = float(n_total)
    n = log_w.shape[0]
    mx = -np.inf
    for i in range(n):
        if ok[i] and log_w[i] > mx:
            mx = log_w[i]
    if not (mx > -np.inf):
        return -np.inf, np.nan, np.nan
    w = np.zeros(n)
    s = 0.0
    for i in range(n):
        if ok[i]:
            w[i] = np.exp(log_w[i] - mx)
            s += w[i]
    log_Z = mx + np.log(s) - np.log(N)
    Zs = s / N
    acc = 0.0
    n_ok = 0
    for i in range(n):
        if ok[i]:
            d = w[i] - Zs
            acc += d * d
            n_ok += 1
    acc += (N - n_ok) * Zs * Zs         # zero-weight draws, stored or not
    err = np.nan
    if N > 1.0:
        err = np.sqrt(acc / (N * (N - 1.0))) / Zs
    return log_Z, err, _strat_err(w, strat, strat_n, n_strata, N)
