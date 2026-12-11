"""The sampler itself: `run_core` and the small kernels it uses.

`run_core` takes the user's model as two first-class function values
(ev_fn: evaluate a block of draws; tr_fn: transform a block), not as
closures.  A jitted function that closes over a dispatcher is specialised on
the dispatcher's identity, which changes every session, so its disk cache
never hits; a FunctionType argument is specialised on the signature only, so
`run_core` compiles once per machine (see sampler.py).  A first-class call is
not inlined, so it is made once per batch of draws, never per draw.
"""

import numba as nb
import numpy as np

from .constants import MIN_SIZE_EXTRA, REBUILD_GAP
from .decompose import decomposition_at
from .ellipsoid import count_containing, overlap_depth_bound, periodic_images, sample_bound
from .evidence import log_g_where_needed, weighted_evidence
from .result import RinseResult


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

@nb.njit(cache=True)
def _grow(a, n, fill):
    """`a` copied into a length-n array whose tail is `fill`."""
    out = np.full(n, fill, dtype=a.dtype)
    out[:a.shape[0]] = a
    return out


@nb.njit(cache=True)
def _logaddexp(a, b):
    """ln(e^a + e^b), with a = -inf allowed."""
    if b > a:
        return b + np.log1p(np.exp(a - b))
    if a > -np.inf:
        return a + np.log1p(np.exp(b - a))
    return b


@nb.njit(cache=True)
def _ns_add(log_z, H, term, log_l):
    """Add the term L dX = exp(term) of a point with log L = log_l to the
    nested-sampling evidence and information (Skilling's recursion)."""
    new = _logaddexp(log_z, term)
    if log_z > -1.0e299:
        H = np.exp(term - new) * log_l + np.exp(log_z - new) * (H + log_z) - new
    else:                               # first term: log_z is still the sentinel
        H = np.exp(term - new) * log_l - new
    return new, H


@nb.njit(cache=True)
def _max(a):
    m = a[0]
    for i in range(1, a.shape[0]):
        if a[i] > m:
            m = a[i]
    return m


@nb.njit(cache=True)
def _heap_push(hv, hs, n, v, slot):
    """Push (v, slot) onto the min-heap hv/hs of size n; returns n + 1."""
    i = n
    while i > 0:
        par = (i - 1) >> 1
        if hv[par] <= v:
            break
        hv[i] = hv[par]
        hs[i] = hs[par]
        i = par
    hv[i] = v
    hs[i] = slot
    return n + 1


@nb.njit(cache=True)
def _heap_pop(hv, hs, n):
    """Remove the minimum of the heap of size n; returns n - 1."""
    n -= 1
    v = hv[n]
    slot = hs[n]
    i = 0
    while True:
        c = 2 * i + 1
        if c >= n:
            break
        if c + 1 < n and hv[c + 1] < hv[c]:
            c += 1
        if hv[c] >= v:
            break
        hv[i] = hv[c]
        hs[i] = hs[c]
        i = c
    if n > 0:
        hv[i] = v
        hs[i] = slot
    return n


@nb.njit(cache=True)
def _worst_group(hv, hs, nh, pend):
    """Pop the worst live log L and every slot tied with it.

    Returns (L*, q, nh); the q slots go into `pend` in ascending order.
    """
    wl = hv[0]
    q = 0
    while nh > 0 and hv[0] == wl:
        pend[q] = hs[0]
        q += 1
        nh = _heap_pop(hv, hs, nh)
    for i in range(1, q):              # insertion sort; q is almost always 1
        t = pend[i]
        j = i - 1
        while j >= 0 and pend[j] > t:
            pend[j + 1] = pend[j]
            j -= 1
        pend[j + 1] = t
    return wl, q, nh


@nb.njit(cache=True)
def _store_append(st_mu, st_ev, st_el, st_n, st_max, ell_mu, ell_ev, ell_el, k):
    """Append k leaves to the decomposition store (grown by doubling up to
    st_max leaves).  Returns (offset, st_n, st_mu, st_ev, st_el); offset -1
    means it did not fit, and the evidence pass will rebuild that entry."""
    if k <= 0:
        return st_n, st_n, st_mu, st_ev, st_el
    if st_n + k > st_max:
        return -1, st_n, st_mu, st_ev, st_el
    D = st_mu.shape[1]
    if st_n + k > st_mu.shape[0]:
        nc = 2 * st_mu.shape[0]
        if nc < st_n + k:
            nc = st_n + k
        if nc > st_max:
            nc = st_max
        tm = np.empty((nc, D))
        tm[:st_n] = st_mu[:st_n]
        st_mu = tm
        te = np.empty((nc, D, D))
        te[:st_n] = st_ev[:st_n]
        st_ev = te
        tl = np.empty((nc, D))
        tl[:st_n] = st_el[:st_n]
        st_el = tl
    for e in range(k):
        for j in range(D):
            st_mu[st_n + e, j] = ell_mu[e, j]
            st_el[st_n + e, j] = ell_el[e, j]
            for b in range(D):
                st_ev[st_n + e, j, b] = ell_ev[e, j, b]
    return st_n, st_n + k, st_mu, st_ev, st_el


@nb.njit(cache=True)
def _draw_batch(u_all, nd, batch, k, S, ell_mu, ell_ev, ell_el, ell_vol, udraw, pmask):
    """Make `batch` draws from the bound (the cube if k = 0) and append those
    inside the cube to u_all from row nd.  Returns (nd, n_stored, n_outside).

    Outside draws have zero weight but still count in n_j: redrawing them
    would truncate the proposal without truncating the volume used in g.
    Along a periodic dimension (bit of `pmask`) a draw is wrapped into [0, 1)
    instead, so it is never outside there.
    """
    ndim = u_all.shape[1]
    n_in = 0
    n_out = 0
    for _m in range(batch):
        if k == 0:
            for j in range(ndim):
                udraw[j] = np.random.random()
        else:
            sample_bound(ell_mu, ell_ev, ell_el, ell_vol, k, S, udraw)
            if pmask != 0:
                for j in range(ndim):
                    if (pmask >> j) & 1:
                        udraw[j] -= np.floor(udraw[j])
        inside = True
        for j in range(ndim):
            if not (udraw[j] >= 0.0 and udraw[j] <= 1.0):   # NaN-safe
                inside = False
                break
        if inside:
            for j in range(ndim):
                u_all[nd, j] = udraw[j]
            nd += 1
            n_in += 1
        else:
            n_out += 1
    return nd, n_in, n_out


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def run_core(args, ev_fn, tr_fn, ndim, pmask, n_live, f, batch, tol, max_iter, max_draws,
             seed, min_size, max_stale, log_z_null, log_b_crit, b_pad, n_confirm,
             log_x_arm, store_theta, max_total, g_tol, skip_ins, store_mb):
    """One rinse run.  Compiled per `args` type by sampler._compiled_core; the
    options are documented in sampler.make_sampler.  `pmask` has bit d set
    for each periodic dimension d (0: none)."""

    # ======================================================================
    # Options and buffers
    # ======================================================================
    if seed >= 0:
        np.random.seed(seed)
    if batch <= 0:
        # A bound of volume X/f accepts a fraction f e^-t of its draws after t
        # e-folds, so compressing by REBUILD_GAP takes this many draws.
        batch = max(50, int(n_live * (np.exp(REBUILD_GAP) - 1.0) / f))
    if max_draws < n_live:
        # stage 0 writes n_live rows before any budget check (and numba does
        # not bounds-check), so refuse rather than corrupt memory
        raise ValueError("max_draws must be at least n_live")
    if max_total <= 0:
        max_total = 20 * max_draws
    if min_size <= 0:
        min_size = ndim + MIN_SIZE_EXTRA
    if min_size < 2:
        min_size = 2

    max_dec = max_draws // batch + 8     # record capacity; grown if needed
    # leaves hold >= min_size points except separate modes, which may be
    # smaller; ndim + 1 points per leaf is the budget for those
    max_leaves = n_live // max(min(min_size, ndim + 1), 1) + 8

    # the current decomposition
    ell_mu = np.zeros((max_leaves, ndim))
    ell_ev = np.zeros((max_leaves, ndim, ndim))
    ell_el = np.zeros((max_leaves, ndim))
    ell_vol = np.zeros(max_leaves)
    ell_nat = np.zeros((max_leaves, ndim))
    ell_cnt = np.zeros(max_leaves, dtype=np.int64)
    cache = np.array([-1.0, np.nan, 0.0])
    # the ellipsoids the 1/q acceptance counts: the leaves themselves, or with
    # periodic dimensions their wrapped copies (ellipsoid.periodic_images)
    img_mu = ell_mu
    img_ev = ell_ev
    img_el = ell_el
    n_img = 0

    # the decomposition record, one entry per batch (entry 0: stage 0, the cube)
    dec_S = np.zeros(max_dec)                    # summed leaf volume
    dec_n = np.zeros(max_dec, dtype=np.int64)    # draws made
    dec_X = np.zeros(max_dec)                    # prior volume it was built at
    dec_it = np.zeros(max_dec, dtype=np.int64)   # iteration it was built at
    dec_k = np.zeros(max_dec, dtype=np.int64)    # leaves (0 = the cube)
    dec_m = np.zeros(max_dec, dtype=np.int64)    # overlap-depth bound
    dec_st = np.zeros(max_dec, dtype=np.int64)   # first stored row
    dec_off = np.zeros(max_dec, dtype=np.int64)  # first row in the store (-1: not stored)

    # Store of every sampled leaf, so the evidence pass need not rebuild them;
    # capped at store_mb (entries over the cap are rebuilt instead).
    st_max = int(store_mb * 1.0e6 / (8.0 * (ndim * ndim + 2 * ndim)))
    if skip_ins or st_max < 0:
        st_max = 0
    st_cap = 64 if 64 < st_max else st_max
    st_n = 0
    st_mu = np.empty((st_cap, ndim))
    st_ev = np.empty((st_cap, ndim, ndim))
    st_el = np.empty((st_cap, ndim))

    # replacement history: at iteration it, slot hist_wi[it-1] got row hist_p[it-1]
    n_hist = (max_iter if max_iter < max_draws else max_draws) + 2
    hist_wi = np.zeros(n_hist, dtype=np.int32)
    hist_p = np.zeros(n_hist, dtype=np.int32)

    # stored draws, grown by doubling up to max_draws
    cap = 65536 if max_draws > 65536 else max_draws
    if cap < n_live + batch:
        cap = n_live + batch if n_live + batch < max_draws else max_draws
    u_all = np.zeros((cap, ndim))
    ll_all = np.full(cap, -np.inf)
    ok_all = np.zeros(cap, dtype=np.bool_)
    nd = 0                               # stored draws
    n_outside = 0                        # draws outside the cube (not stored)
    udraw = np.empty(ndim)
    th_buf = np.empty((batch, ndim))

    # ======================================================================
    # Stage 0: live points from the prior
    # ======================================================================
    # A live point needs a finite log L, so non-finite draws are redrawn.  The
    # redrawn ones still count (n_vetoed): they are zero-weight prior draws,
    # and leaving them out would bias ln Z high.
    live_u = np.empty((n_live, ndim))
    live_ll = np.empty(n_live)
    n_like = 0
    one_u = np.empty((1, ndim))
    one_th = np.empty((1, ndim))
    one_ll = np.empty(1)
    n_vetoed = 0
    for i in range(n_live):
        v = -np.inf
        n_try = 0
        for _try in range(1000):
            for j in range(ndim):
                one_u[0, j] = np.random.random()
            ev_fn(one_u, args, one_ll, one_th, 1)
            v = one_ll[0]
            n_like += 1
            n_try += 1
            if np.isfinite(v):
                break
        n_vetoed += n_try - 1            # the last try is stored (as not valid if it failed)
        for j in range(ndim):
            live_u[i, j] = one_u[0, j]
            u_all[nd, j] = one_u[0, j]
        live_ll[i] = v
        ll_all[nd] = v
        ok_all[nd] = np.isfinite(v)
        nd += 1
    dec_S[0] = 1.0
    dec_n[0] = n_live + n_vetoed
    dec_k[0] = 0
    dec_m[0] = 1
    live_u0 = live_u.copy()

    # live log L in a min-heap; a NaN would break its order, so fall back to scans
    hv = np.empty(n_live)
    hs = np.empty(n_live, dtype=np.int64)
    nh = 0
    use_heap = True
    for i in range(n_live):
        if np.isnan(live_ll[i]):
            use_heap = False
        nh = _heap_push(hv, hs, nh, live_ll[i], i)

    # Vanilla NS starts from the non-vetoed prior fraction X_0 (estimated by
    # stage 0's acceptance); every X_i below is offset by it.
    n_fin0 = 0
    for i in range(n_live):
        if np.isfinite(live_ll[i]):
            n_fin0 += 1
    log_x0 = np.log(max(n_fin0, 1) / float(n_live + n_vetoed))

    # ======================================================================
    # Nested-sampling loop
    # ======================================================================
    # Plateaus (Fowlie, Handley & Su 2021): when q live points tie for the
    # worst log L, all q are removed first, compressing by the shrinking live
    # count, and refilled afterwards.  With q = 1 this is ordinary NS.  The
    # bound for the group is sized by X before the group, so it never shrinks
    # inside a plateau.
    ns_logZ = -1.0e300                   # vanilla NS evidence (dead points)
    ns_H = 0.0
    log_w_prev = log_x0                  # ln X before the latest removal
    log_X = log_x0
    log_x_bound = log_x0                 # ln X the next bound is sized by
    x_extra = 0.0                        # extra compression from plateaus (0 without)
    inv_sum = 0.0                        # sum 1/n_i, sum 1/n_i^2 over removals:
    inv_sq = 0.0                         # the NS error under a varying live count
    n_plateau = 0
    plateau_max = 1
    n_plateau_pts = 0
    pend = np.empty(n_live, dtype=np.int64)   # removed slots awaiting a refill
    n_pend = 0
    q = 0
    wl = 0.0                             # L*, the current threshold

    n_dec = 1                            # record entries so far
    cur = -1                             # entry being sampled
    q_start = 0                          # first row of the current batch
    n_queue = 0                          # stored draws in the current batch
    head = 0                             # next of them to test
    last_build = 0
    it = 0
    status = 0
    n_fut = 0                            # consecutive futile checks
    log_z_bound = np.nan
    newu = np.empty(ndim)
    newll = 0.0
    found_p = 0

    for step in range(1, max_iter + 1):
        # ---- start a group: remove every live point at the worst log L ----
        if n_pend == 0:
            if use_heap:
                wl, q, nh = _worst_group(hv, hs, nh, pend)
            else:
                wl = live_ll[0]
                for i in range(1, n_live):
                    if live_ll[i] < wl:
                        wl = live_ll[i]
                q = 0
                for i in range(n_live):
                    if live_ll[i] == wl:
                        pend[q] = i
                        q += 1
            if q >= n_live:
                # every live point on one contour: nothing left to compress
                # towards; the final live set accounts for the rest (L* X)
                status = 4
                break
            if q > 1:
                n_plateau += 1
                n_plateau_pts += q
                if q > plateau_max:
                    plateau_max = q

            log_x_bound = log_x0 - (step - 1.0) / n_live - x_extra
            for gi in range(q):
                n_cur = n_live - gi
                if gi > 0:
                    x_extra += 1.0 / n_cur - 1.0 / n_live
                inv_sum += 1.0 / n_cur
                inv_sq += 1.0 / (n_cur * n_cur)
                log_X = log_x0 - (step - 1.0 + gi + 1.0) / n_live - x_extra
                log_dX = log_w_prev + np.log1p(-np.exp(log_X - log_w_prev))
                term = wl + log_dX           # ln(L* dX)
                ns_logZ, ns_H = _ns_add(ns_logZ, ns_H, term, wl)
                log_w_prev = log_X
            n_pend = q

        # ---- refill one removed slot with a draw above L* ------------------
        wi = pend[n_pend - 1]
        n_pend -= 1
        it = step
        found = False
        while not found:
            if head >= n_queue or (it - last_build) >= max_stale:
                # -- new batch: rebuild the bound, draw `batch` points ------
                # Fixed batch sizes keep n_j independent of the draws; drawing
                # until a success would bias the estimator (Feroz et al. 2019,
                # app. B).  Unused draws stay in the estimate.
                if (nd + batch > max_draws
                        or nd + n_outside + n_vetoed + batch > max_total):
                    status = 2
                    break
                if nd + batch > cap:
                    nc = 2 * cap
                    if nc < nd + batch:
                        nc = nd + batch
                    if nc > max_draws:
                        nc = max_draws
                    tu = np.zeros((nc, ndim))
                    tu[:nd] = u_all[:nd]
                    u_all = tu
                    ll_all = _grow(ll_all[:nd], nc, -np.inf)
                    ok_all = _grow(ok_all[:nd], nc, False)
                    cap = nc
                if n_dec >= max_dec:
                    nm = 2 * max_dec
                    dec_S = _grow(dec_S, nm, 0.0)
                    dec_n = _grow(dec_n, nm, 0)
                    dec_X = _grow(dec_X, nm, 0.0)
                    dec_it = _grow(dec_it, nm, 0)
                    dec_k = _grow(dec_k, nm, 0)
                    dec_m = _grow(dec_m, nm, 0)
                    dec_st = _grow(dec_st, nm, 0)
                    dec_off = _grow(dec_off, nm, 0)
                    max_dec = nm

                X_i = max(np.exp(log_x_bound), 1e-300)
                last_build = it
                k = decomposition_at(live_u, f, X_i, it, cache, ell_mu, ell_ev, ell_el,
                                     ell_vol, ell_nat, ell_cnt, min_size, max_leaves, pmask)
                S = 0.0
                for e in range(k):
                    S += ell_vol[e]
                if S >= 1.0:
                    # a bound no smaller than the cube cannot beat it: sample
                    # the cube instead (MultiNest does the same)
                    k = 0
                    S = 1.0
                dec_S[n_dec] = S
                dec_n[n_dec] = batch
                dec_X[n_dec] = X_i
                dec_it[n_dec] = it
                dec_k[n_dec] = k
                if pmask != 0 and k > 0:
                    img_mu, img_ev, img_el, n_img = periodic_images(ell_mu, ell_ev, ell_el,
                                                                    0, k, pmask)
                else:
                    img_mu = ell_mu
                    img_ev = ell_ev
                    img_el = ell_el
                    n_img = k
                dec_m[n_dec] = overlap_depth_bound(img_mu, img_ev, img_el, n_img) if k > 0 else 1
                dec_st[n_dec] = nd
                dec_off[n_dec], st_n, st_mu, st_ev, st_el = _store_append(
                    st_mu, st_ev, st_el, st_n, st_max, ell_mu, ell_ev, ell_el, k)
                cur = n_dec
                n_dec += 1

                q_start = nd
                nd, n_queue, n_out = _draw_batch(u_all, nd, batch, k, S, ell_mu, ell_ev,
                                                 ell_el, ell_vol, udraw, pmask)
                n_outside += n_out
                if n_queue > 0:          # one call into the model per batch
                    ev_fn(u_all[q_start:nd], args, ll_all[q_start:nd], th_buf, n_queue)
                    for p in range(q_start, nd):
                        ok_all[p] = np.isfinite(ll_all[p])
                    n_like += n_queue
                head = 0

            if status != 0:
                break
            if head >= n_queue:          # the whole batch fell outside the cube
                continue

            # -- test the next queued draw --------------------------------
            p = q_start + head
            head += 1
            if ok_all[p] and ll_all[p] > wl:
                # MultiNest's 1/q acceptance (Feroz, Hobson & Bridges 2009): a point in q overlapping
                # ellipsoids is drawn q times as often, so accept it with
                # probability 1/q to make accepted points uniform in the union
                nq = count_containing(u_all[p], img_mu, img_ev, img_el, n_img)
                if nq <= 1 or np.random.random() * nq <= 1.0:
                    found = True
                    found_p = p
                    for j in range(ndim):
                        newu[j] = u_all[p, j]
                    newll = ll_all[p]

        if status != 0:
            break

        # ---- accept the replacement ----------------------------------------
        for j in range(ndim):
            live_u[wi, j] = newu[j]
        live_ll[wi] = newll
        if use_heap:
            nh = _heap_push(hv, hs, nh, newll, wi)
        hist_wi[it - 1] = wi
        hist_p[it - 1] = found_p

        # ---- stopping rules, every 20 iterations between groups ------------
        if it % 20 == 0 and n_pend == 0:
            lmax = _max(live_ll)
            # converged: the most the live set can still add, L_max X, is
            # below tol of the evidence so far
            if lmax + log_X < np.log(tol) + ns_logZ:
                status = 1
                break
            # futility: ln B_max = ln(Z_acc + L_max X) - ln Z_null can no
            # longer reach log_b_crit (armed after ln X < log_x_arm, and only
            # after n_confirm consecutive checks)
            if log_z_null > -1.0e300:
                b = lmax + log_X
                m = ns_logZ if ns_logZ > b else b
                log_z_bound = m + np.log(np.exp(ns_logZ - m) + np.exp(b - m))
                if (log_X - log_x0 < log_x_arm
                        and log_z_bound - log_z_null < log_b_crit - b_pad):
                    n_fut += 1
                    if n_fut >= n_confirm:
                        status = 3
                        break
                else:
                    n_fut = 0

    # ======================================================================
    # Importance-sampling evidence over every draw
    # ======================================================================
    u_out = u_all[:nd].copy()
    ll_out = ll_all[:nd].copy()
    ok_out = ok_all[:nd].copy()
    kf = dec_k[cur] if cur >= 0 else 0
    emu = ell_mu[:kf].copy()
    eev = ell_ev[:kf].copy()
    eel = ell_el[:kf].copy()
    evol = ell_vol[:kf].copy()
    dS = dec_S[:n_dec].copy()
    dn = dec_n[:n_dec].copy()
    dX = dec_X[:n_dec].copy()
    dit = dec_it[:n_dec].copy()
    dk = dec_k[:n_dec].copy()
    dm = dec_m[:n_dec].copy()
    dst = dec_st[:n_dec].copy()
    hwi = hist_wi[:it].copy()
    hp = hist_p[:it].copy()

    # every draw made (stored, outside the cube, vetoed) is in the estimate
    n_total = nd + n_outside + n_vetoed
    chk = 0
    for j in range(n_dec):
        chk += dn[j]
    if chk != n_total:
        raise RuntimeError("draw count does not match the decomposition record")

    lg = np.full(nd, np.nan)
    row_dec = np.empty(nd, dtype=np.int64)         # which batch made each row
    for j in range(n_dec):
        hi = dst[j + 1] if j + 1 < n_dec else nd
        for i in range(dst[j], hi):
            row_dec[i] = j
    if not skip_ins:
        lg, _, n_bad = log_g_where_needed(ll_out, row_dec, ns_logZ, u_out, ok_out, live_u0,
                                          hwi, hp, dS, dn, dX, dit, dk, dm, n_dec, f,
                                          min_size, max_leaves, g_tol, dec_off[:n_dec],
                                          st_mu, st_ev, st_el, pmask)
        if n_bad != 0:
            raise RuntimeError("replayed decomposition does not match the run")

    if store_theta:
        th_out = np.empty((nd, ndim))
        tr_fn(u_out, args, th_out, nd)
    else:
        th_out = np.empty((0, ndim))

    log_w = np.full(nd, np.nan if skip_ins else -np.inf)
    log_Z = np.nan
    log_Z_err = np.nan
    log_Z_err_strat = np.nan
    if not skip_ins:
        for i in range(nd):
            if ok_out[i]:
                log_w[i] = ll_out[i] - lg[i]
        log_Z, log_Z_err, log_Z_err_strat = weighted_evidence(log_w, ok_out, n_total,
                                                              row_dec, dn, n_dec)

    # upper bound on ln Z at exit, covering the reported INS estimate too
    if log_z_null > -1.0e300:
        b = _max(live_ll) + log_X
        a = ns_logZ
        if not skip_ins and log_Z > ns_logZ:
            a = log_Z
        m = a if a > b else b
        log_z_bound = m + np.log(np.exp(a - m) + np.exp(b - m))
        log_b_max = log_z_bound - log_z_null
    else:
        log_b_max = np.nan

    # ======================================================================
    # Vanilla NS: add the final live set, then its error
    # ======================================================================
    # (after the bound above, which, like the stopping rule, uses the
    # dead-point sum only)
    if it > 0:
        lw_live = log_X - np.log(float(n_live))
        for i in range(n_live):
            if live_ll[i] <= -1.0e300 or not np.isfinite(live_ll[i]):
                continue
            ns_logZ, ns_H = _ns_add(ns_logZ, ns_H, live_ll[i] + lw_live, live_ll[i])

    # sqrt(H / n_live) (Skilling), with n_live replaced by the effective
    # count sum(1/n_i) / sum(1/n_i^2) when plateaus varied it (a first-order
    # correction), plus the variance of the estimated X_0
    if n_plateau > 0 and inv_sq > 0.0:
        n_eff_live = inv_sum / inv_sq
    else:
        n_eff_live = float(n_live)
    ns_var = ns_H / n_eff_live if ns_H > 0.0 else 0.0
    ns_var += (1.0 - np.exp(log_x0)) / float(max(n_fin0, 1))
    ns_logZ_err = np.sqrt(ns_var)

    live_th = np.empty((n_live, ndim))
    tr_fn(live_u, args, live_th, n_live)

    return RinseResult(
        log_Z, log_Z_err, log_Z_err_strat,
        ns_logZ, ns_logZ_err, ns_H,
        status, it, n_like, n_total, n_outside, n_vetoed,
        n_plateau, plateau_max, n_plateau_pts, log_z_bound, log_b_max, log_X,
        u_out, th_out, ll_out, log_w, lg, ok_out,
        live_u, live_th, live_ll, emu, eev, eel, evol,
        dX, dit, dk, dm, dS, dn, dst, live_u0, hwi, hp)
