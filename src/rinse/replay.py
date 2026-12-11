"""Rebuilding past decompositions from the recorded run.

The run records, per decomposition j, the prior volume X_j and iteration
it_j it was built at, and, per iteration, which live slot was replaced by
which draw (hist_wi, hist_p).  Replaying that history from the initial live
set recovers the live set at any iteration, and `decomposition_at` on it
recovers decomposition j exactly (the build is deterministic).  Every rebuilt
decomposition is checked against its recorded leaf count and volume sum.
"""

import numba as nb
import numpy as np

from .decompose import decomposition_at


@nb.njit(cache=True)
def prev_occupant(hist_wi, hist_p, n_live):
    """For each history step, the draw it overwrote (-1: the initial live point).
    Needed to run the replay backwards."""
    n_hist = hist_wi.shape[0]
    prev = np.empty(n_hist, dtype=np.int64)
    last = np.full(n_live, -1, dtype=np.int64)
    for t in range(n_hist):
        w = hist_wi[t]
        prev[t] = last[w]
        last[w] = hist_p[t]
    return prev


@nb.njit(cache=True)
def forward(live, draws, hist_wi, hist_p, hpos, target):
    """Apply history steps hpos .. target-1 to `live`; returns the new hpos."""
    if target > hist_wi.shape[0]:
        target = hist_wi.shape[0]
    D = live.shape[1]
    while hpos < target:
        w_i = hist_wi[hpos]
        p_i = hist_p[hpos]
        for d in range(D):
            live[w_i, d] = draws[p_i, d]
        hpos += 1
    return hpos


@nb.njit(cache=True)
def backward(live, live_u0, draws, hist_wi, prev, hpos, target):
    """Undo history steps down to `target`; returns the new hpos."""
    if target > hist_wi.shape[0]:
        target = hist_wi.shape[0]
    D = live.shape[1]
    while hpos > target:
        hpos -= 1
        w_i = hist_wi[hpos]
        q = prev[hpos]
        if q >= 0:
            for d in range(D):
                live[w_i, d] = draws[q, d]
        else:
            for d in range(D):
                live[w_i, d] = live_u0[w_i, d]
    return hpos


@nb.njit(cache=True)
def rebuild_entry(j, live, f, min_size, max_leaves, dec_X, dec_it, dec_k, dec_S,
                  cache, ell_mu, ell_ev, ell_el, ell_vol, ell_nat, ell_cnt, pmask):
    """Rebuild decomposition j into ell_* (`live` must be the live set at
    iteration dec_it[j]).  Returns (k, S, n_mismatch): leaf count, summed
    volume, and how many of the two recorded values it failed to reproduce."""
    k = decomposition_at(live, f, dec_X[j], dec_it[j], cache, ell_mu, ell_ev,
                         ell_el, ell_vol, ell_nat, ell_cnt, min_size, max_leaves, pmask)
    S = 0.0
    for e in range(k):
        S += ell_vol[e]
    bad = 0
    if k != dec_k[j]:
        bad += 1
    if not (abs(S - dec_S[j]) <= 1e-12 * dec_S[j]):
        bad += 1
    return k, S, bad
