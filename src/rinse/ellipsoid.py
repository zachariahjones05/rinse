"""Single-ellipsoid primitives: volumes, containment, sampling, moments.

An ellipsoid is stored as (mu, V, el) with V the eigenvectors (columns) and
el the squared semi-axes, so it is {x : sum_a ((V^T (x - mu))_a)^2 / el_a <= 1}.
Any enlargement is already in el.
"""

import numba as nb
import numpy as np


@nb.njit(cache=True)
def unit_ball_volume(D):
    """Volume of the unit D-ball by the recursion V_D = (2 pi / D) V_(D-2)."""
    if D % 2 == 0:
        v = 1.0
        i = 2
    else:
        v = 2.0
        i = 3
    while i <= D:
        v *= 2.0 * np.pi / i
        i += 2
    return v


@nb.njit(cache=True)
def ellipsoid_volume(el):
    """Volume from the squared semi-axes, falling back to logs on under/overflow."""
    D = el.shape[0]
    p = 1.0
    for j in range(D):
        p *= el[j]
    if p > 0.0 and np.isfinite(p):
        return unit_ball_volume(D) * np.sqrt(p)
    s = 0.0
    for j in range(D):
        if el[j] <= 0.0:
            return 0.0
        s += np.log(el[j])
    return np.exp(np.log(unit_ball_volume(D)) + 0.5 * s)


@nb.njit(cache=True)
def count_containing(u, mus, evs, els, k):
    """How many of the first k ellipsoids contain the point u."""
    D = u.shape[0]
    q = 0
    for e in range(k):
        s = 0.0
        for a in range(D):
            proj = 0.0
            for b in range(D):
                proj += evs[e, b, a] * (u[b] - mus[e, b])
            s += proj * proj / els[e, a]
            if s > 1.0:
                break
        if s <= 1.0:
            q += 1
    return q


@nb.njit(cache=True)
def periodic_images(mu, ev, el, o, k, pmask):
    """Every copy of ellipsoids o .. o+k-1, translated by whole periods along
    the periodic dimensions (bit d of `pmask`), whose bounding box reaches
    the unit cube.  Returns (mu, ev, el, n) of the n copies.

    A draw wrapped into the cube came from ellipsoid E if u + n lies in E for
    some integer shift n, that is if u lies in the copy E - n.  Counting the
    copies that contain u therefore gives the density of wrapped draws, and
    every test that counts ellipsoids (g(u), the 1/q acceptance, the overlap
    bound) is run on the copies.
    """
    D = mu.shape[1]
    lo = np.zeros((k, D), dtype=np.int64)
    hi = np.zeros((k, D), dtype=np.int64)
    n = 0
    for e in range(k):
        cnt = 1
        for d in range(D):
            if (pmask >> d) & 1:
                h2 = 0.0                # half-width of the bounding box along d
                for a in range(D):
                    h2 += ev[o + e, d, a] * ev[o + e, d, a] * el[o + e, a]
                h = np.sqrt(h2)
                m = mu[o + e, d]
                # copy centre m - s reaches [0, 1] iff m - h - 1 <= s <= m + h
                lo[e, d] = int(np.ceil(m - h - 1.0))
                hi[e, d] = int(np.floor(m + h))
                cnt *= hi[e, d] - lo[e, d] + 1
        n += cnt

    out_mu = np.empty((n, D))
    out_ev = np.empty((n, D, D))
    out_el = np.empty((n, D))
    s = np.empty(D, dtype=np.int64)
    p = 0
    for e in range(k):
        for d in range(D):
            s[d] = lo[e, d]
        while True:
            for d in range(D):
                out_mu[p, d] = mu[o + e, d] - s[d]
                out_el[p, d] = el[o + e, d]
                for b in range(D):
                    out_ev[p, d, b] = ev[o + e, d, b]
            p += 1
            d = 0                       # odometer over the shifts
            while d < D:
                if s[d] < hi[e, d]:
                    s[d] += 1
                    break
                s[d] = lo[e, d]
                d += 1
            if d == D:
                break
    return out_mu, out_ev, out_el, n


@nb.njit(cache=True)
def sample_in_ellipsoid(mu, ev, el, out):
    """Uniform draw from one ellipsoid, written into `out`."""
    D = mu.shape[0]
    z = np.empty(D, dtype=np.float64)
    nrm = 0.0
    for j in range(D):
        z[j] = np.random.normal(0.0, 1.0)
        nrm += z[j] * z[j]
    nrm = np.sqrt(nrm)
    r = np.random.random() ** (1.0 / D)     # radius uniform in volume
    for j in range(D):
        z[j] = z[j] / nrm * r * np.sqrt(el[j])
    for i in range(D):
        v = 0.0
        for j in range(D):
            v += ev[i, j] * z[j]
        out[i] = v + mu[i]


@nb.njit(cache=True)
def sample_bound(mus, evs, els, vols, k, S, out):
    """Draw from a union of k ellipsoids: pick one in proportion to its volume
    (S = total volume), then sample it uniformly.  The density of the result
    is q(u) / S, q(u) the number of ellipsoids containing u."""
    r = np.random.random() * S
    acc = 0.0
    pick = k - 1
    for e in range(k):
        acc += vols[e]
        if r <= acc:
            pick = e
            break
    sample_in_ellipsoid(mus[pick], evs[pick], els[pick], out)


@nb.njit(cache=True)
def moments(U):
    """Mean and sample covariance (divisor N - 1) of the rows of U."""
    N, D = U.shape
    mu = np.zeros(D, dtype=np.float64)
    for j in range(D):
        s = 0.0
        for i in range(N):
            s += U[i, j]
        mu[j] = s / N
    C = np.zeros((D, D), dtype=np.float64)
    if N <= 1:
        return mu, C
    for a in range(D):
        for b in range(a, D):
            s = 0.0
            for i in range(N):
                s += (U[i, a] - mu[a]) * (U[i, b] - mu[b])
            s /= (N - 1)
            C[a, b] = s
            C[b, a] = s
    ok = True
    for a in range(D):
        for b in range(D):
            if not np.isfinite(C[a, b]):
                ok = False
    if not ok:
        # a non-finite matrix makes LAPACK's eigh segfault rather than raise
        for a in range(D):
            for b in range(D):
                C[a, b] = 1.0 if a == b else 0.0
    return mu, C


@nb.njit(cache=True)
def enclosing_logvol(U, mu, C, L, z, lcap):
    """ln(V / V_D) of the ellipsoid with shape C, centre mu, through U's
    outermost point: 0.5 ln det C + (D/2) ln kfac.

    Uses a Cholesky factor written into `L` (cheaper than eigh; enough to
    compare shapes).  Returns +inf if C is not positive definite, and stops
    early with +inf once the result is known to exceed `lcap` (pass +inf to
    disable).
    """
    N, D = U.shape
    for j in range(D):
        s = C[j, j]
        for k in range(j):
            s -= L[j, k] * L[j, k]
        if not (s > 0.0):
            return np.inf
        L[j, j] = np.sqrt(s)
        for i in range(j + 1, D):
            s = C[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            L[i, j] = s / L[j, j]
    logdet = 0.0
    for j in range(D):
        logdet += 2.0 * np.log(L[j, j])
    kcap = np.inf
    if lcap < np.inf:
        kcap = np.exp((lcap - 0.5 * logdet) * 2.0 / D) * (1.0 + 1e-6)
    kfac = 0.0
    for i in range(N):
        s = 0.0
        for a in range(D):
            t = U[i, a] - mu[a]
            for b in range(a):
                t -= L[a, b] * z[b]
            z[a] = t / L[a, a]
            s += z[a] * z[a]
        if s > kfac:
            kfac = s
            if kfac > kcap:
                return np.inf
    if not (kfac > 0.0) or not np.isfinite(kfac):
        return np.inf
    return 0.5 * logdet + 0.5 * D * np.log(kfac)


@nb.njit(cache=True)
def may_intersect(a, b, mu, ev, el, rmax, rmin):
    """False only if ellipsoids a and b are provably disjoint.

    Two conservative tests: bounding spheres (|mu_a - mu_b| > r_a + r_b), and
    point-to-ellipsoid (centre b at Mahalanobis distance d > 1 from a lies at
    least (d - 1) * rmin_a from it in Euclidean terms), tried both ways.
    rmax/rmin are the largest/smallest semi-axes.  A small margin keeps
    round-off from separating touching ellipsoids.
    """
    D = mu.shape[1]
    margin = 1.0 + 1e-6
    d2 = 0.0
    for c in range(D):
        t = mu[a, c] - mu[b, c]
        d2 += t * t
    if np.sqrt(d2) > (rmax[a] + rmax[b]) * margin:
        return False
    for rep in range(2):
        p = a if rep == 0 else b
        o = b if rep == 0 else a
        m2 = 0.0
        for c in range(D):
            proj = 0.0
            for dd in range(D):
                proj += ev[p, dd, c] * (mu[o, dd] - mu[p, dd])
            m2 += proj * proj / el[p, c]
        dm = np.sqrt(m2)
        if dm > 1.0 and (dm - 1.0) * rmin[p] > rmax[o] * margin:
            return False
    return True


@nb.njit(cache=True)
def overlap_depth_bound(mu, ev, el, k):
    """Upper bound on the number of the k ellipsoids any one point lies in.

    A point inside q ellipsoids makes a q-clique in their intersection graph,
    and a clique has at most (degeneracy + 1) vertices.  `may_intersect` only
    adds edges, so the bound can be loose but never too small.  The evidence
    pass needs it to cap what a decomposition can still add to g(u).
    """
    if k <= 1:
        return k
    D = mu.shape[1]
    rmax = np.empty(k)
    rmin = np.empty(k)
    for e in range(k):
        mx = el[e, 0]
        mn = el[e, 0]
        for c in range(1, D):
            if el[e, c] > mx:
                mx = el[e, c]
            if el[e, c] < mn:
                mn = el[e, c]
        rmax[e] = np.sqrt(mx)
        rmin[e] = np.sqrt(mn)

    adj = np.zeros((k, k), dtype=np.bool_)
    deg = np.zeros(k, dtype=np.int64)
    for a in range(k):
        for b in range(a + 1, k):
            if may_intersect(a, b, mu, ev, el, rmax, rmin):
                adj[a, b] = True
                adj[b, a] = True
                deg[a] += 1
                deg[b] += 1

    # degeneracy: repeatedly remove the vertex of smallest remaining degree
    removed = np.zeros(k, dtype=np.bool_)
    dgn = 0
    for _ in range(k):
        pick = -1
        best = k + 1
        for v in range(k):
            if not removed[v] and deg[v] < best:
                best = deg[v]
                pick = v
        if best > dgn:
            dgn = best
        removed[pick] = True
        for v in range(k):
            if adj[pick, v] and not removed[v]:
                deg[v] -= 1
    return dgn + 1
