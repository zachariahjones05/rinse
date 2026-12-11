"""Building a sampler for a user's model: `make_sampler`, `make_transform`.

Compilation strategy: `run_core` is compiled once per `args` type against a
fixed signature in which the model enters as two first-class functions, and
is cached on disk.  Per session only two small wrappers around the user's
`loglike` and `prior_transform` are compiled (about a second).  Options are
always passed positionally and fully typed, so every call with the same
`args` type uses one specialisation.
"""

import functools
import math
import textwrap

import numba as nb
import numpy as np

from .driver import run_core

# (name, default, type, description).  The one place options are defined:
# the call path, the njit path and the docstring are all generated from it,
# and the order must match `run_core`'s arguments.
RUN_OPTIONS = (
    ("n_live", 400, int, "live points; cost scales as n_live x information"),
    ("f", 0.3, float, "target efficiency: each bound is enlarged to X / f. Use 0.1-0.2 "
                      "for strongly multimodal problems or modes against a prior edge"),
    ("batch", 0, int, "draws per bound rebuild; 0 = max(50, 0.22 n_live / f)"),
    ("tol", 0.1, float, "converged when L_max X < tol Z"),
    ("max_iter", 1_000_000, int, "iteration cap (status 0)"),
    ("max_draws", 400_000, int, "cap on stored draws (status 2)"),
    ("seed", -1, int, "RNG seed; >= 0 for a reproducible run"),
    ("min_size", 0, int, "least points per ellipsoid; 0 = D + 2. MultiNest's 2 lets thin "
                         "contours shred and biases log_Z low"),
    ("max_stale", 1_000_000_000, int, "rebuild the bound after this many iterations at most"),
    ("log_z_null", -np.inf, float, "ln Z of the null model; finite enables the futility exit "
                                   "(status 3): stop once ln B cannot reach log_b_crit"),
    ("log_b_crit", 5.0, float, "detection threshold on ln B for the futility exit"),
    ("b_pad", 1.0, float, "slack (nats) in the futility test"),
    ("n_confirm", 5, int, "consecutive futile checks (20 iterations apart) before stopping"),
    ("log_x_arm", -1.0, float, "futility exit only after ln X has fallen below this"),
    ("store_theta", False, bool, "keep the physical parameters of every draw (result.theta)"),
    ("max_total", 0, int, "cap on all draws, including those outside the cube; "
                          "0 = 20 max_draws (status 2)"),
    ("g_tol", 1e-3, float, "largest relative error of g at any draw (log_Z is off by at most this, "
                           "usually far less); 0 scores every draw exactly, which is slow"),
    ("skip_ins", False, bool, "skip the INS evidence pass (most of the wall time on a cheap "
                              "likelihood): log_Z = NaN and only log_Z_ns is reported"),
    ("store_mb", 256.0, float, "memory cap for stored bounds; entries over it are rebuilt "
                               "(slower, same result)"),
)


def _literal(v):
    """A default as Python source (repr(-np.inf) is not valid source)."""
    if isinstance(v, float) and not math.isfinite(v):
        return "np.nan" if math.isnan(v) else ("np.inf" if v > 0 else "-np.inf")
    return repr(v)


_SIGNATURE = ", ".join(f"{n}={_literal(d)}" for n, d, _, _ in RUN_OPTIONS)
_NAMES = ", ".join(n for n, _, _, _ in RUN_OPTIONS)
_FOR_ARGS_SRC = f"""
@nb.njit(nogil=True)
def run(args, {_SIGNATURE}):
    return core(args, ev_fn, tr_fn, ndim, pmask, {_NAMES})
"""


def _eval_signature(args_ty):
    """ev_fn(u_block, args, out_logl, out_theta, n)"""
    return nb.types.void(nb.float64[:, ::1], args_ty, nb.float64[::1],
                         nb.float64[:, ::1], nb.int64)


def _transform_signature(args_ty):
    """tr_fn(u_block, args, out_theta, n)"""
    return nb.types.void(nb.float64[:, ::1], args_ty, nb.float64[:, ::1], nb.int64)


_NB_TYPE = {int: nb.int64, float: nb.float64, bool: nb.boolean}


@functools.lru_cache(maxsize=None)
def _compiled_core(args_ty, ev_ft, tr_ft):
    """`run_core` compiled (or loaded from disk) for one `args` type.

    Compiled eagerly: a FunctionType argument must be declared, or numba
    types the dispatcher by identity and the cache never hits.
    """
    sig = (args_ty, ev_ft, tr_ft, nb.int64, nb.int64) + tuple(_NB_TYPE[t] for _, _, t, _ in RUN_OPTIONS)
    return nb.njit(sig, nogil=True, cache=True)(run_core)


def _periodic_mask(periodic, ndim):
    """The periodic dimensions as a bitmask (bit d set: dimension d)."""
    if periodic is None:
        return 0
    dims = [int(d) for d in np.atleast_1d(periodic)]
    if ndim > 63 and dims:
        raise ValueError("periodic dimensions need ndim <= 63")
    mask = 0
    for d in dims:
        if not 0 <= d < ndim:
            raise ValueError(f"periodic dimension {d} is outside 0 .. {ndim - 1}")
        mask |= 1 << d
    return mask


class Sampler:
    """Returned by `make_sampler`; call it as ``sampler(args, **options)``."""

    def __init__(self, loglike, prior_transform, ndim, periodic=None):
        self.loglike = loglike
        self.prior_transform = prior_transform
        self.ndim = int(ndim)
        self.periodic = tuple(sorted({int(d) for d in np.atleast_1d(periodic)})) \
            if periodic is not None else ()
        self.pmask = _periodic_mask(periodic, self.ndim)
        self._parts_by_type = {}        # args type -> (core, ev_fn, tr_fn)
        self._njit_by_type = {}         # args type -> njit wrapper

    def _parts(self, args_ty):
        got = self._parts_by_type.get(args_ty)
        if got is None:
            loglike = self.loglike
            prior_transform = self.prior_transform
            ev_sig = _eval_signature(args_ty)
            tr_sig = _transform_signature(args_ty)

            # The only compiled code that sees the user's functions.
            @nb.njit(ev_sig, nogil=True)
            def ev_fn(u, args, out_logl, out_theta, n):
                for i in range(n):
                    prior_transform(u[i], out_theta[i], args)
                    out_logl[i] = loglike(out_theta[i], args)

            @nb.njit(tr_sig, nogil=True)
            def tr_fn(u, args, out_theta, n):
                for i in range(n):
                    prior_transform(u[i], out_theta[i], args)

            core = _compiled_core(args_ty, nb.types.FunctionType(ev_sig),
                                  nb.types.FunctionType(tr_sig))
            got = (core, ev_fn, tr_fn)
            self._parts_by_type[args_ty] = got
        return got

    def __call__(self, args, **options):
        """Run the sampler on `args`; returns a `RinseResult`."""
        core, ev_fn, tr_fn = self._parts(nb.typeof(args))
        values = [cast(options.pop(name, default)) for name, default, cast, _ in RUN_OPTIONS]
        if options:
            raise TypeError("unknown option(s): " + ", ".join(sorted(options)))
        return core(args, ev_fn, tr_fn, self.ndim, self.pmask, *values)

    def warm(self, args, n_live=None):
        """Compile everything for this `args` type with a tiny throwaway run."""
        n = max(self.ndim + 2, 4) if n_live is None else int(n_live)
        return self(args, n_live=n, max_draws=n, max_iter=1, seed=0)

    def for_args(self, args):
        """An njit function ``run(args, **options)`` for calling the sampler
        from inside other jitted code (including ``prange`` loops).  Not
        needed from Python, and slower to compile than the plain call."""
        args_ty = nb.typeof(args)
        run = self._njit_by_type.get(args_ty)
        if run is None:
            core, ev_fn, tr_fn = self._parts(args_ty)
            ns = {"core": core, "ev_fn": ev_fn, "tr_fn": tr_fn, "ndim": self.ndim,
                  "pmask": self.pmask, "nb": nb, "np": np}
            exec(_FOR_ARGS_SRC, ns)     # numba needs literal defaults in the def
            run = ns["run"]
            self._njit_by_type[args_ty] = run
        return run


def make_sampler(loglike, prior_transform, ndim, periodic=None):
    """Build a rinse sampler for a model.

    Parameters
    ----------
    loglike : njit function ``(theta, args) -> float``
        Log-likelihood.  Return -inf to exclude a point.
    prior_transform : njit function ``(u, theta, args) -> None``
        Writes the physical parameters for unit-cube point u into theta.
    ndim : int
        Number of parameters.
    periodic : sequence of int, optional
        Unit-cube dimensions that wrap around (u = 0 and u = 1 are the same
        point), such as phases or angles whose prior covers one full period.
        A mode across the edge is then bounded as one region instead of two
        halves pressed against the faces, and no draw is lost outside the
        cube along these dimensions.

    Returns
    -------
    Sampler
        ``sampler(args, **options) -> RinseResult``.  Build it once and reuse
        it: it compiles itself for ``nb.typeof(args)`` on first use.
        ``sampler.warm(args)`` compiles without a real run;
        ``sampler.for_args(args)`` gives an njit version.

    Options
    -------
    __OPTIONS__
    """
    return Sampler(loglike, prior_transform, int(ndim), periodic)


def _options_doc(indent):
    lines = []
    for name, default, cast, desc in RUN_OPTIONS:
        lines.append(f"{name} : {cast.__name__}, default {_literal(default)}")
        lines += ["    " + s for s in textwrap.wrap(desc, 68)]
    return ("\n" + indent).join(lines)


# Match the placeholder's indentation (Python 3.13+ strips docstring indents).
_indent = next(ln[:ln.index("__OPTIONS__")] for ln in make_sampler.__doc__.splitlines()
               if "__OPTIONS__" in ln)
make_sampler.__doc__ = make_sampler.__doc__.replace("__OPTIONS__", _options_doc(_indent))


def make_transform(prior_transform, ndim):
    """``(transform_all, transform_column)`` to rebuild theta from u.

    ``transform_all(u, args)`` returns the (N, ndim) physical block;
    ``transform_column(u, args, d)`` returns parameter d only (what
    `summary` uses, so memory stays at N floats).
    """
    ndim = int(ndim)

    @nb.njit(nogil=True)
    def transform_all(u, args):
        n = u.shape[0]
        out = np.empty((n, ndim))
        th = np.empty(ndim)
        for i in range(n):
            prior_transform(u[i], th, args)
            for j in range(ndim):
                out[i, j] = th[j]
        return out

    @nb.njit(nogil=True)
    def transform_column(u, args, d):
        n = u.shape[0]
        out = np.empty(n)
        th = np.empty(ndim)
        for i in range(n):
            prior_transform(u[i], th, args)
            out[i] = th[d]
        return out

    return transform_all, transform_column
