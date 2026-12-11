"""Tunable constants, read by the numba kernels at compile time.

After changing anything here, clear numba's cache (see README, "Editing"):
numba does not notice that a constant in another module has changed.
"""

# ---- splitting (decompose.build_decomposition)
SPLIT_GAIN = 1.1        # a split must make the cluster this many times smaller in volume ...
SPLIT_BLOAT = 2.0       # ... unless the cluster is over this many times its target volume
KMEANS_MAXIT = 500      # cap on Lloyd iterations

# ---- cluster size
# The default min_size is D + MIN_SIZE_EXTRA = D + 2: the fewest points whose
# covariance stays full rank with any one of them left out.  (Previously
# max(25, D(D+3)/2): 44 in 8-D, 230 in 20-D, which blocks most splits.)
MIN_SIZE_EXTRA = 2

# ---- covariance shrinkage (fit.shrink_cov)
SHRINK_GRID = 11        # shrinkage amounts tried: s = 0, 0.1, ..., 1
SHRINK_PARENT = 1       # shrink a child towards its parent's covariance
SHRINK_DIAG = 2         # shrink the root towards its own diagonal

# ---- split proposals (split.best_split)
SPLIT_AXES = 3          # principal axes cut along, longest first
SPLIT_CUTS = 7          # evenly spaced quantile cuts per axis
SEP_PAD = 2.0           # two clusters are separate modes if disjoint with radii x SEP_PAD

# ---- rebuild interval (driver.run_core, the default `batch`)
# Compression, in e-folds of prior volume, between rebuilds of the bound.  A
# region the bound misses holds no live points and stays empty until a later
# fit covers it, and every fit is a new chance to do so: rare rebuilds keep
# such holes open long enough to lose a mode.
REBUILD_GAP = 0.2

# ---- evidence pass (evidence.log_g)
LEAF = 32               # draws per kd-tree leaf
FLAT_MIN_D = 6          # from this dimension on, the flat scan replaces the kd-tree
SKIP_TOL = 1e-4         # share of Z left to draws kept at their upper-bound weight
