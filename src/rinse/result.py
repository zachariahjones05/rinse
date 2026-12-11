"""The result of a run."""

from collections import namedtuple

# Shapes: N stored draws, J decompositions,
# k leaves in the final decomposition, D dimensions.
RinseResult = namedtuple("RinseResult", [
    # ---- evidence ---------------------------------------------------------------
    "log_Z",                # INS log-evidence over every draw (NaN with skip_ins)
    "log_Z_err",            # its 1-sigma error, Eq. 20 (i.i.d. formula; conservative)
    "log_Z_err_strat",      # its 1-sigma error for the fixed-batch design (use this one)
    "log_Z_ns",             # vanilla nested-sampling evidence, an independent check
    "log_Z_ns_err",         # its error, ~sqrt(H / n_live)
    "H_ns",                 # information (KL divergence prior -> posterior), nats

    # ---- how the run ended ------------------------------------------------------
    "status",               # see analysis.STATUS
    "n_iter",               # nested-sampling iterations
    "n_like",               # likelihood calls
    "n_draws",              # every draw in the estimate, stored or not
    "n_outside",            # draws that fell outside the unit cube (zero weight, not stored)
    "n_vetoed",             # initial prior draws redrawn for a non-finite log L (zero weight)
    "n_plateau",            # iterations where several live points tied for the worst log L
    "plateau_max",          # the largest such tie
    "n_plateau_pts",        # live points removed inside ties
    "log_z_bound",          # largest ln Z still reachable at exit (futility test; NaN if off)
    "log_b_max",            # log_z_bound - log_z_null: upper limit on ln B (NaN if off)
    "log_X_final",          # final prior-volume estimate ln X

    # ---- draws (N rows) ---------------------------------------------------
    "u",                    # (N, D) unit-cube coordinates
    "theta",                # (N, D) physical parameters, or (0, D) unless store_theta
    "log_l",                # (N,) log-likelihood
    "log_w",                # (N,) log importance weight, log L - log g (-inf if not valid)
    "log_g",                # (N,) log importance density; a lower bound for draws that
                            # cannot matter (1e-4 of Z between them: constants.SKIP_TOL)
    "valid",                # (N,) finite log L

    # ---- final live set and its bound ---------------------------------------------
    "live_u",               # (n_live, D)
    "live_theta",           # (n_live, D)
    "live_log_l",           # (n_live,)
    "ell_mu",               # (k, D) centres of the final decomposition
    "ell_ev",               # (k, D, D) axes (columns)
    "ell_el",               # (k, D) squared semi-axes
    "ell_vol",              # (k,) volumes

    # ---- decomposition record and history (what the replay needs) ------------------
    "dec_X",                # (J,) prior volume decomposition j was built at
    "dec_it",               # (J,) iteration it was built at
    "dec_k",                # (J,) its leaf count; 0 = sampled the unit cube
    "dec_m",                # (J,) bound on its overlap depth
    "dec_S",                # (J,) summed leaf volume (1 for the cube)
    "dec_n",                # (J,) draws taken from it, stored or not
    "dec_start",            # (J,) first stored row it produced
    "live_u0",              # (n_live, D) initial live set
    "hist_wi",              # (n_iter,) live slot replaced at each iteration
    "hist_p",               # (n_iter,) row of `u` that replaced it
])
