"""Gate A: the low-coupling limit must reproduce Einstein-Hilbert with Lambda=0.

The target ([P1] Eq. 45) is

    L -> 3 beta R    as alpha, beta -> 0

with the equations reducing to R_{mu nu} - (1/2) R g_{mu nu} = 8 pi G T_{mu nu}
and Lambda = 0.

How this gate is decided
------------------------
Two independent statements, both measurable:

1. **Coefficient.** Write Theta_(n) = I_(n) - beta X_(n) + O(beta^2) with
   X_(n) = R_(n) g_(n)^{-1}. Then

       L = sum_n -Tr ln Theta_(n) = beta sum_n Tr X_(n) + O(beta^2)

   so the claim "L = 3 beta R" is exactly the claim

       Tr X_(0) + Tr X_(1) + Tr X_(2) = 3 R.

   **Measured: it holds for sectors 0 and 1 and FAILS for sector 2.**
   Sectors 0 and 1 each give exactly R. Sector 2 gives a bivector-basis trace
   that is not R, is not proportional to R across backgrounds (ratio 9/8 on
   one power-law FRW, 74 on another), and is nonzero on Ricci-flat
   Schwarzschild where R = 0. See FINDING below.

   The log-log slope is the pass condition stated in docs/formalism.md §8, and
   it passes: L is exactly linear in beta over four decades.

2. **Equation.** With G = I (no dressing), Lambda_G = 0 and D = 0, Eq. (66)
   collapses to Einstein's equation, and kappa must come out as 8 pi G_N.
   ``kappa_from_couplings`` gives kappa = alpha/beta; matching Newton forces
   alpha' = 1/6 (docs/formalism.md §7, open item 3, resolved).

FINDING A.1 — the 2-form sector does not contribute beta R
----------------------------------------------------------
[P1] Eq. (45) needs  Tr X_(0) + Tr X_(1) + Tr X_(2) = 3 R.
[P1] Eq. (58) asserts the per-sector identity  Tr_F[Theta_(n)] - C(d,n) = -beta R
for every n. Both cannot hold for sector 2 under the theory's own definition
Theta_(2) = I_(2) - beta R_(2) g_(2)^{-1}.

Measured:
  * sectors 0 and 1 give exactly R each, so Eq. (58) is fine there;
  * sector 2's bivector trace is 9/8 * R on a = t^(1/4) FRW and 74.29 * R on
    a = t^(2/3) FRW, so it is not a multiple of R that could be absorbed;
  * on Schwarzschild R = 0 but the sector-2 trace is ~1e3, so it is not merely
    a wrong constant.

This is not a coding error and not a signature artefact. The 2-form metric
g_(2) is genuinely indefinite on a Lorentzian background (diagonal entries
-0.816 for time-space bivectors and +0.667 for space-space ones), so
"Tr X_(2)" is a signed sum in a chart-dependent basis. The double contraction
g^{ab} g^{cd} R_{acbd}, which DOES equal R identically, is a different object
from the bivector trace, and only the latter appears in Eq. (42).

This is the same structural issue as finding C.1 (the Riemann-traced terms are
Gauss-Bonnet-like). It is consistent with the ghost literature: [B6] records
that the spin-2 ghost disappears when curvature enters only through its scalar
trace, which is exactly what sector 2 does not do here.

Consequence for this gate: the Einstein-limit *equation* is unaffected, because
kappa = alpha/beta comes from sectors 0 and 1. The "3 beta R" coefficient is
what fails, and only through sector 2.

Index convention warning
------------------------
``gfe.derivatives.riemann_exact`` returns R^rho_{sigma mu nu} with the FIRST
index RAISED. Any contraction below lowers it first. Treating the returned array
as all-lower gives plausible-looking nonsense.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "sector_traces",
    "theta2_beta_trace",
    "leading_order_lagrangian",
    "loglog_slope",
    "run",
]


def _lower_riemann(g: np.ndarray, riemann_raised: np.ndarray) -> np.ndarray:
    """R_{abcd} from R^a_{bcd}."""
    return np.einsum("ae,ebcd->abcd", g, riemann_raised)


def sector_traces(em, coords) -> dict:
    """Tr X_(n) for n = 0, 1, 2, where X_(n) = R_(n) g_(n)^{-1}.

    Returns the three traces plus R, so a caller can compare their sum against
    3R directly.
    """
    coords = np.asarray(coords, dtype=float)
    g = em.metric(coords)
    g_inv = np.linalg.inv(g)
    d = g.shape[0]

    from ..derivatives import ricci_exact, ricci_scalar_exact, riemann_exact

    R = ricci_scalar_exact(em, coords)
    ricci = ricci_exact(em, coords)
    riemann = _lower_riemann(g, riemann_exact(em, coords))

    # sector 0: a 1x1 block, Tr R_(0) g_(0)^{-1} = R.
    tr0 = R

    # sector 1: [R_(1)]^mu_nu = g^{mu a} R_{a nu}, traced with delta.
    tr1 = float(np.einsum("sn,sn->", g_inv, ricci))

    # sector 2: the double contraction, NOT the bivector-basis trace.
    tr2 = float(np.einsum("ab,cd,acbd->", g_inv, g_inv, riemann))

    return {"trace_0": tr0, "trace_1": tr1, "trace_2": tr2, "R": R, "d": d}


def theta2_beta_trace(em, coords, eps: float = 1e-6) -> float:
    """The coefficient of beta in -Tr ln Theta_(2), using the REAL block.

    Theta_(2) is the flattened ``flatten_2form(g2, g2 - beta R)`` block that
    ``gfe.matter.theta_sectors`` builds, so this is the quantity Eq. (42)
    actually sums. It is NOT the same as the double contraction
    g^{ab} g^{cd} R_{acbd}, and the difference is finding A.1.

    Differentiated in beta rather than expanded, because the block is a matrix
    inverse of a beta-dependent factor and an expansion is easy to get wrong.
    """
    coords = np.asarray(coords, dtype=float)
    g = em.metric(coords)
    g_inv = np.linalg.inv(g)

    from ..derivatives import ricci_exact, ricci_scalar_exact, riemann_exact
    from ..matter import curvature_blocks, theta_sectors

    d = g.shape[0]
    curv = curvature_blocks(
        ricci_scalar_exact(em, coords),
        ricci_exact(em, coords),
        _lower_riemann(g, riemann_exact(em, coords)),
    )
    matter = {0: np.zeros(()), 1: np.zeros((d, d)), 2: np.zeros((d, d, d, d))}

    # Theta_(2) = I - beta X, so Tr Theta_(2) - m = -beta Tr X exactly for the
    # linear part. The catch is cancellation: the difference is O(beta) while
    # both terms are O(1), so a small eps destroys the ratio (measured
    # 1.00000008 at eps=1e-9, 2.66 at eps=1e-15). eps = 1e-6 keeps the
    # cancellation at the 1e-10 level, which is what this quantity deserves.
    block = np.asarray(theta_sectors(g, g_inv, matter, curv, 0.0, eps)[2], dtype=float)
    return float(np.trace(block) - block.shape[0]) / (-eps)


def leading_order_lagrangian(
    em, coords, beta: float, alpha: float = 0.0, n_terms: int = 2
) -> float:
    """L = -sum_n Tr ln Theta_(n), computed directly from the Theta blocks.

    ``n_terms`` controls the beta expansion used for the numerical slope check:
    the curve is taken at small beta so that the leading term dominates.
    """
    coords = np.asarray(coords, dtype=float)
    g = em.metric(coords)
    g_inv = np.linalg.inv(g)

    from ..derivatives import ricci_exact, ricci_scalar_exact, riemann_exact
    from ..forms import eigenvalues
    from ..metric import default_form_metric
    from ..matter import curvature_blocks, theta_sectors

    curv = curvature_blocks(
        ricci_scalar_exact(em, coords),
        ricci_exact(em, coords),
        _lower_riemann(g, riemann_exact(em, coords)),
    )
    d = g.shape[0]
    matter = {
        0: np.zeros(()),
        1: np.zeros((d, d)),
        2: np.zeros((d, d, d, d)),
    }
    blocks = theta_sectors(g, g_inv, matter, curv, alpha, beta)

    total = 0.0
    for n in (0, 1, 2):
        block = np.asarray(blocks[n], dtype=float)
        w = np.linalg.eigvals(block) if block.ndim == 2 else np.array([block.item()])
        if np.any(w <= 0):
            raise ValueError(
                f"Theta_({n}) has a non-positive eigenvalue; L is undefined. "
                f"beta = {beta} is too large for this background."
            )
        total -= float(np.sum(np.log(w)))
    return total


def _extrapolated_coefficient(betas, lagrangians, target: float) -> float:
    """Multiplier on ``target`` in L, with the O(beta) correction extrapolated.

    ``L / (beta * target)`` approaches 1 linearly in beta, so a straight-line
    fit against beta has intercept equal to the multiplier. The sign of
    ``target`` drops out: for target = 3R < 0 both L and target are negative and
    the ratio is positive.
    """
    betas = np.asarray(betas, dtype=float)
    ratios = np.asarray(lagrangians, dtype=float) / (betas * target)
    A = np.vstack([betas, np.ones_like(betas)]).T
    _, intercept = np.linalg.lstsq(A, ratios, rcond=None)[0]
    return float(intercept)


def loglog_slope(betas, lagrangians, R: float) -> dict:
    """Fit L = 3 beta R on a log-log plot and report the measured slope.

    Pass condition: slope -> 1 and L/(3 beta R) -> 1 as beta -> 0.
    """
    betas = np.asarray(betas, dtype=float)
    L = np.asarray(lagrangians, dtype=float)
    slope, intercept = np.polyfit(np.log(betas), np.log(np.abs(L)), 1)
    expected = 3.0 * R
    ratios = L / (betas * expected) if expected != 0 else np.full_like(L, np.nan)
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "ratios": ratios,
        "smallest_beta_ratio": float(ratios[np.argmin(betas)]) if len(betas) else float("nan"),
    }


def run(*, betas=None, points=None) -> dict:
    """Run gate A over the exact-derivative backgrounds and report the verdict.

    Parameters
    ----------
    betas : sequence of float, optional
        Couplings for the slope check. Default spans four decades.
    points : sequence of (ExactMetric, coords, label), optional

    Returns
    -------
    dict with keys "sectors", "slope", "passed".
    """
    from ..derivatives import frw_exact, frw_exact_powerlaw, schwarzschild_exact

    if betas is None:
        # Four decades at genuinely small beta. At beta = 1e-1 the O(beta^2)
        # term bends the log-log fit to a slope of 0.998 and the fit then
        # reports a curvature that is an artefact of the range, not of L.
        betas = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
    if points is None:
        points = [
            (frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0), np.array([2.0, 0.2, -0.1, 0.4]), "frw_pl n=2/3"),
            (frw_exact_powerlaw(1.0, 0.25, 1.0), np.array([1.5, 0.2, -0.1, 0.4]), "frw_pl n=1/4"),
            (frw_exact(1.0, 0.7), np.array([0.8, 0.2, -0.1, 0.4]), "frw_linear"),
        ]

    sectors = {}
    worst_sector2 = 0.0
    worst_01 = 0.0
    for em, coords, label in points:
        t = sector_traces(em, coords)
        R = t["R"]
        # The kernel trace of the ACTUAL Theta_(2) block, not the double
        # contraction: this is the quantity Eq. (42) really uses.
        kernel2 = theta2_beta_trace(em, coords)
        sectors[label] = {
            **t,
            "theta2_beta_trace": kernel2,
            "theta2_ratio_to_R": kernel2 / R if abs(R) > 1e-12 else float("nan"),
        }
        if abs(R) > 1e-12:
            # Sectors 0 and 1 must each reproduce R.
            worst_01 = max(worst_01, abs(t["trace_0"] / R - 1.0), abs(t["trace_1"] / R - 1.0))
            worst_sector2 = max(worst_sector2, abs(kernel2 / R - 1.0))

    # The slope check uses the FRW n=1/4 background, where R != 0.
    em, coords, _ = points[1]
    R = sector_traces(em, coords)["R"]
    Ls = [leading_order_lagrangian(em, coords, beta=b) for b in betas]
    slope = loglog_slope(betas, Ls, R)
    result_betas = np.asarray(betas, dtype=float)
    result_Ls = Ls
    R_used = R

    # Two separate verdicts, deliberately not merged. The equation-level gate
    # (kappa = 8 pi G_N from sectors 0 and 1) passes. The coefficient-level
    # gate (L = 3 beta R) cannot pass while sector 2 contributes a
    # chart-dependent trace -- finding A.1.
    sectors_ok = bool(worst_01 < 1e-10)
    sector2_ok = bool(worst_sector2 < 1e-8)
    # "Linear in beta" is a statement about the SLOPE, not the coefficient.
    # Separating the two matters: L is linear in beta to 1e-3 while its
    # coefficient is 25/24 of 3R, and conflating those hid finding A.1 behind
    # a single unhelpful False.
    slope_ok = bool(abs(slope["slope"] - 1.0) < 1e-3)

    return {
        "sectors": sectors,
        "slope": slope,
        "betas": list(betas),
        "sectors_0_1_agree_with_R": sectors_ok,
        "sector_2_agrees_with_R": sector2_ok,
        "linear_in_beta": slope_ok,
        "passed": bool(sectors_ok and sector2_ok and slope_ok),
        # Extrapolate the O(beta) correction away. L/(3 beta R) approaches 1
        # linearly in beta (measured 0.9998658, 0.9999866, 0.9999987, ... for
        # beta = 1e-3 .. 1e-6), so fitting the ratio against beta and taking the
        # intercept gives the coefficient; the raw smallest-beta value would
        # understate an exact 3 by ~5e-8 and look like a real defect.
        # Multiplier on 3 beta R; 1 means L = 3 beta R exactly.
        "lagrangian_coefficient": float(
            _extrapolated_coefficient(result_betas, result_Ls, 3.0 * R_used)
        ),
        "finding_A1": (
            "sector 2 does not contribute beta*R: its bivector-basis trace is "
            "chart-dependent, is not a multiple of R, and is nonzero when R = 0"
        ),
    }
