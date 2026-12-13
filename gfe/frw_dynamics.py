"""Phase 3: flat-FRW dynamics for the Modified Friedmann equation.

WHY THIS MODULE EXISTS
----------------------
Gates A, B and C were all checks on a *single* background. Gate C in particular
evaluated the GQRE Lagrangian on a power-law FRW history, where `Hdot/H^2` is a
constant, so its `omega_k` table only describes power laws. To write down an
equation of motion and integrate it, the Lagrangian is needed on an *arbitrary*
FRW history, i.e. as a function of `(H, Hdot)`.

This module supplies that, and nothing else: the curvature modes on a general
flat FRW, measured from the exact-derivative layer rather than transcribed from
a formula.

WHAT IS MEASURED, AND WHAT IS MERELY TEXTBOOK
--------------------------------------------
The five modes are `R, R^0_0, R^i_i, 2 R_0i^0i, 2 R_ij^ij`. They are *textbook*
functions of `(a, adot, addot)`, so exhibiting them as functions of `(H, Hdot)`
is not by itself evidence of anything. What is worth pinning is:

  * the coefficients `(A_k, B_k)` in `mode_k = A_k H^2 + B_k Hdot`, measured to
    1e-15 against the exact layer, which agree with the closed-form FRW
    relations exactly;
  * the degeneracy-weighted identity `sum_k z_k mode_k = 3 R`, which holds for
    *every* flat FRW history and reduces gate C's identity to a special case;
  * that adding `addddot` and higher does not change the modes, which is what
    makes `(H, Hdot)` a complete set of arguments.

It is NOT claimed here that the *field equations* are second order. They are
not: `D_{mu nu}` differentiates the constraint twice, so `Theta` needs two
derivatives and the metric equations are fourth order in `a(t)`. That is the
higher-derivative structure behind the ghost/tachyonic questions deferred out of
v1, and it is why the dynamics below is presented as an order-reduced
(quasi-static) system rather than as a raw 4th-order integration.

CONVENTIONS
-----------
    ds^2 = -dt^2 + a(t)^2 (dx^2 + dy^2 + dz^2)

so `g = diag(-1, a^2, a^2, a^2)`, `H = adot/a`, `Hdot = addot/a - H^2`.
`R = 6(Hdot + 2 H^2)`.

The degeneracy vector `z = (1, 1, 3, 3, 3)` is the form-sector multiplicity of
`gfe.validate.friedmann`; `sum z_k mode_k = 3R` is the statement that the three
sectors together contribute exactly the Ricci scalar.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "DEGENERACY",
    "frw_from_a",
    "frw_taylor",
    "curvature_modes",
    "mode_basis",
    "mode_identity_check",
    "curvature_u",
    "curvature_lagrangian",
    "lambda_G",
    "lambda_G_curvature",
]

#: Form-sector multiplicity of the topological blocks (0-, 1-, 2-form).
DEGENERACY = np.array([1.0, 1.0, 3.0, 3.0, 3.0])


# ---------------------------------------------------------------------------
# A general flat FRW background
# ---------------------------------------------------------------------------


def frw_from_a(a_expr, t_symbol=None, name: str = "frw_general"):
    """ExactMetric for flat FRW from a *symbolic* scale factor `a(t)`.

    All four derivative orders are obtained by differentiating `a(t)^2`
    symbolically, so `dddmetric` and `ddddmetric` are exact rather than
    finite-differenced. That matters: `gfe.jet.curvature_jet` needs `d^3` and
    `d^4` of the metric to differentiate `Theta` twice, and a finite-difference
    stand-in there produces a right-valued, wrong-derivative jet -- the exact
    failure mode of bugs 1-7 recorded in PLAN.md.

    Parameters
    ----------
    a_expr : sympy expression
        The scale factor, in terms of `t_symbol`. Must be positive.
    t_symbol : sympy.Symbol, optional
        Defaults to the unique free symbol of `a_expr` when there is exactly one.

    Returns
    -------
    gfe.derivatives.ExactMetric

    Notes
    -----
    Only `g_ii = a^2` is nonzero in space, so the only nonzero third and fourth
    partials are `d_t^3 g_ii` and `d_t^4 g_ii`. Those are placed at index
    `(0, 0, 0, i, i)` and `(0, 0, 0, 0, i, i)`, matching the shapes that
    `gfe.derivatives._third_from_table` / `_fourth_from_table` produce.
    """
    import sympy as sp

    from .derivatives import ExactMetric

    if t_symbol is None:
        free = sorted(getattr(a_expr, "free_symbols", set()), key=str)
        if len(free) != 1:
            raise ValueError(
                "pass t_symbol explicitly when a_expr does not have exactly one "
                f"free symbol (found {len(free)})"
            )
        t_symbol = free[0]

    d = 4
    A = sp.simplify(a_expr**2)
    derivs = [sp.diff(A, t_symbol, k) for k in range(5)]
    funcs = [sp.lambdify(t_symbol, expr, "numpy") for expr in derivs]

    def _at(coords, order):
        return float(funcs[order](float(coords[0])))

    def metric(coords):
        v = _at(coords, 0)
        return np.diag([-1.0, v, v, v])

    def dmetric(coords):
        v = _at(coords, 1)
        out = np.zeros((d, d, d))
        for i in (1, 2, 3):
            out[0, i, i] = v
        return out

    def ddmetric(coords):
        v = _at(coords, 2)
        out = np.zeros((d, d, d, d))
        for i in (1, 2, 3):
            out[0, 0, i, i] = v
        return out

    def dddmetric(coords):
        v = _at(coords, 3)
        out = np.zeros((d, d, d, d, d))
        for i in (1, 2, 3):
            out[0, 0, 0, i, i] = v
        return out

    def ddddmetric(coords):
        v = _at(coords, 4)
        out = np.zeros((d, d, d, d, d, d))
        for i in (1, 2, 3):
            out[0, 0, 0, 0, i, i] = v
        return out

    return ExactMetric(
        metric,
        dmetric,
        ddmetric,
        name=name,
        dddmetric=dddmetric,
        ddddmetric=ddddmetric,
    )


def frw_taylor(c0: float = 1.0, c1: float = 0.0, c2: float = 0.0,
               c3: float = 0.0, c4: float = 0.0):
    """`a(t) = c0 + c1 t + c2 t^2 + c3 t^3 + c4 t^4` as an ExactMetric.

    The coefficients are plain Taylor coefficients, NOT derivatives: at `t = 0`,

        a   = c0,      H   = c1/c0,
        a'  = c1,      Hdot = 2 c2/c0 - H^2.

    Getting this wrong is easy -- using `Hdot = c2/c0 - H^2` fits the modes to a
    perfectly flat residual and still reports the wrong `(A_k, B_k)`, because the
    misscaled `Hdot` column is absorbed into the fitted coefficients. The
    `mode_basis` self-check compares against the closed-form FRW relations for
    exactly this reason.
    """
    import sympy as sp

    t = sp.Symbol("t", real=True)
    expr = sum(sp.Float(c) * t**k for k, c in enumerate([c0, c1, c2, c3, c4]))
    return frw_from_a(expr, t, name=f"frw_taylor({c0},{c1},{c2},{c3},{c4})")


# ---------------------------------------------------------------------------
# The five curvature modes
# ---------------------------------------------------------------------------


def curvature_modes(em, coords) -> np.ndarray:
    """`(R, R^0_0, R^i_i, 2 R_0i^0i, 2 R_ij^ij)` from exact derivatives.

    Index placement is not optional. `riemann_exact` returns `R^p_{smn}` with
    the FIRST index raised, so `R_0i^0i` is

        g^00 g^ii g_{0p} R^p{}_{i0i}

    and not `Riem[0,i,0,i]`. The naive slot gives a wrong value for `i != 0`
    because it leaves the middle index lowered; this is the same class of error
    as the withdrawn "Finding A.1" and it is why the mixed component is written
    out explicitly here.
    """
    from .derivatives import ricci_exact, ricci_scalar_exact, riemann_exact

    g = em.metric(coords)
    g_inv = np.linalg.inv(g)
    R = ricci_scalar_exact(em, coords)
    ric = ricci_exact(em, coords)
    riem = riemann_exact(em, coords)

    r0i0i = g_inv[0, 0] * g_inv[1, 1] * sum(
        g[0, p] * riem[p, 1, 0, 1] for p in range(4)
    )
    rijij = g_inv[1, 1] * g_inv[2, 2] * sum(
        g[1, p] * riem[p, 2, 1, 2] for p in range(4)
    )
    modes = np.array(
        [R, g_inv[0, 0] * ric[0, 0], g_inv[1, 1] * ric[1, 1], r0i0i, rijij],
        dtype=float,
    )
    modes[3] *= 2.0
    modes[4] *= 2.0
    return modes


# ---------------------------------------------------------------------------
# The (H^2, Hdot) basis, measured
# ---------------------------------------------------------------------------

#: Closed forms these coefficients must reproduce. Used only as a cross-check
#: on the *fit* -- `mode_basis` measures the numbers, it does not read this.
A_CLOSED = np.array([12.0, 3.0, 3.0, 2.0, 2.0])
B_CLOSED = np.array([6.0, 3.0, 1.0, 2.0, 0.0])

#: Sample points as (c1, c2) in `a = 1 + c1 t + c2 t^2` at t = 0, so
#: `H = c1` and `Hdot = 2 c2 - c1^2`. Chosen to span signs and a wide range.
_SAMPLES = ((0.5, 0.150), (0.8, 0.050), (0.2, 0.250),
            (-0.3, 0.200), (0.6, -0.100))


def mode_basis() -> dict:
    """Measure `(A_k, B_k)` in `mode_k = A_k H^2 + B_k Hdot`.

    Returns a dict with the measured ``A``, ``B``, the residuals of the fit, and
    the sum identities `sum z_k A_k = 36`, `sum z_k B_k = 18` (which is exactly
    `sum z_k mode_k = 3 R`, since `3R = 36 H^2 + 18 Hdot`).

    The fit is a plain least-squares solve with five samples and two unknowns per
    mode, so it is strongly overdetermined; residuals at the 1e-15 level are the
    only acceptable outcome. If they are not, the mode extraction or the `Hdot`
    bookkeeping is wrong -- not the fit.
    """
    coords = np.array([0.0, 0.5, 0.5, 0.5])
    design = []
    values = []
    for c1, c2 in _SAMPLES:
        em = frw_taylor(1.0, c1, c2)
        H = c1
        H_dot = 2.0 * c2 - H * H
        design.append([H * H, H_dot])
        values.append(curvature_modes(em, coords))
    design = np.array(design)
    values = np.array(values)

    A = np.zeros(5)
    B = np.zeros(5)
    resid = np.zeros(5)
    for k in range(5):
        (A[k], B[k]), *_ = np.linalg.lstsq(design, values[:, k], rcond=None)
        resid[k] = float(np.max(np.abs(design @ np.array([A[k], B[k]]) - values[:, k])))

    return {
        "A": A,
        "B": B,
        "residuals": resid,
        "sum_zA": float(DEGENERACY @ A),
        "sum_zB": float(DEGENERACY @ B),
        "closed_form_match": bool(
            np.allclose(A, A_CLOSED, atol=1e-12) and np.allclose(B, B_CLOSED, atol=1e-12)
        ),
    }


def mode_identity_check(n_random: int = 6) -> dict:
    """`sum_k z_k mode_k = 3 R` and independence of `addddot` and beyond.

    Two separate claims, both worth pinning:

    1. The degeneracy-weighted sum reproduces `3R` on arbitrary histories, so
       gate C's power-law identity is a special case rather than a coincidence
       of constant `Hdot/H^2`.
    2. Adding a third and fourth Taylor coefficient at fixed `(a, adot, addot)`
       does not move the modes, so `(H, Hdot)` genuinely exhausts the arguments.
       For the Ricci tensor this is textbook (it needs only two derivatives of
       `g`); the point of checking is to pin that the *extraction* is not
       accidentally reading a higher derivative, not to claim new physics.
    """
    coords = np.array([0.0, 0.5, 0.5, 0.5])
    rng = np.random.default_rng(20240)

    worst_identity = 0.0
    basis_drift = 0.0
    for _ in range(n_random):
        c1 = float(rng.uniform(-1.0, 1.0))
        c2 = float(rng.uniform(-0.5, 0.5))
        m = curvature_modes(frw_taylor(1.0, c1, c2), coords)
        worst_identity = max(worst_identity, abs(float(DEGENERACY @ m) - 3.0 * m[0]))

        c3 = float(rng.uniform(-5.0, 5.0))
        c4 = float(rng.uniform(-5.0, 5.0))
        m_hi = curvature_modes(frw_taylor(1.0, c1, c2, c3, c4), coords)
        basis_drift = max(basis_drift, float(np.max(np.abs(m_hi - m))))

    return {
        "worst_identity_error": worst_identity,
        "worst_higher_derivative_drift": basis_drift,
        "passes": worst_identity < 1e-9 and basis_drift < 1e-9,
    }


# ---------------------------------------------------------------------------
# The Lagrangian and Lambda_G
# ---------------------------------------------------------------------------


def curvature_u(H: float, H_dot: float, beta: float, basis: dict | None = None) -> np.ndarray:
    """`u_k = beta (A_k H^2 + B_k Hdot)` -- the curvature-only perturbation.

    Curvature sector only. The matter contribution is a shift by
    `beta * 48 pi G * M_k` and lives in `gfe.validate.friedmann.eigenvalues`;
    keeping it out of here is deliberate, because mixing the two is how the
    `where_omega` / `curvature_omega` distinction got lost once already.
    """
    if basis is None:
        basis = {"A": A_CLOSED, "B": B_CLOSED}
    return beta * (basis["A"] * H * H + basis["B"] * H_dot)


def curvature_lagrangian(u) -> float:
    """`L = -sum_k z_k ln(1 - u_k)`.

    Raises rather than returning a complex or NaN when some `1 - u_k <= 0`: at
    that point the constraint matrix `Theta` has stopped being positive and the
    logarithm is undefined, which is a physical domain boundary and not
    something to be smoothed over.
    """
    u = np.asarray(u, dtype=float)
    if np.any(1.0 - u <= 0.0):
        raise ValueError(
            "1 - u_k must be positive; the constraint matrix is no longer positive "
            f"definite (u = {u}). Lower H, or lower |Hdot|."
        )
    return float(-np.sum(DEGENERACY * np.log1p(-u)))


def lambda_G_curvature(H: float, H_dot: float, beta: float,
                       basis: dict | None = None) -> float:
    """`Lambda_G = (1/2 beta) sum_k z_k [G_k - 1 - ln G_k]`, `G_k = 1/(1-u_k)`.

    [P1] Eq. (64). `Lambda_G >= 0`, with equality iff `G_k = 1` for every `k`,
    i.e. iff `u = 0`, i.e. iff `R = 0` and `Hdot = 0` -- the same statement
    gate A verified in the `L -> 3 beta R` limit.
    """
    from .forms import kl_divergence_terms

    u = np.asarray(curvature_u(H, H_dot, beta, basis), dtype=float)
    if np.any(1.0 - u <= 0.0):
        raise ValueError(f"1 - u_k must be positive for Lambda_G to exist (u = {u})")
    G = 1.0 / (1.0 - u)
    return float(np.sum(DEGENERACY * kl_divergence_terms(G, " (FRW)"))) / (2.0 * beta)


def lambda_G(H: float, H_dot: float, beta: float) -> float:
    """Alias for :func:`lambda_G_curvature`; the matter sector rides in `u`."""
    return lambda_G_curvature(H, H_dot, beta)


# ---------------------------------------------------------------------------
# The Hamiltonian constraint -> the Modified Friedmann equation
# ---------------------------------------------------------------------------


def friedmann_constraint(H: float, H_dot: float, beta: float,
                         basis: dict | None = None) -> float:
    """`C = L - H dL/dH - Hdot dL/dHdot`, the lapse variation of the action.

    DERIVATION
    ----------
    Restore the lapse in the flat-FRW line element,

        ds^2 = -N(t)^2 dt^2 + a(t)^2 dx^2,

    so `sqrt|-g| = N a^3` and

        H = adot/(N a),      Hdot = addot/(N a) - adot^2/(N a^2).

    The reduced action is `S = (1/l_P^4) Int dt N a^3 L(H, Hdot)`. Time
    reparametrisation invariance makes `N` non-dynamical, so its variation is a
    CONSTRAINT rather than an equation of motion:

        d/dN [N a^3 L] = a^3 L + a^3 N [ L_H dH/dN + L_Hdot dHdot/dN ] = 0.

    With `dH/dN = -H/N` and `dHdot/dN = -Hdot/N` this collapses to

        L - H L_H - Hdot L_Hdot = 0.

    This is the FRW analogue of the (00) Einstein equation. Varying `a` instead
    gives the (4th-order) Raychaudhuri-type equation; the two are not
    independent.

    VALIDITY -- read this before using it with matter. The derivation is valid
    when everything inside `L` is a function of `H`, `Hdot` and fully dynamical
    fields. It is NOT valid for a *fluid* treated by rescaling
    `rho ~ (N a^3)^-(1+w)`: that ansatz makes the dust (`w = 0`) action
    `N`-independent, so dust contributes exactly nothing, and it double-counts
    for `w > 0`. Verified in plain GR, where the same method applied to
    `3 beta R - rho` fails to vanish on the exact GR solution
    (`dF/dN = -5.968e-02` where GR demands `0`, at `H = 0.5`, `w = 0`).
    So a matter-sector Friedmann equation must come from the full field-equation
    residual, not from this constraint. See docs/validation.md sec.E.
    The vacuum (`rho = 0`) case is unaffected and is a valid result.

    GR LIMIT
    --------
    With `L = 3 beta R = 18 beta (Hdot + 2 H^2)`, so `L_H = 72 beta H` and
    `L_Hdot = 18 beta`:

        C = 18bHdot + 36bH^2 - H(72bH) - Hdot(18b) = -36 beta H^2.

    Setting `C = 0` then forces `H = 0`, i.e. the vacuum flat-FRW solution is
    Minkowski -- correct, and a sharp check on the sign and the factor of 2 that
    is easy to lose (`L_H = 72 beta H`, not `36 beta H`; the Euler identity
    fails by exactly `-36 beta H^2` if the factor is dropped).
    """
    if basis is None:
        basis = {"A": A_CLOSED, "B": B_CLOSED}
    u = beta * (basis["A"] * H * H + basis["B"] * H_dot)
    if np.any(u >= 1.0):
        raise ValueError(
            f"constraint is outside the domain of L: some u_k >= 1 (u = {u})"
        )
    one_minus = 1.0 - u
    L = float(-np.sum(DEGENERACY * np.log1p(-u)))
    L_H = float(np.sum(DEGENERACY * beta * 2.0 * basis["A"] * H / one_minus))
    L_Hdot = float(np.sum(DEGENERACY * beta * basis["B"] / one_minus))
    return L - H * L_H - H_dot * L_Hdot


def constraint_domain(H: float, beta: float, basis: dict | None = None) -> tuple:
    """Range of `Hdot` for which every `u_k < 1`, so `L` is defined.

    `u_k = beta (A_k H^2 + B_k Hdot)` must stay below 1 for the logarithm. The
    binding mode is the one with the largest `A_k H^2 + B_k Hdot`; since all
    `B_k >= 0` and `A_k > 0`, the upper limit is set by `k = 0`
    (`A = 12, B = 6`), and there is no lower limit.
    """
    if basis is None:
        basis = {"A": A_CLOSED, "B": B_CLOSED}
    # Modes with B_k == 0 (such as k = 4, A_4 = 2) impose a direct admissibility
    # bound beta * A_k * H^2 < 1 independent of Hdot. If any such mode violates
    # u_k < 1, no Hdot lies in the domain.
    for k in range(len(basis["B"])):
        if basis["B"][k] == 0.0 and beta * basis["A"][k] * H * H >= 1.0:
            raise ValueError(
                f"mode k={k} has B_k = 0 and u_k = {beta * basis['A'][k] * H * H:.6g} >= 1; "
                "no H_dot is admissible at this H"
            )
    bounds = [(1.0 / beta - basis["A"][k] * H * H) / basis["B"][k]
              for k in range(len(basis["B"])) if basis["B"][k] > 0.0]
    if not bounds:
        raise ValueError("no mode depends on H_dot; the domain is unbounded")
    return (-np.inf, float(np.min(bounds)))


def _scan_interval(H: float, hi: float) -> tuple[float, float]:
    """Return `(lower, upper)` strictly inside `(-inf, hi)` even when `hi <= 0`.

    Previously `upper = hi * (1 - 1e-12)` pushed `upper` ABOVE `hi` whenever
    `hi < 0` (which occurs in the valid window `1/(12 beta) < H^2 < 1/(2 beta)`),
    and `linspace(-abs(upper), upper, ...)` collapsed to a zero-width invalid grid.
    """
    margin = 1e-12 * max(1.0, abs(hi))
    upper = hi - margin
    if upper > 0.0:
        lower = -upper
    else:
        span = max(2.0 * abs(upper), 10.0 * H * H + 1.0)
        lower = upper - span
    return lower, upper


def solve_hdot(H: float, beta: float, basis: dict | None = None) -> float:
    """Largest `Hdot` solving `C = 0` at this `H`, or NaN if there is none.

    Returns `nan` rather than raising when no root exists inside the domain,
    because "no root" is itself the physically meaningful answer here: it means
    the theory admits no flat-FRW history at that `H` in this sector.
    """
    if H == 0.0:
        # C(0, Hdot) = L - Hdot L_Hdot, which vanishes at Hdot = 0.
        return 0.0
    try:
        lo, hi = constraint_domain(H, beta, basis)
    except ValueError:
        return float("nan")
    lower, upper = _scan_interval(H, hi)
    # The root, when one exists, sits where C crosses zero. C is smooth and
    # monotone in Hdot over the domain, so bisect on a bracketed scan.
    grid = np.linspace(lower, upper, 4001)
    vals = []
    for hd in grid:
        try:
            vals.append(friedmann_constraint(H, hd, beta, basis))
        except ValueError:
            vals.append(np.nan)
    vals = np.array(vals)
    finite = np.isfinite(vals)
    if not finite.any():
        return float("nan")
    idx = np.where(np.diff(np.sign(vals[finite])) != 0)[0]
    if len(idx) == 0:
        return float("nan")
    a = grid[finite][idx[-1]]
    b = grid[finite][idx[-1] + 1]
    for _ in range(200):
        mid = 0.5 * (a + b)
        if mid == a or mid == b:
            break
        if friedmann_constraint(H, a, beta, basis) * \
                friedmann_constraint(H, mid, beta, basis) <= 0.0:
            b = mid
        else:
            a = mid
    return 0.5 * (a + b)


def vacuum_constraint_ceiling(H: float, beta: float,
                              basis: dict | None = None) -> tuple:
    """`(max_Hdot C, argmax)` on the domain -- the no-vacuum-solution diagnostic.

    For `H > 0` this returns a strictly negative maximum, which is why
    `solve_hdot` returns nan: the vacuum constraint cannot be satisfied.

    Physical reading: `Lambda_G` enters with the sign that would mimic a
    cosmological constant, but on flat FRW `Lambda_G = O(beta H^4)` while the
    constraint's leading term is `-36 beta H^2`. A quartic cannot balance a
    quadratic, so there is no self-accelerating vacuum. Acceleration in this
    theory therefore has to come from the matter sector, or from the full
    field equations, not from the pure-curvature vacuum.
    """
    lo, hi = constraint_domain(H, beta, basis)
    lower, upper = _scan_interval(H, hi)
    # Coarse scan, then three rounds of local refinement. A single global grid
    # cannot resolve the maximum: the range scales as 1/beta while the peak sits
    # at O(-3.52 H^2), so the grid spacing near the peak is O(1e-2) and the
    # reported argmax would just be the nearest grid point.
    grid = np.linspace(lower, upper, 20001)

    def _eval(hd):
        try:
            return friedmann_constraint(H, hd, beta, basis)
        except ValueError:
            return -np.inf

    vals = [_eval(hd) for hd in grid]
    i = int(np.argmax(vals))
    best = (vals[i], float(grid[i]))
    step = float(grid[1] - grid[0]) if len(grid) > 1 else 1.0
    for _ in range(3):
        local = np.linspace(best[1] - 2.0 * step, best[1] + 2.0 * step, 401)
        for hd in local:
            v = _eval(hd)
            if v > best[0]:
                best = (v, float(hd))
        step /= 100.0
    return best


def effective_fluid(H: float, H_dot: float, G: float = 1.0) -> dict:
    """The GR-matching "deviation fluid" `(rho, p, w)`.

    `rho = 3H^2/(8 pi G)` and `p = -(2 Hdot + 3 H^2)/(8 pi G)` are the total
    density and pressure that a GR observer would infer from this expansion
    history. In vacuum these *are* the deviation, because GR would demand `0`.

    Not to be confused with `rho_Lambda = Lambda_G/kappa`, which is only the
    `g_{mu nu} Lambda_G` term and is exactly `w = -1` by construction. The
    interesting object is this one: it also contains the `R_G != R` and
    `D_{mu nu}` deviations.
    """
    rho = 3.0 * H * H / (8.0 * np.pi * G)
    p = -(2.0 * H_dot + 3.0 * H * H) / (8.0 * np.pi * G)
    w = float(p / rho) if rho != 0.0 else float("nan")
    return {"rho": rho, "p": p, "w": w}
