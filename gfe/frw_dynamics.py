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
    "frw_from_hubble",
    "frw_taylor",
    "curvature_modes",
    "mode_basis",
    "mode_identity_check",
    "curvature_u",
    "curvature_lagrangian",
    "lambda_G",
    "lambda_G_curvature",
    "friedmann_constraint",
    "constraint_domain",
    "solve_hdot",
    "vacuum_constraint_ceiling",
    "effective_fluid",
    "lambda_G_fluid",
    "gr_frw_scalar_jet",
    "frw_field_equations",
    "solve_hdot_from_ij",
    "solve_frw_on_shell",
]

#: Form-sector multiplicity of the topological blocks (0-, 1-, 2-form).
DEGENERACY = np.array([1.0, 1.0, 3.0, 3.0, 3.0])


# ---------------------------------------------------------------------------
# A general flat FRW background (with exact Christoffel jets)
# ---------------------------------------------------------------------------

_ZERO_GAMMA = np.zeros((4, 4, 4), dtype=float)
_ZERO_GAMMA.setflags(write=False)
_GAMMA_KEYS = (
    ((),),
    tuple((a,) for a in range(4)),
    tuple((a, b) for a in range(4) for b in range(4)),
    tuple((a, b, c) for a in range(4) for b in range(4) for c in range(4)),
)


def _frw_gamma_slice(half_A_next: float, H_order: float) -> np.ndarray:
    """Single `(4, 4, 4)` time-derivative slice of flat-FRW Christoffel symbols.

    For `g = diag(-1, A, A, A)` with `A = a(t)^2`, the only nonzero Christoffel
    components are `Gamma^0_{ii} = (1/2) d_t A = a adot` and
    `Gamma^i_{0i} = Gamma^i_{i0} = H = adot/a`, and they depend only on `t`.
    Differentiating `k` times in `t` therefore replaces `(1/2) A'` by
    `(1/2) A^{(k+1)}` and `H` by `H^{(k)}`.
    """
    arr = np.zeros((4, 4, 4), dtype=float)
    for i in (1, 2, 3):
        arr[0, i, i] = half_A_next
        arr[i, 0, i] = H_order
        arr[i, i, 0] = H_order
    return arr


def _hubble_derivs_from_a_sq(A: float, A1: float, A2: float, A3: float, A4: float) -> tuple[float, float, float, float]:
    """Invert `A^{(k)} = d_t^k (a^2)` to exact `(H, Hdot, Hddot, Hdddot)`."""
    if A <= 0.0:
        raise ValueError(f"FRW scale factor squared a(t)^2 must be positive, got {A}")
    inv_2A = 0.5 / A
    H = A1 * inv_2A
    H1 = A2 * inv_2A - 2.0 * H * H
    H2 = A3 * inv_2A - 6.0 * H * H1 - 4.0 * H**3
    H3 = (
        A4 * inv_2A
        - 8.0 * H * H2
        - 6.0 * H1 * H1
        - 24.0 * H * H * H1
        - 8.0 * H**4
    )
    return H, H1, H2, H3


def _attach_frw_gamma_tables(em, state_fn):
    """Attach exact order 0..3 flat-FRW Christoffel tables to `em`.

    `state_fn(t)` returns `((A, A1, A2, A3, A4), (H, H1, H2, H3))`.
    Because flat FRW depends only on `t = x^0`, every spatial partial vanishes
    identically and only key `(0,)*order` is nonzero.
    """
    def make_table(order: int):
        keys = _GAMMA_KEYS[order]
        time_key = (0,) * order

        def table(coords):
            As, Hs = state_fn(float(coords[0]))
            val = _frw_gamma_slice(0.5 * As[order + 1], Hs[order])
            if order == 0:
                return {(): val}
            out = {k: _ZERO_GAMMA for k in keys}
            out[time_key] = val
            return out

        return table

    em.gamma_tables = {k: make_table(k) for k in (0, 1, 2, 3)}
    return em


def _build_frw_exact_metric(state_fn, name: str):
    """Construct an `ExactMetric` with exact orders 0..4 and Christoffel tables."""
    from .derivatives import ExactMetric

    d = 4

    def metric(coords):
        As, _ = state_fn(float(coords[0]))
        v = As[0]
        return np.diag([-1.0, v, v, v])

    def dmetric(coords):
        As, _ = state_fn(float(coords[0]))
        out = np.zeros((d, d, d))
        v = As[1]
        for i in (1, 2, 3):
            out[0, i, i] = v
        return out

    def ddmetric(coords):
        As, _ = state_fn(float(coords[0]))
        out = np.zeros((d, d, d, d))
        v = As[2]
        for i in (1, 2, 3):
            out[0, 0, i, i] = v
        return out

    def dddmetric(coords):
        As, _ = state_fn(float(coords[0]))
        out = np.zeros((d, d, d, d, d))
        v = As[3]
        for i in (1, 2, 3):
            out[0, 0, 0, i, i] = v
        return out

    def ddddmetric(coords):
        As, _ = state_fn(float(coords[0]))
        out = np.zeros((d, d, d, d, d, d))
        v = As[4]
        for i in (1, 2, 3):
            out[0, 0, 0, 0, i, i] = v
        return out

    em = ExactMetric(
        metric,
        dmetric,
        ddmetric,
        name=name,
        dddmetric=dddmetric,
        ddddmetric=ddddmetric,
    )
    return _attach_frw_gamma_tables(em, state_fn)


def frw_from_a(a_expr, t_symbol=None, name: str = "frw_general"):
    """ExactMetric for flat FRW from a *symbolic* scale factor `a(t)`.

    All four metric derivative orders AND all four Christoffel derivative orders
    (0..3) are computed exactly from `a(t)^2`, so `gfe.jet.curvature_jet`,
    `theta_jets`, and `second_derivs_from_theta_jets` work directly on arbitrary
    flat-FRW histories without per-background codegen.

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

    if t_symbol is None:
        free = sorted(getattr(a_expr, "free_symbols", set()), key=str)
        if len(free) != 1:
            raise ValueError(
                "pass t_symbol explicitly when a_expr does not have exactly one "
                f"free symbol (found {len(free)})"
            )
        t_symbol = free[0]

    A = sp.simplify(a_expr**2)
    derivs = [sp.diff(A, t_symbol, k) for k in range(5)]
    funcs = [sp.lambdify(t_symbol, expr, "numpy") for expr in derivs]

    def state_fn(t: float):
        As = tuple(float(fn(t)) for fn in funcs)
        Hs = _hubble_derivs_from_a_sq(*As)
        return As, Hs

    return _build_frw_exact_metric(state_fn, name=name)


def frw_from_hubble(
    H: float,
    H_dot: float = 0.0,
    H_ddot: float = 0.0,
    H_dddot: float = 0.0,
    *,
    a: float = 1.0,
    t0: float = 0.0,
    name: str = "frw_hubble",
):
    """Pure-numpy `ExactMetric` for flat FRW with prescribed Hubble jet at `t0`.

    Constructs the exact smooth expansion history

        ln a(t) = ln a0 + H dt + (1/2) H_dot dt^2
                  + (1/6) H_ddot dt^3 + (1/24) H_dddot dt^4,   dt = t - t0,

    whose Hubble parameter is the cubic polynomial
    `H(t) = H + H_dot dt + (1/2) H_ddot dt^2 + (1/6) H_dddot dt^3`.

    Because `a(t)` is smooth and exact at *every* `t` (not merely frozen at `t0`),
    both exact jet evaluation at `t0` and finite-difference checks (such as
    `nabla^mu LHS_{mu nu} = 0` via `t0 +/- h`) are exact. For
    `H_dot = H_ddot = H_dddot = 0`, this reduces to exact de Sitter
    `a(t) = a0 exp(H (t - t0))`.
    """
    a0 = float(a)
    if a0 <= 0.0:
        raise ValueError(f"scale factor a must be positive, got {a}")
    ln_a0 = float(np.log(a0))
    H0 = float(H)
    H1 = float(H_dot)
    H2 = float(H_ddot)
    H3 = float(H_dddot)
    t_ref = float(t0)

    def state_fn(t: float):
        dt = t - t_ref
        ln_a = ln_a0 + dt * (H0 + dt * (0.5 * H1 + dt * (H2 / 6.0 + dt * H3 / 24.0)))
        a_val = float(np.exp(ln_a))
        Ht = H0 + dt * (H1 + dt * (0.5 * H2 + dt * H3 / 6.0))
        H1t = H1 + dt * (H2 + 0.5 * dt * H3)
        H2t = H2 + dt * H3
        H3t = H3
        A = a_val * a_val
        A1 = 2.0 * Ht * A
        A2 = 2.0 * (H1t + 2.0 * Ht * Ht) * A
        A3 = 2.0 * (H2t + 6.0 * Ht * H1t + 4.0 * Ht**3) * A
        A4 = 2.0 * (
            H3t
            + 8.0 * Ht * H2t
            + 6.0 * H1t * H1t
            + 24.0 * Ht * Ht * H1t
            + 8.0 * Ht**4
        ) * A
        return (A, A1, A2, A3, A4), (Ht, H1t, H2t, H3t)

    return _build_frw_exact_metric(state_fn, name=name)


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
    """The GR-matching total effective fluid `(rho, p, w)`.

    `rho = 3H^2/(8 pi G)` and `p = -(2 Hdot + 3 H^2)/(8 pi G)` are the total
    density and pressure that a GR observer would infer from this expansion
    history. In vacuum these *are* the deviation, because GR would demand `0`.

    Distinct from :func:`lambda_G_fluid`, which isolates the entropic
    `rho_Lambda = Lambda_G/kappa` term via continuity `-rho_Lambda_dot = 3 H
    (rho_Lambda + p_Lambda)`. `effective_fluid` captures the full expansion
    history including matter, `R_G != 3 R`, `D_{mu nu}`, and `Lambda_G`.
    """
    rho = 3.0 * H * H / (8.0 * np.pi * G)
    p = -(2.0 * H_dot + 3.0 * H * H) / (8.0 * np.pi * G)
    w = float(p / rho) if rho != 0.0 else float("nan")
    return {"rho": rho, "p": p, "w": w}


# ---------------------------------------------------------------------------
# Phase 3 Rung 3: full Eq. (66)-(68) FRW system with canonical scalar matter
# ---------------------------------------------------------------------------


def lambda_G_fluid(
    H: float,
    lam_G: float,
    lam_G_dot: float,
    G: float = 1.0,
    kappa: float | None = None,
) -> dict:
    """Entropic cosmological-constant fluid `(rho_lambda, p_lambda, w_lambda)`.

    Defined by `rho_Lambda = Lambda_G / kappa` and the FRW continuity relation

        -rho_Lambda_dot = 3 H (rho_Lambda + p_Lambda)

    which gives

        p_Lambda = -rho_Lambda - rho_Lambda_dot / (3 H),
        w_Lambda = -1 - Lambda_G_dot / (3 H Lambda_G).

    Notice that `w_Lambda` is independent of `kappa`:
    * On de Sitter (`Lambda_G_dot = 0`, `Lambda_G > 0`): `w_Lambda = -1` exactly.
    * On small-`beta` vacuum power-law FRW `a = t^n` (`Lambda_G ~ beta H^4`):
      `w_Lambda -> -1 - 4 Hdot / (3 H^2) = -1 + 4/(3n) = 1 + 2 w_eff`.

    Parameters
    ----------
    H : Hubble rate.
    lam_G : `Lambda_G` at the evaluation point.
    lam_G_dot : exact time derivative `d(Lambda_G)/dt`.
    G : Newton's constant (used only when `kappa` is None, giving `kappa = 24 pi G`).
    kappa : coupling in `LHS_{mu nu} = kappa T_{mu nu}` (default `24 pi G`).
    """
    if kappa is None:
        kappa = 24.0 * np.pi * float(G)
    kappa = float(kappa)
    lam_G = float(lam_G)
    lam_G_dot = float(lam_G_dot)
    H = float(H)

    rho_lam = lam_G / kappa
    rho_lam_dot = lam_G_dot / kappa
    if H == 0.0:
        p_lam = float("nan")
        w_lam = float("nan")
    else:
        p_lam = -rho_lam - rho_lam_dot / (3.0 * H)
        w_lam = float(p_lam / rho_lam) if rho_lam != 0.0 else float("nan")

    return {
        "rho_lambda": rho_lam,
        "rho_lambda_dot": rho_lam_dot,
        "p_lambda": p_lam,
        "w_lambda": w_lam,
        "lambda_G": lam_G,
        "lambda_G_dot": lam_G_dot,
        "kappa": kappa,
    }


def gr_frw_scalar_jet(
    phi: float,
    phi_dot: float,
    m_sq: float = 0.0,
    G_N: float = 1.0,
    H: float | None = None,
) -> dict:
    """Exact GR on-shell jet `(H, H_dot, H_ddot, H_dddot, phi_ddot, phi_dddot)`.

    For a minimally coupled canonical real scalar with `V(phi) = (1/2) m^2 phi^2`:

        3 H^2 = 8 pi G (phi_dot^2 / 2 + V),          (00) constraint
        2 H_dot + 3 H^2 = -8 pi G (phi_dot^2 / 2 - V), (ij) equation
        phi_ddot + 3 H phi_dot + V'(phi) = 0.        Klein-Gordon

    When `H` is omitted it is determined from the `(00)` constraint (positive
    expanding branch). When `H` is supplied explicitly, `H_dot` and its higher
    derivatives are computed from the `(ij)` and Klein-Gordon equations (which
    agree identically with the `(00)`-derived expressions whenever `(00)` holds).
    """
    phi = float(phi)
    phi_dot = float(phi_dot)
    m_sq = float(m_sq)
    G_N = float(G_N)

    V = 0.5 * m_sq * phi * phi
    Vp = m_sq * phi
    Vpp = m_sq
    rho = 0.5 * phi_dot * phi_dot + V
    p = 0.5 * phi_dot * phi_dot - V

    if H is None:
        if rho < 0.0:
            raise ValueError(f"scalar energy density must be non-negative, got {rho}")
        H_val = float(np.sqrt(8.0 * np.pi * G_N * rho / 3.0))
    else:
        H_val = float(H)

    # (ij) equation: 2 H_dot + 3 H^2 = -8 pi G p
    H_dot = -1.5 * H_val * H_val - 4.0 * np.pi * G_N * p
    phi_ddot = -3.0 * H_val * phi_dot - Vp
    # d/dt of (ij): 2 H_ddot + 6 H H_dot = -8 pi G (phi_dot phi_ddot - V' phi_dot)
    H_ddot = -3.0 * H_val * H_dot - 4.0 * np.pi * G_N * phi_dot * (phi_ddot - Vp)
    phi_dddot = -3.0 * H_dot * phi_dot - 3.0 * H_val * phi_ddot - Vpp * phi_dot
    H_dddot = -3.0 * (H_dot * H_dot + H_val * H_ddot) - 4.0 * np.pi * G_N * (
        phi_ddot * (phi_ddot - Vp) + phi_dot * (phi_dddot - Vpp * phi_dot)
    )
    eff = effective_fluid(H_val, H_dot, G_N)
    return {
        "H": H_val,
        "H_dot": H_dot,
        "H_ddot": H_ddot,
        "H_dddot": H_dddot,
        "phi": phi,
        "phi_dot": phi_dot,
        "phi_ddot": phi_ddot,
        "phi_dddot": phi_dddot,
        "rho_matter": rho,
        "p_matter": p,
        "w_eff": eff["w"],
    }


def frw_field_equations(
    H: float,
    H_dot: float,
    H_ddot: float = 0.0,
    H_dddot: float = 0.0,
    *,
    phi: float = 0.0,
    phi_dot: float = 0.0,
    phi_ddot: float = 0.0,
    phi_dddot: float = 0.0,
    beta: float = 1e-2,
    m_sq: float = 0.0,
    G_N: float = 1.0,
    a: float = 1.0,
) -> dict:
    """Evaluate the full exact Eq. (66)-(68) GfE system on flat FRW with a scalar.

    Uses the exact order-2 jet pipeline (`frw_from_hubble` -> `curvature_jet` ->
    `canonical_scalar_matter_jets` -> `theta_jets` -> `gfield_jets_from_theta` ->
    `second_derivs_from_theta_jets` -> `D_tensor_terms` -> `einstein_residual`
    with `dressed_scalar_stress_energy` and `kappa = alpha/(2 beta) = 24 pi G_N`).

    Returns both the `(00)` constraint `E_00`, the isotropic spatial `(ij)`
    component `E_ii = a^{-2} E_{11}` (`= E^1_1 = E^2_2 = E^3_3`), the exact
    dressed Klein-Gordon residual `eom_phi = nabla_mu J^mu - G_(0) V'(phi)`,
    exact `Lambda_G` and `d(Lambda_G)/dt`, and the effective fluids `w_eff` and
    `w_lambda`.

    Key structural identities (tested in tests/test_frw_dynamics.py):
    * `E_00` is strictly independent of `H_dddot` and `phi_dddot` (lapse variation
      is 3rd order in `a`, 2nd order in `phi`).
    * `E_ii` depends on `(H, H_dot, H_ddot, H_dddot, phi, phi_dot, phi_ddot, phi_dddot)`.
    * Off-shell, for ANY smooth `(H(t), phi(t))`, the exact FRW Noether/Bianchi
      identity holds:

          d(E_00)/dt + 3 H (E_00 + E_ii) = kappa * eom_phi * phi_dot.
    """
    from .derivatives import ricci_exact, ricci_scalar_exact, riemann_exact
    from .forms import lambda_G_from_blocks, lambda_G_grad_from_jets
    from .jet import curvature_jet, gfield_jets_from_theta, theta_jets
    from .matter import canonical_scalar_matter_jets, dressed_scalar_stress_energy
    from .variations import (
        D_tensor_terms,
        einstein_residual,
        second_derivs_from_theta_jets,
    )

    beta = float(beta)
    if beta <= 0.0:
        raise ValueError(f"beta must be positive, got {beta}")
    G_N = float(G_N)
    alpha = 48.0 * np.pi * G_N * beta
    kappa = 24.0 * np.pi * G_N

    em = frw_from_hubble(H, H_dot, H_ddot, H_dddot, a=a, t0=0.0)
    coords = np.zeros(4, dtype=float)
    g = em.metric(coords)
    curv = curvature_jet(em, coords)

    d1 = np.array([float(phi_dot), 0.0, 0.0, 0.0], dtype=float)
    d2 = np.zeros((4, 4), dtype=float)
    d2[0, 0] = float(phi_ddot)
    d3 = np.zeros((4, 4, 4), dtype=float)
    d3[0, 0, 0] = float(phi_dddot)

    mj = canonical_scalar_matter_jets(d1, d2, d3, phi=phi, m_sq=m_sq)
    theta = theta_jets(curv, mj, alpha, beta)
    G_jets = gfield_jets_from_theta(curv, theta)
    G_blocks = {
        0: float(G_jets[0].f),
        1: G_jets[1].f,
        2: G_jets[2].f,
    }
    sd = second_derivs_from_theta_jets(em, coords, G_jets, curv=curv)
    D_ten, D_per_term = D_tensor_terms(G_blocks, sd, g)
    lam_G = lambda_G_from_blocks(G_blocks[0], G_blocks[1], G_blocks[2], beta)
    lam_G_dot = float(lambda_G_grad_from_jets(theta, G_jets, beta)[0])

    ricci = ricci_exact(em, coords)
    R_scalar = ricci_scalar_exact(em, coords)
    riemann = riemann_exact(em, coords)
    LHS = einstein_residual(G_blocks, g, ricci, R_scalar, riemann, lam_G, D=D_ten)
    T_G = dressed_scalar_stress_energy(g, d1, G_blocks, phi=phi, m_sq=m_sq)
    E = LHS - kappa * T_G

    # Exact dressed scalar Klein-Gordon residual:
    #   nabla_mu J^mu - G_(0) V'(phi),   J^0 = g^{00} G1^0_0 phi_dot = -G1^0_0 phi_dot.
    G1_00 = float(G_jets[1].f[0, 0])
    dG1_00_dt = float(G_jets[1].df[0, 0, 0])
    eom_phi = -(
        dG1_00_dt * float(phi_dot)
        + G1_00 * float(phi_ddot)
        + 3.0 * float(H) * G1_00 * float(phi_dot)
    ) - G_blocks[0] * float(m_sq) * float(phi)

    a_sq = float(g[1, 1])
    eff = effective_fluid(H, H_dot, G_N)
    lam_fluid = lambda_G_fluid(H, lam_G, lam_G_dot, G=G_N, kappa=kappa)

    V = 0.5 * float(m_sq) * float(phi) ** 2
    rho_m = 0.5 * float(phi_dot) ** 2 + V
    p_m = 0.5 * float(phi_dot) ** 2 - V
    w_m = float(p_m / rho_m) if rho_m != 0.0 else float("nan")

    return {
        "E": E,
        "E_00": float(E[0, 0]),
        "E_ii": float(E[1, 1] / a_sq),
        "LHS": LHS,
        "LHS_00": float(LHS[0, 0]),
        "LHS_ii": float(LHS[1, 1] / a_sq),
        "T_G": T_G,
        "T_G_00": float(T_G[0, 0]),
        "T_G_ii": float(T_G[1, 1] / a_sq),
        "D": D_ten,
        "D_per_term": D_per_term,
        "eom_phi": float(eom_phi),
        "lambda_G": lam_G,
        "lambda_G_dot": lam_G_dot,
        "rho_lambda": lam_fluid["rho_lambda"],
        "rho_lambda_dot": lam_fluid["rho_lambda_dot"],
        "p_lambda": lam_fluid["p_lambda"],
        "w_lambda": lam_fluid["w_lambda"],
        "rho_eff": eff["rho"],
        "p_eff": eff["p"],
        "w_eff": eff["w"],
        "rho_matter": rho_m,
        "p_matter": p_m,
        "w_matter": w_m,
        "G_blocks": G_blocks,
        "alpha": alpha,
        "beta": beta,
        "kappa": kappa,
    }


def _damped_newton(
    fn,
    x0: np.ndarray,
    tol: float = 1e-11,
    max_iter: int = 15,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Damped finite-difference Newton solver with domain-safe backtracking."""
    x = np.asarray(x0, dtype=float).copy()
    n = x.size
    fx = np.asarray(fn(x), dtype=float)
    norm = float(np.max(np.abs(fx)))
    if norm <= tol:
        return x, fx, 0

    for it in range(1, max_iter + 1):
        J = np.zeros((n, n), dtype=float)
        for j in range(n):
            step = 1e-6 * max(1.0, abs(x[j]))
            for _ in range(6):
                xp = x.copy()
                xp[j] += step
                try:
                    fp = np.asarray(fn(xp), dtype=float)
                    J[:, j] = (fp - fx) / step
                    break
                except ValueError:
                    step *= -0.5
            else:
                raise RuntimeError(
                    f"Newton Jacobian evaluation left admissible domain at x={x}"
                )

        try:
            dx = np.linalg.solve(J, -fx)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(f"singular Jacobian in FRW solver at x={x}") from exc

        # Backtracking line search keeping trial points inside the positive-definite domain.
        scale = 1.0
        accepted = False
        for _ in range(16):
            cand = x + scale * dx
            try:
                fc = np.asarray(fn(cand), dtype=float)
            except ValueError:
                scale *= 0.5
                continue
            cand_norm = float(np.max(np.abs(fc)))
            if cand_norm < norm or cand_norm <= tol:
                x, fx, norm = cand, fc, cand_norm
                accepted = True
                break
            scale *= 0.5

        if not accepted:
            raise RuntimeError(
                f"damped Newton failed to reduce residual at iter {it}: "
                f"x={x}, max|F|={norm:.3e}"
            )
        if norm <= tol:
            return x, fx, it

    raise RuntimeError(
        f"damped Newton did not converge in {max_iter} iterations: "
        f"x={x}, max|F|={norm:.3e}"
    )


def solve_hdot_from_ij(
    H: float,
    phi: float,
    phi_dot: float,
    beta: float,
    m_sq: float = 0.0,
    G_N: float = 1.0,
    *,
    H_ddot: float | None = None,
    H_dddot: float | None = None,
    phi_ddot: float | None = None,
    phi_dddot: float | None = None,
    initial_guess: tuple[float, float] | None = None,
    tol: float = 1e-11,
    max_iter: int = 15,
) -> dict:
    """Solve the spatial `(ij)` equation `E^i_i = 0` for `H_dot(H, phi, phi_dot)`.

    Because `D_{mu nu}` makes the full GfE equations 4th order in `a(t)`, the
    higher derivatives `(H_ddot, H_dddot, phi_dddot)` default to their GR
    order-reduced values at `(H, phi, phi_dot)` (making the solution exact
    through `O(beta)`). When `phi_ddot` is also omitted, `(H_dot, phi_ddot)` are
    solved simultaneously from `(E_ii, eom_phi) = (0, 0)`.

    The returned dict contains the full :func:`frw_field_equations` output
    (including `E_00`, `E_ii`, `eom_phi`, `w_eff`, `w_lambda`, `rho_lambda`,
    `p_lambda`), plus `H`, `H_dot`, `phi_ddot`, `H_dot_GR`, `phi_ddot_GR`, and
    solver diagnostics.
    """
    gr = gr_frw_scalar_jet(phi, phi_dot, m_sq=m_sq, G_N=G_N, H=H)
    h2 = gr["H_ddot"] if H_ddot is None else float(H_ddot)
    h3 = gr["H_dddot"] if H_dddot is None else float(H_dddot)
    p3 = gr["phi_dddot"] if phi_dddot is None else float(phi_dddot)

    if phi_ddot is None:
        def residual(vec):
            res = frw_field_equations(
                H, vec[0], h2, h3,
                phi=phi, phi_dot=phi_dot, phi_ddot=vec[1], phi_dddot=p3,
                beta=beta, m_sq=m_sq, G_N=G_N,
            )
            return np.array([res["E_ii"], res["eom_phi"]], dtype=float)

        gr_guess = np.array([gr["H_dot"], gr["phi_ddot"]], dtype=float)
        if initial_guess is not None:
            try:
                sol, _, iters = _damped_newton(
                    residual, np.array(initial_guess, dtype=float), tol=tol, max_iter=max_iter
                )
            except (ValueError, RuntimeError):
                sol, _, iters = _damped_newton(
                    residual, gr_guess, tol=tol, max_iter=max_iter
                )
        else:
            sol, _, iters = _damped_newton(
                residual, gr_guess, tol=tol, max_iter=max_iter
            )
        h1_sol, p2_sol = float(sol[0]), float(sol[1])
    else:
        p2_sol = float(phi_ddot)

        def residual1(vec):
            res = frw_field_equations(
                H, vec[0], h2, h3,
                phi=phi, phi_dot=phi_dot, phi_ddot=p2_sol, phi_dddot=p3,
                beta=beta, m_sq=m_sq, G_N=G_N,
            )
            return np.array([res["E_ii"]], dtype=float)

        sol, _, iters = _damped_newton(
            residual1, np.array([gr["H_dot"]]), tol=tol, max_iter=max_iter
        )
        h1_sol = float(sol[0])

    out = frw_field_equations(
        H, h1_sol, h2, h3,
        phi=phi, phi_dot=phi_dot, phi_ddot=p2_sol, phi_dddot=p3,
        beta=beta, m_sq=m_sq, G_N=G_N,
    )
    out.update({
        "H": float(H),
        "H_dot": h1_sol,
        "H_ddot": h2,
        "H_dddot": h3,
        "phi": float(phi),
        "phi_dot": float(phi_dot),
        "phi_ddot": p2_sol,
        "phi_dddot": p3,
        "H_dot_GR": gr["H_dot"],
        "phi_ddot_GR": gr["phi_ddot"],
        "converged": True,
        "iterations": iters,
    })
    return out


def solve_frw_on_shell(
    phi: float,
    phi_dot: float,
    beta: float,
    m_sq: float = 0.0,
    G_N: float = 1.0,
    *,
    check_consistency: bool = False,
    tol: float = 1e-11,
    max_iter: int = 15,
) -> dict:
    """Solve the full order-reduced on-shell FRW system from `(00)`, `(ij)`, and EOM.

    Given canonical scalar initial data `(phi, phi_dot)` with positive energy
    density, solves the coupled 3-equation system

        E_00(H, H_dot, phi_ddot) = 0,
        E_ii(H, H_dot, phi_ddot) = 0,
        eom_phi(H, H_dot, phi_ddot) = 0

    for `(H, H_dot, phi_ddot)` with higher derivatives `(H_ddot, H_dddot,
    phi_dddot)` set to their GR order-reduced values (accurate through `O(beta)`).

    When `check_consistency=True`, also differentiates the `(00)`-constrained
    `H(phi, phi_dot)` along the on-shell scalar flow `(dphi/dt = phi_dot,
    d(phi_dot)/dt = phi_ddot)` to obtain an independent `H_dot_from_00`. By the
    exact Noether/Bianchi identity `dE_00/dt + 3 H (E_00 + E_ii) = kappa eom_phi phi_dot`,
    `H_dot` (from `(ij)`) and `H_dot_from_00` (from `(00)`) agree identically
    through `O(beta)`, with `|H_dot - H_dot_from_00| = O(beta^2)`.
    """
    gr = gr_frw_scalar_jet(phi, phi_dot, m_sq=m_sq, G_N=G_N)
    if gr["H"] == 0.0:
        raise ValueError("on-shell FRW solve requires nonzero scalar energy density (H > 0)")

    h2 = gr["H_ddot"]
    h3 = gr["H_dddot"]
    p3 = gr["phi_dddot"]

    def residual(vec):
        res = frw_field_equations(
            vec[0], vec[1], h2, h3,
            phi=phi, phi_dot=phi_dot, phi_ddot=vec[2], phi_dddot=p3,
            beta=beta, m_sq=m_sq, G_N=G_N,
        )
        return np.array([res["E_00"], res["E_ii"], res["eom_phi"]], dtype=float)

    sol, _, iters = _damped_newton(
        residual,
        np.array([gr["H"], gr["H_dot"], gr["phi_ddot"]]),
        tol=tol,
        max_iter=max_iter,
    )
    H_sol, h1_sol, p2_sol = float(sol[0]), float(sol[1]), float(sol[2])

    out = frw_field_equations(
        H_sol, h1_sol, h2, h3,
        phi=phi, phi_dot=phi_dot, phi_ddot=p2_sol, phi_dddot=p3,
        beta=beta, m_sq=m_sq, G_N=G_N,
    )
    out.update({
        "H": H_sol,
        "H_dot": h1_sol,
        "H_ddot": h2,
        "H_dddot": h3,
        "phi": float(phi),
        "phi_dot": float(phi_dot),
        "phi_ddot": p2_sol,
        "phi_dddot": p3,
        "H_GR": gr["H"],
        "H_dot_GR": gr["H_dot"],
        "phi_ddot_GR": gr["phi_ddot"],
        "w_eff_GR": gr["w_eff"],
        "converged": True,
        "iterations": iters,
    })

    if check_consistency:
        eps = 1e-5 * max(1.0, abs(phi), abs(phi_dot))
        plus = solve_frw_on_shell(
            phi + eps * phi_dot,
            phi_dot + eps * p2_sol,
            beta=beta,
            m_sq=m_sq,
            G_N=G_N,
            check_consistency=False,
            tol=tol,
            max_iter=max_iter,
        )
        minus = solve_frw_on_shell(
            phi - eps * phi_dot,
            phi_dot - eps * p2_sol,
            beta=beta,
            m_sq=m_sq,
            G_N=G_N,
            check_consistency=False,
            tol=tol,
            max_iter=max_iter,
        )
        hdot_from_00 = (plus["H"] - minus["H"]) / (2.0 * eps)
        out["H_dot_from_00"] = float(hdot_from_00)
        out["consistency_error"] = float(abs(h1_sol - hdot_from_00))

    return out
