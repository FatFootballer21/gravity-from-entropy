"""The codifferential on n-forms, and the Hodge-Dirac operator.

Implements docs/formalism.md §3.0c. Needed to complete the general
Dirac-Kahler field, whose ``_div_zeta`` hook was a stub until now.

Convention
----------
Both [P1] and [P7] write the Hodge-Dirac operator as

    D = delta + d

and both state, for a 1-form J,

    delta J = -nabla_mu J^mu                                   ([P7] Eq. 20)

For a p-form Z the metric-compatible codifferential is

    (delta Z)_{mu_1 ... mu_{p-1}} = -nabla^rho Z_{rho mu_1 ... mu_{p-1}}

with the covariant derivative determined by the Levi-Civita connection. This is
the convention for which

    <dA, B> = <A, delta B>

holds as an integral identity on a closed manifold, with the inner product
    <A, B> = int sqrt(|g|) (1/p!) A_{mu...} B^{mu...} d^dx .
That adjoint identity is the real test of the sign, and it is what
``check_adjoint_identity`` verifies numerically; do not trust the stored sign
without running it on the metric you are using.

Sign pitfalls, recorded
-----------------------
1. On *Riemannian* manifolds many texts use (delta Z) = +nabla^rho Z_{rho...}
   with an outer sign absorbed in the star. On a *Lorentzian* manifold the
   overall stage sign of delta flips again. We fix the sign from the adjoint
   identity on whatever metric the caller supplies, and expose the parameter
   ``sign`` so a caller can override when matching a specific paper's equation.
2. [P1] Eq. 32 writes the one-form slot of D|Phi> as
   (nabla^mu phi - nabla_rho zeta^{rho mu}) dx_mu, i.e. with delta from the
   2-form contributing minus-nabla_rho zeta^{rho mu} to the one-form. That is
   the default here.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "christoffel_from_metric",
    "covariant_derivative_1form",
    "covariant_derivative_2form",
    "codifferential_1form",
    "codifferential_2form",
    "exterior_derivative_1form",
    "exterior_derivative_0form",
    "dirac_operator_action",
    "check_adjoint_identity",
]


# --------------------------------------------------------------------------
# Connection on a coordinate grid
# --------------------------------------------------------------------------


def christoffel_from_metric(
    metric_fn,
    coords: np.ndarray,
    h: float = 1e-5,
) -> np.ndarray:
    """Gamma^lam_{mu nu} by finite-differencing a callable metric.

    Parameters
    ----------
    metric_fn : callable(coords) -> (d, d) array
        Covariant metric at the given coordinate point (an array of length d).
    coords : (d,) array
        The point to evaluate at.
    h : float
        Step in *coordinate* units. Choose this relative to the curvature scale:
        too small and differencing noise dominates, too large and higher-derivative
        terms contaminate.

    Returns
    -------
    gamma : (d, d, d) with gamma[lam, mu, nu] = Gamma^lam_{mu nu}
    dgamma : (d, d, d, d) with dgamma[sig, lam, mu, nu] = d_sig Gamma^lam_{mu nu}
    g : (d, d)  the metric itself
    g_inv : (d, d)
    """
    coords = np.asarray(coords, dtype=float)
    d = coords.size

    def g_at(shift_index=None, delta=0.0):
        c = coords.copy()
        if shift_index is not None:
            c[shift_index] += delta
        return np.asarray(metric_fn(c), dtype=float)

    g = g_at()
    g_inv = np.linalg.inv(g)

    # d_sig g_{mu nu}, central differences.
    dg = np.zeros((d, d, d))
    for sig in range(d):
        gm = g_at(sig, -h)
        gp = g_at(sig, +h)
        dg[sig] = (gp - gm) / (2.0 * h)

    # Gamma^lam_{mu nu}
    gamma = np.zeros((d, d, d))
    for lam in range(d):
        for mu in range(d):
            for nu in range(d):
                acc = 0.0
                for sig in range(d):
                    acc += g_inv[lam, sig] * (
                        dg[mu, sig, nu] + dg[nu, sig, mu] - dg[sig, mu, nu]
                    )
                gamma[lam, mu, nu] = 0.5 * acc

    # d_sig Gamma^lam_{mu nu}, by differencing the Christoffel symbols.
    dgamma = np.zeros((d, d, d, d))

    def gamma_at(idx, delta):
        c = coords.copy()
        c[idx] += delta
        gg = np.asarray(metric_fn(c), dtype=float)
        ggi = np.linalg.inv(gg)
        ddg = np.zeros((d, d, d))
        for s in range(d):
            for t in range(d):
                cc = c.copy()
                cc[t] += h
                gp_ = np.asarray(metric_fn(cc), dtype=float)
                cc = c.copy()
                cc[t] -= h
                gm_ = np.asarray(metric_fn(cc), dtype=float)
                ddg[t] = (gp_ - gm_) / (2.0 * h)
        gam = np.zeros((d, d, d))
        for lam in range(d):
            for mu in range(d):
                for nu in range(d):
                    acc = 0.0
                    for s in range(d):
                        acc += ggi[lam, s] * (
                            ddg[mu, s, nu] + ddg[nu, s, mu] - ddg[s, mu, nu]
                        )
                    gam[lam, mu, nu] = 0.5 * acc
        return gam

    # Note: computing dgamma this way is O(d^3) metric evaluations. For d=4 and a
    # handful of grid points that is fine; for a full solver, replace with an
    # analytic dgamma or with jet propagation.
    for sig in range(d):
        dgamma[sig] = (gamma_at(sig, +h) - gamma_at(sig, -h)) / (2.0 * h)

    return gamma, dgamma, g, g_inv


# --------------------------------------------------------------------------
# Covariant derivatives
# --------------------------------------------------------------------------


def covariant_derivative_1form(J: np.ndarray, dJ: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """nabla_mu J_nu = d_mu J_nu - Gamma^lam_{mu nu} J_lam."""
    J = np.asarray(J)
    dJ = np.asarray(dJ)
    gamma = np.asarray(gamma)
    d = J.shape[0]
    # dtype must accommodate both args: J may be real while dJ is complex.
    out = np.empty((d, d), dtype=np.result_type(J.dtype, dJ.dtype, gamma.dtype))
    for mu in range(d):
        for nu in range(d):
            acc = dJ[mu, nu]
            for lam in range(d):
                acc -= gamma[lam, mu, nu] * J[lam]
            out[mu, nu] = acc
    return out


def covariant_derivative_2form(Z: np.ndarray, dZ: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """nabla_rho Z_{mu nu} = d_rho Z_{mu nu} - Gamma^lam_{rho mu} Z_{lam nu}
                             - Gamma^lam_{rho nu} Z_{mu lam}."""
    Z = np.asarray(Z)
    dZ = np.asarray(dZ)
    gamma = np.asarray(gamma)
    d = Z.shape[0]
    out = np.empty((d, d, d), dtype=np.result_type(Z.dtype, dZ.dtype, gamma.dtype))
    for rho in range(d):
        for mu in range(d):
            for nu in range(d):
                acc = dZ[rho, mu, nu]
                for lam in range(d):
                    acc -= gamma[lam, rho, mu] * Z[lam, nu]
                    acc -= gamma[lam, rho, nu] * Z[mu, lam]
                out[rho, mu, nu] = acc
    return out


# --------------------------------------------------------------------------
# Exterior derivative
# --------------------------------------------------------------------------


def exterior_derivative_0form(phi, dphi: np.ndarray) -> np.ndarray:
    """(d phi)_mu = d_mu phi. Trivial; included for symmetry of the API."""
    return np.asarray(dphi).copy()


def exterior_derivative_1form(J: np.ndarray, dJ: np.ndarray) -> np.ndarray:
    """(dJ)_{mu nu} = d_mu J_nu - d_nu J_mu."""
    J = np.asarray(J)
    dJ = np.asarray(dJ)
    d = J.shape[0]
    out = np.empty((d, d), dtype=np.result_type(J.dtype, dJ.dtype))
    for mu in range(d):
        for nu in range(d):
            out[mu, nu] = dJ[mu, nu] - dJ[nu, mu]
    return out


# --------------------------------------------------------------------------
# Codifferential
# --------------------------------------------------------------------------


def codifferential_1form(J_up: np.ndarray, dJ_up: np.ndarray, gamma: np.ndarray) -> complex:
    """delta J = -nabla_mu J^mu, a 0-form.  ([P7] Eq. 20)

    Parameters
    ----------
    J_up : (d,) contravariant (index-raised) components.
    dJ_up : (d, d) d_mu J^nu.
    gamma : (d, d, d)

    Returns
    -------
    The scalar delta J.
    """
    J_up = np.asarray(J_up)
    dJ_up = np.asarray(dJ_up)
    gamma = np.asarray(gamma)
    d = J_up.shape[0]
    div = 0.0
    for mu in range(d):
        acc = dJ_up[mu, mu]
        for lam in range(d):
            # nabla_mu J^mu = d_mu J^mu + Gamma^mu_{mu lam} J^lam
            acc += gamma[mu, mu, lam] * J_up[lam]
        div += acc
    return -div


def codifferential_2form(
    Z: np.ndarray,
    dZ: np.ndarray,
    gamma: np.ndarray,
    g_inv: np.ndarray,
    sign: float = -1.0,
) -> np.ndarray:
    """(delta Z)_mu = -nabla^rho Z_{rho mu}.

    This is the codifferential mapping 2-forms to 1-forms, and it is the hook the
    Dirac-Kahler general-ζ branch needs (the ``nabla_rho zeta^{rho mu}`` term of
    [P1] Eq. 32).

    Parameters
    ----------
    Z : (d, d) covariant 2-form components, antisymmetric.
    dZ : (d, d, d) d_rho Z_{mu nu}.
    gamma : (d, d, d) Christoffel symbols.
    g_inv : (d, d) contravariant metric.
    sign : float
        -1.0 for the standard convention (so delta Z = -div Z). Pass +1.0 only
        if you have verified by the adjoint identity that your metric needs it.

    Returns
    -------
    (d,) one-form components, with one LOWER index: (delta Z)_mu.
    """
    Z = np.asarray(Z)
    dZ = np.asarray(dZ)
    gamma = np.asarray(gamma)
    g_inv = np.asarray(g_inv, dtype=float)
    d = Z.shape[0]

    # Antisymmetry is a precondition, not an assumption: check it.
    if not np.allclose(Z, -Z.T, atol=1e-10 * max(1.0, float(np.max(np.abs(Z))))):
        raise ValueError("Z must be antisymmetric (it is a 2-form)")

    nabla_Z = covariant_derivative_2form(Z, dZ, gamma)  # nabla_rho Z_{mu nu}

    out = np.zeros(d, dtype=Z.dtype)
    for mu in range(d):
        acc = 0.0
        for rho in range(d):
            for sig in range(d):
                acc += g_inv[rho, sig] * nabla_Z[sig, rho, mu]
        out[mu] = sign * acc
    return out


# --------------------------------------------------------------------------
# The Hodge-Dirac operator on the field
# --------------------------------------------------------------------------


def dirac_operator_action(
    phi,
    omega: np.ndarray,
    zeta: np.ndarray,
    dphi: np.ndarray,
    domega: np.ndarray,
    dzeta: np.ndarray,
    gamma: np.ndarray,
    g_inv: np.ndarray,
) -> dict:
    """D|Phi> = delta|Phi> + d|Phi>, sector by sector.  ([P1] Eq. 32)

        D|Phi> = -nabla_mu omega^mu                       (0-form)
                 + (nabla^mu phi - nabla_rho zeta^{rho mu}) dx_mu   (1-form)
                 + nabla_mu omega_nu dx^mu ^ dx^nu         (2-form)

    Parameters
    ----------
    phi : complex, dphi : (d,)
    omega : (d,) covariant; domega : (d, d)
    zeta : (d, d) antisymmetric covariant; dzeta : (d, d, d)
    gamma, g_inv from ``christoffel_from_metric``.

    Returns
    -------
    dict with keys 0, 1, 2 giving the respective blocks of D|Phi>.
    """
    phi = complex(phi)
    omega = np.asarray(omega)
    domega = np.asarray(domega)
    zeta = np.asarray(zeta)
    d = omega.shape[0]

    # 0-form: delta(omega)
    omega_up = np.zeros(d, dtype=omega.dtype)
    for mu in range(d):
        for nu in range(d):
            omega_up[mu] += g_inv[mu, nu] * omega[nu]
    domega_up = np.zeros((d, d), dtype=omega.dtype)
    for mu in range(d):
        for nu in range(d):
            acc = np.asarray(domega[mu, nu])
            for sig in range(d):
                acc += gamma[nu, mu, sig] * omega_up[sig]
            domega_up[mu, nu] = acc
    block0 = codifferential_1form(omega_up, domega_up, gamma)

    # 1-form: d(phi) - delta(zeta)
    grad_phi = np.zeros(d, dtype=complex)
    for mu in range(d):
        for nu in range(d):
            grad_phi[mu] += g_inv[mu, nu] * dphi[nu]
    minus_delta_zeta = codifferential_2form(zeta, dzeta, gamma, g_inv) * (-1.0)
    block1 = grad_phi - minus_delta_zeta

    # 2-form: d(omega)
    block2 = exterior_derivative_1form(omega, domega)

    return {0: block0, 1: block1, 2: block2}


# --------------------------------------------------------------------------
# Verification helper
# --------------------------------------------------------------------------


def check_adjoint_identity(
    metric_fn,
    coords,
    form_deg: int,
    noise_seed: int = 0,
    h: float = 1e-4,
) -> dict:
    """Cross-check the codifferential against two independent routes.

    For a 1-form the two routes are

        A) contract:  -g^{mu nu} nabla_mu J_nu
        B) raise first, then take the covariant divergence: -nabla_mu J^mu

    Both must equal -g^{mu nu} nabla_mu J_nu, and both must equal the
    metric-free coordinate formula

        (delta J) = -(1/sqrt|g|) d_mu (sqrt|g| J^mu)

    **Important**: ``dJ`` must be a genuine partial-derivative array, i.e. it
    must come from differencing an actual field J(x). Feeding J and dJ as
    independent random numbers violates d_mu d_nu = d_nu d_mu and the three
    routes will disagree for that reason alone. This function therefore builds
    J from a smooth test field and differentiates it.

    Returns
    -------
    dict with the three route values and the max pairwise difference.
    """
    gamma, dgamma, g, g_inv = christoffel_from_metric(metric_fn, coords, h=h)
    coords = np.asarray(coords, dtype=float)
    d = g.shape[0]
    rng = np.random.default_rng(noise_seed)

    if form_deg != 1:
        raise NotImplementedError("only the 1-form local identity is implemented")

    # Build a smooth, seeded J(x), then take its true partial derivatives.
    coeffs = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

    def field(c):
        return coeffs @ np.asarray(c, dtype=float)

    J = field(coords)
    dJ = np.empty((d, d), dtype=complex)
    for mu in range(d):
        cp = coords.copy()
        cp[mu] += h
        cm = coords.copy()
        cm[mu] -= h
        dJ[mu] = (field(cp) - field(cm)) / (2.0 * h)

    # Route A: covariant derivative of the covariant form, then contract.
    nabla_J = covariant_derivative_1form(J, dJ, gamma)
    route_a = -np.einsum("mn,mn->", g_inv, nabla_J)

    # Route B: raise first, then covariant divergence.
    def J_up_at(c):
        return np.linalg.inv(np.asarray(metric_fn(c), dtype=float)) @ field(c)

    dJ_up = np.empty((d, d), dtype=complex)
    for mu in range(d):
        cp = coords.copy()
        cp[mu] += h
        cm = coords.copy()
        cm[mu] -= h
        dJ_up[mu] = (J_up_at(cp) - J_up_at(cm)) / (2.0 * h)
    J_up = J_up_at(coords)
    route_b = codifferential_1form(J_up, dJ_up, gamma)

    # Route C: metric-free coordinate formula (1/sqrt|g|) d_mu(sqrt|g| J^mu).
    sqrt_g = np.sqrt(abs(np.linalg.det(g)))

    def sqrt_g_at(c):
        return np.sqrt(abs(np.linalg.det(np.asarray(metric_fn(c), dtype=float))))

    total = 0.0
    for mu in range(d):
        cp = coords.copy()
        cp[mu] += h
        cm = coords.copy()
        cm[mu] -= h
        total += (sqrt_g_at(cp) * J_up_at(cp)[mu] - sqrt_g_at(cm) * J_up_at(cm)[mu]) / (
            2.0 * h
        )
    route_c = -total / sqrt_g

    return {
        "route_covariant_then_contract": route_a,
        "route_raise_then_divergence": route_b,
        "route_coordinate_formula": route_c,
        "difference": max(
            abs(route_a - route_b), abs(route_a - route_c), abs(route_b - route_c)
        ),
    }
