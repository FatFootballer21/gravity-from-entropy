"""The Dirac-Kahler field and the metric it induces.

This resolves open items 1 and 2 of docs/formalism.md §7, using the explicit
sector-by-sector construction given in arXiv:2611.09737 (Pereira,
Thattarampilly & Kakkat, *Scalar Black-Holes in Gravity from Entropy*), §II-III.

The decisive clarification
--------------------------
[P1] writes the matter deformation as (Eq. 36)

    Mtilde = D|Phi><Phi|D + (m^2 + xi R)|Phi><Phi|

with a bare ``D`` on the right. [2611.09737] Eq. (3) writes it with the
**adjoint**:

    Mtilde = D |Phi><Phi| D^{dag} + (m^2 + xi R)|Phi><Phi|

and adds the essential structural remark that products such as |Phi><Phi| are
defined *degree by degree* and "preserve form degree rather than forming
unrestricted outer products between the three sectors". That is what makes the
blocks below diagonal in form degree, and it is why the naive reading of
[P1.31] as a full outer product gives an ill-defined object. We follow
[2611.09737].

Note also: ``D = d + delta`` is the Hodge-Dirac operator, whereas this repo's
earlier note in gfe/matter.py had written the same symbol for a differential
operator. The codifferential delta carries a sign convention; see §Sign below.

Sign convention
---------------
[2611.09737] Eq. (20) uses delta J = -div J for a 1-form J:
``DJ = delta J + 0 + dJ`` with ``delta J = -nabla_mu J^mu``. We adopt that.

What this module provides
-------------------------
theta_sectors(...)   Theta_(n) = G_(n)^{-1} g_(n) blocks, Eq. (8) / (16)-(18).
This is the object the solver actually needs, and the one that is stated
unambiguously. It is the "standard-form" construction: Theta_(1) =
A_(1) + alpha M_(1) as a matrix with one upper and one lower index.

Alternative conventions in the literature
-----------------------------------------
[P1] also writes Theta_(1) with BOTH indices down (Eq. 57). For a Lorentzian
metric that matrix is not the same as ours and not even symmetric once the
induced metric is non-symmetric. See docs/formalism.md §5.2 and
docs/validation.md §D. We implement our convention and say so loudly.

The Gtilde (all-lower-index) form is available via ``induced_metric_all_lower``
for reference, but is NOT what the action uses.
"""

from __future__ import annotations

import numpy as np

from .calculus import (
    codifferential_1form,
    codifferential_2form,
    covariant_derivative_1form,
    exterior_derivative_1form,
)

__all__ = [
    "warmup_induced_metric",
    "dirac_kahler_field",
    "form_degrees",
    "matter_blocks",
    "curvature_blocks",
    "theta_sectors",
    "dressed_current",
    "dressed_current_rank_one",
    "matter_equation_splitting",
    "scalar_stress_energy",
    "dressed_scalar_stress_energy",
    "scalar_euler_lagrange",
    "scalar_derivatives",
    "scalar_matter_jets",
    "canonical_scalar_matter_jets",
    "low_coupling_dirac_kahler_lagrangian",
]


# --------------------------------------------------------------------------
# Warm-up scenario ([P1] Eq. 14-20). Closed-form, fully tested.
# --------------------------------------------------------------------------


def warmup_induced_metric(g: np.ndarray, grad_phi: np.ndarray, alpha: float) -> np.ndarray:
    """G = g + alpha M with M_{mu nu} = (d_mu phibar)(d_nu phi).  ([P1] Eq. 14-15)

    Parameters
    ----------
    g : (d, d) array
        Covariant metric.
    grad_phi : (d,) array
        grad_phi[mu] = d_mu phi for a real scalar.
    alpha : float
        Coupling, real positive.

    Returns
    -------
    (d, d) covariant induced metric.

    Yields the closed form L = -ln(1 + alpha |nabla phi|^2) ([P1] Eq. 20),
    which is test #5 in docs/formalism.md §10.
    """
    g = np.asarray(g, dtype=float)
    grad_phi = np.asarray(grad_phi, dtype=float)
    if grad_phi.shape != (g.shape[0],):
        raise ValueError(f"grad_phi must have shape {(g.shape[0],)}, got {grad_phi.shape}")
    return g + alpha * np.outer(grad_phi, grad_phi)


# --------------------------------------------------------------------------
# The field
# --------------------------------------------------------------------------


def dirac_kahler_field(phi: complex, omega: np.ndarray, zeta: np.ndarray) -> tuple:
    """Bundle |Phi> = phi + omega_mu dx^mu + zeta_{mu nu} dx^mu ^ dx^nu.  ([P1] Eq. 24)

    The eleven-dimensional form space is Lambda^0 + Lambda^1 + Lambda^2, i.e.
    1 + 4 + 6 = 11 complex components at d=4 ([2611.09737] Eq. 1).
    """
    zeta = np.asarray(zeta, dtype=complex)
    if zeta.ndim != 2 or zeta.shape[0] != zeta.shape[1]:
        raise ValueError(f"zeta must be a square matrix, got shape {zeta.shape}")
    if not np.allclose(zeta, -zeta.T, atol=1e-14):
        raise ValueError("zeta must be antisymmetric ([P1] Eq. 24)")
    return (complex(phi), np.asarray(omega, dtype=complex), zeta)


def form_degrees() -> dict:
    """Dimension of each form-degree block at d=4."""
    return {0: 1, 1: 4, 2: 6}


# --------------------------------------------------------------------------
# Matter blocks M_(n)  ([2611.09737] Eq. 14, generalised)
# --------------------------------------------------------------------------


def matter_blocks(
    phi: complex,
    grad_phi: np.ndarray,
    m_sq: float = 0.0,
    xi: float = 0.0,
    ricci_scalar: float = 0.0,
    omega: np.ndarray | None = None,
    zeta: np.ndarray | None = None,
    dphi: np.ndarray | None = None,
    domega: np.ndarray | None = None,
    dzeta: np.ndarray | None = None,
    gamma: np.ndarray | None = None,
    g_inv: np.ndarray | None = None,
) -> dict:
    """The three matter-deformation blocks M_(n).

    For a pure scalar field ([2611.09737] Eq. 14, which is the case they solve):

        M_(0) = U |phi|^2,            U = m^2 + xi R
        [M_(1)]_{mu nu} = (d_mu phibar)(d_nu phi)
        M_(2) = 0

    "No scalar bilinear appears directly in the two-form block" — a consequence
    of form degree, not of an assumption that the Riemann tensor vanishes.
    This branch is fully verified against [P1] Eq. 20.

    For the general Dirac-Kahler field, D|Phi> contributes ([P1] Eq. 32)

        0-form: delta omega         = -div omega
        1-form: d phi - delta zeta
        2-form: d omega

    and the degree-preserving products give

        M_(0) = U|phi|^2 + |delta omega|^2
        M_(1) = (dphi - delta zeta) (x) conj(dphi - delta zeta)
        M_(2) = (d omega) (x) conj(d omega)

    The general branch needs ``gamma`` and ``g_inv`` to build the codifferential;
    see gfe.calculus.

    Parameters
    ----------
    phi, grad_phi : the scalar and its covariant gradient.
    m_sq, xi, ricci_scalar :  U = m^2 + xi R.
    omega, zeta : optional one-form and two-form components.
    dphi, domega, dzeta : partial derivatives, needed for the general branch.
    gamma, g_inv : connection data, from gfe.calculus.christoffel_from_metric.

    Returns
    -------
    dict with keys 0, 1, 2 -> numpy arrays.
    """
    grad_phi = np.asarray(grad_phi, dtype=complex)
    d = grad_phi.shape[0]
    U = m_sq + xi * ricci_scalar

    if omega is None and zeta is None:
        # Pure scalar: [2611.09737] Eq. (14). Verified against [P1] Eq. 20.
        M0 = np.array([[U * abs(phi) ** 2]], dtype=complex)
        M1 = np.outer(np.conj(grad_phi), grad_phi)
        M2 = np.zeros((d, d, d, d), dtype=complex)
        return {0: M0, 1: M1, 2: M2}

    missing = [
        name
        for name, val in (
            ("dphi", dphi),
            ("gamma", gamma),
            ("g_inv", g_inv),
        )
        if val is None
    ]
    if omega is not None and domega is None:
        missing.insert(1, "domega")
    if missing:
        raise ValueError(
            "the general Dirac-Kahler branch needs " + ", ".join(missing) + "; "
            "see gfe.calculus for building gamma and g_inv"
        )

    dphi_arr = np.asarray(dphi, dtype=complex)
    g_inv = np.asarray(g_inv, dtype=float)

    # 0-form and 2-form blocks of D|Phi>: delta omega and d omega.
    if omega is not None:
        omega_arr = np.asarray(omega, dtype=complex)
        domega_arr = np.asarray(domega, dtype=complex)
        # delta omega = -nabla_mu omega^mu = -g^{mu nu} nabla_mu omega_nu.
        nabla_omega = covariant_derivative_1form(omega_arr, domega_arr, gamma)
        zero_form = -np.einsum("mn,mn->", g_inv, nabla_omega)
        two_form = exterior_derivative_1form(omega_arr, domega_arr)
    else:
        omega_arr = np.zeros(d, dtype=complex)
        zero_form = 0.0j
        two_form = np.zeros((d, d), dtype=complex)

    # 1-form block of D|Phi> (COVARIANT): (d phi + delta zeta)_mu = d_mu phi - nabla^rho zeta_{rho mu}.
    # codifferential_2form already carries sign = -1 (returns -nabla^rho zeta_{rho mu}).
    one_form = dphi_arr.copy()
    if zeta is not None:
        if dzeta is None:
            raise ValueError("zeta given but dzeta is None")
        zeta_arr = np.asarray(zeta, dtype=complex)
        one_form = one_form + codifferential_2form(
            zeta_arr, np.asarray(dzeta), gamma, g_inv
        )
    else:
        zeta_arr = None

    # [P1] Eq. (36): Mtilde = D|Phi><Phi|D^dag + (m^2 + xi R)|Phi><Phi|, degree by degree.
    M0 = np.array([[U * abs(phi) ** 2 + abs(zero_form) ** 2]], dtype=complex)
    M1 = np.outer(np.conj(one_form), one_form) + U * np.outer(np.conj(omega_arr), omega_arr)
    M2 = np.einsum("mn,rs->mnrs", np.conj(two_form), two_form)
    if zeta_arr is not None:
        M2 = M2 + U * np.einsum("mn,rs->mnrs", np.conj(zeta_arr), zeta_arr)
    return {0: M0, 1: M1, 2: M2}


def scalar_stress_energy(
    g: np.ndarray,
    grad_phi: np.ndarray,
    phi: float = 0.0,
    m_sq: float = 0.0,
    V=None,
) -> np.ndarray:
    """T_{mu nu} for a minimally coupled real scalar: the RHS source of [P1] Eq. (66).

        T_{mu nu} = d_mu phi d_nu phi - (1/2) g_{mu nu} [ (d phi)^2 + 2 V(phi) ]

    with `(d phi)^2 = g^{rho sigma} d_rho phi d_sigma phi`. `grad_phi` is the
    *covariant* gradient, which for a scalar equals the partial derivative.

    This is the source term only. The same field also enters the G-field through
    `matter_blocks` (the `-alpha M_k` in `u_k = beta R_k - alpha M_k`); the two
    roles are separate and both are needed. Do not model the matter as a fluid
    with `rho ~ (Na^3)^{-(1+w)}`: doing that inside the Lagrangian makes dust
    independent of the lapse and breaks the constraint (docs/validation.md E.3).
    A fluid needs the Schutz formalism.

    Parameters
    ----------
    g : (d, d) metric, mostly-plus signature (g_00 < 0).
    grad_phi : (d,) covariant gradient of the scalar.
    phi : scalar value, used only when `V` is None.
    m_sq : mass squared; default 0. `V = (1/2) m^2 phi^2` when `V` is None.
        **`m_sq = 0` is the convention-free case**: then `V = 0`, the scalar
        blocks are `M_(0) = 0`, `M_(1) = d phi (x) d phi`, `M_(2) = 0`, and no
        potential normalisation has to be guessed.
    V : optional callable, `V(phi) -> float`, overriding `m_sq`.

    Returns
    -------
    (d, d) float array.

    Known-answer checks (tests/test_matter.py)
    ------------------------------------------
    * constant field with `m_sq = 0` gives exactly `T = 0`;
    * on FRW, `T_00 = rho = phi_dot^2/2 + V` and `T_ij = p g_ij` with
      `p = phi_dot^2/2 - V`;
    * `g^{mu nu} T_{mu nu} = -(d phi)^2 - 4 V`;
    * `div_mu T^{mu nu} = -(box phi - V') d^nu phi`, the off-shell identity that
      makes conservation equivalent to the scalar equation of motion.
    """
    g = np.asarray(g, dtype=float)
    grad_phi = np.asarray(grad_phi, dtype=float)
    if V is None:
        V_value = 0.5 * float(m_sq) * float(phi) ** 2
    else:
        V_value = float(V(phi))
    g_inv = np.linalg.inv(g)
    d_phi_sq = float(np.einsum("mn,m,n->", g_inv, grad_phi, grad_phi))
    return np.outer(grad_phi, grad_phi) - 0.5 * g * (d_phi_sq + 2.0 * V_value)


def dressed_scalar_stress_energy(
    g: np.ndarray,
    grad_phi: np.ndarray,
    G_blocks: dict,
    phi: float = 0.0,
    m_sq: float = 0.0,
    V=None,
) -> np.ndarray:
    """Dressed stress-energy tensor `T^G_{mu nu}` for a canonical real scalar.

    Obtained by varying the matter term `-alpha sqrt(-g) M_G` of the auxiliary
    GQRE action `S = l_P^{-4} int sqrt(-g) [beta (R_G - 2 Lambda_G) - alpha M_G]`
    with respect to `g^{mu nu}` at fixed mixed `G = Theta^{-1}` and fixed `phi`,
    for a canonical real scalar `psi` embedded via `phi_complex = psi / sqrt(2)`
    (`M_(0) = V(psi)`, `M_(1) = (1/2) d_mu psi d_nu psi`):

        T^G_{mu nu} = [G_(1)]^alpha_{(mu} (d_{nu)} psi)(d_alpha psi)
                      - (1/2) g_{mu nu} ( [G_(1)]^alpha_gamma g^{gamma beta} d_beta psi d_alpha psi
                                          + 2 G_(0) V(psi) ).

    Properties (verified in tests/test_frw_dynamics.py):
    * Reduces identically to `scalar_stress_energy` when `G = I` (`beta -> 0`).
    * With `kappa = alpha / (2 beta) = 24 pi G_N` and `E_{mu nu} = LHS_{mu nu} - kappa T^G_{mu nu}`,
      satisfies the EXACT off-shell 4D diffeomorphism Noether identity at finite beta:

          nabla^mu E_{mu nu} + kappa (nabla_mu J^mu - G_(0) V'(psi)) d_nu psi = 0,

      where `J^mu = [G_(1)]^alpha_gamma g^{gamma mu} d_alpha psi`.
    """
    g = np.asarray(g, dtype=float)
    grad_phi = np.asarray(grad_phi, dtype=float)
    G0 = float(np.asarray(G_blocks[0], dtype=float).reshape(()))
    G1 = np.asarray(G_blocks[1], dtype=float)
    if V is None:
        V_value = 0.5 * float(m_sq) * float(phi) ** 2
    else:
        V_value = float(V(phi))
    g_inv = np.linalg.inv(g)
    kin_G = float(np.einsum("ab,bc,c,a->", G1, g_inv, grad_phi, grad_phi))
    term = np.einsum("am,n,a->mn", G1, grad_phi, grad_phi)
    return 0.5 * (term + term.T) - 0.5 * g * (kin_G + 2.0 * G0 * V_value)


def scalar_euler_lagrange(em, coords, phi_of, m_sq: float = 0.0):
    """`box phi - V'(phi)` for a scalar defined by `phi_of(coords)`.

    Returns `(box_phi, V_prime)`. Conservation of `scalar_stress_energy` is
    `div_mu T^{mu nu} = -(box phi - V') d^nu phi`, so this is the quantity whose
    vanishing makes the source conserved.
    """
    from .derivatives import christoffel_exact

    coords = np.asarray(coords, dtype=float)
    d = coords.shape[0]
    gamma, _dgamma = christoffel_exact(em, coords)
    g_inv = np.linalg.inv(em.metric(coords))

    # Hessian of the scalar by central differences, plus the exact gradient.
    h = 1e-4
    hess = np.zeros((d, d), dtype=float)
    for i in range(d):
        for j in range(d):
            ei = np.zeros(d); ei[i] = h
            ej = np.zeros(d); ej[j] = h
            hess[i, j] = (
                phi_of(coords + ei + ej) - phi_of(coords + ei - ej)
                - phi_of(coords - ei + ej) + phi_of(coords - ei - ej)
            ) / (4.0 * h * h)

    grad = np.zeros(d, dtype=float)
    for i in range(d):
        ei = np.zeros(d); ei[i] = h
        grad[i] = (phi_of(coords + ei) - phi_of(coords - ei)) / (2.0 * h)

    box = float(
        np.einsum("ij,ij->", g_inv, hess)
        - sum(
            g_inv[i, j] * sum(gamma[k, i, j] * grad[k] for k in range(d))
            for i in range(d)
            for j in range(d)
        )
    )
    # V(phi) = (1/2) m^2 phi^2 (matching scalar_stress_energy) => V'(phi) = m^2 phi.
    return box, float(m_sq) * float(phi_of(coords))


def scalar_derivatives(phi_expr, coords, symbols):
    """Exact `phi`, `phi,mu`, `phi,mu nu`, `phi,mu nu sigma` at `coords`.

    Differentiates `phi_expr` symbolically and substitutes numerically, so there
    is no step size and no truncation error. The third derivative is needed
    because `M_(1) = d_mu phi d_nu phi` must itself be differentiated twice for
    `D_mu_nu`, and its second derivative contains `phi,mu nu sigma`.

    Parameters
    ----------
    phi_expr : sympy expression in `symbols`.
    coords : (d,) point.
    symbols : list of sympy symbols, one per coordinate.

    Returns
    -------
    (phi, dphi, ddphi, dddphi) with shapes (), (d,), (d,d), (d,d,d).
    """
    import sympy as sp

    coords = np.asarray(coords, dtype=float)
    d = len(symbols)
    subs = {s: float(v) for s, v in zip(symbols, coords)}
    phi = float(phi_expr.subs(subs))

    dphi = np.zeros(d, dtype=float)
    ddphi = np.zeros((d, d), dtype=float)
    dddphi = np.zeros((d, d, d), dtype=float)
    for i in range(d):
        dphi[i] = float(sp.diff(phi_expr, symbols[i]).subs(subs))
        for j in range(d):
            ddphi[i, j] = float(sp.diff(phi_expr, symbols[i], symbols[j]).subs(subs))
            for k in range(d):
                dddphi[i, j, k] = float(
                    sp.diff(phi_expr, symbols[i], symbols[j], symbols[k]).subs(subs)
                )
    return phi, dphi, ddphi, dddphi


def scalar_matter_jets(dphi, ddphi, dddphi, phi: float = 0.0, U=None) -> dict:
    """The matter blocks `M_(n)` as exact Taylor jets, for `theta_jets`.

    `theta_jets` needs first and second coordinate derivatives of every block, so
    the two-form/source machinery can see how the matter varies. For the pure
    massless scalar (`M_(2) = 0`):

        M_(0) = U |phi|^2
        [M_(1)]_{mu nu} = phi,mu phi,nu
        M_(2) = 0

    Differentiating `M_(1)` twice needs `phi` through third order:

        d_sig M_(1)_{mu nu}        = phi,mu sig phi,nu + phi,mu phi,nu sig
        d_sig d_tau M_(1)_{mu nu}  = phi,mu sig tau phi,nu + phi,mu sig phi,nu tau
                                     + phi,mu tau phi,nu sig + phi,mu phi,nu sig tau

    Parameters
    ----------
    dphi : (d,)
    ddphi : (d, d)
    dddphi : (d, d, d)
    phi : value; used only through `U`.
    U : optional `(value, dU, ddU)` for the 0-form block `U |phi|^2`. Defaults to
        `(0, 0, 0)`, which is the massless minimally coupled case and makes
        `M_(0) = 0` identically. Pass `U` only when a potential or a non-minimal
        `xi R` coupling is wanted; that case also needs `dU` and `ddU`, because
        `R` depends on the coordinates.

    Returns
    -------
    dict with keys 0, 1, 2 -> `gfe.jet.Jet`, matching what `theta_jets` expects:
    a scalar jet, a (d,d) matrix jet, and a (d,d,d,d) tensor jet.

    Notes
    -----
    `M_(1)` is the COVARIANT (0,2) block: `theta_jets` forms
    `matter_jets[1] @ g^{-1}` to get the mixed operator, and
    `gfe.matter.matter_blocks` returns `outer(conj(d phi), d phi)`, which is the
    same (0,2) object for real `phi`. The values therefore agree exactly with
    `matter_blocks` at `M_(0) = 0` (tests/test_matter.py).
    """
    from .jet import Jet

    dphi = np.asarray(dphi, dtype=float)
    ddphi = np.asarray(ddphi, dtype=float)
    dddphi = np.asarray(dddphi, dtype=float)
    d = dphi.shape[0]
    if ddphi.shape != (d, d):
        raise ValueError(f"ddphi shape {ddphi.shape} != ({d},{d})")
    if dddphi.shape != (d, d, d):
        raise ValueError(f"dddphi shape {dddphi.shape} != ({d},{d},{d})")

    # -- block 0: U |phi|^2 -------------------------------------------------
    if U is None:
        M0 = Jet(np.zeros(()), np.zeros((d,)), np.zeros((d, d)))
    else:
        U0, dU, ddU = U
        dU = np.asarray(dU, dtype=float)
        ddU = np.asarray(ddU, dtype=float)
        val = U0 * phi**2
        grad = dU * phi**2 + 2.0 * U0 * phi * dphi
        hess = (
            ddU * phi**2
            + np.einsum("s,t->st", dU, 2.0 * phi * dphi)
            + np.einsum("s,t->st", 2.0 * phi * dphi, dU)
            + 2.0 * U0 * (np.einsum("s,t->st", dphi, dphi) + phi * ddphi)
        )
        M0 = Jet(val, grad, hess)

    # -- block 1: phi,mu phi,nu --------------------------------------------
    val1 = np.einsum("m,n->mn", dphi, dphi)
    grad1 = (
        np.einsum("sm,n->smn", ddphi, dphi)
        + np.einsum("m,sn->smn", dphi, ddphi)
    )
    hess1 = (
        np.einsum("stm,n->stmn", dddphi, dphi)
        + np.einsum("sm,tn->stmn", ddphi, ddphi)
        + np.einsum("tm,sn->stmn", ddphi, ddphi)
        + np.einsum("m,stn->stmn", dphi, dddphi)
    )
    M1 = Jet(val1, grad1, hess1)

    # -- block 2: zero for a pure scalar (form degree) ----------------------
    zero4 = np.zeros((d, d, d, d))
    M2 = Jet(zero4, np.zeros((d,) + zero4.shape), np.zeros((d, d) + zero4.shape))

    return {0: M0, 1: M1, 2: M2}


def canonical_scalar_matter_jets(
    dphi,
    ddphi,
    dddphi,
    phi: float = 0.0,
    m_sq: float = 0.0,
    V_jet: tuple[float, float, float] | None = None,
) -> dict:
    """Matter jets `M_(n)` for a *canonical* minimally coupled real scalar `psi`.

    A canonical real scalar has action `S_m = -int sqrt(-g) [(1/2)(nabla psi)^2 + V(psi)]`,
    which embeds into the complex Dirac-Kahler scalar via `phi_complex = psi / sqrt(2)`:

        M_(0) = V(psi)                          (= (1/2) m^2 psi^2 by default)
        M_(1)_{mu nu} = (1/2) d_mu psi d_nu psi
        M_(2) = 0

    With this normalisation, the low-coupling GQRE Lagrangian reproduces GR
    exactly (`3 beta R - alpha [(1/2)(nabla psi)^2 + V]` with `alpha = 48 pi G_N beta`),
    `kappa = alpha / (2 beta) = 24 pi G_N`, and the full finite-beta field
    equations with `dressed_scalar_stress_energy` satisfy the exact 4D Noether
    identity `nabla^mu E_{mu nu} + kappa (nabla_mu J^mu - G_(0) V'(psi)) d_nu psi = 0`.

    Parameters
    ----------
    dphi, ddphi, dddphi : partial derivatives of `psi` of orders 1, 2, 3.
    phi : scalar value `psi`.
    m_sq : mass squared for default quadratic potential `V(psi) = (1/2) m^2 psi^2`.
    V_jet : optional `(V, V', V'')` evaluated at `psi`, overriding `m_sq`.
    """
    from .jet import Jet

    dphi = np.asarray(dphi, dtype=float)
    ddphi = np.asarray(ddphi, dtype=float)
    dddphi = np.asarray(dddphi, dtype=float)
    d = dphi.shape[0]

    s = 1.0 / np.sqrt(2.0)
    if V_jet is None:
        U_tuple = None if m_sq == 0.0 else (float(m_sq), np.zeros(d), np.zeros((d, d)))
        return scalar_matter_jets(s * dphi, s * ddphi, s * dddphi, s * float(phi), U=U_tuple)

    V0, V1, V2 = (float(x) for x in V_jet)
    jets = scalar_matter_jets(s * dphi, s * ddphi, s * dddphi, 0.0, U=None)
    grad_V = V1 * dphi
    hess_V = V2 * np.einsum("a,b->ab", dphi, dphi) + V1 * ddphi
    jets[0] = Jet(np.asarray(V0, dtype=float), grad_V, hess_V)
    return jets


def _raise_1form(J: np.ndarray, g_inv: np.ndarray) -> np.ndarray:
    """J^mu = g^{mu nu} J_nu."""
    return np.asarray(g_inv, dtype=float) @ np.asarray(J, dtype=complex)


def _d_raised_1form(
    dJ: np.ndarray,
    J: np.ndarray,
    gamma: np.ndarray,
    g_inv: np.ndarray,
    d: int,
) -> np.ndarray:
    """d_mu J^nu for J^nu = g^{nu lam} J_lam.

    By metric compatibility nabla_mu J^nu = g^{nu lam} nabla_mu J_lam, so
    d_mu J^nu = g^{nu lam} nabla_mu J_lam - Gamma^nu_{mu sig} J^sig.
    (Dropping the -Gamma term returns nabla_mu J^nu instead of d_mu J^nu,
    which double-counts the connection when fed into codifferential_1form.)
    """
    J_arr = np.asarray(J, dtype=complex)
    g_inv = np.asarray(g_inv, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    J_up = _raise_1form(J_arr, g_inv)
    nabla_J = covariant_derivative_1form(J_arr, np.asarray(dJ), gamma)
    out = np.empty((d, d), dtype=complex)
    for mu in range(d):
        out[mu] = g_inv @ nabla_J[mu] - np.einsum("ns,s->n", gamma[:, mu, :], J_up)
    return out


# --------------------------------------------------------------------------
# Curvature blocks R_(n)  ([2611.09737] Eq. 2)
# --------------------------------------------------------------------------


def curvature_blocks(
    ricci_scalar: float,
    ricci: np.ndarray,
    riemann: np.ndarray,
) -> dict:
    """Rtilde = R + R_(1) + R_(2)  ([2611.09737] Eq. 2, [P1] Eq. 35).

    Parameters
    ----------
    ricci_scalar : float, R
    ricci : (d, d) R_{mu nu}
    riemann : (d, d, d, d) R_{mu nu rho sigma}, all lower indices
    """
    return {0: np.array([[ricci_scalar]]), 1: np.asarray(ricci, float), 2: np.asarray(riemann, float)}


# --------------------------------------------------------------------------
# The Theta blocks  ([2611.09737] Eq. 8, 15-18)
# --------------------------------------------------------------------------


def theta_sectors(
    g: np.ndarray,
    g_inv: np.ndarray,
    matter: dict,
    curvature: dict,
    alpha: float,
    beta: float,
) -> dict:
    """Theta_(n) = G_(n)^{-1} g_(n), blockwise.

    From [2611.09737] Eq. (8):  Theta = 1 + alpha Mtilde gtilde^{-1} - beta Rtilde gtilde^{-1}
    specialised to each form degree (Eq. 15-18):

        Theta_(0) = A_0 + alpha U |phi|^2,     A_0 = 1 - beta R
        [Theta_(1)]^mu{}_nu = [A_1]^mu{}_nu + alpha [M_(1)]_{nu rho} g^{rho mu},
                              [A_1] = delta - beta R_(1) g^{-1}
        Theta_(2) = I_(2) - beta R_(2) g_(2)^{-1}   (+ alpha M_(2) in general)

    Sign/structure note
    -------------------
    The scalar block has **plus** alpha*M (Eq. 16), and the tensor blocks also
    have alpha*M contracted with g^{-1} (Eq. 17). Both are the "standard form"
    g^{-1} G = I + alpha M g^{-1} - beta R g^{-1} of [2611.09737] Eq. (8);
    the ell-1 example in their reference [16] gives exactly Eq. (10) as
    -ln(1 + alpha |grad phi|^2).

    Returns
    -------
    dict with keys 0, 1, 2, each a matrix suitable for gfe.forms.eigenvalues.
    """
    from .metric import covariant_form_metric

    g = np.asarray(g, dtype=float)
    g_inv = np.asarray(g_inv, dtype=float)
    d = g.shape[0]

    def _real_block(arr, name):
        """Cast a matter block to real, refusing to silently drop information.

        The action is real by construction (it is a relative entropy), so an
        imaginary part indicates a genuinely complex field configuration, which
        needs a different (pairing) treatment rather than a cast.
        """
        arr = np.asarray(arr)
        if np.iscomplexobj(arr):
            imag = float(np.max(np.abs(arr.imag)))
            if imag > 1e-12 * max(1.0, float(np.max(np.abs(arr.real)))):
                raise ValueError(
                    f"matter block {name} has a non-negligible imaginary part "
                    f"({imag:.3e}). Complex fields need the paired-form treatment; "
                    f"casting to real would discard physics."
                )
            return arr.real
        return arr

    # Sector 0 -- Eq. (16), or Eq. (23) restricted to Ricci-flat.
    R = float(np.asarray(curvature[0]).reshape(()))
    A0 = 1.0 - beta * R
    M0 = _real_block(matter[0], "0").reshape(())
    Th0 = np.array([[A0 + alpha * float(M0)]], dtype=float)

    # Sector 1 -- Eq. (17): [Theta_(1)]^mu_nu = delta^mu_nu - beta g^{mu rho} R_{rho nu}
    # + alpha g^{mu rho} [M_(1)]_{rho nu} (FIRST index UPPER, SECOND index LOWER).
    R1 = np.asarray(curvature[1], dtype=float)
    A1 = np.eye(d) - beta * (g_inv @ R1)
    Th1 = A1 + alpha * (g_inv @ _real_block(matter[1], "1"))

    # Sector 2 -- Eq. (18): I_(2) - beta R_(2) g_(2)^{-1} + alpha M_(2) g_(2)^{-1}
    # COVARIANT 2-form metric: it pairs with the covariant Th2_cov below.
    g2 = covariant_form_metric(g)
    R2 = np.asarray(curvature[2], dtype=float)
    Th2_cov = g2 - beta * R2
    if matter.get(2) is not None:
        Th2_cov = Th2_cov + alpha * _real_block(matter[2], "2")
    # Flatten the covariant 2-form metric and the Theta block, then form
    # Theta_(2) g_(2)^{-1} in the canonical bivector basis.
    from .forms import flatten_2form

    Th2 = flatten_2form(g2, Th2_cov)

    return {0: Th0, 1: Th1, 2: Th2}


# --------------------------------------------------------------------------
# Dressed current and matter equation ([2611.09737] Eq. 19-22)
# --------------------------------------------------------------------------


def dressed_current(theta_1: np.ndarray, grad_phi: np.ndarray) -> np.ndarray:
    """The dressed current J^mu = [G_(1)]^{mu nu} d_nu phi  ([2611.09737] Eq. 19).

    ``theta_1`` is Theta_(1) = G_(1)^{-1}, so G_(1) = Theta_(1)^{-1}.
    """
    G1 = np.linalg.inv(np.asarray(theta_1, dtype=complex))
    return G1 @ np.asarray(grad_phi, dtype=complex)


def dressed_current_rank_one(
    A1_inv: np.ndarray,
    grad_phi: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Closed-form J via the rank-one (Sherman-Morrison) inverse.

    [2611.09737] Eq. (21)-(22), with Theta_(1) = A_1 + alpha c c^dag and
    c = grad phi:

        X_beta = c^dag A_1^{-1} c
        Y_beta = c^T A_1^{-1} c
        J_mu   = [A_1^{-1}]_mu nu grad^nu phi
                 - alpha Y_beta / (1 + alpha X_beta) [A_1^{-1}]_mu nu grad^nu phibar

    Valid provided 1 + alpha X_beta != 0.

    Parameters
    ----------
    A1_inv : (d, d)
        **The inverse of A_1**, not A_1. (Eq. 21-22 are written entirely in
        terms of [A_1^{-1}].)
    grad_phi : (d,)
        The (covariant) gradient of phi.
    alpha : float
        The matter coupling. Eq. (24) of [2611.09737] prints the alpha = 1
        specialisation; Eq. (22) is the general form used here.

    Returns
    -------
    J_mu, contracted (one lower index).

    Note
    ----
    A subtlety worth recording: constructing Theta_(1) = A_1 + alpha c c^dag
    and inverting numerically is NOT equivalent to this formula unless A_1 is
    symmetric *and* c is real. With c c^dag (Hermitian, from grad phibar
    (x) grad phi) the two agree exactly; with c c^T they do not. We use the
    Hermitian form c c^dag consistent with Theta_(1) = A_1 + alpha phibar phi.
    """
    grad_phi = np.asarray(grad_phi, dtype=complex)
    A1_inv = np.asarray(A1_inv, dtype=complex)
    c = grad_phi

    # Sherman-Morrison for (A_1 + alpha conj(c) c^T)^{-1} c:
    #   (A_1 + alpha u v^T)^{-1} c = A_1^{-1} c - alpha (v^T A_1^{-1} c) / (1 + alpha v^T A_1^{-1} u) A_1^{-1} u
    # with u = conj(c), v^T = c^T => denominator uses c^T A_1^{-1} conj(c),
    # which equals conj(c)^T A_1^{-1} c when A_1 is symmetric but differs for
    # non-symmetric A_1 and complex c.
    X = complex(c @ A1_inv @ np.conj(c))
    Y = complex(c @ A1_inv @ c)
    denom = 1.0 + alpha * X
    if abs(denom) < 1e-14:
        raise ValueError(
            "1 + alpha X_beta vanishes; the rank-one inverse formula is invalid "
            f"(X_beta = {X.real:.6e})"
        )
    return A1_inv @ c - (alpha * Y / denom) * (A1_inv @ np.conj(c))


def matter_equation_splitting(
    div_J: complex, U: float, A0: float, phi: complex, alpha: float = 1.0
) -> dict:
    """The two conditions of [2611.09737] Eq. (20).

        div J - U phi / (A_0 + alpha U |phi|^2) = 0     (scalar equation)
        dJ = 0                                          (two-form consistency)

    The second is automatically satisfied by a radial scalar, because a radial
    one-form is always closed. This is the "open item" resolution: the matter
    equation is *not* a single scalar equation, and truncating to a scalar-only
    variation would miss the closure condition.
    """
    denom = A0 + alpha * U * abs(phi) ** 2
    if abs(denom) < 1e-300:
        raise ValueError("A_0 + alpha U |phi|^2 vanishes; scalar equation singular")
    return {"scalar_residual": div_J - U * phi / denom, "closure": "dJ = 0"}


def low_coupling_dirac_kahler_lagrangian(
    g_inv: np.ndarray,
    phi: complex,
    dphi: np.ndarray,
    omega: np.ndarray | None,
    domega: np.ndarray | None,
    zeta: np.ndarray | None,
    dzeta: np.ndarray | None,
    gamma: np.ndarray,
    ricci_scalar: float,
    alpha: float,
    beta: float,
    m_sq: float = 0.0,
    xi: float = 0.0,
) -> float:
    """Closed-form low-coupling GQRE Lagrangian of [P1] Eq. (45)-(46).

    For `alpha, beta -> 0`, the GQRE action `L = -Tr_F ln Theta` for a general
    Dirac-Kahler field `|Phi> = phi + omega + zeta` expands to

        L = 3 beta R
            - alpha <Phi| D gtilde^{-1} D |Phi>
            - alpha (m^2 + xi R) (|phi|^2 + omegabar^mu omega_mu + zetabar^{mu nu} zeta_{mu nu}),

    where `<Phi| D gtilde^{-1} D |Phi>` sums the degree-0, degree-1, and
    degree-2 kinetic norms

        |delta omega|^2
        + g^{mu nu} (d_mu phibar + (delta zetabar)_mu) (d_nu phi + (delta zeta)_nu)
        + g^{mu rho} g^{nu sig} (d omega)_{mu nu}^* (d omega)_{rho sig},

    matching the full-tensor contraction of [P1] Eq. (30), (45)-(46).
    This function computes Eq. (45)-(46) directly from the field inner products
    (without building `matter_blocks` or `theta_sectors`) so it serves as an
    independent external reference for the general `(phi, omega, zeta)` branch.
    """
    g_inv = np.asarray(g_inv, dtype=float)
    d = g_inv.shape[0]
    dphi_arr = np.asarray(dphi, dtype=complex)
    U = float(m_sq) + float(xi) * float(ricci_scalar)

    if omega is not None:
        omega_arr = np.asarray(omega, dtype=complex)
        domega_arr = np.asarray(domega, dtype=complex)
        nabla_omega = covariant_derivative_1form(omega_arr, domega_arr, gamma)
        zero_form = -np.einsum("mn,mn->", g_inv, nabla_omega)
        two_form = exterior_derivative_1form(omega_arr, domega_arr)
        norm_omega = float(np.einsum("mn,m,n->", g_inv, np.conj(omega_arr), omega_arr).real)
        norm_domega = float(
            np.einsum("mr,ns,mn,rs->", g_inv, g_inv, np.conj(two_form), two_form).real
        )
    else:
        zero_form = 0.0j
        norm_omega = 0.0
        norm_domega = 0.0

    one_form = dphi_arr.copy()
    if zeta is not None:
        zeta_arr = np.asarray(zeta, dtype=complex)
        dzeta_arr = np.asarray(dzeta, dtype=complex)
        one_form = one_form + codifferential_2form(zeta_arr, dzeta_arr, gamma, g_inv)
        norm_zeta = float(
            np.einsum("mr,ns,mn,rs->", g_inv, g_inv, np.conj(zeta_arr), zeta_arr).real
        )
    else:
        norm_zeta = 0.0

    norm_one = float(np.einsum("mn,m,n->", g_inv, np.conj(one_form), one_form).real)
    kinetic = float(abs(zero_form) ** 2) + norm_one + norm_domega
    mass = U * (float(abs(phi) ** 2) + norm_omega + norm_zeta)
    return 3.0 * float(beta) * float(ricci_scalar) - float(alpha) * (kinetic + mass)
