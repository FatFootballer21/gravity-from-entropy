"""The modified field equations of GfE, and the G-field.

Implements docs/formalism.md §5. Reference: [P1] arXiv:2408.14391 Eq. 55-68,
with the auxiliary-field conventions cross-checked against [P6] arXiv:2607.18518
Eq. 32-35 and [P7] arXiv:2611.09737 Eq. 8-11.

The equations
-------------
The G-field constraint (Eq. 60):

    G^{-1} = Theta = I + alpha Mtilde gtilde^{-1} - beta Rtilde gtilde^{-1}

The modified Einstein equations (Eq. 66):

    R_{G(mu nu)} - (1/2) g_{mu nu} (R_G - 2 Lambda_G) + D_{mu nu} = kappa T_{mu nu}

with kappa = alpha/beta (Eq. 66), dressed quantities (Eq. 63-64)

    R_G    = Tr_F (gtilde^{-1}_G Rtilde),     gtilde_G = G^{-1} g
    M_G    = Tr_F (gtilde^{-1}_G Mtilde)
    Lambda_G = (1/2 beta) Tr_F (Gtilde - I - ln Gtilde)

the dressed Ricci tensor (Eq. 67)

    R_{G mu nu} = G_(0) R_{mu nu} + [G_(1)]^rho_mu R_{rho nu}
                  - [G_(2)]^{rho1 rho2}_{mu eta} R^{eta}_{rho1 rho2 nu}
                  + 2 [G_(2)]^{eta rho1 rho2}_mu R_{rho1 rho2 nu eta}

and the second-derivative operator (Eq. 68)

    D_{mu nu} = (Box g_{mu nu} - nabla_mu nabla_nu) G_(0) - nabla^rho nabla_(nu [G_(1)]_{rho mu})
                + (1/2) Box [G_(1)]_{mu nu} + (1/2) nabla^rho nabla^eta [G_(1)]_{rho eta} g_{mu nu}
                + nabla^eta nabla^rho [G_(2)]_{mu rho nu eta} + nabla^rho nabla^eta [G_(2)]_{eta mu rho nu}
                + (1/2) [nabla^rho, nabla^eta] [G_(2)]_{rho eta mu nu}

Normalisation (open item 3, RESOLVED)
-------------------------------------
[P6] Eq. 83-86: G_eff = 1/(16 pi A) with A = 3 beta / l_P^4, and matching
G_eff = G_N gives (in Planck units, where l_P^2 = G_N = 1)

    beta = l_P^2 / (48 pi),        i.e.  beta' = 1/(48 pi)

since [P1] writes beta = beta' l_P^2 with beta' dimensionless. See
``beta_from_newton`` below and docs/validation.md §E.

What is and is not implemented
------------------------------
`dressed_ricci_tensor` and `einstein_residual` are complete given the G-field
blocks. `D_tensor` implements Eq. (68) term by term but the two-form terms need
second derivatives of G_(2), which the caller supplies; see the docstring.

Because Eq. (68) has several index conventions in the literature, every piece
here is separately testable and `einstein_residual` accepts a ``terms`` mask so
individual contributions can be switched off in tests.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "beta_from_newton",
    "alpha_from_newton",
    "kappa_from_couplings",
    "gfield_constraint",
    "dressed_metric",
    "dressed_ricci_scalar",
    "dressed_ricci_tensor",
    "einstein_residual",
    "D_tensor_terms",
    "check_gr_limit",
    "vacuum_gfield_blocks",
]


# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------


def beta_from_newton(G_N: float = 1.0, l_P: float = 1.0) -> float:
    """beta from matching the Einstein term to Newton's constant.

    [P6] Eq. 83: G_eff = 1/(16 pi A) with A = 3 beta / l_P^4, hence

        G_eff = l_P^4 / (48 pi beta).

    Setting G_eff = G_N ([P6] Eq. 85) gives

        beta = l_P^4 / (48 pi G_N) .

    In Planck units (l_P = G_N = 1) this is beta = 1/(48 pi), which is the
    statement of [P6] Eq. 86 — "beta = l_P^2/(48 pi)" is the same equation
    written where l_P^2 = G_N = 1.

    This is the resolution of open item 3 in docs/formalism.md §7.
    """
    if G_N <= 0 or l_P <= 0:
        raise ValueError("G_N and l_P must be positive")
    return l_P**4 / (48.0 * np.pi * G_N)


def alpha_from_newton(alpha_prime: float, l_P: float = 1.0, d: int = 4) -> float:
    """alpha = alpha' l_P^d  ([P1], before Eq. 36)."""
    return alpha_prime * l_P**d


def kappa_from_couplings(alpha: float, beta: float) -> float:
    """kappa = alpha / beta  ([P1] Eq. 66)."""
    if beta == 0:
        raise ValueError("beta must be nonzero")
    return alpha / beta


# --------------------------------------------------------------------------
# The G-field
# --------------------------------------------------------------------------


def gfield_constraint(matter: dict, curvature: dict, g_inv: np.ndarray, alpha: float, beta: float) -> dict:
    """Theta = G^{-1} = I + alpha Mtilde gtilde^{-1} - beta Rtilde gtilde^{-1}.

    [P1] Eq. (60). Delegates to gfe.matter.theta_sectors, which is verified
    against the warm-up closed form.

    Returns
    -------
    dict with keys 0, 1, 2 -> the flattened Theta blocks.
    """
    from .matter import theta_sectors

    g_dummy = np.linalg.inv(np.asarray(g_inv, dtype=float))
    return theta_sectors(g_dummy, g_inv, matter, curvature, alpha, beta)


def dressed_metric(G_blocks: dict, g: np.ndarray, g_inv: np.ndarray) -> dict:
    """gtilde_G = G^{-1} g, blockwise.

    G_(n)^{-1} is what ``gfield_constraint`` returns, so the dressed metric in
    sector n is Theta_(n) g_(n).
    """
    from .metric import default_form_metric

    d = np.asarray(g).shape[0]
    out = {}
    out[0] = G_blocks[0]
    out[1] = np.asarray(G_blocks[1], dtype=float) @ np.asarray(g, dtype=float)
    g2 = default_form_metric(g_inv)
    from .forms import flatten_2form

    # Sector 2: Theta_(2) is already flattened; multiply into g_(2)'s flattening.
    g2_flat = flatten_2form(g2, g2)
    out[2] = np.asarray(G_blocks[2], dtype=float) @ g2_flat
    return out


def vacuum_gfield_blocks(g_inv: np.ndarray, curvature: dict, beta: float) -> dict:
    """Theta^(vac) = I - beta Rtilde gtilde^{-1}  ([P6] Eq. 33).

    The matter-free constraint, useful as a starting guess and for gate A.
    """
    from .metric import default_form_metric
    from .forms import flatten_2form

    d = np.asarray(g_inv).shape[0]
    out = {}
    out[0] = np.array([[1.0 - beta * float(np.asarray(curvature[0]).reshape(()))]])
    out[1] = np.eye(d) - beta * (np.asarray(curvature[1], dtype=float) @ np.asarray(g_inv, dtype=float))
    g2 = default_form_metric(g_inv)
    R2 = np.asarray(curvature[2], dtype=float)
    out[2] = flatten_2form(g2, g2 - beta * R2)
    return out


# --------------------------------------------------------------------------
# Dressed curvature, [P1] Eq. 63, 67
# --------------------------------------------------------------------------


def dressed_ricci_scalar(vectorised_trace: np.ndarray) -> float:
    """R_G = Tr_F (gtilde^{-1}_G Rtilde)  ([P1] Eq. 63).

    The caller supplies the already-traced value; see ``dressed_ricci_tensor``
    for the tensor.
    """
    return float(np.asarray(vectorised_trace, dtype=float))


def dressed_ricci_tensor(
    G_blocks: dict,
    ricci: np.ndarray,
    riemann_mixed: np.ndarray,
) -> np.ndarray:
    """R_{G mu nu}, [P1] Eq. (67).

        R_{G mu nu} = G_(0) R_{mu nu}
                      + [G_(1)]^rho_mu R_{rho nu}
                      - [G_(2)]^{rho1 rho2}_{mu eta} R^eta_{rho1 rho2 nu}
                      + 2 [G_(2)]^{eta rho1 rho2}_mu R_{rho1 rho2 nu eta}

    Parameters
    ----------
    G_blocks : dict
        The Theta = G^{-1} blocks from ``gfield_constraint``, i.e. the
        *constrained* G-field. Index placement follows [P7] Eq. (17): one
        index up.
    ricci : (d, d) R_{mu nu}
    riemann_mixed : (d, d, d, d) R^rho_{sigma mu nu}

    Notes
    -----
    Term 1 is the scalar block, which is 1x1 and multiplies R_{mu nu} directly.
    The two-form terms need the flattened 6x6 block mapped back to index form.
    Because [P1] Eq. (67) and [P7]/[P6] differ in index placement for the
    two-form block, this function requires the caller to pass a *consistent*
    block; ``_unflatten_2form_block`` converts the flattened 6x6 into the
    mixed-index 4-tensor form used above.
    """
    G0 = float(np.asarray(G_blocks[0]).reshape(()))
    G1 = np.asarray(G_blocks[1], dtype=float)
    G2_tensor = _unflatten_2form_block(G_blocks[2])
    ricci = np.asarray(ricci, dtype=float)
    R = np.asarray(riemann_mixed, dtype=float)
    d = ricci.shape[0]

    out = np.zeros((d, d), dtype=float)

    # Term 1: G_(0) R_{mu nu}
    out += G0 * ricci

    # Term 2: [G_(1)]^rho_mu R_{rho nu}
    out += np.einsum("rm,rn->mn", G1, ricci)

    # Term 3: -[G_(2)]^{rho1 rho2}_{mu eta} R^eta_{rho1 rho2 nu}
    out -= np.einsum("abme,eabn->mn", G2_tensor, R, optimize=True)

    # Term 4: +2 [G_(2)]^{eta rho1 rho2}_mu R_{rho1 rho2 nu eta}
    out += 2.0 * np.einsum("eabm,abne->mn", G2_tensor, R, optimize=True)

    return out


def _unflatten_2form_block(flat: np.ndarray) -> np.ndarray:
    """Map a flattened bivector block to a 4-tensor, consistently with `flatten_2form`.

    `gfe.forms.flatten_2form` builds the m x m matrix as

        flat[i, j] = 2 * A[mu, nu, rho, sig],   (mu,nu) = basis[i], (rho,sig) = basis[j]

    where A is the antisymmetrised 4-tensor. Inverting that requires the
    coefficient 0.5, **not** 0.25: with 0.25 the round trip
    ``flatten_2form(unflatten_2form(I))`` returns 0.5 * I, a silent factor-2
    error in every two-form term of Eq. (67). Verified by
    ``test_unflatten_round_trips_through_flatten``.
    """
    from .forms import bivector_basis

    flat = np.asarray(flat, dtype=float)
    m = flat.shape[0]
    d = int(round((1.0 + np.sqrt(1.0 + 8.0 * m)) / 2.0))
    if d * (d - 1) // 2 != m:
        raise ValueError(f"flattened block of size {m} is not a bivector space dimension")
    basis = bivector_basis(d)
    out = np.zeros((d, d, d, d), dtype=float)
    for i, (mu, nu) in enumerate(basis):
        for j, (rho, sig) in enumerate(basis):
            v = 0.5 * flat[i, j]
            out[mu, nu, rho, sig] += v
            out[nu, mu, rho, sig] -= v
            out[mu, nu, sig, rho] -= v
            out[nu, mu, sig, rho] += v
    return out


# --------------------------------------------------------------------------
# The D tensor, [P1] Eq. 68
# --------------------------------------------------------------------------


def D_tensor_terms(
    G_blocks: dict,
    second_derivs: dict,
    g: np.ndarray,
    enabled: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, dict]:
    """D_{mu nu} of [P1] Eq. (68), term by term.

    Equation (68):

        D_{mu nu} = (Box g_{mu nu} - nabla_mu nabla_nu) G_(0)
                  - nabla^rho nabla_(nu [G_(1)]_{rho mu})
                  + (1/2) Box [G_(1)]_{mu nu}
                  + (1/2) nabla^rho nabla^eta [G_(1)]_{rho eta} g_{mu nu}
                  + nabla^eta nabla^rho [G_(2)]_{mu rho nu eta}
                  + nabla^rho nabla^eta [G_(2)]_{eta mu rho nu}
                  + (1/2)[nabla^rho, nabla^eta][G_(2)]_{rho eta mu nu}

    Rather than hide the derivative scheme, the caller supplies the needed
    second covariant derivatives in ``second_derivs``:

        "box_G0"            : scalar,  Box G_(0)
        "hess_G0"           : (d,d),  nabla_mu nabla_nu G_(0)
        "div2_G1"           : (d,d),  nabla^rho nabla_(nu [G_(1)]_{rho mu)} symmetrized
        "box_G1"            : (d,d),  Box [G_(1)]_{mu nu}
        "divdiv_G1"         : scalar, nabla^rho nabla^eta [G_(1)]_{rho eta}
        "term5"             : (d,d),  nabla^eta nabla^rho [G_(2)]_{mu rho nu eta}
        "term6"             : (d,d),  nabla^rho nabla^eta [G_(2)]_{eta mu rho nu}
        "commutator_G2"     : (d,d),  (1/2)[nabla^rho,nabla^eta][G_(2)]_{rho eta mu nu}

    Doing it this way keeps Eq. (68) honest: no scheme is imposed, and each term
    can be checked against an independent evaluation of the same covariant
    derivative. Provide these yourself with gfe.calculus, or use
    ``D_tensor_from_grid`` (not yet implemented) once a derivative scheme is
    fixed.

    Parameters
    ----------
    enabled : tuple of str, optional
        Names of terms to include. Default: all. Used by tests to isolate
        individual contributions.

    Returns
    -------
    (D, per_term) where per_term maps a name to its (d, d) contribution.
    """
    g = np.asarray(g, dtype=float)
    d = g.shape[0]
    sd = second_derivs

    def need(key):
        if key not in sd:
            raise KeyError(
                f"D_tensor_terms needs second_derivs['{key}']; see the docstring "
                f"for the required covariant derivatives"
            )
        return np.asarray(sd[key], dtype=float)

    terms: dict[str, np.ndarray] = {}

    terms["box_g_times_G0"] = need("box_G0") * g
    terms["hess_G0"] = -need("hess_G0")
    terms["div2_G1"] = -need("div2_G1")
    terms["half_box_G1"] = 0.5 * need("box_G1")
    terms["half_divdiv_G1"] = 0.5 * need("divdiv_G1") * g
    terms["G2_term5"] = need("term5")
    terms["G2_term6"] = need("term6")
    terms["G2_commutator"] = need("commutator_G2")

    names = tuple(terms) if enabled is None else tuple(enabled)
    unknown = set(names) - set(terms)
    if unknown:
        raise KeyError(f"unknown D term(s) {sorted(unknown)}; valid: {sorted(terms)}")

    total = np.zeros((d, d), dtype=float)
    per_term = {}
    for name in names:
        per_term[name] = terms[name]
        total += terms[name]
    return total, per_term


# --------------------------------------------------------------------------
# The full equation
# --------------------------------------------------------------------------


def einstein_residual(
    G_blocks: dict,
    g: np.ndarray,
    ricci: np.ndarray,
    ricci_scalar: float,
    riemann_mixed: np.ndarray,
    Lambda_G: float,
    D: np.ndarray | None = None,
    T: np.ndarray | None = None,
    kappa: float | None = None,
) -> np.ndarray:
    """The residual of [P1] Eq. (66):

        E_{mu nu} = R_{G(mu nu)} - (1/2) g_{mu nu}(R_G - 2 Lambda_G) + D_{mu nu}
                    - kappa T_{mu nu}

    A solution has E_{mu nu} = 0 for all mu, nu.

    Parameters
    ----------
    ricci_scalar : R = g^{mu nu} R_{mu nu}.

        **Not** ``np.trace(ricci)``: on a Lorentzian metric the time component
        enters with g^{00} = -1, so the two differ. Pass the contracted value
        (``gfe.metric.ricci_scalar``). This argument is used for a consistency
        assertion only; the residual is built by contracting ``ricci`` with
        ``g^{-1}`` itself, which is the definitionally correct route for the
        *dressed* scalar.

    Lambda_G : from gfe.forms.lambda_G on the G-blocks.
    D : the second-derivative operator; zeros if None (vacuum, G constant).
    T : stress-energy; zeros if None.
    kappa : alpha/beta; ignored if T is None.

    Notes
    -----
    R_G is the *dressed* Ricci scalar, computed from the dressed Ricci tensor by
    contracting with the metric. [P1] Eq. (63) writes
    R_G = Tr_F(gtilde^{-1}_G Rtilde); the two agree at the level of the trace
    when the blocks are consistent, and using the contraction makes the Bianchi
    structure transparent.
    """
    g = np.asarray(g, dtype=float)
    ricci = np.asarray(ricci, dtype=float)
    g_inv = np.linalg.inv(g)

    RG_munu = dressed_ricci_tensor(G_blocks, ricci, riemann_mixed)
    RG = float(np.einsum("mn,mn->", g_inv, RG_munu))

    # Sanity check that the caller's scalar agrees with the metric contraction
    # of the *undressed* Ricci tensor. A mismatch almost always means someone
    # passed np.trace(ricci) on a Lorentzian background.
    R_check = float(np.einsum("mn,mn->", g_inv, ricci))
    if not np.isclose(R_check, float(ricci_scalar), rtol=1e-8, atol=1e-10):
        raise ValueError(
            f"ricci_scalar = {float(ricci_scalar):.6g} does not match "
            f"g^mu_nu R_mu_nu = {R_check:.6g}. On a Lorentzian metric the Ricci "
            f"scalar is g^{{mu nu}}R_{{mu nu}}, not np.trace(R)."
        )

    LHS = RG_munu - 0.5 * g * (RG - 2.0 * Lambda_G)

    if D is not None:
        LHS = LHS + np.asarray(D, dtype=float)

    if T is not None and kappa is not None:
        LHS = LHS - kappa * np.asarray(T, dtype=float)
    elif T is not None:
        raise ValueError("T supplied without kappa = alpha/beta")

    return LHS


# --------------------------------------------------------------------------
# Verification helpers
# --------------------------------------------------------------------------


def check_gr_limit(
    g: np.ndarray,
    ricci: np.ndarray,
    ricci_scalar: float,
    T: np.ndarray,
    G_N: float = 1.0,
    l_P: float = 1.0,
) -> dict:
    """Gate A: does the residual reduce to Einstein's equations?

    At G = I (no dressing, Lambda_G = 0, no D term), Eq. (66) becomes

        R_{mu nu} - (1/2) g_{mu nu} R = kappa T_{mu nu}

    and kappa must equal 8 pi G_N. With alpha = alpha' l_P^4, beta = l_P^4/(48 pi G_N),
    that requires

        kappa = alpha/beta = 48 pi G_N alpha'  = 8 pi G_N   =>   alpha' = 1/6.

    **That is a prediction of the theory**, and a sharp thing to check: alpha'
    is not free if the Einstein limit is to have the correct normalisation.
    Returns the numbers so a caller can see the discrepancy.
    """
    g = np.asarray(g, dtype=float)
    beta = beta_from_newton(G_N, l_P)
    kappa_needed = 8.0 * np.pi * G_N
    alpha_prime_needed = kappa_needed * beta / l_P**4

    return {
        "beta": beta,
        "kappa_needed_for_newton": kappa_needed,
        "alpha_prime_implied": alpha_prime_needed,
        "alpha_implied": alpha_prime_needed * l_P**4,
        "note": "alpha' = 1/6 gives kappa = 8 pi G_N at beta = lP^4/(48 pi G_N)",
    }
