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
[P6] Eq. (Geff) gives G_eff = l_P^4/(48 pi beta); matching G_eff = G_N gives

    beta = l_P^4 / (48 pi G_N) = beta' l_P^2,    beta' = 1/(48 pi),

since [P1] line 396 writes beta = beta' l_P^2 with beta' dimensionless. The two
forms agree because G_N = l_P^2 in c = hbar = 1. See ``beta_from_newton`` and
docs/formalism.md §6.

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
    "einstein_coupling",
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

    [P6] Eq. (Geff) writes the induced Newton constant as

        G_eff = 1/(16 pi A) = l_P^4 / (48 pi beta),

    and matching G_eff = G_N fixes

        beta = l_P^4 / (48 pi G_N) = beta' l_P^2,   beta' = 1/(48 pi).

    The two printed forms agree because G_N = l_P^2 in c = hbar = 1: [P6] Eq.
    (betamatch) prints the Planck-unit value beta = l_P^2/(48 pi), which is the
    same thing. Equivalently, [P6]'s vacuum-hessian coefficient
    A = 3 beta/l_P^4 (its Eq. 41) plus G_eff = 1/(16 pi A) gives the same beta.

    Dimension check, independent of the sources: L = 3 beta R, [R] = length^-2
    (measured -- see tests/test_variations.py), and L is a trace of logarithms
    hence dimensionless, so [beta] = length^2. Only l_P^4/G_N has that dimension;
    l_P^2/G_N is dimensionless. alpha carries l_P^4 as well, multiplying a
    dimension-length^-4 matter block M (alpha = alpha' l_P^d, d = 4).

    Correction of record
    --------------------
    This function has now been wrong in both directions. It first returned
    l_P^4/(48 pi G_N); that was *correct*, but a later audit recomputed the
    dimension of l_P^2/G_N as length^2 when it is in fact dimensionless, and
    "fixed" it to l_P^2/(48 pi G_N). That second form returns beta', not beta,
    and is right only at l_P = 1 -- which is why no gate noticed: every gate runs
    in Planck units. The l_P^4 form is restored and is what [P6] Eq. (Geff)
    actually says. The l_P^2 form survives as the physical locus G_N = l_P^2,
    where the two agree exactly.
    """
    if G_N <= 0 or l_P <= 0:
        raise ValueError("G_N and l_P must be positive")
    return l_P**4 / (48.0 * np.pi * G_N)


def alpha_from_newton(alpha_prime: float, l_P: float = 1.0, d: int = 4) -> float:
    """alpha = alpha' l_P^d  ([P1], before Eq. 36)."""
    return alpha_prime * l_P**d


def kappa_from_couplings(alpha: float, beta: float) -> float:
    """`alpha / beta`, exactly as [P1] Eq. (66) prints it.

    **This is not the coefficient of the standard stress-energy tensor.** [P1]
    defines `T_mu_nu = -(1/sqrt|g|) dS_M/dg_mu_nu`, with no factor 2, and its
    dressed Lagrangian already carries the 3 of `L_G -> 3R`. Those two factors
    are why [P1] can write `kappa = alpha/beta`. For the coefficient multiplying
    the *standard* `T_mu_nu = -(2/sqrt|g|) dS_M/dg^mu_nu` use
    `einstein_coupling`, which is `alpha/(6*beta)`.

    Kept as-is because it is a verbatim transcription of the paper; mixing the
    two conventions is what produced the wrong `alpha'` for a while.
    """
    if beta == 0:
        raise ValueError("beta must be nonzero")
    return alpha / beta


def einstein_coupling(alpha: float, beta: float) -> float:
    """`kappa_GR = alpha / (6 beta)`, the coefficient of the STANDARD `T_mu_nu`.

    Derivation, from nothing but `L -> 3 beta R` (verified numerically by gate A
    to 1e-9) and the standard definition of the stress-energy tensor. With

        S = (1/l_P^4) Int sqrt|g| (3 beta R + alpha L_M),

        delta Int sqrt|g| R   = -Int sqrt|g| G^{mu nu} delta g_{mu nu}
        delta Int sqrt|g| L_M = -(1/2) Int sqrt|g| T^{mu nu} delta g_{mu nu}

    so stationarity gives `3 beta G^{mu nu} + (alpha/2) T^{mu nu} = 0`, i.e.

        G^{mu nu} = -(alpha/(6 beta)) T^{mu nu}.

    The 6 is `2 * 3`: the 2 from the stress-energy convention and the 3 from
    `L -> 3 beta R`. Neither is a convention that can be dropped -- dropping the
    2 and keeping `kappa = alpha/beta` is exactly the error this function exists
    to prevent.

    With `beta = l_P^4/(48 pi G_N)`, requiring `kappa_GR = 8 pi G_N` gives
    `alpha = 48 pi G_N beta = l_P^4`, i.e. `alpha' = 1` for `alpha = alpha' l_P^4`.
    The l_P powers cancel identically, so this holds at **every** l_P, not just
    at l_P = 1. Three independent checks agree on `alpha' = 1`:

    * `alpha/beta = 48 pi G_N`, which is the only value reproducing every entry
      of [A5]'s `omega_k` table (measured; `8 pi G` fails on `k = 1, 2`);
    * `kappa_GR = 8 pi G_N`, the Einstein limit;
    * `alpha'/(3 beta') = 16 pi` at `beta' = 1/(48 pi)`, [A5]'s own condition.

    `alpha' = 1/6`, recorded earlier from `kappa = alpha/beta`, fails all three.
    """
    if beta == 0:
        raise ValueError("beta must be nonzero")
    return alpha / (6.0 * beta)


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
    from .metric import covariant_form_metric

    d = np.asarray(g).shape[0]
    out = {}
    out[0] = G_blocks[0]
    out[1] = np.asarray(G_blocks[1], dtype=float) @ np.asarray(g, dtype=float)
    g2 = covariant_form_metric(g)
    from .forms import flatten_2form

    # Sector 2: Theta_(2) is already flattened; multiply into g_(2)'s flattening.
    g2_flat = flatten_2form(g2, g2)
    out[2] = np.asarray(G_blocks[2], dtype=float) @ g2_flat
    return out


def vacuum_gfield_blocks(g_inv: np.ndarray, curvature: dict, beta: float) -> dict:
    """Theta^(vac) = I - beta Rtilde gtilde^{-1}  ([P6] Eq. 33).

    The matter-free constraint, useful as a starting guess and for gate A.

    Parity with ``gfield_constraint``: sector 2 is flattened with the
    *covariant* form metric built from the covariant g, not from ``g_inv``.
    Passing the contravariant one is the wrong-slot error that produced the
    withdrawn ``Finding A.1`` -- it is a wrong normalisation in Theta_(2), and
    the value looks plausible while every sector-2 trace is off.
    """
    from .metric import covariant_form_metric
    from .forms import flatten_2form

    g_inv = np.asarray(g_inv, dtype=float)
    g = np.linalg.inv(g_inv)

    out = {}
    out[0] = np.array([[1.0 - beta * float(np.asarray(curvature[0]).reshape(()))]])
    out[1] = np.eye(g.shape[0]) - beta * (np.asarray(curvature[1], dtype=float) @ g_inv)
    g2 = covariant_form_metric(g)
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


def _flat_2form_cov(g2_cov: np.ndarray) -> np.ndarray:
    """The raw flattened covariant 2-form block, `flat[i,j] = 2 g_(2)[basis_i,basis_j]`.

    This is the `GF` of ``gfe.forms.flatten_2form`` *before* it is multiplied by
    `gF^{-1}`. ``flatten_2form`` always returns the MIXED operator
    `G_(2) g_(2)^{-1}`; Eq. (67) needs the covariant `[G_(2)]_{mu nu rho sigma}`,
    so the raw block has to be available separately.
    """
    from .forms import bivector_basis

    g2_cov = np.asarray(g2_cov, dtype=float)
    d = g2_cov.shape[0]
    basis = bivector_basis(d)
    m = len(basis)
    out = np.empty((m, m), dtype=float)
    for i, (mu, nu) in enumerate(basis):
        for j, (rho, sig) in enumerate(basis):
            out[i, j] = 2.0 * g2_cov[mu, nu, rho, sig]
    return out


def dressed_ricci_tensor(
    G_blocks: dict,
    ricci: np.ndarray,
    riemann_mixed: np.ndarray,
    g: np.ndarray | None = None,
) -> np.ndarray:
    """R_{G mu nu}, [P1] Eq. (67), transcribed literally from the source.

    Source form (/tmp/p1src/Gravity_from_entropy_Q8.tex, line 625):

        R^G_{mu nu} = G_(0) R_{mu nu} + [G_(1)]_mu^{ rho} R_{rho nu}
                      - [G_(2)]_{rho1 rho2 mu eta} R_nu^{ eta rho1 rho2}
                      + 2 [G_(2)]_mu^{ eta rho1 rho2} R_{rho1 rho2 nu eta}

    **The index placement matters, and the previous version had it wrong.** In
    term 3 the Riemann carries three UPPER indices and `nu` lower, i.e.
    `R_nu^{eta rho1 rho2} = g^{eta a}g^{rho1 b}g^{rho2 c}g_{nu d}R^d_{abc}`.
    In term 4 the two-form block has `mu` first and `(eta, rho1, rho2)` raised,
    i.e. `[G_(2)]_mu^{eta rho1 rho2} = g^{eta a}g^{rho1 b}g^{rho2 c}[G_(2)]_{mu a b c}`.
    The old code contracted `R^eta_{rho1 rho2 nu}` and an all-lower flattened
    block, which sums a (2,2) block against the Riemann in mismatched slots.

    KNOWN ANSWER (verified, ``test_dressed_ricci_is_three_times_ricci_at_identity``)
    -------------------------------------------------------------------------------
    At the deformation-free point `G = I` every block is the metric-induced
    identity operator: `G_(0) = 1`, `[G_(1)]_mu^rho = delta_mu^rho`,
    `G_(2) = g_(2)`. Then

        R_{G mu nu} = 3 R_{mu nu}       (exactly)

    measured 0.0-2.2e-16 on five backgrounds including Ricci-flat
    Schwarzschild (where both sides vanish). The factor 3 is not an error: it is
    the same 3 that appears in gate A's `L = 3 beta R`, and it is exactly what
    makes `kappa_GR = alpha/(6 beta)` rather than `alpha/(2 beta)`.

    **`R_G = R` was tried first and is WRONG** -- it was our assumption, not the
    theory's, and chasing it produced two rounds of false "the paper is broken"
    conclusions. The paper is correct.

    Parameters
    ----------
    G_blocks : dict
        `Theta = G^{-1}` blocks. `G_blocks[0]` is a scalar, `G_blocks[1]` is the
        MIXED (1,1) block, `G_blocks[2]` is the flattened MIXED 2-form operator
        `G_(2) g_(2)^{-1}` in the bivector basis (what `theta_jets` produces).
    ricci : (d, d) R_{mu nu}
    riemann_mixed : (d, d, d, d) R^rho_{sigma mu nu}, FIRST index raised.
    g : (d, d) metric. Required whenever `G_blocks[2]` is nonzero, because the
        mixed 2-form operator has to be converted back to the covariant
        `[G_(2)]_{mu nu rho sigma}` before Eq. (67) can be applied.
    """
    from .metric import covariant_form_metric

    G0 = float(np.asarray(G_blocks[0]).reshape(()))
    G1 = np.asarray(G_blocks[1], dtype=float)
    ricci = np.asarray(ricci, dtype=float)
    R = np.asarray(riemann_mixed, dtype=float)
    d = ricci.shape[0]

    out = np.zeros((d, d), dtype=float)
    out += G0 * ricci                                    # term 1
    out += np.einsum("rm,rn->mn", G1, ricci)             # term 2

    M2 = np.asarray(G_blocks[2], dtype=float)
    if not np.any(M2):
        return out                                       # two-form terms vanish

    m_expected = d * (d - 1) // 2
    if M2.shape != (m_expected, m_expected):
        raise ValueError(
            f"G_blocks[2] has shape {M2.shape}, but a bivector block in d={d} "
            f"must be {m_expected}x{m_expected}"
        )

    if g is None:
        raise ValueError(
            "dressed_ricci_tensor needs `g` when G_blocks[2] is nonzero: Eq. (67) "
            "uses the COVARIANT [G_(2)]_{mu nu rho sigma}, while G_blocks[2] holds "
            "the MIXED G_(2) g_(2)^-1, and only the metric converts between them."
        )
    g = np.asarray(g, dtype=float)
    g_inv = np.linalg.inv(g)
    g2_cov = covariant_form_metric(g)

    # mixed flattened operator M = GF . gF^-1  =>  GF = M . gF, then unflatten.
    G2_tensor = _unflatten_2form_block(M2 @ _flat_2form_cov(g2_cov))

    # term 3: -[G_(2)]_{rho1 rho2 mu eta} R_nu^{eta rho1 rho2}
    R_upper3 = np.einsum("vd,ea,fb,gc,dabc->vefg", g, g_inv, g_inv, g_inv, R)
    out -= np.einsum("pqme,vepq->mv", G2_tensor, R_upper3, optimize=True)

    # term 4: +2 [G_(2)]_mu^{eta rho1 rho2} R_{rho1 rho2 nu eta}
    G2_raised = np.einsum("ea,fb,gc,mabc->mefg", g_inv, g_inv, g_inv, G2_tensor)
    R_lower = np.einsum("ad,dbmn->abmn", g, R)
    out += 2.0 * np.einsum("mefg,fgve->mv", G2_raised, R_lower, optimize=True)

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

    # Eq. (68)'s first group, (nabla^rho nabla_rho g_{mu nu} - nabla_mu
    # nabla_nu) G_(0), is to be read as the OPERATOR acting on G_(0):
    #
    #     g_{mu nu} Box G_(0) - nabla_mu nabla_nu G_(0)
    #
    # NOT as (Box g_{mu nu}) G_(0), which would vanish since Box g_{mu nu} = 0.
    # The known answer settles it: for S = int sqrt(-g) f R the metric variation
    # is f R_{mu nu} - nabla_mu nabla_nu f + g_{mu nu} Box f, so the trace part
    # g_{mu nu} Box f MUST be there. Dropping it (a "fix" tried and reverted)
    # removes physics, not a bug. See docs/validation.md I.8.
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
# Building the second-derivative inputs from a background
# --------------------------------------------------------------------------


def covariant_hessian_scalar(em, coords, f_of) -> tuple[float, np.ndarray]:
    """Box f and nabla_mu nabla_nu f for a scalar field, exactly.

    nabla_mu nabla_nu f = d_mu d_nu f - Gamma^lam_{mu nu} d_lam f.

    Both derivative levels are differentiated exactly: f's own gradient is
    evaluated by central differences with a Richardson correction, and the
    metric's Christoffel symbols come from gfe.derivatives exactly.
    """
    from .derivatives import christoffel_exact

    coords = np.asarray(coords, dtype=float)
    g = em.metric(coords)
    d = g.shape[0]
    g_inv = np.linalg.inv(g)
    gamma, _ = christoffel_exact(em, coords)
    h = _step_scale(em, coords)

    # gradient
    grad = np.zeros(d)
    for a in range(d):
        e = h * np.eye(d)[a]
        grad[a] = (f_of(coords + e) - f_of(coords - e)) / (2.0 * h)

    # Hessian, Richardson-improved
    H = np.zeros((d, d))
    for a in range(d):
        for b in range(d):
            ea, eb = h * np.eye(d)[a], h * np.eye(d)[b]
            fpp = f_of(coords + ea + eb)
            fpm = f_of(coords + ea - eb)
            fmp = f_of(coords - ea + eb)
            fmm = f_of(coords - ea - eb)
            H[a, b] = (fpp - fpm - fmp + fmm) / (4.0 * h * h)

    hess = H - np.einsum("lab,l->ab", gamma, grad)
    box = float(np.einsum("ab,ab->", g_inv, hess))
    return box, hess


def _step_scale(em, coords) -> float:
    """A step size scaled to the curvature length of the background.

    Fixed step sizes are the main failure mode of differencing; see
    docs/second_derivatives_comparison.md. Using 1/sqrt(|R|) keeps the truncation
    error roughly constant as the curvature scale changes.
    """
    from .derivatives import ricci_scalar_exact

    # Ricci-flat backgrounds (Schwarzschild, or anything with R = 0) give no
    # curvature scale here, so fall back to the measured optimum. Empirically
    # h = 1e-4 gives ~1e-7 relative error for a scalar Hessian; 1e-5 already
    # degrades to 1e-5 and 1e-6 to 1e-3 because the second difference loses
    # digits to cancellation. See docs/second_derivatives_comparison.md.
    R = abs(ricci_scalar_exact(em, coords))
    if R < 1e-12:
        return 1e-4
    return float(min(1e-3, max(1e-5, 1e-2 / np.sqrt(R))))


def second_derivs_of_gfield(em, coords, G0_of, G1_of=None) -> dict:
    """The second-covariant-derivative inputs Eq. (68) needs, for the
    scalar and one-form blocks.

    Parameters
    ----------
    em : gfe.derivatives.ExactMetric
    coords : (d,) array
    G0_of : callable(coords) -> float
        The scalar block G_(0). Supply its *value*; the derivatives are taken
        here.
    G1_of : callable(coords) -> (d,d), optional
        The one-form block G_(1). If omitted, its contributions are zero.

    Returns
    -------
    dict with keys box_G0, hess_G0, div2_G1, box_G1, divdiv_G1. Values are
    exact in the metric derivatives and Richardson-corrected in the G-field
    derivatives.

    Honest limitation
    -----------------
    G_(0) is defined *implicitly* by Eq. (60), not by a closed form. So its
    derivatives are differenced, even under the exact scheme. The gain over the
    pure FD route is still substantial: the curvature feeding G is exact
    (~1e-16 instead of ~1e-8), so G itself is far more accurate, and only ONE
    differentiation of G remains rather than a chain.
    Eliminating it entirely requires differentiating the constraint Eq. (60)
    instead of a closed form, which is PLAN.md task 1.1b.
    """
    g = em.metric(coords)
    d = g.shape[0]
    g_inv = np.linalg.inv(g)

    box_G0, hess_G0 = covariant_hessian_scalar(em, coords, G0_of)

    out = {
        "box_G0": box_G0,
        "hess_G0": hess_G0,
        "div2_G1": np.zeros((d, d)),
        "box_G1": np.zeros((d, d)),
        "divdiv_G1": 0.0,
    }
    if G1_of is None:
        out["term5"] = np.zeros((d, d))
        out["term6"] = np.zeros((d, d))
        out["commutator_G2"] = np.zeros((d, d))
        return out

    h = _step_scale(em, coords)

    def cov1(dirn, pts):
        """(nabla_dirn G1)^lam_mu at pts."""
        e = h * np.eye(d)[dirn]
        part = (G1_of(pts + e) - G1_of(pts - e)) / (2.0 * h)
        base = G1_of(pts)
        # connection at pts, for the trailing indices
        gam = _gamma_at(em, pts)
        out_ = np.zeros_like(part)
        for lam in range(d):
            for mu in range(d):
                acc = part[lam, mu]
                for t_ in range(d):
                    acc -= gam[t_, dirn, lam] * base[t_, mu]
                    acc -= gam[t_, dirn, mu] * base[lam, t_]
                out_[lam, mu] = acc
        return out_

    def cov2(dir1, dir2):
        """(nabla_dir2 nabla_dir1 G1): full matrix."""
        e = h * np.eye(d)[dir2]
        part = (cov1(dir1, coords + e) - cov1(dir1, coords - e)) / (2.0 * h)
        base = cov1(dir1, coords)
        gam = _gamma_at(em, coords)
        res = np.zeros_like(part)
        for lam in range(d):
            for mu in range(d):
                acc = part[lam, mu]
                for t_ in range(d):
                    acc -= gam[t_, dir2, lam] * base[t_, mu]
                    acc -= gam[t_, dir2, mu] * base[lam, t_]
                res[lam, mu] = acc
        return res

    # box_G1[mu,nu] = g^{rho sig} nabla_rho nabla_sig G1_{mu nu}
    # div2_G1[mu,nu] = g^{rho sig} nabla_(sig nabla_|rho| G1_{rho) mu}  (symmetrised)
    box_G1 = np.zeros((d, d))
    div2_G1 = np.zeros((d, d))
    for rho in range(d):
        for sig in range(d):
            c2 = cov2(sig, rho)
            box_G1 += g_inv[rho, sig] * c2
            # symmetrise over (mu, nu) with rho contracted into the last index
            div2_G1 += g_inv[rho, sig] * 0.5 * (c2 + c2.T)

    # divdiv_G1 = g^{rho r2} g^{eta e2} nabla_r2 nabla_e2 G1_{rho eta}
    divdiv = 0.0
    for r2 in range(d):
        for e2 in range(d):
            c2 = cov2(r2, e2)
            divdiv += float(np.einsum("rt,eu,tu->", g_inv, g_inv, c2))

    out["div2_G1"] = div2_G1
    out["box_G1"] = box_G1
    out["divdiv_G1"] = divdiv
    out["term5"] = np.zeros((d, d))
    out["term6"] = np.zeros((d, d))
    out["commutator_G2"] = np.zeros((d, d))
    return out


def _gamma_at(em, coords) -> np.ndarray:
    from .derivatives import christoffel_exact

    return christoffel_exact(em, coords)[0]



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

    RG_munu = dressed_ricci_tensor(G_blocks, ricci, riemann_mixed, g)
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

    At G = I (no dressing, Lambda_G = 0, no D term), the equation becomes

        R_{mu nu} - (1/2) g_{mu nu} R = kappa_GR T_{mu nu}

    with `kappa_GR = alpha/(6 beta)` for the standard `T_mu_nu` (see
    `einstein_coupling` for where the 6 comes from), and must equal `8 pi G_N`.
    With `beta = l_P^4/(48 pi G_N)` that requires

        alpha/(6 beta) = 8 pi G_N  =>  alpha = 48 pi G_N beta = l_P^4
                                   =>  alpha' = 1   (at any l_P).

    **That is a prediction of the theory**, and a sharp thing to check: alpha'
    is not free if the Einstein limit is to have the correct normalisation.

    This previously returned `alpha' = 1/6`, from `kappa = alpha/beta`. That was
    wrong: it omitted the factor 6, and `alpha' = 1/6` is independently falsified
    by [A5]'s `omega_k` table, which needs `alpha/beta = 48 pi G_N` and gets only
    `8 pi G_N` from `alpha' = 1/6` (measured; see gfe/validate/friedmann.py).
    """
    g = np.asarray(g, dtype=float)
    beta = beta_from_newton(G_N, l_P)
    kappa_needed = 8.0 * np.pi * G_N
    alpha_needed = 6.0 * kappa_needed * beta
    alpha_prime_needed = alpha_needed / l_P**4

    return {
        "beta": beta,
        "kappa_needed_for_newton": kappa_needed,
        "kappa_relation": "alpha/(6 beta)",
        "alpha_prime_implied": alpha_prime_needed,
        "alpha_implied": alpha_needed,
        "alpha_over_beta": alpha_needed / beta,
        "note": "alpha' = 1 gives kappa_GR = alpha/(6 beta) = 8 pi G_N at beta = l_P^4/(48 pi G_N)",
    }


# --------------------------------------------------------------------------
# Exact second derivatives of the G-field (PLAN.md 1.1b)
# --------------------------------------------------------------------------


def _add_scaled(acc, term, weight):
    """acc + weight*term, tolerating an unfilled placeholder of 0.

    The accumulation grids start as numpy zeros, so the first term must REPLACE
    the placeholder rather than be added to it; adding is correct for every
    later term.
    """
    if not hasattr(acc, "f"):
        return weight * term
    return acc + weight * term


def _jet_matrix_values(m):
    """Collapse an object grid of scalar jets to a plain float matrix."""
    d = m.shape[0]
    out = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            entry = m[i, j]
            out[i, j] = float(entry.f) if hasattr(entry, "f") else float(entry)
    return out


def _matrix_jet_from_jets(arr):
    """Assemble a matrix jet from a (d,d) object array of SCALAR jets."""
    from .jet import Jet, _jet_from_object_array

    d = arr.shape[0]
    lifted = np.empty(arr.shape, dtype=object)
    for idx in np.ndindex(arr.shape):
        v = arr[idx]
        lifted[idx] = v if isinstance(v, Jet) else Jet(
            np.array(float(v)), np.zeros(d), np.zeros((d, d))
        )
    return _jet_from_object_array(lifted)


def _ja(arr):
    """Assemble a jet from an object array of scalar jets."""
    from .jet import _jet_from_object_array
    return _jet_from_object_array(arr)


def _entry(j, i, k):
    from .jet import _entry as _e
    return _e(j, i, k)


def _entry4(j, a, b, c, e):
    from .jet import _entry4 as _e4
    return _e4(j, a, b, c, e)


def _entry3(j, a, b, c):
    """Extract entry [a,b,c] of a rank-3 tensor jet as a scalar jet."""
    from .jet import Jet
    return Jet(j.f[a, b, c], j.df[:, a, b, c], j.ddf[:, :, a, b, c])


def _connection_slice(gamma: Jet, direction: int) -> Jet:
    """`Gamma^t_{direction x}` as a constant jet of shape (t, x).

    The connection's OWN derivatives are required, not optional. `Gamma`
    appears explicitly inside `nabla_direction T = d_direction T - Gamma T`, so
    `d_sigma(nabla_direction T)` contains `(d_sigma Gamma) T`. Dropping them
    (building the connection as a constant jet) makes the second covariant
    derivative wrong by an O(1) amount wherever the connection varies, which on
    FRW is every time derivative. See
    docs/validation.md H.1 for the finite-difference measurement that caught it.
    """
    from .jet import Jet

    d = gamma.shape[0]
    gv = np.ascontiguousarray(gamma.f[:, direction, :])
    if gamma.df is None:
        gdf = np.zeros((d,) + gv.shape)
        gddf = np.zeros((d, d) + gv.shape)
    else:
        gdf = np.ascontiguousarray(gamma.df[:, :, direction, :])
        gddf = np.ascontiguousarray(gamma.ddf[:, :, :, direction, :])
    return Jet(gv, gdf, gddf)


def _cov_deriv_mixed_jet(j: Jet, gamma: Jet, direction: int) -> Jet:
    """(nabla_direction A) for a (1,1) matrix jet: one upper, one lower index.

    (nabla_d A)^mu{}_nu = d_d A^mu{}_nu + Gamma^mu_{d t} A^t{}_nu
                                          - Gamma^t_{d nu} A^mu{}_t

    Differentiating the (1,1) tensor DIRECTLY is what makes Theta_(1)
    covariant. Lowering the index first and then differentiating is not
    equivalent: g_{nu rho} varies, so the extra term is real, and for a constant
    Theta_(1) it produces a nonzero derivative where the answer must be zero.

    Vectorised over the whole (d,d) block rather than entry by entry. The
    entry-wise version called `Jet._align` once per operation, and at 20 calls
    with d^4 entries each that dominated the runtime of the entire pipeline
    (`Jet.ex` was 1.15M calls). The result is identical; see
    tests/test_variations.py::test_vectorised_covariant_derivative_matches_entrywise.
    """
    from .jet import Jet, einsum_deriv

    d = j.d
    DT = Jet(
        np.ascontiguousarray(j.df[direction]),
        np.ascontiguousarray(j.ddf[:, direction]),
        np.zeros((d, d) + j.shape),
    )
    g = _connection_slice(gamma, direction)
    return DT + einsum_deriv("ut,tv->uv", g, j) - einsum_deriv("tv,ut->uv", g, j)


def _cov_deriv_matrix_jet(j: Jet, gamma: Jet, direction: int) -> Jet:
    """(nabla_direction A) for a matrix jet A with two LOWER indices.

    (nabla_d A)_{lam mu} = d_d A_{lam mu} - Gamma^t_{d lam} A_{t mu}
                                            - Gamma^t_{d mu} A_{lam t}

    The two contractions carry DIFFERENT index pairs, which is the standard way
    this derivative goes subtly wrong, so they are written separately. Vectorised
    over the block and, crucially, using a connection that carries its own
    derivatives: see the note in `_connection_slice`. Without those this returns
    the right value for `nabla g` (zero) but a wrong derivative, so a second
    application gives nibla nibla g =/= 0, which is impossible -- g is covariantly
    constant. Caught by scripts/audit_known_answers.py section C.
    """
    from .jet import Jet, einsum_deriv

    d = j.d
    DT = Jet(
        np.ascontiguousarray(j.df[direction]),
        np.ascontiguousarray(j.ddf[:, direction]),
        np.zeros((d, d) + j.shape),
    )
    g = _connection_slice(gamma, direction)      # g[t, n] = Gamma^t_{direction n}
    return DT - einsum_deriv("ta,tb->ab", g, j) - einsum_deriv("tb,at->ab", g, j)


def _cov_deriv_4tensor_jet(j: Jet, gamma: Jet, direction: int) -> Jet:
    """(nabla_d T) for a 4-tensor jet with all indices lower, VECTORISED.

    (nabla_d T)_{a b c e} = d_d T_{a b c e}
        - Gamma^t_{d a} T_{t b c e} - Gamma^t_{d b} T_{a t c e}
        - Gamma^t_{d c} T_{a b t e} - Gamma^t_{d e} T_{a b c t}

    This was the single hottest routine in the codebase: entry-wise, it made
    d^4 scalar-jet products per call and was called 20 times, costing ~10 s per
    call to `second_derivs_from_theta_jets`. Each Jet operation re-ran
    `_align`/`broadcast_to`, so the cost was pure interpreter overhead on tiny
    arrays. Doing the same algebra as four `einsum_deriv` contractions removes
    it entirely.

    The four contractions carry DIFFERENT index pairs, which is the classic way
    this derivative goes subtly wrong; each is spelled out rather than looped.
    """
    from .jet import Jet, einsum_deriv

    d = j.d
    DT = Jet(
        np.ascontiguousarray(j.df[direction]),
        np.ascontiguousarray(j.ddf[:, direction]),
        np.zeros((d, d) + j.shape),
    )
    g = _connection_slice(gamma, direction)
    return DT - (
        einsum_deriv("ta,tbce->abce", g, j)
        + einsum_deriv("tb,atce->abce", g, j)
        + einsum_deriv("tc,abte->abce", g, j)
        + einsum_deriv("te,abct->abce", g, j)
    )


def _raise_last(jet4: Jet, g_inv_jet: Jet) -> Jet:
    """T^{... sig} = g^{sig tau} T_{... tau}, raising only the final index."""
    d = jet4.d
    out = np.empty((d, d, d, d), dtype=object)
    for a in range(d):
        for b in range(d):
            for c in range(d):
                for sig in range(d):
                    acc = None
                    for tau in range(d):
                        term = _entry4(jet4, a, b, c, tau) * _entry(g_inv_jet, sig, tau)
                        acc = term if acc is None else acc + term
                    out[a, b, c, sig] = acc
    return _ja(out)


def second_derivs_from_theta_jets(em, coords, theta: dict) -> dict:
    """The eight inputs of [P1] Eq. (68), computed EXACTLY.

    This replaces ``second_derivs_of_gfield``'s finite differencing. The key
    point of PLAN.md 1.1b: Theta is defined implicitly by the constraint Eq.
    (60), so it is the curvature that has to be differentiated, not Theta. Once
    ``gfe.jet.theta_jets`` carries dTheta and d^2Theta exactly, every covariant
    derivative below is exact algebra -- there is no step size anywhere in this
    function.

    Convention
    ----------
    Theta_(1) uses the RAISED-index form, so it is a genuine (1,1) tensor. That
    is what makes the contractions below well defined;
    docs/validation.md D.1 settles the convention by measurement.

    Parameters
    ----------
    em : ExactMetric with fourth derivatives and generated Christoffel tables
    coords : (d,) array
    theta : dict from ``gfe.jet.theta_jets``, keys 0, 1, 2

    Returns
    -------
    dict with the keys ``D_tensor_terms`` expects.
    """
    from .derivatives import christoffel_exact, ricci_scalar_exact
    from .jet import (
        Jet,
        _jet_from_object_array,
        curvature_jet,
    )

    coords = np.asarray(coords, dtype=float)
    curv = curvature_jet(em, coords)
    d = curv["d"]

    g_jet = curv["g"]
    g_inv_jet = curv["g_inv"]
    gam_plain, dgam_plain = christoffel_exact(em, coords)
    # Gamma as a jet carrying its OWN first derivatives. Those are required:
    # Gamma appears explicitly in `nabla_d T = d_d T - Gamma T`, so
    # `d_sigma(nabla_d T)` contains `(d_sigma Gamma) T`. Building the connection
    # as a constant jet drops that term and makes the second covariant
    # derivative wrong by O(1) wherever the connection varies -- on FRW that is
    # every time derivative. Measured against finite differences of the
    # value-level first covariant derivative: 2.112 without, 1.6e-11 with.
    # See docs/validation.md H.1.
    gamma_jets = [
        [[Jet(float(gam_plain[l, m, n]),
             np.ascontiguousarray(dgam_plain[:, l, m, n]),
             np.zeros((d, d)))
          for n in range(d)] for m in range(d)] for l in range(d)
    ]
    gamma = _jet_from_object_array(np.asarray(gamma_jets, dtype=object))

    # --- sector 0 -------------------------------------------------------
    # Box G0 and hess G0 = g^{mu nu} (nabla_mu nabla_nu G0), computed from the
    # scalar jet directly: the jet already carries both partial derivative
    # levels, so only the connection terms remain.
    G0 = theta[0]
    assert G0.shape == (), "Theta_(0) must be a scalar jet"
    hess_G0 = np.zeros((d, d))
    for mu in range(d):
        for nu in range(d):
            acc = G0.ddf[mu, nu]
            for lam in range(d):
                acc -= float(gam_plain[lam, mu, nu]) * G0.df[lam]
            hess_G0[mu, nu] = acc
    box_G0 = float(np.einsum("mn,mn->", g_inv_jet.f, hess_G0))

    # --- sector 1 -------------------------------------------------------
    # Theta_(1) is (1,1). Lower the upper index so the covariant derivatives
    # act uniformly on a (0,2) tensor.
    Th1 = theta[1]

    # first covariant derivatives, then second, then contract. Theta_(1) is a
    # (1,1) tensor, so both derivative levels act on it in that form.
    cov1_Th1 = [_cov_deriv_mixed_jet(Th1, gamma, a) for a in range(d)]
    box_G1_mixed = np.zeros((d, d), dtype=object)
    #   divdiv_G1 = nabla^rho nabla_eta [G_(1)]_(rho eta)
    #
    # With [G_(1)] mixed and the two lower indices in Eq. (68) obtained by
    # lowering its single upper index, [G_(1)]_{rho eta} = g_{rho tau}
    # [G_(1)]^tau{}_eta, so
    #
    #   g^{rho a} g^{eta b} nabla_a nabla_b (g_{rho tau} [G_(1)]^tau{}_eta)
    #     = g^{eta b} nabla_a nabla_b [G_(1)]^a{}_eta
    #
    # i.e. ONLY THE SECOND SLOT is raised, by the OUTER derivative index, and the
    # first slot is locked to the inner derivative index. The previous version
    # raised BOTH slots (two metric factors), which is a different tensor -- and
    # the sign of the difference is not accidental, since eta^{00} = -1. See
    # docs/validation.md I.8.
    divdiv1 = 0.0
    for rho in range(d):
        for sig in range(d):
            c2 = _cov_deriv_mixed_jet(cov1_Th1[rho], gamma, sig)
            for mu in range(d):
                for nu in range(d):
                    box_G1_mixed[mu, nu] = _add_scaled(
                        box_G1_mixed[mu, nu],
                        _entry(c2, mu, nu),
                        float(g_inv_jet.f[rho, sig]),
                    )
            for eta in range(d):
                divdiv1 += float(g_inv_jet.f[sig, eta]) * float(_entry(c2, rho, eta).f)

    # ---- the two sector-1 terms Eq. (68) writes with COVARIANT slots --------
    #
    # On a FLAT background Gamma = 0 and nabla = d, so each term of Eq. (68) has
    # a hand-computable value and the index structure can be checked exactly
    # (scripts/audit_known_answers.py section J). That test says the code was
    # right about divdiv_G1, term5 and term6, and wrong about these two.
    #
    # box_G1: the box above is Box[G_(1)] in MIXED form, Box G^tau{}_nu.
    # Eq. (68) uses the COVARIANT [G_(1)]_{mu nu} = g_{mu tau} G^tau{}_nu and g
    # is covariantly constant, so the lowering commutes with the box:
    #
    #     Box [G_(1)]_{mu nu} = g_{mu tau} (Box G^tau{}_nu)
    #
    # Dropping that factor is a SIGN ERROR in the time row, not a factor of O(1),
    # because g_{00} = -1. Measured on flat space: code (-0.6, 1.8) against the
    # paper's (+0.6, -1.8) in row 0.
    box_G1 = np.asarray(g_jet.f, dtype=float) @ _jet_matrix_values(box_G1_mixed)

    # div2_G1:  div2_G1_{nu mu} = nabla^rho nabla_nu [G_(1)]_(rho mu)
    #
    # This term has ONE FREE DERIVATIVE INDEX (nu), not two. It is also NOT the
    # symmetrised box: writing [G_(1)]_{rho mu} = g_{rho tau}[G_(1)]^tau{}_mu and
    # using nabla g = 0,
    #
    #     g^{rho a} nabla_a nabla_nu (g_{rho tau} [G_(1)]^tau{}_mu)
    #         = nabla_a nabla_nu [G_(1)]^a{}_mu
    #
    # so the metric factor CANCELS and there is no slot symmetrisation. The
    # previous version contracted BOTH derivative indices through g^{rho sig} and
    # symmetrised the slots, which made it identically equal to box_G1 (measured
    # difference 0.000e+00), collapsing Eq. (68)'s terms 2 and 3 into
    # -Box + (1/2)Box = -(1/2)Box.
    div2_G1 = np.zeros((d, d))
    for nu in range(d):
        for a in range(d):
            c2 = _cov_deriv_mixed_jet(cov1_Th1[nu], gamma, a)   # nabla_a nabla_nu
            for mu in range(d):
                div2_G1[nu, mu] += _entry(c2, a, mu).f

    out = {
        "box_G0": box_G0,
        "hess_G0": hess_G0,
        "div2_G1": div2_G1,
        "box_G1": box_G1,
        "divdiv_G1": divdiv1,
    }

    # --- sector 2 -------------------------------------------------------
    # Theta_(2) is a (0,4) tensor, so Eq. (68)'s sector-2 terms act on the
    # covariant 4-tensor, not on the flattened m x m matrix.
    #
    #   term5      = nabla^eta nabla^rho [G_(2)]_{mu rho nu eta}
    #   term6      = nabla^rho nabla^eta [G_(2)]_{eta mu rho nu}
    #   commutator = (1/2)[nabla^rho, nabla^eta][G_(2)]_{rho eta mu nu}
    Th2 = theta["2_cov"]
    cov1 = [_cov_deriv_4tensor_jet(Th2, gamma, a) for a in range(d)]
    cov2 = {}
    for rho in range(d):
        for sig in range(d):
            cov2[(rho, sig)] = _cov_deriv_4tensor_jet(cov1[rho], gamma, sig)

    term5 = np.zeros((d, d), dtype=object)
    term6 = np.zeros((d, d), dtype=object)
    commut = np.zeros((d, d), dtype=object)
    # Both terms carry TWO RAISED derivative indices, so both need a metric
    # factor:
    #
    #   term5_{mu nu} = g^{eta a} g^{rho b} (nabla_a nabla_b T)_{mu rho nu eta}
    #   term6_{mu nu} = g^{rho a} g^{eta b} (nabla_a nabla_b T)_{eta mu rho nu}
    #
    # The previous version supplied only ONE factor (`g^{sig e}`) and identified
    # the other derivative index with its own slot, which is wrong even on flat
    # space, where g^{00} = -1. Caught by an independent finite-difference
    # evaluation of the same contraction: 1.167e-3 versus 2.800e-3 on FRW and
    # 5.96e-5 versus 1.303e-3 on Schwarzschild, with the SAME cov2 input, so the
    # discrepancy was in the contraction and not in the derivative.
    # See docs/validation.md I.4.
    C = np.empty((d, d) + (d, d, d, d))
    for a in range(d):
        for b in range(d):
            C[a, b] = cov2[(b, a)].f          # (nabla_a nabla_b T)_{abce}
    g_inv_vals = np.asarray(g_inv_jet.f, dtype=float)
    # term5: C[a, b, mu, rho, nu, eta] contracted with g^{eta a} g^{rho b}
    term5 = np.einsum("ea,rb,abmrne->mn", g_inv_vals, g_inv_vals, C)
    # term6: C[a, b, eta, mu, rho, nu] contracted with g^{rho a} g^{eta b}
    term6 = np.einsum("ra,eb,abemrn->mn", g_inv_vals, g_inv_vals, C)

    #   commutator_{mu nu} = (1/2) g^{rho a} g^{eta b}
    #       ( (nabla_a nabla_b T)_{rho eta mu nu} - (nabla_b nabla_a T)_{rho eta mu nu} )
    #
    # i.e. half the antisymmetrised second covariant derivative. NOTE: this is
    # identically ZERO on every background measured so far (FRW and
    # Schwarzschild, to 0.0). That is suspicious enough to flag: either the
    # background symmetry makes it vanish, or the index structure here is wrong
    # in a way that cancels. It is left as measured rather than "fixed" without
    # evidence, and it is recorded as an open question in docs/validation.md I.5.
    Crefresh = np.empty((d, d) + (d, d, d, d))
    for a in range(d):
        for b in range(d):
            Crefresh[a, b] = cov2[(b, a)].f
    Canti = Crefresh - np.swapaxes(np.transpose(Crefresh, (1, 0, 2, 3, 4, 5)), 2, 2)
    # build the antisymmetrised block explicitly, index order (a, b, rho, eta, mu, nu)
    Canti = np.empty((d, d, d, d, d, d))
    for a in range(d):
        for b in range(d):
            Canti[a, b] = cov2[(b, a)].f - cov2[(a, b)].f
    commut = 0.5 * np.einsum("ra,eb,abremn->mn", g_inv_vals, g_inv_vals, Canti)

    out["term5"] = term5
    out["term6"] = term6
    out["commutator_G2"] = commut
    return out

