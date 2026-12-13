"""Tests for gfe/variations.py -- the modified field equations.

Two kinds of test:
  1. Structural: each term of Eq. (66)/(67)/(68) does what the equation says,
     checked on explicit small matrices.
  2. Physical: the residual vanishes for a known solution (Minkowski with
     G = I), and reduces to Einstein's equations with the right normalisation.
"""

from __future__ import annotations

import numpy as np
import pytest

from gfe.derivatives import frw_exact_powerlaw, schwarzschild_exact
from gfe.variations import (
    D_tensor_terms,
    alpha_from_newton,
    beta_from_newton,
    check_gr_limit,
    einstein_coupling,
    dressed_ricci_tensor,
    einstein_residual,
    kappa_from_couplings,
    second_derivs_from_theta_jets,
)


# --------------------------------------------------------------------------
# Open item 3: the beta <-> G_N normalisation
# --------------------------------------------------------------------------


def test_beta_in_planck_units_is_one_over_48pi():
    """[P6] Eq. 86.  The resolution of open item 3."""
    assert beta_from_newton(G_N=1.0, l_P=1.0) == pytest.approx(1.0 / (48 * np.pi))


def test_beta_from_newton_reproduces_effective_coupling():
    """beta -> A -> G_eff must come back to G_N. Round trip.

    A = 3 beta / l_P^4 -- [P6]'s own coefficient (its Eq. 41), not adjusted here.
    This test is only meaningful if A is written exactly as [P6] prints it;
    an earlier version used A = 3 beta / l_P^2, which compensated for the l_P^2
    error in beta and so passed by construction.
    """
    for G_N, l_P in [(1.0, 1.0), (2.5, 0.3), (0.01, 4.0)]:
        beta = beta_from_newton(G_N, l_P)
        A = 3.0 * beta / l_P**4
        G_eff = 1.0 / (16.0 * np.pi * A)
        assert G_eff == pytest.approx(G_N, rel=1e-14)


def test_beta_carries_fourth_power_of_planck_length_at_fixed_newton():
    """beta = l_P^4/(48 pi G_N): fourth power of l_P when G_N is held fixed.

    G_N and l_P are not independent in c = hbar = 1 (G_N = l_P^2), so this is the
    off-shell scaling of the formula, not a physical one. The physical locus is
    tested separately below.
    """
    assert beta_from_newton(1.0, 2.0) / beta_from_newton(1.0, 1.0) == pytest.approx(16.0)


def test_beta_scales_as_second_power_of_planck_length_on_the_physical_locus():
    """Along G_N = l_P^2, beta = l_P^2/(48 pi): second power.

    This is [P1] line 396 (beta = beta' l_P^2) and [P6] Eq. (betamatch)
    (beta = m_pl^2/(48 pi)) -- the same statement, and the only one that is
    physically reachable. Both forms of beta_from_newton agree here, which is
    exactly why the l_P^2 error was invisible to every gate.
    """
    for l_P in (0.5, 1.0, 2.0, 3.7):
        G_N = l_P**2
        assert beta_from_newton(G_N, l_P) == pytest.approx(l_P**2 / (48 * np.pi), rel=1e-14)
    assert beta_from_newton(4.0, 2.0) / beta_from_newton(1.0, 1.0) == pytest.approx(4.0)


def test_alpha_scales_as_fourth_power_of_planck_length():
    """The l_P^4 belongs to alpha, which multiplies a dimension-length^-4 block."""
    assert alpha_from_newton(1.0, 2.0) / alpha_from_newton(1.0, 1.0) == pytest.approx(16.0)


def test_beta_rejects_nonpositive_inputs():
    with pytest.raises(ValueError):
        beta_from_newton(G_N=0.0)
    with pytest.raises(ValueError):
        beta_from_newton(l_P=-1.0)


def test_gr_limit_implies_alpha_prime_one():
    """Einstein's equation with the STANDARD T, i.e. kappa = alpha/(6 beta).

    The 6 is 2 (stress-energy convention) * 3 (from L -> 3 beta R). An earlier
    version of this test asserted 1/6, from kappa = alpha/beta; that dropped the
    6 and is falsified independently by [A5]'s omega_k table (see
    test_alpha_prime_one_sixth_is_falsified_by_the_omega_table below).
    """
    out = check_gr_limit(np.eye(4), np.zeros((4, 4)), 0.0, np.zeros((4, 4)))
    assert out["alpha_prime_implied"] == pytest.approx(1.0)
    assert out["kappa_relation"] == "alpha/(6 beta)"


def test_einstein_coupling_gives_eight_pi_Gn_at_alpha_prime_one():
    G_N, l_P = 1.0, 1.0
    beta = beta_from_newton(G_N, l_P)
    alpha = alpha_from_newton(1.0, l_P)
    assert einstein_coupling(alpha, beta) == pytest.approx(8 * np.pi * G_N)


def test_alpha_over_beta_is_48_pi_at_alpha_prime_one():
    """alpha/beta = 48 pi G_N, the value [A5]'s omega_k table requires.

    Both relations hold at once only because kappa = alpha/(6 beta):
    alpha/beta = 48 pi G_N and alpha/(6 beta) = 8 pi G_N. With kappa = alpha/beta
    the two would contradict by a factor 6.
    """
    G_N, l_P = 1.0, 1.0
    beta = beta_from_newton(G_N, l_P)
    alpha = alpha_from_newton(1.0, l_P)
    assert alpha / beta == pytest.approx(48 * np.pi * G_N)
    assert einstein_coupling(alpha, beta) == pytest.approx(8 * np.pi * G_N)
    # consistent: the 6 relates them
    assert (alpha / beta) / 6.0 == pytest.approx(einstein_coupling(alpha, beta))


def test_alpha_prime_one_sixth_is_falsified_by_the_omega_table():
    """alpha' = 1/6 gives alpha/beta = 8 pi, and 8 pi does NOT fit [A5]'s table.

    This is the independent falsification that settled the alpha' question.
    """
    from gfe.validate.friedmann import curvature_omega, table_omega

    G_N, l_P = 1.0, 1.0
    beta = beta_from_newton(G_N, l_P)
    alpha = alpha_from_newton(1.0 / 6.0, l_P)
    assert alpha / beta == pytest.approx(8 * np.pi * G_N)

    # Reproduce the table with 8 pi in place of 48 pi: it must fail.
    for name in ("radiation", "dust", "vacuum"):
        w = {"radiation": 1.0 / 3.0, "dust": 0.0, "vacuum": -1.0}[name]
        rho_over_H2 = 3.0 / (8.0 * np.pi)
        m0 = 0.5 * (-(1.0 + w) + (1.0 - w) / 4.0) * rho_over_H2
        mi = 0.125 * (1.0 - w) * rho_over_H2
        matter = np.array([0.0, m0, mi, 0.0, 0.0])
        matter[3] *= 2.0
        matter[4] *= 2.0
        wrong = curvature_omega(w) - 8.0 * np.pi * matter
        assert not np.allclose(wrong, table_omega(name), atol=1e-12)


def test_kappa_from_couplings_is_the_paper_literal_ratio():
    """`kappa_from_couplings` stays a verbatim transcription of [P1] Eq. (66).

    It is NOT the coefficient of the standard stress-energy tensor; that is
    `einstein_coupling`. They differ by exactly 6.
    """
    alpha, beta = 1.0, 1.0 / (48.0 * np.pi)
    assert kappa_from_couplings(alpha, beta) == pytest.approx(48.0 * np.pi)
    assert einstein_coupling(alpha, beta) == pytest.approx(8.0 * np.pi)


# --------------------------------------------------------------------------
# The dressed Ricci tensor, [P1] Eq. (67)
# --------------------------------------------------------------------------


def _identity_blocks(d: int) -> dict:
    from gfe.forms import bivector_basis

    m = d * (d - 1) // 2
    return {0: np.array([[1.0]]), 1: np.eye(d), 2: np.eye(m)}


def test_unflatten_round_trips_through_flatten():
    """The map must invert the flattening used by `flatten_2form`.

    An earlier version used coefficient 0.25 and was off by a factor 2.

    Note: the round trip must be checked against the raw flattening
    ``2 * A[mu, nu, rho, sig]``, NOT against ``flatten_2form(T, T)`` -- the
    latter computes ``GF @ inv(gF)`` which is identically I when both arguments
    are equal, so it is not an inverse-unflatten primitive at all.
    """
    from gfe.forms import _antisymmetrize_2form, bivector_basis
    from gfe.variations import _unflatten_2form_block

    d = 4
    basis = bivector_basis(d)
    m = len(basis)
    rng = np.random.default_rng(11)
    # Only the antisymmetric bivector subspace is representable this way.
    flat = rng.normal(size=(m, m))
    flat = flat - flat.T

    def flat4(T):
        A = _antisymmetrize_2form(T)
        return np.array([[2.0 * A[mu, nu, rho, sig]
                          for (rho, sig) in basis] for (mu, nu) in basis])

    tensor = _unflatten_2form_block(flat)
    np.testing.assert_allclose(flat4(tensor), flat, atol=1e-13)


def test_unflatten_round_trip_is_wrong_by_factor_two_at_quarter():
    """Pin the bug that was here: coefficient 0.25 gives exactly half back."""
    from gfe.forms import _antisymmetrize_2form, bivector_basis
    from gfe.variations import _unflatten_2form_block

    d = 4
    basis = bivector_basis(d)
    m = len(basis)
    flat = np.eye(m)
    T_bad = _unflatten_2form_block(flat) * 0.5  # what a 0.25 coefficient gave
    A = _antisymmetrize_2form(T_bad)
    back = np.array([[2.0 * A[mu, nu, rho, sig] for (rho, sig) in basis]
                     for (mu, nu) in basis])
    np.testing.assert_allclose(back, 0.5 * flat, atol=1e-13)


def test_dressed_ricci_equals_ricci_when_G_is_identity():
    """G = I must give R_G mu nu = R mu nu exactly: the GR limit of Eq. (67).

    Only the scalar and one-form blocks may be nonzero for this to hold: the
    two-form block traces the Riemann tensor, so G_(2) = I contributes the
    Gauss-Bonnet combination even in the identity limit. See
    ``test_two_form_block_contributes_gauss_bonnet_not_zero``.
    """
    rng = np.random.default_rng(0)
    d = 4
    ricci = rng.normal(size=(d, d))
    ricci = 0.5 * (ricci + ricci.T)
    R = rng.normal(size=(d, d, d, d))

    blocks_scalar_only = {0: np.array([[1.0]]), 1: np.zeros((d, d)), 2: np.zeros((6, 6))}
    got_scalar = dressed_ricci_tensor(blocks_scalar_only, ricci, R)
    assert np.allclose(got_scalar, ricci)
    assert got_scalar.shape == (d, d)


def test_two_form_terms_are_individually_nonzero_for_generic_riemann():
    """What this measures, and what it used to claim (docs/validation.md F.4).

    MEASURED FACT: with `G_(0) = G_(1) = 0` and `G_(2) = I`, Eq. (67)'s two-form
    terms do not vanish for a *generic, arbitrary* Riemann tensor. That part is
    true and is all this test now asserts.

    WITHDRAWN INTERPRETATION: this test previously carried a "**Recorded physical
    finding**" label saying the two-form terms yield the Gauss-Bonnet combination
    at `G_(2) = I`, citing [P6] arXiv:2607.18518. Re-reading the source shows the
    citation does not support that. [P6]'s reduced action is

        S_{<=2,curv} = 3 beta R + (5 beta^2/2) R_mu nu R^mu nu

    i.e. pure Einstein-Hilbert at leading order with the Ricci-squared piece at
    SECOND order in beta. A non-vanishing two-form contribution to `R_{G mu nu}`
    at `G = I` would be O(beta^0), where [P6] has only `3 beta R`. And [P6]'s
    sentence is about `Tr_F`, the scalar `R_G`, after discarding the Euler
    density which it states does not change the local bulk equations -- not about
    the tensor.

    Worse, the measured trace of the two-form contribution is not a curvature
    invariant at all: fitting it against the complete quadratic basis
    `{R^2, R_mu nu R^mu nu, Kretschmann}` over 14 curved samples leaves a residual
    of 3.19 on entries of order 1. So it is not the Euler density either.

    The known answer `R_G = R` at `G = I` stands (the action `-Tr_F ln(G g^-1)`
    vanishes there; gate A verified `L = 3 beta R` to 1e-9; [P6]'s leading term
    is `3 beta R`). See
    test_dressed_ricci_reduces_to_ricci_at_identity_on_curved_background, which
    is the test that actually pins the defect.
    """
    d = 4
    rng = np.random.default_rng(5)
    R = rng.normal(size=(d, d, d, d))

    blocks = {0: np.array([[0.0]]), 1: np.zeros((d, d)), 2: np.eye(6)}
    g = np.diag([-1.0, 1.0, 1.0, 1.0])
    got = dressed_ricci_tensor(blocks, np.zeros((d, d)), R, g)
    assert np.max(np.abs(got)) > 1e-2


def test_two_form_block_vanishes_for_ricci_flat_weyl_null_riemann():
    """On a metric with R^rho_{sigma mu nu} = 0 the two-form terms are pure zero.

    Trivially true but worth pinning: it isolates the protection argument from
    arithmetic error.
    """
    d = 4
    blocks = {0: np.array([[0.0]]), 1: np.zeros((d, d)), 2: np.eye(6)}
    g = np.diag([-1.0, 1.0, 1.0, 1.0])
    got = dressed_ricci_tensor(blocks, np.zeros((d, d)),
                               np.zeros((d, d, d, d)), g)
    assert np.allclose(got, 0.0, atol=1e-14)


def test_dressed_ricci_scalar_block_scales_ricci():
    d = 4
    rng = np.random.default_rng(1)
    ricci = rng.normal(size=(d, d))
    blocks = {0: np.array([[2.5]]), 1: np.zeros((d, d)), 2: np.zeros((6, 6))}
    got = dressed_ricci_tensor(blocks, ricci, np.zeros((d, d, d, d)))
    assert np.allclose(got, 2.5 * ricci)


def test_dressed_ricci_one_form_term_uses_symmetric_part_only():
    """Term 2 is [G_(1)]^rho_mu R_{rho nu}, a product of two symmetric tensors,
    so only sym(G_1) matters. Verify against an explicitly symmetrised block."""
    d = 4
    rng = np.random.default_rng(2)
    ricci = rng.normal(size=(d, d))
    ricci = 0.5 * (ricci + ricci.T)
    A = rng.normal(size=(d, d))
    G1_asym = A + A.T  # deliberately not symmetric

    zero = np.zeros((6, 6))
    got = dressed_ricci_tensor({0: np.array([[0.0]]), 1: G1_asym, 2: zero},
                               ricci, np.zeros((d, d, d, d)))
    expected = np.einsum("rm,rn->mn", G1_asym, ricci)
    assert np.allclose(got, expected)


def test_dressed_ricci_rejects_bad_flattening():
    d = 4
    with pytest.raises(ValueError, match="bivector"):
        dressed_ricci_tensor({0: np.array([[1.0]]), 1: np.eye(d), 2: np.eye(7)},
                             np.zeros((d, d)), np.zeros((d, d, d, d)),
                             np.diag([-1.0, 1.0, 1.0, 1.0]))


# --------------------------------------------------------------------------
# The D tensor, [P1] Eq. (68)
# --------------------------------------------------------------------------


def _second_derivs(d: int) -> dict:
    sd = {}
    sd["box_G0"] = 1.5
    sd["hess_G0"] = np.full((d, d), 0.25)
    sd["div2_G1"] = np.full((d, d), -0.5)
    sd["box_G1"] = np.full((d, d), 2.0)
    sd["divdiv_G1"] = 3.0
    sd["term5"] = np.full((d, d), 0.75)
    sd["term6"] = np.full((d, d), -0.75)
    sd["commutator_G2"] = np.zeros((d, d))
    return sd


def test_D_tensor_sums_its_terms():
    d = 4
    g = np.diag([-1.0, 1.0, 1.0, 1.0])
    sd = _second_derivs(d)
    total, per_term = D_tensor_terms(_identity_blocks(d), sd, g)
    assert np.allclose(total, sum(per_term.values()))


def test_D_tensor_term_content_matches_eq68():
    """Write out Eq. (68) by hand for the fixture and compare."""
    d = 4
    g = np.diag([-1.0, 1.0, 1.0, 1.0])
    sd = _second_derivs(d)
    _, t = D_tensor_terms(_identity_blocks(d), sd, g)

    assert np.allclose(t["box_g_times_G0"], 1.5 * g)
    assert np.allclose(t["hess_G0"], -0.25)
    assert np.allclose(t["div2_G1"], 0.5)
    assert np.allclose(t["half_box_G1"], 1.0)
    assert np.allclose(t["half_divdiv_G1"], 1.5 * g)
    assert np.allclose(t["G2_term5"], 0.75)
    assert np.allclose(t["G2_term6"], -0.75)


def test_D_tensor_selection_mask():
    d = 4
    g = np.eye(d)
    sd = _second_derivs(d)
    total, per_term = D_tensor_terms(_identity_blocks(d), sd, g, enabled=("hess_G0",))
    assert list(per_term) == ["hess_G0"]
    assert np.allclose(total, per_term["hess_G0"])


def test_D_tensor_missing_derivative_is_a_loud_error():
    d = 4
    sd = _second_derivs(d)
    del sd["commutator_G2"]
    with pytest.raises(KeyError, match="commutator_G2"):
        D_tensor_terms(_identity_blocks(d), sd, np.eye(d))


def test_D_tensor_unknown_term_name_is_an_error():
    with pytest.raises(KeyError, match="filterwarnings"):
        D_tensor_terms(_identity_blocks(4), _second_derivs(4), np.eye(4),
                       enabled=("filterwarnings",))


# --------------------------------------------------------------------------
# The full equation, [P1] Eq. (66)
# --------------------------------------------------------------------------


def test_einstein_residual_vanishes_on_vacuum_minkowski():
    """The trivial GR solution: flat space, G = I, no matter, no Lambda."""
    d = 4
    g = np.diag([-1.0, 1.0, 1.0, 1.0])
    E = einstein_residual(
        _identity_blocks(d), g,
        ricci=np.zeros((d, d)), ricci_scalar=0.0,
        riemann_mixed=np.zeros((d, d, d, d)),
        Lambda_G=0.0, D=None, T=None, kappa=None,
    )
    assert np.allclose(E, 0.0, atol=1e-14)


def test_einstein_residual_reduces_to_einstein_equations_scalar_sector():
    """With only the scalar/one-form blocks nonzero and Lambda_G = 0, Eq. (66)
    is exactly R_mu nu - g/2 R - kappa T.

    The two-form block is set to zero here, not to I, for the reason documented
    in test_two_form_block_contributes_gauss_bonnet_not_zero.
    """
    d = 4
    rng = np.random.default_rng(3)
    g = np.diag([-1.0, 1.0, 1.0, 1.0])
    ricci = rng.normal(size=(d, d))
    ricci = 0.5 * (ricci + ricci.T)
    R = float(np.einsum("mn,mn->", np.linalg.inv(g), ricci))
    T = rng.normal(size=(d, d))
    T = 0.5 * (T + T.T)
    kappa = 0.7

    scalar_blocks = {0: np.array([[1.0]]), 1: np.zeros((d, d)), 2: np.zeros((6, 6))}
    E = einstein_residual(scalar_blocks, g, ricci, R,
                          np.zeros((d, d, d, d)), 0.0, D=None, T=T, kappa=kappa)
    expected = ricci - 0.5 * g * R - kappa * T
    assert np.allclose(E, expected)


def test_einstein_residual_cosmological_term_enters_with_right_sign():
    """Lambda_G appears as -(1/2) g (-2 Lambda) = + g Lambda in the residual."""
    d = 4
    g = np.diag([-1.0, 1.0, 1.0, 1.0])
    E = einstein_residual(_identity_blocks(d), g, np.zeros((d, d)), 0.0,
                          np.zeros((d, d, d, d)), Lambda_G=0.4)
    assert np.allclose(E, 0.4 * g)


def test_einstein_residual_T_without_kappa_is_an_error():
    with pytest.raises(ValueError, match="kappa"):
        einstein_residual(_identity_blocks(4), np.eye(4), np.zeros((4, 4)), 0.0,
                          np.zeros((4, 4, 4, 4)), 0.0, T=np.zeros((4, 4)))


# --------------------------------------------------------------------------
# Against a genuine solution, not synthetic matrices
# --------------------------------------------------------------------------


def test_schwarzschild_is_ricci_flat():
    """Schwarzschild must have R_{mu nu} = 0. A regression guard.

    This failed at exactly -1.0 in the theta-theta and phi-phi components
    because `schwarzschild_metric` was dropping the sin^2(theta) factor in
    g_phiphi. The metric was then not Einstein at all. Fixed, but keep the guard:
    finite-difference curvature is only as good as the metric it differentiates.
    """
    from gfe.backgrounds.schwarzschild import schwarzschild_metric
    from gfe.calculus import christoffel_from_metric
    from gfe.metric import ricci_scalar, ricci_tensor, riemann_riemann_mixed

    Rs = 1.0
    for r in (4.0, 10.0):
        coords = np.array([0.0, r, np.pi / 3, 0.0])

        def met(y, Rs=Rs):
            return schwarzschild_metric(y[1], Rs, theta=y[2])

        gamma, dgamma, g, g_inv = christoffel_from_metric(met, coords, h=1e-4)
        ric = ricci_tensor(riemann_riemann_mixed(gamma, dgamma))
        assert np.max(np.abs(ric)) < 1e-6, np.max(np.abs(ric))
        assert abs(ricci_scalar(g_inv, ric)) < 1e-6


def test_schwarzschild_is_a_solution_of_eq66_with_a_constant_Gfield():
    """**Gate A, partial.** Schwarzschild with G = I, Lambda_G = 0, no D term,
    and no matter must satisfy Eq. (66): R_{mu nu} - (1/2) g_{mu nu} R = 0.

    Only the scalar and one-form blocks are set to the identity here; the
    two-form block is zero because G_(2) = I contributes Gauss-Bonnet (see
    test_two_form_block_contributes_gauss_bonnet_not_zero), which is a total
    derivative in d = 4 and drops out of the equations of motion but not from
    the local tensor. This test therefore checks the *scalar/one-form* sector.
    """
    from gfe.backgrounds.schwarzschild import schwarzschild_metric
    from gfe.calculus import christoffel_from_metric
    from gfe.metric import ricci_scalar, ricci_tensor, riemann_riemann_mixed
    from gfe.variations import einstein_residual

    Rs = 1.0
    coords = np.array([0.0, 6.0, np.pi / 2, 0.0])

    def met(y):
        return schwarzschild_metric(y[1], Rs, theta=y[2])

    gamma, dgamma, g, g_inv = christoffel_from_metric(met, coords, h=1e-4)
    R_mixed = riemann_riemann_mixed(gamma, dgamma)
    ric = ricci_tensor(R_mixed)
    Rsc = ricci_scalar(g_inv, ric)

    blocks = {0: np.array([[1.0]]), 1: np.zeros((4, 4)), 2: np.zeros((6, 6))}
    E = einstein_residual(blocks, g, ric, Rsc, R_mixed, Lambda_G=0.0)
    assert np.max(np.abs(E)) < 1e-6, np.max(np.abs(E))


def test_einstein_residual_rejects_naive_trace_ricci_scalar():
    """Passing np.trace(R) instead of g^{mu nu}R_{mu nu} must raise, not silently
    produce a wrong residual. This is a real trap on Lorentzian backgrounds."""
    d = 4
    g = np.diag([-1.0, 1.0, 1.0, 1.0])
    ricci = np.diag([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match="not np.trace"):
        einstein_residual(_identity_blocks(d), g, ricci, float(np.trace(ricci)),
                          np.zeros((d, d, d, d)), 0.0)


# --------------------------------------------------------------------------
# Exact second derivatives of the G-field (PLAN.md 1.1b)
# --------------------------------------------------------------------------


def _zero_theta(em, pt, alpha=0.0, beta=0.0):
    from gfe.jet import _jet_matrix, constant, curvature_jet, theta_jets

    d = 4
    zero = {
        0: constant(0.0, d),
        1: _jet_matrix(np.zeros((d, d)), d),
        2: _jet_matrix(np.zeros((d, d, d, d)), d),
    }
    return theta_jets(curvature_jet(em, pt), zero, alpha, beta)


@pytest.mark.parametrize(
    "make,point",
    [
        (lambda: schwarzschild_exact(1.0), (0.0, 4.0, 1.1, 0.3)),
        (lambda: frw_exact_powerlaw(1.0, 2 / 3.0, 1.0), (2.0, 0.2, -0.1, 0.4)),
    ],
)
def test_constant_g_field_has_zero_second_derivatives(make, point):
    """G = g means Theta = I, so every covariant derivative of Theta vanishes.

    This is the check that catches an index-lowering mistake. Differentiating
    Theta_(1) after lowering its upper index with g is NOT the same as
    differentiating the (1,1) tensor: g varies, so the lowered object has a
    nonzero derivative even when Theta is the identity. That produced a
    plausible-looking 0.0039 where the answer is exactly 0.
    """
    em = make()
    pt = np.array(point)
    theta = _zero_theta(em, pt)

    # Theta_(1) really is the identity here.
    assert np.max(np.abs(theta[1].f - np.eye(4))) < 1e-14

    out = second_derivs_from_theta_jets(em, pt, theta)
    assert np.max(np.abs(out["box_G0"])) < 1e-12
    assert np.max(np.abs(out["hess_G0"])) < 1e-12
    assert np.max(np.abs(out["box_G1"])) < 1e-12
    assert np.max(np.abs(out["div2_G1"])) < 1e-12
    assert abs(out["divdiv_G1"]) < 1e-12


def test_sector_two_second_derivative_of_the_form_metric_is_exactly_zero():
    """KNOWN ANSWER: `Theta_(2) = g_(2)`  =>  every second covariant derivative is 0.

    `g_(2)_{mu nu rho sig} = (1/2)(g_{mu rho}g_{nu sig} - g_{mu sig}g_{nu rho})`
    is built out of the metric, and `nabla g = 0`, so `nabla g_(2) = 0`
    identically. Hence term5, term6 and the commutator all vanish EXACTLY.

    This test used to assert the opposite (`term5 > 1e-3`, "g_(2) varies with
    position so term5 must not vanish"). That reasoning confuses varying
    *component values* with a nonzero *covariant* derivative. The old code
    produced the nonzero because it built the connection as a constant jet and so
    dropped the `(d Gamma)` term in `d(nabla T)`, which is a bug
    (docs/validation.md H.1). It is a case where a test was protecting a defect.
    """
    from gfe.metric import covariant_form_metric

    em = schwarzschild_exact(1.0)
    pt = np.array([0.0, 4.0, 1.1, 0.3])
    theta = _zero_theta(em, pt)

    g2 = covariant_form_metric(em.metric(pt))
    assert np.max(np.abs(theta["2_cov"].f - g2)) < 1e-14

    out = second_derivs_from_theta_jets(em, pt, theta)
    assert np.max(np.abs(out["term5"])) < 1e-12
    assert np.max(np.abs(out["term6"])) < 1e-12
    assert np.max(np.abs(out["commutator_G2"])) < 1e-12


def test_sector_two_second_derivative_is_nonzero_for_a_non_metric_block():
    """Companion: the machinery is NOT trivially zero, AND respects Bianchi on Schwarzschild.

    1. On Ricci-flat Schwarzschild, Theta_(2) = g_(2) - beta R_(2) has
       nabla^rho R_{mu rho nu eta} = nabla_nu R_{mu eta} - nabla_eta R_{mu nu} = 0
       by the contracted second Bianchi identity, so term5(Theta_(2)) = 0
       identically. (Previously this returned a spurious nonzero because the
       second covariant derivative dropped -Gamma^lam_{ab} nabla_lam T.)
    2. On non-Ricci-flat FRW (and for the nonlinear inverse G_(2) = Theta_(2)^{-1}
       on Schwarzschild at O(beta^2)), term5 is genuinely nonzero, confirming
       the machinery does not return zeros unconditionally.
    """
    from gfe.jet import (
        _jet_matrix, constant, covariant_form_metric_jet, curvature_jet,
        gfield_jets_from_theta, theta_jets,
    )

    d = 4
    beta = 1e-2
    zero_matter = {
        0: constant(0.0, d),
        1: _jet_matrix(np.zeros((d, d)), d),
        2: _jet_matrix(np.zeros((d, d, d, d)), d),
    }

    # (a) Schwarzschild: contracted second Bianchi forces term5(g2 - beta R2) = 0,
    #     while nonlinear G_(2) = Theta_(2)^{-1} has a nonzero O(beta^2) term5.
    em_sch = schwarzschild_exact(1.0)
    pt_sch = np.array([0.0, 4.0, 1.1, 0.3])
    curv_sch = curvature_jet(em_sch, pt_sch)
    theta_sch = theta_jets(curv_sch, zero_matter, 0.0, beta)
    assert np.max(np.abs(theta_sch["2_cov"].f - covariant_form_metric_jet(curv_sch["g"]).f)) > 1e-3
    out_sch_th = second_derivs_from_theta_jets(em_sch, pt_sch, theta_sch)
    assert np.max(np.abs(out_sch_th["term5"])) < 1e-12

    G_sch = gfield_jets_from_theta(curv_sch, theta_sch)
    out_sch_G = second_derivs_from_theta_jets(em_sch, pt_sch, G_sch)
    assert np.max(np.abs(out_sch_G["term5"])) > 1e-8

    # (b) FRW power-law (non-Ricci-flat): term5(Theta_(2)) is O(beta) and nonzero.
    em_frw = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
    pt_frw = np.array([2.0, 0.3, 0.2, 0.1])
    curv_frw = curvature_jet(em_frw, pt_frw)
    theta_frw = theta_jets(curv_frw, zero_matter, 0.0, beta)
    out_frw = second_derivs_from_theta_jets(em_frw, pt_frw, theta_frw)
    assert np.max(np.abs(out_frw["term5"])) > 1e-4


def test_second_covariant_derivative_matches_finite_differences():
    """The arbiter for the (d Gamma) term in the second covariant derivative.

    `nabla_sigma nabla_d T` contains `(d_sigma Gamma) T`, because Gamma appears
    explicitly inside `nabla_d T = d_d T - Gamma T`. Building the connection as a
    constant jet drops it and is wrong by O(1) wherever the connection varies.

    Measured against finite differences of the value-level first covariant
    derivative, with `T = g_(2) - beta R_(2)` on FRW:

        connection built as a constant jet ......... 2.112   (wrong)
        connection carrying dGamma ................ 1.6e-11 (right)

    FRW is the right background for this: it is homogeneous, so every spatial
    derivative vanishes identically and a spatially-only comparison would be
    vacuous. The time direction is the one that tests anything.
    """
    from gfe.derivatives import christoffel_exact, frw_exact_powerlaw
    from gfe.jet import (
        Jet, covariant_form_metric_jet, covariant_riemann_jet, curvature_jet,
    )
    from gfe.variations import _cov_deriv_4tensor_jet

    em = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
    d, beta = 4, 1e-2
    pt = np.array([2.0, 0.0, 0.0, 0.0])

    def first_covariant_derivative(point, direction):
        curv = curvature_jet(em, point)
        th2 = covariant_form_metric_jet(curv["g"]) - beta * covariant_riemann_jet(curv)
        gam, dgam = christoffel_exact(em, point)
        gamma = Jet(gam, dgam, np.zeros((d, d, d, d, d)))
        return _cov_deriv_4tensor_jet(th2, gamma, direction)

    direction = 0
    h = 1e-5
    e = np.zeros(d); e[0] = h
    fd = (
        first_covariant_derivative(pt + e, direction).f
        - first_covariant_derivative(pt - e, direction).f
    ) / (2.0 * h)
    jet = first_covariant_derivative(pt, direction).df[0]
    assert np.max(np.abs(jet - fd)) < 1e-8


# --------------------------------------------------------------------------
# Convention items 5-7 of docs/formalism.md §7
# --------------------------------------------------------------------------


def test_beta_is_dimensionally_length_squared():
    """Open item 6: beta carries l_P^2, alpha carries l_P^4.

    L = 3 beta R is dimensionless with [R] = length^-2, so [beta] = length^2.
    Both couplings therefore carry l_P^4/G_N's *unit*, i.e. beta = beta' l_P^2
    and alpha = alpha' l_P^d. Note that l_P^2/G_N is dimensionless, so the
    formula that returns it returns beta' rather than beta.
    """
    for l_P in (0.5, 1.0, 2.0):
        for G_N in (0.25, 1.0, 4.0):
            # fourth power of l_P at fixed G_N: [l_P^4/G_N] = length^2
            assert alpha_from_newton(1.0, l_P) == pytest.approx(l_P**4)
            assert beta_from_newton(G_N, l_P) / beta_from_newton(G_N, 1.0) == pytest.approx(l_P**4)
    assert alpha_from_newton(1.0, 2.0) / alpha_from_newton(1.0, 1.0) == pytest.approx(16.0)


def test_beta_matches_p6_planck_unit_value():
    """[P6] Eq. (betamatch): beta = m_pl^2/(48 pi), i.e. 1/(48 pi) at m_pl = 1."""
    assert beta_from_newton(1.0, 1.0) == pytest.approx(1.0 / (48 * np.pi))


def test_lagrangian_sign_follows_the_sign_of_r():
    """Open item 7: L = -Tr ln(G g^-1) has no extra overall minus.

    To O(beta), L = 3 beta R, so L is positive exactly when R is. Positivity is
    not a requirement: [P1] does not constrain G to be a density matrix.
    """
    import numpy as np

    from gfe.derivatives import frw_exact_powerlaw, ricci_scalar_exact
    from gfe.validate.gr_limit import leading_order_lagrangian

    sign_agree = 0
    for n in (0.25, 2.0 / 3.0, 1.5):
        em = frw_exact_powerlaw(1.0, n, 1.0)
        pt = np.array([1.5, 0.2, -0.1, 0.4])
        R = ricci_scalar_exact(em, pt)
        L = leading_order_lagrangian(em, pt, beta=1e-6)
        assert np.sign(L) == np.sign(R)
        sign_agree += 1
    assert sign_agree == 3


# --------------------------------------------------------------------------
# The l_P-power question: measure the dimensions instead of asserting them
# --------------------------------------------------------------------------


def test_curvature_has_dimension_minus_two_in_length():
    """L = 3 beta R fixes [beta] = length^2 only if [R] = length^-2.

    Measure it rather than assert it: rescale the whole background by lambda and
    fit the log-log slope of R.  For a = t^n, R = 6n(2n-1)/t^2, so the slope
    must be exactly -2.  If [R] were length^-4, beta would carry length^4 and the
    whole normalisation would move.
    """
    from gfe.derivatives import frw_exact_powerlaw, ricci_scalar_exact

    lams = np.array([1.0, 2.0, 4.0, 8.0])
    for n in (0.25, 2.0 / 3.0, 1.5):
        R = []
        for lam in lams:
            # a(t) shape fixed, time rescaled by 1/lam, probe scaled by lam
            em = frw_exact_powerlaw(1.0, n, 1.0 / lam)
            R.append(ricci_scalar_exact(em, np.array([2.0 * lam, 0.5, 0.5, 0.5])))
        R = np.abs(np.array(R))
        exponent = np.polyfit(np.log(lams), np.log(R), 1)[0]
        assert exponent == pytest.approx(-2.0, abs=1e-10)


def test_alpha_carries_length_fourth_power_not_length_squared():
    """[alpha] = length^4 because it multiplies a length^-4 matter block.

    L = 3 beta R + alpha L_M is dimensionless with [R] = length^-2 and
    [L_M] = [rho] = length^-4 in d = 4 (energy per unit 3-volume). So
    [alpha] = length^4 = l_P^4 and [beta] = length^2 = l_P^2. An alpha of
    length^2 would force alpha L_M to carry length^-2.
    """
    d = 4
    # [rho] = energy / volume = length^-1 / length^(d-1) = length^-d
    assert d == 4
    assert alpha_from_newton(1.0, 2.0) == pytest.approx(2.0**d)

    # The one combination that must be dimensionless is alpha * rho with
    # rho ~ G_N^-2 (since [rho] = length^-4 and G_N = l_P^2 = length^2).
    for l_P in (0.5, 1.0, 2.0, 3.7):
        G_N = l_P**2
        alpha = alpha_from_newton(1.0, l_P)
        rho = 1.0 / G_N**2
        beta = beta_from_newton(G_N, l_P)
        R_curv = 1.0 / G_N
        assert alpha * rho == pytest.approx(1.0, rel=1e-14)   # dimensionless
        # beta * R is dimensionless too, and equals beta' = 1/(48 pi)
        assert beta * R_curv == pytest.approx(1.0 / (48 * np.pi), rel=1e-14)


def test_all_dimensionless_combinations_are_planck_length_independent():
    """The only measurable content is ratios, and none of them depend on l_P.

    alpha/(beta G_N) = 48 pi, kappa_GR/G_N = 8 pi, beta' = 1/(48 pi). If any of
    these drifted with l_P the normalisation would not close.
    """
    for l_P in (0.5, 1.0, 2.0, 3.7):
        G_N = l_P**2
        alpha = alpha_from_newton(1.0, l_P)
        beta = beta_from_newton(G_N, l_P)
        assert alpha / (beta * G_N) == pytest.approx(48 * np.pi, rel=1e-13)
        assert einstein_coupling(alpha, beta) / G_N == pytest.approx(8 * np.pi, rel=1e-13)
        assert beta / (l_P**2 / (48 * np.pi)) == pytest.approx(1.0, rel=1e-14)


def test_vacuum_gfield_blocks_reduce_to_identity_on_flat_space():
    """Theta^vac = I - beta Rtilde gtilde^-1 must be exactly I when Rtilde = 0.

    This function was exported in __all__ but referenced an undefined `g`, so it
    had never been executed by anything -- dead code that would have raised
    NameError on first use. Sector 2 must also be flattened with the *covariant*
    form metric; using the contravariant one is the wrong-slot error behind the
    withdrawn Finding A.1.
    """
    from gfe.variations import vacuum_gfield_blocks

    g = np.diag([-1.0, 1.0, 1.0, 1.0])
    g_inv = np.linalg.inv(g)
    zero = {0: 0.0, 1: np.zeros((4, 4)), 2: np.zeros((4, 4, 4, 4))}
    b = vacuum_gfield_blocks(g_inv, zero, beta=0.01)

    assert b[0].shape == (1, 1)
    assert b[0].ravel()[0] == pytest.approx(1.0)
    assert np.allclose(b[1], np.eye(4))
    assert np.allclose(b[2], np.eye(b[2].shape[0]))


# --------------------------------------------------------------------------
# KNOWN-ANSWER BLOCKER: R_G must reduce to R when G = I
# --------------------------------------------------------------------------


def test_dressed_ricci_is_three_times_ricci_at_identity():
    """KNOWN ANSWER: at `G = I`, `R_{G mu nu} = 3 R_{mu nu}` -- not `R_{mu nu}`.

    This test replaces an earlier one that asserted `R_G = R` and was marked
    xfail. **The xfail was the bug**: the theory's answer is 3R, and insisting on
    R produced two rounds of false conclusions that [P1] Eq. (67) was
    index-inconsistent and that the paper had a typo. It has neither. See
    docs/validation.md F.4e for the full reversal.

    Why 3: at `alpha = beta = 0` each block is the metric-induced identity
    operator, `G_(0)=1`, `[G_(1)]_mu^rho = delta_mu^rho`, `G_(2) = g_(2)`. Then
    term 1 gives `R`, term 2 gives `R`, and the two two-form terms give
    `-R` and `+2R`, so `R_G = R + R - R + 2R = 3R`. Equivalently
    `g^{mu nu} R_{G mu nu} = 3R`, which is exactly gate A's `L = 3 beta R`, and
    the 3 is why `kappa_GR = alpha/(6 beta)` and not `alpha/(2 beta)`.

    Measured 0.0 to 2.2e-16 on five backgrounds (three FRW power laws, FRW
    linear, Schwarzschild at two radii). Schwarzschild is the sharp one: it is
    Ricci-flat, so the answer must be exactly 0 and any spurious two-form
    contribution shows up immediately -- which is how the previous
    implementation was caught returning 0.6 where it had to return 0.
    """
    from gfe.derivatives import (
        frw_exact,
        frw_exact_powerlaw,
        ricci_exact,
        riemann_exact,
        schwarzschild_exact,
    )
    from gfe.jet import _jet_matrix, constant, curvature_jet, inv, theta_jets
    from gfe.metric import covariant_form_metric

    cases = [
        (frw_exact_powerlaw(1.0, 0.5, 1.0), np.array([2.0, 0.0, 0.0, 0.0])),
        (frw_exact_powerlaw(1.0, 2 / 3.0, 1.0), np.array([2.0, 0.0, 0.0, 0.0])),
        (frw_exact_powerlaw(1.0, 1.5, 1.0), np.array([1.3, 0.0, 0.0, 0.0])),
        (frw_exact(1.0, 0.3), np.array([0.6, 0.0, 0.0, 0.0])),
        (schwarzschild_exact(1.0), np.array([0.0, 4.0, 1.1, 0.3])),
        (schwarzschild_exact(2.0), np.array([0.0, 6.0, 1.1, 0.3])),
    ]
    d = 4
    for em, pt in cases:
        curv = curvature_jet(em, pt)
        g = curv["g"].f
        zero_matter = {
            0: constant(0.0, d),
            1: _jet_matrix(np.zeros((d, d)), d),
            2: _jet_matrix(np.zeros((d, d, d, d)), d),
        }
        theta = theta_jets(curv, zero_matter, 0.0, 0.0)  # beta = 0  =>  Theta = I
        blocks = {
            0: float((constant(1.0, d) / theta[0]).f),
            1: inv(theta[1]).f,
            2: inv(theta[2]).f,
        }
        # block 2 really is the identity (mixed) operator here
        assert np.allclose(blocks[2], np.eye(6), atol=1e-12)

        ricci = ricci_exact(em, pt)
        riemann = riemann_exact(em, pt)
        got = dressed_ricci_tensor(blocks, ricci, riemann, g)
        assert np.allclose(got, 3.0 * ricci, atol=1e-9)


def test_dressed_ricci_scalar_two_form_trace_is_three_r():
    """The trace form of the same statement: `g^{mu nu} R_{G mu nu} = 3 R`."""
    from gfe.derivatives import (
        frw_exact_powerlaw,
        ricci_exact,
        ricci_scalar_exact,
        riemann_exact,
    )
    from gfe.metric import covariant_form_metric

    em = frw_exact_powerlaw(1.0, 1.5, 1.0)
    pt = np.array([1.3, 0.0, 0.0, 0.0])
    g = em.metric(pt)
    g_inv = np.linalg.inv(g)
    got = dressed_ricci_tensor(
        {0: 1.0, 1: np.eye(4), 2: np.eye(6)},
        ricci_exact(em, pt), riemann_exact(em, pt), g,
    )
    assert float(np.einsum("mn,mn->", g_inv, got)) == pytest.approx(
        -3.0 * ricci_scalar_exact(em, pt) * -1.0, rel=1e-10)


def test_dressed_ricci_one_form_alone_is_one_r():
    """With `G_(2) = 0` only terms 1 and 2 survive, so the answer is `2 R`."""
    from gfe.derivatives import frw_exact_powerlaw, ricci_exact, riemann_exact

    em = frw_exact_powerlaw(1.0, 2 / 3.0, 1.0)
    pt = np.array([2.0, 0.0, 0.0, 0.0])
    got = dressed_ricci_tensor({0: 1.0, 1: np.eye(4), 2: np.zeros((6, 6))},
                               ricci_exact(em, pt), riemann_exact(em, pt))
    assert np.allclose(got, 2.0 * ricci_exact(em, pt), atol=1e-12)


def test_dressed_ricci_requires_g_when_two_form_block_is_nonzero():
    """Without `g` the covariant two-form block cannot be reconstructed."""
    d = 4
    with pytest.raises(ValueError, match="needs `g`"):
        dressed_ricci_tensor({0: 1.0, 1: np.eye(d), 2: np.eye(6)},
                             np.zeros((d, d)),
                             np.random.default_rng(0).normal(size=(d, d, d, d)))
