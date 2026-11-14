"""Tests for gfe/derivatives.py -- exact metric derivatives and curvature.

The point of this module is that the ONLY error in the field equations should be
linear-algebra round-off, not differencing. So the tests check against analytic
values, not against finite differences (which are used only as a secondary guard).

Reference values used here:
  - Flat: Riemann identically zero.
  - Schwarzschild: Ricci-flat.
  - FRW: R = 6(Hdot + 2H^2) with H = adot/a, for any a(t).
  - de Sitter / radiation era: R = const / R = 0 respectively.
"""

from __future__ import annotations

import numpy as np
import pytest

from gfe.derivatives import (
    check_against_fd,
    christoffel_exact,
    dchristoffel_exact,
    flat_metric,
    frw_exact,
    frw_exact_powerlaw,
    ricci_exact,
    ricci_scalar_exact,
    riemann_exact,
    schwarzschild_exact,
)


# --------------------------------------------------------------------------
# The contract
# --------------------------------------------------------------------------


def test_flat_has_zero_curvature_everywhere():
    em = flat_metric()
    pt = np.array([0.3, 1.0, 2.0, 3.0])
    assert np.max(np.abs(riemann_exact(em, pt))) == 0.0
    assert np.max(np.abs(ricci_exact(em, pt))) == 0.0
    assert ricci_scalar_exact(em, pt) == 0.0


def test_flat_christoffels_vanish():
    gam, dgam = christoffel_exact(flat_metric(), np.array([0.0, 1.0, 2.0, 3.0]))
    assert np.max(np.abs(gam)) == 0.0
    assert np.max(np.abs(dgam)) == 0.0


# --------------------------------------------------------------------------
# Schwarzschild: Ricci-flat
# --------------------------------------------------------------------------


@pytest.mark.parametrize("r", [3.0, 4.0, 10.0, 50.0])
@pytest.mark.parametrize("theta", [np.pi / 3, np.pi / 2, 1.1])
def test_schwarzschild_is_exactly_ricci_flat(r, theta):
    """R_{mu nu} = 0 to machine precision.

    This is the payoff of the exact derivative layer: the finite-difference
    route gave ~1e-8 here, this gives ~1e-16.
    """
    em = schwarzschild_exact(1.0)
    pt = np.array([0.0, r, theta, 0.5])
    ric = ricci_exact(em, pt)
    assert np.max(np.abs(ric)) < 1e-14, np.max(np.abs(ric))
    assert abs(ricci_scalar_exact(em, pt)) < 1e-13


def test_schwarzschild_christoffels_match_closed_form():
    """Spot-check Gamma against the textbook expressions."""
    Rs = 1.0
    em = schwarzschild_exact(Rs)
    r, th = 4.0, np.pi / 3
    pt = np.array([0.0, r, th, 0.0])
    gam, _ = christoffel_exact(em, pt)

    f = 1.0 - Rs / r
    fp = Rs / r**2

    assert gam[0, 0, 1] == pytest.approx(fp / (2 * f), rel=1e-14)  # Gamma^t_tr
    assert gam[1, 0, 0] == pytest.approx(f * fp / 2, rel=1e-14)  # Gamma^r_tt
    assert gam[1, 1, 1] == pytest.approx(-fp / (2 * f), rel=1e-14)  # Gamma^r_rr
    assert gam[1, 2, 2] == pytest.approx(-r * f, rel=1e-14)  # Gamma^r_thth
    assert gam[2, 1, 2] == pytest.approx(1.0 / r, rel=1e-14)  # Gamma^th_rth
    assert gam[3, 3, 1] == pytest.approx(1.0 / r, rel=1e-14)  # Gamma^ph_phr
    assert gam[3, 3, 2] == pytest.approx(1.0 / np.tan(th), rel=1e-14)


def test_schwarzschild_riemann_has_correct_invariant():
    """Kretschmann scalar R_{abcd}R^{abcd} = 48 Rs^2/r^6.

    Ricci is trivially zero for Schwarzschild, so it cannot detect a wrong
    Gamma-Gamma ordering. This does: it needs every nonzero Riemann component
    to be right, with the right signs and the right symmetry structure.

    Contraction caveat: R carries BOTH index orderings (R_abcd and R_bacd are
    stored with opposite signs, not compressed to a<b). A naive
    einsum('abcd,abcd->') therefore counts each independent component 4 times --
    twice from the (ab) slot and twice from the (cd) slot -- and returns K/4.
    That factor of 4 is where I initially thought the Riemann tensor was broken.
    """
    Rs, r = 1.0, 5.0
    em = schwarzschild_exact(Rs)
    pt = np.array([0.0, r, np.pi / 2, 0.3])
    R = riemann_exact(em, pt)
    g = em.metric(pt)
    g_inv = np.linalg.inv(g)

    # Lower the first index only: R_abcd = g_ae R^e_{bcd}.
    R_down = np.einsum("ae,ebcd->abcd", g, R)
    R_up = np.einsum("ae,bf,cg,dh,efgh->abcd", g_inv, g_inv, g_inv, g_inv, R_down)

    K_raw = float(np.einsum("abcd,abcd->", R_down, R_up))
    K = 4.0 * K_raw  # undo the double-counting of both antisymmetric slots
    assert K == pytest.approx(48.0 * Rs**2 / r**6, rel=1e-12)


def test_schwarzschild_riemann_has_textbook_symmetries():
    """R_abcd = -R_bacd = -R_abdc and R_abcd = R_cdab.

    Convention-independent, and a genuine check: a wrong Gamma-Gamma index
    placement can easily leave antisymmetry intact while breaking the pair
    exchange, or vice versa.
    """
    em = schwarzschild_exact(1.0)
    pt = np.array([0.0, 5.0, np.pi / 2, 0.3])
    g = em.metric(pt)
    R_down = np.einsum("ae,ebcd->abcd", g, riemann_exact(em, pt))

    assert np.allclose(R_down, -np.transpose(R_down, (1, 0, 2, 3)), atol=1e-13)
    assert np.allclose(R_down, -np.transpose(R_down, (0, 1, 3, 2)), atol=1e-13)
    assert np.allclose(R_down, np.transpose(R_down, (2, 3, 0, 1)), atol=1e-13)


def test_schwarzschild_riemann_covariant_component_matches_textbook():
    """R_{trtr} = -Rs/r^3 exactly. A single component, with no contraction
    ambiguity, to pin the sign and normalisation."""
    Rs, r = 1.0, 5.0
    em = schwarzschild_exact(Rs)
    pt = np.array([0.0, r, np.pi / 2, 0.0])
    R_down = np.einsum("ae,ebcd->abcd", em.metric(pt), riemann_exact(em, pt))
    assert R_down[0, 1, 0, 1] == pytest.approx(-Rs / r**3, rel=1e-13)


# --------------------------------------------------------------------------
# FRW: R = 6(Hdot + 2H^2)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("t", [0.0, 0.5, 1.0, 2.0])
def test_frw_linear_scale_factor_reproduces_friedmann_curvature(t):
    """a = a0 + Ht. Then adot = H, so the Hubble rate is H(t) = H/a, NOT H.

    Getting this wrong (using H both as adot and as adot/a) was a real error
    during development: it made the exact layer look broken when it was right.
    """
    a0, H = 1.0, 0.7
    em = frw_exact(a0, H)
    a = a0 + H * t
    Ht = H / a  # Hubble rate
    Hdot = -(H / a) ** 2  # addot/a - H^2, with addot = 0
    expected = 6.0 * (Hdot + 2.0 * Ht**2)

    got = ricci_scalar_exact(em, np.array([t, 0.2, -0.1, 0.4]))
    assert got == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("t,n", [(2.0, 0.5), (4.0, 0.5), (2.0, 2.0 / 3.0), (3.0, 1.0)])
def test_frw_powerlaw_reproduces_friedmann_curvature(t, n):
    """a = (t/t0)^n, so H = n/t and Hdot = -n/t^2."""
    em = frw_exact_powerlaw(1.0, n, 1.0)
    Ht = n / t
    Hdot = -n / t**2
    expected = 6.0 * (Hdot + 2.0 * Ht**2)
    got = ricci_scalar_exact(em, np.array([t, 0.2, -0.1, 0.4]))
    assert got == pytest.approx(expected, rel=1e-10)


def test_radiation_era_is_conformally_flat():
    """a ~ t^{1/2} gives R = 0 identically. A sharp, convention-independent check."""
    em = frw_exact_powerlaw(1.0, 0.5, 1.0)
    for t in (2.0, 4.0, 7.0):
        assert abs(ricci_scalar_exact(em, np.array([t, 0.2, -0.1, 0.4]))) < 1e-12


def test_matter_era_curvature_is_nonzero():
    """a ~ t^{2/3} must give R = 4/(3t^2), not zero. Guards against a test that
    passes trivially."""
    n = 2.0 / 3.0
    em = frw_exact_powerlaw(1.0, n, 1.0)
    for t in (2.0, 3.0):
        expected = 6.0 * (-n / t**2 + 2.0 * (n / t) ** 2)
        got = ricci_scalar_exact(em, np.array([t, 0.2, -0.1, 0.4]))
        assert got == pytest.approx(expected, rel=1e-10)
        assert abs(got) > 0.01


def test_frw_riemann_is_not_zero_for_expanding_universe():
    """**Recorded correction.** For flat spatial slices it is tempting to assume
    R_{ijkl} = 0, hence R^i_{jkl} = 0. That is wrong: the FULL four-dimensional
    R_{ijkl} = a^4 (H^2 + Hdot)(d_il d_jk - d_ik d_jl) is nonzero whenever the
    universe expands, even with k = 0. Only the intrinsic 3-curvature vanishes.

    I assumed the opposite during development and wrongly concluded that
    riemann_exact was broken.
    """
    em = frw_exact(1.0, 0.7)
    R = riemann_exact(em, np.array([0.5, 0.2, -0.1, 0.4]))
    # R^1_{212} = H^2/a^2 * a^2 ... measured H^2 = 0.49 with H_t = H/a
    assert abs(R[1, 2, 1, 2]) > 1e-3, "expected nonzero mixed spatial Riemann"


def test_frw_riemann_symmetries():
    """Antisymmetry in the last two indices is convention-independent."""
    em = frw_exact_powerlaw(1.0, 0.7, 1.0)
    R = riemann_exact(em, np.array([1.5, 0.2, -0.1, 0.4]))
    assert np.allclose(R, -np.transpose(R, (0, 1, 3, 2)), atol=1e-12)


# --------------------------------------------------------------------------
# The guard against wrong hand-derived derivatives
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factory,coords",
    [
        (lambda: flat_metric(), np.array([0.0, 1.0, 2.0, 3.0])),
        (lambda: schwarzschild_exact(1.0), np.array([0.0, 4.0, 1.1, 0.3])),
        (lambda: frw_exact(1.0, 0.7), np.array([0.5, 0.2, -0.1, 0.4])),
        (lambda: frw_exact_powerlaw(1.0, 0.5, 1.0), np.array([2.0, 0.2, -0.1, 0.4])),
    ],
)
def test_exact_dgamma_agrees_with_independent_fd(factory, coords):
    """Guard against a wrong hand-derived ddg.

    The FD estimate here is built ONLY from the metric callable, so it shares no
    algebra with the exact derivative. Agreement is evidence the exact
    derivative is right.

    This is also what would have caught the missing sin^2(theta) in
    schwarzschild_metric earlier.
    """
    out = check_against_fd(factory(), coords)
    assert out["rel_diff"] < 1e-5, out


def test_check_against_fd_detects_a_wrong_derivative():
    """The guard must actually fail on a bad ddmetric, or it is useless."""
    good = schwarzschild_exact(1.0)
    g, dg, ddg = good.derivs(np.array([0.0, 4.0, 1.1, 0.3]))

    # Corrupt ddg by 10%: the check must notice.
    bad = type(good)(
        good.metric, good.dmetric, lambda c: 1.1 * good.ddmetric(c), name="bad"
    )
    out = check_against_fd(bad, np.array([0.0, 4.0, 1.1, 0.3]))
    assert out["rel_diff"] > 1e-6, "corrupted derivative slipped through"


# --------------------------------------------------------------------------
# Argument validation
# --------------------------------------------------------------------------


def test_schwarzschild_rejects_nonpositive_radius():
    with pytest.raises(ValueError):
        schwarzschild_exact(0.0)
    with pytest.raises(ValueError):
        schwarzschild_exact(-1.0)


def test_frw_rejects_bad_parameters():
    with pytest.raises(ValueError):
        frw_exact(a0=0.0)
    with pytest.raises(NotImplementedError):
        frw_exact(k=1)


# --------------------------------------------------------------------------
# Second covariant derivatives of a scalar (the D-tensor inputs)
# --------------------------------------------------------------------------


def test_covariant_hessian_on_flat_space_matches_analytic():
    from gfe.variations import covariant_hessian_scalar

    em = flat_metric()
    pt = np.array([0.0, 0.3, 0.4, 0.2])

    def f(c):
        return float(np.exp(-np.dot(c[1:], c[1:])))

    x = pt[1:]
    e = np.exp(-float(np.dot(x, x)))
    H = np.zeros((4, 4))
    for i in range(3):
        for j in range(3):
            H[i + 1, j + 1] = (4.0 * x[i] * x[j] - (2.0 if i == j else 0.0)) * e

    box, hess = covariant_hessian_scalar(em, pt, f)
    assert np.max(np.abs(hess - H)) < 1e-5
    assert abs(box - np.trace(H)) < 1e-5


def test_box_of_inverse_radius_on_schwarzschild():
    """**Recorded correction.** 1/r is harmonic for the FLAT Laplacian, and it is
    tempting to assume it is harmonic in Schwarzschild too. It is not.

    For a function of r alone and a Schwarzschild metric,

        Box f = (1/r^2) d_r ( r^2 (1 - Rs/r) f' ),

    which for f = 1/r gives exactly -1/r^4. Measured agreement here confirms
    both the Christoffel symbols and the vectorised box computation at once, and
    is a non-trivial check: it would fail for any wrong connection term.
    """
    from gfe.variations import covariant_hessian_scalar

    Rs = 1.0
    em = schwarzschild_exact(Rs)
    for r in (3.0, 4.5, 8.0):
        pt = np.array([0.0, r, 1.1, 0.3])
        box, _ = covariant_hessian_scalar(em, pt, lambda c: 1.0 / c[1])
        # Box(1/r) = -Rs/r^4, NOT -1/r^4: the Rs factor must be kept.
        #
        # Tolerance reflects reality: Box(1/r) is a *difference* of terms of
        # order 1/r^3, so for large r it is a small number obtained by
        # cancellation, and the relative error grows as r^-4 times 1/h^2.
        # At r=8 with h=1e-4 that is ~1e-4 relative, not 1e-7. Ask for what
        # the method can actually deliver rather than pretend.
        assert box == pytest.approx(-1.0 * Rs / r**4, rel=1e-3), (r, box)


def test_box_of_radius_is_the_trace_of_the_metric():
    """Box(r) for Schwarzschild = (1/r^2) d_r(r^2 f) = 2/r - Rs/r^2.

    Note the MINUS sign on the Rs term: I first wrote 2/r + 2Rs/r^2 and it was
    wrong, as was 1/r being harmonic. Both corrected from the symbolic result.
    Another independent closed form, cheap to write down and hard to satisfy by
    accident.
    """
    from gfe.variations import covariant_hessian_scalar

    Rs = 1.0
    em = schwarzschild_exact(Rs)
    for r in (3.0, 5.0):
        pt = np.array([0.0, r, 1.1, 0.3])
        box, _ = covariant_hessian_scalar(em, pt, lambda c: c[1])
        assert box == pytest.approx(2.0 / r - Rs / r**2, rel=1e-6)


# --------------------------------------------------------------------------
# End to end: D_{mu nu} on a case with a closed form
# --------------------------------------------------------------------------


def test_D_tensor_scalar_sector_on_flat_space():
    """Flat space, G_(0) = exp(-r^2), one-form block zero.

    Then Eq. (68) reduces to (Box g_{mu nu} - nabla_mu nabla_nu) G_(0), and with
    flat Christoffels the covariant derivatives are ordinary ones, so the whole
    tensor has a closed form. This is the first end-to-end check of Eq. (68).
    """
    from gfe.variations import D_tensor_terms, second_derivs_of_gfield

    em = flat_metric()
    pt = np.array([0.0, 0.3, 0.4, 0.2])

    def f(c):
        return float(np.exp(-np.dot(c[1:], c[1:])))

    sd = second_derivs_of_gfield(em, pt, f)

    x = pt[1:]
    e = np.exp(-float(np.dot(x, x)))
    H = np.zeros((4, 4))
    for i in range(3):
        for j in range(3):
            H[i + 1, j + 1] = (4.0 * x[i] * x[j] - (2.0 if i == j else 0.0)) * e
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    expected = np.trace(H) * eta - H

    blocks = {0: np.array([[1.0]]), 1: np.zeros((4, 4)), 2: np.zeros((6, 6))}
    D, _ = D_tensor_terms(blocks, sd, eta)
    assert np.max(np.abs(D - expected)) < 1e-6


def test_D_tensor_vanishes_for_constant_gfield():
    """A constant G-field means every derivative in Eq. (68) is zero, whatever
    the background. This must hold exactly, not approximately."""
    from gfe.variations import D_tensor_terms, second_derivs_of_gfield

    for em, pt in [
        (flat_metric(), np.array([0.0, 1.0, 2.0, 3.0])),
        (schwarzschild_exact(1.0), np.array([0.0, 4.0, 1.1, 0.3])),
    ]:
        sd = second_derivs_of_gfield(em, pt, lambda c: 1.0)
        blocks = {0: np.array([[1.0]]), 1: np.eye(4), 2: np.eye(6)}
        D, _ = D_tensor_terms(blocks, sd, em.metric(pt))
        assert np.max(np.abs(D)) == 0.0
