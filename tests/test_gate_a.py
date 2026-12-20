"""Gate A: the low-coupling limit.

The gate PASSES: L -> 3 beta R, all three form sectors contributing exactly R.

These tests previously pinned a failure (finding A.1) that turned out to be a
bug here, not in the theory: the 2-form metric was built from g^{-1} and handed
to flatten_2form as if it were covariant. Both [P1] and arXiv:2611.09737 agree
that the sector-2 trace of the Riemann tensor equals R; the eigenvalues are
2K_ab with K_ab = R_abab/(g_aa g_bb). The tests below pin that agreement so the
slot confusion cannot return unnoticed.
"""

from __future__ import annotations

import numpy as np
import pytest

from gfe.derivatives import (
    frw_exact,
    frw_exact_powerlaw,
    ricci_scalar_exact,
    riemann_exact,
    schwarzschild_exact,
)
from gfe.metric import default_form_metric
from gfe.validate.gr_limit import (
    _lower_riemann,
    leading_order_lagrangian,
    loglog_slope,
    run,
    sector_traces,
    theta2_beta_trace,
)

POINTS = [
    (frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0), np.array([2.0, 0.2, -0.1, 0.4]), "pl 2/3"),
    (frw_exact_powerlaw(1.0, 0.25, 1.0), np.array([1.5, 0.2, -0.1, 0.4]), "pl 1/4"),
    (frw_exact(1.0, 0.7), np.array([0.8, 0.2, -0.1, 0.4]), "linear"),
]


@pytest.mark.parametrize("em,pt,label", POINTS, ids=[p[2] for p in POINTS])
def test_sectors_zero_and_one_reproduce_the_scalar_curvature(em, pt, label):
    """Eq. (58) holds for n = 0 and n = 1: each contributes exactly R."""
    t = sector_traces(em, pt)
    R = t["R"]
    assert R != 0.0
    assert t["trace_0"] == pytest.approx(R, rel=1e-12)
    assert t["trace_1"] == pytest.approx(R, rel=1e-12)


def test_riemann_exact_has_a_raised_first_index():
    """Trap: treating riemann_exact as all-lower gives plausible nonsense.

    Lowering the first index must reproduce R through the double contraction,
    and must produce a tensor antisymmetric in (a,b) and in (c,d).
    """
    em = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
    pt = np.array([2.0, 0.2, -0.1, 0.4])
    g = em.metric(pt)
    g_inv = np.linalg.inv(g)

    raised = riemann_exact(em, pt)
    lower = _lower_riemann(g, raised)

    assert np.max(np.abs(lower + lower.transpose(1, 0, 2, 3))) < 1e-14
    assert np.max(np.abs(lower + lower.transpose(0, 1, 3, 2))) < 1e-14
    assert np.einsum("ab,cd,acbd->", g_inv, g_inv, lower) == pytest.approx(
        ricci_scalar_exact(em, pt), rel=1e-12
    )


def test_the_double_contraction_of_riemann_equals_r_and_vanishes_when_r_does():
    """g^{ab} g^{cd} R_acbd = R identically, including on Ricci-flat space."""
    for em, pt, _ in POINTS:
        g = em.metric(pt)
        g_inv = np.linalg.inv(g)
        lower = _lower_riemann(g, riemann_exact(em, pt))
        assert np.einsum("ab,cd,acbd->", g_inv, g_inv, lower) == pytest.approx(
            ricci_scalar_exact(em, pt), rel=1e-12
        )

    em = schwarzschild_exact(1.0)
    pt = np.array([0.0, 4.0, 1.1, 0.3])
    g = em.metric(pt)
    lower = _lower_riemann(g, riemann_exact(em, pt))
    assert np.einsum("ab,cd,acbd->", np.linalg.inv(g), np.linalg.inv(g), lower) == (
        pytest.approx(0.0, abs=1e-14)
    )


@pytest.mark.parametrize("em,pt,label", POINTS, ids=[p[2] for p in POINTS])
def test_sector_two_reproduces_the_scalar_curvature(em, pt, label):
    """The real Theta_(2) block contributes exactly beta*R, as [P1] requires.

    This is the [P1] claim "the trace of the Riemann tensor is equal to the Ricci
    scalar", made concrete. It failed while the 2-form metric was built in the
    wrong slot (contravariant handed in where covariant was needed), which gave
    9/8 * R on one background and 74 * R on another.
    """
    t = sector_traces(em, pt)
    ratio = theta2_beta_trace(em, pt) / t["R"]
    assert ratio == pytest.approx(1.0, abs=1e-8)


def test_sector_two_trace_matches_the_eigenvalue_formula_from_arxiv_2611_09737():
    """Tr R_(2) = sum_{a<b} 2 R_abab/(g_aa g_bb) = R.

    Both sides of this identity are independent routes: the left is my
    flattening, the right is the eigenvalue statement in arXiv:2611.09737
    App. A. They agreed first time on a diagonal background, which is why this
    is the check that settled finding A.1.
    """
    for em, pt, _ in POINTS:
        g = em.metric(pt)
        r_lower = _lower_riemann(g, riemann_exact(em, pt))
        diag = np.diag(g)
        eigenvalues = [
            2.0 * r_lower[a, b, a, b] / (diag[a] * diag[b])
            for a in range(4)
            for b in range(a + 1, 4)
        ]
        # Zeros are exact here, not approximate.
        assert sum(eigenvalues) == pytest.approx(ricci_scalar_exact(em, pt), rel=1e-12)


def test_sector_two_trace_vanishes_on_a_ricci_flat_background():
    """On Schwarzschild R = 0, so the sector-2 trace must vanish too."""
    em = schwarzschild_exact(1.0)
    pt = np.array([0.0, 4.0, 1.1, 0.3])
    assert abs(theta2_beta_trace(em, pt)) < 1e-12


def test_two_form_metric_is_indefinite_on_a_lorentzian_background():
    """Why sector 2 cannot be invariant: g_(2) has mixed signs.

    On a Euclidean metric it is the identity, so the flattening normalisation is
    right; the indefiniteness is a signature effect, not a bug.
    """
    em = frw_exact_powerlaw(1.0, 0.25, 1.0)
    pt = np.array([1.5, 0.2, -0.1, 0.4])
    g2 = default_form_metric(np.linalg.inv(em.metric(pt)))

    from gfe.forms import _antisymmetrize_2form, bivector_basis

    basis = bivector_basis(4)
    A = _antisymmetrize_2form(g2)
    gF = np.array([[2 * A[m, n, r, s] for (r, s) in basis] for (m, n) in basis])

    diag = np.diag(gF)
    assert np.any(diag < 0) and np.any(diag > 0)

    euclid = default_form_metric(np.eye(4))
    B = _antisymmetrize_2form(euclid)
    gF_e = np.array([[2 * B[m, n, r, s] for (r, s) in basis] for (m, n) in basis])
    assert np.allclose(gF_e, np.eye(6))


def test_lagrangian_is_3_beta_r():
    """L -> 3 beta R: slope 1 on a log-log plot, coefficient 3."""
    em, pt, _ = POINTS[1]
    R = ricci_scalar_exact(em, pt)
    betas = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
    Ls = [leading_order_lagrangian(em, pt, beta=b) for b in betas]

    fit = loglog_slope(betas, Ls, R)
    assert fit["slope"] == pytest.approx(1.0, abs=1e-3)

    # L/(3 beta R) approaches 1 linearly in beta, so extrapolate against beta
    # rather than trusting the smallest point: the O(beta) correction is real.
    ratios = np.asarray(Ls) / (np.asarray(betas) * 3.0 * R)
    A = np.vstack([betas, np.ones_like(betas)]).T
    intercept = np.linalg.lstsq(A, ratios, rcond=None)[0][1]
    assert intercept == pytest.approx(1.0, abs=1e-8)


def test_gate_a_passes():
    result = run()
    assert result["passed"] is True
    assert result["sectors_0_1_agree_with_R"] is True
    assert result["sector_2_agrees_with_R"] is True
    assert result["linear_in_beta"] is True
    assert result["field_equation_reduces_to_gr"] is True
    assert result["lagrangian_coefficient"] == pytest.approx(1.0, abs=1e-8)
    fe = result["field_equation"]
    assert fe["slope"] == pytest.approx(1.0, abs=0.05)
    assert fe["smallest_beta_rel_error"] < 1e-4
    assert fe["smallest_beta_D_norm"] < 1e-3
    assert fe["smallest_beta_lambda_G"] < 1e-3


def test_field_equation_gr_limit_on_ricci_flat_schwarzschild():
    """On Ricci-flat Schwarzschild, `3 G = 0` and finite-beta `|LHS| = O(beta^2)`."""
    from gfe.validate.gr_limit import field_equation_gr_limit

    em = schwarzschild_exact(1.0)
    pt = np.array([0.0, 4.0, 1.1, 0.3])
    fe = field_equation_gr_limit(em, pt, betas=(1e-2, 1e-3, 1e-4))
    assert fe["passed"] is True
    assert fe["slope"] == pytest.approx(2.0, abs=0.05)
    assert fe["smallest_beta_rel_error"] < 1e-9


def test_flatten_form_sector_two_uses_the_covariant_form_metric():
    """Regression: the slot that broke finding A.1.

    N_(2) must come from pairing the covariant G_(2) with the COVARIANT 2-form
    metric. Handing in default_form_metric(g_inv) instead left a normalisation
    error that made the sector-2 trace stop equalling R.
    """
    from gfe.forms import flatten_form
    from gfe.metric import covariant_form_metric, default_form_metric

    em, pt, _ = POINTS[1]
    g = em.metric(pt)
    g_inv = np.linalg.inv(g)
    r_lower = _lower_riemann(g, riemann_exact(em, pt))
    R = ricci_scalar_exact(em, pt)

    from gfe.forms import flatten_2form

    # The covariant route reproduces R.
    assert np.trace(flatten_2form(covariant_form_metric(g), r_lower)) == pytest.approx(
        R, rel=1e-10
    )
    # The contravariant route does not, which is exactly the bug.
    assert abs(
        np.trace(flatten_2form(default_form_metric(g_inv), r_lower)) - R
    ) > 0.01 * abs(R)
    # And flatten_form dispatches to the covariant one.
    np.testing.assert_allclose(
        flatten_form(g, g_inv, r_lower, 2),
        flatten_2form(covariant_form_metric(g), r_lower),
    )
