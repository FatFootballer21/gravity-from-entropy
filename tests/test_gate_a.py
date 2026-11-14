"""Gate A: the low-coupling limit.

The gate FAILS, and these tests pin both the failure and everything around it
that is correct, so a future "fix" cannot quietly satisfy the wrong thing.
See docs/validation.md, finding A.1.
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
def test_sector_two_does_not_reproduce_the_scalar_curvature(em, pt, label):
    """FINDING A.1, pinned as a failure.

    The real Theta_(2) block does not contribute beta*R. If someone later makes
    this test pass by making the block equal to the double contraction, they
    have changed the theory, not fixed a bug.
    """
    t = sector_traces(em, pt)
    kernel = theta2_beta_trace(em, pt)
    ratio = kernel / t["R"]
    assert abs(ratio - 1.0) > 0.1, (
        f"sector 2 now appears to contribute R (ratio {ratio}); finding A.1 "
        "would need revisiting"
    )


def test_sector_two_ratio_is_not_a_fixed_multiple():
    """No constant can absorb the sector-2 error: the ratio varies by ~100x."""
    ratios = [theta2_beta_trace(em, pt) / sector_traces(em, pt)["R"] for em, pt, _ in POINTS]
    assert min(ratios) < 1.5
    assert max(ratios) > 20.0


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


def test_lagrangian_is_linear_in_beta_with_coefficient_25_over_8():
    """L is exactly linear in beta, but the coefficient is 3.125, not 3."""
    em, pt, _ = POINTS[1]
    R = ricci_scalar_exact(em, pt)
    betas = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
    Ls = [leading_order_lagrangian(em, pt, beta=b) for b in betas]

    fit = loglog_slope(betas, Ls, R)
    assert fit["slope"] == pytest.approx(1.0, abs=1e-3)
    assert fit["smallest_beta_ratio"] == pytest.approx(25.0 / 24.0, rel=1e-5)


def test_gate_a_reports_failure_with_the_reason_isolated():
    result = run()
    assert result["passed"] is False
    assert result["sectors_0_1_agree_with_R"] is True
    assert result["sector_2_agrees_with_R"] is False
    assert result["linear_in_beta"] is True
    assert "sector 2" in result["finding_A1"]
