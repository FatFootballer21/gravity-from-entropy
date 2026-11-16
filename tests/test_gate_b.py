"""Gate B: the Schwarzschild QRE obeys the area law.

Source: [A3] arXiv:2501.09491v3.

Two recorded discrepancies are withdrawn here (see docs/validation.md):
B.1 and B.2 both came from scanning Rs at fixed M while substituting Rs = 2GM.
With M and Rs kept consistent the chain Eq. 37 -> 38 -> 41/43 is exact.
"""

from __future__ import annotations

import numpy as np
import pytest

from gfe.validate.area_law import (
    R0,
    area_law_coefficient,
    closed_form,
    entropy,
    lagrangian,
    r0,
    run,
)

BETA = 0.01
G = 1.0


# --------------------------------------------------------------------------
# The Lagrangian and the integration boundary
# --------------------------------------------------------------------------


def test_lagrangian_vanishes_at_large_r():
    """Far from the hole the curvature factor x is small and L -> 0."""
    assert abs(lagrangian(1.0e4, 2.0, BETA, G)) < 1e-10


def test_lagrangian_is_positive_everywhere_on_schwarzschild():
    """L = -ln[(1-2x)^2(1+x)^4] is O(beta^2) here and positive.

    The linear terms in x cancel exactly: (1-2x)^2(1+x)^4 = 1 + 6x^2 + ... So
    the effect is quadratic in the coupling, which is why a Ricci-flat metric has
    an entropy at all.
    """
    Rs = 100.0
    lo = r0(Rs, BETA, G)
    for factor in (1.001, 1.05, 1.3, 2.0, 10.0):
        assert lagrangian(lo * factor, Rs, BETA, G) > 0.0


def test_lagrangian_series_is_six_x_squared():
    """L = 6x^2 + O(x^3) with x = beta G Rs / r^3."""
    import sympy as sp

    x = sp.symbols("x", positive=True)
    L = -sp.log((1 - 2 * x) ** 2 * (1 + x) ** 4)
    series = sp.series(L, x, 0, 4).removeO()
    assert sp.expand(series - 6 * x**2 - 4 * x**3) == 0


def test_lagrangian_is_still_defined_just_below_r0_but_grows():
    """r_0 is where the block Delta stops being positive definite, not where
    this scalar stops being defined.

    L = -ln[(1-2x)^2(1+x)^4] is even in (1-2x), so it stays finite on both sides
    of x = 1/2; the squared factor is what makes it so. What happens at r_0 is
    that the eigenvalue crosses zero and the logarithm starts growing, which is
    why [A3] integrates only above r_0. Pinned because "raises below r_0" is the
    tempting wrong assertion.
    """
    Rs = 100.0
    lo = r0(Rs, BETA, G)
    below = lagrangian(lo * 0.99, Rs, BETA, G)
    above = lagrangian(lo * 1.01, Rs, BETA, G)
    assert np.isfinite(below)
    # L is largest at the edge and falls away on both sides.
    at_edge = lagrangian(lo * 1.0 + 1e-12, Rs, BETA, G)
    assert at_edge > above > 0.0

    # And the entropy integral does refuse to start below R_0 entirely.
    with pytest.raises(ValueError):
        entropy(R0(BETA, G) * 0.5, R0(BETA, G) * 0.25 / G, BETA, G)


def test_r0_and_R0_are_consistent():
    """r_0(2GM) <= R_0 exactly when Rs >= R_0, which is the defining condition."""
    Rb = R0(BETA, G)
    assert r0(Rb, BETA, G) == pytest.approx(Rb, rel=1e-12)
    with pytest.raises(ValueError):
        entropy(Rb * 0.5, Rb * 0.25 / G, BETA, G)


# --------------------------------------------------------------------------
# The numerical integral against [A3] Eq. 37
# --------------------------------------------------------------------------


@pytest.mark.parametrize("M", [50.0, 100.0, 200.0])
def test_numerical_integral_matches_the_closed_form(M):
    """Independent quadrature reproduces [A3] Eq. 37.

    This is the load-bearing check for gate B: if the integrand or the measure
    were wrong, the closed form would not agree.
    """
    Rs = 2.0 * G * M
    num = entropy(Rs, M, BETA, G)
    clo = closed_form(Rs, M, BETA, G)
    assert num == pytest.approx(clo, rel=1e-6)


# --------------------------------------------------------------------------
# The area law
# --------------------------------------------------------------------------


@pytest.mark.parametrize("M", [50.0, 200.0, 800.0])
def test_entropy_is_proportional_to_area(M):
    """S -> C A/(4G) with C = 32 ln(3/2) beta tau'."""
    Rs = 2.0 * G * M
    S = entropy(Rs, M, BETA, G)
    A = 16.0 * np.pi * G**2 * M**2
    C = area_law_coefficient(BETA, G)
    assert S == pytest.approx(C * A / (4.0 * G), rel=1e-4)


def test_area_law_coefficient_matches_the_paper():
    """[A3]: C = 32 ln(3/2) beta tau' ~ 12.9749 beta tau'."""
    assert area_law_coefficient(1.0, 1.0, 1.0) == pytest.approx(12.974883, rel=1e-6)


def test_entropy_scales_linearly_with_beta():
    """C is linear in beta, so S/beta is beta-independent to the same accuracy."""
    M = 400.0
    Rs = 2.0 * G * M
    A = 16.0 * np.pi * G**2 * M**2
    ratios = [
        entropy(Rs, M, b, G) / (b * A / (4.0 * G))
        for b in (0.005, 0.01, 0.02)
    ]
    assert max(ratios) - min(ratios) < 1e-4


def test_entropy_scales_linearly_with_tau_prime():
    """tau' is a free normalisation; S must be exactly linear in it."""
    M = 100.0
    Rs = 2.0 * G * M
    s1 = entropy(Rs, M, BETA, G, tau_prime=1.0)
    s2 = entropy(Rs, M, BETA, G, tau_prime=2.5)
    assert s2 / s1 == pytest.approx(2.5, rel=1e-12)


def test_doubling_mass_scales_entropy_by_four():
    """A ~ M^2 at fixed couplings, so S must scale by 4."""
    s1 = entropy(2.0 * G * 200.0, 200.0, BETA, G)
    s2 = entropy(2.0 * G * 400.0, 400.0, BETA, G)
    assert s2 / s1 == pytest.approx(4.0, rel=5e-3)


def test_entropy_tends_to_zero_at_the_boundary():
    """S -> 0 as Rs -> R_0, approached from above."""
    Rb = R0(BETA, G)
    values = [
        entropy(Rb * f, Rb * f / (2.0 * G), BETA, G)
        for f in (1.5, 1.2, 1.05, 1.01)
    ]
    for earlier, later in zip(values, values[1:]):
        assert abs(later) < abs(earlier)
    # Measured 0.044 at Rs/R_0 = 1.01. The falloff is logarithmic in the edge
    # separation, not linear, so a 1e-2 threshold would be wrong.
    assert abs(values[-1]) < 0.1 * abs(values[0])


def test_gate_b_passes():
    result = run()
    assert result["passed"] is True


# --------------------------------------------------------------------------
# Withdrawn discrepancies B.1 and B.2
# --------------------------------------------------------------------------


def test_eq37_asymptotes_to_eq38():
    """WITHDRAWN B.1: Eq. 37 DOES asymptote to Eq. 38.

    The earlier "factor 100" came from scanning Rs at fixed M while substituting
    Rs = 2GM. Eq. 38 is S = 64 pi M tau' beta ln(3/2) Rs; Eq. 37 must approach
    it as O(1/M^2).
    """
    def eq38(Rs, M, beta=1.0, tau=1.0):
        return 64.0 * np.pi * M * tau * beta * np.log(1.5) * Rs

    ratios = []
    for M in (50.0, 200.0, 800.0):
        Rs = 2.0 * G * M
        ratios.append(closed_form(Rs, M, 0.01, G) / eq38(Rs, M, 0.01))
    assert ratios[-1] == pytest.approx(1.0, abs=1e-5)
    # and the agreement improves with M
    assert abs(ratios[-1] - 1.0) < abs(ratios[0] - 1.0)


def test_eq37_reproduces_the_area_law_with_rs_equals_2gm():
    """WITHDRAWN B.2: Eq. 41+43 follow from Eq. 38 once Rs = 2GM is imposed."""
    M = 1000.0
    Rs = 2.0 * G * M
    A = 16.0 * np.pi * G**2 * M**2
    C = area_law_coefficient(0.01, G)
    assert closed_form(Rs, M, 0.01, G) == pytest.approx(C * A / (4.0 * G), rel=1e-5)


def test_closed_form_is_numerically_stable_at_large_rs():
    """The printed bracket cancels to O(Rs) from terms of O(Rs^3 ln Rs).

    Evaluated literally in float64 that loses all precision beyond Rs ~ 1e6:
    measured bracket/Rs falls from 0.0243279065 to 0.0164 at Rs = 1e6 and to
    -1.7e2 at Rs = 1e8. 50-digit arithmetic confirms the true value is the
    constant. This test pins the regrouped form against that collapse.
    """
    from gfe.validate.area_law import area_law_coefficient

    beta = 0.01
    # C A/(4G) with A = 16 pi G^2 M^2, Rs = 2GM; so closed_form should equal it.
    for Rs in (1e4, 1e6, 1e8):
        M = Rs / 2.0
        A = 16.0 * np.pi * M**2
        C = area_law_coefficient(beta)
        assert closed_form(Rs, M, beta) == pytest.approx(C * A / 4.0, rel=1e-9)
