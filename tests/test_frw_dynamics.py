"""Phase 3 rung 1: the general flat-FRW mode basis.

Gate C evaluated the Lagrangian on power-law histories, where `Hdot/H^2` is
constant, so its `omega_k` table only describes power laws. These tests pin the
generalisation to arbitrary histories, as a function of `(H, Hdot)`.
"""

from __future__ import annotations

import numpy as np
import pytest

from gfe.frw_dynamics import (
    A_CLOSED,
    B_CLOSED,
    DEGENERACY,
    curvature_lagrangian,
    curvature_modes,
    curvature_u,
    frw_from_a,
    frw_taylor,
    lambda_G,
    mode_basis,
    mode_identity_check,
)

COORDS = np.array([0.0, 0.5, 0.5, 0.5])


# ---------------------------------------------------------------------------
# The modes reproduce the closed-form FRW relations
# ---------------------------------------------------------------------------


def test_modes_match_the_closed_form_frw_relations():
    """R = 12H^2+6Hdot, R^0_0 = 3H^2+3Hdot, R^i_i = 3H^2+Hdot, ..."""
    H, H_dot = 0.5, 0.05
    # a = 1 + c1 t + c2 t^2 with c1 = H, 2 c2 - c1^2 = Hdot
    em = frw_taylor(1.0, H, 0.5 * (H_dot + H * H))
    m = curvature_modes(em, COORDS)

    assert m[0] == pytest.approx(12 * H * H + 6 * H_dot, rel=1e-12)   # R
    assert m[1] == pytest.approx(3 * H * H + 3 * H_dot, rel=1e-12)    # R^0_0
    assert m[2] == pytest.approx(3 * H * H + 1 * H_dot, rel=1e-12)    # R^i_i
    assert m[3] == pytest.approx(2 * H * H + 2 * H_dot, rel=1e-12)    # 2R_0i^0i
    assert m[4] == pytest.approx(2 * H * H + 0 * H_dot, rel=1e-12)    # 2R_ij^ij


def test_de_sitter_matches_the_analytic_curvature():
    """Pure de Sitter (Hdot = 0) has R = 12H^2 and R_0i^0i = H^2."""
    H = 0.7
    m = curvature_modes(frw_taylor(1.0, H, 0.5 * H * H), COORDS)
    assert m[0] == pytest.approx(12 * H * H, rel=1e-12)
    assert m[3] == pytest.approx(2 * H * H, rel=1e-12)


def test_empty_frame_gives_zero_curvature():
    """H = Hdot = 0 must give exactly zero modes, not tiny ones."""
    m = curvature_modes(frw_taylor(1.0, 0.0, 0.0), COORDS)
    assert np.allclose(m, 0.0, atol=1e-14)


# ---------------------------------------------------------------------------
# The identity, on histories gate C could not reach
# ---------------------------------------------------------------------------


def test_degeneracy_sum_equals_three_times_ricci():
    """sum_k z_k mode_k = 3R for ANY flat FRW history, not just power laws.

    z = (1,1,3,3,3). This is why gate C's `sum z_k omega_k = 3R/H^2` held: it is
    a special case of this, evaluated where Hdot/H^2 happens to be constant.
    """
    check = mode_identity_check()
    assert check["passes"]
    assert check["worst_identity_error"] < 1e-9


def test_modes_are_independent_of_third_and_fourth_taylor_coefficients():
    """(a, adot, addot) exhausts the arguments.

    Textbook for the Ricci tensor, which needs only two derivatives of g. The
    test exists to pin that the extraction is not silently reading a higher
    derivative -- not to claim new physics.
    """
    check = mode_identity_check()
    assert check["worst_higher_derivative_drift"] < 1e-9


# ---------------------------------------------------------------------------
# The measured basis
# ---------------------------------------------------------------------------


def test_measured_basis_reproduces_the_closed_forms():
    """The fitted (A_k, B_k) must land on [12,3,3,2,2] and [6,3,1,2,0]."""
    b = mode_basis()
    assert b["closed_form_match"]
    assert np.max(b["residuals"]) < 1e-12
    assert np.allclose(b["A"], A_CLOSED, atol=1e-12)
    assert np.allclose(b["B"], B_CLOSED, atol=1e-12)


def test_basis_sums_are_36_and_18():
    """sum z A = 36, sum z B = 18, i.e. 3R = 36H^2 + 18Hdot."""
    b = mode_basis()
    assert b["sum_zA"] == pytest.approx(36.0, rel=1e-12)
    assert b["sum_zB"] == pytest.approx(18.0, rel=1e-12)


def test_basis_fit_is_not_sensitive_to_a_misscaled_hdot():
    """Guard against the a'' = c2 vs 2*c2 slip.

    Using Hdot = c2/c0 - H^2 instead of 2*c2/c0 - H^2 still fits with a
    near-zero residual -- the error is absorbed into (A_k, B_k) -- but it gives
    A_k = 18, 6, 4, 4, 2 rather than the closed forms. The self-check against
    A_CLOSED is the only thing that catches it, so this test pins that the
    wrong convention does NOT reproduce the closed forms.
    """
    design = []
    values = []
    for c1, c2 in ((0.5, 0.150), (0.8, 0.050), (0.2, 0.250),
                   (-0.3, 0.200), (0.6, -0.100)):
        em = frw_taylor(1.0, c1, c2)
        H = c1
        wrong_hdot = c2 - H * H          # the slip
        design.append([H * H, wrong_hdot])
        values.append(curvature_modes(em, COORDS))
    design = np.array(design)
    values = np.array(values)

    A_wrong = np.array([
        np.linalg.lstsq(design, values[:, k], rcond=None)[0][0] for k in range(5)
    ])
    # It fits fine here (full rank, 4 points), ...
    assert np.max(np.abs(A_wrong - A_CLOSED)) > 1.0
    # ... but the measured closed forms reject it.
    b = mode_basis()
    assert np.max(np.abs(b["A"] - A_CLOSED)) < 1e-12


# ---------------------------------------------------------------------------
# Lagrangian and Lambda_G
# ---------------------------------------------------------------------------


def test_lagrangian_reduces_to_three_beta_R_at_small_coupling():
    """L = -sum z ln(1-u) -> sum z u = 3 beta R as beta -> 0."""
    H, H_dot = 0.5, 0.05
    R = 6.0 * (H_dot + 2.0 * H * H)
    for beta in (1e-2, 1e-3, 1e-4):
        u = curvature_u(H, H_dot, beta)
        L = curvature_lagrangian(u)
        assert L / (3.0 * beta * R) == pytest.approx(1.0, abs=5e-2)
    # and the ratio converges linearly in beta
    ratios = []
    for beta in (1e-3, 1e-4, 1e-5):
        u = curvature_u(H, H_dot, beta)
        ratios.append(curvature_lagrangian(u) / (3.0 * beta * R) - 1.0)
    assert ratios[1] / ratios[0] == pytest.approx(0.1, rel=0.2)


def test_lambda_G_is_non_negative_and_vanishes_only_on_flat_space():
    """[P1] Eq. (64): Lambda_G >= 0, = 0 iff u = 0, i.e. iff R = 0 = Hdot."""
    assert lambda_G(0.0, 0.0, beta=0.01) == pytest.approx(0.0, abs=1e-30)
    for H, H_dot in ((0.5, 0.05), (0.1, -0.2), (-0.4, 0.3)):
        assert lambda_G(H, H_dot, beta=0.01) > 0.0


def test_lambda_G_scales_as_beta_times_curvature_squared():
    """Lambda_G ~ (1/4 beta) sum z u^2 ~ beta (curvature)^2 at small beta.

    u is O(beta), so the leading term is O(beta), NOT O(1): the deviation from
    GR is suppressed by one power of the coupling, which is the measured
    statement phase 3 turns on.
    """
    H, H_dot = 0.5, 0.05
    vals = [lambda_G(H, H_dot, beta=b) for b in (1e-3, 1e-4, 1e-5)]
    for a, b in zip(vals, vals[1:]):
        assert a / b == pytest.approx(10.0, rel=0.05)


def test_lagrangian_raises_at_the_domain_boundary():
    """1 - u_k <= 0 is where Theta stops being positive definite."""
    with pytest.raises(ValueError):
        curvature_lagrangian(np.array([0.5, 0.5, 0.5, 0.5, 1.0]))
    with pytest.raises(ValueError):
        curvature_lagrangian(np.array([0.5, 0.5, 0.5, 0.5, 2.0]))


def test_frw_from_a_requires_an_unambiguous_time_symbol():
    import sympy as sp

    t, s = sp.symbols("t s", real=True)
    with pytest.raises(ValueError):
        frw_from_a(sp.exp(t) * sp.exp(s))
    # with an explicit symbol it is fine
    em = frw_from_a(sp.exp(t), t)
    assert em.metric([0.0, 0.0, 0.0, 0.0])[1, 1] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# The Hamiltonian constraint = the Modified Friedmann equation
# ---------------------------------------------------------------------------


def test_constraint_reduces_to_minus_36_beta_H_squared():
    """The GR limit of C = L - H L_H - Hdot L_Hdot is -36 beta H^2.

    This is the sharp check on the derivation: L = 18 beta (Hdot + 2H^2) gives
    L_H = 72 beta H and L_Hdot = 18 beta, and the Euler combination collapses to
    -36 beta H^2 with Hdot cancelling identically. Dropping the factor 2 in
    L_H (using 36 beta H) leaves -36 beta H^2 + 36 beta H^2 = 0 instead, i.e. it
    would make the constraint vacuous -- so this test pins the whole derivation.
    """
    from gfe.frw_dynamics import friedmann_constraint

    for H, H_dot in ((0.5, 0.05), (0.2, -0.1), (0.8, 0.3)):
        target = -36.0 * H * H
        ratios = []
        for beta in (1e-3, 1e-4, 1e-5):
            ratios.append(friedmann_constraint(H, H_dot, beta) / (beta * target))
        # converges to 1 linearly in beta
        assert ratios[-1] == pytest.approx(1.0, abs=1e-4)
        assert abs(ratios[-1] - 1.0) < abs(ratios[0] - 1.0)


def test_constraint_is_independent_of_Hdot_in_the_GR_limit():
    """Hdot cancels exactly at leading order, as the Euler identity requires."""
    from gfe.frw_dynamics import friedmann_constraint

    H, beta = 0.4, 1e-6
    vals = [friedmann_constraint(H, hd, beta) / (beta * -36.0 * H * H)
            for hd in (-0.2, 0.0, 0.2)]
    assert max(vals) - min(vals) < 1e-5


def test_vacuum_constraint_forces_H_zero():
    """No self-accelerating vacuum: C <= 0 with equality only at H = 0.

    Lambda_G is O(beta H^4) while the constraint's leading term is
    -36 beta H^2, and a quartic cannot cancel a quadratic. So the flat-FRW
    vacuum solution is Minkowski, exactly as in GR.
    """
    from gfe.frw_dynamics import solve_hdot, vacuum_constraint_ceiling

    assert solve_hdot(0.0, beta=1e-3) == pytest.approx(0.0)

    maxC, _ = vacuum_constraint_ceiling(0.0, beta=1e-3)
    assert maxC == pytest.approx(0.0, abs=1e-15)

    for H in (0.01, 0.05, 0.2):
        maxC, _ = vacuum_constraint_ceiling(H, beta=1e-3)
        assert maxC < 0.0
        assert np.isnan(solve_hdot(H, beta=1e-3))


def test_vacuum_constraint_ceiling_is_minus_36_beta_H_squared_to_leading_order():
    """The ceiling VALUE is -36 beta H^2; its location is displaced from Hdot = 0.

    The value is the physics: it is the GR result the constraint must reproduce,
    and it is strictly negative for H > 0, which is what forbids a vacuum
    solution.
    """
    from gfe.frw_dynamics import vacuum_constraint_ceiling

    for H in (0.05, 0.1, 0.2):
        maxC, _ = vacuum_constraint_ceiling(H, beta=1e-4)
        assert maxC / (-36.0 * 1e-4 * H * H) == pytest.approx(1.0, abs=1e-3)


def test_ceiling_is_displaced_from_Hdot_zero_by_the_cross_term():
    """The argmax sits at about -3.52 H^2, not at 0.

    dC/dHdot = -H L_H,Hdot - Hdot L_Hdot,Hdot, so the cross term displaces the
    stationary point by dHdot = -H L_HHdot / L_HdotHdot. At small beta,
    L_HHdot -> 2 beta^2 H * sum z A B = 176 beta^2 H and
    L_HdotHdot -> beta^2 sum z B^2 = 50 beta^2, giving dHdot = -(176/50) H^2 =
    -3.52 H^2 -- independent of beta.

    Getting this wrong is easy: dropping the cross term leaves
    dC/dHdot = -Hdot L_HdotHdot, which predicts the peak at exactly Hdot = 0.
    The measured displacement distinguishes the two.

    The -3.52 is a leading-order estimate (it comes from beta -> 0 at
    Hdot = 0, while the true peak is displaced); measured is 0.96-0.97 of it.
    The tolerance reflects that, and the test's job is to separate "displaced"
    from "at zero", which is a factor of infinity apart.
    """
    from gfe.frw_dynamics import vacuum_constraint_ceiling

    for H in (0.05, 0.1, 0.2):
        _, argmax = vacuum_constraint_ceiling(H, beta=1e-6)
        assert argmax / (-3.52 * H * H) == pytest.approx(1.0, abs=6e-2)


def test_constraint_domain_excludes_the_logarithm_singularity():
    """u_k >= 1 must raise, not return a complex or NaN value."""
    from gfe.frw_dynamics import constraint_domain, friedmann_constraint

    beta = 1e-2
    _, upper = constraint_domain(0.1, beta)
    assert np.isfinite(upper)
    with pytest.raises(ValueError):
        friedmann_constraint(0.1, upper * 1.01, beta)


def test_effective_fluid_reproduces_GR_relations():
    """rho = 3H^2/8piG and p = -(2Hdot+3H^2)/8piG; w = p/rho."""
    from gfe.frw_dynamics import effective_fluid

    H, H_dot, G = 0.5, -0.25, 1.0
    f = effective_fluid(H, H_dot, G)
    assert f["rho"] == pytest.approx(3 * H * H / (8 * np.pi * G))
    assert f["p"] == pytest.approx(-(2 * H_dot + 3 * H * H) / (8 * np.pi * G))
    assert f["w"] == pytest.approx(f["p"] / f["rho"])

    # a de Sitter history (Hdot = 0) is w = -1
    fd = effective_fluid(H, 0.0, G)
    assert fd["w"] == pytest.approx(-1.0)
