"""Gate C: do GfE solutions approximate Friedmann cosmologies?

Source: [A5] arXiv:2510.22545v5.

[A5] inserts GR Friedmann universes with the G-field set to the identity into the
full GfE action, by analogy with a mean-field solution (their Ginzburg-criterion
remark), and calls the result an *approximate* GfE solution. So this module tests
the scaling structure exactly, not exactness.
"""

from __future__ import annotations

import numpy as np
import pytest

from gfe.validate.friedmann import (
    DEGENERACY,
    FRW_COMPONENTS,
    area_law_free_coupling,
    curvature_eigenvalues,
    curvature_omega,
    eigenvalues,
    exact_curvature_modes,
    friedmann_exponents,
    lagrangian_from_u,
    low_energy_curvature_check,
    modified_friedmann_u,
    run,
    table_omega,
    table_omega_check,
    where_omega,
)


# --------------------------------------------------------------------------
# The [A5] table and the coupling that reproduces it
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["radiation", "dust", "vacuum"])
def test_where_omega_reproduces_the_table(name):
    """Every row of [A5]'s Table, from `alpha/beta = 48 pi G`."""
    w = FRW_COMPONENTS[name]["w"]
    assert np.allclose(where_omega(w), table_omega(name), atol=1e-12)


@pytest.mark.parametrize("name", ["radiation", "dust", "vacuum"])
def test_8_pi_does_not_reproduce_the_table(name):
    """The check above must be discriminating.

    [A5] fixes `alpha'/(3 beta') = 16 pi`, so the ratio is `48 pi G`. Using the
    naive `8 pi G` leaves k = 1 and k = 2 wrong for every fluid. If this test
    ever fails, `test_where_omega_reproduces_the_table` has stopped testing
    anything.
    """
    w = FRW_COMPONENTS[name]["w"]
    rho_over_H2 = 3.0 / (8.0 * np.pi)
    m0 = 0.5 * (-(1.0 + w) + (1.0 - w) / 4.0) * rho_over_H2
    mi = 0.125 * (1.0 - w) * rho_over_H2
    matter = np.array([0.0, m0, mi, 0.0, 0.0])
    matter[3] *= 2.0
    matter[4] *= 2.0
    wrong = curvature_omega(w) - 8.0 * np.pi * matter
    assert not np.allclose(wrong, table_omega(name), atol=1e-12)


def test_area_law_free_coupling_is_48_pi():
    """`alpha/beta = 3 * 16 pi`, [A5] line 263."""
    assert area_law_free_coupling() == pytest.approx(48.0 * np.pi, rel=1e-15)


def test_table_omega_check_reports_all_rows_ok():
    checks = table_omega_check()
    for name in ("radiation", "dust", "vacuum"):
        assert checks[name]["ok"] is True
    assert all(checks["_8pi_rejected"].values())


# --------------------------------------------------------------------------
# The curvature eigenvalues, measured from exact derivatives
# --------------------------------------------------------------------------


@pytest.mark.parametrize("w", [0.0, 1.0 / 3.0, -0.5])
def test_exact_modes_match_the_closed_forms(w):
    """The five curvature modes from the exact-metric layer equal the formulas.

    This is the anti-circularity check: `curvature_omega` is the formula being
    tested, so the measurement has to come from differentiating the metric.
    """
    measured = exact_curvature_modes(w, t=2.0)
    assert np.allclose(measured, curvature_omega(w), atol=1e-7)


def test_curvature_eigenvalues_agrees_with_the_exact_layer():
    """The analytic shortcut and the exact derivatives give the same modes."""
    w = 0.0
    analytic = curvature_eigenvalues(w, 2.0) * np.array([1, 1, 1, 2, 2])
    measured = exact_curvature_modes(w, t=2.0)
    assert np.allclose(analytic, measured, atol=1e-7)


def test_r_zero_for_radiation_era():
    """Flat radiation-era FRW is conformally flat: R = 0 identically.

    Pinned because it makes the ratio in `low_energy_curvature_check` a 0/0.
    """
    assert exact_curvature_modes(1.0 / 3.0, t=2.0)[0] == pytest.approx(0.0, abs=1e-12)


def test_r0_0_uses_ddot_a_not_dot_a():
    """[A5] Eq. (Rk) prints `R_0^0 = 3 dot{a}/a`, which is wrong.

    Measured on `a = t^(2/3)` at `t = 2`: the exact `R^0_0 = -1/6`, and
    `3 ddot{a}/a = -1/6` too, while the printed `3 dot{a}/a = 1`.
    """
    w = 0.0
    t = 2.0
    modes = exact_curvature_modes(w, t=t)
    p = friedmann_exponents(w)["exponent"]
    a = t**p
    adot = p * t ** (p - 1.0)
    addot = p * (p - 1.0) * t ** (p - 2.0)
    H2 = (adot / a) ** 2

    assert modes[1] == pytest.approx(3.0 * addot / a / H2, rel=1e-7)
    # and the printed form is measurably different
    assert abs(3.0 * adot / a / H2 - modes[1]) > 1.0


# --------------------------------------------------------------------------
# The low-energy limit
# --------------------------------------------------------------------------


@pytest.mark.parametrize("w", [0.0, -0.5, -1.0 / 3.0])
def test_curvature_sum_equals_three_beta_r(w):
    """`sum_k z_k (curvature omega_k) = 3 R / H^2` for every w.

    That is gate A's `L = 3 beta R` recovered in FRW variables. `w = 1/3` is
    excluded because both sides vanish there (conformally flat).
    """
    le = low_energy_curvature_check(w)
    assert le["ratio"] == pytest.approx(1.0, rel=1e-12)


def test_curvature_sum_is_zero_for_radiation():
    le = low_energy_curvature_check(1.0 / 3.0)
    assert le["both_vanish"] is True


def test_full_omega_sum_differs_from_three_r_by_the_matter_trace():
    """The FULL omega_k includes matter; its sum is `-9(w-1)`, not `3R/H^2`.

    At `w = 0` the two coincide, which is exactly the trap: a check run only on
    dust would not notice the difference.
    """
    for w in (0.0, 1.0 / 3.0, -1.0):
        full = float(np.sum(DEGENERACY * where_omega(w)))
        curv = float(np.sum(DEGENERACY * curvature_omega(w)))
        assert full == pytest.approx(-9.0 * (w - 1.0), rel=1e-12)
        assert curv == pytest.approx(-9.0 * (3.0 * w - 1.0), rel=1e-12)


def test_l_approaches_three_beta_r_at_second_order():
    """|L - 3 beta R| ~ H^4 in the dust era.

    `L = sum z_k (u_k + u_k^2/2 + ...)`, so after matching the O(u) term the
    residual is O(u^2). Measured slope 4.0002.
    """
    beta = 1e-3
    Hs = np.array([0.5, 0.25, 0.125, 0.0625, 0.03125])
    errs = []
    for H in Hs:
        u = eigenvalues(H, 0.0, beta=beta)
        L = lagrangian_from_u(u)
        errs.append(abs(L - 3.0 * beta * 3.0 * H * H))
    slope = np.polyfit(np.log(Hs), np.log(errs), 1)[0]
    assert slope == pytest.approx(4.0, abs=0.05)


# --------------------------------------------------------------------------
# Eigenvalues, the Lagrangian, the free energy
# --------------------------------------------------------------------------


def test_eigenvalues_scale_as_beta_H_squared():
    """`u_k = (omega_k/beta) * beta * H^2`."""
    w = 0.0
    u1 = eigenvalues(0.1, w, beta=1e-3)
    u2 = eigenvalues(0.1, w, beta=2e-3)
    assert np.allclose(u2, 2.0 * u1, rtol=1e-12)
    u3 = eigenvalues(0.2, w, beta=1e-3)
    assert np.allclose(u3, 4.0 * u1, rtol=1e-12)


def test_lagrangian_reduces_to_the_trace_at_small_u():
    """`L = -sum z ln(1-u) -> sum z u` for small u."""
    u = eigenvalues(1e-4, 0.0, beta=1e-3)
    assert lagrangian_from_u(u) == pytest.approx(float(np.sum(DEGENERACY * u)),
                                                 rel=1e-8)


def test_lagrangian_raises_when_u_reaches_one():
    """L needs `1 - u_k > 0`; [A5] states the valid range as t >> sqrt(omega_max)."""
    with pytest.raises(ValueError):
        lagrangian_from_u(np.array([0.0, 1.5, 0.0, 0.0, 0.0]))


def test_free_energy_is_non_negative_and_vanishes_at_u_zero():
    """`E = sum z_k [G_k - 1 - ln G_k] >= 0`, zero iff all u_k = 0.

    Each bracket is `x - ln(1+x)` with `x = u/(1-u) >= 0`, which is non-negative.
    """
    block = modified_friedmann_u(1e-6, 0.0, beta=1e-3)
    assert block["E"] >= 0.0
    tiny = modified_friedmann_u(1e-10, 0.0, beta=1e-9)
    assert tiny["E"] < 1e-12


def test_de_sitter_has_no_power_law_history():
    """w = -1 is the de Sitter case and must be signalled, not silently wrong."""
    assert friedmann_exponents(-1.0)["exponent"] is None
    assert friedmann_exponents(0.0)["exponent"] == pytest.approx(2.0 / 3.0)


# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------


def test_gate_c_passes():
    result = run()
    assert result["passed"] is True
    assert result["problems"] == []
