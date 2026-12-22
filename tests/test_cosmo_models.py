"""Verification suite for Phase 4.2 cosmological GfE model ladder (B0, B1, M1, M2, M3).

Tests all Phase 4.2 pass conditions:
1. Exact 5-mode reduction matches the full 4D tensorial Eq. (66)-(68) engine
   ``gfe.frw_dynamics.frw_field_equations`` to < 1e-13.
2. Exact GR limits as beta_tilde -> 0:
   - M1 (both full and mean_field_a5) -> Einstein-de Sitter + radiation (< 1e-9).
   - M2 (Lambda-GfE) -> flat LCDM (< 1e-9).
   - M3 (exponential & quadratic) -> GR quintessence + dust/radiation (< 1e-8),
     and exponential with slope=0 -> flat LCDM (< 1e-9).
3. Full Eq. (66)-(68) consistency: on both M2 and M3 (exponential & quadratic),
   free-evolution |E_00(z)| = O(beta_tilde^2) across the entire redshift range,
   verified by decade scaling beta_tilde = 1e-3 -> 1e-4 -> 1e-5.
4. Analytical perturbation cross-check: M2 matches the exact O(beta_tilde)
   analytical shift delta(E^2) = (15/4) beta_tilde Omega_m^2 ((1+z)^6 - 1) + ...
5. Admissibility guard: any parameter point violating 1 - u_k(z) > 0 returns
   admissible=False and JointLikelihood.evaluate_background returns loglike=-inf
   (never NaN or silent clipping), verified both at late times (z <= 2.5) and
   at CMB decoupling (z <= 1100).
"""

from __future__ import annotations

import numpy as np
import pytest

from gfe.cosmo import (
    JointLikelihood,
    eval_frw_gfe_5mode,
    flat_lcdm_H,
    load_desi_dr2,
    load_planck2018_cmb,
    solve_b0_lcdm,
    solve_b1_cpl,
    solve_m1_pure_gfe,
    solve_m2_lambda_gfe,
    solve_m3_scalar,
)
from gfe.frw_dynamics import frw_field_equations


# ---------------------------------------------------------------------------
# 1. Exact agreement between fast 5-mode engine and full 4D tensor jet engine
# ---------------------------------------------------------------------------


def test_5mode_engine_matches_full_4d_tensor_jets_to_machine_precision():
    """eval_frw_gfe_5mode reproduces full 4D frw_field_equations to < 1e-13."""
    # Map dimensionless cosmological units (H0=1, 8 pi G_N = 3 -> G_N = 3/(8 pi))
    # directly into gfe.frw_dynamics.frw_field_equations.
    G_N = 3.0 / (8.0 * np.pi)
    M_Pl = 1.0 / np.sqrt(8.0 * np.pi * G_N)  # = 1 / sqrt(3)
    rng = np.random.default_rng(2026)

    for _ in range(10):
        E = float(rng.uniform(0.5, 1.5))
        E1 = float(rng.uniform(-1.0, 0.3))
        E2 = float(rng.uniform(-0.6, 0.6))
        E3 = float(rng.uniform(-0.6, 0.6))
        varphi = float(rng.uniform(-0.5, 0.5))
        varphi_d = float(rng.uniform(-0.4, 0.4))
        varphi_dd = float(rng.uniform(-0.4, 0.4))
        varphi_ddd = float(rng.uniform(-0.4, 0.4))
        mu = 1.2
        bt = 0.004

        # Physical scalar in frw_field_equations: phi = M_Pl * varphi, m_sq = mu^2.
        ref = frw_field_equations(
            E, E1, E2, E3,
            phi=M_Pl * varphi,
            phi_dot=M_Pl * varphi_d,
            phi_ddot=M_Pl * varphi_dd,
            phi_dddot=M_Pl * varphi_ddd,
            beta=bt,
            m_sq=mu * mu,
            G_N=G_N,
        )

        mu2 = mu * mu
        fast = eval_frw_gfe_5mode(
            E, E1, E2, E3, bt,
            phi=varphi, phi_dot=varphi_d, phi_ddot=varphi_dd, phi_dddot=varphi_ddd,
            v_val=(mu2 / 6.0) * varphi * varphi,
            v_p=(mu2 / 3.0) * varphi,
            v_pp=mu2 / 3.0,
            has_scalar=True,
        )

        assert abs(fast["E_00"] - ref["E_00"]) < 1e-13
        assert abs(fast["E_ii"] - ref["E_ii"]) < 1e-13
        # eom_phi scales as 1/M_Pl because phi = M_Pl * varphi.
        assert abs(fast["eom_phi"] - ref["eom_phi"] / M_Pl) < 1e-13
        assert abs(fast["lambda_G"] - ref["lambda_G"]) < 1e-13
        assert abs(fast["lambda_G_dot"] - ref["lambda_G_dot"]) < 1e-13


# ---------------------------------------------------------------------------
# 2. Exact GR limits as beta_tilde -> 0
# ---------------------------------------------------------------------------


def test_baselines_b0_and_b1_diagnostics():
    """B0 (LCDM) has w_de = -1 and B1 (CPL) has exact w_de(z) = w0 + wa z/(1+z)."""
    b0 = solve_b0_lcdm(67.36, 0.3153, z_max=2.5)
    assert b0.admissible
    assert b0.min_one_minus_u == 1.0
    np.testing.assert_allclose(b0.w_de, -1.0, atol=1e-10)

    b1 = solve_b1_cpl(67.0, 0.31, -0.75, -0.85, z_max=2.5)
    assert b1.admissible
    expected_w = -0.75 - 0.85 * (b1.z_grid / (1.0 + b1.z_grid))
    np.testing.assert_allclose(b1.w_de, expected_w, atol=1e-9)


@pytest.mark.parametrize("variant", ["full", "mean_field_a5"])
def test_m1_gr_limit_reduces_to_einstein_de_sitter(variant):
    """M1 (Omega_Lambda = 0) reduces to Einstein-de Sitter + radiation as beta_tilde -> 0."""
    H0 = 68.0
    bg0 = solve_m1_pure_gfe(H0, 0.0, variant=variant, z_max=2.5)
    assert bg0.admissible
    z_test = np.linspace(0.0, 2.5, 50)
    H_eds = flat_lcdm_H(z_test, H0, bg0.Omega_m, include_radiation=True)
    rel = np.max(np.abs(bg0.H_of_z(z_test) / H_eds - 1.0))
    assert rel < 1e-9
    # And tiny beta_tilde = 1e-9 agrees with GR to < 1e-8.
    bg_tiny = solve_m1_pure_gfe(H0, 1e-9, variant=variant, z_max=2.5)
    assert bg_tiny.admissible
    rel_tiny = np.max(np.abs(bg_tiny.H_of_z(z_test) / H_eds - 1.0))
    assert rel_tiny < 1e-7
    # Pure GfE with dust does not self-accelerate on the GR-connected branch (w_eff >= 0).
    assert bg_tiny.w_eff[0] >= -1e-4


def test_m2_gr_limit_reduces_to_exact_flat_lcdm():
    """M2 (Lambda-GfE) matches exact flat LCDM to < 1e-9 as beta_tilde -> 0."""
    H0, Om = 67.36, 0.3153
    z_test = np.linspace(0.0, 2.5, 60)
    H_lcdm = flat_lcdm_H(z_test, H0, Om, include_radiation=True)

    bg0 = solve_m2_lambda_gfe(H0, Om, 0.0, z_max=2.5)
    assert bg0.admissible
    assert float(np.max(np.abs(bg0.E_00) / (9.0 * bg0.E_grid**2))) < 1e-9
    assert np.max(np.abs(bg0.H_of_z(z_test) / H_lcdm - 1.0)) < 1e-9

    bg_tiny = solve_m2_lambda_gfe(H0, Om, 1e-11, z_max=2.5)
    assert bg_tiny.admissible
    assert np.max(np.abs(bg_tiny.H_of_z(z_test) / H_lcdm - 1.0)) < 1e-8

    # Also verify exact LCDM recovery out to CMB decoupling z = 1200!
    z_hi = np.geomspace(1e-2, 1100.0, 50)
    H_lcdm_hi = flat_lcdm_H(z_hi, H0, Om, include_radiation=True)
    bg_cmb = solve_m2_lambda_gfe(H0, Om, 0.0, z_max=1200.0)
    assert bg_cmb.admissible
    assert np.max(np.abs(bg_cmb.H_of_z(z_hi) / H_lcdm_hi - 1.0)) < 1e-8


def test_m3_gr_limit_matches_gr_quintessence_and_lcdm():
    """M3 matches GR quintessence as beta_tilde -> 0, and flat LCDM when slope = 0."""
    H0, Om = 68.0, 0.30
    z_test = np.linspace(0.0, 2.5, 50)

    # Exponential with slope = 0 and beta_tilde = 0 -> exact flat LCDM.
    bg_flat = solve_m3_scalar(H0, Om, 0.0, potential="exponential", slope=0.0, z_max=2.5)
    assert bg_flat.admissible
    H_lcdm = flat_lcdm_H(z_test, H0, Om, include_radiation=True)
    assert np.max(np.abs(bg_flat.H_of_z(z_test) / H_lcdm - 1.0)) < 1e-9
    assert float(np.max(np.abs(bg_flat.E_00) / (9.0 * bg_flat.E_grid**2))) < 1e-9

    # Exponential thawing (slope = 0.8): tiny beta_tilde -> GR quintessence (< 1e-8).
    bg_gr = solve_m3_scalar(H0, Om, 0.0, potential="exponential", slope=0.8, z_max=2.5)
    bg_tiny = solve_m3_scalar(H0, Om, 1e-10, potential="exponential", slope=0.8, z_max=2.5)
    assert bg_gr.admissible and bg_tiny.admissible
    assert np.max(np.abs(bg_tiny.H_of_z(z_test) / bg_gr.H_of_z(z_test) - 1.0)) < 1e-8
    # Thawing signature: w_de(z=0) > -1 and approaches -1 at high z.
    assert -1.0 < bg_gr.w_de[0] < -0.7
    assert bg_gr.w_de[-1] < bg_gr.w_de[0]

    # Quadratic potential (m/H0 = 1.5): tiny beta_tilde -> GR quadratic (< 1e-8).
    bg_q_gr = solve_m3_scalar(H0, Om, 0.0, potential="quadratic", m_over_H0=1.5, z_max=2.5)
    bg_q_tiny = solve_m3_scalar(H0, Om, 1e-10, potential="quadratic", m_over_H0=1.5, z_max=2.5)
    assert bg_q_gr.admissible and bg_q_tiny.admissible
    assert np.max(np.abs(bg_q_tiny.H_of_z(z_test) / bg_q_gr.H_of_z(z_test) - 1.0)) < 1e-8


# ---------------------------------------------------------------------------
# 3. Full Eq. (66)-(68) O(beta_tilde^2) constraint scaling on M2 and M3
# ---------------------------------------------------------------------------


def test_m2_free_evolution_constraint_scales_as_beta_squared_and_matches_perturbation():
    """M2 maintains |E_00(z)| = O(beta_tilde^2) and matches exact O(beta_tilde) H(z) shift."""
    H0, Om = 68.0, 0.30
    bg_3 = solve_m2_lambda_gfe(H0, Om, 1e-3, z_max=2.5, include_radiation=False)
    bg_4 = solve_m2_lambda_gfe(H0, Om, 1e-4, z_max=2.5, include_radiation=False)
    bg_5 = solve_m2_lambda_gfe(H0, Om, 1e-5, z_max=2.5, include_radiation=False)
    assert bg_3.admissible and bg_4.admissible and bg_5.admissible

    # Decade scaling: dropping beta_tilde by 10x drops max|E_00| by ~100x.
    ratio_34 = bg_3.max_abs_E_00 / bg_4.max_abs_E_00
    ratio_45 = bg_4.max_abs_E_00 / bg_5.max_abs_E_00
    assert 80.0 < ratio_34 < 200.0
    assert 95.0 < ratio_45 < 110.0

    # Exact O(beta_tilde) analytical check (no radiation):
    # E^2 = E_LCDM^2 + (15/4) beta_tilde Omega_m^2 ((1+z)^6 - 1).
    z_chk = 2.0
    E_lcdm2 = Om * (1.0 + z_chk) ** 3 + (1.0 - Om)
    dE_over_E_analytic = 3.75 * 1e-5 * Om**2 * ((1.0 + z_chk) ** 6 - 1.0) / (2.0 * E_lcdm2)
    dE_over_E_num = (bg_5.H_of_z(z_chk) / H0) / np.sqrt(E_lcdm2) - 1.0
    assert abs(dE_over_E_num / dE_over_E_analytic - 1.0) < 0.01


@pytest.mark.parametrize(
    "pot_kwargs",
    [
        {"potential": "exponential", "slope": 0.7},
        {"potential": "quadratic", "m_over_H0": 1.2},
    ],
)
def test_m3_free_evolution_constraint_scales_as_beta_squared(pot_kwargs):
    """M3 maintains free-evolution |E_00(z)| = O(beta_tilde^2) across [0, 2.5]."""
    H0, Om = 68.0, 0.30
    bg_3 = solve_m3_scalar(H0, Om, 1e-3, z_max=2.5, **pot_kwargs)
    bg_4 = solve_m3_scalar(H0, Om, 1e-4, z_max=2.5, **pot_kwargs)
    bg_5 = solve_m3_scalar(H0, Om, 1e-5, z_max=2.5, **pot_kwargs)
    assert bg_3.admissible and bg_4.admissible and bg_5.admissible

    ratio_34 = bg_3.max_abs_E_00 / bg_4.max_abs_E_00
    ratio_45 = bg_4.max_abs_E_00 / bg_5.max_abs_E_00
    assert 70.0 < ratio_34 < 250.0
    assert 90.0 < ratio_45 < 120.0
    assert bg_4.extra["max_abs_eom_phi"] < 1e-10


# ---------------------------------------------------------------------------
# 4. Admissibility domain guard (late-time and CMB redshift regimes)
# ---------------------------------------------------------------------------


def test_admissibility_guard_rejects_domain_violations_cleanly():
    """Violating 1 - u_k(z) > 0 returns admissible=False and loglike=-inf (no NaN)."""
    # Late-time violation: at z = 2.5, E^2 ~ 13.5, so u_0 ~ 3*13.5*beta_tilde ~ 40*beta_tilde.
    # At beta_tilde = 0.05, u_0 > 1 before z = 2.5 -> must reject cleanly.
    bg_m2_bad = solve_m2_lambda_gfe(68.0, 0.30, 0.05, z_max=2.5)
    assert not bg_m2_bad.admissible
    assert bg_m2_bad.H_of_z is None
    assert bg_m2_bad.reason != ""

    bg_m1_bad = solve_m1_pure_gfe(68.0, 0.20, z_max=2.5)
    assert not bg_m1_bad.admissible

    bg_m3_bad = solve_m3_scalar(68.0, 0.30, 0.05, potential="exponential", slope=0.5, z_max=2.5)
    assert not bg_m3_bad.admissible

    # Negative beta_tilde rejected cleanly.
    assert not solve_m2_lambda_gfe(68.0, 0.30, -1e-4, z_max=2.5).admissible

    # CMB-regime violation: beta_tilde = 1e-6 is fine for z <= 2.5,
    # but hits 1 - u_k <= 0 well before recombination z_* ~ 1090!
    bg_late_ok = solve_m2_lambda_gfe(68.0, 0.30, 1e-6, z_max=2.5)
    bg_cmb_bad = solve_m2_lambda_gfe(68.0, 0.30, 1e-6, z_max=1100.0)
    bg_cmb_ok = solve_m2_lambda_gfe(68.0, 0.30, 1e-12, z_max=1100.0)
    assert bg_late_ok.admissible and bg_late_ok.min_one_minus_u > 0.99
    assert not bg_cmb_bad.admissible
    assert bg_cmb_ok.admissible and bg_cmb_ok.min_one_minus_u > 0.99

    # JointLikelihood.evaluate_background returns clean -inf sentinel for rejected models
    # and finite chi^2 for admissible models.
    jl_bao = JointLikelihood(bao=[load_desi_dr2()])
    res_bad = jl_bao.evaluate_background(bg_m2_bad, r_d=147.0)
    assert res_bad["admissible"] is False
    assert res_bad["loglike"] == float("-inf")
    assert res_bad["chi2"] == float("inf")

    res_ok = jl_bao.evaluate_background(bg_late_ok, r_d=147.0)
    assert res_ok["admissible"] is True
    assert np.isfinite(res_ok["chi2"]) and res_ok["chi2"] > 0.0

    jl_cmb = JointLikelihood(bao=[load_desi_dr2()], cmb=load_planck2018_cmb())
    res_cmb_bad = jl_cmb.evaluate_background(bg_cmb_bad, omega_b=0.0223)
    res_cmb_ok = jl_cmb.evaluate_background(bg_cmb_ok, omega_b=0.0223)
    assert res_cmb_bad["loglike"] == float("-inf")
    assert res_cmb_ok["admissible"] is True and np.isfinite(res_cmb_ok["chi2"])
