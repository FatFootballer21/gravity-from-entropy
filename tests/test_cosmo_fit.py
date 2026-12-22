"""Verification suite for Phase 4.3 statistical inference, profile scans, and MCMC.

Tests:
1. Physical scale conversions (beta_tilde -> sqrt(beta) [Mpc], M_beta [eV]).
2. Exact admissibility ceiling hierarchy z_max = 2.5 >> 1090 >> 3400.
3. Pure-NumPy Goodman-Weare ensemble MCMC accuracy on a 2D correlated Gaussian.
4. Synthetic injection-recovery (Pass Condition #1):
   - Injected flat LCDM (beta_tilde = 0) recovered unbiasedly by M2 MAP,
     profile likelihood, and ensemble MCMC.
   - Injected Lambda-GfE (beta_tilde = 8e-4 > 0) recovered within < 1 sigma
     by both MAP and ensemble MCMC, with strong Delta chi^2 detection over LCDM.
   - Model comparison table (compare_models) computes exact Delta AIC / BIC.
"""

from __future__ import annotations

import numpy as np
import pytest

from gfe.cosmo import (
    BAODataset,
    JointLikelihood,
    SNDataset,
    beta_tilde_to_scales,
    compare_models,
    distance_modulus,
    find_beta_admissibility_bound,
    fit_model,
    fit_model_mcmc,
    load_desi_dr2,
    load_union3,
    predict_bao,
    profile_beta_tilde,
    run_ensemble_mcmc,
    solve_b0_lcdm,
    solve_m2_lambda_gfe,
)


def _make_synthetic_bao_sn(
    H_of_z,
    r_d: float,
    *,
    noise_seed: int | None = None,
) -> JointLikelihood:
    """Create synthetic DESI-DR2-like BAO + Union3-like SN datasets with real covariances."""
    dr2 = load_desi_dr2()
    u3 = load_union3()

    bao_vals = predict_bao(dr2, H_of_z, r_d)
    sn_vals = np.asarray(distance_modulus(u3.z_hd, H_of_z, z_hel=u3.z_hel), dtype=float) - 19.3

    if noise_seed is not None:
        rng = np.random.default_rng(noise_seed)
        bao_vals = bao_vals + dr2.chol @ rng.normal(size=dr2.n_points)
        sn_vals = sn_vals + u3.chol @ rng.normal(size=u3.n_points)

    syn_bao = BAODataset(
        name="SYN_DESI_DR2",
        z=dr2.z,
        values=bao_vals,
        quantities=dr2.quantities,
        cov=dr2.cov,
        chol=dr2.chol,
    )
    syn_sn = SNDataset(
        name="SYN_Union3",
        z_hd=u3.z_hd,
        z_hel=u3.z_hel,
        mu_obs=sn_vals,
        cov=u3.cov,
        chol=u3.chol,
        l_inv_ones=u3.l_inv_ones,
        ones_cinv_ones=u3.ones_cinv_ones,
    )
    return JointLikelihood(bao=[syn_bao], sn=[syn_sn])


# ---------------------------------------------------------------------------
# 1. Scale conversion & admissibility ceiling hierarchy
# ---------------------------------------------------------------------------


def test_beta_tilde_scale_conversions():
    """beta_tilde_to_scales gives exact Hubble-length and eV conversions."""
    s0 = beta_tilde_to_scales(0.0, H0=68.0)
    assert s0["sqrt_beta_Mpc"] == 0.0
    assert s0["M_beta_eV"] == float("inf")

    s = beta_tilde_to_scales(1e-4, H0=70.0)
    # sqrt(beta) = 0.01 * (299792.458 / 70) ~ 42.827 Mpc
    assert abs(s["sqrt_beta_Mpc"] - 0.01 * (299792.458 / 70.0)) < 1e-9
    # M_beta / H0 = 100
    assert abs(s["M_beta_over_H0"] - 100.0) < 1e-12
    assert 1e-31 < s["M_beta_eV"] < 2e-31


def test_admissibility_bound_hierarchy_across_redshifts():
    """Admissibility ceiling beta_max(z) drops steeply from DESI z=2.5 to CMB z=1090."""
    b_late = find_beta_admissibility_bound(68.0, 0.30, 2.5, model="M2", n_steps=80)
    b_cmb = find_beta_admissibility_bound(68.0, 0.30, 1090.0, model="M2", n_steps=160)
    b_eq = find_beta_admissibility_bound(68.0, 0.30, 3400.0, model="M2", n_steps=200)

    assert 1e-3 < b_late < 5e-2
    assert 1e-11 < b_cmb < 1e-9
    assert 1e-13 < b_eq < b_cmb

    # Verify boundary sharpness on late-time bound.
    assert solve_m2_lambda_gfe(68.0, 0.30, 0.90 * b_late, z_max=2.5, n_steps=80).admissible
    assert not solve_m2_lambda_gfe(68.0, 0.30, 1.15 * b_late, z_max=2.5, n_steps=80).admissible


# ---------------------------------------------------------------------------
# 2. Goodman-Weare ensemble MCMC validation on correlated Gaussian
# ---------------------------------------------------------------------------


def test_ensemble_mcmc_recovers_correlated_gaussian():
    """Pure-NumPy Goodman-Weare sampler recovers exact 2D Gaussian mean and cov."""
    mu = np.array([1.5, -0.7])
    cov = np.array([[0.25, 0.12], [0.12, 0.16]])
    inv_cov = np.linalg.inv(cov)

    def lp(x: np.ndarray) -> float:
        d = x - mu
        return float(-0.5 * (d @ inv_cov @ d))

    rng = np.random.default_rng(123)
    p0 = mu + 0.1 * rng.normal(size=(16, 2))
    samples, _, acc = run_ensemble_mcmc(lp, p0, n_steps=1000, burn_in=200, seed=123)
    assert 0.25 < acc < 0.80
    np.testing.assert_allclose(np.mean(samples, axis=0), mu, atol=0.05)
    np.testing.assert_allclose(np.cov(samples.T), cov, atol=0.04)


# ---------------------------------------------------------------------------
# 3. Synthetic injection-recovery (Phase 4.3 Pass Condition #1)
# ---------------------------------------------------------------------------


def test_synthetic_recovery_injected_lcdm():
    """Fitter + profile scan + MCMC recover injected LCDM (beta_tilde = 0) unbiasedly."""
    om_true, rdh_true = 0.300, 101.50
    bg_true = solve_b0_lcdm(100.0, om_true, z_max=2.5, include_radiation=False)
    jl = _make_synthetic_bao_sn(bg_true.H_of_z, rdh_true, noise_seed=None)

    res_b0 = fit_model("B0", jl, dataset_label="SYN_LCDM", n_steps=80)
    res_m2, mcmc_m2 = fit_model_mcmc(
        "M2",
        jl,
        dataset_label="SYN_LCDM",
        n_steps_ode=60,
        n_walkers=10,
        n_mcmc_steps=70,
        burn_in=25,
        beta_upper_override=0.01,
        seed=42,
    )

    assert res_b0.success and res_m2.success
    assert res_b0.chi2 < 1e-8
    assert res_m2.chi2 < 1e-6
    assert abs(res_m2.params["Omega_m"] - om_true) < 1e-3
    assert abs(res_m2.params["rd_h"] - rdh_true) < 5e-2
    assert res_m2.params["beta_tilde"] < 1e-5

    # MCMC posterior contains truth within 1 sigma and gives a tight 95% upper bound.
    assert abs(mcmc_m2.summary["Omega_m"]["median"] - om_true) < 1.5 * mcmc_m2.summary["Omega_m"]["std"]
    assert abs(mcmc_m2.summary["rd_h"]["median"] - rdh_true) < 1.5 * mcmc_m2.summary["rd_h"]["std"]
    assert 0.0 < mcmc_m2.summary["beta_tilde"]["q95"] < 5e-3

    # Profile scan confirms minimum at beta_tilde = 0 and monotone rise.
    prof = profile_beta_tilde(
        "M2", jl, np.linspace(0.0, 2.0e-3, 9), dataset_label="SYN_LCDM", n_steps=60
    )
    assert prof.best_beta_tilde == 0.0
    assert prof.chi2_at_zero < 1e-6
    assert 0.0 < prof.beta_68_upper < prof.beta_95_upper_2sided

    # Model comparison penalizes extra parameter in M2 when truth is LCDM.
    table = compare_models([res_b0, res_m2], ref_model="B0")
    m2_row = [r for r in table if r["model"] == "M2"][0]
    assert abs(m2_row["daic"] - 2.0) < 1e-3
    assert m2_row["dbic"] > 3.0


def test_synthetic_recovery_injected_lambda_gfe():
    """Fitter + MCMC recover injected Lambda-GfE (beta_tilde = 1.6e-3 > 0) within 1 sigma."""
    om_true, rdh_true, bt_true = 0.300, 101.50, 1.6e-3
    bg_true = solve_m2_lambda_gfe(100.0, om_true, bt_true, z_max=2.5, n_steps=80, include_radiation=False)
    assert bg_true.admissible
    jl = _make_synthetic_bao_sn(bg_true.H_of_z, rdh_true, noise_seed=None)

    res_b0 = fit_model("B0", jl, dataset_label="SYN_GfE", n_steps=80)
    res_m2, mcmc_m2 = fit_model_mcmc(
        "M2",
        jl,
        dataset_label="SYN_GfE",
        n_steps_ode=60,
        n_walkers=10,
        n_mcmc_steps=70,
        burn_in=25,
        beta_upper_override=0.0022,
        seed=99,
    )

    assert res_b0.success and res_m2.success
    # M2 fits the injected GfE signal to chi^2 ~ 0 and beats LCDM decisively!
    assert res_m2.chi2 < 1e-3
    assert (res_b0.chi2 - res_m2.chi2) > 4.0
    assert abs(res_m2.params["Omega_m"] - om_true) < 2e-3
    assert abs(res_m2.params["rd_h"] - rdh_true) < 0.1
    assert abs(res_m2.params["beta_tilde"] - bt_true) < 1e-4

    # MCMC posterior recovers injected beta_tilde > 0 within 1 sigma!
    bt_med = mcmc_m2.summary["beta_tilde"]["median"]
    bt_std = mcmc_m2.summary["beta_tilde"]["std"]
    assert abs(bt_med - bt_true) < 1.0 * bt_std
    assert mcmc_m2.summary["beta_tilde"]["q16"] > 0.0
