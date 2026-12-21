"""Verification suite for Phase 4.1 cosmological distances, datasets, and likelihoods.

Tests:
1. Analytic closed-form distance checks (Einstein-de Sitter, de Sitter, pure
   radiation, and LCDM/CPL equivalence) to < 1e-11 relative error.
2. Sound horizon r_d, r_s(z_*), and CMB distance priors at Planck 2018 cosmology.
3. Manifest SHA-256 integrity and covariance matrix symmetry / positive-definiteness
   for DESI DR2/DR1 BAO, Union3, Pantheon+, DES-Y5, Planck 2018 CMB, and Cosmic
   Chronometers.
4. Analytic vs explicit numerical 1D marginalization over SNe Ia absolute magnitude
   M_B to < 1e-10 across Union3, Pantheon+, and DES-Y5.
5. Reproduction of published DESI DR2 (arXiv:2503.14738) Table V/VI baseline flat
   LCDM and CPL (w0-wa) CDM fits on DESI DR2 alone and DESI DR2 + Planck CMB +
   {Pantheon+, Union3, DES-Y5}.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from gfe.cosmo import (
    C_KM_S,
    JointLikelihood,
    SNDataset,
    angular_diameter_distance,
    chi2_cc,
    chi2_sn,
    cmb_distance_priors,
    comoving_distance,
    distance_modulus,
    fit_cpl,
    fit_lcdm,
    flat_cpl_H,
    flat_lcdm_H,
    hubble_distance,
    load_cosmic_chronometers,
    load_des_y5,
    load_desi_dr1,
    load_desi_dr2,
    load_pantheon_plus,
    load_planck2018_cmb,
    load_union3,
    luminosity_distance,
    sound_horizon_drag,
    verify_manifest,
    volume_distance,
    z_drag_aizpuru,
)


@pytest.fixture(scope="module")
def all_datasets():
    return {
        "dr2": load_desi_dr2(),
        "dr1": load_desi_dr1(),
        "union3": load_union3(),
        "pantheon_plus": load_pantheon_plus(),
        "des_y5": load_des_y5(),
        "cmb_desi": load_planck2018_cmb("desi_dr2_theta"),
        "cmb_chw_wcdm": load_planck2018_cmb("chw2019_wcdm"),
        "cmb_chw_lcdm": load_planck2018_cmb("chw2019_lcdm"),
        "cc": load_cosmic_chronometers(include_sys_cov=True),
        "cc_diag": load_cosmic_chronometers(include_sys_cov=False),
    }


# ---------------------------------------------------------------------------
# 1. Analytic closed-form distance tests
# ---------------------------------------------------------------------------


def test_einstein_de_sitter_closed_form_distances():
    """Flat matter-only (Omega_m=1, no radiation) closed-form D_M, D_H, D_V, D_L, mu."""
    H0 = 70.0
    H_eds = lambda z: flat_lcdm_H(z, H0, 1.0, include_radiation=False)

    # Unsorted with duplicates and spanning low to CMB redshifts.
    z = np.array([0.0, 2.33, 0.295, 1089.9, 0.706, 0.295, 10.0])
    dm_exact = (2.0 * C_KM_S / H0) * (1.0 - 1.0 / np.sqrt(1.0 + z))
    dh_exact = (C_KM_S / H0) * (1.0 + z) ** (-1.5)
    dv_exact = np.cbrt(z * dm_exact**2 * dh_exact)
    da_exact = dm_exact / (1.0 + z)
    dl_exact = (1.0 + z) * dm_exact

    dm = comoving_distance(z, H_eds)
    dh = hubble_distance(z, H_eds)
    dv = volume_distance(z, H_eds)
    da = angular_diameter_distance(z, H_eds)
    dl = luminosity_distance(z, H_eds)

    assert dm[0] == 0.0
    np.testing.assert_allclose(dm[1:], dm_exact[1:], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(dh, dh_exact, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(dv[1:], dv_exact[1:], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(da[1:], da_exact[1:], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(dl[1:], dl_exact[1:], rtol=1e-12, atol=0.0)

    # Scalar evaluation and distance modulus check.
    z_s = 1.5
    mu_exact = 5.0 * np.log10((1.0 + z_s) * (2.0 * C_KM_S / H0) * (1.0 - 1.0 / np.sqrt(1.0 + z_s))) + 25.0
    assert abs(distance_modulus(z_s, H_eds) - mu_exact) < 1e-12


def test_desitter_and_pure_radiation_closed_form():
    """Exact de Sitter D_M = c z / H0 and pure-radiation D_M = (c/H0)(1 - 1/(1+z))."""
    H0 = 67.4
    z = np.array([0.05, 0.5, 2.0, 100.0])

    H_ds = lambda zz: flat_lcdm_H(zz, H0, 0.0, include_radiation=False)
    dm_ds = comoving_distance(z, H_ds)
    np.testing.assert_allclose(dm_ds, (C_KM_S / H0) * z, rtol=1e-13)

    H_rad = lambda zz: H0 * (1.0 + np.asarray(zz, dtype=float)) ** 2
    dm_rad = comoving_distance(z, H_rad)
    np.testing.assert_allclose(dm_rad, (C_KM_S / H0) * (1.0 - 1.0 / (1.0 + z)), rtol=1e-12)


def test_cpl_reduces_to_lcdm_at_minus_one_zero():
    """CPL with (w0=-1, wa=0) matches flat LCDM to machine precision."""
    z = np.geomspace(1e-3, 1e4, 64)
    H_l = flat_lcdm_H(z, 67.36, 0.3153)
    H_c = flat_cpl_H(z, 67.36, 0.3153, -1.0, 0.0)
    np.testing.assert_allclose(H_c, H_l, rtol=1e-14, atol=0.0)


# ---------------------------------------------------------------------------
# 2. Sound horizon & CMB distance priors at Planck 2018 cosmology
# ---------------------------------------------------------------------------


def test_planck2018_sound_horizon_and_cmb_priors():
    """Verify r_d, r_s(z_*), z_d, R, and 100*theta_* at Planck 2018 best-fit."""
    H0 = 67.36
    Om = 0.3153
    wb = 0.02237
    wm = Om * (H0 / 100.0) ** 2
    H_fn = lambda z: flat_lcdm_H(z, H0, Om)

    z_d = z_drag_aizpuru(wm, wb)
    assert abs(z_d - 1059.94) < 0.2

    r_d = sound_horizon_drag(H_fn, H0, Om, wb)
    assert abs(r_d - 147.09) < 0.15  # Planck 2018 TT,TE,EE+lowE+lensing: 147.09 +- 0.26 Mpc

    priors = cmb_distance_priors(H_fn, H0, Om, wb)
    assert abs(priors.r_s_star - 144.43) < 0.15
    assert abs(priors.theta_star_100 - 1.04110) < 0.0004
    assert abs(priors.R - 1.7502) < 0.002


# ---------------------------------------------------------------------------
# 3. Dataset integrity & covariance matrix properties
# ---------------------------------------------------------------------------


def test_manifest_and_dataset_covariances(all_datasets):
    """Manifest SHA-256 passes and all covariances are finite, symmetric, PD."""
    verified = verify_manifest()
    assert len(verified) == 16

    expected_sizes = {
        "dr2": 13,
        "dr1": 12,
        "union3": 22,
        "pantheon_plus": 1590,
        "des_y5": 1829,
        "cmb_desi": 3,
        "cmb_chw_wcdm": 3,
        "cmb_chw_lcdm": 3,
        "cc": 15,
        "cc_diag": 15,
    }
    for key, n_exp in expected_sizes.items():
        ds = all_datasets[key]
        assert ds.n_points == n_exp
        assert ds.cov.shape == (n_exp, n_exp)
        assert np.all(np.isfinite(ds.cov))
        np.testing.assert_array_equal(ds.cov, ds.cov.T)
        # Cholesky reconstruction check: L L^T == cov
        recon = ds.chol @ ds.chol.T
        np.testing.assert_allclose(recon, ds.cov, rtol=1e-11, atol=1e-14)
        assert np.all(np.diag(ds.chol) > 0.0)

    # Pantheon+ Hubble-flow redshift cut enforced.
    assert np.all(all_datasets["pantheon_plus"].z_hd > 0.01)

    # Cosmic Chronometers systematic covariance strictly adds variance & correlations.
    cc = all_datasets["cc"]
    cc_diag = all_datasets["cc_diag"]
    assert np.all(np.diag(cc.cov) > np.diag(cc_diag.cov))
    off_mask = ~np.eye(cc.n_points, dtype=bool)
    assert np.all(cc.cov[off_mask] > 0.0)


# ---------------------------------------------------------------------------
# 4. Analytic vs numerical M_B marginalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sn_key", ["union3", "pantheon_plus", "des_y5"])
def test_sn_analytic_marginalization_matches_numerical(all_datasets, sn_key):
    """Analytic M_B marginalization matches 1D numerical minimization to < 1e-10."""
    ds: SNDataset = all_datasets[sn_key]
    H_fn = lambda z: flat_lcdm_H(z, 68.0, 0.31)

    c2_analytic, m_analytic = chi2_sn(ds, H_fn, marginalize_M=True, return_best_M=True)

    res = minimize_scalar(
        lambda m: chi2_sn(ds, H_fn, marginalize_M=False, M_B=m),
        bracket=(m_analytic - 1.0, m_analytic, m_analytic + 1.0),
        tol=1e-13,
    )
    assert res.success
    assert abs(c2_analytic - float(res.fun)) < 1e-10
    # Evaluating fixed-M_B chi^2 at the analytic optimum matches c2_analytic to < 1e-11,
    # while Brent's 1D minimizer locates the flat quadratic argmin to O(sqrt(eps)) ~ 1e-8.
    c2_at_mhat = chi2_sn(ds, H_fn, marginalize_M=False, M_B=m_analytic)
    assert abs(c2_analytic - c2_at_mhat) < 1e-11
    assert abs(m_analytic - float(res.x)) < 1e-7
    # Stationarity check: chi^2(m_hat +- h) > chi^2(m_hat) and symmetric to high precision.
    h = 1e-4
    c2_p = chi2_sn(ds, H_fn, marginalize_M=False, M_B=m_analytic + h)
    c2_m = chi2_sn(ds, H_fn, marginalize_M=False, M_B=m_analytic - h)
    assert c2_p > c2_analytic and c2_m > c2_analytic
    assert abs(c2_p - c2_m) / (c2_p - c2_analytic) < 1e-6

    # Exact shift invariance under mu_obs -> mu_obs + const.
    shift = 1.234567
    ds_shifted = SNDataset(
        name=ds.name,
        z_hd=ds.z_hd,
        z_hel=ds.z_hel,
        mu_obs=ds.mu_obs + shift,
        cov=ds.cov,
        chol=ds.chol,
        l_inv_ones=ds.l_inv_ones,
        ones_cinv_ones=ds.ones_cinv_ones,
    )
    c2_shift, m_shift = chi2_sn(ds_shifted, H_fn, marginalize_M=True, return_best_M=True)
    assert abs(c2_shift - c2_analytic) < 1e-10
    assert abs((m_shift - m_analytic) - shift) < 1e-10


def test_cosmic_chronometers_planck_fit(all_datasets):
    """Planck 2018 LCDM gives consistent chi^2 on Moresco Cosmic Chronometers."""
    H_fn = lambda z: flat_lcdm_H(z, 67.36, 0.3153)
    c2_full = chi2_cc(all_datasets["cc"], H_fn)
    c2_diag = chi2_cc(all_datasets["cc_diag"], H_fn)
    assert 0.0 < c2_full < c2_diag < 25.0


# ---------------------------------------------------------------------------
# 5. Reproduce published DESI DR2 (arXiv:2503.14738) Table V / VI baselines
# ---------------------------------------------------------------------------


def test_desi_dr2_alone_lcdm_matches_table_v(all_datasets):
    """DESI DR2 BAO alone reproduces Table V: Om=0.2975+-0.0086, rd*h=101.54+-0.73."""
    jl = JointLikelihood(bao=[all_datasets["dr2"]])
    res = fit_lcdm(jl, bao_only_rdh=True)
    assert res.success
    assert abs(res.params["Omega_m"] - 0.2975) < 0.2 * 0.0086
    assert abs(res.params["rd_h"] - 101.54) < 0.2 * 0.73
    assert abs(res.uncertainties["Omega_m"] - 0.0086) < 0.001
    assert abs(res.uncertainties["rd_h"] - 0.73) < 0.05


def test_desi_dr2_plus_cmb_lcdm_and_cpl_match_table_v_vi(all_datasets):
    """DESI DR2 + compressed Planck CMB reproduces Table V/VI LCDM & CPL fits."""
    jl = JointLikelihood(bao=[all_datasets["dr2"]], cmb=all_datasets["cmb_desi"])
    res_lcdm = fit_lcdm(jl)
    res_cpl = fit_cpl(jl)
    assert res_lcdm.success and res_cpl.success

    # Table V LCDM (full Planck+ACT lensing: Om=0.3027+-0.0036, H0=68.17+-0.28;
    # CamSpec compressed prior agrees within ~0.6 sigma).
    assert abs(res_lcdm.params["Omega_m"] - 0.3027) < 0.75 * 0.0036
    assert abs(res_lcdm.params["H0"] - 68.17) < 0.75 * 0.28

    # Table VI CPL (Om=0.353+-0.021, H0=63.6+-1.8, w0=-0.42+-0.21, wa=-1.75+-0.58).
    assert abs(res_cpl.params["Omega_m"] - 0.353) < 0.5 * 0.021
    assert abs(res_cpl.params["H0"] - 63.6) < 0.5 * 1.8
    assert abs(res_cpl.params["w0"] - (-0.42)) < 0.5 * 0.21
    assert abs(res_cpl.params["wa"] - (-1.75)) < 0.5 * 0.58
    assert res_lcdm.chi2 - res_cpl.chi2 > 6.0


@pytest.mark.parametrize(
    "sn_key,pub_om,sig_om,pub_w0,sig_w0,pub_wa,sig_wa,min_dchi2",
    [
        ("pantheon_plus", 0.3114, 0.0057, -0.838, 0.055, -0.62, 0.20, 6.0),
        ("union3", 0.3275, 0.0086, -0.667, 0.088, -1.09, 0.29, 11.0),
        ("des_y5", 0.3191, 0.0056, -0.752, 0.057, -0.86, 0.21, 15.0),
    ],
)
def test_desi_dr2_cmb_sn_cpl_matches_table_vi(
    all_datasets, sn_key, pub_om, sig_om, pub_w0, sig_w0, pub_wa, sig_wa, min_dchi2
):
    """DESI DR2 + Planck CMB + SNe Ia reproduces Table VI w0waCDM within 0.5 sigma."""
    jl = JointLikelihood(
        bao=[all_datasets["dr2"]],
        sn=[all_datasets[sn_key]],
        cmb=all_datasets["cmb_desi"],
    )
    res_lcdm = fit_lcdm(jl)
    res_cpl = fit_cpl(jl)
    assert res_lcdm.success and res_cpl.success

    assert abs(res_cpl.params["Omega_m"] - pub_om) < 0.5 * sig_om
    assert abs(res_cpl.params["w0"] - pub_w0) < 0.5 * sig_w0
    assert abs(res_cpl.params["wa"] - pub_wa) < 0.5 * sig_wa
    assert (res_lcdm.chi2 - res_cpl.chi2) > min_dchi2
