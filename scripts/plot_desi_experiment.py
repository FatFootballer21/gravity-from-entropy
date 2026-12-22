#!/usr/bin/env python3
"""Generate publication-grade figures for the Phase 4 DESI DR2 GfE experiment.

Reads ``out/desi_experiment_results.json`` and official DESI DR2 BAO data to
produce four standalone figures in ``figs/``:
  1. ``figs/fig1_desi_bao_residuals.png`` — DESI DR2 BAO fractional residuals
     vs. LCDM, CPL, and Lambda-GfE (M2).
  2. ``figs/fig2_eos_w_de_vs_desi.png`` — Reconstructed dark-energy equation of
     state w_DE(z) and delta H(z)/H_LCDM(z) contrasting DESI CPL, M3_GR, and M2.
  3. ``figs/fig3_profile_likelihood_and_admissibility.png`` — Late-time M2
     profile-likelihood bounds on beta_tilde alongside the cosmic admissibility
     ceiling beta_max(z) from DESI to BBN.
  4. ``figs/fig4_model_comparison_aic_bic.png`` — Model comparison (Delta chi^2,
     Delta AIC, Delta BIC relative to LCDM) across late-time and CMB-anchored
     probe combinations.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_gfe")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gfe.cosmo import (
    C_KM_S,
    comoving_distance,
    flat_cpl_H,
    flat_lcdm_H,
    hubble_distance,
    load_desi_dr2,
    predict_bao,
    solve_m2_lambda_gfe,
    solve_m3_scalar,
    sound_horizon_drag,
)

RESULTS_PATH = REPO_ROOT / "out" / "desi_experiment_results.json"
FIGS_DIR = REPO_ROOT / "figs"

# Clean scientific styling (colorblind-safe Okabe-Ito inspired palette).
PALETTE = {
    "lcdm": "#4D4D4D",
    "cpl_desy5": "#0072B2",
    "cpl_u3": "#56B4E9",
    "cpl_pp": "#009E73",
    "m2_95": "#D55E00",
    "m2_68": "#E69F00",
    "m2_wall": "#B2182B",
    "m3_gr": "#CC79A7",
    "m3_gfe": "#882255",
    "cc": "#009E73",
}


def _configure_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 220,
        "savefig.dpi": 240,
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2.0,
    })


def plot_fig1_bao_residuals(data: dict) -> Path:
    """DESI DR2 BAO fractional residuals relative to LCDM best fit."""
    dr2 = load_desi_dr2()
    sigma = np.sqrt(np.diag(dr2.cov))

    # Reference: DESI DR2 + CMB LCDM best-fit (and late-time DESI DR2 LCDM).
    b0_p = data["late_time_fits"]["DESI_DR2"]["fits"]["B0"]["params"]
    om_b0, rdh_b0 = b0_p["Omega_m"], b0_p["rd_h"]
    H_b0 = lambda z: flat_lcdm_H(z, 100.0, om_b0, include_radiation=False)
    pred_b0 = predict_bao(dr2, H_b0, rdh_b0)

    # CPL best-fit on DESI DR2 + DESY5 (late-time).
    b1_p = data["late_time_fits"]["DESI_DR2+DESY5"]["fits"]["B1"]["params"]
    H_b1 = lambda z: flat_cpl_H(
        z, 100.0, b1_p["Omega_m"], b1_p["w0"], b1_p["wa"], include_radiation=False
    )

    # M2 at DESI+PP 95% CL (8.72e-4) and at DESI-alone 95% CL (1.47e-3)
    # using profiled Omega_m and rd_h from the DESI DR2 profile scan.
    bt_pp95 = data["profile_scans"]["DESI_DR2+Pantheon+"]["beta_95_upper_2sided"]
    bt_dr2_95 = data["profile_scans"]["DESI_DR2"]["beta_95_upper_2sided"]
    bg_m2_a = solve_m2_lambda_gfe(100.0, om_b0, bt_pp95, z_max=2.5, n_steps=160, include_radiation=False)
    bg_m2_b = solve_m2_lambda_gfe(100.0, om_b0, bt_dr2_95, z_max=2.5, n_steps=160, include_radiation=False)

    z_curve = np.linspace(0.20, 2.45, 220)
    dm_b0_c = comoving_distance(z_curve, H_b0) / rdh_b0
    dh_b0_c = hubble_distance(z_curve, H_b0) / rdh_b0

    dm_b1_c = comoving_distance(z_curve, H_b1) / b1_p["rd_h"]
    dh_b1_c = hubble_distance(z_curve, H_b1) / b1_p["rd_h"]

    dm_m2a_c = comoving_distance(z_curve, bg_m2_a.H_of_z) / rdh_b0
    dh_m2a_c = hubble_distance(z_curve, bg_m2_a.H_of_z) / rdh_b0

    dm_m2b_c = comoving_distance(z_curve, bg_m2_b.H_of_z) / rdh_b0
    dh_m2b_c = hubble_distance(z_curve, bg_m2_b.H_of_z) / rdh_b0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 6.4), sharex=True, gridspec_kw={"hspace": 0.14})

    # Split DESI DR2 points by observable type.
    idx_dm = [i for i, q in enumerate(dr2.quantities) if q == "DM_over_rs"]
    idx_dv = [i for i, q in enumerate(dr2.quantities) if q == "DV_over_rs"]
    idx_dh = [i for i, q in enumerate(dr2.quantities) if q == "DH_over_rs"]

    # Top panel: D_M / r_d (plus BGS D_V / r_d marked separately).
    ax1.axhline(0.0, color=PALETTE["lcdm"], ls="--", lw=1.4, label=r"Flat $\Lambda$CDM (DESI DR2 best fit)")
    ax1.plot(z_curve, 100.0 * (dm_b1_c / dm_b0_c - 1.0), color=PALETTE["cpl_desy5"],
             label=r"CPL $w_0 w_a$CDM (DESI+DES-Y5 best fit)")
    ax1.plot(z_curve, 100.0 * (dm_m2a_c / dm_b0_c - 1.0), color=PALETTE["m2_68"],
             label=r"$\Lambda$GfE (M2), $\tilde\beta = 8.7\times 10^{-4}$ (DESI+PP 95% CL)")
    ax1.plot(z_curve, 100.0 * (dm_m2b_c / dm_b0_c - 1.0), color=PALETTE["m2_95"], ls="-.",
             label=r"$\Lambda$GfE (M2), $\tilde\beta = 1.5\times 10^{-3}$ (DESI 95% CL)")

    ax1.errorbar(
        dr2.z[idx_dm],
        100.0 * (dr2.values[idx_dm] / pred_b0[idx_dm] - 1.0),
        yerr=100.0 * (sigma[idx_dm] / pred_b0[idx_dm]),
        fmt="o", color="#111111", ms=5.5, capsize=3.0, elinewidth=1.3, zorder=5,
        label=r"DESI DR2 $D_M / r_d$",
    )
    ax1.errorbar(
        dr2.z[idx_dv],
        100.0 * (dr2.values[idx_dv] / pred_b0[idx_dv] - 1.0),
        yerr=100.0 * (sigma[idx_dv] / pred_b0[idx_dv]),
        fmt="s", color="#111111", mfc="white", ms=6.0, capsize=3.0, elinewidth=1.3, zorder=5,
        label=r"DESI DR2 $D_V / r_d$ (BGS)",
    )
    ax1.set_ylabel(r"$\Delta(D_M / r_d)\ /\ (D_M / r_d)_{\Lambda\mathrm{CDM}}$ [%]")
    ax1.set_ylim(-5.2, 4.8)
    ax1.set_title(r"DESI DR2 BAO Distance Residuals vs. $\Lambda$CDM, CPL, and $\Lambda$GfE (M2)")
    ax1.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    # Callout box noting pure GfE (M1) is off-scale.
    ax1.text(
        0.985, 0.93,
        r"Pure GfE M1 ($\Omega_\Lambda=0$): off-scale ($\Delta\chi^2 = +1410$, $>37\sigma$ ruled out)",
        transform=ax1.transAxes, ha="right", va="top", fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FDECEC", edgecolor="#C0392B", lw=0.9),
        color="#7B1A1A",
    )

    # Bottom panel: D_H / r_d (radial BAO — directly probes 1 / H(z)!).
    ax2.axhline(0.0, color=PALETTE["lcdm"], ls="--", lw=1.4)
    ax2.plot(z_curve, 100.0 * (dh_b1_c / dh_b0_c - 1.0), color=PALETTE["cpl_desy5"])
    ax2.plot(z_curve, 100.0 * (dh_m2a_c / dh_b0_c - 1.0), color=PALETTE["m2_68"])
    ax2.plot(z_curve, 100.0 * (dh_m2b_c / dh_b0_c - 1.0), color=PALETTE["m2_95"], ls="-.")
    ax2.errorbar(
        dr2.z[idx_dh],
        100.0 * (dr2.values[idx_dh] / pred_b0[idx_dh] - 1.0),
        yerr=100.0 * (sigma[idx_dh] / pred_b0[idx_dh]),
        fmt="D", color="#111111", ms=5.5, capsize=3.0, elinewidth=1.3, zorder=5,
        label=r"DESI DR2 $D_H / r_d$",
    )
    ax2.annotate(
        r"$\Lambda$GfE $+(1+z)^6$ boost in $H(z)$" + "\n" + r"pulls $D_H/r_d$ sharply down at $z \geq 1.5$",
        xy=(2.20, float(100.0 * (dh_m2b_c[-22] / dh_b0_c[-22] - 1.0))),
        xytext=(1.54, -4.95),
        fontsize=8.5,
        color=PALETTE["m2_95"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["m2_95"], lw=1.2),
    )
    ax2.set_xlabel("Redshift $z$")
    ax2.set_ylabel(r"$\Delta(D_H / r_d)\ /\ (D_H / r_d)_{\Lambda\mathrm{CDM}}$ [%]")
    ax2.set_xlim(0.20, 2.45)
    ax2.set_ylim(-5.8, 5.2)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    out = FIGS_DIR / "fig1_desi_bao_residuals.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_eos_comparison(data: dict) -> Path:
    """Hero figure: w_DE(z) and delta H(z)/H_LCDM(z) contrasting DESI CPL vs. Lambda-GfE."""
    z = np.linspace(0.0, 2.35, 300)
    H0, Om = 68.0, 0.305

    # DESI DR2 + CMB + SNe CPL curves from our verified fits.
    cpl_pp = data["cmb_anchored_fits"]["DESI_DR2+CMB+Pantheon+"]["fits"]["B1"]["params"]
    cpl_u3 = data["cmb_anchored_fits"]["DESI_DR2+CMB+Union3"]["fits"]["B1"]["params"]
    cpl_des = data["cmb_anchored_fits"]["DESI_DR2+CMB+DESY5"]["fits"]["B1"]["params"]

    w_pp = cpl_pp["w0"] + cpl_pp["wa"] * (z / (1.0 + z))
    w_u3 = cpl_u3["w0"] + cpl_u3["wa"] * (z / (1.0 + z))
    w_des = cpl_des["w0"] + cpl_des["wa"] * (z / (1.0 + z))

    # M2 at 68% CL and 95% CL of DESI DR2 + Pantheon+.
    bt_68 = data["profile_scans"]["DESI_DR2+Pantheon+"]["beta_68_upper"]
    bt_95 = data["profile_scans"]["DESI_DR2+Pantheon+"]["beta_95_upper_2sided"]
    bg_m2_68 = solve_m2_lambda_gfe(H0, Om, bt_68, z_max=2.45, n_steps=180, include_radiation=False)
    bg_m2_95 = solve_m2_lambda_gfe(H0, Om, bt_95, z_max=2.45, n_steps=180, include_radiation=False)

    # M3_GR (DESI+CMB+DESY5 best-fit thawing exponential scalar).
    m3_des = data["cmb_anchored_fits"]["DESI_DR2+CMB+DESY5"]["fits"]["M3_GR"]["params"]
    bg_m3 = solve_m3_scalar(
        H0, Om, 0.0, potential="exponential", slope=m3_des["slope"], z_max=2.45, n_steps=140,
        include_radiation=False,
    )

    w_m2_68 = np.interp(z, bg_m2_68.z_grid, bg_m2_68.w_de)
    w_m2_95 = np.interp(z, bg_m2_95.z_grid, bg_m2_95.w_de)
    w_m3 = np.interp(z, bg_m3.z_grid, bg_m3.w_de)

    # Analytical O(beta_tilde) expansion of delta H / H_LCDM for M2 at bt_95.
    E_lcdm = np.sqrt(Om * (1.0 + z) ** 3 + (1.0 - Om))
    dH_m2_68 = 100.0 * (np.interp(z, bg_m2_68.z_grid, bg_m2_68.E_grid) / E_lcdm - 1.0)
    dH_m2_95 = 100.0 * (np.interp(z, bg_m2_95.z_grid, bg_m2_95.E_grid) / E_lcdm - 1.0)
    dH_analytic = 100.0 * (0.5 * 3.75 * bt_95 * Om**2 * ((1.0 + z) ** 6 - 1.0) / (E_lcdm**2))

    # Normalized CPL H(z) at fixed (H0, Om) to illustrate shape vs. LCDM.
    E_cpl_des = np.asarray(
        flat_cpl_H(z, H0, Om, cpl_des["w0"], cpl_des["wa"], include_radiation=False), dtype=float
    ) / H0
    dH_cpl_des = 100.0 * (E_cpl_des / E_lcdm - 1.0)
    dH_m3 = 100.0 * (np.interp(z, bg_m3.z_grid, bg_m3.E_grid) / E_lcdm - 1.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), gridspec_kw={"wspace": 0.24})

    # Panel A: w_DE(z)
    ax1.axhline(-1.0, color=PALETTE["lcdm"], ls="--", lw=1.4, label=r"$\Lambda$CDM ($w = -1$)")
    ax1.fill_between(z, np.minimum(w_u3, w_pp), np.maximum(w_u3, w_pp), color=PALETTE["cpl_desy5"], alpha=0.14)
    ax1.plot(z, w_des, color=PALETTE["cpl_desy5"], label="CPL: DESI DR2 + CMB + DES-Y5")
    ax1.plot(z, w_pp, color=PALETTE["cpl_pp"], ls=":", lw=1.8, label="CPL: DESI DR2 + CMB + Pantheon+")
    ax1.plot(z, w_u3, color=PALETTE["cpl_u3"], ls="--", lw=1.7, label="CPL: DESI DR2 + CMB + Union3")
    ax1.plot(z, w_m3, color=PALETTE["m3_gr"], ls="-.", lw=1.9,
             label=rf"GR thawing scalar (M3_GR, $\lambda={m3_des['slope']:.2f}$)")
    ax1.plot(z, w_m2_68, color=PALETTE["m2_68"], lw=2.0,
             label=r"$\Lambda$GfE (M2) @ 68% CL ($\tilde\beta=3.0\times 10^{-4}$)")
    ax1.plot(z, w_m2_95, color=PALETTE["m2_95"], lw=2.3,
             label=r"$\Lambda$GfE (M2) @ 95% CL ($\tilde\beta=8.7\times 10^{-4}$)")

    ax1.annotate(
        r"$\Lambda$GfE rises steeply toward $w \to 0$" + "\n" + r"(stiff $+(1+z)^6$ excess)",
        xy=(1.95, float(np.interp(1.95, z, w_m2_95))),
        xytext=(1.02, -0.72),
        fontsize=8.5,
        color=PALETTE["m2_95"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["m2_95"], lw=1.2),
    )
    ax1.annotate(
        r"DESI CPL trend: $w_0 > -1$, drops below $-1$",
        xy=(1.55, float(np.interp(1.55, z, w_des))),
        xytext=(0.45, -1.48),
        fontsize=8.5,
        color=PALETTE["cpl_desy5"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["cpl_desy5"], lw=1.2),
    )

    ax1.set_xlim(0.0, 2.35)
    ax1.set_ylim(-1.60, 0.05)
    ax1.set_xlabel("Redshift $z$")
    ax1.set_ylabel(r"Effective Dark-Energy EOS $w_{\mathrm{DE}}(z)$")
    ax1.set_title(r"(a) Dark-Energy Equation of State: $\Lambda$GfE vs. DESI CPL")
    ax1.legend(loc="upper left", fontsize=7.9, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    # Panel B: fractional H(z) shift
    ax2.axhline(0.0, color=PALETTE["lcdm"], ls="--", lw=1.4)
    ax2.plot(z, dH_cpl_des, color=PALETTE["cpl_desy5"], label="CPL (DESI+CMB+DES-Y5, fixed $\\Omega_m$)")
    ax2.plot(z, dH_m3, color=PALETTE["m3_gr"], ls="-.", label=r"GR thawing scalar (M3_GR, $\lambda=0.83$)")
    ax2.plot(z, dH_m2_68, color=PALETTE["m2_68"], label=r"$\Lambda$GfE (M2) @ 68% CL")
    ax2.plot(z, dH_m2_95, color=PALETTE["m2_95"], lw=2.3, label=r"$\Lambda$GfE (M2) @ 95% CL (full ODE)")
    ax2.plot(z, dH_analytic, color="#111111", ls=":", lw=1.7,
             label=r"Analytic $O(\tilde\beta)$: $\frac{15}{8}\tilde\beta\,\Omega_m^2[(1+z)^6 - 1]/E^2$")

    ax2.set_xlim(0.0, 2.35)
    ax2.set_ylim(-1.2, 4.15)
    ax2.set_xlabel("Redshift $z$")
    ax2.set_ylabel(r"$\Delta H(z)\ /\ H_{\Lambda\mathrm{CDM}}(z)$ [%]")
    ax2.set_title(r"(b) Expansion Rate Shift at Fixed $(\Omega_m, H_0)$")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    out = FIGS_DIR / "fig2_eos_w_de_vs_desi.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig3_profile_and_admissibility(data: dict) -> Path:
    """Profile likelihood Delta chi^2(beta_tilde) + cosmic admissibility ceiling beta_max(z)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"wspace": 0.28})

    # Panel A: Late-time 1D profile likelihoods for M2
    curves = [
        ("DESI_DR2", "DESI DR2 alone", "#4D4D4D", "-"),
        ("DESI_DR2+CC", "DESI DR2 + CC", PALETTE["cc"], "--"),
        ("DESI_DR2+Union3", "DESI DR2 + Union3", PALETTE["cpl_u3"], "-."),
        ("DESI_DR2+Pantheon+", "DESI DR2 + Pantheon+", PALETTE["cpl_desy5"], "-"),
        ("DESI_DR2+DESY5", "DESI DR2 + DES-Y5", PALETTE["m2_95"], "-"),
    ]
    for key, label, col, ls in curves:
        sc = data["profile_scans"][key]
        bt = np.array(sc["beta_grid"], dtype=float)
        adm = np.array(sc["admissible_mask"], dtype=bool)
        c2 = np.array([np.nan if v is None else v for v in sc["chi2_grid"]], dtype=float)
        dc2 = c2 - sc["chi2_min"]
        ax1.plot(bt[adm] * 1e3, dc2[adm], color=col, ls=ls, marker="o", ms=3.4, label=label)

    bmax_late = data["admissibility_ceilings"]["Late_z2.50"]["M2_beta_max"] * 1e3
    ax1.axhline(1.0, color="#666666", ls=":", lw=1.2)
    ax1.axhline(3.841, color="#666666", ls="--", lw=1.2)
    ax1.text(0.05, 1.18, r"68% CL ($\Delta\chi^2 = 1.0$)", fontsize=8.2, color="#444444")
    ax1.text(0.05, 4.05, r"95% CL ($\Delta\chi^2 = 3.84$)", fontsize=8.2, color="#444444")

    ax1.axvline(bmax_late, color=PALETTE["m2_wall"], lw=1.5, ls="-")
    ax1.axvspan(bmax_late, 2.45, color=PALETTE["m2_wall"], alpha=0.12, hatch="///")
    ax1.text(
        bmax_late - 0.05, 2.25,
        r"$z \leq 2.5$ domain wall" + "\n" + rf"$\tilde\beta_{{\max}} = {bmax_late:.2f}\times 10^{{-3}}$",
        ha="right", va="center", fontsize=8.3, color=PALETTE["m2_wall"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["m2_wall"], alpha=0.9, lw=0.7),
    )

    ax1.set_xlim(0.0, 2.38)
    ax1.set_ylim(0.0, 8.2)
    ax1.set_xlabel(r"Dimensionless GfE coupling $\tilde\beta = \beta H_0^2 \times 10^{3}$")
    ax1.set_ylabel(r"Profile $\Delta\chi^2(\tilde\beta) = \chi^2_{\mathrm{prof}}(\tilde\beta) - \chi^2_{\min}$")
    ax1.set_title(r"(a) Late-Time Profile Likelihood Constraints on $\Lambda$GfE (M2)")
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    # Top twin axis: sqrt(beta) in Mpc for H0 = 68 km/s/Mpc.
    ax1_top = ax1.twiny()
    ax1_top.spines["top"].set_visible(True)
    ax1_top.set_xlim(ax1.get_xlim())
    ticks_m3 = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    ax1_top.set_xticks(ticks_m3)
    ax1_top.set_xticklabels([f"{np.sqrt(t * 1e-3) * (C_KM_S / 68.0):.0f}" for t in ticks_m3])
    ax1_top.set_xlabel(r"Length scale $\sqrt{\beta}$ [Mpc] ($H_0 = 68\ \mathrm{km\,s^{-1}\,Mpc^{-1}}$)", fontsize=9.2)

    # Panel B: Cosmic Admissibility Ceiling beta_max(z_adm) across cosmic history
    ceil = data["admissibility_ceilings"]
    pts_z = np.array([
        ceil["DESI_z2.33"]["z_adm"],
        ceil["CMB_z1090"]["z_adm"],
        ceil["Eq_z3400"]["z_adm"],
        ceil["PreRec_z10000"]["z_adm"],
        ceil["Rad_z30000"]["z_adm"],
    ])
    pts_b = np.array([
        ceil["DESI_z2.33"]["M2_beta_max"],
        ceil["CMB_z1090"]["M2_beta_max"],
        ceil["Eq_z3400"]["M2_beta_max"],
        ceil["PreRec_z10000"]["M2_beta_max"],
        ceil["Rad_z30000"]["M2_beta_max"],
    ])

    # Smooth analytic radiation-era extrapolation from z = 3e4 to BBN z = 1e9:
    # beta_max(z) ~ beta_max(3e4) * (3e4 / z)^4
    z_ext = np.geomspace(3.0e4, 1.0e9, 40)
    b_ext = pts_b[-1] * (3.0e4 / z_ext) ** 4

    z_all = np.concatenate([pts_z, z_ext[1:]])
    b_all = np.concatenate([pts_b, b_ext[1:]])

    ax2.loglog(pts_z, pts_b, color=PALETTE["m2_wall"], lw=2.3, marker="o", ms=5.5,
               label=r"Exact M2 ceiling $\tilde\beta_{\max}(z_{\mathrm{adm}})$")
    ax2.loglog(z_ext, b_ext, color=PALETTE["m2_wall"], lw=1.8, ls="--",
               label=r"Radiation-era scaling $\propto (1+z)^{-4}$")
    ax2.fill_between(z_all, b_all, 1.0, color=PALETTE["m2_wall"], alpha=0.12)
    ax2.text(8.0e4, 1e-4, "INADMISSIBLE\n" + r"($1 - u_k(z) \leq 0$)",
             fontsize=9.5, fontweight="bold", color=PALETTE["m2_wall"], ha="center")

    # Overlay late-time DESI+DES-Y5 95% CL empirical bound for comparison.
    bt_des_95 = data["profile_scans"]["DESI_DR2+DESY5"]["beta_95_upper_2sided"]
    ax2.scatter([2.33], [bt_des_95], color=PALETTE["cpl_desy5"], s=55, marker="s", zorder=6,
                label=r"DESI+DES-Y5 95% CL ($\tilde\beta < 6.4\times 10^{-4}$)")

    # Epoch annotations
    annots = [
        (2.33, pts_b[0], "DESI max\n($z=2.33$)", (18.0, 2.0e-3)),
        (1090.0, pts_b[1], "CMB $z_*$\n($z=1090$)", (35.0, 1.2e-11)),
        (10000.0, pts_b[3], "Pre-rec\n($z=10^4$, 83% $r_s$)", (4.5e4, 2.5e-13)),
        (1.0e9, b_ext[-1], "BBN\n($z\\sim 10^9$)", (1.2e7, 2.5e-32)),
    ]
    for zx, bx, txt, (tx, ty) in annots:
        ax2.annotate(
            txt, xy=(zx, bx), xytext=(tx, ty), fontsize=7.9, color="#222222",
            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
        )

    ax2.set_xlim(1.2, 3.0e9)
    ax2.set_ylim(1e-35, 1e-1)
    ax2.set_xlabel(r"Maximum Admissible Redshift $z_{\mathrm{adm}}$")
    ax2.set_ylabel(r"Maximum Admissible $\tilde\beta = \beta H_0^2$")
    ax2.set_title(r"(b) Cosmic Admissibility Squeeze: DESI $\to$ CMB $\to$ BBN", pad=32)
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    # Right twin axis: M_beta = H0 / sqrt(beta_tilde) in eV (H0 = 68.17 km/s/Mpc).
    ax2_r = ax2.twinx()
    ax2_r.spines["right"].set_visible(True)
    H0_eV = 2.13311945e-33 * 0.6817
    y_lo, y_hi = ax2.get_ylim()
    ax2_r.set_yscale("log")
    ax2_r.set_ylim(H0_eV / np.sqrt(y_lo), H0_eV / np.sqrt(y_hi))
    ax2_r.set_ylabel(r"Implied Scale $M_\beta = \beta^{-1/2}$ [eV]", fontsize=9.5)

    out = FIGS_DIR / "fig3_profile_likelihood_and_admissibility.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig4_model_comparison(data: dict) -> Path:
    """Delta chi^2 and Delta AIC / BIC relative to LCDM across late-time & CMB-anchored datasets."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), gridspec_kw={"wspace": 0.25})

    # Panel A: Late-time (z <= 2.5)
    late_keys = ["DESI_DR2", "DESI_DR2+CC", "DESI_DR2+Union3", "DESI_DR2+Pantheon+", "DESI_DR2+DESY5"]
    late_labels = ["DESI DR2", "DESI + CC", "DESI + Union3", "DESI + Pantheon+", "DESI + DES-Y5"]
    models_late = [
        ("B1", "CPL ($w_0 w_a$)", PALETTE["cpl_desy5"]),
        ("M2", r"$\Lambda$GfE (M2)", PALETTE["m2_95"]),
        ("M3_GR", "GR scalar (M3_GR)", PALETTE["m3_gr"]),
        ("M3", "GfE + scalar (M3)", PALETTE["m3_gfe"]),
    ]

    x = np.arange(len(late_keys))
    width = 0.19
    for idx, (m, label, col) in enumerate(models_late):
        daics = []
        dchi2s = []
        for k in late_keys:
            row = next(r for r in data["late_time_fits"][k]["comparison"] if r["model"] == m)
            daics.append(row["daic"])
            dchi2s.append(row["dchi2"])
        pos = x + (idx - 1.5) * width
        bars = ax1.bar(pos, daics, width=width, color=col, alpha=0.90, edgecolor="#222222", lw=0.6, label=label)
        # Mark raw Delta chi^2 with thin markers so both Delta AIC and Delta chi^2 are visible.
        ax1.scatter(pos, dchi2s, color="#111111", s=16, zorder=5,
                    label=r"Raw $\Delta\chi^2$ (dot)" if idx == 0 else None)

    ax1.axhline(0.0, color="#222222", lw=1.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(late_labels, rotation=18, ha="right")
    ax1.set_ylabel(r"$\Delta\mathrm{AIC}$ (bars) and $\Delta\chi^2$ (dots) vs. $\Lambda$CDM")
    ax1.set_ylim(-15.5, 4.5)
    ax1.set_title(r"(a) Late-Time Only ($z \leq 2.5$, No CMB Wall)")
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
    ax1.text(
        0.98, 0.96,
        r"Pure GfE M1 ($\Lambda=0$): $\Delta\mathrm{AIC} = +1410$ to $+2156$",
        transform=ax1.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FDECEC", edgecolor="#C0392B", lw=0.8),
        color="#7B1A1A",
    )

    # Panel B: CMB-anchored (z <= 10,000)
    cmb_keys = [
        "DESI_DR2+CMB",
        "DESI_DR2+CMB_CHW19",
        "DESI_DR2+CMB+Pantheon+",
        "DESI_DR2+CMB+Union3",
        "DESI_DR2+CMB+DESY5",
    ]
    cmb_labels = [
        "DESI+CMB\n(CamSpec)",
        "DESI+CMB\n(CHW19)",
        "DESI+CMB\n+Pantheon+",
        "DESI+CMB\n+Union3",
        "DESI+CMB\n+DES-Y5",
    ]
    models_cmb = [
        ("B1", "CPL ($w_0 w_a$)", PALETTE["cpl_desy5"]),
        ("M2", r"$\Lambda$GfE (M2, $z \leq 10^4$)", PALETTE["m2_95"]),
        ("M3_GR", "GR scalar (M3_GR)", PALETTE["m3_gr"]),
    ]

    x2 = np.arange(len(cmb_keys))
    w2 = 0.24
    for idx, (m, label, col) in enumerate(models_cmb):
        daics = []
        dchi2s = []
        for k in cmb_keys:
            rows = data["cmb_anchored_fits"][k]["comparison"]
            match = [r for r in rows if r["model"] == m]
            if match:
                daics.append(match[0]["daic"])
                dchi2s.append(match[0]["dchi2"])
            else:
                daics.append(np.nan)
                dchi2s.append(np.nan)
        pos = x2 + (idx - 1.0) * w2
        ax2.bar(pos, daics, width=w2, color=col, alpha=0.90, edgecolor="#222222", lw=0.6, label=label)
        ax2.scatter(pos, dchi2s, color="#111111", s=16, zorder=5,
                    label=r"Raw $\Delta\chi^2$ (dot)" if idx == 0 else None)

    ax2.axhline(0.0, color="#222222", lw=1.1)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cmb_labels, rotation=0, ha="center", fontsize=8.4)
    ax2.set_ylabel(r"$\Delta\mathrm{AIC}$ (bars) and $\Delta\chi^2$ (dots) vs. $\Lambda$CDM")
    ax2.set_ylim(-19.5, 4.5)
    ax2.set_title(r"(b) CMB-Anchored ($z \leq 10{,}000$, Pre-Recombination Admissible)")
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
    ax2.text(
        0.98, 0.96,
        r"Lower is better; negative $\Delta\mathrm{AIC}$ beats $\Lambda$CDM",
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F6F9", edgecolor="#888888", lw=0.8),
        color="#333333",
    )

    out = FIGS_DIR / "fig4_model_comparison_aic_bic.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    _configure_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    paths = [
        plot_fig1_bao_residuals(data),
        plot_fig2_eos_comparison(data),
        plot_fig3_profile_and_admissibility(data),
        plot_fig4_model_comparison(data),
    ]
    for p in paths:
        print(f"Saved {p} ({p.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
