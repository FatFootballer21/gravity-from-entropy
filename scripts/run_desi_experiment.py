#!/usr/bin/env python3
"""Phase 4.3 reproducible observational cosmology experiment driver.

Tests Gravity from Entropy (GfE) models (M1 pure GfE, M2 Lambda-GfE, M3 GfE +
thawing scalar dark energy) against flat LCDM (B0) and CPL w0waCDM (B1) on
official DESI DR2 BAO, Type Ia Supernovae (Pantheon+, Union3, DES-Y5), Planck
2018 compressed CMB priors, and Moresco Cosmic Chronometers H(z).

Outputs structured JSON to ``out/desi_experiment_results.json`` and prints a
concise summary of all model fits, AIC/BIC comparisons, 95% CL bounds on
``beta_tilde = beta H0^2``, admissibility ceilings, and reconstructed w(z).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gfe.cosmo import (
    JointLikelihood,
    beta_tilde_to_scales,
    compare_models,
    find_beta_admissibility_bound,
    fit_model,
    fit_model_mcmc,
    load_cosmic_chronometers,
    load_des_y5,
    load_desi_dr1,
    load_desi_dr2,
    load_pantheon_plus,
    load_planck2018_cmb,
    load_union3,
    profile_beta_tilde,
    solve_m2_lambda_gfe,
    verify_manifest,
)

OUT_PATH = REPO_ROOT / "out" / "desi_experiment_results.json"


def _serialize_fit(res) -> dict:
    bg_diag = {}
    if res.background is not None:
        bg = res.background
        z_eval = np.array([0.0, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 2.33])
        z_valid = z_eval[z_eval <= bg.z_grid[-1] + 1e-9]
        bg_diag = {
            "Omega_Lambda": bg.Omega_Lambda,
            "min_one_minus_u": bg.min_one_minus_u,
            "max_abs_E_00": bg.max_abs_E_00,
            "max_abs_E_ii": bg.max_abs_E_ii,
            "z_samples": z_valid.tolist(),
            "H_samples": [float(bg.H_of_z(z)) for z in z_valid] if bg.H_of_z is not None else [],
            "w_eff_samples": np.interp(z_valid, bg.z_grid, bg.w_eff).tolist(),
            "w_de_samples": np.interp(z_valid, bg.z_grid, bg.w_de).tolist(),
            "lambda_G_samples": np.interp(z_valid, bg.z_grid, bg.lambda_G).tolist(),
            "w_lambda_samples": [
                float(x) if np.isfinite(x) else None
                for x in np.interp(z_valid, bg.z_grid, np.nan_to_num(bg.w_lambda, nan=0.0))
            ],
        }
    return {
        "model": res.model,
        "dataset": res.dataset_label,
        "regime": res.regime,
        "z_max": res.z_max,
        "n_data": res.n_data,
        "n_params": res.n_params,
        "chi2": res.chi2 if np.isfinite(res.chi2) else None,
        "aic": res.aic if np.isfinite(res.aic) else None,
        "bic": res.bic if np.isfinite(res.bic) else None,
        "admissible": res.admissible,
        "success": res.success,
        "params": res.params,
        "uncertainties": {
            k: (v if np.isfinite(v) else None) for k, v in res.uncertainties.items()
        },
        "breakdown": res.breakdown,
        "diagnostics": bg_diag,
        "extra": res.extra,
    }


def _serialize_profile(prof) -> dict:
    return {
        "model": prof.model,
        "dataset": prof.dataset_label,
        "beta_grid": prof.beta_grid.tolist(),
        "chi2_grid": [float(x) if np.isfinite(x) else None for x in prof.chi2_grid],
        "admissible_mask": prof.admissible_mask.tolist(),
        "min_one_minus_u": [float(x) if np.isfinite(x) else None for x in prof.min_one_minus_u],
        "max_abs_E_00": [float(x) if np.isfinite(x) else None for x in prof.max_abs_E_00],
        "best_beta_tilde": prof.best_beta_tilde,
        "chi2_min": prof.chi2_min,
        "chi2_at_zero": prof.chi2_at_zero,
        "beta_68_upper": prof.beta_68_upper,
        "beta_95_upper_1sided": prof.beta_95_upper_1sided,
        "beta_95_upper_2sided": prof.beta_95_upper_2sided,
        "scales_95": prof.scales_95,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 4.3 DESI + multi-probe GfE experiment.")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="Output JSON path.")
    parser.add_argument("--fast", action="store_true", help="Use lighter MCMC settings for quick smoke runs.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    verified = verify_manifest()
    print(f"[1/6] Verified {len(verified)} dataset files against manifest SHA-256.")

    dr2 = load_desi_dr2()
    dr1 = load_desi_dr1()
    pp = load_pantheon_plus()
    u3 = load_union3()
    des = load_des_y5()
    cmb_desi = load_planck2018_cmb("desi_dr2_theta")
    cmb_chw = load_planck2018_cmb("chw2019_wcdm")
    cc = load_cosmic_chronometers(include_sys_cov=True)

    results: dict = {
        "manifest_files": len(verified),
        "admissibility_ceilings": {},
        "late_time_fits": {},
        "cmb_anchored_fits": {},
        "profile_scans": {},
        "mcmc_posteriors": {},
        "reconstructed_eos": {},
    }

    # ------------------------------------------------------------------
    # [2/6] Exact theoretical admissibility ceilings beta_max(z)
    # ------------------------------------------------------------------
    print("[2/6] Computing exact GfE admissibility ceilings beta_max(z)...")
    for label, z_adm, n_st in [
        ("DESI_z2.33", 2.33, 120),
        ("Late_z2.50", 2.50, 120),
        ("CMB_z1090", 1090.0, 200),
        ("Eq_z3400", 3400.0, 260),
        ("PreRec_z10000", 10000.0, 320),
        ("Rad_z30000", 30000.0, 360),
    ]:
        bmax_m2 = find_beta_admissibility_bound(68.17, 0.303, z_adm, model="M2", n_steps=n_st)
        bmax_m1 = find_beta_admissibility_bound(68.17, 1.0, z_adm, model="M1", n_steps=n_st)
        results["admissibility_ceilings"][label] = {
            "z_adm": z_adm,
            "M2_beta_max": bmax_m2,
            "M2_scales": beta_tilde_to_scales(bmax_m2, 68.17),
            "M1_beta_max": bmax_m1,
            "M1_scales": beta_tilde_to_scales(bmax_m1, 68.17),
        }
        print(
            f"  {label:12s}: M2 beta_max = {bmax_m2:.3e} "
            f"(M_beta >= {beta_tilde_to_scales(bmax_m2, 68.17)['M_beta_eV']:.2e} eV), "
            f"M1 beta_max = {bmax_m1:.3e}"
        )

    # ------------------------------------------------------------------
    # [3/6] Late-time-only model matrix (z <= 2.5, NO CMB wall)
    # ------------------------------------------------------------------
    print("[3/6] Running late-time model matrix (z <= 2.5)...")
    late_datasets = [
        ("DESI_DR2", JointLikelihood(bao=[dr2]), ("B0", "B1", "M1", "M1_a5", "M2", "M3_GR", "M3")),
        ("DESI_DR1", JointLikelihood(bao=[dr1]), ("B0", "B1", "M2")),
        ("DESI_DR2+CC", JointLikelihood(bao=[dr2], cc=cc), ("B0", "B1", "M1", "M2", "M3_GR", "M3")),
        ("DESI_DR2+Union3", JointLikelihood(bao=[dr2], sn=[u3]), ("B0", "B1", "M1", "M2", "M3_GR", "M3")),
        ("DESI_DR2+Pantheon+", JointLikelihood(bao=[dr2], sn=[pp]), ("B0", "B1", "M1", "M2", "M3_GR", "M3")),
        ("DESI_DR2+DESY5", JointLikelihood(bao=[dr2], sn=[des]), ("B0", "B1", "M1", "M2", "M3_GR", "M3")),
        ("DESI_DR2+Pantheon++CC", JointLikelihood(bao=[dr2], sn=[pp], cc=cc), ("B0", "B1", "M2", "M3_GR", "M3")),
    ]

    bmax_late = results["admissibility_ceilings"]["Late_z2.50"]["M2_beta_max"]
    for ds_label, jl, models in late_datasets:
        print(f"  Dataset: {ds_label} (N={jl.n_data})", flush=True)
        fit_objs = []
        fit_map = {}
        for m in models:
            if m == "M3_GR":
                r = fit_model(
                    m, jl, dataset_label=ds_label, z_max=2.5, n_steps=45,
                    max_nm_iter=120, max_lbfgs_iter=40,
                )
            elif m == "M3":
                # Warm-start M3 directly from M3_GR best-fit at beta_tilde = 0 and 5e-4.
                custom = None
                if "M3_GR" in fit_map and fit_map["M3_GR"].admissible:
                    base_v = list(fit_map["M3_GR"].params.values())
                    custom = [
                        np.array(base_v + [0.0], dtype=float),
                        np.array(base_v + [6e-4], dtype=float),
                    ]
                r = fit_model(
                    m, jl, dataset_label=ds_label, z_max=2.5, n_steps=40,
                    beta_upper_override=0.95 * bmax_late,
                    custom_starts=custom,
                    max_nm_iter=100, max_lbfgs_iter=30,
                    compute_uncertainties=False,
                )
            elif m == "M2":
                r = fit_model(
                    m, jl, dataset_label=ds_label, z_max=2.5, n_steps=70,
                    beta_upper_override=0.95 * bmax_late,
                    max_nm_iter=200, max_lbfgs_iter=80,
                )
            else:
                r = fit_model(
                    m, jl, dataset_label=ds_label, z_max=2.5, n_steps=70,
                    max_nm_iter=200, max_lbfgs_iter=80,
                )
            fit_objs.append(r)
            fit_map[m] = r
        comp = compare_models(fit_objs, ref_model="B0")
        results["late_time_fits"][ds_label] = {
            "fits": {r.model: _serialize_fit(r) for r in fit_objs},
            "comparison": comp,
        }
        for row in comp:
            bt_str = f", bt={row['params']['beta_tilde']:.2e}" if "beta_tilde" in row["params"] else ""
            sl_str = f", lam={row['params']['slope']:.3f}" if "slope" in row["params"] else ""
            print(
                f"    {row['model']:6s} (k={row['n_params']}): chi2={row['chi2']:8.2f}, "
                f"dchi2={row['dchi2']:+7.2f}, dAIC={row['daic']:+7.2f}, dBIC={row['dbic']:+7.2f}{bt_str}{sl_str}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # [4/6] CMB-anchored model matrix (z <= 10000, full pre-recombination plasma)
    # ------------------------------------------------------------------
    print("[4/6] Running CMB-anchored model matrix (z <= 10000)...", flush=True)
    cmb_datasets = [
        ("DESI_DR2+CMB", JointLikelihood(bao=[dr2], cmb=cmb_desi), ("B0", "B1", "M2", "M3_GR")),
        ("DESI_DR2+CMB_CHW19", JointLikelihood(bao=[dr2], cmb=cmb_chw), ("B0", "B1", "M2")),
        ("DESI_DR2+CMB+Pantheon+", JointLikelihood(bao=[dr2], sn=[pp], cmb=cmb_desi), ("B0", "B1", "M2", "M3_GR")),
        ("DESI_DR2+CMB+Union3", JointLikelihood(bao=[dr2], sn=[u3], cmb=cmb_desi), ("B0", "B1", "M2", "M3_GR")),
        ("DESI_DR2+CMB+DESY5", JointLikelihood(bao=[dr2], sn=[des], cmb=cmb_desi), ("B0", "B1", "M2", "M3_GR")),
        ("DESI_DR2+CMB+Pantheon++CC", JointLikelihood(bao=[dr2], sn=[pp], cmb=cmb_desi, cc=cc), ("B0", "B1", "M2", "M3_GR")),
    ]
    bmax_cmb = results["admissibility_ceilings"]["PreRec_z10000"]["M2_beta_max"]
    for ds_label, jl, models in cmb_datasets:
        print(f"  Dataset: {ds_label} (N={jl.n_data})", flush=True)
        fit_objs = []
        for m in models:
            if m == "M3_GR":
                r = fit_model(
                    m, jl, dataset_label=ds_label, z_max=20.0, n_steps=50,
                    max_nm_iter=120, max_lbfgs_iter=40,
                )
            elif m == "M2":
                r = fit_model(
                    m,
                    jl,
                    dataset_label=ds_label,
                    z_max=10000.0,
                    n_steps=280,
                    beta_upper_override=0.90 * bmax_cmb,
                    max_nm_iter=120,
                    max_lbfgs_iter=40,
                    compute_uncertainties=False,
                )
            else:
                r = fit_model(
                    m, jl, dataset_label=ds_label, z_max=10000.0, n_steps=100,
                    max_nm_iter=180, max_lbfgs_iter=60,
                )
            fit_objs.append(r)
        comp = compare_models(fit_objs, ref_model="B0")
        results["cmb_anchored_fits"][ds_label] = {
            "fits": {r.model: _serialize_fit(r) for r in fit_objs},
            "comparison": comp,
        }
        for row in comp:
            bt_str = f", bt={row['params']['beta_tilde']:.2e}" if "beta_tilde" in row["params"] else ""
            sl_str = f", lam={row['params']['slope']:.3f}" if "slope" in row["params"] else ""
            print(
                f"    {row['model']:6s} (k={row['n_params']}): chi2={row['chi2']:8.2f}, "
                f"dchi2={row['dchi2']:+7.2f}, dAIC={row['daic']:+7.2f}, dBIC={row['dbic']:+7.2f}{bt_str}{sl_str}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # [5/6] 1D Profile-likelihood scans in beta_tilde for M2 (Lambda-GfE)
    # ------------------------------------------------------------------
    print("[5/6] Running M2 profile-likelihood scans in beta_tilde...", flush=True)
    late_grid = np.concatenate((
        [0.0],
        np.geomspace(1e-5, 0.96 * bmax_late, 15),
        [1.05 * bmax_late],
    ))
    for ds_label, jl in [
        ("DESI_DR2", JointLikelihood(bao=[dr2])),
        ("DESI_DR2+CC", JointLikelihood(bao=[dr2], cc=cc)),
        ("DESI_DR2+Union3", JointLikelihood(bao=[dr2], sn=[u3])),
        ("DESI_DR2+Pantheon+", JointLikelihood(bao=[dr2], sn=[pp])),
        ("DESI_DR2+DESY5", JointLikelihood(bao=[dr2], sn=[des])),
    ]:
        prof = profile_beta_tilde("M2", jl, late_grid, dataset_label=ds_label, z_max=2.5, n_steps=80)
        results["profile_scans"][ds_label] = _serialize_profile(prof)
        print(
            f"  {ds_label:20s}: best_bt={prof.best_beta_tilde:.2e}, "
            f"68%<{prof.beta_68_upper:.2e}, 95%(1s)<{prof.beta_95_upper_1sided:.2e}, "
            f"95%(2s)<{prof.beta_95_upper_2sided:.2e} "
            f"(sqrt(b)<{prof.scales_95['sqrt_beta_Mpc']:.1f} Mpc, M_b>{prof.scales_95['M_beta_eV']:.2e} eV)"
        )

    # CMB-anchored profile scan inside the pre-recombination admissible window [0, 0.85*bmax_cmb]
    cmb_grid = np.linspace(0.0, 0.85 * bmax_cmb, 8)
    prof_cmb = profile_beta_tilde(
        "M2",
        JointLikelihood(bao=[dr2], cmb=cmb_desi),
        cmb_grid,
        dataset_label="DESI_DR2+CMB",
        z_max=10000.0,
        n_steps=280,
    )
    results["profile_scans"]["DESI_DR2+CMB"] = _serialize_profile(prof_cmb)
    print(
        f"  {'DESI_DR2+CMB':20s}: max |Delta chi2| across [0, {0.85*bmax_cmb:.2e}] = "
        f"{np.nanmax(np.abs(prof_cmb.chi2_grid - prof_cmb.chi2_at_zero)):.3e}"
    )

    # ------------------------------------------------------------------
    # [6/6] Goodman-Weare Ensemble MCMC cross-check on late-time M2
    # ------------------------------------------------------------------
    print("[6/6] Running Goodman-Weare ensemble MCMC posterior checks for M2...")
    nw = 10 if args.fast else 16
    ns = 60 if args.fast else 160
    bi = 20 if args.fast else 50
    for ds_label, jl in [
        ("DESI_DR2", JointLikelihood(bao=[dr2])),
        ("DESI_DR2+Union3", JointLikelihood(bao=[dr2], sn=[u3])),
        ("DESI_DR2+CC", JointLikelihood(bao=[dr2], cc=cc)),
    ]:
        _, mcmc = fit_model_mcmc(
            "M2",
            jl,
            dataset_label=ds_label,
            z_max=2.5,
            n_steps_ode=60,
            n_walkers=nw,
            n_mcmc_steps=ns,
            burn_in=bi,
            beta_upper_override=0.98 * bmax_late,
            seed=2026,
        )
        results["mcmc_posteriors"][ds_label] = {
            "model": mcmc.model,
            "dataset": mcmc.dataset_label,
            "n_samples": int(mcmc.samples.shape[0]),
            "acceptance_fraction": mcmc.acceptance_fraction,
            "summary": mcmc.summary,
        }
        bt_s = mcmc.summary["beta_tilde"]
        print(
            f"  MCMC {ds_label:16s}: acc={mcmc.acceptance_fraction:.2f}, "
            f"beta_tilde median={bt_s['median']:.2e}, 68%<{bt_s['q68']:.2e}, 95%<{bt_s['q95']:.2e}"
        )

    # Reconstruct M2 w_de(z) & w_lambda(z) at the late-time DESI+Pantheon+ 95% CL upper bound
    # for direct comparison with DESI CPL!
    bt_95_pp = results["profile_scans"]["DESI_DR2+Pantheon+"]["beta_95_upper_2sided"]
    bg_m2_95 = solve_m2_lambda_gfe(68.0, 0.305, bt_95_pp, z_max=2.5, n_steps=160)
    z_samp = np.array([0.0, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 2.33])
    results["reconstructed_eos"]["M2_at_95CL_DESI_PP"] = {
        "beta_tilde": bt_95_pp,
        "z": z_samp.tolist(),
        "w_eff": np.interp(z_samp, bg_m2_95.z_grid, bg_m2_95.w_eff).tolist(),
        "w_de": np.interp(z_samp, bg_m2_95.z_grid, bg_m2_95.w_de).tolist(),
        "w_lambda": np.interp(z_samp, bg_m2_95.z_grid, bg_m2_95.w_lambda).tolist(),
        "lambda_G": np.interp(z_samp, bg_m2_95.z_grid, bg_m2_95.lambda_G).tolist(),
        "E_over_ELCDM_minus_1": (
            np.interp(z_samp, bg_m2_95.z_grid, bg_m2_95.E_grid)
            / np.sqrt(0.305 * (1.0 + z_samp) ** 3 + 0.695)
            - 1.0
        ).tolist(),
    }

    results["elapsed_seconds"] = round(time.perf_counter() - t_start, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {results['elapsed_seconds']:.1f}s. Wrote {args.out}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
