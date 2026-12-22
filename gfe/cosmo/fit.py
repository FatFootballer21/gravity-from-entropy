"""Phase 4.3: Cosmological parameter inference, profile likelihoods, and MCMC.

Provides unified maximum-likelihood fitting, profile-likelihood scans in the
dimensionless GfE coupling ``beta_tilde = beta * H0^2 >= 0``, pure-NumPy
Goodman-Weare affine-invariant ensemble MCMC sampling, admissibility ceiling
detection, physical scale conversion (``sqrt(beta)`` in Mpc and ``M_beta`` in
eV), and AIC/BIC model comparison across the full model ladder:

- ``B0``: Flat LCDM
- ``B1``: Flat CPL (w0-wa) CDM
- ``M1`` / ``M1_a5``: Pure GfE + dust & radiation (Omega_Lambda = 0)
- ``M2``: Lambda-GfE (constant Weyl-stationarity Lambda + GfE corrections)
- ``M3_GR``: GR thawing scalar dark energy (beta_tilde = 0 baseline for M3)
- ``M3``: GfE + thawing scalar dark energy (exponential or quadratic potential)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import minimize

from .distances import C_KM_S, flat_cpl_H, flat_lcdm_H
from .likelihoods import JointLikelihood, _finite_diff_uncertainties, _optimize_multistart
from .models import (
    CosmoBackground,
    solve_b0_lcdm,
    solve_b1_cpl,
    solve_m1_pure_gfe,
    solve_m2_lambda_gfe,
    solve_m3_scalar,
)

__all__ = [
    "H0_100_EV",
    "beta_tilde_to_scales",
    "find_beta_admissibility_bound",
    "ModelFitResult",
    "ProfileScanResult",
    "MCMCResult",
    "fit_model",
    "profile_beta_tilde",
    "run_ensemble_mcmc",
    "fit_model_mcmc",
    "compare_models",
]

# Exact value of H0 = 100 km s^-1 Mpc^-1 in eV (hbar = c = 1):
#   100 km / (3.085677581491367e19 km) * 6.582119569e-16 eV*s = 2.13311945e-33 eV.
H0_100_EV: float = 2.13311945e-33


def beta_tilde_to_scales(beta_tilde: float, H0: float = 68.0) -> dict[str, float]:
    """Convert dimensionless ``beta_tilde = beta * H0^2`` to physical scales.

    Returns:
    - ``sqrt_beta_Mpc``: length scale sqrt(beta) = sqrt(beta_tilde) * (c / H0) in Mpc.
    - ``M_beta_eV``: energy scale M_beta = beta^(-1/2) = H0 / sqrt(beta_tilde) in eV.
    - ``M_beta_over_H0``: dimensionless ratio M_beta / H0 = beta_tilde^(-1/2).
    """
    bt = float(beta_tilde)
    h = float(H0) / 100.0
    H0_eV = H0_100_EV * h
    c_over_H0 = C_KM_S / float(H0)
    if bt <= 0.0:
        return {
            "beta_tilde": 0.0,
            "sqrt_beta_Mpc": 0.0,
            "M_beta_eV": float("inf"),
            "M_beta_over_H0": float("inf"),
        }
    s = float(np.sqrt(bt))
    return {
        "beta_tilde": bt,
        "sqrt_beta_Mpc": s * c_over_H0,
        "M_beta_eV": H0_eV / s,
        "M_beta_over_H0": 1.0 / s,
    }


def find_beta_admissibility_bound(
    H0: float,
    Omega_m: float,
    z_max: float,
    *,
    model: str = "M2",
    include_radiation: bool = True,
    n_steps: int = 120,
    slope: float = 0.5,
) -> float:
    """Locate the maximum admissible ``beta_tilde`` keeping ``1 - u_k(z) > 0`` on ``[0, z_max]``."""

    def _is_ok(bt: float) -> bool:
        if model == "M2":
            bg = solve_m2_lambda_gfe(
                H0, Omega_m, bt, z_max=z_max, n_steps=n_steps, include_radiation=include_radiation
            )
        elif model == "M1":
            bg = solve_m1_pure_gfe(
                H0, bt, z_max=z_max, n_steps=n_steps, include_radiation=include_radiation
            )
        elif model == "M3":
            bg = solve_m3_scalar(
                H0,
                Omega_m,
                bt,
                potential="exponential",
                slope=slope,
                z_max=z_max,
                n_steps=n_steps,
                include_radiation=include_radiation,
            )
        else:
            raise ValueError(f"Unsupported model for admissibility scan: {model!r}")
        return bool(bg.admissible)

    # Exponential bracket in log10(beta_tilde).
    lo = 0.0
    hi = 1e-13
    while hi < 1.0 and _is_ok(hi):
        lo = hi
        hi *= 10.0
    if lo == 0.0:
        # Even 1e-13 failed: step down.
        hi = 1e-13
        lo = 1e-18
        while lo > 1e-30 and not _is_ok(lo):
            hi = lo
            lo *= 0.1
        if not _is_ok(lo):
            return 0.0

    # Bisection in log-space for 30 iterations -> ~1e-3 relative precision.
    log_lo = float(np.log10(lo))
    log_hi = float(np.log10(hi))
    for _ in range(30):
        mid = 0.5 * (log_lo + log_hi)
        if _is_ok(10.0**mid):
            log_lo = mid
        else:
            log_hi = mid
    return float(10.0**log_lo)


@dataclass(frozen=True)
class ModelFitResult:
    """Maximum-likelihood fit summary for any model in the B0/B1/M1/M2/M3 ladder."""

    model: str
    dataset_label: str
    regime: str
    z_max: float
    params: dict[str, float]
    uncertainties: dict[str, float]
    chi2: float
    breakdown: dict[str, float]
    n_data: int
    n_params: int
    aic: float
    bic: float
    success: bool
    admissible: bool
    background: CosmoBackground | None = None
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ProfileScanResult:
    """1D profile likelihood scan in ``beta_tilde = beta * H0^2 >= 0``."""

    model: str
    dataset_label: str
    beta_grid: np.ndarray
    chi2_grid: np.ndarray
    admissible_mask: np.ndarray
    min_one_minus_u: np.ndarray
    max_abs_E_00: np.ndarray
    best_beta_tilde: float
    chi2_min: float
    chi2_at_zero: float
    beta_68_upper: float
    beta_95_upper_1sided: float
    beta_95_upper_2sided: float
    scales_95: dict[str, float]


@dataclass(frozen=True)
class MCMCResult:
    """Summary of affine-invariant ensemble MCMC posterior sampling."""

    model: str
    dataset_label: str
    param_names: tuple[str, ...]
    samples: np.ndarray
    log_probs: np.ndarray
    acceptance_fraction: float
    summary: dict[str, dict[str, float]]


def _detect_regime(likelihood: JointLikelihood) -> tuple[str, float]:
    """Infer likelihood regime and required z_max from attached probes."""
    if likelihood.cmb is not None:
        return "cmb_anchored", 10000.0
    max_z = 2.5
    for ds in likelihood.bao:
        max_z = max(max_z, float(np.max(ds.z)) + 0.15)
    for ds in likelihood.sn:
        max_z = max(max_z, float(np.max(ds.z_hd)) + 0.15)
    if likelihood.cc is not None:
        max_z = max(max_z, float(np.max(likelihood.cc.z)) + 0.15)
        return "late_H0_rd", max_z
    return "late_rdh", max_z


def _build_model_evaluator(
    model: str,
    likelihood: JointLikelihood,
    *,
    regime: str,
    z_max: float,
    n_steps: int,
    m3_potential: str = "exponential",
    fixed_beta_tilde: float | None = None,
    beta_upper_override: float | None = None,
) -> tuple[
    tuple[str, ...],
    list[np.ndarray],
    list[tuple[float, float]],
    np.ndarray,
    Callable[[np.ndarray], tuple[CosmoBackground, dict]],
]:
    """Build parameter spec, starts, bounds, FD steps, and evaluator for ``model``."""
    has_bao = len(likelihood.bao) > 0
    has_cmb = regime == "cmb_anchored"
    has_cc = regime == "late_H0_rd"
    include_rad = has_cmb or has_cc

    # Determine safe upper bound on beta_tilde for the requested redshift range.
    if beta_upper_override is not None:
        bt_hi = float(beta_upper_override)
    elif has_cmb:
        bt_hi = 2.5e-14
    elif model in ("M1", "M1_a5"):
        bt_hi = 0.04
    else:
        bt_hi = 0.025

    def _eval_bg_and_like(
        bg: CosmoBackground,
        *,
        omega_b: float | None = None,
        r_d: float | None = None,
    ) -> tuple[CosmoBackground, dict]:
        ev = likelihood.evaluate_background(bg, omega_b=omega_b, r_d=r_d)
        return bg, ev

    # ---------------- B0: Flat LCDM ----------------
    if model in ("B0", "LCDM"):
        if has_cmb:
            names = ("H0", "Omega_m", "omega_b")
            starts = [np.array([68.0, 0.305, 0.0223]), np.array([67.4, 0.315, 0.0224])]
            bounds = [(45.0, 95.0), (0.05, 0.75), (0.015, 0.030)]
            steps = np.array([1e-2, 1e-4, 1e-5])

            def ev_fn(x: np.ndarray):
                H0, om, wb = float(x[0]), float(x[1]), float(x[2])
                bg = solve_b0_lcdm(H0, om, z_max=z_max, include_radiation=True)
                return _eval_bg_and_like(bg, omega_b=wb)

        elif has_cc:
            if has_bao:
                names = ("H0", "Omega_m", "r_d")
                starts = [np.array([68.0, 0.30, 148.0]), np.array([70.0, 0.32, 145.0])]
                bounds = [(45.0, 95.0), (0.05, 0.75), (100.0, 200.0)]
                steps = np.array([1e-2, 1e-4, 2e-2])

                def ev_fn(x: np.ndarray):
                    H0, om, rd = float(x[0]), float(x[1]), float(x[2])
                    bg = solve_b0_lcdm(H0, om, z_max=z_max, include_radiation=True)
                    return _eval_bg_and_like(bg, r_d=rd)
            else:
                names = ("H0", "Omega_m")
                starts = [np.array([68.0, 0.30]), np.array([70.0, 0.32])]
                bounds = [(45.0, 95.0), (0.05, 0.75)]
                steps = np.array([1e-2, 1e-4])

                def ev_fn(x: np.ndarray):
                    H0, om = float(x[0]), float(x[1])
                    bg = solve_b0_lcdm(H0, om, z_max=z_max, include_radiation=True)
                    return _eval_bg_and_like(bg)
        else:
            if has_bao:
                names = ("Omega_m", "rd_h")
                starts = [np.array([0.30, 101.5]), np.array([0.32, 99.5])]
                bounds = [(0.05, 0.75), (60.0, 150.0)]
                steps = np.array([1e-4, 1e-2])

                def ev_fn(x: np.ndarray):
                    om, rdh = float(x[0]), float(x[1])
                    bg = solve_b0_lcdm(100.0, om, z_max=z_max, include_radiation=False)
                    return _eval_bg_and_like(bg, r_d=rdh)
            else:
                names = ("Omega_m",)
                starts = [np.array([0.30]), np.array([0.35])]
                bounds = [(0.05, 0.75)]
                steps = np.array([1e-4])

                def ev_fn(x: np.ndarray):
                    om = float(x[0])
                    bg = solve_b0_lcdm(100.0, om, z_max=z_max, include_radiation=False)
                    return _eval_bg_and_like(bg)

        return names, starts, bounds, steps, ev_fn

    # ---------------- B1: Flat CPL (w0-wa) ----------------
    if model in ("B1", "CPL"):
        if has_cmb:
            names = ("H0", "Omega_m", "omega_b", "w0", "wa")
            starts = [
                np.array([67.0, 0.315, 0.0223, -0.80, -0.70]),
                np.array([64.0, 0.350, 0.0223, -0.45, -1.65]),
            ]
            bounds = [(45.0, 95.0), (0.05, 0.75), (0.015, 0.030), (-2.5, 0.5), (-3.5, 1.5)]
            steps = np.array([1e-2, 1e-4, 1e-5, 1e-3, 2e-3])

            def ev_fn(x: np.ndarray):
                H0, om, wb, w0, wa = [float(v) for v in x]
                if w0 + wa >= 0.0:
                    bg = solve_b1_cpl(H0, om, w0, wa, z_max=z_max, include_radiation=True)
                    return bg, {"admissible": False, "reason": "w0+wa>=0", "chi2": float("inf"), "loglike": float("-inf")}
                bg = solve_b1_cpl(H0, om, w0, wa, z_max=z_max, include_radiation=True)
                return _eval_bg_and_like(bg, omega_b=wb)

        elif has_cc:
            if has_bao:
                names = ("H0", "Omega_m", "r_d", "w0", "wa")
                starts = [
                    np.array([68.0, 0.31, 147.0, -0.80, -0.70]),
                    np.array([67.0, 0.34, 147.0, -0.55, -1.30]),
                ]
                bounds = [(45.0, 95.0), (0.05, 0.75), (100.0, 200.0), (-2.5, 0.5), (-3.5, 1.5)]
                steps = np.array([1e-2, 1e-4, 2e-2, 1e-3, 2e-3])

                def ev_fn(x: np.ndarray):
                    H0, om, rd, w0, wa = [float(v) for v in x]
                    if w0 + wa >= 0.0:
                        return solve_b0_lcdm(H0, om, z_max=z_max), {"admissible": False, "chi2": float("inf"), "loglike": float("-inf")}
                    bg = solve_b1_cpl(H0, om, w0, wa, z_max=z_max, include_radiation=True)
                    return _eval_bg_and_like(bg, r_d=rd)
            else:
                names = ("H0", "Omega_m", "w0", "wa")
                starts = [np.array([68.0, 0.31, -0.80, -0.70])]
                bounds = [(45.0, 95.0), (0.05, 0.75), (-2.5, 0.5), (-3.5, 1.5)]
                steps = np.array([1e-2, 1e-4, 1e-3, 2e-3])

                def ev_fn(x: np.ndarray):
                    H0, om, w0, wa = [float(v) for v in x]
                    bg = solve_b1_cpl(H0, om, w0, wa, z_max=z_max, include_radiation=True)
                    return _eval_bg_and_like(bg)
        else:
            if has_bao:
                names = ("Omega_m", "rd_h", "w0", "wa")
                starts = [
                    np.array([0.32, 100.5, -0.80, -0.70]),
                    np.array([0.35, 97.5, -0.50, -1.50]),
                ]
                bounds = [(0.05, 0.75), (60.0, 150.0), (-2.5, 0.5), (-3.5, 1.5)]
                steps = np.array([1e-4, 1e-2, 1e-3, 2e-3])

                def ev_fn(x: np.ndarray):
                    om, rdh, w0, wa = [float(v) for v in x]
                    if w0 + wa >= 0.0:
                        return solve_b0_lcdm(100.0, om, z_max=z_max), {"admissible": False, "chi2": float("inf"), "loglike": float("-inf")}
                    bg = solve_b1_cpl(100.0, om, w0, wa, z_max=z_max, include_radiation=False)
                    return _eval_bg_and_like(bg, r_d=rdh)
            else:
                names = ("Omega_m", "w0", "wa")
                starts = [np.array([0.31, -0.85, -0.50])]
                bounds = [(0.05, 0.75), (-2.5, 0.5), (-3.5, 1.5)]
                steps = np.array([1e-4, 1e-3, 2e-3])

                def ev_fn(x: np.ndarray):
                    om, w0, wa = [float(v) for v in x]
                    bg = solve_b1_cpl(100.0, om, w0, wa, z_max=z_max, include_radiation=False)
                    return _eval_bg_and_like(bg)

        return names, starts, bounds, steps, ev_fn

    # ---------------- M1 / M1_a5: Pure GfE (Omega_Lambda = 0) ----------------
    if model in ("M1", "M1_pure_GfE", "M1_a5"):
        variant = "mean_field_a5" if model == "M1_a5" else "full"
        bt_init = min(1e-4, 0.25 * bt_hi)

        if has_cmb:
            base_names = ("H0", "omega_b")
            base_starts = [np.array([62.0, 0.0222]), np.array([67.0, 0.0223])]
            base_bounds = [(40.0, 95.0), (0.015, 0.030)]
            base_steps = [1e-2, 1e-5]
        elif has_cc:
            if has_bao:
                base_names = ("H0", "r_d")
                base_starts = [np.array([65.0, 145.0]), np.array([68.0, 130.0])]
                base_bounds = [(40.0, 95.0), (80.0, 220.0)]
                base_steps = [1e-2, 2e-2]
            else:
                base_names = ("H0",)
                base_starts = [np.array([65.0])]
                base_bounds = [(40.0, 95.0)]
                base_steps = [1e-2]
        else:
            if has_bao:
                base_names = ("rd_h",)
                base_starts = [np.array([85.0]), np.array([95.0])]
                base_bounds = [(40.0, 160.0)]
                base_steps = [1e-2]
            else:
                base_names = ()
                base_starts = [np.array([])]
                base_bounds = []
                base_steps = []

        if fixed_beta_tilde is None:
            names = base_names + ("beta_tilde",)
            starts = [np.append(s, bt_init) for s in base_starts] + [np.append(base_starts[0], 0.0)]
            bounds = base_bounds + [(0.0, bt_hi)]
            steps = np.array(base_steps + [max(1e-12, 1e-3 * bt_hi)], dtype=float)
        else:
            names = base_names
            starts = base_starts
            bounds = base_bounds
            steps = np.array(base_steps, dtype=float)

        def ev_fn(x: np.ndarray):
            bt = float(fixed_beta_tilde) if fixed_beta_tilde is not None else float(x[-1])
            if has_cmb:
                H0, wb = float(x[0]), float(x[1])
                bg = solve_m1_pure_gfe(H0, bt, variant=variant, z_max=z_max, n_steps=n_steps, include_radiation=True)
                return _eval_bg_and_like(bg, omega_b=wb)
            if has_cc:
                H0 = float(x[0])
                rd = float(x[1]) if has_bao else None
                bg = solve_m1_pure_gfe(H0, bt, variant=variant, z_max=z_max, n_steps=n_steps, include_radiation=True)
                return _eval_bg_and_like(bg, r_d=rd)
            rdh = float(x[0]) if has_bao else None
            bg = solve_m1_pure_gfe(100.0, bt, variant=variant, z_max=z_max, n_steps=n_steps, include_radiation=False)
            return _eval_bg_and_like(bg, r_d=rdh)

        return names, starts, bounds, steps, ev_fn

    # ---------------- M2: Lambda-GfE ----------------
    if model in ("M2", "M2_LambdaGfE"):
        bt_init = min(2e-4, 0.2 * bt_hi)

        if has_cmb:
            base_names = ("H0", "Omega_m", "omega_b")
            base_starts = [np.array([68.3, 0.301, 0.0223]), np.array([67.5, 0.312, 0.0223])]
            base_bounds = [(45.0, 95.0), (0.05, 0.75), (0.015, 0.030)]
            base_steps = [1e-2, 1e-4, 1e-5]
        elif has_cc:
            if has_bao:
                base_names = ("H0", "Omega_m", "r_d")
                base_starts = [np.array([68.0, 0.30, 148.0]), np.array([70.0, 0.31, 145.0])]
                base_bounds = [(45.0, 95.0), (0.05, 0.75), (100.0, 200.0)]
                base_steps = [1e-2, 1e-4, 2e-2]
            else:
                base_names = ("H0", "Omega_m")
                base_starts = [np.array([68.0, 0.30])]
                base_bounds = [(45.0, 95.0), (0.05, 0.75)]
                base_steps = [1e-2, 1e-4]
        else:
            if has_bao:
                base_names = ("Omega_m", "rd_h")
                base_starts = [np.array([0.298, 101.5]), np.array([0.31, 100.0])]
                base_bounds = [(0.05, 0.75), (60.0, 150.0)]
                base_steps = [1e-4, 1e-2]
            else:
                base_names = ("Omega_m",)
                base_starts = [np.array([0.31])]
                base_bounds = [(0.05, 0.75)]
                base_steps = [1e-4]

        if fixed_beta_tilde is None:
            names = base_names + ("beta_tilde",)
            starts = [
                np.append(base_starts[0], 0.0),
                np.append(base_starts[0], bt_init),
                np.append(base_starts[-1], 0.5 * bt_init),
            ]
            bounds = base_bounds + [(0.0, bt_hi)]
            steps = np.array(base_steps + [max(1e-12, 1e-3 * bt_hi)], dtype=float)
        else:
            names = base_names
            starts = base_starts
            bounds = base_bounds
            steps = np.array(base_steps, dtype=float)

        def ev_fn(x: np.ndarray):
            bt = float(fixed_beta_tilde) if fixed_beta_tilde is not None else float(x[-1])
            if has_cmb:
                H0, om, wb = float(x[0]), float(x[1]), float(x[2])
                bg = solve_m2_lambda_gfe(H0, om, bt, z_max=z_max, n_steps=n_steps, include_radiation=True)
                return _eval_bg_and_like(bg, omega_b=wb)
            if has_cc:
                H0, om = float(x[0]), float(x[1])
                rd = float(x[2]) if has_bao else None
                bg = solve_m2_lambda_gfe(H0, om, bt, z_max=z_max, n_steps=n_steps, include_radiation=True)
                return _eval_bg_and_like(bg, r_d=rd)
            om = float(x[0])
            rdh = float(x[1]) if has_bao else None
            bg = solve_m2_lambda_gfe(100.0, om, bt, z_max=z_max, n_steps=n_steps, include_radiation=False)
            return _eval_bg_and_like(bg, r_d=rdh)

        return names, starts, bounds, steps, ev_fn

    # ---------------- M3 / M3_GR: GfE + Thawing Scalar ----------------
    if model in ("M3", "M3_GfE_scalar", "M3_GR"):
        is_gr = model == "M3_GR"
        eff_fixed_bt = 0.0 if is_gr else fixed_beta_tilde
        bt_init = min(1e-4, 0.2 * bt_hi)

        if m3_potential == "exponential":
            s_name = "slope"
            s_lo, s_hi, s_step = 0.0, 2.5, 2e-3
            s_inits = (0.3, 1.0)
        else:
            s_name = "m_over_H0"
            s_lo, s_hi, s_step = 0.1, 4.0, 2e-3
            s_inits = (0.5, 1.5)

        if has_cmb:
            base_names = ("H0", "Omega_m", "omega_b", s_name)
            base_starts = [
                np.array([67.5, 0.312, 0.0223, s_inits[0]]),
                np.array([66.0, 0.325, 0.0223, s_inits[1]]),
            ]
            base_bounds = [(45.0, 95.0), (0.05, 0.75), (0.015, 0.030), (s_lo, s_hi)]
            base_steps = [1e-2, 1e-4, 1e-5, s_step]
        elif has_cc:
            if has_bao:
                base_names = ("H0", "Omega_m", "r_d", s_name)
                base_starts = [
                    np.array([68.0, 0.30, 148.0, s_inits[0]]),
                    np.array([67.0, 0.32, 147.0, s_inits[1]]),
                ]
                base_bounds = [(45.0, 95.0), (0.05, 0.75), (100.0, 200.0), (s_lo, s_hi)]
                base_steps = [1e-2, 1e-4, 2e-2, s_step]
            else:
                base_names = ("H0", "Omega_m", s_name)
                base_starts = [np.array([68.0, 0.30, s_inits[0]])]
                base_bounds = [(45.0, 95.0), (0.05, 0.75), (s_lo, s_hi)]
                base_steps = [1e-2, 1e-4, s_step]
        else:
            if has_bao:
                base_names = ("Omega_m", "rd_h", s_name)
                base_starts = [
                    np.array([0.30, 101.0, s_inits[0]]),
                    np.array([0.32, 99.5, s_inits[1]]),
                ]
                base_bounds = [(0.05, 0.75), (60.0, 150.0), (s_lo, s_hi)]
                base_steps = [1e-4, 1e-2, s_step]
            else:
                base_names = ("Omega_m", s_name)
                base_starts = [np.array([0.31, s_inits[0]])]
                base_bounds = [(0.05, 0.75), (s_lo, s_hi)]
                base_steps = [1e-4, s_step]

        if eff_fixed_bt is None:
            names = base_names + ("beta_tilde",)
            starts = [
                np.append(base_starts[0], 0.0),
                np.append(base_starts[1], bt_init),
            ]
            bounds = base_bounds + [(0.0, bt_hi)]
            steps = np.array(base_steps + [max(1e-12, 1e-3 * bt_hi)], dtype=float)
        else:
            names = base_names
            starts = base_starts
            bounds = base_bounds
            steps = np.array(base_steps, dtype=float)

        def ev_fn(x: np.ndarray):
            bt = float(eff_fixed_bt) if eff_fixed_bt is not None else float(x[-1])
            s_idx = len(base_names) - 1
            s_val = float(x[s_idx])
            pot_kw = (
                {"potential": "exponential", "slope": s_val}
                if m3_potential == "exponential"
                else {"potential": "quadratic", "m_over_H0": s_val}
            )
            if has_cmb:
                H0, om, wb = float(x[0]), float(x[1]), float(x[2])
                bg = solve_m3_scalar(
                    H0, om, bt, z_max=z_max, n_steps=n_steps, include_radiation=True, **pot_kw
                )
                return _eval_bg_and_like(bg, omega_b=wb)
            if has_cc:
                H0, om = float(x[0]), float(x[1])
                rd = float(x[2]) if has_bao else None
                bg = solve_m3_scalar(
                    H0, om, bt, z_max=z_max, n_steps=n_steps, include_radiation=True, **pot_kw
                )
                return _eval_bg_and_like(bg, r_d=rd)
            om = float(x[0])
            rdh = float(x[1]) if has_bao else None
            bg = solve_m3_scalar(
                100.0, om, bt, z_max=z_max, n_steps=n_steps, include_radiation=False, **pot_kw
            )
            return _eval_bg_and_like(bg, r_d=rdh)

        return names, starts, bounds, steps, ev_fn

    raise ValueError(
        f"Unknown model {model!r}; expected one of 'B0', 'B1', 'M1', 'M1_a5', 'M2', 'M3_GR', 'M3'."
    )


def _optimize_with_boundary(
    obj: Callable[[np.ndarray], float],
    starts: Sequence[np.ndarray],
    bounds: Sequence[tuple[float, float]],
    *,
    max_nm_iter: int = 350,
    max_lbfgs_iter: int = 200,
) -> tuple[np.ndarray, float, bool]:
    """Multi-start optimizer supporting zero-boundary parameters like ``beta_tilde >= 0``."""
    lows = np.array([b[0] for b in bounds], dtype=float)
    highs = np.array([b[1] for b in bounds], dtype=float)
    n = lows.size

    if n == 0:
        x0 = np.array([], dtype=float)
        val = float(obj(x0))
        return x0, val, bool(np.isfinite(val))

    def safe_obj(x: np.ndarray) -> float:
        if np.any(x < lows) or np.any(x > highs):
            return 1e30
        val = float(obj(x))
        return val if np.isfinite(val) else 1e30

    best_x = np.clip(np.asarray(starts[0], dtype=float), lows, highs)
    best_val = safe_obj(best_x)
    any_ok = False

    for raw_x0 in starts:
        x0 = np.clip(np.asarray(raw_x0, dtype=float), lows, highs)
        res_nm = minimize(
            safe_obj,
            x0,
            method="Nelder-Mead",
            options={"xatol": 5e-4, "fatol": 5e-4, "maxiter": max_nm_iter},
        )
        cand1 = np.clip(res_nm.x, lows, highs)
        res_l = minimize(
            safe_obj,
            cand1,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-11, "gtol": 1e-7, "maxiter": max_lbfgs_iter},
        )
        if res_l.fun <= res_nm.fun:
            cx, cv = np.clip(res_l.x, lows, highs), float(res_l.fun)
            ok = bool(res_l.success or cv < 1e29)
        else:
            cx, cv = cand1, float(res_nm.fun)
            ok = bool(res_nm.success or cv < 1e29)
        if cv < best_val or (cv == best_val and ok and not any_ok):
            best_x, best_val, any_ok = cx.copy(), cv, ok

    return best_x, best_val, any_ok


def fit_model(
    model: str,
    likelihood: JointLikelihood,
    *,
    dataset_label: str = "",
    z_max: float | None = None,
    n_steps: int = 80,
    m3_potential: str = "exponential",
    fixed_beta_tilde: float | None = None,
    beta_upper_override: float | None = None,
    custom_starts: Sequence[np.ndarray] | None = None,
    compute_uncertainties: bool = True,
    max_nm_iter: int = 350,
    max_lbfgs_iter: int = 200,
) -> ModelFitResult:
    """Fit any model in ``{B0, B1, M1, M1_a5, M2, M3_GR, M3}`` to ``likelihood``."""
    regime, default_zmax = _detect_regime(likelihood)
    zmax_use = default_zmax if z_max is None else float(z_max)

    names, starts, bounds, steps, ev_fn = _build_model_evaluator(
        model,
        likelihood,
        regime=regime,
        z_max=zmax_use,
        n_steps=n_steps,
        m3_potential=m3_potential,
        fixed_beta_tilde=fixed_beta_tilde,
        beta_upper_override=beta_upper_override,
    )
    if custom_starts is not None:
        starts = [np.asarray(s, dtype=float) for s in custom_starts]

    def obj(x: np.ndarray) -> float:
        _, ev = ev_fn(x)
        return float(ev["chi2"])

    x_best, c2_best, ok = _optimize_with_boundary(
        obj, starts, bounds, max_nm_iter=max_nm_iter, max_lbfgs_iter=max_lbfgs_iter
    )
    bg_best, ev_best = ev_fn(x_best)
    admissible = bool(ev_best.get("admissible", False)) and np.isfinite(c2_best) and c2_best < 1e29

    params = {name: float(val) for name, val in zip(names, x_best)}
    if fixed_beta_tilde is not None:
        params["beta_tilde"] = float(fixed_beta_tilde)

    uncertainties: dict[str, float] = {}
    if compute_uncertainties and admissible and x_best.size > 0:
        lows = np.array([b[0] for b in bounds], dtype=float)
        highs = np.array([b[1] for b in bounds], dtype=float)
        # Only compute central FD Hessian for parameters strictly inside bounds.
        interior = [
            i
            for i in range(x_best.size)
            if (x_best[i] - steps[i] > lows[i]) and (x_best[i] + steps[i] < highs[i])
        ]
        if interior:
            x_int = x_best[interior]
            st_int = steps[interior]

            def sub_obj(sub_x: np.ndarray) -> float:
                full = x_best.copy()
                full[interior] = sub_x
                return obj(full)

            errs_int = _finite_diff_uncertainties(sub_obj, x_int, st_int)
            for idx, err in zip(interior, errs_int):
                uncertainties[names[idx]] = float(err)
        for name in names:
            uncertainties.setdefault(name, float("nan"))
    else:
        for name in names:
            uncertainties[name] = float("nan")

    k = len(names)
    n = likelihood.n_data
    aic = c2_best + 2.0 * k if admissible else float("inf")
    bic = c2_best + k * float(np.log(max(n, 1))) if admissible else float("inf")

    br = {
        kk: float(vv)
        for kk, vv in ev_best.items()
        if kk not in ("admissible", "reason", "chi2", "loglike")
    }
    return ModelFitResult(
        model=model,
        dataset_label=dataset_label,
        regime=regime,
        z_max=zmax_use,
        params=params,
        uncertainties=uncertainties,
        chi2=float(c2_best) if admissible else float("inf"),
        breakdown=br,
        n_data=n,
        n_params=k,
        aic=float(aic),
        bic=float(bic),
        success=bool(ok and admissible),
        admissible=admissible,
        background=bg_best if admissible else None,
        extra={"reason": "" if admissible else str(ev_best.get("reason", "inadmissible"))},
    )


def _interp_crossing(xs: np.ndarray, dchi2: np.ndarray, threshold: float) -> float:
    """Interpolate the upper crossing where ``dchi2(x)`` exceeds ``threshold``."""
    i_min = int(np.argmin(dchi2))
    for i in range(i_min, xs.size - 1):
        y0, y1 = float(dchi2[i]), float(dchi2[i + 1])
        if y0 <= threshold < y1:
            frac = (threshold - y0) / max(y1 - y0, 1e-30)
            return float(xs[i] + frac * (xs[i + 1] - xs[i]))
    return float(xs[-1])


def profile_beta_tilde(
    model: str,
    likelihood: JointLikelihood,
    beta_grid: Sequence[float],
    *,
    dataset_label: str = "",
    z_max: float | None = None,
    n_steps: int = 80,
    m3_potential: str = "exponential",
    H0_ref: float = 68.0,
) -> ProfileScanResult:
    """Compute 1D profile likelihood ``chi^2_prof(beta_tilde)`` and 68%/95% CL bounds."""
    betas = np.asarray(beta_grid, dtype=float)
    chi2s = np.full(betas.size, np.inf, dtype=float)
    adm = np.zeros(betas.size, dtype=bool)
    min_omu = np.full(betas.size, np.nan, dtype=float)
    max_e00 = np.full(betas.size, np.nan, dtype=float)

    prev_start: np.ndarray | None = None
    best_H0 = H0_ref

    for i, bt in enumerate(betas):
        custom = [prev_start] if prev_start is not None else None
        res = fit_model(
            model,
            likelihood,
            dataset_label=dataset_label,
            z_max=z_max,
            n_steps=n_steps,
            m3_potential=m3_potential,
            fixed_beta_tilde=float(bt),
            custom_starts=custom,
            compute_uncertainties=False,
        )
        if res.admissible and res.background is not None:
            chi2s[i] = res.chi2
            adm[i] = True
            min_omu[i] = res.background.min_one_minus_u
            max_e00[i] = res.background.max_abs_E_00
            free_vals = [v for k, v in res.params.items() if k != "beta_tilde"]
            prev_start = np.array(free_vals, dtype=float)
            if "H0" in res.params:
                best_H0 = res.params["H0"]

    valid_idx = np.nonzero(adm)[0]
    if valid_idx.size == 0:
        return ProfileScanResult(
            model=model,
            dataset_label=dataset_label,
            beta_grid=betas,
            chi2_grid=chi2s,
            admissible_mask=adm,
            min_one_minus_u=min_omu,
            max_abs_E_00=max_e00,
            best_beta_tilde=float("nan"),
            chi2_min=float("inf"),
            chi2_at_zero=float("inf"),
            beta_68_upper=float("nan"),
            beta_95_upper_1sided=float("nan"),
            beta_95_upper_2sided=float("nan"),
            scales_95=beta_tilde_to_scales(0.0, best_H0),
        )

    v_betas = betas[valid_idx]
    v_chi2 = chi2s[valid_idx]
    i_best = int(np.argmin(v_chi2))
    c2_min = float(v_chi2[i_best])
    bt_best = float(v_betas[i_best])
    dchi2 = v_chi2 - c2_min

    b68 = _interp_crossing(v_betas, dchi2, 1.0)
    b95_1 = _interp_crossing(v_betas, dchi2, 2.70554)
    b95_2 = _interp_crossing(v_betas, dchi2, 3.84146)

    c2_zero = float(chi2s[0]) if betas[0] == 0.0 else float(v_chi2[0])
    return ProfileScanResult(
        model=model,
        dataset_label=dataset_label,
        beta_grid=betas,
        chi2_grid=chi2s,
        admissible_mask=adm,
        min_one_minus_u=min_omu,
        max_abs_E_00=max_e00,
        best_beta_tilde=bt_best,
        chi2_min=c2_min,
        chi2_at_zero=c2_zero,
        beta_68_upper=b68,
        beta_95_upper_1sided=b95_1,
        beta_95_upper_2sided=b95_2,
        scales_95=beta_tilde_to_scales(b95_2, best_H0),
    )


def run_ensemble_mcmc(
    log_prob: Callable[[np.ndarray], float],
    p0_walkers: np.ndarray,
    n_steps: int,
    *,
    burn_in: int = 50,
    a: float = 2.0,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Pure-NumPy Goodman-Weare affine-invariant ensemble MCMC sampler.

    Uses the standard red/black split stretch move with proposal
    ``y = x_j + z (x_k - x_j)``, ``g(z) ~ 1/sqrt(z)`` on ``[1/a, a]``, and
    acceptance probability ``min(1, z^(ndim - 1) exp(lp(y) - lp(x_k)))``.
    """
    rng = np.random.default_rng(seed)
    pos = np.asarray(p0_walkers, dtype=float).copy()
    n_walkers, ndim = pos.shape
    if n_walkers < 2 * ndim or n_walkers % 2 != 0:
        raise ValueError(
            f"n_walkers must be even and >= 2*ndim (got n_walkers={n_walkers}, ndim={ndim})"
        )

    lp = np.array([float(log_prob(pos[w])) for w in range(n_walkers)], dtype=float)
    half = n_walkers // 2
    splits = (np.arange(0, half), np.arange(half, n_walkers))

    chain = np.empty((n_steps, n_walkers, ndim), dtype=float)
    lp_chain = np.empty((n_steps, n_walkers), dtype=float)
    accepted = 0
    total_props = 0

    for step in range(n_steps):
        for active, comp in ((splits[0], splits[1]), (splits[1], splits[0])):
            # Draw z from g(z) propto 1/sqrt(z) on [1/a, a]: z = ((a - 1)*u + 1)^2 / a.
            u = rng.random(active.size)
            zz = ((a - 1.0) * u + 1.0) ** 2 / a
            partners = comp[rng.integers(0, comp.size, size=active.size)]

            for idx_local, w in enumerate(active):
                z_val = float(zz[idx_local])
                xj = pos[partners[idx_local]]
                prop = xj + z_val * (pos[w] - xj)
                lp_prop = float(log_prob(prop))
                total_props += 1
                if np.isfinite(lp_prop):
                    log_acc = (ndim - 1) * np.log(z_val) + (lp_prop - lp[w])
                    if log_acc >= 0.0 or np.log(rng.random()) < log_acc:
                        pos[w] = prop
                        lp[w] = lp_prop
                        accepted += 1
        chain[step] = pos
        lp_chain[step] = lp

    flat_samples = chain[burn_in:].reshape(-1, ndim)
    flat_lp = lp_chain[burn_in:].reshape(-1)
    acc_frac = float(accepted / max(total_props, 1))
    return flat_samples, flat_lp, acc_frac


def fit_model_mcmc(
    model: str,
    likelihood: JointLikelihood,
    *,
    dataset_label: str = "",
    z_max: float | None = None,
    n_steps_ode: int = 80,
    n_walkers: int = 16,
    n_mcmc_steps: int = 200,
    burn_in: int = 60,
    m3_potential: str = "exponential",
    beta_upper_override: float | None = None,
    seed: int = 2026,
) -> tuple[ModelFitResult, MCMCResult]:
    """Run MAP optimization followed by Goodman-Weare ensemble MCMC posterior sampling."""
    map_res = fit_model(
        model,
        likelihood,
        dataset_label=dataset_label,
        z_max=z_max,
        n_steps=n_steps_ode,
        m3_potential=m3_potential,
        beta_upper_override=beta_upper_override,
    )
    regime, default_zmax = _detect_regime(likelihood)
    zmax_use = default_zmax if z_max is None else float(z_max)
    names, _, bounds, steps, ev_fn = _build_model_evaluator(
        model,
        likelihood,
        regime=regime,
        z_max=zmax_use,
        n_steps=n_steps_ode,
        m3_potential=m3_potential,
        beta_upper_override=beta_upper_override,
    )
    lows = np.array([b[0] for b in bounds], dtype=float)
    highs = np.array([b[1] for b in bounds], dtype=float)
    ndim = len(names)
    nw = max(n_walkers, 2 * ndim + 2)
    if nw % 2 == 1:
        nw += 1

    def log_prob(x: np.ndarray) -> float:
        if np.any(x < lows) or np.any(x > highs):
            return float("-inf")
        _, ev = ev_fn(x)
        return float(ev["loglike"])

    # Initialize walkers in a tight valid ball around MAP estimate.
    rng = np.random.default_rng(seed)
    center = np.array([map_res.params[k] for k in names], dtype=float)
    spread = np.array(
        [
            0.25 * map_res.uncertainties[k]
            if np.isfinite(map_res.uncertainties.get(k, np.nan)) and map_res.uncertainties[k] > 0
            else max(5.0 * steps[i], 0.02 * (highs[i] - lows[i]))
            for i, k in enumerate(names)
        ],
        dtype=float,
    )
    p0 = np.empty((nw, ndim), dtype=float)
    for w in range(nw):
        for attempt in range(50):
            scale = 0.5 ** (attempt // 10)
            cand = center + scale * spread * rng.normal(size=ndim)
            # Reflect onto box bounds so one-sided beta_tilde >= 0 starts cleanly inside.
            cand = np.where(cand < lows, lows + np.abs(cand - lows), cand)
            cand = np.where(cand > highs, highs - np.abs(cand - highs), cand)
            cand = np.clip(cand, lows, highs)
            if np.isfinite(log_prob(cand)):
                p0[w] = cand
                break
        else:
            p0[w] = center

    samples, lp_vals, acc = run_ensemble_mcmc(
        log_prob, p0, n_mcmc_steps, burn_in=burn_in, seed=seed
    )
    summary: dict[str, dict[str, float]] = {}
    for i, name in enumerate(names):
        col = samples[:, i]
        q16, q50, q68, q84, q95 = np.percentile(col, [16.0, 50.0, 68.0, 84.0, 95.0])
        summary[name] = {
            "mean": float(np.mean(col)),
            "std": float(np.std(col)),
            "q16": float(q16),
            "median": float(q50),
            "q68": float(q68),
            "q84": float(q84),
            "q95": float(q95),
        }

    mcmc_res = MCMCResult(
        model=model,
        dataset_label=dataset_label,
        param_names=names,
        samples=samples,
        log_probs=lp_vals,
        acceptance_fraction=acc,
        summary=summary,
    )
    return map_res, mcmc_res


def compare_models(
    results: Sequence[ModelFitResult],
    *,
    ref_model: str = "B0",
) -> list[dict]:
    """Compute Delta chi^2, Delta AIC, Delta BIC relative to ``ref_model``."""
    ref = next((r for r in results if r.model == ref_model), results[0])
    rows: list[dict] = []
    for r in results:
        rows.append({
            "model": r.model,
            "dataset": r.dataset_label,
            "n_params": r.n_params,
            "n_data": r.n_data,
            "chi2": r.chi2,
            "dchi2": r.chi2 - ref.chi2 if np.isfinite(r.chi2) else float("inf"),
            "aic": r.aic,
            "daic": r.aic - ref.aic if np.isfinite(r.aic) else float("inf"),
            "bic": r.bic,
            "dbic": r.bic - ref.bic if np.isfinite(r.bic) else float("inf"),
            "admissible": r.admissible,
            "params": dict(r.params),
        })
    return rows
