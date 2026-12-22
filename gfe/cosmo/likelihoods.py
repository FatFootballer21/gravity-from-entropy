"""Cosmological chi-squared / log-likelihood evaluators and baseline fitters.

Implements exact Cholesky chi-squared evaluation for BAO, SNe Ia (with exact
analytic marginalization over absolute magnitude M_B), compressed CMB distance
priors, and Cosmic Chronometers H(z), plus a joint likelihood composer and
multi-start optimizers for flat LCDM and CPL (w0-wa) baseline models.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

from .datasets import BAODataset, CCDataset, CMBDataset, SNDataset
from .distances import (
    N_EFF_DEFAULT,
    SUM_MNU_DEFAULT,
    T_CMB_DEFAULT,
    _massive_neutrino_omega_h2,
    cmb_distance_priors,
    comoving_distance,
    distance_modulus,
    flat_cpl_H,
    flat_lcdm_H,
    hubble_distance,
    sound_horizon_drag,
)


def _quad_form_chol(chol: np.ndarray, residual: np.ndarray) -> float:
    """Compute r^T C^{-1} r = ||L^{-1} r||_2^2 given lower Cholesky factor L."""
    y = solve_triangular(chol, residual, lower=True, check_finite=False)
    return float(np.dot(y, y))


def predict_bao(
    dataset: BAODataset,
    H_of_z: Callable[[np.ndarray], np.ndarray],
    r_d: float,
) -> np.ndarray:
    """Predict BAO observables (DM/rd, DH/rd, DV/rd) matching ``dataset.quantities``."""
    if r_d <= 0.0 or not np.isfinite(r_d):
        raise ValueError(f"Sound horizon r_d must be positive and finite, got {r_d}.")
    dm = np.asarray(comoving_distance(dataset.z, H_of_z), dtype=float)
    dh = np.asarray(hubble_distance(dataset.z, H_of_z), dtype=float)
    pred = np.empty(dataset.n_points, dtype=float)
    for i, qty in enumerate(dataset.quantities):
        if qty == "DM_over_rs":
            pred[i] = dm[i] / r_d
        elif qty == "DH_over_rs":
            pred[i] = dh[i] / r_d
        elif qty == "DV_over_rs":
            pred[i] = np.cbrt(dataset.z[i] * dm[i] * dm[i] * dh[i]) / r_d
        else:
            raise ValueError(f"Unsupported BAO quantity {qty!r}")
    return pred


def chi2_bao(
    dataset: BAODataset,
    H_of_z: Callable[[np.ndarray], np.ndarray],
    r_d: float,
) -> float:
    """Evaluate BAO chi^2 = (d - t)^T C^{-1} (d - t)."""
    pred = predict_bao(dataset, H_of_z, r_d)
    return _quad_form_chol(dataset.chol, dataset.values - pred)


def chi2_sn(
    dataset: SNDataset,
    H_of_z: Callable[[np.ndarray], np.ndarray],
    *,
    marginalize_M: bool = True,
    M_B: float | None = None,
    return_best_M: bool = False,
) -> float | tuple[float, float]:
    """Evaluate Type Ia Supernova chi^2 with optional analytic M_B marginalization.

    Let Delta = mu_obs - mu_theory(z_hd, z_hel) and L L^T = C.  Setting
    v = L^{-1} Delta and u = L^{-1} 1:
    - For fixed offset ``M_B``:
        chi^2(M_B) = ||v - M_B u||_2^2.
    - Analytically marginalized / profiled over M_B (flat improper prior;
      equivalent up to the data-only constant +ln(1^T C^{-1} 1)):
        M_hat = (u . v) / (u . u),
        chi^2_marg = ||v||_2^2 - (u . v)^2 / (u . u).
    """
    mu_th = np.asarray(distance_modulus(dataset.z_hd, H_of_z, z_hel=dataset.z_hel), dtype=float)
    delta = dataset.mu_obs - mu_th
    if not marginalize_M:
        if M_B is None:
            raise ValueError("M_B must be provided when marginalize_M=False.")
        c2 = _quad_form_chol(dataset.chol, delta - M_B)
        return (c2, float(M_B)) if return_best_M else c2

    # Shift out the mean offset before triangular solve to prevent catastrophic
    # cancellation when |M_B| ~ 19 (e.g., Pantheon+ m_b_corr vs mu_theory).
    d0 = float(np.mean(delta))
    v = solve_triangular(dataset.chol, delta - d0, lower=True, check_finite=False)
    uu = dataset.ones_cinv_ones
    dm = float(np.dot(dataset.l_inv_ones, v)) / uu
    m_hat = d0 + dm
    resid = v - dm * dataset.l_inv_ones
    c2 = float(np.dot(resid, resid))
    return (c2, m_hat) if return_best_M else c2


def chi2_cmb(
    dataset: CMBDataset,
    H_of_z: Callable[[np.ndarray], np.ndarray],
    H0: float,
    Omega_m: float,
    omega_b: float,
    *,
    sum_mnu: float = SUM_MNU_DEFAULT,
    T_cmb: float = T_CMB_DEFAULT,
    N_eff: float = N_EFF_DEFAULT,
) -> float:
    """Evaluate compressed CMB distance-prior chi^2."""
    priors = cmb_distance_priors(
        H_of_z,
        H0,
        Omega_m,
        omega_b,
        T_cmb=T_cmb,
        z_star_method=dataset.z_star_method,
        rb_convention=dataset.rb_convention,
    )
    h = H0 / 100.0
    if dataset.observables == ("theta_star", "omega_b", "omega_bc"):
        _, w_nu0 = _massive_neutrino_omega_h2(
            np.asarray([1.0]), sum_mnu=sum_mnu, T_cmb=T_cmb, N_eff=N_eff
        )
        omega_bc = Omega_m * h * h - w_nu0
        pred = np.array([priors.r_s_star / priors.D_M_star, omega_b, omega_bc], dtype=float)
    elif dataset.observables == ("R", "l_A", "omega_b"):
        pred = np.array([priors.R, priors.l_A, omega_b], dtype=float)
    else:
        raise ValueError(f"Unsupported CMB observable tuple: {dataset.observables}")

    return _quad_form_chol(dataset.chol, dataset.mean - pred)


def chi2_cc(
    dataset: CCDataset,
    H_of_z: Callable[[np.ndarray], np.ndarray],
) -> float:
    """Evaluate Cosmic Chronometers H(z) chi^2."""
    H_pred = np.asarray(H_of_z(dataset.z), dtype=float)
    if np.any(H_pred <= 0.0) or not np.all(np.isfinite(H_pred)):
        raise ValueError("H_of_z returned non-positive or non-finite values in chi2_cc.")
    return _quad_form_chol(dataset.chol, dataset.Hz - H_pred)


@dataclass
class JointLikelihood:
    """Composable multi-probe background cosmological likelihood."""

    bao: list[BAODataset] = field(default_factory=list)
    sn: list[SNDataset] = field(default_factory=list)
    cmb: CMBDataset | None = None
    cc: CCDataset | None = None
    sum_mnu: float = SUM_MNU_DEFAULT
    T_cmb: float = T_CMB_DEFAULT
    N_eff: float = N_EFF_DEFAULT

    @property
    def n_data(self) -> int:
        total = sum(d.n_points for d in self.bao) + sum(d.n_points for d in self.sn)
        if self.cmb is not None:
            total += self.cmb.n_points
        if self.cc is not None:
            total += self.cc.n_points
        return total

    def breakdown(
        self,
        H_of_z: Callable[[np.ndarray], np.ndarray],
        *,
        H0: float | None = None,
        Omega_m: float | None = None,
        omega_b: float | None = None,
        r_d: float | None = None,
    ) -> dict[str, float]:
        """Evaluate per-dataset chi^2 breakdown and ``'total'``."""
        out: dict[str, float] = {}
        total = 0.0

        if self.bao:
            if r_d is None:
                if H0 is None or Omega_m is None or omega_b is None:
                    raise ValueError(
                        "Provide either explicit r_d or (H0, Omega_m, omega_b) for BAO."
                    )
                r_d_val = sound_horizon_drag(
                    H_of_z, H0, Omega_m, omega_b, T_cmb=self.T_cmb
                )
            else:
                r_d_val = float(r_d)
            for ds in self.bao:
                c2 = chi2_bao(ds, H_of_z, r_d_val)
                out[ds.name] = c2
                total += c2

        for ds in self.sn:
            c2 = float(chi2_sn(ds, H_of_z, marginalize_M=True))
            out[ds.name] = c2
            total += c2

        if self.cmb is not None:
            if H0 is None or Omega_m is None or omega_b is None:
                raise ValueError("CMB likelihood requires (H0, Omega_m, omega_b).")
            c2 = chi2_cmb(
                self.cmb,
                H_of_z,
                H0,
                Omega_m,
                omega_b,
                sum_mnu=self.sum_mnu,
                T_cmb=self.T_cmb,
                N_eff=self.N_eff,
            )
            out[self.cmb.name] = c2
            total += c2

        if self.cc is not None:
            c2 = chi2_cc(self.cc, H_of_z)
            out[self.cc.name] = c2
            total += c2

        out["total"] = total
        return out

    def chi2(
        self,
        H_of_z: Callable[[np.ndarray], np.ndarray],
        *,
        H0: float | None = None,
        Omega_m: float | None = None,
        omega_b: float | None = None,
        r_d: float | None = None,
    ) -> float:
        """Evaluate total chi^2 across all configured datasets."""
        return self.breakdown(
            H_of_z, H0=H0, Omega_m=Omega_m, omega_b=omega_b, r_d=r_d
        )["total"]

    def loglike(
        self,
        H_of_z: Callable[[np.ndarray], np.ndarray],
        *,
        H0: float | None = None,
        Omega_m: float | None = None,
        omega_b: float | None = None,
        r_d: float | None = None,
    ) -> float:
        """Evaluate Gaussian log-likelihood -0.5 * chi^2 (up to data-only constants)."""
        return -0.5 * self.chi2(
            H_of_z, H0=H0, Omega_m=Omega_m, omega_b=omega_b, r_d=r_d
        )

    def evaluate_background(
        self,
        bg,
        *,
        omega_b: float | None = None,
        r_d: float | None = None,
    ) -> dict[str, float | bool | str]:
        """Evaluate chi^2 and loglike on a ``CosmoBackground`` with domain rejection.

        If ``bg.admissible`` is ``False`` (e.g. ``1 - u_k(z) <= 0``), returns a
        clean rejection sentinel ``chi2 = +inf``, ``loglike = -inf`` with zero
        NaNs or silent clipping.
        """
        if not bg.admissible or bg.H_of_z is None:
            return {
                "admissible": False,
                "reason": bg.reason,
                "chi2": float("inf"),
                "loglike": float("-inf"),
            }
        try:
            br = self.breakdown(
                bg.H_of_z,
                H0=bg.H0,
                Omega_m=bg.Omega_m,
                omega_b=omega_b,
                r_d=r_d,
            )
        except ValueError as exc:
            return {
                "admissible": False,
                "reason": str(exc),
                "chi2": float("inf"),
                "loglike": float("-inf"),
            }
        c2 = float(br["total"])
        return {
            "admissible": True,
            "reason": "",
            "chi2": c2,
            "loglike": -0.5 * c2,
            **br,
        }


@dataclass(frozen=True)
class BaselineFitResult:
    """Maximum-likelihood fit summary for a baseline cosmological model."""

    model: str
    params: dict[str, float]
    uncertainties: dict[str, float]
    chi2: float
    breakdown: dict[str, float]
    n_data: int
    n_params: int
    aic: float
    bic: float
    success: bool


def _finite_diff_uncertainties(
    obj: Callable[[np.ndarray], float],
    x_best: np.ndarray,
    steps: np.ndarray,
) -> np.ndarray:
    """Estimate 1-sigma parameter errors from central finite-difference Hessian of 0.5 * chi^2."""
    n = x_best.size
    H = np.zeros((n, n), dtype=float)
    f0 = obj(x_best)
    for i in range(n):
        ei = np.zeros(n, dtype=float)
        ei[i] = steps[i]
        fp = obj(x_best + ei)
        fm = obj(x_best - ei)
        H[i, i] = (fp - 2.0 * f0 + fm) / (steps[i] ** 2)
        for j in range(i + 1, n):
            ej = np.zeros(n, dtype=float)
            ej[j] = steps[j]
            fpp = obj(x_best + ei + ej)
            fpm = obj(x_best + ei - ej)
            fmp = obj(x_best - ei + ej)
            fmm = obj(x_best - ei - ej)
            val = (fpp - fpm - fmp + fmm) / (4.0 * steps[i] * steps[j])
            H[i, j] = val
            H[j, i] = val
    # Fisher matrix for logL = -0.5 * chi^2 is 0.5 * Hessian(chi^2).
    fisher = 0.5 * H
    try:
        cov = np.linalg.inv(fisher)
        diag = np.diag(cov)
        return np.where(diag > 0.0, np.sqrt(np.maximum(diag, 0.0)), np.nan)
    except np.linalg.LinAlgError:
        return np.full(n, np.nan, dtype=float)


def _optimize_multistart(
    obj: Callable[[np.ndarray], float],
    starts: Sequence[np.ndarray],
    bounds: Sequence[tuple[float, float]],
) -> tuple[np.ndarray, float, bool]:
    """Run multi-start Nelder-Mead + L-BFGS-B optimization within box bounds."""
    lows = np.array([b[0] for b in bounds], dtype=float)
    highs = np.array([b[1] for b in bounds], dtype=float)

    def bounded_obj(x: np.ndarray) -> float:
        if np.any(x <= lows) or np.any(x >= highs):
            return 1e30
        val = obj(x)
        return float(val) if np.isfinite(val) else 1e30

    best_x = np.asarray(starts[0], dtype=float)
    best_val = bounded_obj(best_x)
    any_success = False

    for x0 in starts:
        res_nm = minimize(
            bounded_obj,
            np.asarray(x0, dtype=float),
            method="Nelder-Mead",
            options={"xatol": 5e-4, "fatol": 5e-4, "maxiter": 600},
        )
        res = minimize(
            bounded_obj,
            np.clip(res_nm.x, lows + 1e-6, highs - 1e-6),
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-8},
        )
        cand_x, cand_val = (res.x, float(res.fun)) if res.fun <= res_nm.fun else (res_nm.x, float(res_nm.fun))
        if cand_val < best_val:
            best_x = cand_x.copy()
            best_val = cand_val
            any_success = bool(res.success or res_nm.success)

    return best_x, best_val, any_success


def fit_lcdm(
    likelihood: JointLikelihood,
    *,
    bao_only_rdh: bool = False,
) -> BaselineFitResult:
    """Fit flat LCDM to a ``JointLikelihood``.

    If ``bao_only_rdh=True`` (for BAO-only or BAO+SN fits without CMB/CC),
    fits the exact degenerate combination ``(Omega_m, rd_h)`` where
    ``rd_h = r_d * H0 / 100`` in Mpc (with H0 fixed to 100 km/s/Mpc internally).
    Otherwise fits ``(H0, Omega_m, omega_b)`` with physical ``r_d`` and CMB.
    """
    if bao_only_rdh:
        if likelihood.cmb is not None or likelihood.cc is not None:
            raise ValueError("bao_only_rdh=True cannot be used with CMB or CC datasets.")

        def _make_H(om: float) -> Callable[[np.ndarray], np.ndarray]:
            return lambda z: flat_lcdm_H(
                z, 100.0, om, include_radiation=False
            )

        def obj(x: np.ndarray) -> float:
            om, rd_h = float(x[0]), float(x[1])
            try:
                return likelihood.chi2(_make_H(om), r_d=rd_h)
            except ValueError:
                return 1e30

        starts = [np.array([0.30, 101.5]), np.array([0.32, 99.5])]
        bounds = [(0.05, 0.80), (60.0, 150.0)]
        x_best, c2_best, ok = _optimize_multistart(obj, starts, bounds)
        errs = _finite_diff_uncertainties(obj, x_best, np.array([1e-4, 1e-2]))
        om_b, rdh_b = float(x_best[0]), float(x_best[1])
        br = likelihood.breakdown(_make_H(om_b), r_d=rdh_b)
        k = 2
        n = likelihood.n_data
        return BaselineFitResult(
            model="flat_LCDM_rdh",
            params={"Omega_m": om_b, "rd_h": rdh_b},
            uncertainties={"Omega_m": float(errs[0]), "rd_h": float(errs[1])},
            chi2=c2_best,
            breakdown=br,
            n_data=n,
            n_params=k,
            aic=c2_best + 2.0 * k,
            bic=c2_best + k * float(np.log(max(n, 1))),
            success=ok,
        )

    def _eval_breakdown(x: np.ndarray) -> dict[str, float]:
        H0, om, wb = float(x[0]), float(x[1]), float(x[2])
        H_fn = lambda z: flat_lcdm_H(
            z,
            H0,
            om,
            T_cmb=likelihood.T_cmb,
            N_eff=likelihood.N_eff,
            sum_mnu=likelihood.sum_mnu,
            include_radiation=True,
        )
        return likelihood.breakdown(H_fn, H0=H0, Omega_m=om, omega_b=wb)

    def obj(x: np.ndarray) -> float:
        try:
            return _eval_breakdown(x)["total"]
        except ValueError:
            return 1e30

    starts = [
        np.array([68.0, 0.305, 0.0223]),
        np.array([67.4, 0.315, 0.0224]),
    ]
    bounds = [(40.0, 100.0), (0.05, 0.80), (0.015, 0.030)]
    x_best, c2_best, ok = _optimize_multistart(obj, starts, bounds)
    errs = _finite_diff_uncertainties(obj, x_best, np.array([1e-2, 1e-4, 1e-5]))
    br = _eval_breakdown(x_best)
    k = 3
    n = likelihood.n_data
    return BaselineFitResult(
        model="flat_LCDM",
        params={"H0": float(x_best[0]), "Omega_m": float(x_best[1]), "omega_b": float(x_best[2])},
        uncertainties={"H0": float(errs[0]), "Omega_m": float(errs[1]), "omega_b": float(errs[2])},
        chi2=c2_best,
        breakdown=br,
        n_data=n,
        n_params=k,
        aic=c2_best + 2.0 * k,
        bic=c2_best + k * float(np.log(max(n, 1))),
        success=ok,
    )


def fit_cpl(
    likelihood: JointLikelihood,
    *,
    bao_only_rdh: bool = False,
) -> BaselineFitResult:
    """Fit flat CPL (w0-wa) CDM to a ``JointLikelihood``."""
    if bao_only_rdh:
        if likelihood.cmb is not None or likelihood.cc is not None:
            raise ValueError("bao_only_rdh=True cannot be used with CMB or CC datasets.")

        def _make_H(om: float, w0: float, wa: float) -> Callable[[np.ndarray], np.ndarray]:
            return lambda z: flat_cpl_H(
                z, 100.0, om, w0, wa, include_radiation=False
            )

        def obj(x: np.ndarray) -> float:
            om, rdh, w0, wa = float(x[0]), float(x[1]), float(x[2]), float(x[3])
            if w0 + wa >= 0.0:
                return 1e30
            try:
                return likelihood.chi2(_make_H(om, w0, wa), r_d=rdh)
            except ValueError:
                return 1e30

        starts = [
            np.array([0.31, 101.0, -0.8, -0.6]),
            np.array([0.35, 97.0, -0.5, -1.5]),
        ]
        bounds = [(0.05, 0.80), (60.0, 150.0), (-3.0, 1.0), (-4.0, 2.0)]
        x_best, c2_best, ok = _optimize_multistart(obj, starts, bounds)
        errs = _finite_diff_uncertainties(obj, x_best, np.array([1e-4, 1e-2, 1e-3, 1e-3]))
        om_b, rdh_b, w0_b, wa_b = [float(v) for v in x_best]
        br = likelihood.breakdown(_make_H(om_b, w0_b, wa_b), r_d=rdh_b)
        k = 4
        n = likelihood.n_data
        return BaselineFitResult(
            model="flat_w0waCDM_rdh",
            params={"Omega_m": om_b, "rd_h": rdh_b, "w0": w0_b, "wa": wa_b},
            uncertainties={
                "Omega_m": float(errs[0]),
                "rd_h": float(errs[1]),
                "w0": float(errs[2]),
                "wa": float(errs[3]),
            },
            chi2=c2_best,
            breakdown=br,
            n_data=n,
            n_params=k,
            aic=c2_best + 2.0 * k,
            bic=c2_best + k * float(np.log(max(n, 1))),
            success=ok,
        )

    def _eval_breakdown(x: np.ndarray) -> dict[str, float]:
        H0, om, wb, w0, wa = [float(v) for v in x]
        H_fn = lambda z: flat_cpl_H(
            z,
            H0,
            om,
            w0,
            wa,
            T_cmb=likelihood.T_cmb,
            N_eff=likelihood.N_eff,
            sum_mnu=likelihood.sum_mnu,
            include_radiation=True,
        )
        return likelihood.breakdown(H_fn, H0=H0, Omega_m=om, omega_b=wb)

    def obj(x: np.ndarray) -> float:
        if x[3] + x[4] >= 0.0:
            return 1e30
        try:
            return _eval_breakdown(x)["total"]
        except ValueError:
            return 1e30

    starts = [
        np.array([67.5, 0.315, 0.0223, -0.80, -0.70]),
        np.array([64.0, 0.350, 0.0223, -0.45, -1.70]),
        np.array([68.0, 0.305, 0.0223, -1.00, 0.00]),
    ]
    bounds = [(40.0, 100.0), (0.05, 0.80), (0.015, 0.030), (-3.0, 1.0), (-4.0, 2.0)]
    x_best, c2_best, ok = _optimize_multistart(obj, starts, bounds)
    errs = _finite_diff_uncertainties(obj, x_best, np.array([1e-2, 1e-4, 1e-5, 1e-3, 2e-3]))
    br = _eval_breakdown(x_best)
    k = 5
    n = likelihood.n_data
    return BaselineFitResult(
        model="flat_w0waCDM",
        params={
            "H0": float(x_best[0]),
            "Omega_m": float(x_best[1]),
            "omega_b": float(x_best[2]),
            "w0": float(x_best[3]),
            "wa": float(x_best[4]),
        },
        uncertainties={
            "H0": float(errs[0]),
            "Omega_m": float(errs[1]),
            "omega_b": float(errs[2]),
            "w0": float(errs[3]),
            "wa": float(errs[4]),
        },
        chi2=c2_best,
        breakdown=br,
        n_data=n,
        n_params=k,
        aic=c2_best + 2.0 * k,
        bic=c2_best + k * float(np.log(max(n, 1))),
        success=ok,
    )
