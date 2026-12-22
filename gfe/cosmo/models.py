"""Phase 4.2: Cosmological background solvers for the GfE model ladder.

Implements a unified flat-FRW background interface (:class:`CosmoBackground`)
for the five models compared against DESI DR2, SNe Ia, CMB, and Cosmic
Chronometers:

- **B0 (`solve_b0_lcdm`)**: Flat LCDM baseline.
- **B1 (`solve_b1_cpl`)**: Flat CPL (w0-wa) CDM baseline.
- **M1 (`solve_m1_pure_gfe`)**: Pure GfE + matter & radiation (Omega_Lambda = 0),
  supporting both the full Eq. (66)-(68) order-reduced `(00)+(ij)` system and
  the [A5] value-level mean-field modified Friedmann equation.
- **M2 (`solve_m2_lambda_gfe`)**: Lambda-GfE ([A6], arXiv:2610.34496) —
  constant Weyl-stationarity cosmological constant Lambda + dynamical GfE
  corrections with dimensionless coupling ``beta_tilde = beta * H0^2 >= 0``.
- **M3 (`solve_m3_scalar`)**: GfE + dynamical canonical scalar dark energy
  (thawing exponential ``V = V0 exp(-lambda phi / M_Pl)`` or quadratic
  ``V = (1/2) m^2 phi^2``) coupled to dust + radiation, extending Phase 3.1.

Mathematical core
-----------------
On flat FRW ``ds^2 = -dt^2 + a(t)^2 dx^2`` in dimensionless Hubble units
``tau = H0 t``, ``E = H / H0``, ``beta_tilde = beta H0^2``, the full 4D
tensorial Eq. (66)-(68) GfE equations collapse *identically* (verified to
``< 1e-14`` against ``gfe.frw_dynamics.frw_field_equations``) to five scalar
modes ``G_k = 1 / (1 - u_k)`` with degeneracies ``z_k = (1, 1, 3, 3, 3)``:

    LHS_00 / H0^2       =  3 S E^2 + 3 E Q' - Lambda_G_tilde
    LHS_ii / (a^2 H0^2) = -3 S E^2 - 2 S E' - 2 E S' - Q'' + Lambda_G_tilde

where ``S = G_0 + G_1 + 2 G_3 - G_4``, ``Q = G_0 + (1/2)(G_1 + G_2) + G_3``,
and ``Lambda_G_tilde = (1 / (2 beta_tilde)) sum_k z_k (G_k - 1 - ln G_k)``.
Primes denote derivatives with respect to dimensionless cosmic time ``tau``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp as _exp, isfinite as _isfinite, log1p as _log1p
from typing import Callable

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from ..forms import kl_divergence_terms
from ..frw_dynamics import A_CLOSED, B_CLOSED, DEGENERACY
from .distances import (
    N_EFF_DEFAULT,
    SUM_MNU_DEFAULT,
    T_CMB_DEFAULT,
    _FD_NORM,
    _K_B_EV_PER_K,
    _NEUTRINO_REL_FACTOR,
    _laggauss_cached,
    flat_cpl_H,
    flat_lcdm_H,
    omega_gamma_h2,
)

__all__ = [
    "CosmoBackground",
    "eval_frw_gfe_5mode",
    "solve_b0_lcdm",
    "solve_b1_cpl",
    "solve_m1_pure_gfe",
    "solve_m2_lambda_gfe",
    "solve_m3_scalar",
]


@dataclass(frozen=True)
class CosmoBackground:
    """Unified flat-FRW background history and GfE diagnostic bundle."""

    model: str
    admissible: bool
    reason: str
    H0: float
    Omega_m: float
    Omega_r: float
    Omega_Lambda: float
    beta_tilde: float
    z_max: float
    z_grid: np.ndarray
    E_grid: np.ndarray
    E_dot_grid: np.ndarray
    H_of_z: Callable[[np.ndarray], np.ndarray] | None
    w_eff: np.ndarray
    w_de: np.ndarray
    lambda_G: np.ndarray
    w_lambda: np.ndarray
    u_grid: np.ndarray
    min_one_minus_u: float
    E_00: np.ndarray
    E_ii: np.ndarray
    max_abs_E_00: float
    max_abs_E_ii: float
    extra: dict


def _inadmissible_result(
    model: str,
    reason: str,
    H0: float,
    Omega_m: float,
    Omega_r: float,
    Omega_Lambda: float,
    beta_tilde: float,
    z_max: float,
    min_one_minus_u: float = -1.0,
    extra: dict | None = None,
) -> CosmoBackground:
    empty = np.array([], dtype=float)
    return CosmoBackground(
        model=model,
        admissible=False,
        reason=reason,
        H0=float(H0),
        Omega_m=float(Omega_m),
        Omega_r=float(Omega_r),
        Omega_Lambda=float(Omega_Lambda),
        beta_tilde=float(beta_tilde),
        z_max=float(z_max),
        z_grid=empty,
        E_grid=empty,
        E_dot_grid=empty,
        H_of_z=None,
        w_eff=empty,
        w_de=empty,
        lambda_G=empty,
        w_lambda=empty,
        u_grid=np.empty((0, 5), dtype=float),
        min_one_minus_u=float(min_one_minus_u),
        E_00=empty,
        E_ii=empty,
        max_abs_E_00=float("inf"),
        max_abs_E_ii=float("inf"),
        extra=extra or {},
    )


# ---------------------------------------------------------------------------
# Background fluid densities, pressures, and exact derivatives (incl. m_nu)
# ---------------------------------------------------------------------------


def _fd_energy_pressure_derivs(y: float) -> tuple[float, float, float, float]:
    """Return (f, g, y*g', y^2*g'') for one Fermi-Dirac massive neutrino species.

    f(y) = (120 / (7 pi^4)) int_0^inf q^2 sqrt(q^2 + y^2) / (e^q + 1) dq
    g(y) = (120 / (7 pi^4)) int_0^inf q^4 / sqrt(q^2 + y^2) / (e^q + 1) dq

    With rho_nu(a) ~ a^-4 f(y0 a) and p_nu(a) ~ (1/3) a^-4 g(y0 a), exact
    covariant conservation holds: d(rho_nu)/d(ln a) + 3(rho_nu + p_nu) = 0.
    """
    q, w = _laggauss_cached(32)
    base_w = w * (q * q) / (1.0 + np.exp(-q))
    e = np.hypot(q, y)
    q2 = q * q
    y2 = y * y
    f = float(_FD_NORM * np.dot(e, base_w))
    g = float(_FD_NORM * np.dot(q2 / e, base_w))
    ygp = float(-_FD_NORM * np.dot(q2 * y2 / (e**3), base_w))
    # d/dy ( -q^2 y / e^3 ) * y^2 = y^2 * q^2 * (3 y^2 - e^2) / e^5 = q^2 y^2 (2 y^2 - q^2) / e^5
    # Wait: y^2 g''(y) where g'(y) = -int q^2 y / e^3 -> g''(y) = int q^2 (3 y^2 / e^5 - 1/e^3) = int q^2 (2 y^2 - q^2) / e^5
    y2gpp = float(_FD_NORM * np.dot(q2 * y2 * (2.0 * y2 - q2) / (e**5), base_w))
    return f, g, ygp, y2gpp


@dataclass(frozen=True)
class _FluidContext:
    """Precomputed parameters for dust + radiation (+ optional massive neutrino)."""

    H0: float
    Omega_m: float
    Omega_cb: float
    Omega_massless: float
    Omega_nu_rel_1: float
    Omega_nu_0: float
    Omega_r_today: float
    y0: float
    n_massive: int
    include_radiation: bool

    @classmethod
    def build(
        cls,
        H0: float,
        Omega_m: float,
        *,
        T_cmb: float = T_CMB_DEFAULT,
        N_eff: float = N_EFF_DEFAULT,
        sum_mnu: float = SUM_MNU_DEFAULT,
        include_radiation: bool = True,
    ) -> "_FluidContext":
        if not include_radiation:
            return cls(
                H0=float(H0),
                Omega_m=float(Omega_m),
                Omega_cb=float(Omega_m),
                Omega_massless=0.0,
                Omega_nu_rel_1=0.0,
                Omega_nu_0=0.0,
                Omega_r_today=0.0,
                y0=0.0,
                n_massive=0,
                include_radiation=False,
            )
        h2 = (H0 / 100.0) ** 2
        w_gamma = omega_gamma_h2(T_cmb)
        if sum_mnu <= 0.0:
            w_r_tot = w_gamma * (1.0 + _NEUTRINO_REL_FACTOR * N_eff)
            om_r = w_r_tot / h2
            return cls(
                H0=float(H0),
                Omega_m=float(Omega_m),
                Omega_cb=float(Omega_m),
                Omega_massless=float(om_r),
                Omega_nu_rel_1=0.0,
                Omega_nu_0=0.0,
                Omega_r_today=float(om_r),
                y0=0.0,
                n_massive=0,
                include_radiation=True,
            )

        n_massive = 1
        g_nu = N_eff / 3.0
        T_nu0 = (4.0 / 11.0) ** (1.0 / 3.0) * (g_nu**0.25) * T_cmb
        y0 = (sum_mnu / n_massive) / (_K_B_EV_PER_K * T_nu0)
        w_nu_rel_1 = w_gamma * _NEUTRINO_REL_FACTOR * g_nu
        w_massless = w_gamma + w_nu_rel_1 * (3.0 - n_massive)
        f0, _, _, _ = _fd_energy_pressure_derivs(y0)
        om_nu0 = n_massive * w_nu_rel_1 * f0 / h2
        om_cb = Omega_m - om_nu0
        om_massless = w_massless / h2
        return cls(
            H0=float(H0),
            Omega_m=float(Omega_m),
            Omega_cb=float(om_cb),
            Omega_massless=float(om_massless),
            Omega_nu_rel_1=float(w_nu_rel_1 / h2),
            Omega_nu_0=float(om_nu0),
            Omega_r_today=float(om_massless),
            y0=float(y0),
            n_massive=n_massive,
            include_radiation=True,
        )

    def eval_at_N(self, N: float) -> tuple[float, float, float, float]:
        """Return (Omega_mr, Pi_mr, dPi_dN, d2Pi_dN2) for matter + radiation at N = ln a."""
        a = float(np.exp(N))
        a3 = a * a * a
        a4 = a3 * a
        om_cb = self.Omega_cb / a3
        if not self.include_radiation:
            return om_cb, 0.0, 0.0, 0.0

        om_ml = self.Omega_massless / a4
        pi_ml = om_ml / 3.0
        dpi_ml = -4.0 * pi_ml
        d2pi_ml = 16.0 * pi_ml

        if self.n_massive == 0:
            return om_cb + om_ml, pi_ml, dpi_ml, d2pi_ml

        y = self.y0 * a
        f, g, ygp, y2gpp = _fd_energy_pressure_derivs(y)
        pref = self.n_massive * self.Omega_nu_rel_1 / a4
        om_nu = pref * f
        pi_nu = pref * g / 3.0
        # d/dN [a^-4 g(y)] = a^-4 (-4 g + y g')
        dpi_nu = pref * (-4.0 * g + ygp) / 3.0
        # d^2/dN^2 [a^-4 g(y)] = a^-4 (16 g - 7 y g' + y^2 g'')
        d2pi_nu = pref * (16.0 * g - 7.0 * ygp + y2gpp) / 3.0
        return om_cb + om_ml + om_nu, pi_ml + pi_nu, dpi_ml + dpi_nu, d2pi_ml + d2pi_nu


# ---------------------------------------------------------------------------
# Exact 5-mode flat-FRW Eq. (66)-(68) engine (verified to < 1e-14 vs 4D jets)
# ---------------------------------------------------------------------------


def eval_frw_gfe_5mode(
    E: float,
    E1: float,
    E2: float,
    E3: float,
    beta_tilde: float,
    *,
    Omega_bg: float = 0.0,
    Pi_bg: float = 0.0,
    phi: float = 0.0,
    phi_dot: float = 0.0,
    phi_ddot: float = 0.0,
    phi_dddot: float = 0.0,
    v_val: float = 0.0,
    v_p: float = 0.0,
    v_pp: float = 0.0,
    v_ppp: float = 0.0,
    has_scalar: bool = False,
) -> dict:
    """Evaluate exact dimensionless Eq. (66)-(68) residuals on flat FRW.

    In units where ``H0 = 1`` and ``8 pi G_N / 3 = 1`` (so ``kappa = 9``,
    ``alpha = 18 beta_tilde``, reduced Planck scalar ``varphi = phi / M_Pl``,
    potential ``v(varphi) = V / (3 M_Pl^2 H0^2)``):

    - ``E_00 = LHS_00 - 9 (Omega_bg + Omega_phi_dressed)``
    - ``E_ii = LHS_ii - 9 (Pi_bg + Pi_phi_dressed)``
    - ``eom_phi = -(G_1' phi_dot + G_1 phi_ddot + 3 E G_1 phi_dot) - 3 G_0 v'(phi)``

    Reduces identically to exact GR when ``beta_tilde == 0``.
    Raises ``ValueError`` if any mode violates ``1 - u_k > 0``.
    """
    if beta_tilde < 0.0:
        raise ValueError(f"beta_tilde must be non-negative, got {beta_tilde}")

    if beta_tilde == 0.0:
        if has_scalar:
            om_phi = (phi_dot * phi_dot) / 6.0 + v_val
            pi_phi = (phi_dot * phi_dot) / 6.0 - v_val
            eom_phi = -(phi_ddot + 3.0 * E * phi_dot) - 3.0 * v_p
        else:
            om_phi = 0.0
            pi_phi = 0.0
            eom_phi = 0.0
        LHS_00 = 9.0 * E * E
        LHS_ii = -9.0 * E * E - 6.0 * E1
        return {
            "E_00": LHS_00 - 9.0 * (Omega_bg + om_phi),
            "E_ii": LHS_ii - 9.0 * (Pi_bg + pi_phi),
            "eom_phi": eom_phi,
            "LHS_00": LHS_00,
            "LHS_ii": LHS_ii,
            "u": np.zeros(5, dtype=float),
            "G": np.ones(5, dtype=float),
            "lambda_G": 0.0,
            "lambda_G_dot": 0.0,
        }

    # Unrolled pure-float 5-mode evaluation (20x faster than allocating 5-elem ndarrays;
    # exact to < 1e-15 against the full 4D tensorial Eq. (66)-(68) jet engine).
    # A = (12, 3, 3, 2, 2), B = (6, 3, 1, 2, 0), z = (1, 1, 3, 3, 3).
    E2_sq = E * E
    two_E_E1 = 2.0 * E * E1
    two_d2 = 2.0 * (E1 * E1 + E * E2)

    u0 = beta_tilde * (12.0 * E2_sq + 6.0 * E1)
    u1 = beta_tilde * (3.0 * E2_sq + 3.0 * E1)
    u2 = beta_tilde * (3.0 * E2_sq + E1)
    u3 = beta_tilde * (2.0 * E2_sq + 2.0 * E1)
    u4 = beta_tilde * (2.0 * E2_sq)

    ud0 = beta_tilde * (12.0 * two_E_E1 + 6.0 * E2)
    ud1 = beta_tilde * (3.0 * two_E_E1 + 3.0 * E2)
    ud2 = beta_tilde * (3.0 * two_E_E1 + E2)
    ud3 = beta_tilde * (2.0 * two_E_E1 + 2.0 * E2)
    ud4 = beta_tilde * (2.0 * two_E_E1)

    udd0 = beta_tilde * (12.0 * two_d2 + 6.0 * E3)
    udd1 = beta_tilde * (3.0 * two_d2 + 3.0 * E3)
    udd2 = beta_tilde * (3.0 * two_d2 + E3)
    udd3 = beta_tilde * (2.0 * two_d2 + 2.0 * E3)
    udd4 = beta_tilde * (2.0 * two_d2)

    if has_scalar:
        b18 = 18.0 * beta_tilde
        b3 = 3.0 * beta_tilde
        u0 -= b18 * v_val
        u1 += b3 * (phi_dot * phi_dot)
        ud0 -= b18 * (v_p * phi_dot)
        ud1 += (2.0 * b3) * (phi_dot * phi_ddot)
        udd0 -= b18 * (v_pp * (phi_dot * phi_dot) + v_p * phi_ddot)
        udd1 += (2.0 * b3) * (phi_ddot * phi_ddot + phi_dot * phi_dddot)

    om0 = 1.0 - u0
    om1 = 1.0 - u1
    om2 = 1.0 - u2
    om3 = 1.0 - u3
    om4 = 1.0 - u4
    min_om = min(om0, om1, om2, om3, om4)
    if min_om <= 0.0 or not (
        _isfinite(om0) and _isfinite(om1) and _isfinite(om2) and _isfinite(om3) and _isfinite(om4)
    ):
        raise ValueError(f"domain_boundary: min(1 - u_k) = {min_om:.6g} <= 0")

    g0 = 1.0 / om0
    g1 = 1.0 / om1
    g2 = 1.0 / om2
    g3 = 1.0 / om3
    g4 = 1.0 / om4

    g0_2 = g0 * g0
    g1_2 = g1 * g1
    g2_2 = g2 * g2
    g3_2 = g3 * g3
    g4_2 = g4 * g4

    gd0 = g0_2 * ud0
    gd1 = g1_2 * ud1
    gd2 = g2_2 * ud2
    gd3 = g3_2 * ud3
    gd4 = g4_2 * ud4

    gdd0 = g0_2 * udd0 + 2.0 * (g0_2 * g0) * (ud0 * ud0)
    gdd1 = g1_2 * udd1 + 2.0 * (g1_2 * g1) * (ud1 * ud1)
    gdd2 = g2_2 * udd2 + 2.0 * (g2_2 * g2) * (ud2 * ud2)
    gdd3 = g3_2 * udd3 + 2.0 * (g3_2 * g3) * (ud3 * ud3)

    # Exact cancellation-free KL term: G - 1 - ln G = u/(1-u) + ln(1-u) = (g-1) + log1p(-u).
    # For |u| < 1e-4 use Taylor series u^2 * (1/2 + 2u/3 + 3u^2/4 + 4u^3/5 + 5u^4/6).
    def _kl(uk: float, gk: float) -> float:
        if abs(uk) < 1e-4:
            return (uk * uk) * (0.5 + uk * (2.0 / 3.0 + uk * (0.75 + uk * (0.8 + uk * (5.0 / 6.0)))))
        return (gk - 1.0) + _log1p(-uk)

    inv_2b = 0.5 / beta_tilde
    lam_G = inv_2b * (
        _kl(u0, g0)
        + _kl(u1, g1)
        + 3.0 * (_kl(u2, g2) + _kl(u3, g3) + _kl(u4, g4))
    )
    lam_Gd = inv_2b * (
        u0 * gd0 + u1 * gd1 + 3.0 * (u2 * gd2 + u3 * gd3 + u4 * gd4)
    )

    S = g0 + g1 + 2.0 * g3 - g4
    Sd = gd0 + gd1 + 2.0 * gd3 - gd4
    Qd = gd0 + 0.5 * (gd1 + gd2) + gd3
    Qdd = gdd0 + 0.5 * (gdd1 + gdd2) + gdd3

    LHS_00 = 3.0 * S * E2_sq + 3.0 * E * Qd - lam_G
    LHS_ii = -3.0 * S * E2_sq - 2.0 * S * E1 - 2.0 * E * Sd - Qdd + lam_G

    if has_scalar:
        om_phi = (g1 * phi_dot * phi_dot) / 6.0 + g0 * v_val
        pi_phi = (g1 * phi_dot * phi_dot) / 6.0 - g0 * v_val
        eom_phi = -(gd1 * phi_dot + g1 * phi_ddot + 3.0 * E * g1 * phi_dot) - 3.0 * g0 * v_p
    else:
        om_phi = 0.0
        pi_phi = 0.0
        eom_phi = 0.0

    return {
        "E_00": LHS_00 - 9.0 * (Omega_bg + om_phi),
        "E_ii": LHS_ii - 9.0 * (Pi_bg + pi_phi),
        "eom_phi": eom_phi,
        "LHS_00": LHS_00,
        "LHS_ii": LHS_ii,
        "u": np.array([u0, u1, u2, u3, u4], dtype=float),
        "G": np.array([g0, g1, g2, g3, g4], dtype=float),
        "lambda_G": lam_G,
        "lambda_G_dot": lam_Gd,
    }


def _gr_fluid_higher_derivs(
    E: float,
    Pi_tot: float,
    dPi_dN: float,
    d2Pi_dN2: float,
) -> tuple[float, float, float]:
    """GR order-reduced (E1, E2, E3) from Pi_tot and its e-fold derivatives."""
    E1 = -1.5 * (E * E) - 1.5 * Pi_tot
    Pi_dot = E * dPi_dN
    E2 = -3.0 * E * E1 - 1.5 * Pi_dot
    Pi_ddot = E1 * dPi_dN + (E * E) * d2Pi_dN2
    E3 = -3.0 * (E1 * E1 + E * E2) - 1.5 * Pi_ddot
    return E1, E2, E3


def _gr_fluid_scalar_higher_derivs(
    E: float,
    Pi_bg: float,
    dPi_bg_dN: float,
    d2Pi_bg_dN2: float,
    phi_dot: float,
    v_val: float,
    v_p: float,
    v_pp: float,
) -> tuple[float, float, float, float, float]:
    """GR order-reduced (E1, E2, E3, phi_ddot, phi_dddot) for fluid + scalar."""
    pi_phi = (phi_dot * phi_dot) / 6.0 - v_val
    Pi_tot = Pi_bg + pi_phi
    E1 = -1.5 * (E * E) - 1.5 * Pi_tot
    pdd = -3.0 * E * phi_dot - 3.0 * v_p

    pi_phi_dot = phi_dot * (pdd / 3.0 - v_p)
    Pi_dot = E * dPi_bg_dN + pi_phi_dot
    E2 = -3.0 * E * E1 - 1.5 * Pi_dot

    pddd = -3.0 * E1 * phi_dot - 3.0 * E * pdd - 3.0 * v_pp * phi_dot
    pi_phi_ddot = (
        pdd * (pdd / 3.0 - v_p) + phi_dot * (pddd / 3.0 - v_pp * phi_dot)
    )
    Pi_ddot = E1 * dPi_bg_dN + (E * E) * d2Pi_bg_dN2 + pi_phi_ddot
    E3 = -3.0 * (E1 * E1 + E * E2) - 1.5 * Pi_ddot
    return E1, E2, E3, pdd, pddd


def _newton_small(
    fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    *,
    tol: float = 1e-12,
    max_iter: int = 20,
) -> np.ndarray:
    """Fast domain-safe damped Newton solver for 1D/2D/3D residual systems."""
    x = np.asarray(x0, dtype=float).copy()
    n = x.size
    fx = np.asarray(fn(x), dtype=float)
    norm = float(np.max(np.abs(fx)))
    if not np.isfinite(norm):
        raise ValueError("non-finite initial residual in Newton solver")
    if norm <= tol:
        return x

    for _ in range(max_iter):
        J = np.empty((n, n), dtype=float)
        for j in range(n):
            h = 1e-7 * max(1.0, abs(x[j]))
            for _ in range(6):
                xp = x.copy()
                xp[j] += h
                try:
                    fp = np.asarray(fn(xp), dtype=float)
                    if np.all(np.isfinite(fp)):
                        J[:, j] = (fp - fx) / h
                        break
                except ValueError:
                    pass
                h *= -0.5
            else:
                raise ValueError("domain_boundary: Jacobian left admissible domain")

        if n == 1:
            j00 = float(J[0, 0])
            if j00 == 0.0 or not _isfinite(j00):
                raise ValueError("singular Jacobian in GfE background solver")
            dx = np.array([-float(fx[0]) / j00], dtype=float)
        elif n == 2:
            det = float(J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0])
            if det == 0.0 or not _isfinite(det):
                raise ValueError("singular Jacobian in GfE background solver")
            dx = np.array(
                [
                    -(J[1, 1] * fx[0] - J[0, 1] * fx[1]) / det,
                    -(-J[1, 0] * fx[0] + J[0, 0] * fx[1]) / det,
                ],
                dtype=float,
            )
        else:
            try:
                dx = np.linalg.solve(J, -fx)
            except np.linalg.LinAlgError as exc:
                raise ValueError("singular Jacobian in GfE background solver") from exc

        if not np.all(np.isfinite(dx)):
            raise ValueError("non-finite Newton step")

        scale = 1.0
        accepted = False
        for _ in range(16):
            cand = x + scale * dx
            try:
                fc = np.asarray(fn(cand), dtype=float)
            except ValueError:
                scale *= 0.5
                continue
            cand_norm = float(np.max(np.abs(fc)))
            if np.isfinite(cand_norm) and (cand_norm < norm or cand_norm <= tol):
                x, fx, norm = cand, fc, cand_norm
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            raise ValueError(f"Newton line search stalled (max|F|={norm:.3e})")
        if norm <= tol:
            return x

    if norm > 1e-8:
        raise ValueError(f"Newton did not converge (max|F|={norm:.3e})")
    return x


def _build_interpolated_H(
    z_grid: np.ndarray,
    E_grid: np.ndarray,
    H0: float,
    ctx: _FluidContext,
    Omega_Lambda: float,
) -> Callable[[np.ndarray], np.ndarray]:
    """Build smooth positive H(z) callable on [0, z_max] with smooth GR UV tail."""
    x_grid = np.log1p(z_grid)
    ln_E_grid = np.log(E_grid)
    spline = CubicSpline(x_grid, ln_E_grid, bc_type="not-a-knot")
    x_max = float(x_grid[-1])
    z_max = float(z_grid[-1])

    def H_of_z(z: float | np.ndarray) -> float | np.ndarray:
        scalar = np.ndim(z) == 0
        z_arr = np.atleast_1d(np.asarray(z, dtype=float))
        x = np.log1p(z_arr)
        E_out = np.empty_like(z_arr, dtype=float)
        in_range = z_arr <= z_max + 1e-12
        if np.any(in_range):
            E_out[in_range] = np.exp(spline(np.minimum(x[in_range], x_max)))
        if np.any(~in_range):
            z_hi = z_arr[~in_range]
            # Standard GR radiation + matter UV tail for z > z_max (never rescale the
            # radiation era by E(z_max)/E_GR(z_max), which would create an artificial EDE shift).
            H_hi = flat_lcdm_H(
                z_hi,
                H0,
                ctx.Omega_m,
                include_radiation=ctx.include_radiation,
                sum_mnu=0.0 if ctx.n_massive == 0 else SUM_MNU_DEFAULT,
            )
            E_out[~in_range] = np.asarray(H_hi, dtype=float) / H0
        H_out = H0 * E_out
        return float(H_out[0]) if scalar else H_out.reshape(np.asarray(z).shape)

    return H_of_z


def _compute_eos_arrays(
    z_grid: np.ndarray,
    E_grid: np.ndarray,
    E_dot_grid: np.ndarray,
    ctx: _FluidContext,
    lam_grid: np.ndarray,
    lam_dot_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (w_eff, w_de, w_lambda) across z_grid."""
    E2 = E_grid * E_grid
    w_eff = -1.0 - (2.0 * E_dot_grid) / (3.0 * E2)

    om_mr = np.empty_like(z_grid)
    pi_mr = np.empty_like(z_grid)
    for i, z in enumerate(z_grid):
        om_mr[i], pi_mr[i], _, _ = ctx.eval_at_N(-float(np.log1p(z)))

    om_de = E2 - om_mr
    pi_de = -(E2 + (2.0 / 3.0) * E_dot_grid) - pi_mr
    w_de = np.where(np.abs(om_de) > 1e-12, pi_de / np.where(np.abs(om_de) > 1e-12, om_de, 1.0), np.nan)

    denom = 3.0 * E_grid * lam_grid
    w_lambda = np.where(
        np.abs(denom) > 1e-30,
        -1.0 - lam_dot_grid / np.where(np.abs(denom) > 1e-30, denom, 1.0),
        np.nan,
    )
    return w_eff, w_de, w_lambda


# ---------------------------------------------------------------------------
# Baselines B0 (flat LCDM) and B1 (flat CPL)
# ---------------------------------------------------------------------------


def solve_b0_lcdm(
    H0: float,
    Omega_m: float,
    *,
    z_max: float = 2.5,
    n_grid: int = 128,
    T_cmb: float = T_CMB_DEFAULT,
    N_eff: float = N_EFF_DEFAULT,
    sum_mnu: float = SUM_MNU_DEFAULT,
    include_radiation: bool = True,
) -> CosmoBackground:
    """Flat LCDM baseline (B0) wrapped in :class:`CosmoBackground`."""
    ctx = _FluidContext.build(
        H0,
        Omega_m,
        T_cmb=T_cmb,
        N_eff=N_eff,
        sum_mnu=sum_mnu,
        include_radiation=include_radiation,
    )
    om_mr_0, _, _, _ = ctx.eval_at_N(0.0)
    Omega_L = 1.0 - om_mr_0
    if Omega_L <= -1.0:
        return _inadmissible_result(
            "LCDM", "unphysical Omega_Lambda", H0, Omega_m, ctx.Omega_r_today, Omega_L, 0.0, z_max
        )

    x_grid = np.linspace(0.0, np.log1p(z_max), n_grid)
    z_grid = np.expm1(x_grid)
    H_fn = lambda z: flat_lcdm_H(
        z,
        H0,
        Omega_m,
        T_cmb=T_cmb,
        N_eff=N_eff,
        sum_mnu=sum_mnu,
        include_radiation=include_radiation,
    )
    E_grid = np.asarray(H_fn(z_grid), dtype=float) / H0
    E_dot_grid = np.empty_like(E_grid)
    for i, x in enumerate(x_grid):
        _, pi_mr, _, _ = ctx.eval_at_N(-float(x))
        E_dot_grid[i] = -1.5 * (E_grid[i] ** 2) - 1.5 * (pi_mr - Omega_L)

    zeros = np.zeros_like(z_grid)
    w_eff, w_de, w_lam = _compute_eos_arrays(z_grid, E_grid, E_dot_grid, ctx, zeros, zeros)
    return CosmoBackground(
        model="LCDM",
        admissible=True,
        reason="",
        H0=float(H0),
        Omega_m=float(Omega_m),
        Omega_r=float(ctx.Omega_r_today),
        Omega_Lambda=float(Omega_L),
        beta_tilde=0.0,
        z_max=float(z_max),
        z_grid=z_grid,
        E_grid=E_grid,
        E_dot_grid=E_dot_grid,
        H_of_z=H_fn,
        w_eff=w_eff,
        w_de=w_de,
        lambda_G=zeros,
        w_lambda=w_lam,
        u_grid=np.zeros((z_grid.size, 5), dtype=float),
        min_one_minus_u=1.0,
        E_00=zeros,
        E_ii=zeros,
        max_abs_E_00=0.0,
        max_abs_E_ii=0.0,
        extra={},
    )


def solve_b1_cpl(
    H0: float,
    Omega_m: float,
    w0: float,
    wa: float,
    *,
    z_max: float = 2.5,
    n_grid: int = 128,
    T_cmb: float = T_CMB_DEFAULT,
    N_eff: float = N_EFF_DEFAULT,
    sum_mnu: float = SUM_MNU_DEFAULT,
    include_radiation: bool = True,
) -> CosmoBackground:
    """Flat CPL (w0-wa) CDM baseline (B1) wrapped in :class:`CosmoBackground`."""
    ctx = _FluidContext.build(
        H0,
        Omega_m,
        T_cmb=T_cmb,
        N_eff=N_eff,
        sum_mnu=sum_mnu,
        include_radiation=include_radiation,
    )
    om_mr_0, _, _, _ = ctx.eval_at_N(0.0)
    Omega_de0 = 1.0 - om_mr_0

    x_grid = np.linspace(0.0, np.log1p(z_max), n_grid)
    z_grid = np.expm1(x_grid)
    H_fn = lambda z: flat_cpl_H(
        z,
        H0,
        Omega_m,
        w0,
        wa,
        T_cmb=T_cmb,
        N_eff=N_eff,
        sum_mnu=sum_mnu,
        include_radiation=include_radiation,
    )
    try:
        E_grid = np.asarray(H_fn(z_grid), dtype=float) / H0
    except ValueError as exc:
        return _inadmissible_result(
            "CPL", str(exc), H0, Omega_m, ctx.Omega_r_today, Omega_de0, 0.0, z_max
        )

    E_dot_grid = np.empty_like(E_grid)
    for i, z in enumerate(z_grid):
        om_mr, pi_mr, _, _ = ctx.eval_at_N(-float(x_grid[i]))
        om_de = E_grid[i] ** 2 - om_mr
        w_z = w0 + wa * (z / (1.0 + z))
        E_dot_grid[i] = -1.5 * (E_grid[i] ** 2) - 1.5 * (pi_mr + w_z * om_de)

    zeros = np.zeros_like(z_grid)
    w_eff, w_de, w_lam = _compute_eos_arrays(z_grid, E_grid, E_dot_grid, ctx, zeros, zeros)
    return CosmoBackground(
        model="CPL",
        admissible=True,
        reason="",
        H0=float(H0),
        Omega_m=float(Omega_m),
        Omega_r=float(ctx.Omega_r_today),
        Omega_Lambda=float(Omega_de0),
        beta_tilde=0.0,
        z_max=float(z_max),
        z_grid=z_grid,
        E_grid=E_grid,
        E_dot_grid=E_dot_grid,
        H_of_z=H_fn,
        w_eff=w_eff,
        w_de=w_de,
        lambda_G=zeros,
        w_lambda=w_lam,
        u_grid=np.zeros((z_grid.size, 5), dtype=float),
        min_one_minus_u=1.0,
        E_00=zeros,
        E_ii=zeros,
        max_abs_E_00=0.0,
        max_abs_E_ii=0.0,
        extra={"w0": float(w0), "wa": float(wa)},
    )


# ---------------------------------------------------------------------------
# Model M2 (Lambda-GfE) and Model M1 (pure GfE, Lambda = 0)
# ---------------------------------------------------------------------------


def _integrate_fluid_gfe(
    model_name: str,
    H0: float,
    ctx: _FluidContext,
    Omega_Lambda: float,
    E1_init: float,
    beta_tilde: float,
    *,
    z_max: float,
    n_steps: int | None,
    domain_margin: float,
    extra: dict | None = None,
) -> CosmoBackground:
    """Free-evolution RK4 integrator in N = ln a for fluid + Lambda GfE (M1/M2)."""
    N_min = -float(np.log1p(z_max))
    if n_steps is None:
        n_steps = max(200, int(np.ceil(abs(N_min) / 0.012)))

    N_grid = np.linspace(0.0, N_min, n_steps + 1)
    n_pts = N_grid.size

    def _solve_E1_at(N: float, E_val: float, guess: float) -> tuple[float, dict]:
        om_mr, pi_mr, dpi_mr, d2pi_mr = ctx.eval_at_N(N)
        Om_tot = om_mr + Omega_Lambda
        Pi_tot = pi_mr - Omega_Lambda
        e1_gr, e2_gr, e3_gr = _gr_fluid_higher_derivs(E_val, Pi_tot, dpi_mr, d2pi_mr)

        if beta_tilde == 0.0:
            rec = eval_frw_gfe_5mode(
                E_val, e1_gr, e2_gr, e3_gr, 0.0, Omega_bg=Om_tot, Pi_bg=Pi_tot
            )
            return e1_gr, rec

        scale_eq = max(1.0, 9.0 * E_val * E_val)

        def res1(v: np.ndarray) -> np.ndarray:
            r = eval_frw_gfe_5mode(
                E_val, float(v[0]), e2_gr, e3_gr, beta_tilde, Omega_bg=Om_tot, Pi_bg=Pi_tot
            )
            return np.array([r["E_ii"] / scale_eq], dtype=float)

        try:
            sol = _newton_small(res1, np.array([guess], dtype=float), tol=1e-12, max_iter=15)
        except ValueError:
            sol = _newton_small(res1, np.array([e1_gr], dtype=float), tol=1e-12, max_iter=20)
        e1_sol = float(sol[0])
        rec = eval_frw_gfe_5mode(
            E_val, e1_sol, e2_gr, e3_gr, beta_tilde, Omega_bg=Om_tot, Pi_bg=Pi_tot
        )
        if float(np.min(1.0 - rec["u"])) <= domain_margin:
            raise ValueError(
                f"domain_boundary: min(1 - u_k) = {float(np.min(1.0 - rec['u'])):.6g} "
                f"<= {domain_margin} at z={np.expm1(-N):.4f}"
            )
        return e1_sol, rec

    lnE = np.empty(n_pts, dtype=float)
    E_arr = np.empty(n_pts, dtype=float)
    E1_arr = np.empty(n_pts, dtype=float)
    E00_arr = np.empty(n_pts, dtype=float)
    Eii_arr = np.empty(n_pts, dtype=float)
    lam_arr = np.empty(n_pts, dtype=float)
    lamd_arr = np.empty(n_pts, dtype=float)
    u_arr = np.empty((n_pts, 5), dtype=float)

    lnE[0] = 0.0
    E_arr[0] = 1.0
    e1_cur = float(E1_init)

    try:
        for i in range(n_pts - 1):
            N = float(N_grid[i])
            dN = float(N_grid[i + 1] - N)
            E_i = float(np.exp(lnE[i]))

            e1_1, rec_i = _solve_E1_at(N, E_i, e1_cur)
            E_arr[i] = E_i
            E1_arr[i] = e1_1
            E00_arr[i] = rec_i["E_00"]
            Eii_arr[i] = rec_i["E_ii"]
            lam_arr[i] = rec_i["lambda_G"]
            lamd_arr[i] = rec_i["lambda_G_dot"]
            u_arr[i] = rec_i["u"]

            k1 = e1_1 / (E_i * E_i)
            E_2 = float(np.exp(lnE[i] + 0.5 * dN * k1))
            e1_2, _ = _solve_E1_at(N + 0.5 * dN, E_2, e1_1)
            k2 = e1_2 / (E_2 * E_2)

            E_3 = float(np.exp(lnE[i] + 0.5 * dN * k2))
            e1_3, _ = _solve_E1_at(N + 0.5 * dN, E_3, e1_2)
            k3 = e1_3 / (E_3 * E_3)

            E_4 = float(np.exp(lnE[i] + dN * k3))
            e1_4, _ = _solve_E1_at(N + dN, E_4, e1_3)
            k4 = e1_4 / (E_4 * E_4)

            lnE[i + 1] = lnE[i] + (dN / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not np.isfinite(lnE[i + 1]) or lnE[i + 1] > 40.0 or lnE[i + 1] < -20.0:
                raise ValueError(f"expansion diverged at z={np.expm1(-N_grid[i + 1]):.4f}")
            e1_cur = e1_4

        E_end = float(np.exp(lnE[-1]))
        e1_end, rec_end = _solve_E1_at(float(N_grid[-1]), E_end, e1_cur)
        E_arr[-1] = E_end
        E1_arr[-1] = e1_end
        E00_arr[-1] = rec_end["E_00"]
        Eii_arr[-1] = rec_end["E_ii"]
        lam_arr[-1] = rec_end["lambda_G"]
        lamd_arr[-1] = rec_end["lambda_G_dot"]
        u_arr[-1] = rec_end["u"]
    except ValueError as exc:
        return _inadmissible_result(
            model_name,
            str(exc),
            H0,
            ctx.Omega_m,
            ctx.Omega_r_today,
            Omega_Lambda,
            beta_tilde,
            z_max,
            extra=extra,
        )

    z_grid = np.expm1(-N_grid)
    min_omu = float(np.min(1.0 - u_arr))
    H_fn = _build_interpolated_H(z_grid, E_arr, H0, ctx, Omega_Lambda)
    w_eff, w_de, w_lam = _compute_eos_arrays(z_grid, E_arr, E1_arr, ctx, lam_arr, lamd_arr)

    return CosmoBackground(
        model=model_name,
        admissible=True,
        reason="",
        H0=float(H0),
        Omega_m=float(ctx.Omega_m),
        Omega_r=float(ctx.Omega_r_today),
        Omega_Lambda=float(Omega_Lambda),
        beta_tilde=float(beta_tilde),
        z_max=float(z_max),
        z_grid=z_grid,
        E_grid=E_arr,
        E_dot_grid=E1_arr,
        H_of_z=H_fn,
        w_eff=w_eff,
        w_de=w_de,
        lambda_G=lam_arr,
        w_lambda=w_lam,
        u_grid=u_arr,
        min_one_minus_u=min_omu,
        E_00=E00_arr,
        E_ii=Eii_arr,
        max_abs_E_00=float(np.max(np.abs(E00_arr))),
        max_abs_E_ii=float(np.max(np.abs(Eii_arr))),
        extra=extra or {},
    )


def solve_m2_lambda_gfe(
    H0: float,
    Omega_m: float,
    beta_tilde: float,
    *,
    z_max: float = 2.5,
    n_steps: int | None = None,
    domain_margin: float = 1e-6,
    T_cmb: float = T_CMB_DEFAULT,
    N_eff: float = N_EFF_DEFAULT,
    sum_mnu: float = SUM_MNU_DEFAULT,
    include_radiation: bool = True,
) -> CosmoBackground:
    """Solve Model M2: Lambda-GfE (constant Lambda + dynamical GfE corrections).

    Fixes the Weyl-stationarity constant ``Omega_Lambda`` and initial Hubble
    derivative ``E'(0)`` strictly on-shell at ``z = 0`` (``E(0) = 1``,
    ``E_00(0) = 0``, ``E_ii(0) = 0``), then performs free RK4 evolution in
    ``N = ln a`` backward to ``z_max`` using only ``E_ii = 0``.  Recovers exact
    flat LCDM as ``beta_tilde -> 0``.
    """
    if beta_tilde < 0.0:
        return _inadmissible_result(
            "M2_LambdaGfE", "negative beta_tilde", H0, Omega_m, 0.0, 0.0, beta_tilde, z_max
        )
    ctx = _FluidContext.build(
        H0,
        Omega_m,
        T_cmb=T_cmb,
        N_eff=N_eff,
        sum_mnu=sum_mnu,
        include_radiation=include_radiation,
    )
    om_mr_0, pi_mr_0, dpi_mr_0, d2pi_mr_0 = ctx.eval_at_N(0.0)
    Ol_gr = 1.0 - om_mr_0
    E1_gr = -1.5 - 1.5 * (pi_mr_0 - Ol_gr)

    if beta_tilde == 0.0:
        return _integrate_fluid_gfe(
            "M2_LambdaGfE",
            H0,
            ctx,
            Ol_gr,
            E1_gr,
            0.0,
            z_max=z_max,
            n_steps=n_steps,
            domain_margin=domain_margin,
        )

    def init_res(vec: np.ndarray) -> np.ndarray:
        ol, e1 = float(vec[0]), float(vec[1])
        Om_tot = om_mr_0 + ol
        Pi_tot = pi_mr_0 - ol
        _, e2_g, e3_g = _gr_fluid_higher_derivs(1.0, Pi_tot, dpi_mr_0, d2pi_mr_0)
        r = eval_frw_gfe_5mode(
            1.0, e1, e2_g, e3_g, beta_tilde, Omega_bg=Om_tot, Pi_bg=Pi_tot
        )
        return np.array([r["E_00"], r["E_ii"]], dtype=float)

    try:
        sol0 = _newton_small(init_res, np.array([Ol_gr, E1_gr], dtype=float), tol=1e-12, max_iter=25)
    except ValueError as exc:
        return _inadmissible_result(
            "M2_LambdaGfE",
            f"z=0 on-shell solve failed: {exc}",
            H0,
            Omega_m,
            ctx.Omega_r_today,
            Ol_gr,
            beta_tilde,
            z_max,
        )

    Ol_sol, E1_sol = float(sol0[0]), float(sol0[1])
    return _integrate_fluid_gfe(
        "M2_LambdaGfE",
        H0,
        ctx,
        Ol_sol,
        E1_sol,
        beta_tilde,
        z_max=z_max,
        n_steps=n_steps,
        domain_margin=domain_margin,
        extra={"Omega_Lambda_GR": Ol_gr},
    )


def solve_m1_pure_gfe(
    H0: float,
    beta_tilde: float,
    *,
    variant: str = "full",
    z_max: float = 2.5,
    n_steps: int | None = None,
    domain_margin: float = 1e-6,
    T_cmb: float = T_CMB_DEFAULT,
    N_eff: float = N_EFF_DEFAULT,
    sum_mnu: float = SUM_MNU_DEFAULT,
    include_radiation: bool = True,
) -> CosmoBackground:
    """Solve Model M1: pure GfE + dust & radiation with ``Omega_Lambda = 0``.

    With ``Omega_Lambda = 0`` and spatial flatness ``E(0) = 1``, the ``(00)``
    constraint at ``z = 0`` fixes ``Omega_m(beta_tilde)`` uniquely on the
    GR-connected branch (reducing to Einstein-de Sitter ``Omega_m = 1 - Omega_r``
    as ``beta_tilde -> 0``).

    Parameters
    ----------
    variant : ``"full"`` (default) or ``"mean_field_a5"``
        - ``"full"``: exact Eq. (66)-(68) order-reduced `(00)+(ij)` system.
        - ``"mean_field_a5"``: [A5] value-level algebraic Friedmann equation
          ``9 E^2 - Lambda_G(u_k^{A5}) = 9 (Omega_m(z) + Omega_r(z))`` with
          ``u_k^{A5} = omega_k^{dust} beta_tilde E^2`` (``omega_k`` from Gate C).
    """
    if beta_tilde < 0.0:
        return _inadmissible_result(
            "M1_pure_GfE", "negative beta_tilde", H0, 1.0, 0.0, 0.0, beta_tilde, z_max
        )

    if variant == "mean_field_a5":
        return _solve_m1_mean_field_a5(
            H0,
            beta_tilde,
            z_max=z_max,
            n_steps=n_steps,
            domain_margin=domain_margin,
            T_cmb=T_cmb,
            N_eff=N_eff,
            sum_mnu=sum_mnu,
            include_radiation=include_radiation,
        )
    if variant != "full":
        raise ValueError(f"variant must be 'full' or 'mean_field_a5', got {variant!r}")

    # Build temporary context at Omega_m = 1 to read exact radiation + neutrino baseline.
    ctx_ref = _FluidContext.build(
        H0,
        1.0,
        T_cmb=T_cmb,
        N_eff=N_eff,
        sum_mnu=sum_mnu,
        include_radiation=include_radiation,
    )
    om_r_0 = ctx_ref.Omega_massless
    om_m_gr = 1.0 - om_r_0
    _, pi_mr_0, dpi_mr_0, d2pi_mr_0 = ctx_ref.eval_at_N(0.0)
    E1_gr = -1.5 - 1.5 * pi_mr_0

    if beta_tilde == 0.0:
        ctx0 = _FluidContext.build(
            H0,
            om_m_gr,
            T_cmb=T_cmb,
            N_eff=N_eff,
            sum_mnu=sum_mnu,
            include_radiation=include_radiation,
        )
        return _integrate_fluid_gfe(
            "M1_pure_GfE",
            H0,
            ctx0,
            0.0,
            E1_gr,
            0.0,
            z_max=z_max,
            n_steps=n_steps,
            domain_margin=domain_margin,
            extra={"variant": "full"},
        )

    def init_res(vec: np.ndarray) -> np.ndarray:
        om_m, e1 = float(vec[0]), float(vec[1])
        # Matter + massless radiation at z=0 (massive neutrino is part of om_m).
        Om_tot = om_m + om_r_0
        Pi_tot = pi_mr_0
        _, e2_g, e3_g = _gr_fluid_higher_derivs(1.0, Pi_tot, dpi_mr_0, d2pi_mr_0)
        r = eval_frw_gfe_5mode(
            1.0, e1, e2_g, e3_g, beta_tilde, Omega_bg=Om_tot, Pi_bg=Pi_tot
        )
        return np.array([r["E_00"], r["E_ii"]], dtype=float)

    guess = np.array([max(0.05, om_m_gr - 3.75 * beta_tilde), E1_gr], dtype=float)
    try:
        sol0 = _newton_small(init_res, guess, tol=1e-12, max_iter=30)
    except ValueError as exc:
        return _inadmissible_result(
            "M1_pure_GfE",
            f"z=0 on-shell solve failed: {exc}",
            H0,
            om_m_gr,
            om_r_0,
            0.0,
            beta_tilde,
            z_max,
            extra={"variant": "full"},
        )

    om_m_sol, E1_sol = float(sol0[0]), float(sol0[1])
    if om_m_sol <= 0.0 or om_m_sol > 1.5:
        return _inadmissible_result(
            "M1_pure_GfE",
            f"unphysical Omega_m={om_m_sol:.4f} on non-perturbative branch",
            H0,
            om_m_sol,
            om_r_0,
            0.0,
            beta_tilde,
            z_max,
            extra={"variant": "full"},
        )

    ctx = _FluidContext.build(
        H0,
        om_m_sol,
        T_cmb=T_cmb,
        N_eff=N_eff,
        sum_mnu=sum_mnu,
        include_radiation=include_radiation,
    )
    return _integrate_fluid_gfe(
        "M1_pure_GfE",
        H0,
        ctx,
        0.0,
        E1_sol,
        beta_tilde,
        z_max=z_max,
        n_steps=n_steps,
        domain_margin=domain_margin,
        extra={"variant": "full"},
    )


def _solve_m1_mean_field_a5(
    H0: float,
    beta_tilde: float,
    *,
    z_max: float,
    n_steps: int | None,
    domain_margin: float,
    T_cmb: float,
    N_eff: float,
    sum_mnu: float,
    include_radiation: bool,
) -> CosmoBackground:
    """[A5] value-level mean-field modified Friedmann equation (Omega_Lambda = 0)."""
    from ..validate.friedmann import table_omega

    om_k_dust = table_omega("dust")  # [3, 21/4, -3/4, -1, 2]
    om_k_rad = table_omega("radiation")  # [0, 15/2, -1/2, -2, 2]

    ctx_ref = _FluidContext.build(
        H0, 1.0, T_cmb=T_cmb, N_eff=N_eff, sum_mnu=sum_mnu, include_radiation=include_radiation
    )
    om_r0 = ctx_ref.Omega_massless

    def _u_and_lam(E2: float, f_rad: float) -> tuple[np.ndarray, float]:
        om_k = (1.0 - f_rad) * om_k_dust + f_rad * om_k_rad
        u = om_k * (beta_tilde * E2)
        if np.any(1.0 - u <= domain_margin):
            raise ValueError(f"domain_boundary: min(1 - u_k) <= {domain_margin}")
        if beta_tilde == 0.0:
            return u, 0.0
        G = 1.0 / (1.0 - u)
        lam = float(np.sum(DEGENERACY * kl_divergence_terms(G, " (A5)"))) / (2.0 * beta_tilde)
        return u, lam

    try:
        u0, lam0 = _u_and_lam(1.0, om_r0)
    except ValueError as exc:
        return _inadmissible_result(
            "M1_pure_GfE", str(exc), H0, 1.0, om_r0, 0.0, beta_tilde, z_max,
            extra={"variant": "mean_field_a5"},
        )

    om_m0 = 1.0 - om_r0 - lam0 / 9.0
    if om_m0 <= 0.0:
        return _inadmissible_result(
            "M1_pure_GfE",
            f"Lambda_G/9 = {lam0/9.0:.4f} exceeds flatness bound at z=0",
            H0,
            om_m0,
            om_r0,
            0.0,
            beta_tilde,
            z_max,
            extra={"variant": "mean_field_a5"},
        )

    ctx = _FluidContext.build(
        H0, om_m0, T_cmb=T_cmb, N_eff=N_eff, sum_mnu=sum_mnu, include_radiation=include_radiation
    )
    n_pts = (n_steps + 1) if n_steps is not None else 129
    x_grid = np.linspace(0.0, np.log1p(z_max), n_pts)
    z_grid = np.expm1(x_grid)
    E_arr = np.empty(n_pts, dtype=float)
    lam_arr = np.empty(n_pts, dtype=float)
    u_arr = np.empty((n_pts, 5), dtype=float)

    E2_cur = 1.0
    try:
        for i, x in enumerate(x_grid):
            om_mr, pi_mr, _, _ = ctx.eval_at_N(-float(x))
            f_rad = float(np.clip(3.0 * pi_mr / max(om_mr, 1e-30), 0.0, 1.0))
            if beta_tilde == 0.0:
                E2_cur = om_mr
                u_i, lam_i = _u_and_lam(E2_cur, f_rad)
            else:
                # Solve 9 E^2 - lam(E^2) - 9 om_mr = 0 for E^2 on GR-connected branch.
                def f_e2(v: np.ndarray) -> np.ndarray:
                    _, lam_v = _u_and_lam(float(v[0]), f_rad)
                    return np.array([9.0 * float(v[0]) - lam_v - 9.0 * om_mr], dtype=float)

                guess_e2 = max(om_mr, E2_cur)
                sol = _newton_small(f_e2, np.array([guess_e2], dtype=float), tol=1e-12, max_iter=20)
                E2_cur = float(sol[0])
                u_i, lam_i = _u_and_lam(E2_cur, f_rad)
            E_arr[i] = float(np.sqrt(E2_cur))
            lam_arr[i] = lam_i
            u_arr[i] = u_i
    except ValueError as exc:
        return _inadmissible_result(
            "M1_pure_GfE", str(exc), H0, om_m0, om_r0, 0.0, beta_tilde, z_max,
            extra={"variant": "mean_field_a5"},
        )

    # Compute E' = -E * dE/dx and lam' = -E * dlam/dx via spline derivative in x = ln(1+z).
    dE_dx = CubicSpline(x_grid, E_arr).derivative()(x_grid)
    dlam_dx = CubicSpline(x_grid, lam_arr).derivative()(x_grid)
    E1_arr = -E_arr * dE_dx
    lamd_arr = -E_arr * dlam_dx
    H_fn = _build_interpolated_H(z_grid, E_arr, H0, ctx, 0.0)
    w_eff, w_de, w_lam = _compute_eos_arrays(z_grid, E_arr, E1_arr, ctx, lam_arr, lamd_arr)
    zeros = np.zeros_like(z_grid)
    return CosmoBackground(
        model="M1_pure_GfE",
        admissible=True,
        reason="",
        H0=float(H0),
        Omega_m=float(om_m0),
        Omega_r=float(ctx.Omega_r_today),
        Omega_Lambda=0.0,
        beta_tilde=float(beta_tilde),
        z_max=float(z_max),
        z_grid=z_grid,
        E_grid=E_arr,
        E_dot_grid=E1_arr,
        H_of_z=H_fn,
        w_eff=w_eff,
        w_de=w_de,
        lambda_G=lam_arr,
        w_lambda=w_lam,
        u_grid=u_arr,
        min_one_minus_u=float(np.min(1.0 - u_arr)),
        E_00=zeros,
        E_ii=zeros,
        max_abs_E_00=0.0,
        max_abs_E_ii=0.0,
        extra={"variant": "mean_field_a5"},
    )


# ---------------------------------------------------------------------------
# Model M3: GfE + dynamical canonical scalar dark energy (dust + rad + phi)
# ---------------------------------------------------------------------------


def _scalar_potential(
    phi: float,
    *,
    potential: str,
    v0: float,
    slope: float,
    m_over_H0: float,
) -> tuple[float, float, float, float]:
    """Return (v, v', v'', v''') for dimensionless potential v = V / (3 M_Pl^2 H0^2)."""
    if potential == "exponential":
        val = v0 * float(np.exp(-slope * phi))
        vp = -slope * val
        vpp = (slope * slope) * val
        vppp = -(slope**3) * val
        return val, vp, vpp, vppp
    if potential == "quadratic":
        # V(phi) = (1/2) m^2 phi^2 -> v(varphi) = (1/6) (m / H0)^2 varphi^2
        # so GR Klein-Gordon is varphi'' + 3 E varphi' + (m/H0)^2 varphi = 0.
        mu2 = m_over_H0 * m_over_H0
        val = (mu2 / 6.0) * (phi * phi)
        vp = (mu2 / 3.0) * phi
        vpp = mu2 / 3.0
        return val, vp, vpp, 0.0
    raise ValueError(f"potential must be 'exponential' or 'quadratic', got {potential!r}")


def solve_m3_scalar(
    H0: float,
    Omega_m: float,
    beta_tilde: float,
    *,
    potential: str = "exponential",
    slope: float = 0.5,
    m_over_H0: float = 1.0,
    z_max: float = 2.5,
    z_init: float | None = None,
    n_steps: int | None = None,
    domain_margin: float = 1e-6,
    T_cmb: float = T_CMB_DEFAULT,
    N_eff: float = N_EFF_DEFAULT,
    sum_mnu: float = SUM_MNU_DEFAULT,
    include_radiation: bool = True,
) -> CosmoBackground:
    """Solve Model M3: GfE + thawing canonical scalar dark energy + dust/radiation.

    Initializes the scalar field frozen (``phi_dot = 0``) at ``z_init >= z_max``
    strictly on-shell (solving ``(E_00, E_ii, eom_phi) = (0, 0, 0)``), evolves
    **forward** in ``N = ln a`` to ``z = 0`` under free evolution (solving only
    ``(E_ii, eom_phi) = (0, 0)`` at each RK4 stage; never re-imposing ``E_00``),
    and shoots the potential amplitude (``v0`` for exponential, ``phi_init`` for
    quadratic) so that ``E(z = 0) = 1.0`` to ``< 1e-10``.

    Potentials
    ----------
    - ``"exponential"``: ``v(varphi) = v0 exp(-slope * varphi)`` with
      ``slope = M_Pl |V'/V| >= 0``.  At ``slope = 0`` and ``beta_tilde = 0``
      this reproduces exact flat LCDM.
    - ``"quadratic"``: ``v(varphi) = (1/6) (m / H0)^2 varphi^2`` with
      ``m_over_H0 = m / H0 > 0``, extending Phase 3.1 to dust + radiation.
    """
    if beta_tilde < 0.0:
        return _inadmissible_result(
            "M3_GfE_scalar", "negative beta_tilde", H0, Omega_m, 0.0, 0.0, beta_tilde, z_max
        )
    if potential == "quadratic" and m_over_H0 <= 0.0:
        return _inadmissible_result(
            "M3_GfE_scalar", "m_over_H0 must be positive for quadratic potential",
            H0, Omega_m, 0.0, 0.0, beta_tilde, z_max,
        )

    ctx = _FluidContext.build(
        H0,
        Omega_m,
        T_cmb=T_cmb,
        N_eff=N_eff,
        sum_mnu=sum_mnu,
        include_radiation=include_radiation,
    )
    z_start = float(z_max if z_init is None else max(z_init, z_max))
    N_start = -float(np.log1p(z_start))
    if n_steps is None:
        n_steps = max(160, int(np.ceil(abs(N_start) / 0.015)))

    N_grid = np.linspace(N_start, 0.0, n_steps + 1)
    n_pts = N_grid.size

    def _run_forward(scale_param: float, record_all: bool = False):
        if potential == "exponential":
            v0_cur = scale_param
            phi_start = 0.0
        else:
            v0_cur = 0.0
            phi_start = scale_param

        # 1. On-shell initialization at N_start with frozen thawing phi_dot = 0.
        om_mr_s, pi_mr_s, dpi_mr_s, d2pi_mr_s = ctx.eval_at_N(N_start)
        v_s, vp_s, vpp_s, vppp_s = _scalar_potential(
            phi_start, potential=potential, v0=v0_cur, slope=slope, m_over_H0=m_over_H0
        )
        E_gr_s = float(np.sqrt(max(1e-30, om_mr_s + v_s)))
        e1_gr_s, e2_gr_s, e3_gr_s, pdd_gr_s, pddd_gr_s = _gr_fluid_scalar_higher_derivs(
            E_gr_s, pi_mr_s, dpi_mr_s, d2pi_mr_s, 0.0, v_s, vp_s, vpp_s
        )

        if beta_tilde == 0.0:
            E_init, E1_init, pdd_init = E_gr_s, e1_gr_s, pdd_gr_s
        else:
            scale_init = max(1.0, 9.0 * E_gr_s * E_gr_s)

            def init_res(vec: np.ndarray) -> np.ndarray:
                e_v, e1_v, pdd_v = float(vec[0]), float(vec[1]), float(vec[2])
                if e_v <= 0.0:
                    raise ValueError("non-positive E")
                _, e2_g, e3_g, _, pddd_g = _gr_fluid_scalar_higher_derivs(
                    e_v, pi_mr_s, dpi_mr_s, d2pi_mr_s, 0.0, v_s, vp_s, vpp_s
                )
                r = eval_frw_gfe_5mode(
                    e_v, e1_v, e2_g, e3_g, beta_tilde,
                    Omega_bg=om_mr_s, Pi_bg=pi_mr_s,
                    phi=phi_start, phi_dot=0.0, phi_ddot=pdd_v, phi_dddot=pddd_g,
                    v_val=v_s, v_p=vp_s, v_pp=vpp_s, v_ppp=vppp_s,
                    has_scalar=True,
                )
                return np.array(
                    [r["E_00"] / scale_init, r["E_ii"] / scale_init, r["eom_phi"] / max(1.0, E_gr_s)],
                    dtype=float,
                )

            sol_i = _newton_small(
                init_res, np.array([E_gr_s, e1_gr_s, pdd_gr_s], dtype=float), tol=1e-12, max_iter=25
            )
            E_init, E1_init, pdd_init = float(sol_i[0]), float(sol_i[1]), float(sol_i[2])

        def _solve_step(N: float, state_y: np.ndarray, guess: tuple[float, float]) -> tuple[float, float, dict]:
            ln_e, ph, phd = float(state_y[0]), float(state_y[1]), float(state_y[2])
            E_v = float(np.exp(ln_e))
            om_mr, pi_mr, dpi_mr, d2pi_mr = ctx.eval_at_N(N)
            vv, vp, vpp, vppp = _scalar_potential(
                ph, potential=potential, v0=v0_cur, slope=slope, m_over_H0=m_over_H0
            )
            e1_g, e2_g, e3_g, pdd_g, pddd_g = _gr_fluid_scalar_higher_derivs(
                E_v, pi_mr, dpi_mr, d2pi_mr, phd, vv, vp, vpp
            )

            if beta_tilde == 0.0:
                rec = eval_frw_gfe_5mode(
                    E_v, e1_g, e2_g, e3_g, 0.0,
                    Omega_bg=om_mr, Pi_bg=pi_mr,
                    phi=ph, phi_dot=phd, phi_ddot=pdd_g, phi_dddot=pddd_g,
                    v_val=vv, v_p=vp, v_pp=vpp, v_ppp=vppp,
                    has_scalar=True,
                )
                return e1_g, pdd_g, rec

            scale_eq = max(1.0, 9.0 * E_v * E_v)
            scale_eom = max(1.0, E_v * E_v)

            def res2(vec: np.ndarray) -> np.ndarray:
                r = eval_frw_gfe_5mode(
                    E_v, float(vec[0]), e2_g, e3_g, beta_tilde,
                    Omega_bg=om_mr, Pi_bg=pi_mr,
                    phi=ph, phi_dot=phd, phi_ddot=float(vec[1]), phi_dddot=pddd_g,
                    v_val=vv, v_p=vp, v_pp=vpp, v_ppp=vppp,
                    has_scalar=True,
                )
                return np.array([r["E_ii"] / scale_eq, r["eom_phi"] / scale_eom], dtype=float)

            try:
                sol = _newton_small(res2, np.array(guess, dtype=float), tol=1e-12, max_iter=15)
            except ValueError:
                sol = _newton_small(res2, np.array([e1_g, pdd_g], dtype=float), tol=1e-12, max_iter=20)
            e1_s, pdd_s = float(sol[0]), float(sol[1])
            rec = eval_frw_gfe_5mode(
                E_v, e1_s, e2_g, e3_g, beta_tilde,
                Omega_bg=om_mr, Pi_bg=pi_mr,
                phi=ph, phi_dot=phd, phi_ddot=pdd_s, phi_dddot=pddd_g,
                v_val=vv, v_p=vp, v_pp=vpp, v_ppp=vppp,
                has_scalar=True,
            )
            if float(np.min(1.0 - rec["u"])) <= domain_margin:
                raise ValueError(
                    f"domain_boundary: min(1 - u_k) = {float(np.min(1.0 - rec['u'])):.6g} "
                    f"<= {domain_margin} at z={np.expm1(-N):.4f}"
                )
            return e1_s, pdd_s, rec

        y = np.array([np.log(E_init), phi_start, 0.0], dtype=float)
        guess_cur = (E1_init, pdd_init)

        if record_all:
            E_arr = np.empty(n_pts, dtype=float)
            E1_arr = np.empty(n_pts, dtype=float)
            phi_arr = np.empty(n_pts, dtype=float)
            phid_arr = np.empty(n_pts, dtype=float)
            E00_arr = np.empty(n_pts, dtype=float)
            Eii_arr = np.empty(n_pts, dtype=float)
            eom_arr = np.empty(n_pts, dtype=float)
            lam_arr = np.empty(n_pts, dtype=float)
            lamd_arr = np.empty(n_pts, dtype=float)
            u_arr = np.empty((n_pts, 5), dtype=float)

        for i in range(n_pts - 1):
            N = float(N_grid[i])
            dN = float(N_grid[i + 1] - N)
            E_i = float(np.exp(y[0]))

            e1_1, pdd_1, rec_i = _solve_step(N, y, guess_cur)
            if record_all:
                E_arr[i] = E_i
                E1_arr[i] = e1_1
                phi_arr[i] = y[1]
                phid_arr[i] = y[2]
                E00_arr[i] = rec_i["E_00"]
                Eii_arr[i] = rec_i["E_ii"]
                eom_arr[i] = rec_i["eom_phi"]
                lam_arr[i] = rec_i["lambda_G"]
                lamd_arr[i] = rec_i["lambda_G_dot"]
                u_arr[i] = rec_i["u"]

            k1 = np.array([e1_1 / (E_i * E_i), y[2] / E_i, pdd_1 / E_i], dtype=float)
            y2 = y + 0.5 * dN * k1
            E_2 = float(np.exp(y2[0]))
            e1_2, pdd_2, _ = _solve_step(N + 0.5 * dN, y2, (e1_1, pdd_1))
            k2 = np.array([e1_2 / (E_2 * E_2), y2[2] / E_2, pdd_2 / E_2], dtype=float)

            y3 = y + 0.5 * dN * k2
            E_3 = float(np.exp(y3[0]))
            e1_3, pdd_3, _ = _solve_step(N + 0.5 * dN, y3, (e1_2, pdd_2))
            k3 = np.array([e1_3 / (E_3 * E_3), y3[2] / E_3, pdd_3 / E_3], dtype=float)

            y4 = y + dN * k3
            E_4 = float(np.exp(y4[0]))
            e1_4, pdd_4, _ = _solve_step(N + dN, y4, (e1_3, pdd_3))
            k4 = np.array([e1_4 / (E_4 * E_4), y4[2] / E_4, pdd_4 / E_4], dtype=float)

            y = y + (dN / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not np.all(np.isfinite(y)) or y[0] > 40.0 or y[0] < -20.0:
                raise ValueError(f"M3 scalar trajectory diverged at z={np.expm1(-N_grid[i + 1]):.4f}")
            guess_cur = (e1_4, pdd_4)

        E_end = float(np.exp(y[0]))
        if not record_all:
            return E_end - 1.0

        e1_end, _, rec_end = _solve_step(0.0, y, guess_cur)
        E_arr[-1] = E_end
        E1_arr[-1] = e1_end
        phi_arr[-1] = y[1]
        phid_arr[-1] = y[2]
        E00_arr[-1] = rec_end["E_00"]
        Eii_arr[-1] = rec_end["E_ii"]
        eom_arr[-1] = rec_end["eom_phi"]
        lam_arr[-1] = rec_end["lambda_G"]
        lamd_arr[-1] = rec_end["lambda_G_dot"]
        u_arr[-1] = rec_end["u"]
        return (E_arr, E1_arr, phi_arr, phid_arr, E00_arr, Eii_arr, eom_arr, lam_arr, lamd_arr, u_arr)

    # 2. Shoot scale_param so E(z = 0) == 1.0.
    om_mr_0, _, _, _ = ctx.eval_at_N(0.0)
    om_de_target = max(1e-4, 1.0 - om_mr_0)
    if potential == "exponential":
        p_guess = om_de_target * (1.0 + 0.1 * slope * slope)
        lo_cand = max(1e-5, 0.2 * om_de_target)
        hi_cand = max(2.5 * p_guess, 2.0)
    else:
        p_guess = float(np.sqrt(6.0 * om_de_target) / m_over_H0)
        lo_cand = 0.2 * p_guess
        hi_cand = 4.0 * p_guess

    try:
        # Bracket E(0) - 1 = 0 cleanly.
        f_lo = _run_forward(lo_cand, record_all=False)
        for _ in range(10):
            if f_lo < 0.0:
                break
            lo_cand *= 0.4
            f_lo = _run_forward(lo_cand, record_all=False)
        f_hi = _run_forward(hi_cand, record_all=False)
        for _ in range(10):
            if f_hi > 0.0:
                break
            hi_cand *= 1.8
            f_hi = _run_forward(hi_cand, record_all=False)
        if f_lo * f_hi > 0.0:
            raise ValueError(
                f"shooting bracket failed: f({lo_cand:.4g})={f_lo:.3e}, f({hi_cand:.4g})={f_hi:.3e}"
            )
        scale_sol = float(brentq(lambda s: _run_forward(s, record_all=False), lo_cand, hi_cand, xtol=1e-9, rtol=1e-9))
        arrays = _run_forward(scale_sol, record_all=True)
    except ValueError as exc:
        return _inadmissible_result(
            "M3_GfE_scalar",
            str(exc),
            H0,
            Omega_m,
            ctx.Omega_r_today,
            0.0,
            beta_tilde,
            z_max,
            extra={"potential": potential, "slope": slope, "m_over_H0": m_over_H0},
        )

    E_f, E1_f, phi_f, phid_f, E00_f, Eii_f, eom_f, lam_f, lamd_f, u_f = arrays
    # Reverse to increasing z = 0 .. z_start, then slice to z <= z_max if z_init > z_max.
    z_all = np.expm1(-N_grid[::-1])
    E_all = E_f[::-1]
    E1_all = E1_f[::-1]
    phi_all = phi_f[::-1]
    phid_all = phid_f[::-1]
    E00_all = E00_f[::-1]
    Eii_all = Eii_f[::-1]
    eom_all = eom_f[::-1]
    lam_all = lam_f[::-1]
    lamd_all = lamd_f[::-1]
    u_all = u_f[::-1]

    keep = z_all <= z_max + 1e-10
    z_grid = z_all[keep]
    E_grid = E_all[keep]
    E1_grid = E1_all[keep]
    E00_grid = E00_all[keep]
    Eii_grid = Eii_all[keep]
    lam_grid = lam_all[keep]
    lamd_grid = lamd_all[keep]
    u_grid = u_all[keep]

    min_omu = float(np.min(1.0 - u_all))
    H_fn = _build_interpolated_H(z_all, E_all, H0, ctx, om_de_target)
    w_eff, w_de, w_lam = _compute_eos_arrays(z_grid, E_grid, E1_grid, ctx, lam_grid, lamd_grid)

    extra_info = {
        "potential": potential,
        "slope": float(slope),
        "m_over_H0": float(m_over_H0),
        "scale_param": scale_sol,
        "z_init": z_start,
        "phi": phi_all[keep],
        "phi_dot": phid_all[keep],
        "max_abs_eom_phi": float(np.max(np.abs(eom_all))),
    }
    return CosmoBackground(
        model="M3_GfE_scalar",
        admissible=True,
        reason="",
        H0=float(H0),
        Omega_m=float(Omega_m),
        Omega_r=float(ctx.Omega_r_today),
        Omega_Lambda=0.0,
        beta_tilde=float(beta_tilde),
        z_max=float(z_max),
        z_grid=z_grid,
        E_grid=E_grid,
        E_dot_grid=E1_grid,
        H_of_z=H_fn,
        w_eff=w_eff,
        w_de=w_de,
        lambda_G=lam_grid,
        w_lambda=w_lam,
        u_grid=u_grid,
        min_one_minus_u=min_omu,
        E_00=E00_grid,
        E_ii=Eii_grid,
        max_abs_E_00=float(np.max(np.abs(E00_grid))),
        max_abs_E_ii=float(np.max(np.abs(Eii_grid))),
        extra=extra_info,
    )
