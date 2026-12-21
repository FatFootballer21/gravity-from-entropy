"""Flat-FRW cosmological distance, sound-horizon, and CMB prior calculations.

All distances are returned in Mpc and Hubble rates H(z) are expected in
km s^-1 Mpc^-1.  Every integration routine accepts an arbitrary vectorized
callable ``H_of_z(z) -> H(z)`` so that both standard baselines (flat LCDM,
CPL w0waCDM) and numerical Gravity-from-Entropy (GfE) expansion histories
can be evaluated through the exact same pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np

# Exact SI speed of light in km/s.
C_KM_S: float = 299792.458

# Standard CMB monopole temperature (Fixsen 2009) in Kelvin.
T_CMB_DEFAULT: float = 2.7255

# Standard effective number of relativistic neutrino species (Planck 2018 / DESI).
N_EFF_DEFAULT: float = 3.044

# Standard minimal normal-hierarchy sum of neutrino masses in eV.
SUM_MNU_DEFAULT: float = 0.06

# Exact Stefan-Boltzmann photon physical density omega_gamma = Omega_gamma * h^2
# at T_CMB = 2.7255 K:
#   rho_gamma = (pi^2 / 15) * (k_B T)^4 / (hbar^3 c^5),
#   rho_crit / h^2 = 3 (100 km/s/Mpc)^2 / (8 pi G).
OMEGA_GAMMA_H2_REF: float = 2.47282e-5

# Relativistic single-neutrino factor (7/8) * (4/11)^(4/3).
_NEUTRINO_REL_FACTOR: float = (7.0 / 8.0) * (4.0 / 11.0) ** (4.0 / 3.0)

# Boltzmann constant in eV/K.
_K_B_EV_PER_K: float = 8.617333262e-5

# Normalization constant 120 / (7 pi^4) for the Fermi-Dirac energy integral.
_FD_NORM: float = 120.0 / (7.0 * np.pi**4)


@lru_cache(maxsize=16)
def _leggauss_cached(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached Gauss-Legendre nodes and weights on [-1, 1]."""
    nodes, weights = np.polynomial.legendre.leggauss(n)
    return nodes, weights


@lru_cache(maxsize=4)
def _laggauss_cached(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached Gauss-Laguerre nodes and weights on [0, inf)."""
    nodes, weights = np.polynomial.laguerre.laggauss(n)
    return nodes, weights


def omega_gamma_h2(T_cmb: float = T_CMB_DEFAULT) -> float:
    """Physical photon density parameter Omega_gamma * h^2."""
    return OMEGA_GAMMA_H2_REF * (T_cmb / T_CMB_DEFAULT) ** 4


def omega_radiation(
    H0: float,
    T_cmb: float = T_CMB_DEFAULT,
    N_eff: float = N_EFF_DEFAULT,
) -> float:
    """Total massless radiation density parameter Omega_r = Omega_gamma (1 + 0.2271 N_eff)."""
    h = H0 / 100.0
    w_r = omega_gamma_h2(T_cmb) * (1.0 + _NEUTRINO_REL_FACTOR * N_eff)
    return float(w_r / (h * h))


def _fermi_dirac_ratio(y: np.ndarray) -> np.ndarray:
    """Return rho_nu(y) / rho_nu_rel for dimensionless mass y = m_nu * a / (k_B T_nu0).

    Evaluates
        f(y) = (120 / (7 pi^4)) * int_0^inf [q^2 sqrt(q^2 + y^2) / (e^q + 1)] dq
    using 32-point Gauss-Laguerre quadrature (exact to < 1e-12 for all y >= 0).
    """
    y_arr = np.asarray(y, dtype=float)
    q, w = _laggauss_cached(32)
    # Rewrite 1 / (e^q + 1) = e^{-q} / (1 + e^{-q}) so Gauss-Laguerre weight e^{-q} cancels.
    base_w = w * (q * q) / (1.0 + np.exp(-q))  # shape (32,)
    # Broadcast over y_arr.
    energy = np.hypot(q[(None,) * y_arr.ndim + (slice(None),)], y_arr[..., None])
    return _FD_NORM * np.tensordot(energy, base_w, axes=([-1], [0]))


def _massive_neutrino_omega_h2(
    a: np.ndarray,
    sum_mnu: float,
    T_cmb: float = T_CMB_DEFAULT,
    N_eff: float = N_EFF_DEFAULT,
    n_massive: int = 1,
) -> tuple[np.ndarray, float]:
    """Return (omega_rad_plus_nu_h2(a), omega_nu_today_h2) for massive neutrinos.

    Models ``n_massive`` degenerate massive species (sum_mnu / n_massive each)
    plus ``N_eff - n_massive * (N_eff / 3)`` massless neutrino degrees of freedom,
    matching the standard Planck 2018 / DESI baseline (1 massive species of
    0.06 eV, N_eff = 3.044).
    """
    w_gamma = omega_gamma_h2(T_cmb)
    if sum_mnu <= 0.0 or n_massive <= 0:
        w_r_tot = w_gamma * (1.0 + _NEUTRINO_REL_FACTOR * N_eff)
        return w_r_tot / np.power(a, 4), 0.0

    # Effective single-species neutrino temperature incorporating the (N_eff/3)^(1/4)
    # non-instantaneous decoupling factor used in CAMB/CLASS.
    g_nu_per_species = N_eff / 3.0
    T_nu0_K = (4.0 / 11.0) ** (1.0 / 3.0) * (g_nu_per_species ** 0.25) * T_cmb
    m_single = sum_mnu / n_massive
    y0 = m_single / (_K_B_EV_PER_K * T_nu0_K)

    w_nu_rel_1 = w_gamma * _NEUTRINO_REL_FACTOR * g_nu_per_species
    w_massless_tot = w_gamma + w_nu_rel_1 * (3.0 - n_massive)

    f_today = float(_fermi_dirac_ratio(np.asarray(y0)))
    w_nu_today = n_massive * w_nu_rel_1 * f_today

    y_a = y0 * a
    f_a = _fermi_dirac_ratio(y_a)
    w_total_a = (w_massless_tot + n_massive * w_nu_rel_1 * f_a) / np.power(a, 4)
    return w_total_a, w_nu_today


def flat_lcdm_H(
    z: float | np.ndarray,
    H0: float,
    Omega_m: float,
    *,
    T_cmb: float = T_CMB_DEFAULT,
    N_eff: float = N_EFF_DEFAULT,
    sum_mnu: float = SUM_MNU_DEFAULT,
    include_radiation: bool = True,
) -> float | np.ndarray:
    """Flat LCDM Hubble parameter H(z) in km s^-1 Mpc^-1.

    ``Omega_m`` is the total non-relativistic matter density today (CDM + baryons
    + massive neutrinos).  When ``include_radiation=True`` and ``sum_mnu > 0``,
    the massive neutrino species transitions smoothly from relativistic at high z
    to non-relativistic today, so ``Omega_cb = Omega_m - Omega_nu(z=0)`` scales
    as (1+z)^3 while the massive neutrino obeys the exact Fermi-Dirac integral.
    """
    scalar = np.ndim(z) == 0
    z_arr = np.atleast_1d(np.asarray(z, dtype=float))
    zp1 = 1.0 + z_arr
    if not include_radiation:
        Omega_L = 1.0 - Omega_m
        E2 = Omega_m * zp1**3 + Omega_L
    else:
        h2 = (H0 / 100.0) ** 2
        a = 1.0 / zp1
        w_rnu_a, w_nu0 = _massive_neutrino_omega_h2(
            a, sum_mnu=sum_mnu, T_cmb=T_cmb, N_eff=N_eff
        )
        w_rnu_0, _ = _massive_neutrino_omega_h2(
            np.asarray([1.0]), sum_mnu=sum_mnu, T_cmb=T_cmb, N_eff=N_eff
        )
        Omega_cb = Omega_m - w_nu0 / h2
        Omega_L = 1.0 - Omega_cb - float(w_rnu_0[0]) / h2
        E2 = w_rnu_a / h2 + Omega_cb * zp1**3 + Omega_L
    H = H0 * np.sqrt(E2)
    return float(H[0]) if scalar else H


def flat_cpl_H(
    z: float | np.ndarray,
    H0: float,
    Omega_m: float,
    w0: float,
    wa: float,
    *,
    T_cmb: float = T_CMB_DEFAULT,
    N_eff: float = N_EFF_DEFAULT,
    sum_mnu: float = SUM_MNU_DEFAULT,
    include_radiation: bool = True,
) -> float | np.ndarray:
    """Flat CPL (w0-wa) CDM Hubble parameter H(z) in km s^-1 Mpc^-1.

    Uses w(a) = w0 + wa * (1 - a), giving dark-energy scaling
        rho_DE(z) / rho_DE(0) = (1 + z)^(3 (1 + w0 + wa)) * exp(-3 wa z / (1 + z)).
    """
    scalar = np.ndim(z) == 0
    z_arr = np.atleast_1d(np.asarray(z, dtype=float))
    zp1 = 1.0 + z_arr
    # Compute f_DE in log space to avoid overflow at high z when w0 + wa is large.
    log_f_de = 3.0 * (1.0 + w0 + wa) * np.log(zp1) - 3.0 * wa * (z_arr / zp1)
    # Clip extreme negative exponents for safe underflow (zero RuntimeWarning).
    f_de = np.where(log_f_de < -700.0, 0.0, np.exp(np.clip(log_f_de, -700.0, 700.0)))

    if not include_radiation:
        Omega_de = 1.0 - Omega_m
        E2 = Omega_m * zp1**3 + Omega_de * f_de
    else:
        h2 = (H0 / 100.0) ** 2
        a = 1.0 / zp1
        w_rnu_a, w_nu0 = _massive_neutrino_omega_h2(
            a, sum_mnu=sum_mnu, T_cmb=T_cmb, N_eff=N_eff
        )
        w_rnu_0, _ = _massive_neutrino_omega_h2(
            np.asarray([1.0]), sum_mnu=sum_mnu, T_cmb=T_cmb, N_eff=N_eff
        )
        Omega_cb = Omega_m - w_nu0 / h2
        Omega_de = 1.0 - Omega_cb - float(w_rnu_0[0]) / h2
        E2 = w_rnu_a / h2 + Omega_cb * zp1**3 + Omega_de * f_de
    if np.any(E2 <= 0.0):
        raise ValueError("Non-positive E(z)^2 encountered in flat_cpl_H.")
    H = H0 * np.sqrt(E2)
    return float(H[0]) if scalar else H


def comoving_distance(
    z: float | np.ndarray,
    H_of_z: Callable[[np.ndarray], np.ndarray],
    *,
    max_dln1pz: float = 0.15,
    n_gl: int = 10,
) -> float | np.ndarray:
    """Line-of-sight / transverse comoving distance D_M(z) in Mpc (flat FRW).

    Evaluates
        D_M(z) = int_0^z [c / H(z')] dz'
    using vectorized composite Gauss-Legendre quadrature over sorted target
    redshifts subdivided whenever Delta ln(1+z) > ``max_dln1pz``.  Achieves
    < 1e-13 relative accuracy while running in a single vectorized call to
    ``H_of_z`` even for O(2000) supernova redshifts.
    """
    scalar = np.ndim(z) == 0
    z_in = np.asarray(z, dtype=float)
    orig_shape = z_in.shape
    z_flat = z_in.ravel()

    if z_flat.size == 0:
        return np.empty(orig_shape, dtype=float)
    if np.any(z_flat < 0.0):
        raise ValueError("Redshift z must be non-negative.")

    # Deduplicate and sort positive target redshifts; prepend 0.0.
    z_unique, inv_idx = np.unique(z_flat, return_inverse=True)
    if z_unique[-1] == 0.0:
        out = np.zeros_like(z_flat, dtype=float)
        return 0.0 if scalar else out.reshape(orig_shape)

    # Build monotonic grid starting at 0.0 that includes all unique target z's
    # plus intermediate log(1+z) breakpoints on any wide gap.
    if z_unique[0] == 0.0:
        anchors = z_unique
        anchor_target_offset = 0
    else:
        anchors = np.concatenate(([0.0], z_unique))
        anchor_target_offset = 1

    log_anchors = np.log1p(anchors)
    dlog = np.diff(log_anchors)
    n_sub = np.maximum(1, np.ceil(dlog / max_dln1pz).astype(int))

    # Fast path when no subdivision is needed (e.g. dense SN samples).
    if np.all(n_sub == 1):
        grid = anchors
        target_grid_idx = np.arange(anchor_target_offset, anchors.size)
    else:
        pieces: list[np.ndarray] = [np.array([0.0])]
        target_positions = np.empty(anchors.size, dtype=int)
        target_positions[0] = 0
        cursor = 0
        for i, m in enumerate(n_sub):
            if m == 1:
                pieces.append(np.array([anchors[i + 1]]))
                cursor += 1
            else:
                sub_log = np.linspace(log_anchors[i], log_anchors[i + 1], m + 1)[1:]
                sub_z = np.expm1(sub_log)
                sub_z[-1] = anchors[i + 1]
                pieces.append(sub_z)
                cursor += m
            target_positions[i + 1] = cursor
        grid = np.concatenate(pieces)
        target_grid_idx = target_positions[anchor_target_offset:]

    # Vectorized Gauss-Legendre integration across all panels [grid[k], grid[k+1]].
    gl_x, gl_w = _leggauss_cached(n_gl)
    a = grid[:-1]
    b = grid[1:]
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    # Nodes shape: (n_panels, n_gl)
    z_nodes = mid[:, None] + half[:, None] * gl_x[None, :]
    H_vals = np.asarray(H_of_z(z_nodes.ravel()), dtype=float).reshape(z_nodes.shape)
    if np.any(H_vals <= 0.0) or not np.all(np.isfinite(H_vals)):
        raise ValueError("H_of_z returned non-positive or non-finite values.")

    integrand = C_KM_S / H_vals
    panel_integrals = half * (integrand @ gl_w)

    cum = np.empty(grid.size, dtype=float)
    cum[0] = 0.0
    np.cumsum(panel_integrals, out=cum[1:])

    dm_unique = cum[target_grid_idx]
    out = dm_unique[inv_idx].reshape(orig_shape)
    return float(out.item()) if scalar else out


def hubble_distance(
    z: float | np.ndarray,
    H_of_z: Callable[[np.ndarray], np.ndarray],
) -> float | np.ndarray:
    """Hubble distance D_H(z) = c / H(z) in Mpc."""
    scalar = np.ndim(z) == 0
    z_arr = np.atleast_1d(np.asarray(z, dtype=float))
    H_vals = np.asarray(H_of_z(z_arr), dtype=float)
    if np.any(H_vals <= 0.0) or not np.all(np.isfinite(H_vals)):
        raise ValueError("H_of_z returned non-positive or non-finite values.")
    dh = C_KM_S / H_vals
    return float(dh[0]) if scalar else dh.reshape(np.asarray(z).shape)


def volume_distance(
    z: float | np.ndarray,
    H_of_z: Callable[[np.ndarray], np.ndarray],
) -> float | np.ndarray:
    """Angle-averaged BAO distance D_V(z) = [z D_M(z)^2 D_H(z)]^(1/3) in Mpc."""
    scalar = np.ndim(z) == 0
    z_arr = np.asarray(z, dtype=float)
    dm = np.asarray(comoving_distance(z_arr, H_of_z), dtype=float)
    dh = np.asarray(hubble_distance(z_arr, H_of_z), dtype=float)
    dv = np.cbrt(z_arr * dm * dm * dh)
    return float(dv.item()) if scalar else dv


def angular_diameter_distance(
    z: float | np.ndarray,
    H_of_z: Callable[[np.ndarray], np.ndarray],
) -> float | np.ndarray:
    """Angular diameter distance D_A(z) = D_M(z) / (1 + z) in Mpc."""
    scalar = np.ndim(z) == 0
    z_arr = np.asarray(z, dtype=float)
    dm = np.asarray(comoving_distance(z_arr, H_of_z), dtype=float)
    da = dm / (1.0 + z_arr)
    return float(da.item()) if scalar else da


def luminosity_distance(
    z: float | np.ndarray,
    H_of_z: Callable[[np.ndarray], np.ndarray],
    z_hel: float | np.ndarray | None = None,
) -> float | np.ndarray:
    """Luminosity distance D_L = (1 + z_hel) D_M(z) in Mpc.

    Supports separate Hubble-diagram/CMB-frame redshift ``z`` and heliocentric
    redshift ``z_hel`` as required by Pantheon+ and DES-Y5 SN Ia likelihoods.
    """
    scalar = np.ndim(z) == 0 and (z_hel is None or np.ndim(z_hel) == 0)
    z_arr = np.asarray(z, dtype=float)
    z_h = z_arr if z_hel is None else np.asarray(z_hel, dtype=float)
    dm = np.asarray(comoving_distance(z_arr, H_of_z), dtype=float)
    dl = (1.0 + z_h) * dm
    return float(dl.item()) if scalar else dl


def distance_modulus(
    z: float | np.ndarray,
    H_of_z: Callable[[np.ndarray], np.ndarray],
    z_hel: float | np.ndarray | None = None,
) -> float | np.ndarray:
    """Distance modulus mu(z) = 5 log10(D_L / Mpc) + 25."""
    scalar = np.ndim(z) == 0 and (z_hel is None or np.ndim(z_hel) == 0)
    dl = np.asarray(luminosity_distance(z, H_of_z, z_hel=z_hel), dtype=float)
    if np.any(dl <= 0.0):
        raise ValueError("Luminosity distance must be positive to compute mu.")
    mu = 5.0 * np.log10(dl) + 25.0
    return float(mu.item()) if scalar else mu


def z_star_hu_sugiyama(omega_m: float, omega_b: float) -> float:
    """Photon decoupling redshift z_* from Hu & Sugiyama (1996), Appendix E."""
    g1 = 0.0783 * (omega_b ** -0.238) / (1.0 + 39.5 * (omega_b ** 0.763))
    g2 = 0.560 / (1.0 + 21.1 * (omega_b ** 1.81))
    return float(
        1048.0 * (1.0 + 0.00124 * (omega_b ** -0.738)) * (1.0 + g1 * (omega_m ** g2))
    )


def z_star_recfast(omega_m: float, omega_b: float) -> float:
    """RECFAST/HyRec-calibrated photon decoupling redshift z_*.

    Applies the -1.99 calibration offset between Hu & Sugiyama (1996) and
    modern RECFAST/HyRec recombination (matches Planck 2018 CAMB z_* = 1089.92).
    """
    return z_star_hu_sugiyama(omega_m, omega_b) - 1.99


def z_drag_eisenstein_hu(omega_m: float, omega_b: float) -> float:
    """Baryon drag epoch redshift z_d from Eisenstein & Hu (1998), Eq. (4)."""
    b1 = 0.313 * (omega_m ** -0.419) * (1.0 + 0.607 * (omega_m ** 0.674))
    b2 = 0.238 * (omega_m ** 0.223)
    return float(
        1291.0
        * (omega_m ** 0.251)
        / (1.0 + 0.659 * (omega_m ** 0.828))
        * (1.0 + b1 * (omega_b ** b2))
    )


def z_drag_aizpuru(omega_m: float, omega_b: float) -> float:
    """Modern CLASS/HyRec-calibrated baryon drag redshift z_d.

    From Aizpuru, Arjona & Nesseris (2021), Phys. Rev. D 104, 043521
    (arXiv:2106.00428, Eq. 9).  Matches Planck 2018 CAMB z_d = 1059.94 to
    < 0.005% (unlike Eisenstein & Hu 1998, which underestimates z_d by ~3.7%
    and overestimates r_d by ~2.5%).
    """
    return float(
        (
            1.0
            + 428.169 * (omega_b ** 0.256459) * (omega_m ** 0.616388)
            + 925.56 * (omega_m ** 0.751615)
        )
        / (omega_m ** 0.714129)
    )


def sound_horizon(
    z_min: float,
    H_of_z: Callable[[np.ndarray], np.ndarray],
    omega_b: float,
    *,
    T_cmb: float = T_CMB_DEFAULT,
    n_panels: int = 8,
    n_gl: int = 16,
    rb_convention: str = "exact",
) -> float:
    """Comoving baryon-photon sound horizon r_s(z_min) in Mpc.

    Integrates in scale factor a in [0, 1 / (1 + z_min)]:
        r_s(z_min) = int_0^{a_max} c / [sqrt(3 (1 + R_b a)) * a^2 H(1/a - 1)] da
    where a^2 H(a) approaches a finite radiation-dominated constant as a -> 0.
    """
    if z_min <= 0.0:
        raise ValueError("z_min must be positive for sound_horizon.")
    if rb_convention == "exact":
        Rb_bar = 3.0 * omega_b / (4.0 * omega_gamma_h2(T_cmb))
    elif rb_convention == "chw2019":
        Rb_bar = 31500.0 * omega_b * (T_cmb / 2.7) ** (-4)
    else:
        raise ValueError(f"Unknown rb_convention: {rb_convention!r}")

    a_max = 1.0 / (1.0 + z_min)
    edges = np.linspace(0.0, a_max, n_panels + 1)
    gl_x, gl_w = _leggauss_cached(n_gl)
    mid = 0.5 * (edges[:-1] + edges[1:])
    half = 0.5 * (edges[1:] - edges[:-1])
    a_nodes = mid[:, None] + half[:, None] * gl_x[None, :]
    z_nodes = (1.0 / a_nodes) - 1.0

    H_vals = np.asarray(H_of_z(z_nodes.ravel()), dtype=float).reshape(a_nodes.shape)
    if np.any(H_vals <= 0.0) or not np.all(np.isfinite(H_vals)):
        raise ValueError("H_of_z returned non-positive or non-finite values in sound_horizon.")

    denom = np.sqrt(3.0 * (1.0 + Rb_bar * a_nodes)) * (a_nodes * a_nodes) * H_vals
    integrand = C_KM_S / denom
    return float(np.sum(half * (integrand @ gl_w)))


def sound_horizon_drag(
    H_of_z: Callable[[np.ndarray], np.ndarray],
    H0: float,
    Omega_m: float,
    omega_b: float,
    *,
    T_cmb: float = T_CMB_DEFAULT,
    zd_method: str = "aizpuru",
) -> float:
    """Comoving sound horizon at the baryon drag epoch r_d = r_s(z_d) in Mpc."""
    h = H0 / 100.0
    omega_m = Omega_m * h * h
    if zd_method == "aizpuru":
        z_d = z_drag_aizpuru(omega_m, omega_b)
    elif zd_method == "eisenstein_hu":
        z_d = z_drag_eisenstein_hu(omega_m, omega_b)
    else:
        raise ValueError(f"Unknown zd_method: {zd_method!r}")
    return sound_horizon(z_d, H_of_z, omega_b, T_cmb=T_cmb, rb_convention="exact")


@dataclass(frozen=True)
class CMBPriorsResult:
    """Predicted CMB compressed distance observables at photon decoupling."""

    R: float
    l_A: float
    omega_b: float
    z_star: float
    r_s_star: float
    D_M_star: float
    theta_star_100: float


def cmb_distance_priors(
    H_of_z: Callable[[np.ndarray], np.ndarray],
    H0: float,
    Omega_m: float,
    omega_b: float,
    *,
    T_cmb: float = T_CMB_DEFAULT,
    z_star_method: str = "recfast",
    rb_convention: str = "exact",
) -> CMBPriorsResult:
    """Compute CMB shift parameter R, acoustic scale l_A, and 100*theta_* at z_*.

    Definitions:
        R = sqrt(Omega_m) * (H0 / c) * D_M(z_*)
        l_A = pi * D_M(z_*) / r_s(z_*)
        100 * theta_* = 100 * r_s(z_*) / D_M(z_*)
    """
    h = H0 / 100.0
    omega_m = Omega_m * h * h
    if z_star_method == "recfast":
        z_s = z_star_recfast(omega_m, omega_b)
    elif z_star_method == "hu_sugiyama":
        z_s = z_star_hu_sugiyama(omega_m, omega_b)
    else:
        raise ValueError(f"Unknown z_star_method: {z_star_method!r}")

    D_M_s = float(comoving_distance(z_s, H_of_z))
    r_s_s = sound_horizon(z_s, H_of_z, omega_b, T_cmb=T_cmb, rb_convention=rb_convention)
    R = float(np.sqrt(Omega_m) * (H0 / C_KM_S) * D_M_s)
    l_A = float(np.pi * D_M_s / r_s_s)
    theta_100 = float(100.0 * r_s_s / D_M_s)
    return CMBPriorsResult(
        R=R,
        l_A=l_A,
        omega_b=float(omega_b),
        z_star=z_s,
        r_s_star=r_s_s,
        D_M_star=D_M_s,
        theta_star_100=theta_100,
    )
