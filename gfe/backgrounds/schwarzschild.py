"""Schwarzschild background: metric, Riemann components, and the Delta operator.

Phase 1-2. The closed-form reference results live in
tests/test_area_law_reference.py; this module will compute them from the metric.
"""

from __future__ import annotations

import numpy as np

__all__ = ["schwarzschild_metric", "riemann_components_p2", "delta_bivector_eigs"]


def schwarzschild_metric(r: float, Rs: float, theta: float = np.pi / 2) -> np.ndarray:
    """ds^2 = -(1 - Rs/r) dt^2 + (1 - Rs/r)^{-1} dr^2 + r^2 dOmega^2  ([P2] Eq. 28).

    Returns the covariant metric in (t, r, theta, phi) coordinates.

    The angular part is r^2 dOmega^2 = r^2 dtheta^2 + r^2 sin^2(theta) dphi^2, so
    g_phiphi = r^2 sin^2(theta). Dropping the sin^2 factor (as an earlier version
    of this function did) breaks R_{theta theta} = R_{phi phi} = 0 by exactly
    -1 for r in geometric units, and the metric is then not Einstein at all.
    Verified by ``test_schwarzschild_is_ricci_flat``.
    """
    f = 1.0 - Rs / r
    nr = 1.0 / f
    return np.diag([-f, nr, r**2, r**2 * np.sin(theta) ** 2])


def riemann_components_p2(r: float, Rs: float) -> dict:
    """The nonzero R^rho_sigma_mu_nu of Schwarzschild, as listed in [P2] Eq. 33.

    Values are the mixed-index components:
        R_trtr = R_thphthph = Rs/r^3
        R_tthtth = R_tphtph = R_rthrth = R_rphrph = -Rs/(2 r^3)
    """
    a = Rs / r**3
    return {
        ("t", "r", "t", "r"): a,
        ("theta", "phi", "theta", "phi"): a,
        ("t", "theta", "t", "theta"): -a / 2.0,
        ("t", "phi", "t", "phi"): -a / 2.0,
        ("r", "theta", "r", "theta"): -a / 2.0,
        ("r", "phi", "r", "phi"): -a / 2.0,
    }


def delta_bivector_eigs(r: float, Rs: float, beta_G: float) -> np.ndarray:
    """The six eigenvalues of Delta = I - beta_G R  ([P2] Eq. 32-34).

    Two modes (1 - 2x), four modes (1 + x), x = beta_G Rs/r^3.
    Raising this es to (possibly larger) corrections.
    """
    x = beta_G * Rs / r**3
    return np.array([1.0 - 2.0 * x] * 2 + [1.0 + x] * 4)
