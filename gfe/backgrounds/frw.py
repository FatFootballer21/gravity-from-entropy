"""Friedmann-Robertson-Walker background. Gate C.

Target reference: [P4] arXiv:2509.23987 (Thattarampilly & Zheng, *Inflation from
entropy*, EPJC 85, 1433 (2025)), plus the FRW reduction of [P3] arXiv:2510.22545.

[P3] Eq. 32 reduces the GfE Lagrangian on FRW to five flattened modes:

    L = -sum_{k=0}^{4} z_k ln(1 - u_k),        z_k = 1 for k in {0,1}, else 3

with G_k = 1/(1 - u_k) (Eq. 34) and internal energy
E = sum_k z_k [G_k - 1 - ln G_k] = 2 beta Lambda_G (Eq. 36-37).

Caveat from [P3] itself (p.7): Friedmann universes are *approximate* GfE
solutions with Gtilde = Itilde, inserted into the full action by analogy with
mean-field theory / the Ginzburg criterion. Gate C must reproduce the same
approximation; it is not exact.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "frw_metric",
    "frw_degeneracies",
    "frw_lagrangian",
    "frw_internal_energy",
    "frw_k_temperatures",
    "modified_friedmann_x",
]

# Degeneracies of the five flattened FRW modes, [P3] Eq. 32.
FRW_DEGENERACY = np.array([1.0, 1.0, 3.0, 3.0, 3.0])


def frw_metric(a: float, k: int = 0) -> np.ndarray:
    """Spatially flat (k=0) FRW metric in (t, x, y, z):

        ds^2 = -dt^2 + a^2 (dx^2 + dy^2 + dz^2)
    """
    if k != 0:
        raise NotImplementedError("only flat FRW (k=0) is implemented")
    if a <= 0:
        raise ValueError(f"scale factor must be positive, got {a!r}")
    return np.diag([-1.0, a**2, a**2, a**2])


def frw_degeneracies() -> np.ndarray:
    """z_k of [P3] Eq. 32: [1, 1, 3, 3, 3], summing to 11 = dim of field space."""
    return FRW_DEGENERACY.copy()


def frw_lagrangian(u) -> float:
    """L = -sum_k z_k ln(1 - u_k)  ([P3] Eq. 32).

    Parameters
    ----------
    u : array_like, shape (5,)
        The flattened eigenvalues' deviation from the identity, u_k = 1 - G_k^{-1}.

    Note
    ----
    Requires u_k < 1 for every k, i.e. G_k > 0: a genuine positivity constraint,
    not a numerical convenience.
    """
    u = np.asarray(u, dtype=float).ravel()
    if u.size != 5:
        raise ValueError(f"FRW has 5 flattened modes, got {u.size}")
    if np.any(u >= 1.0):
        k = int(np.argmax(u))
        raise ValueError(
            f"mode k={k} has u_k={u[k]:.6e} >= 1, so G_k = 1/(1-u_k) is not positive. "
            f"Outside the physical regime ([P3] Eq. 32 is defined for G_k > 0)."
        )
    return float(-np.sum(FRW_DEGENERACY * np.log1p(-u)))


def frw_internal_energy(u) -> float:
    """E = sum_k z_k [G_k - 1 - ln G_k] = 2 beta Lambda_G  ([P3] Eq. 33, 36-37)."""
    from ..forms import kl_divergence_terms

    u = np.asarray(u, dtype=float).ravel()
    if u.size != 5:
        raise ValueError(f"FRW has 5 flattened modes, got {u.size}")
    if np.any(u >= 1.0):
        raise ValueError("mode has u_k >= 1; G_k not positive")
    G = 1.0 / (1.0 - u)
    return float(np.sum(FRW_DEGENERACY * kl_divergence_terms(G, " (FRW)")))


def frw_k_temperatures(u) -> np.ndarray:
    """theta_k = G_k - 1 = u_k/(1-u_k)  ([P3] Eq. 44).

    Sign is not fixed: theta_k may be positive or negative depending on the
    relative sign of curvature and matter contributions ([P3], after Eq. 45).
    """
    u = np.asarray(u, dtype=float).ravel()
    if u.size != 5:
        raise ValueError(f"FRW has 5 flattened modes, got {u.size}")
    if np.any(u >= 1.0):
        raise ValueError("mode has u_k >= 1; G_k not positive")
    return u / (1.0 - u)


def modified_friedmann_x(beta: float, G: float, H: float) -> float:
    """The slow-roll control variable x = 2 beta G H^2  ([P4]).

    [P4] finds two regimes for flat FRW:  0 < x <~ 0.08  and  0.12 <~ x < 1/6.
    Slow roll holds for x << 1/6; Lambda_G diverges as x -> 1/6.
    """
    return 2.0 * beta * G * H**2


# Regime boundaries found in [P4], for use in gate C scans.
X_SLOWROLL = 0.08
X_SINGULAR = 1.0 / 6.0
