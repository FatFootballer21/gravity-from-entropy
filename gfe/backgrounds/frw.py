"""Friedmann-Robertson-Walker background. Phase 3 (gate C)."""

from __future__ import annotations

import numpy as np

__all__ = ["frw_metric"]


def frw_metric(a: float, k: int = 0, r: float = 0.0) -> np.ndarray:
    """Spatially flat (k=0) FRW metric at scale factor a, in (t, x, y, z).

    ds^2 = -dt^2 + a^2 (dx^2 + dy^2 + dz^2)
    """
    if k != 0:
        raise NotImplementedError("only flat FRW (k=0) is needed for gate C")
    return np.diag([-1.0, a**2, a**2, a**2])
