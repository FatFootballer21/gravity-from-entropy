"""Flat spacetime."""

from __future__ import annotations

import numpy as np

__all__ = ["minkowski"]


def minkowski(d: int = 4):
    """Return (g, g_inv) for flat space with signature (-,+,...,+)."""
    g = np.diag([-1.0] + [1.0] * (d - 1))
    return g, np.linalg.inv(g)
