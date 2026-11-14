"""Functional derivatives and the G-field formulation.

Implements docs/formalism.md §5. Phase 2; not yet written.

Planned entry points
--------------------
g_field_theta(g, g_inv, M_tilde, R_tilde, alpha, beta) -> Theta sectors
    Eq. (P1.57), sector-wise. This is the algebraic core of the G-field route.

g_field_from_theta(Theta) -> G
    Eq. (P1.59): Theta^{-1} = G.

lambda_G_from_G(G0, G1, G2, beta) -> float
    Already available as gfe.forms.lambda_G.

dressed_ricci(G0, G1, G2, R_munu, R_munu_rhosigma) -> array
    Eq. (P1.67).

D_tensor(G0, G1, G2, d2G, dG, metric, curvature) -> array
    Eq. (P1.68). Most delicate: the [nabla, nabla] commutator term.

einstein_residual(...) -> array
    Eq. (P1.66).

Prefer the G-field algebraic route (Eq. 60) over finite-differencing the action.
"""

from __future__ import annotations

__all__ = ["g_field_theta", "g_field_from_theta"]


def g_field_theta(*args, **kwargs):
    raise NotImplementedError("Phase 2: Eq. (P1.57), see docs/formalism.md §5.2")


def g_field_from_theta(*args, **kwargs):
    raise NotImplementedError("Phase 2: Eq. (P1.59), see docs/formalism.md §5.2")
