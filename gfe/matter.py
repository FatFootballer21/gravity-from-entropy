"""Matter sector: the Dirac-Kahler field and the metric it induces.

Implements docs/formalism.md §3. See [P1] arXiv:2408.14391 Eq. 14-37.

Status
------
Only the *warm-up* path (single complex scalar, Eq. 14-20) is implemented and
tested. The full Dirac-Kahler induced metric (Eq. 36-37) depends on OPEN items
1 and 2 in docs/formalism.md §7: the explicit 1-form and 2-form projections of
D|Phi><Phi|D are not transcribed in a form I can implement without deriving
them. Those functions raise NotImplementedError rather than guessing.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "warmup_induced_metric",
    "dirac_kahler_field",
    "dirac_operator_action",
    "induced_metric_tilde",
]


def warmup_induced_metric(g: np.ndarray, grad_phi: np.ndarray, alpha: float) -> np.ndarray:
    """G = g + alpha M with M_{mu nu} = (d_mu phibar)(d_nu phi).  (P1.14-15)

    Parameters
    ----------
    g : (d, d) array
        Covariant metric.
    grad_phi : (d,) array
        The gradient components for a real scalar (so phibar = phi), i.e.
        grad_phi[mu] = d_mu phi. For a complex field pass
        conj(grad phi) and grad phi separately via the calling code.
    alpha : float
        Coupling (real positive).

    Returns
    -------
    (d, d) covariant induced metric.
    """
    g = np.asarray(g, dtype=float)
    grad_phi = np.asarray(grad_phi, dtype=float)
    if grad_phi.shape != (g.shape[0],):
        raise ValueError(
            f"grad_phi must have shape {(g.shape[0],)}, got {grad_phi.shape}"
        )
    M = np.outer(grad_phi, grad_phi)
    return g + alpha * M


def dirac_kahler_field(phi: complex, omega: np.ndarray, zeta: np.ndarray) -> tuple:
    """Bundle a Dirac-Kahler field |Phi> = phi + omega_mu dx^mu + zeta_{mu nu} dx^mu^dx^nu.

    (P1.24). Validates the antisymmetry zeta_{mu nu} = -zeta_{nu mu}.
    """
    zeta = np.asarray(zeta, dtype=complex)
    if not np.allclose(zeta, -zeta.T, atol=1e-14):
        raise ValueError("zeta must be antisymmetric (P1.24)")
    return (complex(phi), np.asarray(omega, dtype=complex), zeta)


def dirac_operator_action(phi, omega, zeta, grad_phi, div_omega, div_zeta, d_omega):
    """D|Phi> as in Eq. (P1.32).

        D|Phi> = -div(omega)  +  (grad phi - div zeta)_mu dx^mu  +  (d omega)_{mu nu} dx^mu^dx^nu

    Circulated as explicit arrays so the caller owns the derivative scheme.
    Implementing this is deferred until OPEN items 1-2 are resolved, because
    the induced metric needs the full |Phi><Phi| structure and not just D|Phi>.
    """
    raise NotImplementedError(
        "Dirac-Kahler induced metric deferred: see docs/formalism.md §7 open items 1-2"
    )


def induced_metric_tilde(g, M_tilde, R_tilde, alpha, beta):
    """The full induced metric  Gtilde = gtilde + alpha Mtilde - beta Rtilde.

    Eq. (P1.37). This function is the algebra only; constructing Mtilde and
    Rtilde is deferred (see open items 1-2).
    """
    raise NotImplementedError(
        "Gtilde requires Mtilde/Rtilde construction; see docs/formalism.md §7"
    )
