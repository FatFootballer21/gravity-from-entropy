"""Metric tensors, connection and curvature.

Signature (-,+,...,+). Units hbar = c = 1. See docs/formalism.md §2.

Deliberately plain numpy: at d=4 the grids are small, so clarity beats
speed until profiling says otherwise.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "inverse_metric",
    "christoffel",
    "riemann_riemann_mixed",
    "ricci_tensor",
    "ricci_scalar",
    "default_form_metric",
    "covariant_form_metric",
    "form_metric_n",
]


def inverse_metric(g: np.ndarray) -> np.ndarray:
    """Return g^{mu nu}.

    Parameters
    ----------
    g : (d, d) array
        Covariant metric components.

    Notes
    -----
    Raises if g is singular; the theory requires invertible metrics
    (see P1, §IIB: "the matrix G has to be invertible as well as g").
    """
    g = np.asarray(g, dtype=float)
    if g.ndim != 2 or g.shape[0] != g.shape[1]:
        raise ValueError(f"metric must be square 2-D, got shape {g.shape}")
    det = np.linalg.det(g)
    if not np.isfinite(det) or abs(det) < 1e-300:
        raise ValueError(f"metric is singular (det={det!r}); GfE requires invertibility")
    return np.linalg.inv(g)


def default_form_metric(g_inv: np.ndarray) -> np.ndarray:
    """The default metric between bivectors, [g_(2)]^{mu nu rho sigma}.

    Eq. (P1.28):  g_(2)^{mu nu rho sigma} = (1/2)(g^{mu rho} g^{nu sigma}
                                             - g^{mu sigma} g^{nu rho})

    Parameters
    ----------
    g_inv : (d, d) array
        Contravariant metric.

    Returns
    -------
    (d, d, d, d) array with the antisymmetry of the bivector slots.
    """
    g_inv = np.asarray(g_inv, dtype=float)
    d = g_inv.shape[0]
    out = np.empty((d, d, d, d), dtype=float)
    for mu in range(d):
        for nu in range(d):
            out[mu, nu] = 0.5 * (
                np.outer(g_inv[mu], g_inv[nu]) - np.outer(g_inv[nu], g_inv[mu])
            )
    return out


def covariant_form_metric(g: np.ndarray) -> np.ndarray:
    """[g_(2)]_{mu nu rho sigma} = (1/2)(g_{mu rho} g_{nu sigma} - g_{mu sigma} g_{nu rho}).

    This is the COVARIANT 2-form metric, built from g, and it is the one that
    pairs with a covariant G_(2) in ``flatten_2form``. ``default_form_metric``
    is the contravariant object built from g^{-1}; the two are NOT the same
    matrix and neither is the other's inverse.

    Why this exists
    ---------------
    ``flatten_2form`` forms GF @ inv(gF) from covariant inputs. Passing the
    contravariant metric as gF leaves a wrong normalisation, and the resulting
    sector-2 trace is not R -- measured 9/8 * R on one power-law FRW and 74 * R
    on another, and nonzero on Ricci-flat Schwarzschild where it must vanish.
    That looked exactly like a failure of the theory (see docs/validation.md,
    finding A.1, now withdrawn) but was this slot confusion.

    Check that pins it: for covariant inputs the flattened trace of the Riemann
    tensor is exactly R, matching the eigenvalues 2K_ab with
    K_ab = R_abab/(g_aa g_bb) given in arXiv:2611.09737 (App. A).
    """
    return default_form_metric(np.asarray(g, dtype=float))


def form_metric_n(g: np.ndarray, n: int) -> np.ndarray:
    """The metric induced on n-forms by g, generalised Kronecker form.

    Eq. (P1.B24):  [g_(n)]_{mu1..mun nu1..nun}
                   = (1/n!) delta^{rho1..rhon}_{nu1..nun} prod_i g_{mu_i rho_i}

    Implemented for n in {0, 1, 2} only; higher n are not needed yet.

    n = 0 : scalar 1.0
    n = 1 : g itself
    n = 2 : (1/2)(g_{mu rho} g_{nu sigma} - g_{mu sigma} g_{nu rho})
    """
    g = np.asarray(g, dtype=float)
    if n == 0:
        return np.array(1.0)
    if n == 1:
        return g.copy()
    if n == 2:
        d = g.shape[0]
        out = np.empty((d, d, d, d), dtype=float)
        for mu in range(d):
            for nu in range(d):
                out[mu, nu] = 0.5 * (
                    np.outer(g[mu], g[nu]) - np.outer(g[nu], g[mu])
                )
        return out
    raise NotImplementedError(f"n={n} not implemented (only n<=2)")


def christoffel(g: np.ndarray, dg: np.ndarray, g_inv: np.ndarray | None = None) -> np.ndarray:
    """Christoffel symbols Gamma^lambda_{mu nu} of the Levi-Civita connection.

    Parameters
    ----------
    g : (d, d) array
        Covariant metric.
    dg : (d, d, d) array
        dg[lam, mu, nu] = d_lam g_{mu nu}  (derivative index FIRST).
    """
    g = np.asarray(g, dtype=float)
    dg = np.asarray(dg, dtype=float)
    if g_inv is None:
        g_inv = inverse_metric(g)
    d = g.shape[0]
    if dg.shape != (d, d, d):
        raise ValueError(f"dg must have shape {(d, d, d)}, got {dg.shape}")
    # Gamma^lam_{mu nu} = (1/2) g^{lam sig}(d_mu g_{sig nu} + d_nu g_{mu sig} - d_sig g_{mu nu})
    out = np.empty((d, d, d), dtype=float)
    for lam in range(d):
        for mu in range(d):
            for nu in range(d):
                acc = 0.0
                for sig in range(d):
                    acc += g_inv[lam, sig] * (
                        dg[mu, sig, nu] + dg[nu, mu, sig] - dg[sig, mu, nu]
                    )
                out[lam, mu, nu] = 0.5 * acc
    return out


def riemann_riemann_mixed(gamma: np.ndarray, dgamma: np.ndarray) -> np.ndarray:
    """Riemann tensor R^rho_{sigma mu nu} from Christoffel symbols.

    Parameters
    ----------
    gamma : (d, d, d) array
        Gamma^rho_{sigma mu}.
    dgamma : (d, d, d, d) array
        dgamma[lam, rho, sigma, mu] = d_lam Gamma^rho_{sigma mu}.

    Returns
    -------
    (d, d, d, d) array  R^rho_{sigma mu nu}
    """
    gamma = np.asarray(gamma, dtype=float)
    dgamma = np.asarray(dgamma, dtype=float)
    d = gamma.shape[0]
    R = np.empty((d, d, d, d), dtype=float)
    for rho in range(d):
        for sig in range(d):
            for mu in range(d):
                for nu in range(d):
                    acc = dgamma[mu, rho, sig, nu] - dgamma[nu, rho, sig, mu]
                    for tau in range(d):
                        acc += gamma[rho, mu, tau] * gamma[tau, sig, nu]
                        acc -= gamma[rho, nu, tau] * gamma[tau, sig, mu]
                    R[rho, sig, mu, nu] = acc
    return R


def ricci_tensor(riemann_mixed: np.ndarray) -> np.ndarray:
    """Ricci tensor R_{sigma nu} = R^rho_{sigma rho nu}."""
    return np.einsum("rsrn->sn", np.asarray(riemann_mixed, dtype=float))


def ricci_scalar(g_inv: np.ndarray, ricci: np.ndarray) -> float:
    """Ricci scalar R = g^{sigma nu} R_{sigma nu}."""
    return float(np.einsum("sn,sn->", np.asarray(g_inv, dtype=float), np.asarray(ricci, dtype=float)))
