"""n-form sectors: flattening to matrices, eigenvalues, traces, GQRE terms.

This module implements docs/formalism.md §2.2-§2.4, the part of the theory
that is pure linear algebra. If these are wrong, everything downstream is
wrong, so the unit tests here are the foundation of the project.

Key definitions (references are to [P1] arXiv:2408.14391)
--------------------------------------------------------
Flattening, Eq. (B29)-(B32):
    [N_(1)]^nu_mu   = [G_(1)]_{mu rho} g^{rho nu}
    [GF_(n)]_m_mu ; m_nu = n! [G_(n)]_{...}
    [N_(n)]^eta_mu  = [GF_(n)]_{mu rho} [gF_(n)]^{rho eta}

Traces, Eq. (B33)-(B37):
    Tr G_(n) = Tr_M N_(n) = [G_(n)]^mu_rho [g_(n)]^rho_mu
    Tr g_(n) = binom(d, n)

Entropy, Eq. (B38)-(B40):
    H = Tr G_(n) ln G_(n)^{-1} = -sum_lam lam ln lam
    Tr g_(n) ln g_(n)^{-1} = 0   (exactly)
    Tr g_(n) ln G_(n)^{-1} = -Tr_F ln N_(n) = -sum ln(mu)
"""

from __future__ import annotations

import warnings
from itertools import combinations
from math import comb

import numpy as np
import scipy.linalg as sla

__all__ = [
    "bivector_basis",
    "flatten_1form",
    "flatten_2form",
    "flatten_form",
    "matrix_N",
    "eigenvalues",
    "trace_form",
    "cross_entropy",
    "entropy",
    "gqre_lagrangian",
    "lambda_G",
    "lambda_G_from_blocks",
    "lambda_G_grad_from_jets",
    "kl_divergence_terms",
]

# Eigenvalues are clipped here before taking logs. In the physical regime
# lambda = 1 + O(alpha, beta) so this should never trigger; it exists to turn
# a silent NaN into a loud, located error.
EIG_TOL = 1e-12


def bivector_basis(d: int) -> list[tuple[int, int]]:
    """Canonical basis {dx^mu ^ dx^nu}_{mu<nu} of 2-forms; length d(d-1)/2."""
    return list(combinations(range(d), 2))


def _antisymmetrize_2form(T: np.ndarray) -> np.ndarray:
    """Return the antisymmetric part in both bivector slot-pairs."""
    T = np.asarray(T, dtype=float)
    return 0.25 * (
        T
        - np.transpose(T, (1, 0, 2, 3))
        - np.transpose(T, (0, 1, 3, 2))
        + np.transpose(T, (1, 0, 3, 2))
    )


def flatten_1form(g_inv: np.ndarray, G1: np.ndarray) -> np.ndarray:
    """N_(1) whose spectrum is that of G_(1).

    N_(1) = [G_(1)]_{mu rho} g^{rho nu}, i.e. G g^{-1} in index terms, matching
    the eigenvalue problem of Eq. (P1.2). P1.B29 writes the same matrix with the
    free index on top; the spectra agree either way since we only need
    eigenvalues.
    """
    return np.asarray(G1, dtype=float) @ np.asarray(g_inv, dtype=float)


def flatten_2form(g2_cov: np.ndarray, G2_cov: np.ndarray) -> np.ndarray:
    """N_(2), the m x m matrix of Eq. (P1.B30).

    GF_(2) and gF_(2) each carry a factor 2 (Eq. P1.B30). In the product
    [GF]_{mu nu rho sig} [gF]^{rho sig eta theta} that factor must cancel when
    G = g so that N = I. We therefore build both flattened matrices with the
    same normalisation and rely on gF being the inverse of GF.

    Implementation: form the (d,d,d,d) covariant arrays, antisymmetrise,
    restrict to the canonical bivector basis, and read off the m x m blocks.

    Raises
    ------
    numpy.linalg.LinAlgError
        If gF is singular (g not invertible).
    """
    g2_cov = _antisymmetrize_2form(np.asarray(g2_cov, dtype=float))
    G2_cov = _antisymmetrize_2form(np.asarray(G2_cov, dtype=float))
    d = g2_cov.shape[0]
    basis = bivector_basis(d)
    m = len(basis)
    idx = {pair: k for k, pair in enumerate(basis)}

    GF = np.empty((m, m), dtype=float)
    gF = np.empty((m, m), dtype=float)
    for (mu, nu) in basis:
        i = idx[(mu, nu)]
        for (rho, sig) in basis:
            j = idx[(rho, sig)]
            GF[i, j] = 2.0 * G2_cov[mu, nu, rho, sig]
            gF[i, j] = 2.0 * g2_cov[mu, nu, rho, sig]

    # N_(2) = GF . gF^{-1}: the 2-form analogue of G g^{-1}, and hence of the
    # eigenvalue problem in Eq. (P1.2).
    return GF @ np.linalg.inv(gF)


def flatten_form(g: np.ndarray, g_inv: np.ndarray, G_n: np.ndarray, n: int) -> np.ndarray:
    """Dispatch to the right flattening for sector n in {0, 1, 2}."""
    if n == 0:
        # Trivial: the scalar sector is a 1x1 matrix.
        return np.array([[float(np.asarray(G_n, dtype=float).reshape(()))]])
    if n == 1:
        return flatten_1form(g_inv, G_n)
    if n == 2:
        # G_n is COVARIANT here, so the 2-form metric pairing with it must be
        # covariant too: (1/2)(g_{mu rho}g_{nu sigma} - g_{mu sigma}g_{nu rho}).
        # Using the contravariant object instead leaves a wrong normalisation
        # and makes the sector-2 trace stop equalling R.
        from .metric import covariant_form_metric

        g2_cov = covariant_form_metric(g)
        return flatten_2form(g2_cov, G_n)
    raise NotImplementedError(f"sector n={n} not implemented (only 0,1,2)")


def matrix_N(g: np.ndarray, g_inv: np.ndarray, G_n: np.ndarray, n: int) -> np.ndarray:
    """The operator N_(n) whose eigenvalues are those of G_(n)."""
    return flatten_form(g, g_inv, G_n, n)


def eigenvalues(N: np.ndarray, *, strict: bool = False, rel_tol: float = 1e-8) -> np.ndarray:
    """Real eigenvalues of N_(n), sorted ascending.

    Eigenvalue condition
    --------------------
    Eq. (P1.2): the eigenvalues of G are those of the matrix G g^{-1}. We form
    N_(n) = G_(n) g_(n)^{-1} for that reason, rather than the transposed
    ordering in P1.B29-B32. Both orderings are similar matrices with identical
    spectra; this one is the form the paper names.

    Why not eigh
    ------------
    N_(n) = G_(n) g_(n)^{-1} is not symmetric in general, and for split-signature
    g an indefinite inner product is involved. What the paper asserts (P1 App. B)
    is that G_(n) is Hermitian under exchange of slot-pairs, i.e. the dual
    G^star = g^{-1} G g^{-1} (P1.C16), with a real spectrum. So we use a general
    nonsymmetric eigensolver and enforce reality afterwards.

    Parameters
    ----------
    strict : bool
        Raise when imaginary parts exceed ``rel_tol``; otherwise warn. Use
        strict=True in tests, False in a solver loop that should keep going.
    """
    N = np.asarray(N, dtype=float)
    w = sla.eigvals(N)
    scale = max(1.0, float(np.max(np.abs(w.real)))) if w.size else 1.0
    imag = float(np.max(np.abs(w.imag))) if w.size else 0.0
    if imag > rel_tol * scale:
        msg = (
            f"eigenvalues of N_(n) have imaginary part up to {imag:.3e} "
            f"(scale {scale:.3e}). GfE requires a real spectrum: an upstream "
            f"sign/ordering bug, or a metric outside the positive-definite regime."
        )
        if strict:
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return np.sort(w.real)


def _checked_logs(w: np.ndarray, where: str = "") -> np.ndarray:
    """ln of eigenvalues, with a loud guard against non-positive values."""
    w = np.asarray(w, dtype=float)
    if np.any(w < EIG_TOL):
        i = int(np.argmin(w))
        raise ValueError(
            f"non-positive eigenvalue lambda={w[i]:.6e} at sector{where}; "
            f"G must be positive definite (P1 §IIA, Eq. 2). "
            f"Common causes: alpha|nabla phi|^2 too large, r below r0, or a sign bug."
        )
    # lambda = 1 + eps in practice: log1p is much better conditioned.
    return np.log1p(w - 1.0)


def trace_form(g: np.ndarray, g_inv: np.ndarray, G_n: np.ndarray, n: int) -> float:
    """Tr G_(n) = sum of eigenvalues of N_(n)  (Eq. P1.B33-B36)."""
    return float(np.sum(eigenvalues(matrix_N(g, g_inv, G_n, n))))


def trace_default(g: np.ndarray, g_inv: np.ndarray, n: int) -> float:
    """Tr g_(n) = binom(d, n)  (Eq. P1.B37)."""
    d = np.asarray(g).shape[0]
    return float(comb(d, n))


def entropy(g: np.ndarray, g_inv: np.ndarray, G_n: np.ndarray, n: int) -> float:
    """H = Tr G_(n) ln G_(n)^{-1} = -sum lam ln lam  (Eq. P1.B38)."""
    w = eigenvalues(matrix_N(g, g_inv, G_n, n))
    return float(-np.sum(w * _checked_logs(w, f" n={n}")))


def cross_entropy(g: np.ndarray, g_inv: np.ndarray, G_n: np.ndarray, n: int) -> float:
    """Tr g_(n) ln G_(n)^{-1} = -sum ln(mu)  (Eq. P1.B40).

    Note: this is -Tr_F ln N_(n), i.e. the negative sum of log eigenvalues.
    """
    w = eigenvalues(matrix_N(g, g_inv, G_n, n))
    return float(-np.sum(_checked_logs(w, f" n={n}")))


def gqre_lagrangian(
    g: np.ndarray,
    g_inv: np.ndarray,
    G0: np.ndarray | float,
    G1: np.ndarray,
    G2: np.ndarray,
) -> float:
    """The GQRE Lagrangian L of Eq. (P1.42).

        L = ln[G_(0)]^{-1} + Tr_g ln[G_(1)]^{-1} + Tr_{g_(2)} ln[G_(2)]^{-1}

    This is the "trace of log" form. Test #6 checks it against the
    "log of trace" form of Eq. (P1.43).
    """
    return (
        cross_entropy(g, g_inv, G0, 0)
        + cross_entropy(g, g_inv, G1, 1)
        + cross_entropy(g, g_inv, G2, 2)
    )


def gqre_lagrangian_logdet(
    g: np.ndarray,
    g_inv: np.ndarray,
    G0: np.ndarray | float,
    G1: np.ndarray,
    G2: np.ndarray,
) -> float:
    """The alternative form of Eq. (P1.43):

        L = -ln[G_(0)] - Tr_F ln([G_(1)] g^{-1}) - Tr_F ln([G_(2)]^{-1}[g_(2)]^{-1})

    Included purely as a cross-check against gqre_lagrangian. The two must
    agree; if they do not, a convention is wrong.
    """
    N0 = matrix_N(g, g_inv, G0, 0)
    L = -float(_checked_logs(eigenvalues(N0), " n=0")[0])

    N1 = matrix_N(g, g_inv, G1, 1)
    L -= float(np.sum(_checked_logs(eigenvalues(N1), " n=1")))

    # Third term: -Tr_F ln([G_(2)]^{-1}[g_(2)]^{-1}).
    # Tr_F ln(A^{-1}B^{-1}) = -Tr_F ln(BA) = -Tr_F ln N_(2), same as sector 1.
    N2 = matrix_N(g, g_inv, G2, 2)
    L -= float(np.sum(_checked_logs(eigenvalues(N2), " n=2")))
    return L


def kl_divergence_terms(w: np.ndarray, where: str = "") -> np.ndarray:
    """Compute `w - 1 - ln(w)` without catastrophic cancellation near `w = 1`.

    For `eps = w - 1` with `|eps| < 1e-4`, `eps - log1p(eps)` loses up to all
    float64 digits to cancellation; the alternating series
    `eps^2 * (1/2 - eps/3 + eps^2/4 - eps^3/5 + eps^4/6)` has truncation error
    `< 1e-28` at `|eps| = 1e-4` and preserves full precision down to `eps = 0`.
    """
    w = np.asarray(w, dtype=float)
    if np.any(w < EIG_TOL):
        i = int(np.argmin(w))
        raise ValueError(
            f"non-positive eigenvalue lambda={w[i]:.6e} at sector{where}; "
            f"G must be positive definite (P1 §IIA, Eq. 2). "
            f"Common causes: alpha|nabla phi|^2 too large, r below r0, or a sign bug."
        )
    eps = w - 1.0
    small = np.abs(eps) < 1e-4
    out = np.empty_like(eps)
    es = eps[small]
    out[small] = (es * es) * (
        0.5 + es * (-1.0 / 3.0 + es * (0.25 + es * (-0.2 + es / 6.0)))
    )
    el = eps[~small]
    out[~small] = el - np.log1p(el)
    return out


def lambda_G_from_blocks(G0, G1, G2, beta: float) -> float:
    """`Lambda_G = (1/2beta) Tr_F(G - I - ln G)` from MIXED blocks directly.

    Use this when the blocks come from `gfe.jet.gfield_jets_from_theta`
    (i.e. the MIXED `G = Theta^{-1}` blocks). `lambda_G` expects COVARIANT
    blocks because it forms `G_(n) g_(n)^{-1}` itself, so feeding it mixed blocks
    double-counts the metric and produces a spurious negative eigenvalue (seen as
    `-0.998` in the time slot). Since `g G_mixed g^{-1}` is similar to `G_mixed`,
    the eigenvalue spectra agree, so the mixed eigenvalues are the right input.

    Parameters
    ----------
    G0 : scalar block (or a 1x1 array).
    G1 : (d, d) mixed block.
    G2 : flattened mixed 2-form operator, the `m x m` block
        (or a `(d,d,d,d)` array, which is antisymmetrised and flattened here).

    Raises
    ------
    ValueError
        If any eigenvalue is non-positive. This is a physical admissibility
        condition (P1 Eq. 2), so it is raised rather than silently clipped.
    """
    G0_val = float(np.asarray(G0, dtype=float).reshape(()))
    G1 = np.asarray(G1, dtype=float)
    G2 = np.asarray(G2, dtype=float)
    d = G1.shape[0]
    if G2.ndim == 4:
        G2_anti = _antisymmetrize_2form(G2)
        basis = bivector_basis(d)
        G2 = np.array(
            [[2.0 * G2_anti[mu, nu, rho, sig] for (rho, sig) in basis] for (mu, nu) in basis],
            dtype=float,
        )

    lam = np.concatenate([[G0_val], eigenvalues(G1), eigenvalues(G2)])
    if np.any(lam <= EIG_TOL):
        raise ValueError(
            f"non-positive eigenvalue lambda={lam.min():.6g} in the mixed G blocks; "
            "G must be positive definite (P1 Eq. 2)."
        )
    return float(np.sum(kl_divergence_terms(lam, " (mixed)"))) / (2.0 * beta)


def lambda_G_grad_from_jets(theta_jets: dict, G_jets: dict, beta: float) -> np.ndarray:
    """Exact coordinate gradient `d_alpha Lambda_G` from `theta` and `G = Theta^{-1}` jets.

    Differentiating `[P1] Eq. (64)`:

        Lambda_G = (1 / 2 beta) Tr_F(G - I - ln G)

    using Jacobi's formula `d_a Tr(ln G) = Tr(G^{-1} d_a G) = Tr(Theta d_a G)` gives

        d_a Lambda_G = (1 / 2 beta) sum_{n=0,1,2} Tr[ (I_(n) - Theta_(n)) d_a G_(n) ].

    This is exact for arbitrary (even non-commuting) matrix jets, uses no finite
    differences, and is free of cancellation near `Theta = I` because `I - Theta`
    is O(beta) directly.
    """
    Th0 = float(np.asarray(theta_jets[0].f, dtype=float).reshape(()))
    dG0 = np.asarray(G_jets[0].df, dtype=float)  # (d,)
    d = dG0.shape[0]

    Th1 = np.asarray(theta_jets[1].f, dtype=float)
    dG1 = np.asarray(G_jets[1].df, dtype=float)  # (d, d, d)
    I1 = np.eye(Th1.shape[0], dtype=float)

    Th2 = np.asarray(theta_jets[2].f, dtype=float)
    dG2 = np.asarray(G_jets[2].df, dtype=float)  # (d, m, m)
    I2 = np.eye(Th2.shape[0], dtype=float)

    grad = (1.0 - Th0) * dG0
    grad = grad + np.einsum("ij,aji->a", I1 - Th1, dG1)
    grad = grad + np.einsum("ij,aji->a", I2 - Th2, dG2)
    return grad / (2.0 * float(beta))


def lambda_G(g: np.ndarray, g_inv: np.ndarray, G0, G1, G2, beta: float) -> float:
    """The emergent cosmological constant

        Lambda_G = (1/2beta) Tr_F(G - I - ln G)     (Eq. P1.64)

    Summed over the three sectors. Manifestly >= 0 and vanishes iff G = I,
    which is test #7.
    """
    total = 0.0
    for n, Gn in ((0, G0), (1, G1), (2, G2)):
        w = eigenvalues(matrix_N(g, g_inv, Gn, n))
        total += float(np.sum(kl_divergence_terms(w, f" n={n}")))
    return total / (2.0 * beta)
