"""Tests / 1-4: the pure linear-algebra layer.

These need no grid and no physics. They pin down the flattening conventions,
which is the single most error-prone part of docs/formalism.md §2.2.
"""

import numpy as np
import pytest

from gfe.forms import (
    bivector_basis,
    eigenvalues,
    flatten_2form,
    matrix_N,
    trace_default,
    trace_form,
)
from gfe.metric import default_form_metric, form_metric_n, inverse_metric


def minkowski_d4():
    g = np.diag([-1.0, 1.0, 1.0, 1.0])
    return g, inverse_metric(g)


def euclid_d3():
    g = np.eye(3)
    return g, inverse_metric(g)


# --- Test 1: the explicit d=3 matrix printed in [P1] Appendix B -------------


def test_d3_flattened_gram_matches_paper_example():
    """[P1] App. B prints gF_(2) for d=3 with coords 0,1,2.

    Its (mu nu; rho sig) entries are g_{mu rho}g_{nu sig} - g_{mu sig}g_{nu rho}
    (note: the paper's printed matrix has NO 1/2, because the factor 2 from the
    flattening cancels the 1/2 in g_(2)). We assert exactly that structure.
    """
    rng = np.random.default_rng(0)
    A = rng.normal(size=(3, 3))
    g = A @ A.T  # some positive definite metric
    g_inv = inverse_metric(g)

    basis = bivector_basis(3)
    assert basis == [(0, 1), (0, 2), (1, 2)]
    m = 3

    gF = np.empty((m, m))
    g2 = default_form_metric(g_inv)  # default-form metric uses g^{..}
    for i, (mu, nu) in enumerate(basis):
        for j, (rho, sig) in enumerate(basis):
            gF[i, j] = 2.0 * g2[mu, nu, rho, sig]

    # For the *inverse* metric pattern the paper's identity is
    #   g2^{mu nu rho sig} = (1/2)(g^{mu rho} g^{nu sig} - g^{mu sig} g^{nu rho})
    # so 2*g2^{...} = g^{mu rho}g^{nu sig} - g^{mu sig}g^{nu rho} = det * cofactor.
    for i, (mu, nu) in enumerate(basis):
        for j, (rho, sig) in enumerate(basis):
            expect = g_inv[mu, rho] * g_inv[nu, sig] - g_inv[mu, sig] * g_inv[nu, rho]
            assert gF[i, j] == pytest.approx(expect, rel=1e-12)


# --- Test 2: N_(n) = I when G_(n) = g_(n) -----------------------------------


@pytest.mark.parametrize("n", [0, 1, 2])
def test_N_is_identity_for_default_metric(n):
    g, g_inv = minkowski_d4()
    Gn = form_metric_n(g_inv, n) if n else np.array(1.0)
    if n == 0:
        Gn = np.array([[1.0]]) if False else np.array(1.0)
    # form_metric_n expects the covariant metric for n>=1
    Gn = form_metric_n(g, n) if n else np.array(1.0)
    N = matrix_N(g, g_inv, Gn, n)
    d = 1 if n == 0 else (4 if n == 1 else 6)
    assert N.shape == (d, d)
    assert np.allclose(N, np.eye(d), atol=1e-12)


@pytest.mark.parametrize("n", [1, 2])
def test_eigenvalues_of_default_metric_are_one(n):
    g, g_inv = minkowski_d4()
    Gn = form_metric_n(g, n)
    w = eigenvalues(matrix_N(g, g_inv, Gn, n))
    assert np.allclose(w, 1.0, atol=1e-12)


# --- Test 3: Tr g_(n) = binom(d, n) -----------------------------------------


@pytest.mark.parametrize(
    "n,expected",
    [(0, 1.0), (1, 4.0), (2, 6.0)],
)
def test_trace_of_default_metric_is_binomial(n, expected):
    g, g_inv = minkowski_d4()
    assert trace_default(g, g_inv, n) == expected
    Gn = form_metric_n(g, n) if n else np.array(1.0)
    assert trace_form(g, g_inv, Gn, n) == pytest.approx(expected, rel=1e-12)


def test_total_dimension_counts_to_11():
    """1 + 4 + 6 = 11 = dim of the Dirac-Kahler field space at d=4."""
    g, g_inv = minkowski_d4()
    assert sum(trace_default(g, g_inv, n) for n in (0, 1, 2)) == 11.0


# --- Test 4: Tr g_(n) ln g_(n)^{-1} = 0 (Eq. P1.B39) ------------------------


@pytest.mark.parametrize("n", [0, 1, 2])
def test_self_entropy_vanishes(n):
    """Eq. (P1.B39), exactly. This is why L has no first term."""
    g, g_inv = minkowski_d4()
    Gn = form_metric_n(g, n) if n else np.array(1.0)
    w = eigenvalues(matrix_N(g, g_inv, Gn, n))
    # H = -sum lam ln lam, and lam = 1 => H = 0
    logs = np.log1p(w - 1.0)
    assert abs(float(np.sum(w * logs))) < 1e-12


def test_complex_spectrum_is_rejected_in_strict_mode():
    """N_(n) need not be symmetric, but its spectrum must be real (P1 App. B).

    A rotation has a complex spectrum; strict mode must catch it.
    """
    N = np.array([[0.0, -1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="real spectrum"):
        eigenvalues(N, strict=True)


def test_complex_spectrum_warns_in_lenient_mode():
    N = np.array([[0.0, -1.0], [1.0, 0.0]])
    with pytest.warns(RuntimeWarning, match="imaginary part"):
        w = eigenvalues(N)
    assert w.shape == (2,)


def test_non_symmetric_real_spectrum_passes():
    """A rank-one update of the identity has a real spectrum but is not
    symmetric when the outer product is asymmetric. This is exactly the warm-up
    metric case, and it must not be rejected."""
    N = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert np.allclose(eigenvalues(N, strict=True), 1.0, atol=1e-12)
