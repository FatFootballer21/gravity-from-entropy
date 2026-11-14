"""Tests 5-7: the warm-up closed form, Lambda_G, and the Lagrangian cross-check.

These are the first tests that involve the theory rather than the bookkeeping.
Each is checked against an explicit formula from the papers, not against
another implementation of mine.
"""

import numpy as np
import pytest

from gfe.forms import (
    cross_entropy,
    eigenvalues,
    gqre_lagrangian,
    gqre_lagrangian_logdet,
    lambda_G,
    matrix_N,
)
from gfe.matter import warmup_induced_metric
from gfe.metric import inverse_metric


def minkowski_d4():
    g = np.diag([-1.0, 1.0, 1.0, 1.0])
    return g, inverse_metric(g)


# --- Test 5: warm-up scenario vs the closed form (P1.20) --------------------


@pytest.mark.parametrize("grad2", [0.0, 1e-3, 0.05, 0.3, 1.5])
def test_warmup_lagrangian_matches_closed_form(grad2):
    """Eq. (P1.20):  L = -ln(1 + alpha |nabla phi|^2).

    Uses the warm-up metric G = g + alpha M with M_{mu nu} = (d_mu phibar)(d_nu phi).
    Because G and g share eigenvector structure, the QRE collapses to the
    scalar formula; this test is the bridge from App. B algebra to the physics.
    """
    alpha = 0.7
    g, g_inv = minkowski_d4()
    # A spacelike gradient of magnitude sqrt(grad2), in the x-direction.
    phi_grad = np.zeros(4)
    phi_grad[1] = np.sqrt(grad2)
    G = warmup_induced_metric(g, phi_grad, alpha)

    got = cross_entropy(g, g_inv, G, 1)  # Tr_g ln G^{-1}
    expect = -np.log(1.0 + alpha * grad2)
    assert got == pytest.approx(expect, rel=1e-11, abs=1e-13)


def test_warmup_inverse_metric_matches_eq_p1_17():
    """[G^{-1}]^{mu nu} = g^{mu nu} - alpha M^{mu nu}/(1 + alpha |nabla phi|^2)."""
    alpha = 0.4
    g, g_inv = minkowski_d4()
    phi_grad = np.array([0.3, 0.5, -0.2, 0.1])
    G = warmup_induced_metric(g, phi_grad, alpha)
    G_inv = np.linalg.inv(G)

    M = np.outer(phi_grad, phi_grad)
    grad2 = float(phi_grad @ g_inv @ phi_grad)
    M_up = g_inv @ M @ g_inv
    expect = g_inv - alpha * M_up / (1.0 + alpha * grad2)

    assert np.allclose(G_inv, expect, atol=1e-12)


# --- Test 6: the two forms of L agree (P1.42 vs P1.43) ----------------------


def test_lagrangian_forms_agree():
    """Eq. (P1.42) and Eq. (P1.43) must be the same number."""
    alpha, beta = 0.05, 0.02
    g, g_inv = minkowski_d4()
    phi_grad = np.array([0.2, 0.4, 0.1, -0.3])
    G1 = warmup_induced_metric(g, phi_grad, alpha)
    G0 = np.array(1.0 + alpha * 0.1)
    # Perturb the 2-form sector away from the default in a controlled way.
    from gfe.metric import default_form_metric

    g2 = default_form_metric(g_inv)
    G2 = g2 + beta * g2 * 0.01

    a = gqre_lagrangian(g, g_inv, G0, G1, G2)
    b = gqre_lagrangian_logdet(g, g_inv, G0, G1, G2)
    assert a == pytest.approx(b, rel=1e-11, abs=1e-13)


# --- Test 7: Lambda_G >= 0, vanishing iff G = I (P1.64) ---------------------


def test_lambda_G_nonnegative_and_zero_at_identity():
    beta = 0.03
    g, g_inv = minkowski_d4()
    from gfe.metric import form_metric_n

    G0_id = np.array(1.0)
    G1_id = form_metric_n(g, 1)
    G2_id = form_metric_n(g, 2)

    assert lambda_G(g, g_inv, G0_id, G1_id, G2_id, beta) == pytest.approx(0.0, abs=1e-14)

    # Any perturbation must give a strictly positive value.
    eps = 0.01
    G1 = G1_id * (1.0 + eps)
    val = lambda_G(g, g_inv, G0_id, G1, G2_id, beta)
    assert val > 0.0

    # Second order in eps: Lambda_G ~ (1/2beta) * sum (lam - 1 - ln lam)
    # with lam = 1+eps this is ~ eps^2/2 per mode.
    assert val == pytest.approx(0.5 * eps**2 * 4 / (2 * beta), rel=1e-2)


def test_lambda_G_matches_quadratic_expectation():
    """Explicit check of the sum: sum(lam - 1 - ln lam) for lam = 1+e."""
    beta = 1.0
    g, g_inv = minkowski_d4()
    eps = 0.05
    G0 = np.array(1.0 + eps)
    from gfe.metric import form_metric_n

    G1 = form_metric_n(g, 1) * 1.0
    G2 = form_metric_n(g, 2) * 1.0
    # Only the scalar sector is perturbed: expect (eps - ln(1+eps)) / (2 beta).
    got = lambda_G(g, g_inv, G0, G1, G2, beta)
    expect = (eps - np.log1p(eps)) / (2.0 * beta)
    assert got == pytest.approx(expect, rel=1e-12)


# --- Positivity guard -------------------------------------------------------


def test_negative_eigenvalue_raises_clear_error():
    """A non-positive-definite G_(1) must fail loudly, naming the regime.

    Careful: W(diag(-2,1,1,1) g^{-1}) = {2,1,1,1} is positive, because g^{-1} is
    diag(-1,1,1,1) and the negatives cancel. To get a negative eigenvalue we use
    diag(2,-1,1,1), whose spectrum against g^{-1} is {-2,1,1,1}.
    """
    g, g_inv = minkowski_d4()
    G1 = np.diag([2.0, -1.0, 1.0, 1.0])
    assert np.min(eigenvalues(matrix_N(g, g_inv, G1, 1))) < 0.0
    with pytest.raises(ValueError, match="positive definite"):
        cross_entropy(g, g_inv, G1, 1)
