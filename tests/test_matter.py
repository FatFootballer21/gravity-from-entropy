"""Tests for the Dirac-Kahler matter blocks and the Theta construction.

Resolves open items 1-2 of docs/formalism.md §7, following the explicit
sector decomposition of arXiv:2611.09737 §II-III.

The anchor: [2611.09737] m2 = 0, xi = 0, R_{mu nu} = 0 must reproduce the
[P1] warm-up closed form L = -ln(1 + alpha |grad phi|^2).
"""

import numpy as np
import pytest

from gfe.forms import cross_entropy, eigenvalues
from gfe.matter import (
    curvature_blocks,
    dirac_kahler_field,
    dressed_current,
    dressed_current_rank_one,
    form_degrees,
    matter_blocks,
    theta_sectors,
    warmup_induced_metric,
)
from gfe.metric import form_metric_n, inverse_metric


def minkowski_d4():
    g = np.diag([-1.0, 1.0, 1.0, 1.0])
    return g, inverse_metric(g)


def zero_curvature(d=4):
    return curvature_blocks(0.0, np.zeros((d, d)), np.zeros((d, d, d, d)))


# --------------------------------------------------------------------------
# Structure of the form space
# --------------------------------------------------------------------------


def test_form_space_dimension_is_eleven():
    """Lambda^0 + Lambda^1 + Lambda^2 = 1 + 4 + 6 = 11  ([2611.09737] Eq. 1)."""
    assert sum(form_degrees().values()) == 11


def test_zeta_must_be_antisymmetric():
    with pytest.raises(ValueError, match="antisymmetric"):
        dirac_kahler_field(0.0, np.zeros(4), np.eye(4))


def test_field_accepts_valid_zeta():
    z = np.zeros((4, 4), dtype=complex)
    z[0, 1] = 1.0
    z[1, 0] = -1.0
    phi, omega, zeta = dirac_kahler_field(1.0 + 0j, np.zeros(4), z)
    assert phi == 1.0 + 0j
    assert np.allclose(zeta, -zeta.T)


# --------------------------------------------------------------------------
# Matter blocks, [2611.09737] Eq. 14
# --------------------------------------------------------------------------


def test_pure_scalar_blocks_match_eq_14():
    """M_(0) = U|phi|^2, [M_(1)] = (d_mu phibar)(d_nu phi), M_(2) = 0."""
    grad = np.array([0.0, 0.5, -0.2, 0.1])
    phi = 2.0 + 1.0j
    m_sq, xi, R = 0.3, 0.25, -0.4
    blocks = matter_blocks(phi, grad, m_sq=m_sq, xi=xi, ricci_scalar=R)

    U = m_sq + xi * R
    assert blocks[0].reshape(()).real == pytest.approx(U * abs(phi) ** 2)
    assert np.allclose(blocks[1], np.outer(np.conj(grad), grad))
    assert np.allclose(blocks[2], 0.0)


def test_two_form_block_vanishes_for_pure_scalar():
    """'No scalar bilinear appears directly in the two-form block' (Eq. 14)."""
    blocks = matter_blocks(1.0, np.array([0.1, 0.2, 0.3, 0.4]))
    assert np.all(blocks[2] == 0.0)


# --------------------------------------------------------------------------
# Theta blocks, [2611.09737] Eq. 15-18
# --------------------------------------------------------------------------


def test_theta_reduces_to_identity_without_matter_or_curvature():
    g, g_inv = minkowski_d4()
    blocks = matter_blocks(0.0, np.zeros(4))
    th = theta_sectors(g, g_inv, blocks, zero_curvature(), alpha=0.5, beta=0.1)
    assert np.allclose(th[0], 1.0)
    assert np.allclose(th[1], np.eye(4))
    assert np.allclose(th[2], np.eye(6))


def test_theta0_matches_eq_16():
    """Theta_(0) = A_0 + alpha U |phi|^2, A_0 = 1 - beta R."""
    g, g_inv = minkowski_d4()
    phi, m_sq, xi, R = 1.5 + 0j, 0.2, 0.1, -0.3
    alpha, beta = 0.4, 0.05
    blocks = matter_blocks(phi, np.zeros(4), m_sq=m_sq, xi=xi, ricci_scalar=R)
    th = theta_sectors(g, g_inv, blocks, curvature_blocks(R, np.zeros((4, 4)), np.zeros((4, 4, 4, 4))), alpha, beta)
    expect = (1.0 - beta * R) + alpha * (m_sq + xi * R) * abs(phi) ** 2
    assert th[0].reshape(()).real == pytest.approx(expect)


def test_theta1_matches_eq_17():
    """[Theta_(1)] = A_1 + alpha M_(1) g^{-1}, with A_1 = I - beta R_(1) g^{-1}."""
    g, g_inv = minkowski_d4()
    grad = np.array([0.0, 0.3, 0.0, 0.0])
    R1 = np.zeros((4, 4))
    R1[1, 1] = 0.02
    alpha, beta = 0.3, 0.1
    blocks = matter_blocks(1.0 + 0j, grad)
    th = theta_sectors(g, g_inv, blocks, curvature_blocks(0.0, R1, np.zeros((4, 4, 4, 4))), alpha, beta)
    A1 = np.eye(4) - beta * (R1 @ g_inv)
    expect = A1 + alpha * (np.outer(grad, grad) @ g_inv)
    assert np.allclose(th[1], expect)


# --------------------------------------------------------------------------
# The anchor test: reproduce [P1] Eq. 20 from the 2611.09737 construction
# --------------------------------------------------------------------------


@pytest.mark.parametrize("grad2", [0.0, 1e-3, 0.05, 0.3, 1.0])
def test_theta_construction_reproduces_warmup_closed_form(grad2):
    """THE anchor test.

    Take [2611.09737] m^2 = 0, xi = 0, Ricci-flat. Then Eq. (17) gives
    Theta_(1) = I + alpha (grad phibar)(grad phi) g^{-1}, whose sole non-unit
    eigenvalue is 1 + alpha |grad phi|^2. The QRE must therefore be

        L = -sum ln(eigenvalue) = -ln(1 + alpha |nabla phi|^2)

    which is [P1] Eq. (20) — derived independently by the warm-up route.
    Agreement here means open items 1-2 are correctly resolved.
    """
    alpha = 0.7
    g, g_inv = minkowski_d4()
    grad = np.zeros(4)
    grad[1] = np.sqrt(grad2)

    blocks = matter_blocks(1.0 + 0j, grad, m_sq=0.0, xi=0.0, ricci_scalar=0.0)
    th = theta_sectors(g, g_inv, blocks, zero_curvature(), alpha=alpha, beta=0.0)

    w = eigenvalues(th[1])
    got = -np.sum(np.log(w))
    expect = -np.log(1.0 + alpha * grad2)
    assert got == pytest.approx(expect, rel=1e-11, abs=1e-13)


def test_theta1_eigenvalues_are_one_plus_alpha_grad2():
    alpha, grad2 = 0.4, 0.25
    g, g_inv = minkowski_d4()
    grad = np.zeros(4)
    grad[1] = np.sqrt(grad2)
    blocks = matter_blocks(1.0 + 0j, grad)
    th = theta_sectors(g, g_inv, blocks, zero_curvature(), alpha=alpha, beta=0.0)
    w = np.sort(eigenvalues(th[1]))
    expected = np.sort([1.0, 1.0, 1.0, 1.0 + alpha * grad2])
    assert np.allclose(w, expected, atol=1e-12)


def test_theta2_with_curvature_has_six_modes():
    """Sector 2 is 6x6 at d=4 and reduces to I when R_2 = 0."""
    g, g_inv = minkowski_d4()
    blocks = matter_blocks(1.0 + 0j, np.zeros(4))
    th = theta_sectors(g, g_inv, blocks, zero_curvature(), alpha=0.1, beta=0.1)
    assert th[2].shape == (6, 6)
    assert np.allclose(th[2], np.eye(6))


def test_effective_degrees_of_freedom_cast_to_real_correctly():
    """For a real scalar, Theta_(1) must be real symmetric when g is flat."""
    g, g_inv = minkowski_d4()
    grad = np.array([0.0, 0.2, 0.1, 0.0])
    blocks = matter_blocks(1.0 + 0j, grad)
    th = theta_sectors(g, g_inv, blocks, zero_curvature(), alpha=0.3, beta=0.0)
    assert np.allclose(th[1], th[1].T)


# --------------------------------------------------------------------------
# Dressed current, [2611.09737] Eq. 19-22
# --------------------------------------------------------------------------


def test_dressed_current_rank_one_matches_direct_inverse():
    """Eq. (22) must equal the direct J = G_(1) d phi, with G_(1) = Theta_(1)^{-1}.

    Theta_(1) = A_1 + alpha c c^dag with c = grad phi, matching Eq. (17).
    """
    alpha = 0.4
    grad = np.array([0.0, 0.3, -0.1, 0.2], dtype=complex)
    A1 = np.eye(4)

    theta1 = A1 + alpha * np.outer(np.conj(grad), grad)
    direct = dressed_current(theta1, grad)
    closed = dressed_current_rank_one(A1, grad, alpha)
    assert np.allclose(closed, direct, atol=1e-12)


def test_dressed_current_rank_one_with_curvature_A1():
    """Same, but with a non-trivial A_1 (mimicking -beta R_(1) g^{-1})."""
    alpha = 0.25
    grad = np.array([0.0, 0.3, -0.1, 0.2], dtype=complex)
    A1 = np.eye(4) + 0.1 * np.diag([0.0, 1.0, 1.0, 1.0])

    theta1 = A1 + alpha * np.outer(np.conj(grad), grad)
    direct = dressed_current(theta1, grad)
    closed = dressed_current_rank_one(np.linalg.inv(A1), grad, alpha)
    assert np.allclose(closed, direct, atol=1e-12)


def test_rank_one_inverse_singularity_is_reported():
    """1 + alpha X_beta = 0 must be reported, not silently produce garbage."""
    grad = np.array([0.0, 1.0, 0.0, 0.0], dtype=complex)
    A1 = np.eye(4)
    with pytest.raises(ValueError, match="rank-one inverse formula is invalid"):
        dressed_current_rank_one(A1, grad, alpha=-1.0)


# --------------------------------------------------------------------------
# Cross-check against the old warm-up only implementation
# --------------------------------------------------------------------------


def test_warmup_metric_still_available():
    g, _ = minkowski_d4()
    grad = np.array([0.0, 0.5, 0.0, 0.0])
    G = warmup_induced_metric(g, grad, 0.2)
    assert np.allclose(G, g + 0.2 * np.outer(grad, grad))


# --------------------------------------------------------------------------
# The general Dirac-Kahler branch, now wired to the real codifferential
# --------------------------------------------------------------------------


def test_general_branch_requires_derivative_data():
    """The general branch must refuse to guess at gamma/g_inv rather than stub."""
    z = np.zeros((4, 4), dtype=complex)
    z[0, 1] = 1.0
    z[1, 0] = -1.0
    with pytest.raises(ValueError, match="needs dphi, domega, gamma, g_inv"):
        matter_blocks(1.0 + 0j, np.ones(4), omega=np.ones(4), zeta=z)


def test_general_branch_with_flat_connection_reduces_to_scalar():
    """With omega = zeta = 0 supplied explicitly the blocks must match Eq. 14."""
    d = 3
    gamma = np.zeros((d, d, d))
    g_inv = np.eye(d)
    grad = np.array([0.0, 0.3, -0.2])
    dphi = grad.copy()

    pure = matter_blocks(1.0 + 0j, grad)

    # Explicitly pass a vanishing one-form and two-form; D|Phi> then equals d(phi)
    # in the one-form slot, so M_(1) must be identical.
    general = matter_blocks(
        1.0 + 0j,
        grad,
        omega=np.zeros(d),
        zeta=None,
        dphi=dphi,
        domega=np.zeros((d, d)),
        gamma=gamma,
        g_inv=g_inv,
    )
    assert np.allclose(general[1], pure[1])
    assert np.allclose(general[0], pure[0])


def test_general_branch_two_form_block_from_d_omega():
    """M_(2) = (d omega) x conj(d omega); zero iff omega is closed."""
    d = 3
    gamma = np.zeros((d, d, d))
    g_inv = np.eye(d)
    omega = np.array([1.0, 2.0, 3.0], dtype=complex)

    # A closed one-form (constant) gives a vanishing two-form block.
    blocks_closed = matter_blocks(
        0.0 + 0j, np.zeros(d), omega=omega, dphi=np.zeros(d),
        domega=np.zeros((d, d)), gamma=gamma, g_inv=g_inv,
    )
    assert np.allclose(blocks_closed[2], 0.0)

    # A non-closed one-form gives a nonzero block.
    domega = np.zeros((d, d), dtype=complex)
    domega[0, 1] = 1.0
    blocks_open = matter_blocks(
        0.0 + 0j, np.zeros(d), omega=omega, dphi=np.zeros(d),
        domega=domega, gamma=gamma, g_inv=g_inv,
    )
    assert np.max(np.abs(blocks_open[2])) > 0.0


def test_general_branch_zero_form_gains_div_omega():
    """M_(0) picks up |delta omega|^2 once a one-form is present."""
    d = 3
    gamma = np.zeros((d, d, d))
    g_inv = np.eye(d)
    omega = np.array([1.0, 0.0, 0.0], dtype=complex)
    # d_0 omega_0 = 2 => div omega = 2 => delta omega = -2
    domega = np.zeros((d, d), dtype=complex)
    domega[0, 0] = 2.0

    blocks = matter_blocks(
        0.0 + 0j, np.zeros(d), omega=omega, dphi=np.zeros(d),
        domega=domega, gamma=gamma, g_inv=g_inv,
    )
    assert blocks[0].reshape(()).real == pytest.approx(4.0)


# --------------------------------------------------------------------------
# D.1: which Theta_(1) index convention is correct
# --------------------------------------------------------------------------


def test_raised_index_theta1_is_the_one_that_reproduces_the_closed_form():
    """docs/validation.md D.1, resolved by measurement.

    [P1] Eq. (57) writes Theta_(1) with both indices down; [P7] Eq. (16)-(17) and
    [P1] Eq. (10) require one index raised. On a non-diagonal Lorentzian metric
    the two matrices differ, so exactly one can reproduce the closed form
    L = -ln(1 + alpha |grad phi|^2) of [P1] Eq. (20). The raised form does, to
    machine precision; the all-lower form never does.

    If a future paper revision changes Eq. (57), this test is the place to look.
    """
    from scipy.linalg import eigvals

    # Non-diagonal: with a diagonal metric the two conventions coincide and the
    # test would pass for the wrong reason.
    g = np.array(
        [
            [-1.0, 0.3, 0.0, 0.0],
            [0.3, 1.0, 0.1, 0.0],
            [0.0, 0.1, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    g_inv = np.linalg.inv(g)
    d = g.shape[0]
    alpha = 0.4
    grad = np.array([0.5, -0.2, 0.3, 0.1])
    M = np.outer(grad, grad)

    Th_raised = np.eye(d) + alpha * (M @ g_inv)
    Th_lower = np.eye(d) + alpha * M

    assert not np.allclose(Th_raised, Th_lower)

    closed_form = -np.log(1.0 + alpha * float(grad @ g_inv @ grad))
    L_raised = -np.sum(np.log(eigvals(Th_raised))).real
    L_lower = -np.sum(np.log(eigvals(Th_lower))).real

    assert L_raised == pytest.approx(closed_form, abs=1e-12)
    assert abs(L_lower - closed_form) > 1e-2


def test_raised_index_theta1_holds_for_random_lorentzian_metrics():
    """The same comparison over random metrics, to rule out a lucky point."""
    from scipy.linalg import eigvals

    rng = np.random.default_rng(11)
    checked = 0
    for _ in range(6):
        A = rng.normal(size=(4, 4))
        g = A + A.T
        g = g - np.diag(np.abs(np.diag(g))) - 2.0 * np.eye(4)
        g_inv = np.linalg.inv(g)
        alpha = float(rng.uniform(0.1, 0.9))
        grad = rng.normal(size=4)
        M = np.outer(grad, grad)

        norm_sq = float(grad @ g_inv @ grad)
        if 1.0 + alpha * norm_sq <= 1e-6:
            continue  # closed form undefined; skip rather than take a log of <=0

        L_raised = -np.sum(np.log(eigvals(np.eye(4) + alpha * (M @ g_inv)))).real
        L_lower = -np.sum(np.log(eigvals(np.eye(4) + alpha * M))).real
        closed_form = -np.log(1.0 + alpha * norm_sq)

        assert L_raised == pytest.approx(closed_form, abs=1e-10)
        assert abs(L_lower - closed_form) > 1e-3
        checked += 1
    assert checked >= 4
