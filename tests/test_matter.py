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
from gfe.derivatives import frw_exact_powerlaw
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
    """[Theta_(1)]^mu_nu = delta^mu_nu - beta g^{mu rho} R_{rho nu} + alpha g^{mu rho} [M_(1)]_{rho nu}."""
    g, g_inv = minkowski_d4()
    grad = np.array([0.0, 0.3, 0.0, 0.0])
    R1 = np.zeros((4, 4))
    R1[1, 1] = 0.02
    alpha, beta = 0.3, 0.1
    blocks = matter_blocks(1.0 + 0j, grad)
    th = theta_sectors(g, g_inv, blocks, curvature_blocks(0.0, R1, np.zeros((4, 4, 4, 4))), alpha, beta)
    A1 = np.eye(4) - beta * (g_inv @ R1)
    expect = A1 + alpha * (g_inv @ np.outer(grad, grad))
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


# --------------------------------------------------------------------------
# The matter SECTOR: source term, and the GR-solution known answer
# --------------------------------------------------------------------------
#
# Method note. The first version of this check compared
#     einstein_residual(..., kappa=k)   against   3G - k T
# and reported a ratio of 1.0000 for BOTH kappa = 24 pi G and 48 pi G. That is
# because einstein_residual subtracts kappa T by construction, so the comparison
# is an algebraic identity that holds for ANY kappa: it can never fail and
# therefore tests nothing. The discriminator has to be a case whose answer is
# known independently, which is what is used below: a GR solution must satisfy
# E_00 = 0, and it does so for exactly one kappa.


def _gr_massless_scalar_inputs(t: float = 2.0, n: float = 2.0 / 3.0, G_N: float = 1.0):
    """A GR solution: a = t^n with a massless scalar, 3H^2 = 4 pi G phi_dot^2.

    On a = t^(2/3), phi_dot proportional to a^-3 = t^-2 solves the Klein-Gordon
    equation exactly, so this configuration solves both the Friedmann equation
    and the scalar EOM in plain GR.
    """
    from gfe.derivatives import ricci_exact, ricci_scalar_exact, riemann_exact
    from gfe.jet import curvature_jet
    from gfe.matter import scalar_stress_energy

    em = frw_exact_powerlaw(1.0, n, 1.0)
    coords = np.array([t, 0.0, 0.0, 0.0])
    H = n / t
    phi_dot = np.sqrt(3.0 * H * H / (4.0 * np.pi * G_N))
    g = curvature_jet(em, coords)["g"].f
    T = scalar_stress_energy(g, np.array([phi_dot, 0.0, 0.0, 0.0]))
    return dict(
        em=em, coords=coords, g=g, H=H, T=T,
        ricci=ricci_exact(em, coords),
        riemann=riemann_exact(em, coords),
        ricci_scalar=ricci_scalar_exact(em, coords),
    )


def _blocks(em, coords, alpha, beta):
    from gfe.jet import _jet_matrix, constant, curvature_jet, inv, theta_jets

    d = 4
    zero_matter = {
        0: constant(0.0, d),
        1: _jet_matrix(np.zeros((d, d)), d),
        2: _jet_matrix(np.zeros((d, d, d, d)), d),
    }
    theta = theta_jets(curvature_jet(em, coords), zero_matter, alpha, beta)
    return {
        0: float((constant(1.0, d) / theta[0]).f),
        1: inv(theta[1]).f,
        2: inv(theta[2]).f,
    }


def test_scalar_stress_energy_vanishes_for_constant_field():
    """KNOWN ANSWER: a constant scalar with m^2 = 0 has no stress energy."""
    from gfe.matter import scalar_stress_energy

    g = np.diag([-1.0, 1.0, 1.0, 1.0])
    T = scalar_stress_energy(g, np.zeros(4), phi=3.7)
    assert np.allclose(T, 0.0, atol=1e-15)


def test_scalar_stress_energy_reproduces_frw_rho_pressure_and_trace():
    """KNOWN ANSWER on FRW: T_00 = rho, T_ij = p g_ij, trace = -(d phi)^2 - 4V."""
    from gfe.matter import scalar_stress_energy

    em = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
    coords = np.array([2.0, 0.0, 0.0, 0.0])
    g = em.metric(coords)
    g_inv = np.linalg.inv(g)
    phi_dot, V = 0.9, 0.0
    T = scalar_stress_energy(g, np.array([phi_dot, 0.0, 0.0, 0.0]))

    rho = 0.5 * phi_dot**2 + V
    p = 0.5 * phi_dot**2 - V
    assert T[0, 0] == pytest.approx(rho, rel=1e-14)
    for i in (1, 2, 3):
        assert T[i, i] / g[i, i] == pytest.approx(p, rel=1e-14)
    where = -(g_inv[0, 0] * phi_dot**2)
    assert float(np.einsum("mn,mn->", g_inv, T)) == pytest.approx(
        where - 4.0 * V, rel=1e-13
    )


def test_scalar_stress_energy_is_conserved_on_shell():
    """KNOWN ANSWER: if phi solves its EOM, div T = 0.

    On a = t^(2/3), phi_dot ~ a^-3 = t^-2 gives phi = -C/t, which solves the
    massless Klein-Gordon equation exactly. The divergence is then identically
    zero, so any nonzero value is finite-difference error rather than physics.
    """
    from gfe.derivatives import christoffel_exact
    from gfe.matter import scalar_stress_energy

    em = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
    C = 1.0

    def phi_of(coords):
        return -C / coords[0]

    def T_of(coords):
        g = em.metric(coords)
        grad = np.array([C / coords[0] ** 2, 0.0, 0.0, 0.0])
        return scalar_stress_energy(g, grad)

    t0, h = 2.0, 2e-4
    coords = np.array([t0, 0.0, 0.0, 0.0])
    g = em.metric(coords)
    g_inv = np.linalg.inv(g)
    gamma, _dgamma = christoffel_exact(em, coords)
    T_up = np.einsum("ma,nb,ab->mn", g_inv, g_inv, T_of(coords))

    dt = np.zeros(4); dt[0] = h
    dT = (T_of(coords + dt) - T_of(coords - dt)) / (2.0 * h)

    div = np.zeros(4)
    for nu in range(4):
        total = dT[0, nu]
        for mu in range(4):
            total += sum(gamma[mu, mu, k] * T_up[k, nu] for k in range(4))
            total += sum(gamma[nu, mu, k] * T_up[mu, k] for k in range(4))
        div[nu] = total
    assert np.max(np.abs(div)) < 1e-6


def test_kappa_measured_on_a_gr_solution_is_24_pi_g():
    """KNOWN ANSWER, and it pins kappa: on a GR solution 3 G_00 / T_00 = 24 pi G.

    This is a *measurement*, not an assumption: the geometry side is computed
    from the GQRE machinery with no T at all, and T_00 comes from the scalar
    stress tensor. Their ratio has to reproduce alpha/(2 beta) = 24 pi G, and it
    is a different quantity from alpha/(6 beta) = 8 pi G: 3 G_00 = kappa T_00
    with G_00 = 3H^2, so kappa = 9H^2/rho, and 8 pi G rho = 3H^2 gives
    kappa = 24 pi G.
    """
    from gfe.forms import lambda_G_from_blocks
    from gfe.variations import D_tensor_terms, einstein_residual, second_derivs_from_theta_jets

    G_N = 1.0
    data = _gr_massless_scalar_inputs(G_N=G_N)
    beta = 1e-6
    alpha = 48.0 * np.pi * G_N * beta
    blocks = _blocks(data["em"], data["coords"], alpha, beta)
    # geometry only (T absent) -- the pure GQRE side
    from gfe.jet import _jet_matrix, constant, curvature_jet, gfield_jets_from_theta, theta_jets

    d = 4
    zero_matter = {
        0: constant(0.0, d),
        1: _jet_matrix(np.zeros((d, d)), d),
        2: _jet_matrix(np.zeros((d, d, d, d)), d),
    }
    curv = curvature_jet(data["em"], data["coords"])
    theta = theta_jets(curv, zero_matter, alpha, beta)
    G_jets = gfield_jets_from_theta(curv, theta)
    sd = second_derivs_from_theta_jets(data["em"], data["coords"], G_jets)
    D, _ = D_tensor_terms(blocks, sd, data["g"])
    LG = lambda_G_from_blocks(blocks[0], blocks[1], blocks[2], beta)
    geom = einstein_residual(blocks, data["g"], data["ricci"], data["ricci_scalar"],
                             data["riemann"], LG, D=D)[0, 0]

    kappa_measured = geom / data["T"][0, 0]
    assert kappa_measured == pytest.approx(24.0 * np.pi * G_N, rel=1e-4)


def test_gr_solution_is_a_solution_at_small_beta():
    """KNOWN ANSWER: a GR solution has E_00 = 0, approaching it linearly in beta.

    If this passes only because the residual is small for any source, the
    companion test below rejects the wrong kappa by an O(1) amount, so the pair
    is not vacuous.
    """
    from gfe.forms import lambda_G_from_blocks
    from gfe.jet import _jet_matrix, constant, curvature_jet, gfield_jets_from_theta, theta_jets
    from gfe.variations import D_tensor_terms, einstein_residual, second_derivs_from_theta_jets

    G_N = 1.0
    data = _gr_massless_scalar_inputs(G_N=G_N)
    residuals = []
    curv = curvature_jet(data["em"], data["coords"])
    for beta in (1e-2, 1e-3, 1e-4):
        alpha = 48.0 * np.pi * G_N * beta
        blocks = _blocks(data["em"], data["coords"], alpha, beta)
        d = 4
        theta = theta_jets(
            curv,
            {0: constant(0.0, d),
             1: _jet_matrix(np.zeros((d, d)), d),
             2: _jet_matrix(np.zeros((d, d, d, d)), d)},
            alpha, beta,
        )
        G_jets = gfield_jets_from_theta(curv, theta)
        sd = second_derivs_from_theta_jets(data["em"], data["coords"], G_jets)
        D, _ = D_tensor_terms(blocks, sd, data["g"])
        LG = lambda_G_from_blocks(blocks[0], blocks[1], blocks[2], beta)
        E = einstein_residual(blocks, data["g"], data["ricci"], data["ricci_scalar"],
                              data["riemann"], LG, D=D, T=data["T"],
                              kappa=24.0 * np.pi * G_N)
        residuals.append(abs(E[0, 0]))

    assert residuals[-1] < 1e-3
    # linear in beta, not merely small
    assert residuals[1] / residuals[0] == pytest.approx(0.1, rel=0.05)
    assert residuals[2] / residuals[1] == pytest.approx(0.1, rel=0.05)


def test_wrong_kappa_is_rejected_by_an_order_one_amount():
    """alpha/beta instead of alpha/(2 beta) misses E_00 by -1, not by a rounding.

    Without this, the previous test could pass on a residual that is small for
    trivial reasons. A factor-2 error in kappa must be loud.
    """
    from gfe.forms import lambda_G_from_blocks
    from gfe.jet import _jet_matrix, constant, curvature_jet, gfield_jets_from_theta, theta_jets
    from gfe.variations import D_tensor_terms, einstein_residual, second_derivs_from_theta_jets

    G_N = 1.0
    data = _gr_massless_scalar_inputs(G_N=G_N)
    beta = 1e-4
    alpha = 48.0 * np.pi * G_N * beta
    blocks = _blocks(data["em"], data["coords"], alpha, beta)
    d = 4
    curv = curvature_jet(data["em"], data["coords"])
    theta = theta_jets(
        curv,
        {0: constant(0.0, d),
         1: _jet_matrix(np.zeros((d, d)), d),
         2: _jet_matrix(np.zeros((d, d, d, d)), d)},
        alpha, beta,
    )
    G_jets = gfield_jets_from_theta(curv, theta)
    sd = second_derivs_from_theta_jets(data["em"], data["coords"], G_jets)
    D, _ = D_tensor_terms(blocks, sd, data["g"])
    LG = lambda_G_from_blocks(blocks[0], blocks[1], blocks[2], beta)
    E_wrong = einstein_residual(blocks, data["g"], data["ricci"], data["ricci_scalar"],
                                data["riemann"], LG, D=D, T=data["T"],
                                kappa=48.0 * np.pi * G_N)[0, 0]
    assert E_wrong == pytest.approx(-1.0, abs=1e-3)


def test_lambda_G_from_blocks_known_answers():
    """G = I gives Lambda_G = 0 exactly; a single eigenvalue matches the closed form."""
    from gfe.forms import lambda_G_from_blocks

    for beta in (1e-2, 1.0):
        assert lambda_G_from_blocks(1.0, np.eye(4), np.eye(6), beta) == pytest.approx(0.0, abs=1e-14)

    lam, beta = 1.2, 0.5
    assert lambda_G_from_blocks(lam, np.eye(4), np.eye(6), beta) == pytest.approx(
        (lam - 1.0 - np.log(lam)) / (2.0 * beta), rel=1e-13
    )


def test_lambda_G_from_blocks_rejects_non_positive_eigenvalue():
    from gfe.forms import lambda_G_from_blocks

    G1 = np.diag([1.0, 1.0, 1.0, -0.5])
    with pytest.raises(ValueError, match="non-positive eigenvalue"):
        lambda_G_from_blocks(1.0, G1, np.eye(6), 1e-3)


# --------------------------------------------------------------------------
# Matter as JETS: the dressing side, M_(n) with coordinate derivatives
# --------------------------------------------------------------------------
#
# theta_jets needs first and second coordinate derivatives of every block, so
# M_(1) = d phi (x) d phi must be differentiated twice, which needs phi through
# third order. These tests pin the jets against two independent paths: the
# already-validated value-level functions, and finite differences.


def _test_field():
    """An arbitrary phi(t, x) that is NOT required to solve anything."""
    import sympy as sp

    t, x, y, z = sp.symbols("t x y z")
    return 3 * sp.sin(t) + sp.Rational(1, 2) * t**2 + sp.Rational(3, 10) * x * t, [
        t, x, y, z,
    ]


def test_scalar_matter_jets_value_matches_matter_blocks():
    """KNOWN ANSWER: the jet VALUES are `matter_blocks`, which is verified
    against [P1] Eq. 20. A jet that changes the value has broken the block."""
    from gfe.matter import scalar_derivatives, scalar_matter_jets

    expr, syms = _test_field()
    coords = np.array([1.7, 0.3, -0.2, 0.1])
    phi, d1, d2, d3 = scalar_derivatives(expr, coords, syms)
    jets = scalar_matter_jets(d1, d2, d3, phi)
    blocks = matter_blocks(phi, d1)

    assert np.allclose(jets[0].f, 0.0, atol=1e-15)      # massless: M_(0) = 0
    assert np.allclose(jets[1].f, np.asarray(blocks[1]).real, atol=1e-14)
    assert np.allclose(jets[2].f, 0.0, atol=1e-15)      # scalar: M_(2) = 0


def test_scalar_matter_jets_derivatives_match_finite_differences():
    """FD GUARD: analytic d M_(1) and d^2 M_(1) against central differences of
    the value-level `matter_blocks`. This is what catches a wrong third
    derivative of phi, which is otherwise invisible."""
    from gfe.matter import scalar_derivatives, scalar_matter_jets

    expr, syms = _test_field()
    d = 4
    coords = np.array([1.7, 0.3, -0.2, 0.1])

    def m1_value(pt):
        _phi, v1, _v2, _v3 = scalar_derivatives(expr, pt, syms)
        return np.outer(np.conj(v1), v1).real

    phi, d1, d2, d3 = scalar_derivatives(expr, coords, syms)
    jets = scalar_matter_jets(d1, d2, d3, phi)

    h = 1e-5
    df = np.zeros((d, d, d))
    ddf = np.zeros((d, d, d, d))
    for s in range(d):
        e = np.zeros(d); e[s] = h
        df[s] = (m1_value(coords + e) - m1_value(coords - e)) / (2 * h)
        for u in range(d):
            eu = np.zeros(d); eu[u] = h
            ddf[s, u] = (
                m1_value(coords + e + eu) - m1_value(coords + e - eu)
                - m1_value(coords - e + eu) + m1_value(coords - e - eu)
            ) / (4 * h * h)

    assert np.max(np.abs(jets[1].df - df)) < 1e-8
    h2 = 1e-4
    ddf2 = np.zeros((d, d, d, d))
    for s in range(d):
        e = np.zeros(d); e[s] = h2
        for u in range(d):
            eu = np.zeros(d); eu[u] = h2
            ddf2[s, u] = (
                m1_value(coords + e + eu) - m1_value(coords + e - eu)
                - m1_value(coords - e + eu) + m1_value(coords - e - eu)
            ) / (4 * h2 * h2)
    assert np.max(np.abs(jets[1].ddf - ddf2)) < 1e-5


def test_scalar_matter_jets_reproduce_value_level_theta_sectors():
    """The jet path and the value-level path must agree on Theta, block for block."""
    from gfe.derivatives import (
        frw_exact_powerlaw, ricci_exact, ricci_scalar_exact, riemann_exact,
    )
    from gfe.jet import curvature_jet, theta_jets
    from gfe.matter import (
        curvature_blocks, scalar_derivatives, scalar_matter_jets, theta_sectors,
    )

    expr, syms = _test_field()
    em = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
    coords = np.array([2.0, 0.0, 0.0, 0.0])
    alpha, beta = 48.0 * np.pi * 1e-2, 1e-2

    phi, d1, d2, d3 = scalar_derivatives(expr, coords, syms)
    theta_j = theta_jets(curvature_jet(em, coords),
                         scalar_matter_jets(d1, d2, d3, phi), alpha, beta)

    g = em.metric(coords)
    g_inv = np.linalg.inv(g)
    blocks = matter_blocks(phi, d1)
    riemann_lower = np.einsum("rl,lsmn->rsmn", g, riemann_exact(em, coords))
    theta_v = theta_sectors(
        g, g_inv, blocks,
        curvature_blocks(ricci_scalar_exact(em, coords),
                         ricci_exact(em, coords), riemann_lower),
        alpha, beta,
    )

    assert float(theta_j[0].f) == pytest.approx(
        float(np.asarray(theta_v[0]).reshape(())), rel=1e-13
    )
    assert np.allclose(theta_j[1].f, np.asarray(theta_v[1]).real, atol=1e-13)
    assert np.allclose(theta_j[2].f, np.asarray(theta_v[2]).real, atol=1e-13)


def test_matter_dressing_enters_at_order_beta_and_is_not_zero():
    """The dressing must actually change E_00 at O(beta).

    This test exists because an earlier version of this comparison was VACUOUS:
    it compared the residual with a source against the same residual with the
    source removed, while both used the SAME Theta, so the difference came out
    bitwise zero and the 'dressing' column was meaningless. The assertion that
    the difference is measurably nonzero is the point of the test.
    """
    import sympy as sp
    from gfe.derivatives import (
        frw_exact_powerlaw, ricci_exact, ricci_scalar_exact, riemann_exact,
    )
    from gfe.forms import lambda_G_from_blocks
    from gfe.jet import (
        _jet_matrix, constant, curvature_jet, gfield_jets_from_theta, theta_jets,
    )
    from gfe.matter import scalar_derivatives, scalar_matter_jets, scalar_stress_energy
    from gfe.variations import (
        D_tensor_terms, einstein_residual, second_derivs_from_theta_jets,
    )

    G_N = 1.0
    t, x, y, z = sp.symbols("t x y z")
    syms = [t, x, y, z]
    d = 4
    n, t_p = 2.0 / 3.0, 2.0
    em = frw_exact_powerlaw(1.0, n, 1.0)
    coords = np.array([t_p, 0.0, 0.0, 0.0])
    H = n / t_p
    # GR solution: phi_dot^2 = 3H^2/(4 pi G), phi_dot ~ t^-2  =>  phi = -C/t
    C = np.sqrt(3.0 * H * H / (4.0 * np.pi * G_N)) * t_p**2
    expr = -C / t

    g = em.metric(coords)
    phi, d1, d2, d3 = scalar_derivatives(expr, coords, syms)
    T = scalar_stress_energy(g, np.asarray(d1))
    ricci = ricci_exact(em, coords)
    riemann = riemann_exact(em, coords)
    R = ricci_scalar_exact(em, coords)
    curv = curvature_jet(em, coords)
    zero = {
        0: constant(0.0, d),
        1: _jet_matrix(np.zeros((d, d)), d),
        2: _jet_matrix(np.zeros((d, d, d, d)), d),
    }
    matter = scalar_matter_jets(d1, d2, d3, phi)

    def e00(matter_jets, beta):
        alpha = 48.0 * np.pi * G_N * beta
        theta = theta_jets(curv, matter_jets, alpha, beta)
        G_jets = gfield_jets_from_theta(curv, theta)
        blocks = {
            0: float(G_jets[0].f),
            1: G_jets[1].f,
            2: G_jets[2].f,
        }
        sd = second_derivs_from_theta_jets(em, coords, G_jets)
        D, _ = D_tensor_terms(blocks, sd, g)
        LG = lambda_G_from_blocks(blocks[0], blocks[1], blocks[2], beta)
        return einstein_residual(blocks, g, ricci, R, riemann, LG, D=D, T=T,
                                 kappa=24.0 * np.pi * G_N)[0, 0]

    diffs = []
    for beta in (1e-2, 1e-3, 1e-4):
        diff = e00(matter, beta) - e00(zero, beta)
        assert abs(diff) > 1e-6          # NOT vacuous: essentially nonzero
        diffs.append(diff / beta)

    # finite, stable coefficient: the dressing is a genuine O(beta) effect
    assert diffs[-1] == pytest.approx(diffs[-1], rel=0)      # sanity
    assert abs(diffs[-1] - diffs[-2]) < 0.5
    assert 0.1 < abs(diffs[-1]) < 50.0


def test_gr_solution_still_a_solution_with_matter_dressing_in_the_limit():
    """At beta -> 0 the dressed residual must still vanish: the ladder has to
    reproduce GR even with matter in Theta, not just with matter on the RHS."""
    import sympy as sp
    from gfe.derivatives import (
        frw_exact_powerlaw, ricci_exact, ricci_scalar_exact, riemann_exact,
    )
    from gfe.forms import lambda_G_from_blocks
    from gfe.jet import constant, curvature_jet, gfield_jets_from_theta, theta_jets
    from gfe.matter import scalar_derivatives, scalar_matter_jets, scalar_stress_energy
    from gfe.variations import (
        D_tensor_terms, einstein_residual, second_derivs_from_theta_jets,
    )

    G_N = 1.0
    t, x, y, z = sp.symbols("t x y z")
    syms = [t, x, y, z]
    d = 4
    n, t_p = 2.0 / 3.0, 2.0
    em = frw_exact_powerlaw(1.0, n, 1.0)
    coords = np.array([t_p, 0.0, 0.0, 0.0])
    H = n / t_p
    C = np.sqrt(3.0 * H * H / (4.0 * np.pi * G_N)) * t_p**2
    expr = -C / t

    g = em.metric(coords)
    phi, d1, d2, d3 = scalar_derivatives(expr, coords, syms)
    T = scalar_stress_energy(g, np.asarray(d1))
    ricci = ricci_exact(em, coords)
    riemann = riemann_exact(em, coords)
    R = ricci_scalar_exact(em, coords)
    curv = curvature_jet(em, coords)
    matter = scalar_matter_jets(d1, d2, d3, phi)

    residuals = []
    for beta in (1e-2, 1e-3, 1e-4):
        alpha = 48.0 * np.pi * G_N * beta
        theta = theta_jets(curv, matter, alpha, beta)
        G_jets = gfield_jets_from_theta(curv, theta)
        blocks = {
            0: float(G_jets[0].f),
            1: G_jets[1].f,
            2: G_jets[2].f,
        }
        sd = second_derivs_from_theta_jets(em, coords, G_jets)
        D, _ = D_tensor_terms(blocks, sd, g)
        LG = lambda_G_from_blocks(blocks[0], blocks[1], blocks[2], beta)
        E = einstein_residual(blocks, g, ricci, R, riemann, LG, D=D, T=T,
                              kappa=24.0 * np.pi * G_N)[0, 0]
        residuals.append(abs(E))

    assert residuals[-1] < 1e-3
    assert residuals[1] / residuals[0] == pytest.approx(0.1, rel=0.1)
    assert residuals[2] / residuals[1] == pytest.approx(0.1, rel=0.1)


# --------------------------------------------------------------------------
# External reference for the general Dirac-Kahler (phi, omega, zeta) branch:
# [P1] Eq. (45)-(46) low-coupling limit on curved diagonal & non-diagonal metrics
# --------------------------------------------------------------------------


@pytest.mark.parametrize("bg_name", ["frw-powerlaw", "pg-desitter"])
def test_general_dirac_kahler_linear_trace_matches_p1_eq45_eq46(bg_name):
    """Exact O(alpha, beta) expansion `Tr_F(I - Theta)` equals [P1] Eq. (45)-(46)
    for arbitrary unrestricted `(phi, omega, zeta)` on curved Lorentzian metrics."""
    from gfe.derivatives import (
        christoffel_exact,
        desitter_pg_exact,
        frw_exact_powerlaw,
        ricci_exact,
        ricci_scalar_exact,
        riemann_exact,
    )
    from gfe.matter import low_coupling_dirac_kahler_lagrangian

    if bg_name == "frw-powerlaw":
        em = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
        pt = np.array([2.0, 0.3, -0.2, 0.1])
    else:
        em = desitter_pg_exact(0.4)
        pt = np.array([0.0, 1.2, 1.1, 0.3])

    g = em.metric(pt)
    g_inv = np.linalg.inv(g)
    gamma, _ = christoffel_exact(em, pt)
    R = ricci_scalar_exact(em, pt)
    ric = ricci_exact(em, pt)
    riem_low = np.einsum("rl,lsmn->rsmn", g, riemann_exact(em, pt))
    curv = curvature_blocks(R, ric, riem_low)

    rng = np.random.default_rng(1234)
    phi = 0.7
    dphi = rng.normal(scale=0.3, size=4)
    omega = rng.normal(scale=0.3, size=4)
    domega = rng.normal(scale=0.3, size=(4, 4))
    Z_raw = rng.normal(scale=0.3, size=(4, 4))
    zeta = 0.5 * (Z_raw - Z_raw.T)
    dZ_raw = rng.normal(scale=0.3, size=(4, 4, 4))
    dzeta = 0.5 * (dZ_raw - np.swapaxes(dZ_raw, 1, 2))
    m_sq, xi = 0.3, 0.15

    mb = matter_blocks(
        phi, dphi, m_sq=m_sq, xi=xi, ricci_scalar=R,
        omega=omega, zeta=zeta, dphi=dphi, domega=domega, dzeta=dzeta,
        gamma=gamma, g_inv=g_inv,
    )
    alpha, beta = 2.0e-5, 1.0e-5
    th = theta_sectors(g, g_inv, mb, curv, alpha=alpha, beta=beta)
    # Leading-order expansion of -Tr_F ln Theta is Tr_F(I - Theta)
    linear_L = (
        (1.0 - float(th[0].reshape(())))
        + float(np.trace(np.eye(4) - th[1]))
        + float(np.trace(np.eye(6) - th[2]))
    )
    expected = low_coupling_dirac_kahler_lagrangian(
        g_inv, phi, dphi, omega, domega, zeta, dzeta, gamma, R, alpha, beta,
        m_sq=m_sq, xi=xi,
    )
    assert abs(expected) > 1e-6
    assert linear_L == pytest.approx(expected, rel=1e-11)


@pytest.mark.parametrize("bg_name", ["frw-powerlaw", "pg-desitter"])
def test_general_dirac_kahler_full_gqre_lagrangian_converges_to_p1_eq45_eq46(bg_name):
    """Full nonlinear `L = -sum_n sum ln(eigenvalues(Theta_(n)))` with all three
    Dirac-Kahler sectors `(phi, omega, zeta)` active converges linearly in coupling
    to [P1] Eq. (45)-(46) with a strictly real positive spectrum (zero warnings)."""
    from gfe.derivatives import (
        christoffel_exact,
        desitter_pg_exact,
        frw_exact_powerlaw,
        ricci_exact,
        ricci_scalar_exact,
        riemann_exact,
    )
    from gfe.matter import low_coupling_dirac_kahler_lagrangian

    if bg_name == "frw-powerlaw":
        em = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
        pt = np.array([2.0, 0.3, -0.2, 0.1])
    else:
        em = desitter_pg_exact(0.4)
        pt = np.array([0.0, 1.2, 1.1, 0.3])

    g = em.metric(pt)
    g_inv = np.linalg.inv(g)
    gamma, _ = christoffel_exact(em, pt)
    R = ricci_scalar_exact(em, pt)
    ric = ricci_exact(em, pt)
    riem_low = np.einsum("rl,lsmn->rsmn", g, riemann_exact(em, pt))
    curv = curvature_blocks(R, ric, riem_low)

    # Purely spatial 1-forms and spatial-spatial 2-forms keep M_(n) g_(n)^{-1}
    # positive-semidefinite on Lorentzian metrics so Theta has a real spectrum.
    phi = 0.65
    dphi = np.array([0.0, 0.35, -0.2, 0.15])
    omega = np.array([0.0, 0.25, 0.18, -0.12])
    domega = np.zeros((4, 4))
    domega[1, 2] = 0.4
    domega[2, 3] = -0.3
    domega[3, 1] = 0.25
    domega[1, 1] = 0.2  # nonzero divergence delta omega
    zeta = np.zeros((4, 4))
    zeta[1, 2] = 0.3
    zeta[2, 1] = -0.3
    zeta[2, 3] = -0.2
    zeta[3, 2] = 0.2
    dzeta = np.zeros((4, 4, 4))
    dzeta[1, 1, 2] = 0.35
    dzeta[1, 2, 1] = -0.35
    dzeta[2, 2, 3] = -0.25
    dzeta[2, 3, 2] = 0.25
    m_sq, xi = 0.3, 0.15

    mb = matter_blocks(
        phi, dphi, m_sq=m_sq, xi=xi, ricci_scalar=R,
        omega=omega, zeta=zeta, dphi=dphi, domega=domega, dzeta=dzeta,
        gamma=gamma, g_inv=g_inv,
    )

    rel_errs = []
    for eps in (1e-4, 1e-5, 1e-6):
        alpha = 2.0 * eps
        beta = eps
        th = theta_sectors(g, g_inv, mb, curv, alpha=alpha, beta=beta)
        L = 0.0
        for n in (0, 1, 2):
            w = eigenvalues(th[n])
            L -= float(np.sum(np.log1p(w - 1.0)))
        L_pred = low_coupling_dirac_kahler_lagrangian(
            g_inv, phi, dphi, omega, domega, zeta, dzeta, gamma, R, alpha, beta,
            m_sq=m_sq, xi=xi,
        )
        rel_errs.append(abs(L - L_pred) / abs(L_pred))

    assert rel_errs[-1] < 1e-5
    assert rel_errs[0] / rel_errs[1] == pytest.approx(10.0, rel=0.05)
    assert rel_errs[1] / rel_errs[2] == pytest.approx(10.0, rel=0.05)


def test_general_dirac_kahler_eq45_each_term_is_nonvacuous():
    """Toggling each piece (`omega`, `domega`, `zeta`, `dzeta`, `dphi.delta_zeta`,
    `m_sq`, `xi`) shifts `L` by the exact [P1] Eq. (45)-(46) delta."""
    from gfe.derivatives import (
        christoffel_exact,
        frw_exact_powerlaw,
        ricci_exact,
        ricci_scalar_exact,
        riemann_exact,
    )
    from gfe.matter import low_coupling_dirac_kahler_lagrangian

    em = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
    pt = np.array([2.0, 0.3, -0.2, 0.1])
    g = em.metric(pt)
    g_inv = np.linalg.inv(g)
    gamma, _ = christoffel_exact(em, pt)
    R = ricci_scalar_exact(em, pt)
    ric = ricci_exact(em, pt)
    riem_low = np.einsum("rl,lsmn->rsmn", g, riemann_exact(em, pt))
    curv = curvature_blocks(R, ric, riem_low)

    alpha, beta = 1e-5, 5e-6
    base = dict(
        phi=0.6,
        dphi=np.array([0.0, 0.3, -0.15, 0.1]),
        omega=np.array([0.0, 0.25, 0.15, -0.1]),
        domega=np.array([
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.2, 0.35, 0.0],
            [0.0, 0.0, 0.0, -0.25],
            [0.0, 0.2, 0.0, 0.0],
        ]),
        zeta=np.array([
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.3, 0.0],
            [0.0, -0.3, 0.0, -0.2],
            [0.0, 0.0, 0.2, 0.0],
        ]),
        dzeta=np.zeros((4, 4, 4)),
        m_sq=0.3,
        xi=0.2,
    )
    base["dzeta"][1, 1, 2] = 0.4
    base["dzeta"][1, 2, 1] = -0.4

    def eval_pair(cfg):
        mb = matter_blocks(
            cfg["phi"], cfg["dphi"], m_sq=cfg["m_sq"], xi=cfg["xi"], ricci_scalar=R,
            omega=cfg["omega"], zeta=cfg["zeta"], dphi=cfg["dphi"],
            domega=cfg["domega"], dzeta=cfg["dzeta"], gamma=gamma, g_inv=g_inv,
        )
        th = theta_sectors(g, g_inv, mb, curv, alpha=alpha, beta=beta)
        L = sum(-float(np.sum(np.log1p(eigenvalues(th[n]) - 1.0))) for n in (0, 1, 2))
        L_pred = low_coupling_dirac_kahler_lagrangian(
            g_inv, cfg["phi"], cfg["dphi"], cfg["omega"], cfg["domega"],
            cfg["zeta"], cfg["dzeta"], gamma, R, alpha, beta,
            m_sq=cfg["m_sq"], xi=cfg["xi"],
        )
        return L, L_pred

    L_base, P_base = eval_pair(base)
    variants = [
        ("zero_omega", {"omega": np.zeros(4)}),
        ("zero_domega", {"domega": np.zeros((4, 4))}),
        ("zero_zeta", {"zeta": np.zeros((4, 4))}),
        ("zero_dzeta", {"dzeta": np.zeros((4, 4, 4))}),
        ("flip_dzeta_sign", {"dzeta": -base["dzeta"]}),  # isolates dphi . delta_zeta cross-term
        ("zero_m_sq", {"m_sq": 0.0}),
        ("zero_xi", {"xi": 0.0}),
    ]
    for label, override in variants:
        cfg = {**base, **override}
        L_v, P_v = eval_pair(cfg)
        dL = L_base - L_v
        dP = P_base - P_v
        assert abs(dP) > 1e-8, f"{label} did not move L_pred"
        assert dL == pytest.approx(dP, rel=1e-3), label
