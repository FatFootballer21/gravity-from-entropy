"""Regression tests for subtle logical bugs found during the full codebase audit.

Each test targets a specific bug that escaped the original 370-test suite
(either because tests only checked Euclidean/diagonal/symmetric/massless cases
or because the reference shared the same bug).
"""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp


# --------------------------------------------------------------------------
# 1 & 2. Second covariant derivative connection term + G vs Theta in Eq. (66)-(68)
# --------------------------------------------------------------------------


def test_modified_field_equation_is_divergence_free_on_curved_backgrounds():
    """Contracted Bianchi identity nabla^mu LHS_{mu nu} = 0 at finite beta.

    Previously failed at O(beta) (2.2e-3 on FRW power-law, 3.7e-5 on Schwarzschild)
    due to (a) missing -Gamma^lam_{ab} nabla_lam T in second covariant derivatives
    of sectors 1 and 2, and (b) evaluating D_{mu nu} and Lambda_G on Theta instead
    of G = Theta^{-1}.
    """
    from gfe.derivatives import (
        christoffel_exact,
        frw_exact,
        frw_exact_powerlaw,
        ricci_exact,
        ricci_scalar_exact,
        riemann_exact,
        schwarzschild_exact,
    )
    from gfe.forms import lambda_G_from_blocks
    from gfe.jet import _jet_matrix, constant, curvature_jet, gfield_jets_from_theta, theta_jets
    from gfe.variations import D_tensor_terms, einstein_residual, second_derivs_from_theta_jets

    D = 4
    beta = 1e-2
    zero = {
        0: constant(0.0, D),
        1: _jet_matrix(np.zeros((D, D)), D),
        2: _jet_matrix(np.zeros((D, D, D, D)), D),
    }

    def eval_lhs(em, pt, use_G: bool = True):
        curv = curvature_jet(em, pt)
        th = theta_jets(curv, zero, 1.0, beta)
        G_j = gfield_jets_from_theta(curv, th)
        blocks = {0: float(G_j[0].f), 1: G_j[1].f, 2: G_j[2].f}
        g = em.metric(pt)
        sd = second_derivs_from_theta_jets(em, pt, G_j if use_G else th)
        dten, _ = D_tensor_terms(blocks, sd, g)
        lam = lambda_G_from_blocks(blocks[0], blocks[1], blocks[2], beta)
        return einstein_residual(
            blocks,
            g,
            ricci_exact(em, pt),
            ricci_scalar_exact(em, pt),
            riemann_exact(em, pt),
            lam,
            D=dten,
        )

    def divergence(em, pt, use_G: bool = True):
        g = em.metric(pt)
        gi = np.linalg.inv(g)
        gam, _ = christoffel_exact(em, pt)
        h = 1e-5
        dL = np.zeros((D, D, D))
        for m in range(D):
            e = np.zeros(D)
            e[m] = h
            dL[m] = (eval_lhs(em, pt + e, use_G) - eval_lhs(em, pt - e, use_G)) / (2.0 * h)
        L = eval_lhs(em, pt, use_G)
        cov = dL - np.einsum("tam,tn->amn", gam, L) - np.einsum("tan,mt->amn", gam, L)
        return float(np.max(np.abs(np.einsum("ma,amn->n", gi, cov))))

    for em, pt in [
        (schwarzschild_exact(1.0), np.array([0.0, 4.0, 1.1, 0.3])),
        (frw_exact(1.0, 0.5), np.array([2.0, 0.3, 0.2, 0.1])),
        (frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0), np.array([2.0, 0.3, 0.2, 0.1])),
    ]:
        assert divergence(em, pt, use_G=True) < 1e-8

    # Discriminating check: passing Theta instead of G = Theta^{-1} must FAIL loudly.
    em_pl = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
    pt_pl = np.array([2.0, 0.3, 0.2, 0.1])
    assert divergence(em_pl, pt_pl, use_G=False) > 1e-4


# --------------------------------------------------------------------------
# 3 & 4. Upper-lower Theta_(1) convention and symmetry with off-diagonal matter
# --------------------------------------------------------------------------


def test_off_diagonal_matter_keeps_G1_cov_D_and_residual_symmetric():
    """With a spatially varying scalar phi(t,x), M_(1) has nonzero off-diagonal
    (0,1) components. Only the upper-lower convention Theta^mu_nu = delta + g^{-1}(alpha M - beta R)
    keeps g @ G1, box_G1, D, and einstein_residual symmetric."""
    from gfe.derivatives import frw_exact_powerlaw, ricci_exact, ricci_scalar_exact, riemann_exact
    from gfe.forms import lambda_G_from_blocks
    from gfe.jet import curvature_jet, gfield_jets_from_theta, theta_jets
    from gfe.matter import (
        curvature_blocks,
        matter_blocks,
        scalar_derivatives,
        scalar_matter_jets,
        scalar_stress_energy,
        theta_sectors,
    )
    from gfe.variations import D_tensor_terms, einstein_residual, second_derivs_from_theta_jets

    em = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
    pt = np.array([2.0, 0.3, -0.2, 0.5])
    t, x, y, z = sp.symbols("t x y z", real=True)
    # Clearly timelike with nonzero spatial gradient (keeps spectrum real and off-diagonal).
    phi_expr = 0.4 * t**2 + 0.15 * t * x + 0.05 * x**2

    phi, d1, d2, d3 = scalar_derivatives(phi_expr, pt, [t, x, y, z])
    mj = scalar_matter_jets(d1, d2, d3, phi)
    curv = curvature_jet(em, pt)
    alpha, beta = 0.02, 0.01

    th_j = theta_jets(curv, mj, alpha, beta)
    g = em.metric(pt)
    gi = np.linalg.inv(g)
    R_lower = np.einsum("al,lbcd->abcd", g, riemann_exact(em, pt))
    th_v = theta_sectors(
        g,
        gi,
        matter_blocks(phi, d1),
        curvature_blocks(ricci_scalar_exact(em, pt), ricci_exact(em, pt), R_lower),
        alpha,
        beta,
    )
    assert np.allclose(th_j[1].f, th_v[1], atol=1e-13)

    G_j = gfield_jets_from_theta(curv, th_j)
    G1_cov = g @ G_j[1].f
    assert np.allclose(G1_cov, G1_cov.T, atol=1e-14)

    sd = second_derivs_from_theta_jets(em, pt, G_j)
    assert np.allclose(sd["box_G1"], sd["box_G1"].T, atol=1e-13)
    assert np.allclose(sd["div2_G1"], sd["div2_G1"].T, atol=1e-14)

    Dt, _ = D_tensor_terms(None, sd, g)
    assert np.allclose(Dt, Dt.T, atol=1e-13)

    blocks = {0: float(G_j[0].f), 1: G_j[1].f, 2: G_j[2].f}
    LG = lambda_G_from_blocks(blocks[0], blocks[1], blocks[2], beta)
    T = scalar_stress_energy(g, d1)
    E = einstein_residual(
        blocks, g, ricci_exact(em, pt), ricci_scalar_exact(em, pt),
        riemann_exact(em, pt), LG, D=Dt, T=T, kappa=alpha / (2.0 * beta),
    )
    assert np.allclose(E, E.T, atol=1e-13)


# --------------------------------------------------------------------------
# 5. gfe/jet.py: det Hessian on non-symmetric matrices, einsum_deriv, pow, rmatmul
# --------------------------------------------------------------------------


def test_det_hessian_matches_sympy_for_nonsymmetric_matrix_jet():
    """t2term_loop previously contracted 'ac,ac->' (tr(X Y^T)) instead of 'ac,ca->' (tr(X Y))."""
    from gfe.jet import Jet, _jet_from_object_array, det, variable

    X, Y = sp.symbols("X Y")
    pt = (0.7, -0.4)
    sub = {X: pt[0], Y: pt[1]}

    def coord_jet(idx):
        j = variable(idx, 2)
        return Jet(np.array(pt[idx]), j.df, j.ddf)

    x, y = coord_jet(0), coord_jet(1)
    # Deliberately non-symmetric with non-commuting derivatives.
    M_sp = sp.Matrix([
        [2 + X + Y**2, 3 * X - Y, 0.5 * X * Y],
        [-X + 2 * Y, 3 + Y, X**2 + 1],
        [Y, -2 * X + 1, 4 + X * Y],
    ])
    grid = np.empty((3, 3), dtype=object)
    grid[0, 0] = 2 + x + y**2
    grid[0, 1] = 3 * x - y
    grid[0, 2] = 0.5 * x * y
    grid[1, 0] = -x + 2 * y
    grid[1, 1] = 3 + y
    grid[1, 2] = x**2 + 1
    grid[2, 0] = y
    grid[2, 1] = -2 * x + 1
    grid[2, 2] = 4 + x * y
    M_jet = _jet_from_object_array(grid)

    dj = det(M_jet)
    expr = M_sp.det()
    assert float(dj.f) == pytest.approx(float(expr.subs(sub)), rel=1e-12)
    grad = np.array([float(sp.diff(expr, s).subs(sub)) for s in (X, Y)])
    hess = np.array([[float(sp.diff(expr, a, b).subs(sub)) for b in (X, Y)] for a in (X, Y)])
    assert np.allclose(dj.df, grad, atol=1e-11)
    assert np.allclose(dj.ddf, hess, atol=1e-11)


def test_jet_einsum_deriv_pow_and_rmatmul_edge_cases():
    from gfe.jet import Jet, constant, einsum_deriv, variable

    # pow at f = 0 for p in (0, 1, 2) must not produce NaN or ZeroDivisionError.
    x = variable(0, 2)  # f = 0, df = [1, 0], ddf = 0
    j0 = x**0
    assert float(j0.f) == 1.0 and np.all(j0.df == 0.0) and np.all(j0.ddf == 0.0)
    j1 = x**1
    assert float(j1.f) == 0.0 and np.allclose(j1.df, [1.0, 0.0]) and np.all(j1.ddf == 0.0)
    j2 = x**2
    assert float(j2.f) == 0.0 and np.all(j2.df == 0.0) and j2.ddf[0, 0] == pytest.approx(2.0)

    # __rmatmul__ with a bare numpy array on the left
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = constant(np.eye(2), 2) + x * np.array([[0.0, 1.0], [0.0, 0.0]])
    prod = A @ B
    assert isinstance(prod, Jet)
    assert np.allclose(prod.f, A @ B.f)
    assert np.allclose(prod.df[0], A @ B.df[0])

    # einsum_deriv with bare numpy array + mixed-d jets
    y_d3 = variable(2, 3)
    res = einsum_deriv("ab,b->a", A, np.array([1.0, 2.0]) * y_d3)
    assert res.d == 3
    assert np.allclose(res.df[2], A @ np.array([1.0, 2.0]))
    res_lift = einsum_deriv("a,a->", np.array([1.0, 0.0]) * x, np.array([1.0, 0.0]) * y_d3)
    assert res_lift.d == 3
    assert res_lift.ddf[0, 2] == pytest.approx(1.0)


# --------------------------------------------------------------------------
# 6 & 7. dressed_metric and second_derivs_of_gfield
# --------------------------------------------------------------------------


def test_dressed_metric_recovers_covariant_blocks():
    """dressed_metric sector 2 previously multiplied by flatten_2form(g2, g2) == I."""
    from gfe.derivatives import frw_exact_powerlaw, ricci_exact, ricci_scalar_exact, riemann_exact
    from gfe.metric import covariant_form_metric
    from gfe.variations import _flat_2form_cov, dressed_metric, vacuum_gfield_blocks

    em = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
    pt = np.array([2.0, 0.0, 0.0, 0.0])
    g = em.metric(pt)
    gi = np.linalg.inv(g)
    R_lower = np.einsum("al,lbcd->abcd", g, riemann_exact(em, pt))
    curv = {0: ricci_scalar_exact(em, pt), 1: ricci_exact(em, pt), 2: R_lower}
    beta = 0.01

    theta = vacuum_gfield_blocks(gi, curv, beta)
    gG = dressed_metric(theta, g, gi)

    assert np.allclose(gG[1], g - beta * curv[1], atol=1e-13)
    g2 = covariant_form_metric(g)
    expected_2 = _flat_2form_cov(g2 - beta * R_lower)
    assert np.allclose(gG[2], expected_2, atol=1e-13)
    # Must differ from the unmultiplied mixed block theta[2] (since g != I).
    assert np.max(np.abs(gG[2] - theta[2])) > 0.1


def test_second_derivs_of_gfield_matches_exact_jet_path_for_G1():
    """FD fallback for G1_of must agree with second_derivs_from_theta_jets on FRW."""
    from gfe.derivatives import frw_exact_powerlaw, ricci_exact, ricci_scalar_exact
    from gfe.jet import _jet_matrix, constant, curvature_jet, theta_jets
    from gfe.variations import second_derivs_from_theta_jets, second_derivs_of_gfield

    em = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
    pt = np.array([2.0, 0.3, 0.2, 0.1])
    beta = 0.01
    zero = {
        0: constant(0.0, 4),
        1: _jet_matrix(np.zeros((4, 4)), 4),
        2: _jet_matrix(np.zeros((4, 4, 4, 4)), 4),
    }
    th = theta_jets(curvature_jet(em, pt), zero, 0.0, beta)
    ref = second_derivs_from_theta_jets(em, pt, th)

    def G0_of(c):
        return 1.0 - beta * ricci_scalar_exact(em, c)

    def G1_of(c):
        gi = np.linalg.inv(em.metric(c))
        return np.eye(4) - beta * (gi @ ricci_exact(em, c))

    got = second_derivs_of_gfield(em, pt, G0_of, G1_of)
    assert np.allclose(got["box_G1"], ref["box_G1"], atol=1e-5)
    assert np.allclose(got["div2_G1"], ref["div2_G1"], atol=1e-5)
    assert got["divdiv_G1"] == pytest.approx(ref["divdiv_G1"], abs=1e-5)


# --------------------------------------------------------------------------
# 8, 9, 10, 11. calculus.py and matter.py fixes
# --------------------------------------------------------------------------


def test_dirac_operator_and_matter_blocks_on_curved_lorentzian_metric():
    """Verify delta(omega), d(phi) + delta(zeta), mass terms, and theta_sectors M_(2)."""
    from gfe.calculus import christoffel_from_metric, codifferential_2form, dirac_operator_action
    from gfe.derivatives import frw_exact_powerlaw, ricci_exact, ricci_scalar_exact, riemann_exact
    from gfe.matter import curvature_blocks, matter_blocks, theta_sectors

    em = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
    pt = np.array([2.0, 0.3, -0.2, 0.5])
    g = em.metric(pt)
    g_inv = np.linalg.inv(g)
    gamma, _, _, _ = christoffel_from_metric(em.metric, pt, h=1e-5)

    # Smooth omega(t, x) = (t^2, x*t, 0, 0)
    def omega_of(c):
        return np.array([c[0] ** 2, c[1] * c[0], 0.0, 0.0], dtype=complex)

    omega = omega_of(pt)
    domega = np.zeros((4, 4), dtype=complex)
    domega[0, 0] = 2.0 * pt[0]
    domega[0, 1] = pt[1]
    domega[1, 1] = pt[0]

    # Exact coordinate formula for delta omega = -(1/sqrt|g|) d_mu (sqrt|g| g^{mu nu} omega_nu)
    h = 1e-5
    sqrt_g = np.sqrt(abs(np.linalg.det(g)))
    div_coord = 0.0j
    for mu in range(4):
        e = np.zeros(4)
        e[mu] = h
        gp, gm = em.metric(pt + e), em.metric(pt - e)
        vp = np.sqrt(abs(np.linalg.det(gp))) * (np.linalg.inv(gp) @ omega_of(pt + e))[mu]
        vm = np.sqrt(abs(np.linalg.det(gm))) * (np.linalg.inv(gm) @ omega_of(pt - e))[mu]
        div_coord += (vp - vm) / (2.0 * h)
    expected_delta_omega = -div_coord / sqrt_g

    dphi = np.array([0.4, -0.3, 0.2, 0.1], dtype=complex)
    zeta = np.zeros((4, 4), dtype=complex)
    zeta[0, 1] = 0.5
    zeta[1, 0] = -0.5
    dzeta = np.zeros((4, 4, 4), dtype=complex)
    dzeta[0, 0, 1] = 0.2
    dzeta[0, 1, 0] = -0.2

    out = dirac_operator_action(1.0, omega, zeta, dphi, domega, dzeta, gamma, g_inv)
    assert out[0] == pytest.approx(expected_delta_omega, rel=1e-6)
    expected_block1 = dphi + codifferential_2form(zeta, dzeta, gamma, g_inv)
    assert np.allclose(out[1], expected_block1, atol=1e-13)

    # matter_blocks general branch with omega=0, zeta=None MUST equal pure scalar
    # even on a Lorentzian curved metric (previously failed due to raising dphi).
    pure = matter_blocks(1.5, dphi, m_sq=0.4)
    general_zero = matter_blocks(
        1.5, dphi, m_sq=0.4,
        omega=np.zeros(4), zeta=None,
        dphi=dphi, domega=np.zeros((4, 4)), gamma=gamma, g_inv=g_inv,
    )
    assert np.allclose(general_zero[0], pure[0], atol=1e-13)
    assert np.allclose(general_zero[1], pure[1], atol=1e-13)
    assert np.allclose(general_zero[2], pure[2], atol=1e-13)

    # General branch delta(omega) in M0 must match coordinate divergence, and
    # mass term U |Phi><Phi| must appear in M1 and M2.
    mb = matter_blocks(
        1.0, dphi, m_sq=0.5,
        omega=omega, zeta=zeta, dphi=dphi, domega=domega, dzeta=dzeta,
        gamma=gamma, g_inv=g_inv,
    )
    assert mb[0].reshape(()).real == pytest.approx(0.5 + abs(expected_delta_omega) ** 2, rel=1e-6)
    assert np.allclose(
        mb[1],
        np.outer(np.conj(expected_block1), expected_block1) + 0.5 * np.outer(np.conj(omega), omega),
        atol=1e-12,
    )

    # zeta-only call (omega=None) must work without crashing
    mb_zeta = matter_blocks(
        1.0, dphi, m_sq=0.3, omega=None, zeta=zeta,
        dphi=dphi, dzeta=dzeta, gamma=gamma, g_inv=g_inv,
    )
    assert np.allclose(mb_zeta[2], 0.3 * np.einsum("mn,rs->mnrs", np.conj(zeta), zeta), atol=1e-13)

    # theta_sectors must include nonzero matter[2]
    R_lower = np.einsum("al,lbcd->abcd", g, riemann_exact(em, pt))
    curv_b = curvature_blocks(ricci_scalar_exact(em, pt), ricci_exact(em, pt), R_lower)
    th_with = theta_sectors(g, g_inv, mb_zeta, curv_b, alpha=0.2, beta=0.01)
    mb_no2 = {0: mb_zeta[0], 1: mb_zeta[1], 2: np.zeros((4, 4, 4, 4))}
    th_without = theta_sectors(g, g_inv, mb_no2, curv_b, alpha=0.2, beta=0.01)
    assert np.max(np.abs(th_with[2] - th_without[2])) > 1e-4


def test_codifferential_2form_preserves_complex_derivative():
    from gfe.calculus import codifferential_2form

    Z = np.zeros((3, 3), dtype=float)
    dZ = np.zeros((3, 3, 3), dtype=complex)
    dZ[0, 0, 1] = 1j
    dZ[0, 1, 0] = -1j
    res = codifferential_2form(Z, dZ, np.zeros((3, 3, 3)), np.eye(3))
    assert np.iscomplexobj(res)
    assert res[1] == pytest.approx(-1j)


def test_scalar_euler_lagrange_massive_field_matches_stress_energy_conservation():
    """V(phi) = (1/2) m^2 phi^2 => V'(phi) = m^2 phi (not 2 m^2 phi), and
    div_mu T^{mu nu} = (box phi - V') d^nu phi."""
    from gfe.derivatives import christoffel_exact, frw_exact_powerlaw
    from gfe.matter import scalar_euler_lagrange, scalar_stress_energy

    em = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
    pt = np.array([2.0, 0.0, 0.0, 0.0])
    m_sq = 1.7

    def phi_of(c):
        return float(np.sin(0.8 * c[0]) + 0.3 * c[0] ** 2)

    def grad_of(c):
        return np.array([0.8 * np.cos(0.8 * c[0]) + 0.6 * c[0], 0.0, 0.0, 0.0])

    box_phi, V_prime = scalar_euler_lagrange(em, pt, phi_of, m_sq=m_sq)
    assert V_prime == pytest.approx(m_sq * phi_of(pt), rel=1e-13)

    # Compute div_mu T^{mu 0} numerically and compare with (box phi - V') d^0 phi
    g = em.metric(pt)
    g_inv = np.linalg.inv(g)
    gam, _ = christoffel_exact(em, pt)

    def T_up_at(c):
        gc = em.metric(c)
        gic = np.linalg.inv(gc)
        Tc = scalar_stress_energy(gc, grad_of(c), phi=phi_of(c), m_sq=m_sq)
        return gic @ Tc @ gic

    h = 1e-5
    e0 = np.array([h, 0.0, 0.0, 0.0])
    dT0 = (T_up_at(pt + e0) - T_up_at(pt - e0)) / (2.0 * h)
    T_up = T_up_at(pt)
    div0 = (
        dT0[0, 0]
        + float(np.einsum("mml,l->", gam, T_up[:, 0]))
        + float(np.einsum("ml,ml->", gam[0], T_up))
    )
    expected = (box_phi - V_prime) * (g_inv @ grad_of(pt))[0]
    assert div0 == pytest.approx(expected, rel=1e-5)


def test_dressed_current_rank_one_nonsymmetric_complex_and_splitting_alpha():
    from gfe.matter import dressed_current, dressed_current_rank_one, matter_equation_splitting

    # Non-symmetric A1 with complex grad_phi
    A1 = np.array([
        [1.2, 0.3, -0.1, 0.0],
        [-0.2, 0.9, 0.1, 0.05],
        [0.0, -0.15, 1.1, 0.2],
        [0.1, 0.0, -0.1, 1.0],
    ])
    grad = np.array([0.3 + 0.2j, -0.1 + 0.4j, 0.2 - 0.1j, 0.05 + 0.15j])
    alpha = 0.7
    theta1 = A1 + alpha * np.outer(np.conj(grad), grad)
    direct = dressed_current(theta1, grad)
    closed = dressed_current_rank_one(np.linalg.inv(A1), grad, alpha)
    assert np.allclose(closed, direct, atol=1e-12)

    # matter_equation_splitting must honor alpha != 1.0
    res = matter_equation_splitting(0.0, U=2.0, A0=1.0, phi=0.5, alpha=3.0)
    assert res["scalar_residual"] == pytest.approx(-2.0 * 0.5 / (1.0 + 3.0 * 2.0 * 0.25))


# --------------------------------------------------------------------------
# 12, 13, 14, 15. KL precision, frw_dynamics domain, area_law G!=1, friedmann H=0
# --------------------------------------------------------------------------


def test_kl_divergence_terms_has_no_catastrophic_cancellation_near_one():
    from gfe.forms import kl_divergence_terms, lambda_G_from_blocks

    eps = 1e-8
    got = kl_divergence_terms(np.array([1.0 + eps]))[0]
    expected = 0.5 * eps**2 - eps**3 / 3.0
    assert got == pytest.approx(expected, rel=1e-12)

    # lambda_G_from_blocks must preserve precision at tiny perturbations
    lg = lambda_G_from_blocks(1.0 + eps, np.eye(4), np.eye(6), beta=1e-8)
    assert lg == pytest.approx(expected / (2.0 * 1e-8), rel=1e-12)

    # lambda_G_from_blocks must warn on complex eigenvalues (not silently drop .imag)
    rot = np.eye(4)
    rot[0, 1] = 0.5
    rot[1, 0] = -0.5
    with pytest.warns(RuntimeWarning, match="imaginary part"):
        lambda_G_from_blocks(1.0, rot, np.eye(6), beta=0.1)


def test_frw_dynamics_handles_negative_upper_bound_and_b0_mode():
    from gfe.frw_dynamics import constraint_domain, solve_hdot, vacuum_constraint_ceiling

    beta = 1.0
    # k=4 has A_4 = 2, B_4 = 0 -> requires 2*beta*H^2 < 1 (H < 1/sqrt(2) ~ 0.7071)
    with pytest.raises(ValueError, match="B_k = 0"):
        constraint_domain(0.8, beta)
    assert np.isnan(solve_hdot(0.8, beta))

    # Window 1/(12 beta) < H^2 < 1/(2 beta): hi < 0, still a valid domain!
    H = 0.5  # 12*0.25 = 3 > 1 => hi = (1 - 3)/6 = -1/3 < 0; 2*0.25 = 0.5 < 1
    lo, hi = constraint_domain(H, beta)
    assert hi < 0.0
    maxC, argmax = vacuum_constraint_ceiling(H, beta)
    assert np.isfinite(maxC) and argmax < hi and maxC < 0.0


def test_area_law_consistent_for_non_unit_G_and_validates_closed_form():
    from gfe.validate.area_law import R0, closed_form, entropy, run

    G, beta, M = 2.5, 0.01, 100.0
    Rs = 2.0 * G * M
    num = entropy(Rs, M, beta, G=G)
    clo = closed_form(Rs, M, beta, G=G)
    assert num == pytest.approx(clo, rel=1e-6)
    assert run(betas=[0.01], Ms=[50.0, 100.0, 200.0], G=G)["passed"] is True

    with pytest.raises(ValueError, match="below R_0"):
        closed_form(R0(beta, G) * 0.5, 1.0, beta, G=G)


def test_friedmann_eigenvalues_at_H_zero_has_no_nan():
    from gfe.validate.friedmann import eigenvalues, modified_friedmann_u

    u = eigenvalues(0.0, w=0.0, beta=1e-2, G=1.0, include_matter=True)
    assert np.all(u == 0.0)
    block = modified_friedmann_u(0.0, w=0.0, beta=1e-2, G=1.0)
    assert block["L"] == 0.0 and block["E"] == 0.0 and np.isfinite(block["omega_max"])
