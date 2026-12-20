"""Phase 3 Rung 3 tests: general flat-FRW Christoffel jets, full Eq. (66)-(68)
(00)/(ij)/Klein-Gordon system, dressed matter conservation (4D Noether identity),
on-shell H_dot solve with mutual consistency, and w_eff / w_Lambda.
"""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from gfe.derivatives import (
    christoffel_exact,
    desitter_exact,
    frw_exact_powerlaw,
    ricci_exact,
    ricci_scalar_exact,
    riemann_exact,
)
from gfe.forms import lambda_G_from_blocks, lambda_G_grad_from_jets
from gfe.frw_dynamics import (
    frw_field_equations,
    frw_from_a,
    frw_from_hubble,
    gr_frw_scalar_jet,
    lambda_G_fluid,
    solve_frw_on_shell,
    solve_hdot_from_ij,
)
from gfe.jet import (
    _jet_matrix,
    constant,
    curvature_jet,
    gfield_jets_from_theta,
    theta_jets,
)
from gfe.matter import (
    canonical_scalar_matter_jets,
    dressed_scalar_stress_energy,
    scalar_derivatives,
    scalar_stress_energy,
)
from gfe.variations import (
    D_tensor_terms,
    einstein_residual,
    second_derivs_from_theta_jets,
)


def _zero_matter_jets(d: int = 4) -> dict:
    return {
        0: constant(0.0, d),
        1: _jet_matrix(np.zeros((d, d)), d),
        2: _jet_matrix(np.zeros((d, d, d, d)), d),
    }


def _vacuum_lhs(em, coords: np.ndarray, beta: float) -> np.ndarray:
    g = em.metric(coords)
    curv = curvature_jet(em, coords)
    theta = theta_jets(curv, _zero_matter_jets(4), 0.0, beta)
    G_jets = gfield_jets_from_theta(curv, theta)
    blocks = {0: float(G_jets[0].f), 1: G_jets[1].f, 2: G_jets[2].f}
    sd = second_derivs_from_theta_jets(em, coords, G_jets, curv=curv)
    Dt, _ = D_tensor_terms(blocks, sd, g)
    LG = lambda_G_from_blocks(blocks[0], blocks[1], blocks[2], beta)
    return einstein_residual(
        blocks, g, ricci_exact(em, coords), ricci_scalar_exact(em, coords),
        riemann_exact(em, coords), LG, D=Dt,
    )


# ---------------------------------------------------------------------------
# 1. Exact Christoffel-jet support for general flat FRW
# ---------------------------------------------------------------------------


def test_frw_from_a_and_hubble_curvature_jets_match_generated_powerlaw():
    """`frw_from_a` and `frw_from_hubble` must reproduce codegen `curvature_jet`."""
    t = sp.Symbol("t", real=True)
    n = 2.0 / 3.0
    t0 = 2.0
    pt = np.array([t0, 0.3, -0.2, 0.1])

    em_gen = frw_exact_powerlaw(1.0, n, 1.0)
    em_sym = frw_from_a(t ** sp.Rational(2, 3), t)
    H0 = n / t0
    H1 = -n / t0**2
    H2 = 2.0 * n / t0**3
    H3 = -6.0 * n / t0**4
    em_hub = frw_from_hubble(H0, H1, H2, H3, a=t0**n, t0=t0)

    c_gen = curvature_jet(em_gen, pt)["riemann_jet"]
    for em in (em_sym, em_hub):
        c = curvature_jet(em, pt)["riemann_jet"]
        assert np.max(np.abs(c.f - c_gen.f)) < 1e-14
        assert np.max(np.abs(c.df - c_gen.df)) < 1e-14
        assert np.max(np.abs(c.ddf - c_gen.ddf)) < 1e-14


def test_frw_from_a_and_hubble_match_generated_desitter():
    """On de Sitter, both general constructors match `desitter_exact` and give D=0."""
    t = sp.Symbol("t", real=True)
    H = 0.7
    t0 = 0.4
    pt = np.array([t0, 0.2, -0.1, 0.3])

    em_gen = desitter_exact(H, 1.0)
    em_sym = frw_from_a(sp.exp(sp.Float(H) * t), t)
    em_hub = frw_from_hubble(H, 0.0, 0.0, 0.0, a=float(np.exp(H * t0)), t0=t0)

    c_gen = curvature_jet(em_gen, pt)["riemann_jet"]
    for em in (em_sym, em_hub):
        c = curvature_jet(em, pt)
        assert np.max(np.abs(c["riemann_jet"].f - c_gen.f)) < 1e-14
        assert np.max(np.abs(c["riemann_jet"].df - c_gen.df)) < 1e-14
        assert np.max(np.abs(c["riemann_jet"].ddf - c_gen.ddf)) < 1e-14
        th = theta_jets(c, _zero_matter_jets(4), 0.0, 1e-2)
        Gj = gfield_jets_from_theta(c, th)
        sd = second_derivs_from_theta_jets(em, pt, Gj, curv=c)
        Dt, _ = D_tensor_terms(
            {0: float(Gj[0].f), 1: Gj[1].f, 2: Gj[2].f}, sd, em.metric(pt)
        )
        assert np.max(np.abs(Dt)) < 1e-13


def test_frw_from_a_arbitrary_non_codegen_history_satisfies_bianchi():
    """An arbitrary `a(t)` with NO generated tables satisfies `nabla.LHS = 0`."""
    t = sp.Symbol("t", real=True)
    a_expr = 1 + sp.Rational(3, 10) * t + sp.Rational(3, 20) * sp.sin(t)
    em = frw_from_a(a_expr, t, name="frw_sin")
    t0 = 1.2
    h = 1e-4
    beta = 1e-2

    a_val = float(a_expr.subs(t, t0))
    adot_val = float(sp.diff(a_expr, t).subs(t, t0))
    H = adot_val / a_val

    L0 = _vacuum_lhs(em, np.array([t0, 0.0, 0.0, 0.0]), beta)
    Lp = _vacuum_lhs(em, np.array([t0 + h, 0.0, 0.0, 0.0]), beta)
    Lm = _vacuum_lhs(em, np.array([t0 - h, 0.0, 0.0, 0.0]), beta)

    dL00 = (Lp[0, 0] - Lm[0, 0]) / (2.0 * h)
    L_p = L0[1, 1] / (a_val * a_val)
    bianchi = dL00 + 3.0 * H * (L0[0, 0] + L_p)
    assert abs(bianchi) < 1e-8


def test_frw_from_hubble_arbitrary_jet_satisfies_bianchi():
    """`frw_from_hubble` is smooth in `t` and satisfies `nabla.LHS = 0` at finite beta."""
    H0 = 0.45
    em = frw_from_hubble(H0, -0.18, 0.22, -0.15, a=1.3, t0=0.5)
    h = 1e-4
    beta = 1e-2

    L0 = _vacuum_lhs(em, np.array([0.5, 0.0, 0.0, 0.0]), beta)
    Lp = _vacuum_lhs(em, np.array([0.5 + h, 0.0, 0.0, 0.0]), beta)
    Lm = _vacuum_lhs(em, np.array([0.5 - h, 0.0, 0.0, 0.0]), beta)

    dL00 = (Lp[0, 0] - Lm[0, 0]) / (2.0 * h)
    L_p = L0[1, 1] / em.metric(np.array([0.5, 0.0, 0.0, 0.0]))[1, 1]
    bianchi = dL00 + 3.0 * H0 * (L0[0, 0] + L_p)
    assert abs(bianchi) < 1e-8


# ---------------------------------------------------------------------------
# 2. Dressed scalar stress-energy and exact 4D Noether identity
# ---------------------------------------------------------------------------


def test_dressed_scalar_stress_energy_reduces_to_bare_at_identity():
    """At `G = I`, `dressed_scalar_stress_energy` matches `scalar_stress_energy`."""
    g = np.diag([-1.0, 2.25, 2.25, 2.25])
    grad = np.array([0.35, -0.12, 0.05, 0.02])
    G_id = {0: 1.0, 1: np.eye(4), 2: np.eye(6)}
    for m_sq in (0.0, 0.4):
        T_bare = scalar_stress_energy(g, grad, phi=0.7, m_sq=m_sq)
        T_dressed = dressed_scalar_stress_energy(g, grad, G_id, phi=0.7, m_sq=m_sq)
        assert np.allclose(T_dressed, T_bare, atol=1e-15)


def test_4d_noether_identity_holds_for_inhomogeneous_massive_scalar_on_curved_frw():
    """Exact 4D diffeomorphism Noether identity at finite beta:

        nabla^mu (LHS_{mu nu} - kappa T^G_{mu nu})
            + kappa (nabla_mu J^mu - G_(0) V'(psi)) d_nu psi = 0

    verified across ALL FOUR components `nu = 0, 1, 2, 3` for a massive,
    space-and-time-varying off-shell scalar on curved power-law FRW.
    """
    G_N = 1.0
    beta = 1e-2
    alpha = 48.0 * np.pi * G_N * beta
    kappa = 24.0 * np.pi * G_N
    m_sq = 0.3

    em = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
    pt = np.array([2.0, 0.3, -0.2, 0.1])
    t, x, y, z = sp.symbols("t x y z")
    syms = [t, x, y, z]
    expr = 0.4 * t + 0.05 * sp.sin(t) + 0.03 * sp.sin(x) + 0.02 * y**2

    def eval_at(coords):
        g = em.metric(coords)
        g_inv = np.linalg.inv(g)
        curv = curvature_jet(em, coords)
        psi, d1, d2, d3 = scalar_derivatives(expr, coords, syms)
        mj = canonical_scalar_matter_jets(d1, d2, d3, phi=psi, m_sq=m_sq)
        th = theta_jets(curv, mj, alpha, beta)
        Gj = gfield_jets_from_theta(curv, th)
        blocks = {0: float(Gj[0].f), 1: Gj[1].f, 2: Gj[2].f}
        sd = second_derivs_from_theta_jets(em, coords, Gj, curv=curv)
        Dt, _ = D_tensor_terms(blocks, sd, g)
        LG = lambda_G_from_blocks(blocks[0], blocks[1], blocks[2], beta)
        LHS = einstein_residual(
            blocks, g, ricci_exact(em, coords), ricci_scalar_exact(em, coords),
            riemann_exact(em, coords), LG, D=Dt,
        )
        dpsi = np.asarray(d1, dtype=float)
        T_G = dressed_scalar_stress_energy(g, dpsi, blocks, phi=psi, m_sq=m_sq)
        E = LHS - kappa * T_G
        J_up = np.einsum("ab,bc,a->c", blocks[1], g_inv, dpsi)
        return E, J_up, dpsi, blocks[0], m_sq * psi, g_inv

    E0, J0, dpsi0, G0_0, Vp0, g0_inv = eval_at(pt)
    gamma, _ = christoffel_exact(em, pt)
    h = 1e-4
    dE = np.zeros((4, 4, 4))
    dJ = np.zeros((4, 4))
    for a in range(4):
        e = np.zeros(4)
        e[a] = h
        Ep, Jp, *_ = eval_at(pt + e)
        Em, Jm, *_ = eval_at(pt - e)
        dE[a] = (Ep - Em) / (2.0 * h)
        dJ[a] = (Jp - Jm) / (2.0 * h)

    nabla_E = (
        dE
        - np.einsum("lrm,ln->rmn", gamma, E0)
        - np.einsum("lrn,ml->rmn", gamma, E0)
    )
    div_E = np.einsum("mr,rmn->n", g0_inv, nabla_E)
    div_J = float(np.trace(dJ) + np.einsum("mml,l->", gamma, J0))
    eom = div_J - G0_0 * Vp0
    noether = div_E + kappa * eom * dpsi0

    # Non-vacuous: the individual terms are O(1)-O(16) in t, x, y.
    assert np.max(np.abs(div_E)) > 1.0
    assert np.max(np.abs(noether)) < 1e-7


@pytest.mark.parametrize("m_sq", [0.0, 0.35])
def test_frw_offshell_noether_identity_links_00_ij_and_scalar_eom(m_sq):
    """For arbitrary off-shell `(H(t), phi(t))`, `dE_00/dt + 3H(E_00 + E_ii) = kappa eom_phi phi_dot`."""
    beta = 1e-2
    H0, H1, H2, H3 = 0.42, -0.21, 0.17, -0.09
    p0, p1, p2, p3 = 0.55, 0.14, 0.25, 0.11

    def at_dt(dt):
        Ht = H0 + dt * (H1 + dt * (0.5 * H2 + dt * H3 / 6.0))
        H1t = H1 + dt * (H2 + 0.5 * dt * H3)
        H2t = H2 + dt * H3
        pt = p0 + dt * (p1 + dt * (0.5 * p2 + dt * p3 / 6.0))
        p1t = p1 + dt * (p2 + 0.5 * dt * p3)
        p2t = p2 + dt * p3
        return frw_field_equations(
            Ht, H1t, H2t, H3,
            phi=pt, phi_dot=p1t, phi_ddot=p2t, phi_dddot=p3,
            beta=beta, m_sq=m_sq,
        )

    h = 1e-4
    r0 = at_dt(0.0)
    rp = at_dt(h)
    rm = at_dt(-h)
    dE00_dt = (rp["E_00"] - rm["E_00"]) / (2.0 * h)
    lhs = dE00_dt + 3.0 * H0 * (r0["E_00"] + r0["E_ii"])
    rhs = r0["kappa"] * r0["eom_phi"] * p1
    assert abs(rhs) > 0.1  # genuinely off-shell
    assert abs(lhs - rhs) < 1e-7


# ---------------------------------------------------------------------------
# 3. Off-shell (00) and (ij) structural properties
# ---------------------------------------------------------------------------


def test_frw_e00_is_independent_of_third_derivatives_while_eii_depends_on_them():
    """Lapse variation `(00)` is 3rd-order in `a` / 2nd-order in `phi`; `(ij)` is 4th/3rd."""
    base = frw_field_equations(
        0.4, -0.25, 0.3, 0.1,
        phi=0.5, phi_dot=0.12, phi_ddot=-0.15, phi_dddot=0.2,
        beta=1e-2, m_sq=0.25,
    )
    mod_H3 = frw_field_equations(
        0.4, -0.25, 0.3, 5.1,
        phi=0.5, phi_dot=0.12, phi_ddot=-0.15, phi_dddot=0.2,
        beta=1e-2, m_sq=0.25,
    )
    mod_p3 = frw_field_equations(
        0.4, -0.25, 0.3, 0.1,
        phi=0.5, phi_dot=0.12, phi_ddot=-0.15, phi_dddot=5.2,
        beta=1e-2, m_sq=0.25,
    )

    assert abs(mod_H3["E_00"] - base["E_00"]) < 1e-13
    assert abs(mod_p3["E_00"] - base["E_00"]) < 1e-13
    assert abs(mod_H3["E_ii"] - base["E_ii"]) > 0.1
    assert abs(mod_p3["E_ii"] - base["E_ii"]) > 0.1


def test_frw_field_equations_are_diagonal_isotropic_and_scale_invariant():
    """Flat FRW tensors are diagonal, spatially isotropic, and `a`-rescaling invariant."""
    r1 = frw_field_equations(
        0.45, -0.2, 0.15, -0.05,
        phi=0.4, phi_dot=0.12, phi_ddot=-0.1, phi_dddot=0.08,
        beta=1e-2, m_sq=0.2, a=1.0,
    )
    r2 = frw_field_equations(
        0.45, -0.2, 0.15, -0.05,
        phi=0.4, phi_dot=0.12, phi_ddot=-0.1, phi_dddot=0.08,
        beta=1e-2, m_sq=0.2, a=2.7,
    )

    for key in ("E", "LHS", "T_G"):
        M = r2[key]
        off = M - np.diag(np.diag(M))
        assert np.max(np.abs(off)) < 1e-14
        assert M[1, 1] == pytest.approx(M[2, 2], rel=1e-13, abs=1e-14)
        assert M[1, 1] == pytest.approx(M[3, 3], rel=1e-13, abs=1e-14)

    for scalar_key in ("E_00", "E_ii", "eom_phi", "lambda_G", "lambda_G_dot", "w_eff", "w_lambda"):
        assert r2[scalar_key] == pytest.approx(r1[scalar_key], rel=1e-12, abs=1e-14)


def test_frw_field_equations_reproduce_gr_linearly_in_beta():
    """On an exact GR scalar jet, `E_00`, `E_ii`, and `eom_phi` all vanish as `O(beta)`."""
    gr = gr_frw_scalar_jet(phi=0.4, phi_dot=0.15, m_sq=0.25)
    vals = []
    for beta in (1e-3, 1e-4, 1e-5):
        r = frw_field_equations(
            gr["H"], gr["H_dot"], gr["H_ddot"], gr["H_dddot"],
            phi=gr["phi"], phi_dot=gr["phi_dot"],
            phi_ddot=gr["phi_ddot"], phi_dddot=gr["phi_dddot"],
            beta=beta, m_sq=0.25,
        )
        vals.append((abs(r["E_00"]), abs(r["E_ii"]), abs(r["eom_phi"])))

    for comp in range(3):
        assert vals[-1][comp] < 1e-4
        assert vals[1][comp] / vals[0][comp] == pytest.approx(0.1, rel=0.05)
        assert vals[2][comp] / vals[1][comp] == pytest.approx(0.1, rel=0.02)


# ---------------------------------------------------------------------------
# 4. On-shell (00) + (ij) solve and mutual consistency
# ---------------------------------------------------------------------------


def test_solve_hdot_from_ij_recovers_gr_and_shifts_at_order_beta():
    """`solve_hdot_from_ij` zeroes `(E_ii, eom_phi)` and shifts `H_dot` at `O(beta)`."""
    phi, phi_dot, m_sq = 0.4, 0.15, 0.25
    gr = gr_frw_scalar_jet(phi, phi_dot, m_sq=m_sq)
    shifts = []
    for beta in (1e-2, 1e-3, 1e-4):
        sol = solve_hdot_from_ij(gr["H"], phi, phi_dot, beta=beta, m_sq=m_sq)
        assert sol["converged"]
        assert abs(sol["E_ii"]) < 1e-10
        assert abs(sol["eom_phi"]) < 1e-10
        shifts.append((sol["H_dot"] - sol["H_dot_GR"]) / beta)

    # Nonzero finite O(beta) shift that stabilises as beta -> 0
    assert abs(shifts[-1]) > 0.1
    assert shifts[-1] == pytest.approx(shifts[-2], rel=0.02)


def test_solve_frw_on_shell_satisfies_all_equations_and_mutual_consistency():
    """Full on-shell `(00)+(ij)+EOM` solve: `H_dot` from `(ij)` matches `dH/dt` from `(00)`.

    By the exact Noether/Bianchi identity, the order-reduced `(ij)` solution and
    the time derivative of the `(00)`-constrained `H(phi, phi_dot)` must agree
    identically through `O(beta)`, leaving only an `O(beta^2)` truncation error.
    """
    phi, phi_dot, m_sq = 0.4, 0.15, 0.25
    sols = [
        solve_frw_on_shell(phi, phi_dot, beta=b, m_sq=m_sq, check_consistency=True)
        for b in (1e-2, 1e-3, 1e-4)
    ]

    for sol in sols:
        assert sol["converged"]
        assert abs(sol["E_00"]) < 1e-10
        assert abs(sol["E_ii"]) < 1e-10
        assert abs(sol["eom_phi"]) < 1e-10
        assert sol["rho_lambda"] > 0.0

    # Genuine O(beta) shifts in H, H_dot, and w_eff
    hdot_shifts = [(s["H_dot"] - s["H_dot_GR"]) / s["beta"] for s in sols]
    assert abs(hdot_shifts[-1]) > 0.1
    assert hdot_shifts[-1] == pytest.approx(hdot_shifts[-2], rel=0.02)

    weff_shifts = [(s["w_eff"] - s["w_eff_GR"]) / s["beta"] for s in sols]
    assert abs(weff_shifts[-1]) > 0.1
    assert weff_shifts[-1] == pytest.approx(weff_shifts[-2], rel=0.02)

    # Mutual consistency between (00) and (ij): |H_dot - H_dot_from_00| = O(beta^2)
    c_1e3 = sols[1]["consistency_error"]
    c_1e4 = sols[2]["consistency_error"]
    assert c_1e4 < 5e-8
    assert (c_1e3 / c_1e4) == pytest.approx(100.0, rel=0.2)


def test_solve_frw_on_shell_massless_stiff_scalar():
    """Massless scalar (`m_sq = 0`): stiff fluid `w_eff -> +1` and consistent `(00)/(ij)`."""
    sol = solve_frw_on_shell(
        phi=0.0, phi_dot=0.12, beta=1e-3, m_sq=0.0, check_consistency=True
    )
    assert abs(sol["E_00"]) < 1e-10
    assert abs(sol["E_ii"]) < 1e-10
    assert abs(sol["eom_phi"]) < 1e-10
    assert sol["w_eff_GR"] == pytest.approx(1.0, abs=1e-12)
    assert sol["w_eff"] == pytest.approx(1.0, abs=1e-2)
    assert sol["consistency_error"] < 1e-5


# ---------------------------------------------------------------------------
# 5. Exact Lambda_G gradient, w_eff, and w_Lambda
# ---------------------------------------------------------------------------


def test_lambda_G_grad_from_jets_matches_finite_differences():
    """`lambda_G_grad_from_jets` matches central differences of `lambda_G_from_blocks`."""
    G_N = 1.0
    beta = 1e-2
    alpha = 48.0 * np.pi * G_N * beta
    m_sq = 0.3

    em = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
    pt = np.array([2.0, 0.3, -0.2, 0.1])
    t, x, y, z = sp.symbols("t x y z")
    syms = [t, x, y, z]
    expr = 0.4 * t + 0.05 * sp.sin(t) + 0.03 * sp.sin(x) + 0.02 * y**2

    def eval_lg(coords):
        curv = curvature_jet(em, coords)
        psi, d1, d2, d3 = scalar_derivatives(expr, coords, syms)
        mj = canonical_scalar_matter_jets(d1, d2, d3, phi=psi, m_sq=m_sq)
        th = theta_jets(curv, mj, alpha, beta)
        Gj = gfield_jets_from_theta(curv, th)
        lg = lambda_G_from_blocks(float(Gj[0].f), Gj[1].f, Gj[2].f, beta)
        grad = lambda_G_grad_from_jets(th, Gj, beta)
        return lg, grad

    _, grad_exact = eval_lg(pt)
    h = 1e-5
    grad_fd = np.zeros(4)
    for a in range(4):
        e = np.zeros(4)
        e[a] = h
        grad_fd[a] = (eval_lg(pt + e)[0] - eval_lg(pt - e)[0]) / (2.0 * h)

    assert np.max(np.abs(grad_exact)) > 1e-3  # non-vacuous
    assert np.max(np.abs(grad_exact - grad_fd)) < 1e-8


def test_w_lambda_is_minus_one_on_exact_desitter():
    """On de Sitter (`H_dot = 0`, vacuum), `Lambda_G = const > 0` so `w_Lambda = -1`."""
    res = frw_field_equations(0.6, 0.0, 0.0, 0.0, beta=1e-2)
    assert res["lambda_G"] > 0.0
    assert res["lambda_G_dot"] == pytest.approx(0.0, abs=1e-14)
    assert res["w_eff"] == pytest.approx(-1.0, abs=1e-14)
    assert res["w_lambda"] == pytest.approx(-1.0, abs=1e-12)
    assert res["p_lambda"] == pytest.approx(-res["rho_lambda"], rel=1e-12)


@pytest.mark.parametrize("n", [0.5, 2.0 / 3.0, 1.0, 2.0])
def test_w_lambda_matches_small_beta_powerlaw_closed_form(n):
    """On small-beta vacuum power-law `a = t^n`, `Lambda_G ~ beta H^4` gives
    `w_Lambda -> -1 + 4/(3n) = 1 + 2 w_eff`."""
    t0 = 2.0
    H0 = n / t0
    H1 = -n / t0**2
    H2 = 2.0 * n / t0**3
    H3 = -6.0 * n / t0**4

    res = frw_field_equations(H0, H1, H2, H3, beta=1e-5)
    expected_w_eff = -1.0 + 2.0 / (3.0 * n)
    expected_w_lam = -1.0 + 4.0 / (3.0 * n)
    assert res["w_eff"] == pytest.approx(expected_w_eff, abs=1e-12)
    assert res["w_lambda"] == pytest.approx(expected_w_lam, abs=5e-4)
    # Continuity identity -rho_Lambda_dot = 3 H (rho_Lambda + p_Lambda)
    continuity = res["rho_lambda_dot"] + 3.0 * H0 * (res["rho_lambda"] + res["p_lambda"])
    assert abs(continuity) < 1e-14


def test_w_eff_and_w_lambda_in_slow_roll_scalar_regime():
    """In slow roll (`phi_dot^2 << V`), both `w_eff` and `w_lambda` approach `-1`."""
    sol = solve_frw_on_shell(phi=1.0, phi_dot=-1e-3, beta=1e-3, m_sq=0.25)
    assert sol["rho_lambda"] > 0.0
    assert sol["w_eff"] < -0.99
    assert abs(sol["w_lambda"] + 1.0) < 2e-2
    # Exact continuity identity -rho_Lambda_dot = 3 H (rho_Lambda + p_Lambda)
    continuity = sol["rho_lambda_dot"] + 3.0 * sol["H"] * (
        sol["rho_lambda"] + sol["p_lambda"]
    )
    assert abs(continuity) < 1e-14


def test_lambda_G_fluid_edge_cases():
    """`lambda_G_fluid` returns NaN cleanly at `H = 0` or `Lambda_G = 0`."""
    f_zero_H = lambda_G_fluid(0.0, 1e-3, 0.0)
    assert np.isnan(f_zero_H["p_lambda"])
    assert np.isnan(f_zero_H["w_lambda"])

    f_zero_L = lambda_G_fluid(0.5, 0.0, 0.0)
    assert f_zero_L["rho_lambda"] == 0.0
    assert np.isnan(f_zero_L["w_lambda"])
