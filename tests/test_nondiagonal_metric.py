"""Non-diagonal metric tests for the full Eq. (66)-(68) pipeline.

All previously generated backgrounds (flat, Schwarzschild, FRW linear/power-law,
flat-sliced de Sitter) were diagonal. Painleve-Gullstrand Schwarzschild
(`g_01 = sqrt(Rs/r)`) and Painleve-Gullstrand de Sitter (`g_01 = -H r`) have
genuinely non-diagonal `g_{mu nu}`, `g^{mu nu}`, and 2-form metric `g_(2)`
(and PG de Sitter also has non-diagonal `R_{mu nu} = 3 H^2 g_{mu nu} != 0`),
exercising every metric-slot contraction with `g_{mu nu} != 0` (`mu != nu`).
"""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from gfe.derivatives import (
    check_against_fd,
    christoffel_exact,
    desitter_exact,
    desitter_pg_exact,
    painleve_gullstrand_exact,
    ricci_exact,
    ricci_scalar_exact,
    riemann_exact,
    schwarzschild_exact,
)
from gfe.forms import bivector_basis, lambda_G_from_blocks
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
)
from gfe.metric import covariant_form_metric
from gfe.validate.gr_limit import field_equation_gr_limit, sector_traces, theta2_beta_trace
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


def _vacuum_lhs_and_blocks(em, coords: np.ndarray, beta: float):
    g = em.metric(coords)
    curv = curvature_jet(em, coords)
    theta = theta_jets(curv, _zero_matter_jets(4), 0.0, beta)
    G_jets = gfield_jets_from_theta(curv, theta)
    blocks = {0: float(G_jets[0].f), 1: G_jets[1].f, 2: G_jets[2].f}
    sd = second_derivs_from_theta_jets(em, coords, G_jets, curv=curv)
    Dt, _ = D_tensor_terms(blocks, sd, g)
    LG = lambda_G_from_blocks(blocks[0], blocks[1], blocks[2], beta)
    LHS = einstein_residual(
        blocks, g, ricci_exact(em, coords), ricci_scalar_exact(em, coords),
        riemann_exact(em, coords), LG, D=Dt,
    )
    return LHS, Dt, LG, blocks


def _div_cov2(em, coords: np.ndarray, tensor_fn, h: float = 1e-4) -> np.ndarray:
    """Central-difference covariant divergence `nabla^mu T_{mu nu}`."""
    g = em.metric(coords)
    g_inv = np.linalg.inv(g)
    gamma, _ = christoffel_exact(em, coords)
    T0 = tensor_fn(coords)
    dT = np.zeros((4, 4, 4))
    for a in range(4):
        e = np.zeros(4)
        e[a] = h
        dT[a] = (tensor_fn(coords + e) - tensor_fn(coords - e)) / (2.0 * h)
    nabla_T = (
        dT
        - np.einsum("lrm,ln->rmn", gamma, T0)
        - np.einsum("lrn,ml->rmn", gamma, T0)
    )
    return np.einsum("mr,rmn->n", g_inv, nabla_T)


# ---------------------------------------------------------------------------
# 1. Structure & derivatives of the non-diagonal backgrounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "em,pt",
    [
        (painleve_gullstrand_exact(1.0), np.array([0.0, 4.0, 1.1, 0.3])),
        (desitter_pg_exact(0.4), np.array([0.0, 1.2, 1.1, 0.3])),
    ],
    ids=["pg-schwarzschild", "pg-desitter"],
)
def test_nondiagonal_backgrounds_have_nonzero_offdiag_g_ginv_and_g2(em, pt):
    """Non-vacuity guard: `g`, `g^{-1}`, and flattened `g_(2)` are genuinely non-diagonal."""
    g = em.metric(pt)
    g_inv = np.linalg.inv(g)
    assert abs(g[0, 1]) > 0.1
    assert abs(g_inv[0, 1]) > 0.1

    g2 = covariant_form_metric(g)
    basis = bivector_basis(4)
    gF = np.array([[2.0 * g2[m, n, r, s] for (r, s) in basis] for (m, n) in basis])
    offdiag_gF = gF - np.diag(np.diag(gF))
    assert np.max(np.abs(offdiag_gF)) > 0.1

    # Exact dGamma matches Richardson-extrapolated FD of the metric alone
    fd = check_against_fd(em, pt)
    assert fd["rel_diff"] < 1e-6


def test_pg_schwarzschild_curvature_invariants_and_lambda_G_coordinate_invariance():
    """PG Schwarzschild is Ricci-flat, has `K = 12 Rs^2/r^6`, and matches Schwarzschild `Lambda_G`."""
    Rs = 1.0
    r = 4.0
    pt = np.array([0.0, r, 1.1, 0.3])
    em_pg = painleve_gullstrand_exact(Rs)
    em_sc = schwarzschild_exact(Rs)

    g = em_pg.metric(pt)
    g_inv = np.linalg.inv(g)
    ric = ricci_exact(em_pg, pt)
    R = ricci_scalar_exact(em_pg, pt)
    riem = riemann_exact(em_pg, pt)
    riem_low = np.einsum("ae,ebcd->abcd", g, riem)
    riem_up = np.einsum("ai,bj,ck,dl,ijkl->abcd", g_inv, g_inv, g_inv, g_inv, riem_low)
    K = float(np.einsum("abcd,abcd->", riem_low, riem_up))

    assert np.max(np.abs(ric)) < 1e-14
    assert abs(R) < 1e-14
    assert K == pytest.approx(12.0 * Rs**2 / r**6, rel=1e-13)
    assert abs(theta2_beta_trace(em_pg, pt)) < 1e-12

    # Coordinate invariance of Lambda_G and quadratic-curvature protection |LHS| = O(beta^2)
    LHS_pg, _, LG_pg, _ = _vacuum_lhs_and_blocks(em_pg, pt, beta=1e-2)
    _, _, LG_sc, _ = _vacuum_lhs_and_blocks(em_sc, pt, beta=1e-2)
    assert LG_pg > 0.0
    assert LG_pg == pytest.approx(LG_sc, rel=1e-13)
    assert np.max(np.abs(LHS_pg - LHS_pg.T)) < 1e-14

    fe = field_equation_gr_limit(em_pg, pt, betas=(1e-2, 1e-3, 1e-4))
    assert fe["passed"] is True
    assert fe["slope"] == pytest.approx(2.0, abs=0.05)


def test_pg_desitter_invariants_gate_a_exact_zero_D_and_lambda_G_invariance():
    """PG de Sitter has non-diagonal `R_{mu nu} = 3 H^2 g_{mu nu}`, exact `D = 0`,
    passes Gate A traces, and matches flat-sliced de Sitter `Lambda_G`."""
    H = 0.4
    pt_pg = np.array([0.0, 1.2, 1.1, 0.3])
    pt_fl = np.array([0.3, 0.4, -0.2, 0.7])
    em_pg = desitter_pg_exact(H)
    em_fl = desitter_exact(H, 1.0)

    g = em_pg.metric(pt_pg)
    ric = ricci_exact(em_pg, pt_pg)
    R = ricci_scalar_exact(em_pg, pt_pg)
    assert abs(ric[0, 1]) > 0.1  # genuinely non-diagonal Ricci tensor
    assert np.allclose(ric, 3.0 * H**2 * g, atol=1e-13)
    assert R == pytest.approx(12.0 * H**2, rel=1e-13)

    # Gate A traces on a non-diagonal curved metric
    tr = sector_traces(em_pg, pt_pg)
    assert tr["trace_0"] == pytest.approx(R, rel=1e-13)
    assert tr["trace_1"] == pytest.approx(R, rel=1e-13)
    assert tr["trace_2"] == pytest.approx(R, rel=1e-13)
    assert theta2_beta_trace(em_pg, pt_pg) == pytest.approx(R, rel=1e-8)

    # Exact D_munu = 0 and Lambda_G coordinate invariance against flat-sliced de Sitter
    LHS_pg, Dt_pg, LG_pg, _ = _vacuum_lhs_and_blocks(em_pg, pt_pg, beta=1e-2)
    _, _, LG_fl, _ = _vacuum_lhs_and_blocks(em_fl, pt_fl, beta=1e-2)
    assert np.max(np.abs(Dt_pg)) < 1e-12
    assert LG_pg == pytest.approx(LG_fl, rel=1e-13)
    assert np.max(np.abs(LHS_pg - LHS_pg.T)) < 1e-14


# ---------------------------------------------------------------------------
# 2. Contracted Bianchi & 4D Noether identities on non-diagonal metrics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "em,pt",
    [
        (painleve_gullstrand_exact(1.0), np.array([0.0, 4.0, 1.1, 0.3])),
        (desitter_pg_exact(0.4), np.array([0.0, 1.2, 1.1, 0.3])),
    ],
    ids=["pg-schwarzschild", "pg-desitter"],
)
def test_contracted_bianchi_holds_on_nondiagonal_metrics_at_finite_beta(em, pt):
    """`nabla^mu LHS_{mu nu} = 0` holds across all 4 components on non-diagonal metrics."""
    beta = 1e-2
    div = _div_cov2(em, pt, lambda c: _vacuum_lhs_and_blocks(em, c, beta)[0])
    assert np.max(np.abs(div)) < 1e-9


def test_4d_noether_identity_on_nondiagonal_pg_schwarzschild_with_massive_scalar():
    """Full 4D off-shell Noether identity with inhomogeneous massive scalar on non-diagonal PG."""
    G_N = 1.0
    beta = 1e-2
    alpha = 48.0 * np.pi * G_N * beta
    kappa = 24.0 * np.pi * G_N
    m_sq = 0.25

    em = painleve_gullstrand_exact(1.0)
    pt = np.array([0.5, 4.0, 1.1, 0.3])
    t, r, th, ph = sp.symbols("t r theta phi")
    syms = [t, r, th, ph]
    # Clearly timelike gradient with dependence on t, r, theta
    expr = 0.35 * t + 0.04 * sp.sin(t) + 0.02 * sp.sin(r) + 0.015 * sp.cos(th)

    def eval_at(coords):
        g = em.metric(coords)
        g_inv = np.linalg.inv(g)
        curv = curvature_jet(em, coords)
        psi, d1, d2, d3 = scalar_derivatives(expr, coords, syms)
        mj = canonical_scalar_matter_jets(d1, d2, d3, phi=psi, m_sq=m_sq)
        th_j = theta_jets(curv, mj, alpha, beta)
        Gj = gfield_jets_from_theta(curv, th_j)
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
        return E, J_up, dpsi, blocks[0], m_sq * psi

    E0, J0, dpsi0, G0_0, Vp0 = eval_at(pt)
    assert np.max(np.abs(E0 - E0.T)) < 1e-13

    gamma, _ = christoffel_exact(em, pt)
    div_E = _div_cov2(em, pt, lambda c: eval_at(c)[0])
    h = 1e-4
    dJ = np.zeros((4, 4))
    for a in range(4):
        e = np.zeros(4)
        e[a] = h
        dJ[a] = (eval_at(pt + e)[1] - eval_at(pt - e)[1]) / (2.0 * h)
    div_J = float(np.trace(dJ) + np.einsum("mml,l->", gamma, J0))
    eom = div_J - G0_0 * Vp0
    noether = div_E + kappa * eom * dpsi0

    assert np.max(np.abs(div_E)) > 0.5  # genuinely off-shell
    assert np.max(np.abs(noether)) < 1e-7
