"""Re-derive the finite-beta numbers measured through the JET path.

Why this exists
---------------
`gfe.jet.theta_jets` used to add the RAISED-index Riemann `R^rho_{sigma mu nu}`
into the COVARIANT 2-form slot of sector 2 (docs/validation.md G.8). That is
unaffected at beta = 0, because the sector-2 block is the identity there, but it
contaminated every finite-beta number computed through `theta_jets` at O(beta).
This script recomputes them on the corrected block.

Numbers measured on the VALUE-LEVEL path (`gfe.frw_dynamics`,
`gfe.validate.*`, gates A/B/C) never touched `theta_jets` and are unaffected;
the last section re-measures one of them as a control.

Run:  python3 scripts/report_finite_beta.py
"""
import sys

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])

import numpy as np
import sympy as sp

from gfe.derivatives import (
    frw_exact_powerlaw,
    ricci_exact,
    ricci_scalar_exact,
    riemann_exact,
)
from gfe.forms import lambda_G_from_blocks
from gfe.jet import _jet_matrix, constant, curvature_jet, gfield_jets_from_theta, theta_jets
from gfe.matter import scalar_derivatives, scalar_matter_jets, scalar_stress_energy
from gfe.variations import (
    D_tensor_terms,
    einstein_residual,
    second_derivs_from_theta_jets,
)

G_N = 1.0
ALPHA_OVER_BETA = 48.0 * np.pi * G_N
KAPPA = 24.0 * np.pi * G_N          # alpha/(2 beta), measured in docs G.4
D = 4

ZERO_JETS = {
    0: constant(0.0, D),
    1: _jet_matrix(np.zeros((D, D)), D),
    2: _jet_matrix(np.zeros((D, D, D, D)), D),
}


def blocks_and_D(em, coords, matter_jets, beta):
    """Theta -> G-blocks, D-tensor and Lambda_G for one point."""
    alpha = ALPHA_OVER_BETA * beta
    curv = curvature_jet(em, coords)
    theta = theta_jets(curv, matter_jets, alpha, beta)
    G_jets = gfield_jets_from_theta(curv, theta)
    blocks = {
        0: float(G_jets[0].f),
        1: G_jets[1].f,
        2: G_jets[2].f,
    }
    sd = second_derivs_from_theta_jets(em, coords, G_jets)
    Dt, _ = D_tensor_terms(blocks, sd, em.metric(coords))
    LG = lambda_G_from_blocks(blocks[0], blocks[1], blocks[2], beta)
    return blocks, Dt, LG


def e00(em, coords, matter_jets, beta, T=None):
    g = em.metric(coords)
    blocks, Dt, LG = blocks_and_D(em, coords, matter_jets, beta)
    return einstein_residual(
        blocks, g, ricci_exact(em, coords), ricci_scalar_exact(em, coords),
        riemann_exact(em, coords), LG, D=Dt, T=T,
        kappa=KAPPA if T is not None else None,
    )[0, 0], LG


def section(title):
    print()
    print(title)
    print("-" * len(title))


def main():
    # ------------------------------------------------------------------
    section("1. Vacuum flat FRW: E_00/(9H^2) = 1 + c*beta")
    print("   known answer: beta -> 0 must give exactly 9H^2, i.e. ratio 1.")
    n, t_p = 2.0 / 3.0, 2.0
    H = n / t_p
    em = frw_exact_powerlaw(1.0, n, 1.0)
    coords = np.array([t_p, 0.0, 0.0, 0.0])
    rows = []
    print(f"   {'beta':>8}{'E_00/(9H^2)':>16}{'(ratio-1)/beta':>18}")
    for beta in (1e-2, 1e-3, 1e-4, 1e-5):
        val, _ = e00(em, coords, ZERO_JETS, beta)
        ratio = val / (9.0 * H * H)
        rows.append((beta, ratio))
        print(f"   {beta:>8.0e}{ratio:>16.9f}{(ratio - 1.0) / beta:>18.6f}")
    coeffs = [(r - 1.0) / b for b, r in rows[-3:]]
    c_vac = float(np.mean(coeffs))
    print(f"   c = {c_vac:.6f}   (spread {max(coeffs) - min(coeffs):.2e} over the last 3 rows)")
    # History of this coefficient, each value measured on the code as it stood:
    #   0.630959  sector-2 block used the RAISED Riemann tensor (wrong slot)
    #   1.104     sector-2 slot fixed
    #   1.071002  missing d(Gamma) in the second covariant derivative fixed (H.1)
    #   0.733260  Eq. (68) term5/term6 missing their second metric factor (I.4)
    print("   previous values: 0.630959 -> 1.104 -> 1.071002 -> 0.733260"
          f" -> {c_vac:.6f}")

    # ------------------------------------------------------------------
    section("2. Massless scalar on a GR solution: a = t^(2/3), phi = -C/t")
    print("   known answer: this solves GR exactly, so E_00 -> 0 as beta -> 0,")
    print("   and kappa = alpha/(2 beta) = 24 pi G is the value that achieves it.")
    t, x, y, z = sp.symbols("t x y z")
    syms = [t, x, y, z]
    C = np.sqrt(3.0 * H * H / (4.0 * np.pi * G_N)) * t_p**2
    expr = -C / t
    phi, d1, d2, d3 = scalar_derivatives(expr, coords, syms)
    g = em.metric(coords)
    T = scalar_stress_energy(g, np.asarray(d1))
    matter = scalar_matter_jets(d1, d2, d3, phi)

    print(f"   rho = T_00 = {T[0, 0]:.9f}   3G_00 = 9H^2 = {3 * H * H:.9f}"
          f"   8 pi G rho = {8 * np.pi * G_N * T[0, 0]:.9f}")
    print(f"   {'beta':>8}{'E_00/beta':>14}{'dressing/beta':>16}{'Lambda_G/beta':>16}")
    density = []
    for beta in (1e-2, 1e-3, 1e-4, 1e-5):
        with_m, LG_m = e00(em, coords, matter, beta, T=T)
        without_m, _ = e00(em, coords, ZERO_JETS, beta, T=T)
        density.append((with_m, (with_m - without_m) / beta, LG_m / beta))
        print(f"   {beta:>8.0e}{with_m / beta:>14.6f}{density[-1][1]:>16.6f}"
              f"{density[-1][2]:>16.6f}")
    print(f"   E_00 -> 0 linearly in beta (last value {density[-1][0]:.3e});")
    print(f"   dressing contrast -> {density[-1][1]:.4f} * beta, "
          f"Lambda_G -> {density[-1][2]:.4f} * beta")

    # ------------------------------------------------------------------
    section("3. Control: value-level Lambda_G ~ H^4 (NOT on the jet path)")
    print("   This never touched theta_jets, so it must be unchanged.")
    from gfe.derivatives import frw_exact_powerlaw as _pl

    beta = 1e-2
    print(f"   beta = {beta}, flat FRW power laws a = t^n, value-level blocks")
    print(f"   {'n':>6}{'t':>7}{'H':>11}{'Lambda_G':>14}{'Lambda_G/H^4':>15}")
    exps = []
    for n_pl, t_pl in ((0.5, 1.0), (2.0 / 3.0, 1.0), (1.0, 1.0), (2.0, 1.0)):
        em_pl = _pl(1.0, n_pl, 1.0)
        pt = np.array([t_pl, 0.0, 0.0, 0.0])
        H_pl = n_pl / t_pl
        # value-level: build Theta from the closed-form curvature blocks
        from gfe.matter import curvature_blocks, theta_sectors
        from gfe.metric import covariant_form_metric as _cfm
        gg = em_pl.metric(pt)
        gi = np.linalg.inv(gg)
        Rlow = np.einsum("rl,lsmn->rsmn", gg, riemann_exact(em_pl, pt))
        thv = theta_sectors(
            gg, gi, {0: np.zeros((1, 1)), 1: np.zeros((4, 4)), 2: np.zeros((4, 4, 4, 4))},
            curvature_blocks(ricci_scalar_exact(em_pl, pt), ricci_exact(em_pl, pt), Rlow),
            ALPHA_OVER_BETA * beta, beta,
        )
        lam = []
        lam.append(float(np.asarray(thv[0]).reshape(())))
        lam += list(np.linalg.eigvals(np.asarray(thv[1]).real).real)
        lam += list(np.linalg.eigvals(np.asarray(thv[2]).real).real)
        lam = np.array(lam)
        LG = float(np.sum(lam - 1.0 - np.log(lam))) / (2.0 * beta)
        exps.append(LG / H_pl**4)
        print(f"   {n_pl:>6.2f}{t_pl:>7.1f}{H_pl:>11.6f}{LG:>14.6e}{LG / H_pl**4:>15.6f}")
    print("   the H^4 scaling of the exponent is measured in section 4")

    # ------------------------------------------------------------------
    section("4. Control: Lambda_G ~ H^4 exponent on one history")
    print("   fit d log Lambda_G / d log H along a = t^n; a cosmological constant")
    print("   would give 0, a quartic gives 4.")
    n_pl = 1.0
    em_pl = _pl(1.0, n_pl, 1.0)
    from gfe.matter import curvature_blocks, theta_sectors

    logH, logL = [], []
    for t_pl in (0.7, 0.85, 1.0, 1.2, 1.4, 1.7):
        pt = np.array([t_pl, 0.0, 0.0, 0.0])
        gg = em_pl.metric(pt)
        gi = np.linalg.inv(gg)
        Rlow = np.einsum("rl,lsmn->rsmn", gg, riemann_exact(em_pl, pt))
        thv = theta_sectors(
            gg, gi, {0: np.zeros((1, 1)), 1: np.zeros((4, 4)), 2: np.zeros((4, 4, 4, 4))},
            curvature_blocks(ricci_scalar_exact(em_pl, pt), ricci_exact(em_pl, pt), Rlow),
            ALPHA_OVER_BETA * beta, beta,
        )
        lam = np.concatenate([[float(np.asarray(thv[0]).reshape(()))],
                              np.linalg.eigvals(np.asarray(thv[1]).real).real,
                              np.linalg.eigvals(np.asarray(thv[2]).real).real])
        LG = float(np.sum(lam - 1.0 - np.log(lam))) / (2.0 * beta)
        logH.append(np.log(n_pl / t_pl))
        logL.append(np.log(abs(LG)))
    slope = float(np.polyfit(logH, logL, 1)[0])
    print(f"   measured d log Lambda_G / d log H = {slope:.4f}   (quartic => 4)")


if __name__ == "__main__":
    main()
