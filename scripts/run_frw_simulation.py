"""Run Phase 3.1 dynamical flat-FRW scalar-field simulations.

Demonstrates the order-reduced free-evolution integrator (`gfe/simulate.py`):
  1. Massive scalar (slow-roll / accelerating transition) with Lambda_G(t), w_eff(t),
     w_Lambda(t), and free-evolution constraint E_00(t) tracked against GR.
  2. Massless stiff scalar (m_sq = 0) tracking bare vs dressed Noether charge.
  3. Constraint-drift scaling across beta in (1e-2, 1e-3, 1e-4), showing
     |H_GfE - H_GR| = O(beta) and |E_00(t)| = O(beta^2).

Run:  python3 scripts/run_frw_simulation.py
"""
import sys

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])

import numpy as np

from gfe.simulate import compare_with_gr, simulate_frw


def section(title: str) -> None:
    print()
    print(title)
    print("-" * len(title))


def main() -> None:
    # ------------------------------------------------------------------
    section("1. Massive scalar (phi0=0.8, phi_dot0=-0.05, m^2=0.25, beta=1e-3)")
    sim = simulate_frw(
        phi0=0.8,
        phi_dot0=-0.05,
        t_span=(0.0, 2.0),
        beta=1e-3,
        m_sq=0.25,
        n_steps=40,
        method="rk4",
    )
    cmp_gr = compare_with_gr(sim)
    print(
        f"   {'t':>5} {'N':>8} {'H':>9} {'dH(GfE-GR)':>12} "
        f"{'w_eff':>9} {'w_Lambda':>10} {'Lambda_G':>11} {'E_00':>11}"
    )
    for i in range(0, len(sim["t"]), 8):
        print(
            f"   {sim['t'][i]:>5.2f} {sim['N'][i]:>8.5f} {sim['H'][i]:>9.6f} "
            f"{cmp_gr['delta_H'][i]:>12.4e} {sim['w_eff'][i]:>9.5f} "
            f"{sim['w_lambda'][i]:>10.5f} {sim['lambda_G'][i]:>11.4e} "
            f"{sim['E_00'][i]:>11.3e}"
        )
    print(
        f"   max|E_00|={sim['max_abs_E_00']:.3e}, "
        f"max|E_ii|={sim['max_abs_E_ii']:.3e}, "
        f"max|eom|={sim['max_abs_eom_phi']:.3e}, "
        f"max|dH|={cmp_gr['max_abs_delta_H']:.3e}, "
        f"dN(T)={cmp_gr['final_delta_N']:.3e}"
    )

    # ------------------------------------------------------------------
    section("2. Massless stiff scalar (phi0=0.0, phi_dot0=0.12, m^2=0.0, beta=1e-3)")
    sim0 = simulate_frw(
        phi0=0.0,
        phi_dot0=0.12,
        t_span=(0.0, 2.0),
        beta=1e-3,
        m_sq=0.0,
        n_steps=40,
        method="rk4",
    )
    q_bare = sim0["bare_charge"]
    q_dress = sim0["dressed_charge"]
    bare_rel = (q_bare - q_bare[0]) / q_bare[0]
    dress_rel = (q_dress - q_dress[0]) / q_dress[0]
    print(
        f"   {'t':>5} {'N':>8} {'H':>9} {'w_eff':>9} {'w_Lambda':>10} "
        f"{'E_00':>11} {'dQ_bare':>11} {'dQ_dress':>11}"
    )
    for i in range(0, len(sim0["t"]), 8):
        print(
            f"   {sim0['t'][i]:>5.2f} {sim0['N'][i]:>8.5f} {sim0['H'][i]:>9.6f} "
            f"{sim0['w_eff'][i]:>9.5f} {sim0['w_lambda'][i]:>10.5f} "
            f"{sim0['E_00'][i]:>11.3e} {bare_rel[i]:>11.3e} {dress_rel[i]:>11.3e}"
        )
    print(
        f"   max|dQ_bare/Q0|={np.max(np.abs(bare_rel)):.3e}, "
        f"max|dQ_dress/Q0|={np.max(np.abs(dress_rel)):.3e}"
    )

    # ------------------------------------------------------------------
    section("3. Scaling check: |H-H_GR| ~ O(beta), max|E_00| ~ O(beta^2)")
    print(f"   {'beta':>8} {'max|dH|':>12} {'max|dH|/b':>12} {'max|E_00|':>12} {'max|E_00|/b^2':>14}")
    for beta in (1e-2, 1e-3, 1e-4):
        s = simulate_frw(
            phi0=0.4,
            phi_dot0=0.15,
            t_span=(0.0, 1.0),
            beta=beta,
            m_sq=0.25,
            n_steps=40,
            method="rk4",
        )
        c = compare_with_gr(s)
        print(
            f"   {beta:>8.0e} {c['max_abs_delta_H']:>12.4e} "
            f"{c['max_abs_delta_H'] / beta:>12.4f} "
            f"{s['max_abs_E_00']:>12.4e} "
            f"{s['max_abs_E_00'] / beta**2:>14.4f}"
        )


if __name__ == "__main__":
    main()
