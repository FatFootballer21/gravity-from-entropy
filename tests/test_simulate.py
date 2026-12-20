"""Phase 3.1 tests: dynamical order-reduced flat-FRW scalar-field simulation."""

from __future__ import annotations

import numpy as np
import pytest

from gfe.simulate import (
    compare_with_gr,
    massless_gr_analytic,
    simulate_frw,
    simulate_frw_gr,
)


def test_gr_massless_simulation_matches_exact_analytic_solution():
    """GR free evolution on a massless scalar matches the closed-form stiff solution."""
    phi0, phi_dot0 = 0.25, 0.12
    sim = simulate_frw_gr(phi0, phi_dot0, (0.0, 2.0), m_sq=0.0, n_steps=200, method="rk4")
    exact = massless_gr_analytic(phi0, phi_dot0, sim["t"], G_N=1.0, a0=1.0, t0=0.0)

    assert np.max(np.abs(sim["N"] - exact["N"])) < 1e-10
    assert np.max(np.abs(sim["H"] - exact["H"])) < 1e-10
    assert np.max(np.abs(sim["phi"] - exact["phi"])) < 1e-10
    assert np.max(np.abs(sim["phi_dot"] - exact["phi_dot"])) < 1e-10
    assert sim["max_abs_E_00"] < 1e-11
    q = sim["bare_charge"]
    assert np.max(np.abs(q - q[0])) / abs(q[0]) < 1e-10


def test_gr_massive_simulation_preserves_hamiltonian_constraint():
    """GR free evolution on a massive scalar preserves `E_00 = 0` for RK4 and RK45."""
    for method, n_steps in (("rk4", 400), ("rk45", 80)):
        sim = simulate_frw_gr(
            0.4, 0.15, (0.0, 2.0), m_sq=0.25, n_steps=n_steps, method=method
        )
        assert sim["max_abs_E_00"] < 1e-10


def test_gfe_simulation_converges_to_gr_linearly_in_beta_with_nonzero_shift():
    """GfE shift vs GR is `O(beta)` while free-evolution `E_00(t)` drift is `O(beta^2)`."""
    betas = (1e-2, 1e-3, 1e-4)
    sims = []
    cmps = []
    for beta in betas:
        s = simulate_frw(
            phi0=0.4,
            phi_dot0=0.15,
            t_span=(0.0, 1.0),
            beta=beta,
            m_sq=0.25,
            n_steps=20,
            method="rk4",
        )
        assert s["max_abs_E_ii"] < 1e-10
        assert s["max_abs_eom_phi"] < 1e-10
        assert s["min_lambda_G"] > 0.0
        sims.append(s)
        cmps.append(compare_with_gr(s))

    # Nonzero O(beta) shift in H and N, stabilising as beta -> 0
    dH_scaled = [c["max_abs_delta_H"] / b for c, b in zip(cmps, betas)]
    dN_scaled = [abs(c["final_delta_N"]) / b for c, b in zip(cmps, betas)]
    assert dH_scaled[-1] > 0.05
    assert dN_scaled[-1] > 0.05
    assert dH_scaled[-1] == pytest.approx(dH_scaled[-2], rel=0.05)
    assert dN_scaled[-1] == pytest.approx(dN_scaled[-2], rel=0.05)
    assert (cmps[1]["max_abs_delta_H"] / cmps[2]["max_abs_delta_H"]) == pytest.approx(
        10.0, rel=0.05
    )

    # Free-evolution (00) constraint drift scales strictly as O(beta^2)
    # (compare 1e-2 vs 1e-3, well above the ~6e-7 RK4 truncation floor at n_steps=20;
    # at beta=1e-4 E_00 hits that RK4 floor and stays below 1e-6).
    e00_1e2 = sims[0]["max_abs_E_00"]
    e00_1e3 = sims[1]["max_abs_E_00"]
    e00_1e4 = sims[2]["max_abs_E_00"]
    assert e00_1e4 < 1e-6
    assert (e00_1e2 / e00_1e3) == pytest.approx(100.0, rel=0.15)


def test_massless_scalar_dressed_noether_charge_conservation():
    """Bare charge `a^3 phi_dot` drifts at `O(beta)`; dressed charge drifts at `O(beta^2)`."""
    sims = []
    bare_drifts = []
    dressed_drifts = []
    for beta in (1e-2, 1e-3):
        s = simulate_frw(
            phi0=0.0,
            phi_dot0=0.12,
            t_span=(0.0, 1.5),
            beta=beta,
            m_sq=0.0,
            n_steps=20,
            method="rk4",
        )
        qb = s["bare_charge"]
        qd = s["dressed_charge"]
        bare_drifts.append(float(np.max(np.abs(qb - qb[0])) / abs(qb[0])))
        dressed_drifts.append(float(np.max(np.abs(qd - qd[0])) / abs(qd[0])))
        sims.append(s)

    # Non-vacuous O(beta) bare-charge drift
    assert bare_drifts[0] > 1e-3
    assert (bare_drifts[0] / bare_drifts[1]) == pytest.approx(10.0, rel=0.1)

    # Dressed charge is conserved through O(beta) with O(beta^2) truncation drift.
    # At n_steps=20 the RK4 floor is ~8e-8 on dQ_dress(1e-3)~5e-7 (ratio ~80;
    # rises to ~95 at n_steps=60).
    assert dressed_drifts[1] < 0.01 * bare_drifts[1]
    assert (dressed_drifts[0] / dressed_drifts[1]) == pytest.approx(100.0, rel=0.25)

    # Stiff-fluid regime and exact Lambda_G continuity at every step
    s0 = sims[1]
    assert np.allclose(s0["w_eff"], 1.0, atol=5e-2)
    assert np.all(s0["rho_lambda"] > 0.0)
    assert np.all(s0["w_lambda"] > 0.0)
    continuity = s0["rho_lambda_dot"] + 3.0 * s0["H"] * (
        s0["rho_lambda"] + s0["p_lambda"]
    )
    assert np.max(np.abs(continuity)) < 1e-13


def test_slow_roll_massive_scalar_inflation_tracks_accelerating_expansion():
    """Slow-roll massive scalar stays accelerating with `w_eff, w_Lambda ~ -1`."""
    sim = simulate_frw(
        phi0=1.0,
        phi_dot0=-1e-3,
        t_span=(0.0, 2.0),
        beta=1e-3,
        m_sq=0.25,
        n_steps=20,
        method="rk4",
    )
    assert sim["N"][-1] > 1.0
    assert sim["w_eff"][0] < -0.99
    assert np.all(sim["w_eff"] < -0.9)
    assert sim["min_lambda_G"] > 0.0
    assert sim["w_lambda"][0] == pytest.approx(-1.0, abs=1e-2)
    assert np.all(np.abs(sim["w_lambda"] + 1.0) < 0.15)
    assert sim["max_abs_E_00"] < 5e-4
    assert sim["max_abs_E_00"] / (9.0 * sim["H"][0] ** 2) < 5e-5
    continuity = sim["rho_lambda_dot"] + 3.0 * sim["H"] * (
        sim["rho_lambda"] + sim["p_lambda"]
    )
    assert np.max(np.abs(continuity)) < 1e-13


def test_rk4_step_convergence_and_rk45_agreement():
    """Fixed-step RK4 (10 vs 20 steps) and adaptive RK45 agree tightly."""
    kwargs = dict(
        phi0=0.4, phi_dot0=0.15, t_span=(0.0, 1.0), beta=1e-3, m_sq=0.25
    )
    s10 = simulate_frw(**kwargs, n_steps=10, method="rk4")
    s20 = simulate_frw(**kwargs, n_steps=20, method="rk4")
    s_ivp = simulate_frw(**kwargs, n_steps=10, method="rk45", rtol=1e-6, atol=1e-8)

    for key in ("H", "N", "phi", "lambda_G"):
        assert s10[key][-1] == pytest.approx(s20[key][-1], rel=1e-5, abs=1e-7)
        assert s20[key][-1] == pytest.approx(s_ivp[key][-1], rel=1e-5, abs=1e-7)


def test_invalid_simulation_inputs_raise():
    """Invalid physical or numerical parameters fail loudly with ValueError."""
    with pytest.raises(ValueError, match="beta"):
        simulate_frw(0.4, 0.1, (0.0, 1.0), beta=-1e-3)
    with pytest.raises(ValueError, match="a0"):
        simulate_frw(0.4, 0.1, (0.0, 1.0), beta=1e-3, a0=0.0)
    with pytest.raises(ValueError, match="t_span"):
        simulate_frw(0.4, 0.1, (1.0, 0.5), beta=1e-3)
    with pytest.raises(ValueError, match="method"):
        simulate_frw(0.4, 0.1, (0.0, 1.0), beta=1e-3, method="euler")
    with pytest.raises(ValueError, match="energy density|H > 0"):
        simulate_frw(0.0, 0.0, (0.0, 1.0), beta=1e-3, m_sq=0.0)
