"""Phase 3.1: dynamical order-reduced flat-FRW scalar-field simulation.

Integrates the coupled flat-FRW system for a canonical minimally coupled real
scalar field ``phi(t)`` with potential ``V(phi) = (1/2) m_sq phi^2`` under the
full modified field equations Eq. (66)-(68) (with order-reduced higher
derivatives via ``gfe.frw_dynamics.solve_hdot_from_ij``):

    dN/dt       = H
    dH/dt       = H_dot_from_ij(H, phi, phi_dot)
    dphi/dt     = phi_dot
    d(phi_dot)/dt = phi_ddot_from_eom(H, phi, phi_dot)

Initial data are placed on the ``(00)`` constraint surface once via
``solve_frw_on_shell``. Thereafter the evolution is **free**: ``(00)`` is never
re-imposed during integration, so ``E_00(t)`` serves as an independent
constraint-drift diagnostic (staying ``O(beta^2)`` by the exact 4D Noether
identity verified in Phase 3 Rung 3).

Tracked observables include ``Lambda_G(t)``, ``d(Lambda_G)/dt``,
``rho_lambda(t)``, ``p_lambda(t)``, ``w_lambda(t)``, ``w_eff(t)``, the bare
kinetic charge ``a^3 phi_dot``, and the dressed Noether charge
``a^3 [G_(1)]^0_0 phi_dot``.

Note: the independent literature (arXiv:2609.03082) finds a tensor
hyperbolicity obstruction off the locus ``dH/dt = K/a^2``; this module evolves
the homogeneous flat-FRW background only (no inhomogeneous tensor perturbations).
"""

from __future__ import annotations

import numpy as np

from .frw_dynamics import (
    effective_fluid,
    solve_frw_on_shell,
    solve_hdot_from_ij,
)

__all__ = [
    "massless_gr_analytic",
    "simulate_frw_gr",
    "simulate_frw",
    "compare_with_gr",
]


def _validate_common(
    t_span: tuple[float, float],
    a0: float,
    n_steps: int,
    method: str,
) -> tuple[float, float, float, int, str]:
    t0, t1 = float(t_span[0]), float(t_span[1])
    if t1 <= t0:
        raise ValueError(f"t_span must satisfy t1 > t0, got {t_span}")
    a0 = float(a0)
    if a0 <= 0.0:
        raise ValueError(f"a0 must be positive, got {a0}")
    n_steps = int(n_steps)
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    m = str(method).lower()
    if m not in ("rk4", "rk45"):
        raise ValueError(f"method must be 'rk4' or 'rk45', got {method!r}")
    return t0, t1, a0, n_steps, m


def _rk4_integrate(rhs, y0: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
    """Classic fixed-step 4th-order Runge-Kutta integrator."""
    ys = np.empty((len(t_grid), len(y0)), dtype=float)
    y = np.asarray(y0, dtype=float).copy()
    ys[0] = y
    for i in range(len(t_grid) - 1):
        t = float(t_grid[i])
        dt = float(t_grid[i + 1] - t)
        k1 = rhs(t, y)
        k2 = rhs(t + 0.5 * dt, y + 0.5 * dt * k1)
        k3 = rhs(t + 0.5 * dt, y + 0.5 * dt * k2)
        k4 = rhs(t + dt, y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        ys[i + 1] = y
    return ys


def massless_gr_analytic(
    phi0: float,
    phi_dot0: float,
    t,
    *,
    G_N: float = 1.0,
    a0: float = 1.0,
    t0: float = 0.0,
) -> dict:
    """Exact closed-form GR stiff-scalar solution (``m_sq = 0``, ``w = 1``).

    On flat FRW with a massless canonical real scalar:

        H_0 = sqrt(4 pi G_N / 3) |phi_dot0|,   s(t) = 1 + 3 H_0 (t - t0),
        a(t) = a0 s^(1/3),                     H(t) = H_0 / s,
        phi_dot(t) = phi_dot0 / s,             phi(t) = phi0 + (phi_dot0 / (3 H_0)) ln s.
    """
    t_arr = np.asarray(t, dtype=float)
    a0 = float(a0)
    if a0 <= 0.0:
        raise ValueError(f"a0 must be positive, got {a0}")
    G_N = float(G_N)
    phi0 = float(phi0)
    phi_dot0 = float(phi_dot0)

    H0 = float(np.sqrt(4.0 * np.pi * G_N / 3.0) * abs(phi_dot0))
    dt = t_arr - float(t0)
    s = 1.0 + 3.0 * H0 * dt
    if np.any(s <= 0.0):
        raise ValueError("analytic massless FRW solution hit the big-bang singularity (s <= 0)")

    ln_s = np.log(s)
    N = np.log(a0) + ln_s / 3.0
    a = a0 * np.exp(ln_s / 3.0)
    H = H0 / s
    H_dot = -3.0 * H * H
    phi_dot = phi_dot0 / s
    if phi_dot0 == 0.0:
        phi = np.full_like(t_arr, phi0, dtype=float)
    else:
        phi = phi0 + (phi_dot0 / (3.0 * H0)) * ln_s

    return {
        "t": t_arr,
        "N": N,
        "a": a,
        "H": H,
        "H_dot": H_dot,
        "phi": phi,
        "phi_dot": phi_dot,
    }


def simulate_frw_gr(
    phi0: float,
    phi_dot0: float,
    t_span: tuple[float, float],
    *,
    m_sq: float = 0.0,
    G_N: float = 1.0,
    a0: float = 1.0,
    n_steps: int = 100,
    method: str = "rk4",
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> dict:
    """Free-evolution GR flat-FRW simulation for a canonical real scalar.

    Initializes ``H_0`` on the ``(00)`` Friedmann constraint and evolves
    ``y = (N, H, phi, phi_dot)`` using only the ``(ij)`` equation and the
    Klein-Gordon equation. ``E_00 = 3 (3 H^2 - 8 pi G rho_matter)`` matches the
    ``beta -> 0`` normalization of GfE's ``E_00``.
    """
    t0, t1, a0, n_steps, method = _validate_common(t_span, a0, n_steps, method)
    m_sq = float(m_sq)
    G_N = float(G_N)
    phi0 = float(phi0)
    phi_dot0 = float(phi_dot0)

    V0 = 0.5 * m_sq * phi0 * phi0
    rho0 = 0.5 * phi_dot0 * phi_dot0 + V0
    if rho0 <= 0.0:
        raise ValueError("FRW scalar simulation requires positive initial energy density")
    H0 = float(np.sqrt(8.0 * np.pi * G_N * rho0 / 3.0))
    y0 = np.array([np.log(a0), H0, phi0, phi_dot0], dtype=float)
    t_grid = np.linspace(t0, t1, n_steps + 1)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        _N, H, phi, phi_dot = y
        p = 0.5 * phi_dot * phi_dot - 0.5 * m_sq * phi * phi
        H_dot = -1.5 * H * H - 4.0 * np.pi * G_N * p
        phi_ddot = -3.0 * H * phi_dot - m_sq * phi
        return np.array([H, H_dot, phi_dot, phi_ddot], dtype=float)

    if method == "rk4":
        ys = _rk4_integrate(rhs, y0, t_grid)
    else:
        from scipy.integrate import solve_ivp

        sol = solve_ivp(
            rhs, (t0, t1), y0, method="RK45", t_eval=t_grid, rtol=rtol, atol=atol
        )
        if not sol.success:
            raise RuntimeError(f"GR FRW solve_ivp failed: {sol.message}")
        ys = sol.y.T

    N = ys[:, 0]
    H = ys[:, 1]
    phi = ys[:, 2]
    phi_dot = ys[:, 3]
    a = np.exp(N)
    V = 0.5 * m_sq * phi * phi
    rho = 0.5 * phi_dot * phi_dot + V
    p = 0.5 * phi_dot * phi_dot - V
    H_dot = -1.5 * H * H - 4.0 * np.pi * G_N * p
    phi_ddot = -3.0 * H * phi_dot - m_sq * phi
    w_matter = np.where(rho != 0.0, p / rho, np.nan)
    w_eff = np.array([effective_fluid(h, hd, G_N)["w"] for h, hd in zip(H, H_dot)])
    # Factor of 3 matches GfE's beta -> 0 limit: R_G -> 3 R => LHS_00 -> 3 G_00.
    E_00 = 3.0 * (3.0 * H * H - 8.0 * np.pi * G_N * rho)
    bare_charge = a**3 * phi_dot

    return {
        "t": t_grid,
        "N": N,
        "a": a,
        "H": H,
        "H_dot": H_dot,
        "phi": phi,
        "phi_dot": phi_dot,
        "phi_ddot": phi_ddot,
        "rho_matter": rho,
        "p_matter": p,
        "w_matter": w_matter,
        "w_eff": w_eff,
        "E_00": E_00,
        "bare_charge": bare_charge,
        "m_sq": m_sq,
        "G_N": G_N,
        "a0": a0,
        "method": method,
        "max_abs_E_00": float(np.max(np.abs(E_00))),
    }


def simulate_frw(
    phi0: float,
    phi_dot0: float,
    t_span: tuple[float, float],
    beta: float,
    *,
    m_sq: float = 0.0,
    G_N: float = 1.0,
    a0: float = 1.0,
    n_steps: int = 50,
    method: str = "rk4",
    tol: float = 1e-11,
    rtol: float = 1e-7,
    atol: float = 1e-9,
) -> dict:
    """Free-evolution order-reduced GfE flat-FRW simulation.

    Initializes ``(H_0, H_dot_0, phi_ddot_0)`` on the ``(00)+(ij)+EOM`` surface
    using :func:`gfe.frw_dynamics.solve_frw_on_shell`, then integrates
    ``y = (N, H, phi, phi_dot)`` using only ``(ij)`` and the dressed scalar
    equation of motion via :func:`gfe.frw_dynamics.solve_hdot_from_ij`.
    The ``(00)`` constraint is never re-imposed during integration.
    """
    t0, t1, a0, n_steps, method = _validate_common(t_span, a0, n_steps, method)
    beta = float(beta)
    if beta <= 0.0:
        raise ValueError(f"beta must be positive, got {beta}")
    m_sq = float(m_sq)
    G_N = float(G_N)
    phi0 = float(phi0)
    phi_dot0 = float(phi_dot0)

    init = solve_frw_on_shell(
        phi0, phi_dot0, beta=beta, m_sq=m_sq, G_N=G_N, tol=tol
    )
    y0 = np.array([np.log(a0), init["H"], phi0, phi_dot0], dtype=float)
    t_grid = np.linspace(t0, t1, n_steps + 1)

    state = {
        "last_guess": (init["H_dot"], init["phi_ddot"]),
        "n_rhs_evals": 0,
    }

    def _solve_step(t: float, y: np.ndarray) -> dict:
        _N, H, phi, phi_dot = y
        try:
            sol = solve_hdot_from_ij(
                H,
                phi,
                phi_dot,
                beta=beta,
                m_sq=m_sq,
                G_N=G_N,
                initial_guess=state["last_guess"],
                tol=tol,
            )
        except (ValueError, RuntimeError) as exc:
            raise RuntimeError(
                f"FRW simulation failed at t={t:.6g} "
                f"(H={H:.6g}, phi={phi:.6g}, phi_dot={phi_dot:.6g}): {exc}"
            ) from exc
        state["last_guess"] = (sol["H_dot"], sol["phi_ddot"])
        return sol

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        state["n_rhs_evals"] += 1
        sol = _solve_step(t, y)
        return np.array([y[1], sol["H_dot"], y[3], sol["phi_ddot"]], dtype=float)

    n_pts = len(t_grid)
    if method == "rk4":
        ys = np.empty((n_pts, len(y0)), dtype=float)
        y = y0.copy()
        ys[0] = y
        records: list[dict] = []
        for i in range(n_pts - 1):
            t = float(t_grid[i])
            dt = float(t_grid[i + 1] - t)
            if i == 0:
                rec1 = init
            else:
                state["n_rhs_evals"] += 1
                rec1 = _solve_step(t, y)
            records.append(rec1)
            k1 = np.array([y[1], rec1["H_dot"], y[3], rec1["phi_ddot"]], dtype=float)
            k2 = rhs(t + 0.5 * dt, y + 0.5 * dt * k1)
            k3 = rhs(t + 0.5 * dt, y + 0.5 * dt * k2)
            k4 = rhs(t + dt, y + dt * k3)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            ys[i + 1] = y
        records.append(_solve_step(float(t_grid[-1]), ys[-1]))
    else:
        from scipy.integrate import solve_ivp

        sol_ivp = solve_ivp(
            rhs, (t0, t1), y0, method="RK45", t_eval=t_grid, rtol=rtol, atol=atol
        )
        if not sol_ivp.success:
            raise RuntimeError(f"GfE FRW solve_ivp failed: {sol_ivp.message}")
        ys = sol_ivp.y.T
        state["last_guess"] = (init["H_dot"], init["phi_ddot"])
        records = [
            init if i == 0 else _solve_step(float(t_grid[i]), ys[i])
            for i in range(n_pts)
        ]

    # Pack full diagnostics at every output time on the trajectory.
    keys = (
        "H_dot",
        "phi_ddot",
        "E_00",
        "E_ii",
        "eom_phi",
        "lambda_G",
        "lambda_G_dot",
        "rho_lambda",
        "rho_lambda_dot",
        "p_lambda",
        "w_lambda",
        "rho_eff",
        "p_eff",
        "w_eff",
        "rho_matter",
        "p_matter",
        "w_matter",
        "G0",
        "G1_00",
    )
    arrays = {k: np.empty(n_pts, dtype=float) for k in keys}
    for i, rec in enumerate(records):
        for k in keys:
            if k == "G0":
                arrays[k][i] = float(rec["G_blocks"][0])
            elif k == "G1_00":
                arrays[k][i] = float(rec["G_blocks"][1][0, 0])
            else:
                arrays[k][i] = float(rec[k])

    N = ys[:, 0]
    H = ys[:, 1]
    phi = ys[:, 2]
    phi_dot = ys[:, 3]
    a = np.exp(N)
    bare_charge = a**3 * phi_dot
    dressed_charge = a**3 * arrays["G1_00"] * phi_dot

    out = {
        "t": t_grid,
        "N": N,
        "a": a,
        "H": H,
        "phi": phi,
        "phi_dot": phi_dot,
        **arrays,
        "bare_charge": bare_charge,
        "dressed_charge": dressed_charge,
        "beta": beta,
        "alpha": float(init["alpha"]),
        "kappa": float(init["kappa"]),
        "m_sq": m_sq,
        "G_N": G_N,
        "a0": a0,
        "method": method,
        "max_abs_E_00": float(np.max(np.abs(arrays["E_00"]))),
        "max_abs_E_ii": float(np.max(np.abs(arrays["E_ii"]))),
        "max_abs_eom_phi": float(np.max(np.abs(arrays["eom_phi"]))),
        "min_lambda_G": float(np.min(arrays["lambda_G"])),
        "n_rhs_evals": int(state["n_rhs_evals"]),
    }
    return out


def compare_with_gr(sim: dict) -> dict:
    """Compare a GfE FRW simulation dict against the matched GR evolution."""
    t = np.asarray(sim["t"], dtype=float)
    gr = simulate_frw_gr(
        float(sim["phi"][0]),
        float(sim["phi_dot"][0]),
        (float(t[0]), float(t[-1])),
        m_sq=float(sim["m_sq"]),
        G_N=float(sim["G_N"]),
        a0=float(sim["a0"]),
        n_steps=len(t) - 1,
        method="rk4",
    )
    delta_N = sim["N"] - gr["N"]
    delta_H = sim["H"] - gr["H"]
    delta_H_dot = sim["H_dot"] - gr["H_dot"]
    delta_phi = sim["phi"] - gr["phi"]
    delta_phi_dot = sim["phi_dot"] - gr["phi_dot"]
    delta_w_eff = sim["w_eff"] - gr["w_eff"]

    return {
        "gr": gr,
        "delta_N": delta_N,
        "delta_H": delta_H,
        "delta_H_dot": delta_H_dot,
        "delta_phi": delta_phi,
        "delta_phi_dot": delta_phi_dot,
        "delta_w_eff": delta_w_eff,
        "max_abs_delta_H": float(np.max(np.abs(delta_H))),
        "final_delta_N": float(delta_N[-1]),
        "max_abs_delta_w_eff": float(np.max(np.abs(delta_w_eff))),
    }
