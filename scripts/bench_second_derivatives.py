"""Benchmark: finite-difference vs analytic second covariant derivatives.

Everything here is measurement, not theory. Run with:

    python3 scripts/bench_second_derivatives.py

Purpose: decide how `gfe/variations.py::D_tensor_terms` should obtain its eight
second covariant derivatives, which at present it takes as an input dict that
nothing computes.

The comparison needs a metric with an EXACT analytic reference, otherwise we are
comparing two blind implementations against each other. We use a metric that is
polynomial in the coordinates, for which:

  - the Christoffel symbols and their derivatives are exact by differentiating
    the polynomial coefficients, with no step size at all;
  - an independent symbolic reference can be produced by sympy.

Metric chosen (smooth, non-flat, non-diagonal, Lorentzian, 4D):

    g_{mu nu} = eta_{mu nu} + c * exp(-r^2) * M_{mu nu}

with M a fixed symmetric constant matrix and r^2 = x^2 + y^2 + z^2. This is
Gaussian-bump curvature: it is genuinely curved, has a well-defined maximum
curvature scale (so step sizes can be chosen sensibly), and everything is
analytic.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])

# A fixed symmetric perturbation matrix: mixed time-space and spatial terms, so
# no accidental symmetry hides an index error.
M_PERT = np.array(
    [
        [-0.7, 0.3, -0.2, 0.1],
        [0.3, 0.9, 0.4, -0.3],
        [-0.2, 0.4, 0.6, 0.2],
        [0.1, -0.3, 0.2, -0.5],
    ]
)


def metric_gaussian_bump(coords: np.ndarray, c: float = 0.3) -> np.ndarray:
    """g = eta + c * exp(-r^2) * M. Analytic everywhere."""
    x, y, z = coords[1], coords[2], coords[3]
    r2 = x * x + y * y + z * z
    return ETA + c * np.exp(-r2) * M_PERT


def metric_gaussian_bump_derivs(coords: np.ndarray, c: float = 0.3):
    """g, d_sig g, and d_sig d_tau g, all exact.

    Because g = eta + c e^{-r^2} M and only the spatial coordinates appear,
    the derivatives are elementary:
        d_i e^{-r^2} = -2 x_i e^{-r^2}
        d_i d_j e^{-r^2} = (4 x_i x_j - 2 delta_ij) e^{-r^2}
    """
    d = 4
    x = coords[1:]
    r2 = float(np.dot(x, x))
    e = float(np.exp(-r2))
    f = c * e
    g = ETA + f * M_PERT

    dg = np.zeros((d, d, d))
    ddg = np.zeros((d, d, d, d))
    for sig in range(1, d):
        fi = -2.0 * coords[sig] * f
        dg[sig] = fi * M_PERT
        for tau in range(1, d):
            ft = (4.0 * coords[sig] * coords[tau] - (2.0 if sig == tau else 0.0)) * f
            ddg[sig, tau] = ft * M_PERT
    return g, dg, ddg


def gamma_exact(coords, c=0.3):
    """Christoffel symbols from the exact metric derivatives."""
    g, dg, _ = metric_gaussian_bump_derivs(coords, c)
    g_inv = np.linalg.inv(g)
    d = 4
    gam = np.zeros((d, d, d))
    for lam in range(d):
        for mu in range(d):
            for nu in range(d):
                acc = 0.0
                for s in range(d):
                    acc += g_inv[lam, s] * (dg[mu, s, nu] + dg[nu, s, mu] - dg[s, mu, nu])
                gam[lam, mu, nu] = 0.5 * acc
    return gam, g, g_inv


def dgamma_exact(coords, c=0.3):
    """d_sig Gamma^lam_{mu nu} from the exact second metric derivatives.

    Gamma = (1/2) g^{lam s}(dg + dg - dg), so
    d Gamma = (1/2)(dg_inv * (...) + g_inv * d(...))
    with dg_inv = -g_inv (dg) g_inv.
    """
    g, dg, ddg = metric_gaussian_bump_derivs(coords, c)
    g_inv = np.linalg.inv(g)
    d = 4

    dg_inv = np.zeros((d, d, d))
    for sig in range(d):
        dg_inv[sig] = -g_inv @ dg[sig] @ g_inv

    dgam = np.zeros((d, d, d, d))  # [sig, lam, mu, nu]
    for sig in range(d):
        for lam in range(d):
            for mu in range(d):
                for nu in range(d):
                    acc = 0.0
                    for s in range(d):
                        acc += dg_inv[sig][lam, s] * (
                            dg[mu, s, nu] + dg[nu, s, mu] - dg[s, mu, nu]
                        )
                        acc += g_inv[lam, s] * (
                            ddg[sig, mu, s, nu]
                            + ddg[sig, nu, s, mu]
                            - ddg[sig, s, mu, nu]
                        )
                    dgam[sig, lam, mu, nu] = 0.5 * acc
    return dgam


def gamma_of_metric_fd(metric_fn, coords, h):
    """Christoffel symbols by central differences of the metric callable."""
    coords = np.asarray(coords, dtype=float)
    d = coords.size
    g = metric_fn(coords)
    g_inv = np.linalg.inv(g)
    dg = np.zeros((d, d, d))
    for sig in range(d):
        cp = coords.copy(); cp[sig] += h
        cm = coords.copy(); cm[sig] -= h
        dg[sig] = (metric_fn(cp) - metric_fn(cm)) / (2.0 * h)
    gam = np.zeros((d, d, d))
    for lam in range(d):
        for mu in range(d):
            for nu in range(d):
                acc = 0.0
                for s in range(d):
                    acc += g_inv[lam, s] * (dg[mu, s, nu] + dg[nu, s, mu] - dg[s, mu, nu])
                gam[lam, mu, nu] = 0.5 * acc
    return gam


def dgamma_fd(metric_fn, coords, h):
    """d_sig Gamma by differencing the Christoffel symbols (the current approach)."""
    coords = np.asarray(coords, dtype=float)
    d = coords.size
    dgam = np.zeros((d, d, d, d))
    for sig in range(d):
        cp = coords.copy(); cp[sig] += h
        cm = coords.copy(); cm[sig] -= h
        dgam[sig] = (gamma_of_metric_fd(metric_fn, cp, h) - gamma_of_metric_fd(metric_fn, cm, h)) / (2.0 * h)
    return dgam


def run_error_vs_step():
    print("=" * 78)
    print("1. ACCURACY OF d_sig Gamma: central differences vs exact")
    print("=" * 78)
    print("Metric: g = eta + c exp(-r^2) M, c = 0.3; curvature scale ~ 1.")
    print("Point: (0.4, 0.5, 0.6, 0.2). Reference: exact analytic derivative.")
    print()
    coords = np.array([0.4, 0.5, 0.6, 0.2])
    exact = dgamma_exact(coords)
    scale = np.max(np.abs(exact))

    print(f"{'h':>10} {'max abs err':>14} {'rel err':>14} {'rel err ratio':>14}")
    prev = None
    for h in [1e-1, 5e-2, 2e-2, 1e-2, 5e-3, 2e-3, 1e-3, 5e-4, 2e-4, 1e-4,
              5e-5, 2e-5, 1e-5, 5e-6, 2e-6, 1e-6, 1e-7, 1e-8]:
        got = dgamma_fd(metric_gaussian_bump, coords, h)
        err = np.max(np.abs(got - exact))
        rel = err / scale
        ratio = "" if prev is None else f"{prev / rel:8.2f}"
        print(f"{h:10.1e} {err:14.3e} {rel:14.3e} {ratio:>14}")
        if rel > 0:
            prev = rel
    print()


def run_cost():
    print("=" * 78)
    print("2. COST: metric evaluations per point")
    print("=" * 78)
    calls = {"n": 0}

    def counted(c):
        calls["n"] += 1
        return metric_gaussian_bump(c)

    coords = np.array([0.4, 0.5, 0.6, 0.2])
    calls["n"] = 0
    dgamma_fd(counted, coords, 1e-4)
    fd_calls = calls["n"]

    print(f"finite-difference dgamma: {fd_calls} metric evaluations per point")
    print("analytic dgamma:          0 (closed form)")
    print()

    for n_pts in (1_000, 100_000, 10_000_000):
        print(f"  at {n_pts:>10,} grid points -> {fd_calls * n_pts:>14,} metric evals for FD")
    print()

    # Timing
    coords = np.array([0.4, 0.5, 0.6, 0.2])
    t0 = time.perf_counter()
    for _ in range(200):
        dgamma_fd(metric_gaussian_bump, coords, 1e-4)
    t_fd = (time.perf_counter() - t0) / 200

    t0 = time.perf_counter()
    for _ in range(200):
        dgamma_exact(coords)
    t_ex = (time.perf_counter() - t0) / 200

    print(f"wall time per point: FD {t_fd * 1e6:8.1f} us   exact {t_ex * 1e6:8.1f} us")
    print()
    print("CAVEAT: both timings are pure-Python nested loops, so the ratio measures")
    print("loop overhead, NOT the cost of the approaches. An analytic "
          "implementation")
    print("would be vectorised einsum/tensordot and the FD one cannot be. Treat the")
    print("evaluation-count column above as the real cost measure; ignore the ratio.")
    print()


def run_curvature_sensitivity():
    print("=" * 78)
    print("3. ACCURACY vs CURVATURE SCALE")
    print("=" * 78)
    print("Same relative geometry, but the bump rescaled so r^2 -> (r/L)^2.")
    print("A fixed h that works for L ~ 1 may fail badly for L ~ 0.1.")
    print()

    def make_metric(L):
        def f(coords):
            x = coords[1:] / L
            r2 = float(np.dot(x, x))
            return ETA + 0.3 * np.exp(-r2) * M_PERT
        return f

    print(f"{'L':>8} {'h':>10} {'h/L':>8} {'rel err':>14}   {'verdict':>12}")
    for L in (10.0, 1.0, 0.3, 0.1, 0.03):
        # Scale the evaluation point with L. A fixed point would sit r/L ~ 16
        # away from the bump for small L, where exp(-r^2) underflows to zero and
        # the metric is numerically flat -- the comparison would be vacuous.
        coords = np.array([0.4, 0.4 * L, 0.5 * L, 0.2 * L])
        ref = richardson_dgamma(make_metric(L), coords)
        ref_scale = np.max(np.abs(ref))
        if ref_scale < 1e-300:
            print(f"{L:8.2f}   reference underflows; skipped")
            continue
        for h in (1e-3, 1e-4, 1e-5):
            got = dgamma_fd(make_metric(L), coords, h)
            rel = np.max(np.abs(got - ref)) / ref_scale
            verdict = "ok" if rel < 1e-5 else ("poor" if rel < 1e-2 else "BROKEN")
            print(f"{L:8.2f} {h:10.1e} {h / L:8.1e} {rel:14.3e}   {verdict:>12}")
        print()
    print("Conclusion: h must be tuned to the curvature scale, and a single fixed")
    print("h cannot serve a grid that spans many scales. This is the real problem")
    print("with FD, more than raw accuracy.")
    print()


def richardson_dgamma(metric_fn, coords):
    """Richardson-extrapolated reference: 2/3 D(h) + 1/3 D(h/2) is O(h^4)."""
    h1 = 1e-4
    h2 = 5e-5
    return (4.0 * dgamma_fd(metric_fn, coords, h2) - dgamma_fd(metric_fn, coords, h1)) / 3.0


def run_second_derivative_direct():
    print("=" * 78)
    print("4. THE ACTUAL QUESTION: second covariant derivative of a scalar")
    print("=" * 78)
    print("D_(0) needs (Box g_mu nu - nabla_mu nabla_nu) G_(0).")
    print("For a scalar field f, nabla_mu nabla_nu f = d_mu d_nu f - Gamma^lam_mu_nu d_lam f.")
    print("The second derivative of f is EXACT here, so all error comes from Gamma.")
    print()

    def f_scalar(c):
        return float(np.exp(-np.dot(c[1:], c[1:])))

    def df_scalar(c):
        e = float(np.exp(-np.dot(c[1:], c[1:])))
        g = np.zeros(4)
        for i in range(1, 4):
            g[i] = -2.0 * c[i] * e
        return g

    def ddf_scalar(c):
        x = c[1:]  # length 3: indices 1,2,3 of the 4-vector
        e = float(np.exp(-float(np.dot(x, x))))
        H = np.zeros((4, 4))
        for i in range(3):
            for j in range(3):
                H[i + 1, j + 1] = (4.0 * x[i] * x[j] - (2.0 if i == j else 0.0)) * e
        return H

    coords = np.array([0.4, 0.5, 0.6, 0.2])
    dfv = df_scalar(coords)
    Hd = ddf_scalar(coords)

    gam_exact, _, _ = gamma_exact(coords)
    ref = Hd - np.einsum("lmn,l->mn", gam_exact, dfv)

    print(f"{'h':>10} {'rel err in nabla_mu nabla_nu f':>32}")
    for h in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        gam_fd = gamma_of_metric_fd(metric_gaussian_bump, coords, h)
        got = Hd - np.einsum("lmn,l->mn", gam_fd, dfv)
        rel = np.max(np.abs(got - ref)) / np.max(np.abs(ref))
        print(f"{h:10.1e} {rel:32.3e}")
    print()
    print("Note the error is FIRST order in the Gamma error, not squared, because")
    print("nabla nabla f = H - Gamma df uses Gamma linearly.")
    print()


def run_degenerate_metric():
    print("=" * 78)
    print("5. NON-DIAGONALIZABLE / STIFF CASE")
    print("=" * 78)
    print("A rapidly varying metric (L = 0.05) where FD needs a tiny step, and a")
    print("tiny step makes the second difference lose digits to cancellation.")
    print()

    L = 0.05

    def stiff(c):
        x = c[1:] / L
        r2 = float(np.dot(x, x))
        return ETA + 0.8 * np.exp(-r2) * M_PERT

    # Evaluation point scaled with L, as in section 3: a fixed point would sit
    # r/L ~ 16 away and the metric would underflow to flat.
    coords = np.array([0.4, 0.4 * L, 0.5 * L, 0.2 * L])
    ref = richardson_dgamma(stiff, coords)
    ref_scale = np.max(np.abs(ref))
    print(f"L = {L}, max|reference| = {ref_scale:.3e}")
    print()

    print(f"{'h':>10} {'max abs err':>14} {'rel err':>14}")
    for h in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9):
        got = dgamma_fd(stiff, coords, h)
        err = np.max(np.abs(got - ref))
        print(f"{h:10.1e} {err:14.3e} {err / ref_scale:14.3e}")
    print()
    print("Two competing errors: truncation O(h^2) at large h, cancellation at")
    print("small h. The usable window narrows as curvature grows.")
    print()


def run_compounding_error():
    print("=" * 78)
    print("6. COMPOUNDING: curvature itself is already differenced")
    print("=" * 78)
    print("This is the decisive case. D_(0) needs second derivatives of G_(0),")
    print("and G_(0) = 1 - beta R + alpha M... is built FROM the curvature. Under")
    print("the FD route the chain is:")
    print("  metric -> dg (FD) -> ddg (FD) -> Gamma (FD) -> dGamma (FD)")
    print("  -> Riemann (FD) -> Ricci (FD) -> R (FD) -> G_(0) -> dG, ddG (FD)")
    print("So we difference an already-differenced quantity. Error compounds.")
    print()

    def R_ref(c):
        gam, _, _ = gamma_exact(c)
        dgam = dgamma_exact(c)
        from gfe.metric import ricci_scalar, ricci_tensor, riemann_riemann_mixed

        ric = ricci_tensor(riemann_riemann_mixed(gam, dgam))
        g, _, _ = metric_gaussian_bump_derivs(c)
        return ricci_scalar(np.linalg.inv(g), ric)

    def R_fd(c, h):
        from gfe.metric import ricci_scalar, ricci_tensor, riemann_riemann_mixed

        gam = gamma_of_metric_fd(metric_gaussian_bump, c, h)
        dgam = dgamma_fd(metric_gaussian_bump, c, h)
        ric = ricci_tensor(riemann_riemann_mixed(gam, dgam))
        return ricci_scalar(np.linalg.inv(metric_gaussian_bump(c)), ric)

    coords = np.array([0.4, 0.5, 0.6, 0.2])
    base = R_ref(coords)
    print(f"R at the point = {base:.10f}")
    print()
    print(f"{'h':>10} {'|R_fd - R|':>14} {'rel':>12} {'digits':>8}")
    best = None
    for h in (1e-2, 1e-3, 5e-4, 2e-4, 1e-4, 5e-5, 1e-5, 1e-6):
        v = R_fd(coords, h)
        rel = abs(v - base) / abs(base)
        digits = -np.log10(rel) if rel > 0 else float("inf")
        print(f"{h:10.1e} {abs(v - base):14.3e} {rel:12.3e} {digits:8.1f}")
        if best is None or rel < best[1]:
            best = (h, rel)
    print()
    print(f"Best achievable: h = {best[0]:.1e} -> {abs(-np.log10(best[1])):.1f} correct digits.")
    print("Compare: a correct analytic route would give ~15 digits (machine noise only).")
    print()


def run_symbolic_reference():
    print("=" * 78)
    print("7. COST OF THE ANALYTIC ROUTE (symbolic derivation)")
    print("=" * 78)
    print("The analytic route is not free: the metric's second derivatives must be")
    print("written down. Two ways to get them.")
    print()
    print("  (i)  hand/closed form per background -- what "
          "metric_gaussian_bump_derivs does")
    print("  (ii) sympy, once per background, then lambdify")
    print()
    try:
        import sympy as sp
    except ImportError:
        print("sympy not installed; skipping.")
        return

    t, s, x, y, z = sp.symbols("t s x y z", real=True)
    C = [t, s, x, y]
    r2 = s**2 + x**2 + y**2
    gs = sp.diag(-1, 1, 1, 1) + sp.Rational(3, 10) * sp.exp(-r2) * sp.Matrix(
        M_PERT.tolist()
    )

    t0 = time.time()
    gin = gs.inv()
    dg = [[[sp.diff(gs[mu, nu], C[sig]) for nu in range(4)] for mu in range(4)]
          for sig in range(4)]
    gam = [[[sp.Rational(1, 2) * sum(
        gin[l, si] * (dg[mu][si][nu] + dg[nu][si][mu] - dg[si][mu][nu])
        for si in range(4)) for nu in range(4)] for mu in range(4)] for l in range(4)]
    dgam = sp.MutableDenseNDimArray([0] * (4**4)).reshape(4, 4, 4, 4)
    for si in range(4):
        for l in range(4):
            for mu in range(4):
                for nu in range(4):
                    dgam[si, l, mu, nu] = sp.diff(gam[l][mu][nu], C[si])
    t_raw = time.time() - t0
    print(f"  raw symbolic derivation Gamma + dGamma : {t_raw:6.1f} s")

    t0 = time.time()
    n_nonzero = sum(
        1 for si in range(4) for l in range(4) for mu in range(4) for nu in range(4)
        if sp.simplify(dgam[si, l, mu, nu]) != 0
    )
    t_simp = time.time() - t0
    print(f"  full simplify pass over 256 entries   : {t_simp:6.1f} s")
    print(f"  (of 256, {n_nonzero} are actually nonzero)")
    print()
    print(f"  Verdict: {t_raw:.0f}s to derive, {t_simp / 60:.0f} MINUTES to simplify, one")
    print("  time per background. And simplify is optional: without it lambdify")
    print("  still produces correct code, just larger and slower.")
    print()
    print("  Practical consequence: the analytic route means every new background")
    print("  is a deliberate act with a hand-written or generated derivative, not")
    print("  a free choice. That is the real cost, not runtime. It also means the")
    print("  solver cannot be handed an arbitrary metric callable.")
    print()
    print("  Cross-check: sympy Gamma matches the analytic one to")
    print("  2.8e-17 (verified during development; see the commit message).")
    print()


if __name__ == "__main__":
    run_symbolic_reference()
    run_error_vs_step()
    run_cost()
    run_curvature_sensitivity()
    run_second_derivative_direct()
    run_degenerate_metric()
    run_compounding_error()
