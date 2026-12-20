"""Exact first and second derivatives of the metric, per background.

This is the analytic derivative layer chosen over finite differences; see
docs/second_derivatives_comparison.md for the measurements behind that choice.

The contract
------------
A background supplies

    g, dg, ddg   with   dg[sig, mu, nu]      = d_sig g_{mu nu}
                        ddg[sig, tau, mu, nu] = d_sig d_tau g_{mu nu}

both exact, no step size. Everything downstream (Christoffel, Riemann, Ricci,
D_{mu nu}) then inherits full precision, and the only error in the field
equations comes from the linear algebra, not from differencing.

Why FD was rejected for this role
---------------------------------
Differentiating the metric to get Gamma, then differentiating Gamma by
difference-quotienting, then building the G-field from the curvature and
differentiating *that* again, compounds error. Measured on the Ricci scalar alone
the best achievable was 8 significant digits at an optimally tuned step, against
gate A's requirement of 1e-8 in the 3 beta R slope. See the comparison doc.

Interface
---------
A background is a small object with methods

    metric(coords)        -> (d, d)
    dmetric(coords)       -> (d, d, d)
    ddmetric(coords)      -> (d, d, d, d)

and nothing else. `ExactMetric` is a concrete base holding the callables, so a new
background is one constructor call.

Caching
-------
`metric_with_derivs` evaluates all three together. For static backgrounds the
derivatives with respect to t are identically zero and are filled as exact zeros,
not differenced.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "ExactMetric",
    "flat_metric",
    "schwarzschild_exact",
    "painleve_gullstrand_exact",
    "frw_exact",
    "desitter_exact",
    "desitter_pg_exact",
    "frw_exact_powerlaw",
    "christoffel_exact",
    "dchristoffel_exact",
    "riemann_exact",
    "ricci_exact",
    "ricci_scalar_exact",
    "check_against_fd",
]


class ExactMetric:
    """A metric plus exact first and second partial derivatives.

    Parameters
    ----------
    metric, dmetric, ddmetric : callables of coords
        Returning (d,d), (d,d,d) and (d,d,d,d) arrays respectively.
    name : str
        Used in error messages and test output.
    """

    def __init__(self, metric, dmetric, ddmetric, name: str = "<unnamed>", dddmetric=None,
                 ddddmetric=None):
        self.metric = metric
        self.dmetric = dmetric
        self.ddmetric = ddmetric
        # Fourth derivatives are needed for the SECOND derivative of Theta:
        # D_{mu nu} differentiates Theta twice, Theta is algebraic in R, and
        # d^2 R needs d^3 Gamma, which needs d^4 g. See PLAN.md 1.1b.
        self.ddddmetric = ddddmetric
        # Third derivatives are needed only to differentiate the G-field
        # constraint (PLAN.md 1.1b). They are generated symbolically by
        # scripts/gen_background_derivs.py rather than hand-derived.
        self.dddmetric = dddmetric
        self.name = name
        # Optional generated Christoffel derivatives, keyed by order 0..3.
        # When present, gfe.jet.curvature_jet uses them instead of hand-derived
        # algebra.
        self.gamma_tables = None

    @property
    def has_third_derivatives(self) -> bool:
        return self.dddmetric is not None

    @property
    def has_fourth_derivatives(self) -> bool:
        return self.ddddmetric is not None

    def __call__(self, coords) -> np.ndarray:
        return self.metric(np.asarray(coords, dtype=float))

    def derivs(self, coords) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(g, dg, ddg) at coords, all exact."""
        c = np.asarray(coords, dtype=float)
        return self.metric(c), self.dmetric(c), self.ddmetric(c)

    def third_derivs(self, coords) -> np.ndarray:
        """d^3 g / dx^a dx^b dx^c at coords, shape (d,d,d,d,d).

        Raises rather than silently returning zeros, because a wrong third
        derivative propagates into Theta and then into the field equations,
        where it is invisible: the field equations would still look
        self-consistent, just wrong.
        """
        if self.dddmetric is None:
            raise NotImplementedError(
                f"{self.name} has no exact third derivatives; "
                "regenerate with scripts/gen_background_derivs.py"
            )
        return self.dddmetric(np.asarray(coords, dtype=float))

    def fourth_derivs(self, coords) -> np.ndarray:
        """d^4 g / dx^a dx^b dx^c dx^e at coords, shape (d,d,d,d,d,d).

        Needed for the second derivative of the G-field constraint. Raises if
        unavailable rather than returning zeros: a silently-zero fourth
        derivative makes Theta's Hessian look plausible while being wrong.
        """
        if self.ddddmetric is None:
            raise NotImplementedError(
                f"{self.name} has no exact fourth derivatives; "
                "regenerate with scripts/gen_background_derivs.py"
            )
        return self.ddddmetric(np.asarray(coords, dtype=float))

    def __repr__(self) -> str:
        return f"ExactMetric({self.name})"



def _attach_gamma_tables(em: ExactMetric, background: str, params: list) -> ExactMetric:
    """Attach generated Christoffel derivatives to an ExactMetric.

    When present, `gfe.jet.curvature_jet` takes Gamma and its derivatives from
    these tables instead of hand-derived algebra. That matters at third order:
    d^3 Gamma is 64 index combinations times three metric-derivative levels, and
    hand-writing it is exactly what PLAN.md 1.1b chose codegen to avoid.
    """
    from . import backgrounds_christoffel as bc

    def table(order):
        name = f"{background}_gamma" if order == 0 else f"{background}_gamma_d{order}"
        fn = getattr(bc, name, None)
        if fn is None:
            return None
        return lambda coords: fn(tuple(np.asarray(coords, dtype=float)), tuple(params))

    em.gamma_tables = {k: table(k) for k in (0, 1, 2, 3)}
    return em



# --------------------------------------------------------------------------
# Third derivatives from the generated tables
# --------------------------------------------------------------------------


def _fourth_from_table(fn, params, d: int = 4):
    """Adapt a generated 4th-order table (keyed by 4-tuples) to a 6-index array."""

    def ddddmetric(coords):
        if d != 4:
            raise NotImplementedError(
                "generated fourth derivatives are available for d = 4 only"
            )
        table = fn(tuple(np.asarray(coords, dtype=float)), tuple(params))
        out = np.zeros((d, d, d, d, d, d))
        for a in range(d):
            for b in range(d):
                for c in range(d):
                    for e in range(d):
                        out[a, b, c, e] = table[(a, b, c, e)]
        return out

    return ddddmetric


def _third_from_table(fn, params, d: int = 4):
    """Adapt a generated table (keyed by 3-tuples) to a (d,..,d) array.

    The generated module returns d^3 g / dx^a dx^b dx^c for each (a,b,c). The
    ExactMetric interface wants the full 5-index array, so assemble it once
    per call and cache nothing: the tables are cheap and stateless.

    If the background has more than 4 coordinates the generated table does not
    apply, and this raises rather than returning zeros.
    """

    def dddmetric(coords):
        if d != 4:
            raise NotImplementedError(
                "generated third derivatives are available for d = 4 only"
            )
        table = fn(tuple(np.asarray(coords, dtype=float)), tuple(params))
        out = np.zeros((d, d, d, d, d))
        for a in range(d):
            for b in range(d):
                for c in range(d):
                    out[a, b, c] = table[(a, b, c)]
        return out

    return dddmetric


# --------------------------------------------------------------------------
# Flat
# --------------------------------------------------------------------------


def flat_metric(d: int = 4) -> ExactMetric:
    """Minkowski; all derivatives vanish exactly."""
    g0 = np.diag([-1.0] + [1.0] * (d - 1))

    def metric(coords):
        return g0.copy()

    def dmetric(coords):
        return np.zeros((d, d, d))

    def ddmetric(coords):
        return np.zeros((d, d, d, d))

    def dddmetric(coords):
        return np.zeros((d, d, d, d, d))

    def ddddmetric(coords):
        return np.zeros((d, d, d, d, d, d))

    em = ExactMetric(
        metric, dmetric, ddmetric, name=f"flat(d={d})",
        dddmetric=dddmetric, ddddmetric=ddddmetric,
    )
    if d == 4:
        return _attach_gamma_tables(em, "flat", [])
    return em


# --------------------------------------------------------------------------
# Schwarzschild
# --------------------------------------------------------------------------


def schwarzschild_exact(Rs: float = 1.0) -> ExactMetric:
    """Schwarzschild in (t, r, theta, phi), exact derivatives.

        ds^2 = -f dt^2 + f^{-1} dr^2 + r^2 dtheta^2 + r^2 sin^2(theta) dphi^2
        f = 1 - Rs/r

    Only r and theta appear. With f = 1 - Rs/r:

        f'   = Rs/r^2
        f''  = -2Rs/r^3
        (1/f)'    = -f'/f^2
        (1/f)''   = 2f'^2/f^3 - f''/f^2
        (sin^2)'' wrt theta = 2(cos^2 - sin^2)

    Note the sin^2(theta) in g_phiphi. An earlier version of this background
    dropped it, and the metric was then not Einstein at all (R_{theta theta} =
    R_{phi phi} = -1 instead of 0). See test_variations.py.
    """
    if Rs <= 0:
        raise ValueError(f"Rs must be positive, got {Rs!r}")
    d = 4

    def _fs(r):
        f = 1.0 - Rs / r
        fp = Rs / r**2
        fpp = -2.0 * Rs / r**3
        # (1/f) and its derivatives
        g1 = 1.0 / f
        g1p = -fp / f**2
        g1pp = 2.0 * fp**2 / f**3 - fpp / f**2
        return f, fp, fpp, g1, g1p, g1pp

    def metric(coords):
        _, r, th, _ = coords
        f = 1.0 - Rs / r
        s = np.sin(th)
        return np.diag([-f, 1.0 / f, r * r, r * r * s * s])

    def dmetric(coords):
        _, r, th, _ = coords
        f, fp, fpp, g1, g1p, g1pp = _fs(r)
        s, c = np.sin(th), np.cos(th)
        out = np.zeros((d, d, d))  # out[sig, mu, nu]
        # d_r g_{tt} = -(f') ; d_r g_{rr} = (1/f)'
        out[1, 0, 0] = -fp
        out[1, 1, 1] = g1p
        # d_r g_{theta theta} = 2r ; d_r g_{phi phi} = 2r sin^2
        out[1, 2, 2] = 2.0 * r
        out[1, 3, 3] = 2.0 * r * s * s
        # d_theta g_{phi phi} = 2 r^2 sin theta cos theta
        out[2, 3, 3] = 2.0 * r * r * s * c
        return out

    def ddmetric(coords):
        _, r, th, _ = coords
        f, fp, fpp, g1, g1p, g1pp = _fs(r)
        s, c = np.sin(th), np.cos(th)
        out = np.zeros((d, d, d, d))  # out[sig, tau, mu, nu]
        # d_r d_r g_{tt} = -f''
        out[1, 1, 0, 0] = -fpp
        # d_r d_r g_{rr} = (1/f)''
        out[1, 1, 1, 1] = g1pp
        # d_r d_r g_{theta theta} = 2
        out[1, 1, 2, 2] = 2.0
        # d_r d_r g_{phi phi} = 2 sin^2
        out[1, 1, 3, 3] = 2.0 * s * s
        # d_r d_theta g_{phi phi} = d_theta d_r g_{phi phi} = 4 r sin cos
        out[1, 2, 3, 3] = 4.0 * r * s * c
        out[2, 1, 3, 3] = 4.0 * r * s * c
        # d_theta d_theta g_{phi phi} = 2 r^2 (cos^2 - sin^2)
        out[2, 2, 3, 3] = 2.0 * r * r * (c * c - s * s)
        return out

    from .backgrounds_derivs import schwarzschild_ddd, schwarzschild_dddd

    params = [float(Rs)]
    return _attach_gamma_tables(
        ExactMetric(
            metric, dmetric, ddmetric, name=f"schwarzschild(Rs={Rs})",
            dddmetric=_third_from_table(schwarzschild_ddd, params),
            ddddmetric=_fourth_from_table(schwarzschild_dddd, params),
        ),
        "schwarzschild",
        params,
    )


def painleve_gullstrand_exact(Rs: float = 1.0) -> ExactMetric:
    """Schwarzschild in Painleve-Gullstrand coordinates (non-diagonal g_01 != 0).

        ds^2 = -(1 - Rs/r) dt^2 + 2 sqrt(Rs/r) dt dr + dr^2 + r^2 dtheta^2 + r^2 sin^2(theta) dphi^2

    Exact Ricci-flat metric with genuinely non-diagonal g_{mu nu}, g^{mu nu},
    and 2-form metric g_(2), used to test every metric-slot contraction with
    g_{mu nu} != 0 (mu != nu) across the full Eq. (66)-(68) pipeline.
    """
    if Rs <= 0:
        raise ValueError(f"Rs must be positive, got {Rs!r}")
    d = 4

    def metric(coords):
        _, r, th, _ = coords
        v = np.sqrt(Rs / r)
        s = np.sin(th)
        g = np.zeros((d, d), dtype=float)
        g[0, 0] = -(1.0 - Rs / r)
        g[0, 1] = v
        g[1, 0] = v
        g[1, 1] = 1.0
        g[2, 2] = r * r
        g[3, 3] = r * r * s * s
        return g

    def dmetric(coords):
        _, r, th, _ = coords
        v = np.sqrt(Rs / r)
        vp = -0.5 * v / r
        s, c = np.sin(th), np.cos(th)
        out = np.zeros((d, d, d), dtype=float)
        out[1, 0, 0] = -Rs / (r * r)
        out[1, 0, 1] = vp
        out[1, 1, 0] = vp
        out[1, 2, 2] = 2.0 * r
        out[1, 3, 3] = 2.0 * r * s * s
        out[2, 3, 3] = 2.0 * r * r * s * c
        return out

    def ddmetric(coords):
        _, r, th, _ = coords
        v = np.sqrt(Rs / r)
        vpp = 0.75 * v / (r * r)
        s, c = np.sin(th), np.cos(th)
        out = np.zeros((d, d, d, d), dtype=float)
        out[1, 1, 0, 0] = 2.0 * Rs / (r**3)
        out[1, 1, 0, 1] = vpp
        out[1, 1, 1, 0] = vpp
        out[1, 1, 2, 2] = 2.0
        out[1, 1, 3, 3] = 2.0 * s * s
        out[1, 2, 3, 3] = 4.0 * r * s * c
        out[2, 1, 3, 3] = 4.0 * r * s * c
        out[2, 2, 3, 3] = 2.0 * r * r * (c * c - s * s)
        return out

    from .backgrounds_derivs import (
        painleve_gullstrand_ddd,
        painleve_gullstrand_dddd,
    )

    params = [float(Rs)]
    return _attach_gamma_tables(
        ExactMetric(
            metric,
            dmetric,
            ddmetric,
            name=f"painleve_gullstrand(Rs={Rs})",
            dddmetric=_third_from_table(painleve_gullstrand_ddd, params),
            ddddmetric=_fourth_from_table(painleve_gullstrand_dddd, params),
        ),
        "painleve_gullstrand",
        params,
    )


def desitter_pg_exact(H: float = 1.0) -> ExactMetric:
    """de Sitter in Painleve-Gullstrand coordinates (non-diagonal g_01 = -H r).

        ds^2 = -(1 - H^2 r^2) dt^2 - 2 H r dt dr + dr^2 + r^2 dtheta^2 + r^2 sin^2(theta) dphi^2

    Maximally symmetric curved background (R_{mu nu} = 3 H^2 g_{mu nu}, R = 12 H^2,
    K = 24 H^4) with genuinely non-diagonal metric, inverse metric, Ricci tensor,
    and 2-form metric g_(2).
    """
    if H <= 0:
        raise ValueError(f"H must be positive, got {H!r}")
    d = 4

    def metric(coords):
        _, r, th, _ = coords
        s = np.sin(th)
        g = np.zeros((d, d), dtype=float)
        g[0, 0] = -(1.0 - H * H * r * r)
        g[0, 1] = -H * r
        g[1, 0] = -H * r
        g[1, 1] = 1.0
        g[2, 2] = r * r
        g[3, 3] = r * r * s * s
        return g

    def dmetric(coords):
        _, r, th, _ = coords
        s, c = np.sin(th), np.cos(th)
        out = np.zeros((d, d, d), dtype=float)
        out[1, 0, 0] = 2.0 * H * H * r
        out[1, 0, 1] = -H
        out[1, 1, 0] = -H
        out[1, 2, 2] = 2.0 * r
        out[1, 3, 3] = 2.0 * r * s * s
        out[2, 3, 3] = 2.0 * r * r * s * c
        return out

    def ddmetric(coords):
        _, r, th, _ = coords
        s, c = np.sin(th), np.cos(th)
        out = np.zeros((d, d, d, d), dtype=float)
        out[1, 1, 0, 0] = 2.0 * H * H
        out[1, 1, 2, 2] = 2.0
        out[1, 1, 3, 3] = 2.0 * s * s
        out[1, 2, 3, 3] = 4.0 * r * s * c
        out[2, 1, 3, 3] = 4.0 * r * s * c
        out[2, 2, 3, 3] = 2.0 * r * r * (c * c - s * s)
        return out

    from .backgrounds_derivs import desitter_pg_ddd, desitter_pg_dddd

    params = [float(H)]
    return _attach_gamma_tables(
        ExactMetric(
            metric,
            dmetric,
            ddmetric,
            name=f"desitter_pg(H={H})",
            dddmetric=_third_from_table(desitter_pg_ddd, params),
            ddddmetric=_fourth_from_table(desitter_pg_dddd, params),
        ),
        "desitter_pg",
        params,
    )


# --------------------------------------------------------------------------
# de Sitter
# --------------------------------------------------------------------------


def desitter_exact(H: float = 1.0, a0: float = 1.0) -> ExactMetric:
    """de Sitter in flat slicing: a(t) = a0 exp(H t), exact derivatives.

    Constant curvature: R_{munu} = 3H^2 g_{munu}, R = 12H^2, and the Riemann
    tensor is H^2 (g_{mur}g_{nus} - g_{mus}g_{nur}). Two consequences are used as
    known answers:

    * Theta_(n) is proportional to the default n-form metric, hence COVARIANTLY
      CONSTANT, hence D_{munu} = 0 identically at every beta. That is a
      closed-form check on a curved background, which flat space cannot give.
    * Lambda_G is the only nonzero contributor to the field equation, so the
      LHS is purely algebraic and can be checked term by term.
    """
    d = 4

    def a_of(t: float) -> float:
        return a0 * np.exp(H * t)

    def metric(coords):
        a = a_of(coords[0])
        return np.diag([-1.0, a * a, a * a, a * a])

    def dmetric(coords):
        a = a_of(coords[0])
        out = np.zeros((d, d, d))
        for i in (1, 2, 3):
            out[0, i, i] = 2.0 * H * a * a
        return out

    def ddmetric(coords):
        a = a_of(coords[0])
        out = np.zeros((d, d, d, d))
        for i in (1, 2, 3):
            out[0, 0, i, i] = 4.0 * H * H * a * a
        return out

    from .backgrounds_derivs import desitter_ddd, desitter_dddd

    params = [float(a0), float(H)]
    return _attach_gamma_tables(
        ExactMetric(
            metric, dmetric, ddmetric, name=f"deSitter(a0={a0}, H={H})",
            dddmetric=_third_from_table(desitter_ddd, params),
            ddddmetric=_fourth_from_table(desitter_dddd, params),
        ),
        "desitter",
        params,
    )


# --------------------------------------------------------------------------
# FRW
# --------------------------------------------------------------------------


def frw_exact(a0: float = 1.0, H: float = 0.0, k: int = 0) -> ExactMetric:
    """Flat FRW with a(t) = a0 + H t, exact derivatives.

        ds^2 = -dt^2 + a(t)^2 (dx^2 + dy^2 + dz^2)

    With a(t) = a0 + H t:

        a' = H,  a'' = 0
        d_t g_{ii} = 2 a H
        d_t d_t g_{ii} = 2 H^2

    Linear a(t) keeps the second derivative nonzero but simple, which is enough
    to exercise the machinery without a second scale in the problem. For a
    realistic background pass an a(t) with its own derivatives (see the note in
    the docstring of `frw_exact_powerlaw`).
    """
    if a0 <= 0:
        raise ValueError(f"a0 must be positive, got {a0!r}")
    if k != 0:
        raise NotImplementedError("only flat FRW (k=0) is implemented")
    d = 4

    def a_of(t):
        return a0 + H * t

    def metric(coords):
        t = coords[0]
        a = a_of(t)
        return np.diag([-1.0, a * a, a * a, a * a])

    def dmetric(coords):
        t = coords[0]
        a = a_of(t)
        out = np.zeros((d, d, d))
        for i in (1, 2, 3):
            out[0, i, i] = 2.0 * a * H
        return out

    def ddmetric(coords):
        out = np.zeros((d, d, d, d))
        for i in (1, 2, 3):
            out[0, 0, i, i] = 2.0 * H * H
        return out

    from .backgrounds_derivs import frw_linear_ddd, frw_linear_dddd

    params = [float(a0), float(H)]
    return _attach_gamma_tables(
        ExactMetric(
            metric, dmetric, ddmetric, name=f"frw(a0={a0}, H={H})",
            dddmetric=_third_from_table(frw_linear_ddd, params),
            ddddmetric=_fourth_from_table(frw_linear_dddd, params),
        ),
        "frw_linear",
        params,
    )


def frw_exact_powerlaw(a0: float = 1.0, n: float = 0.5, t0: float = 1.0) -> ExactMetric:
    """Flat FRW with a(t) = a0 (t/t0)^n, the matter/radiation form.

    a' = n a / t,  a'' = n(n-1) a / t^2.

    Provided because a genuinely curved second derivative is a better test of
    the exact layer than the linear case.
    """
    if a0 <= 0 or t0 <= 0:
        raise ValueError("a0 and t0 must be positive")
    d = 4

    def a_of(t):
        return a0 * (t / t0) ** n

    def a_derivs(t):
        a = a_of(t)
        ap = n * a / t
        app = n * (n - 1.0) * a / (t * t)
        return a, ap, app

    def metric(coords):
        a, _, _ = a_derivs(coords[0])
        return np.diag([-1.0, a * a, a * a, a * a])

    def dmetric(coords):
        a, ap, _ = a_derivs(coords[0])
        out = np.zeros((d, d, d))
        for i in (1, 2, 3):
            out[0, i, i] = 2.0 * a * ap
        return out

    def ddmetric(coords):
        a, ap, app = a_derivs(coords[0])
        out = np.zeros((d, d, d, d))
        for i in (1, 2, 3):
            out[0, 0, i, i] = 2.0 * (ap * ap + a * app)
        return out

    from .backgrounds_derivs import frw_powerlaw_ddd, frw_powerlaw_dddd

    params = [float(a0), float(n), float(t0)]
    return _attach_gamma_tables(
        ExactMetric(
            metric, dmetric, ddmetric, name=f"frw_pl(n={n})",
            dddmetric=_third_from_table(frw_powerlaw_ddd, params),
            ddddmetric=_fourth_from_table(frw_powerlaw_dddd, params),
        ),
        "frw_powerlaw",
        params,
    )


# --------------------------------------------------------------------------
# Exact curvature from exact metric derivatives
# --------------------------------------------------------------------------


def christoffel_exact(em: ExactMetric, coords) -> tuple[np.ndarray, np.ndarray]:
    """Gamma and dGamma from exact metric derivatives. No step size anywhere.

    Gamma^lam_{mu nu} = (1/2) g^{lam s}(d_mu g_{s nu} + d_nu g_{s mu} - d_s g_{mu nu})
    d_sig Gamma^lam_{mu nu} = (1/2)[ dg_inv * (...) + g^{lam s} d_sig(...) ]

    Parameters
    ----------
    em : ExactMetric
    coords : (d,) array

    Returns
    -------
    (gamma, dgamma) with gamma[lam, mu, nu] and dgamma[sig, lam, mu, nu].
    """
    g, dg, ddg = em.derivs(coords)
    g_inv = np.linalg.inv(g)
    d = g.shape[0]

    # dg_inv[sig] = -g^{-1} (d_sig g) g^{-1}
    dg_inv = np.stack([-g_inv @ dg[sig] @ g_inv for sig in range(d)])

    gamma = np.zeros((d, d, d))
    for lam in range(d):
        for mu in range(d):
            for nu in range(d):
                acc = 0.0
                for s in range(d):
                    acc += g_inv[lam, s] * (dg[mu, s, nu] + dg[nu, s, mu] - dg[s, mu, nu])
                gamma[lam, mu, nu] = 0.5 * acc

    dgamma = np.zeros((d, d, d, d))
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
                    dgamma[sig, lam, mu, nu] = 0.5 * acc
    return gamma, dgamma


def dchristoffel_exact(em: ExactMetric, coords) -> np.ndarray:
    """d_sig Gamma^lam_{mu nu} alone."""
    return christoffel_exact(em, coords)[1]


def riemann_exact(em: ExactMetric, coords) -> np.ndarray:
    """R^rho_{sigma mu nu} from exact derivatives: FIRST index RAISED.

    The returned array is NOT the all-lower tensor. This matters and is easy to
    get wrong: contracting it as though all indices were down gives a number
    that looks plausible and is meaningless. Lower it explicitly:

        R_lower = np.einsum("ae,ebcd->abcd", g, riemann_exact(em, coords))

    which is then antisymmetric in (a, b) and in (c, d) and satisfies
    g^{sn} g^{ra} R_{asrn} = R.
    """
    gamma, dgamma = christoffel_exact(em, coords)
    g = em.metric(coords)
    d = g.shape[0]
    R = np.zeros((d, d, d, d))
    for rho in range(d):
        for sig in range(d):
            for mu in range(d):
                for nu in range(d):
                    acc = dgamma[mu, rho, sig, nu] - dgamma[nu, rho, sig, mu]
                    for tau in range(d):
                        acc += gamma[rho, mu, tau] * gamma[tau, sig, nu]
                        acc -= gamma[rho, nu, tau] * gamma[tau, sig, mu]
                    R[rho, sig, mu, nu] = acc
    return R


def ricci_exact(em: ExactMetric, coords) -> np.ndarray:
    """R_{sigma nu} = R^rho_{sigma rho nu}."""
    return np.einsum("rsrn->sn", riemann_exact(em, coords))


def ricci_scalar_exact(em: ExactMetric, coords) -> float:
    """R = g^{sigma nu} R_{sigma nu}. Note: not np.trace(R)."""
    g = em.metric(coords)
    return float(np.einsum("sn,sn->", np.linalg.inv(g), ricci_exact(em, coords)))


# --------------------------------------------------------------------------
# Cross-check against finite differences
# --------------------------------------------------------------------------

def check_against_fd(em: ExactMetric, coords, h: float | None = None) -> dict:
    """Compare exact dGamma against a Richardson-extrapolated FD estimate.

    This is the guard that catches a wrong hand-derived derivative. It is
    deliberately NOT a test of the exact layer against itself: the FD estimate
    is built from the metric alone, so it shares no algebra with the exact
    derivative.

    Returns a dict of relative discrepancies. A background whose exact
    derivatives are right will agree to roughly the FD's own accuracy, which is
    ~1e-7 for a single differencing at an optimally scaled step.
    """
    g, _, _ = em.derivs(coords)
    d = g.shape[0]
    if h is None:
        # Scale the step to the local curvature length, which is the only way
        # FD is meaningful across backgrounds with different scales.
        R = abs(ricci_scalar_exact(em, coords))
        h = 1e-4 if R < 1e-12 else min(1e-2, max(1e-6, 1e-3 / np.sqrt(R)))

    def gamma_fd(p, step):
        g_p = em.metric(p)
        g_inv_p = np.linalg.inv(g_p)
        dg_p = np.stack([
            (em.metric(p + step * np.eye(d)[sig]) - em.metric(p - step * np.eye(d)[sig]))
            / (2.0 * step)
            for sig in range(d)
        ])
        gam = np.zeros((d, d, d))
        for lam in range(d):
            for mu in range(d):
                for nu in range(d):
                    acc = 0.0
                    for s in range(d):
                        acc += g_inv_p[lam, s] * (
                            dg_p[mu, s, nu] + dg_p[nu, s, mu] - dg_p[s, mu, nu]
                        )
                    gam[lam, mu, nu] = 0.5 * acc
        return gam

    def dgamma_fd(step):
        out = np.zeros((d, d, d, d))
        for sig in range(d):
            e = step * np.eye(d)[sig]
            out[sig] = (gamma_fd(coords + e, step) - gamma_fd(coords - e, step)) / (2.0 * step)
        return out

    # Richardson: (4 D(h/2) - D(h)) / 3 cancels the O(h^2) term.
    fd = (4.0 * dgamma_fd(h / 2.0) - dgamma_fd(h)) / 3.0
    exact = dchristoffel_exact(em, coords)

    scale = max(float(np.max(np.abs(exact))), 1e-30)
    return {
        "h": h,
        "max_abs_diff": float(np.max(np.abs(fd - exact))),
        "rel_diff": float(np.max(np.abs(fd - exact)) / scale),
        "fd_scale": scale,
    }
