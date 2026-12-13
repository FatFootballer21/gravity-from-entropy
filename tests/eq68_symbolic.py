"""Independent symbolic reference for the eight terms of Eq. (68).

Every known answer in this repo before this file was BLIND to something:

* flat space -- exercises no connection at all, and ``D = 0`` there for the
  trivial reason;
* ``T = g_(2) => nabla nabla T = 0`` -- blind BY CONSTRUCTION, because every
  contraction of a covariantly constant tensor vanishes whether or not the index
  structure is right (this is why it passed while ``term5``/``term6`` were
  missing a metric factor);
* the physical ``Theta`` on de Sitter -- ``D = 0``, but again because ``Theta`` is
  covariantly constant, so nothing is tested about a VARYING field.

So this module builds the missing case: a CURVED background (de Sitter,
``R = 12H^2``, nonvanishing connection that varies from point to point) with an
ARBITRARY non-constant field. All eight terms are then derived independently in
sympy, straight from the formulas as printed, and compared against the library.

The reference is exact, not finite-difference: the perturbation is an explicit
symbolic function and the library's jets carry exact derivatives.

VALIDATION OF THIS REFERENCE ITSELF
-----------------------------------
``covariant_derivative_commutators_match_riemann`` checks ``dcov`` against the
Riemann commutator for a vector, a covector and a mixed tensor. It exists because
the first version of ``dcov`` used ``Gamma^lam_{a slot}`` for UPPER slots, where
the connection's first index must be the slot's own value, ``Gamma^slot_{a
lam}``. Lower slots were correct, so the scalar, the covector and the fully
covariant 4-tensor all passed while the mixed tensor failed by 0.43. That looked
like a library bug and was not one. Audit the arbiter before believing the
disagreement.
"""

from __future__ import annotations

import functools

import numpy as np
import sympy as sp

D = 4
t, x, y, z = sp.symbols("t x y z", real=True)
COORDS = (t, x, y, z)
A0, HH = sp.symbols("a0 H", positive=True)


# ---------------------------------------------------------------------------
# Symbolic de Sitter geometry
# ---------------------------------------------------------------------------


def _zeros(*shape):
    """A zero NDimArray of any rank (sympy's ``sp.zeros`` refuses more than 2)."""
    return sp.MutableDenseNDimArray([sp.Integer(0)] * int(np.prod(shape)), shape)


def ds_metric():
    a = A0 * sp.exp(HH * t)
    return sp.diag(-1, a**2, a**2, a**2)


def christoffel(g):
    gi = g.inv()
    gam = [[[sp.Integer(0)] * D for _ in range(D)] for _ in range(D)]
    for lam in range(D):
        for mu in range(D):
            for nu in range(D):
                acc = 0
                for s in range(D):
                    acc += gi[lam, s] * (
                        sp.diff(g[s, mu], COORDS[nu])
                        + sp.diff(g[s, nu], COORDS[mu])
                        - sp.diff(g[mu, nu], COORDS[s])
                    )
                gam[lam][mu][nu] = sp.expand(acc / 2)
    return gam


def dcov(arr, sig, gam, direction):
    """Covariant derivative along `direction` of a tensor with slot signature `sig`.

    `sig[i] = +1` means slot i is UPPER, `-1` means LOWER. `arr` is a nested list
    of sympy expressions with one axis per slot.
    """
    if len(sig) == 0:
        return sp.expand(sp.diff(arr, COORDS[direction]))
    out = _zeros(*((D,) * len(sig)))
    for idx in np.ndindex(*((D,) * len(sig))):
        acc = sp.diff(arr[idx], COORDS[direction])
        for slot in range(len(sig)):
            for lam in range(D):
                new = list(idx)
                new[slot] = lam
                if sig[slot] > 0:
                    # UPPER slot: the connection's FIRST index is the slot's own
                    # value and lam replaces the slot:  +Gamma^slot_{a lambda}.
                    acc += gam[idx[slot]][direction][lam] * arr[tuple(new)]
                else:
                    # LOWER slot: lam is the connection's first index and the
                    # slot's own value is the third:  -Gamma^lambda_{a slot}.
                    acc -= gam[lam][direction][idx[slot]] * arr[tuple(new)]
        out[idx] = sp.expand(acc)
    return out


def second_cov(arr, sig, gam, a, b, first_by_dir=None):
    """True second covariant derivative `nabla_a nabla_b T` (b acts first).

    Because `nabla_b T` carries the extra lower derivative index `b`, taking
    `nabla_a (nabla_b T)` ALWAYS requires the connection term
    `-Gamma^lam_{a b} (nabla_lam T)` -- for tensors of EVERY rank, not just
    scalars. Dropping it for non-scalars cancels out in the commutator
    `[nabla_a, nabla_b]` (since `Gamma^lam_{ab} = Gamma^lam_{ba}`) and vanishes
    on flat space or covariantly constant fields, masking the bug.
    """
    if not sig:
        # scalar: nabla_a nabla_b T = d_a d_b T - Gamma^lam_{ab} d_lam T
        acc = sp.diff(arr, COORDS[a], COORDS[b])
        for lam in range(D):
            acc -= gam[lam][a][b] * sp.diff(arr, COORDS[lam])
        return sp.expand(acc)
    if first_by_dir is None:
        first_by_dir = {lam: dcov(arr, sig, gam, lam) for lam in range(D)}
    res = dcov(first_by_dir[b], sig, gam, a)
    out = _zeros(*((D,) * len(sig)))
    for idx in np.ndindex(*((D,) * len(sig))):
        acc = res[idx]
        for lam in range(D):
            g_lab = gam[lam][a][b]
            if g_lab != 0:
                acc -= g_lab * first_by_dir[lam][idx]
        out[idx] = sp.expand(acc)
    return out


# ---------------------------------------------------------------------------
# The eight terms of Eq. (68), from the paper's own formulas
# ---------------------------------------------------------------------------


def eq68_terms(T0, T1, T2, g, gam, gi, sig1=(1, -1)):
    """Return the eight second-derivative objects, keyed as the library does.

    T0 is a scalar; T1 is (1,1) with slot 1 UPPER; T2 is fully covariant (0,4).

    PERFORMANCE: the second covariant derivatives are computed ONCE each and
    then reused. The first version of this function called `second_cov` inside
    the innermost loops, so the 4-tensor case recomputed a 256-component,
    4-slot, 4-index symbolic derivative 4096 times per term instead of 16 --
    together with `sp.simplify` per component, that is millions of expensive
    operations and it never finished. Both mistakes are gone: `expand` (not
    `simplify`) and one pass per (a, b).
    """
    terms = {}
    SIG1 = sig1
    SIG2 = (-1, -1, -1, -1)

    h = _zeros(D, D)
    for mu in range(D):
        for nu in range(D):
            h[mu, nu] = second_cov(T0, (), gam, mu, nu)
    terms["hess_G0"] = h

    box0 = sp.Integer(0)
    for mu in range(D):
        for nu in range(D):
            box0 += gi[mu, nu] * h[mu, nu]
    terms["box_G0"] = sp.expand(box0)

    first1 = {b: dcov(T1, SIG1, gam, b) for b in range(D)}
    c2_1 = {}
    for a in range(D):
        for b in range(D):
            c2_1[a, b] = second_cov(T1, SIG1, gam, a, b, first_by_dir=first1)

    div2_raw = _zeros(D, D)
    for nu in range(D):
        for mu in range(D):
            div2_raw[nu, mu] = sp.expand(sum(c2_1[a, nu][a, mu] for a in range(D)))
    div2 = _zeros(D, D)
    for nu in range(D):
        for mu in range(D):
            div2[nu, mu] = sp.expand(sp.Rational(1, 2) * (div2_raw[nu, mu] + div2_raw[mu, nu]))
    terms["div2_G1"] = div2

    box1 = _zeros(D, D)
    for mu in range(D):
        for nu in range(D):
            acc = sp.Integer(0)
            for rho in range(D):
                for sig in range(D):
                    for tau in range(D):
                        acc += gi[rho, sig] * g[mu, tau] * c2_1[sig, rho][tau, nu]
            box1[mu, nu] = sp.expand(acc)
    terms["box_G1"] = box1

    divdiv = sp.Integer(0)
    for a in range(D):
        for b in range(D):
            for eta in range(D):
                divdiv += gi[eta, b] * c2_1[a, b][a, eta]
    terms["divdiv_G1"] = sp.expand(divdiv)

    first2 = {b: dcov(T2, SIG2, gam, b) for b in range(D)}
    c2_2 = {}
    for a in range(D):
        for b in range(D):
            c2_2[a, b] = second_cov(T2, SIG2, gam, a, b, first_by_dir=first2)

    t5 = _zeros(D, D)
    t6 = _zeros(D, D)
    com = _zeros(D, D)
    for mu in range(D):
        for nu in range(D):
            a5 = sp.Integer(0)
            a6 = sp.Integer(0)
            ac = sp.Integer(0)
            for e in range(D):
                for r in range(D):
                    for a in range(D):
                        for b in range(D):
                            w = gi[e, a] * gi[r, b]
                            a5 += w * c2_2[a, b][mu, r, nu, e]
                            a6 += w * c2_2[a, b][e, mu, r, nu]
                            ac += 0.5 * w * (
                                c2_2[a, b][r, e, mu, nu] - c2_2[b, a][r, e, mu, nu]
                            )
            t5[mu, nu] = sp.expand(a5)
            t6[mu, nu] = sp.expand(a6)
            com[mu, nu] = sp.expand(ac)
    terms["term5"] = t5
    terms["term6"] = t6
    terms["commutator_G2"] = com

    return terms


# ---------------------------------------------------------------------------
# Perturbations: sparse, non-constant, and generic enough to break symmetries
# ---------------------------------------------------------------------------


def perturbations():
    c = sp.symbols("c0:12", real=True)

    T0 = c[0] * t**2 + c[1] * x * y + c[2] * z
    T1 = _zeros(D, D)
    T1[0, 1] = c[3] * t * x
    T1[1, 2] = c[4] * y**2
    T1[2, 0] = c[5] * z + c[6] * t

    T2 = _zeros(D, D, D, D)
    T2[0, 0, 0, 0] = c[7] * t**2
    T2[0, 1, 2, 3] = c[8] * x * y
    T2[1, 1, 1, 1] = c[9] * z**2
    T2[2, 0, 1, 3] = c[10] * t * z
    T2[3, 2, 0, 1] = c[11] * x

    return T0, T1, T2, c

def jet_of(expr, at):
    """Exact order-2 Taylor jet of a symbolic expression at a point."""
    from gfe.jet import Jet

    val = float(sp.expand(expr.subs(at)))
    df = np.array(
        [float(sp.expand(sp.diff(expr, COORDS[a]).subs(at))) for a in range(D)]
    )
    ddf = np.zeros((D, D))
    for a in range(D):
        for b in range(D):
            ddf[a, b] = float(
                sp.expand(sp.diff(expr, COORDS[a], COORDS[b]).subs(at))
            )
    return Jet(val, df, ddf)


# ---------------------------------------------------------------------------
# Cached entry points
# ---------------------------------------------------------------------------

BETA = 1e-2
HVAL = 0.6
POINT = np.array([0.4, 0.3, -0.2, 0.5])

TERM_NAMES = (
    "hess_G0", "box_G0", "div2_G1", "box_G1", "divdiv_G1",
    "term5", "term6", "commutator_G2",
)


def _csub():
    cs = sp.symbols("c0:12", real=True)
    return {c: float(0.13 + 0.07 * i) for i, c in enumerate(cs)}


def geometry():
    g = ds_metric().subs({A0: 1, HH: HVAL})
    return g, christoffel(g), g.inv()


def _perturbations_numeric():
    T0, T1, T2, _ = perturbations()
    csub = _csub()
    T0 = sp.expand(T0.subs(csub))
    T1 = sp.MutableDenseNDimArray(
        [sp.expand(T1[i].subs(csub)) for i in np.ndindex(D, D)], (D, D)
    )
    T2 = sp.MutableDenseNDimArray(
        [sp.expand(T2[i].subs(csub)) for i in np.ndindex(D, D, D, D)],
        (D, D, D, D),
    )
    return T0, T1, T2


def _numeric(v, at):
    """Scalar-safe evaluation: an expression gives a float, an array keeps rank."""
    if isinstance(v, sp.Basic):
        return float(sp.expand(v.subs(at)))
    return np.array(
        [float(sp.expand(v[idx].subs(at))) for idx in np.ndindex(v.shape)]
    ).reshape(v.shape)


@functools.lru_cache(maxsize=1)
def reference_terms():
    """The eight terms of Eq. (68) by symbolic differentiation, at POINT."""
    g, gam, gi = geometry()
    T0, T1, T2 = _perturbations_numeric()
    terms = eq68_terms(T0, T1, T2, g, gam, gi)
    at = {s: float(v) for s, v in zip(COORDS, POINT)}
    return {k: _numeric(v, at) for k, v in terms.items()}


@functools.lru_cache(maxsize=1)
def library_terms():
    """The same eight terms from the library, fed the same field as exact jets."""
    from gfe.derivatives import desitter_exact
    from gfe.jet import _jet_from_object_array, _jet_matrix
    from gfe.variations import second_derivs_from_theta_jets

    g, _gam, _gi = geometry()
    T0, T1, T2 = _perturbations_numeric()
    at = {s: float(v) for s, v in zip(COORDS, POINT)}

    # The background Theta is covariantly constant on de Sitter, so D(bg) = 0 and
    # the library must reproduce the reference, which differentiates the
    # perturbation alone.
    c0 = 1.0 - 12.0 * BETA * HVAL**2
    c1 = 1.0 - 3.0 * BETA * HVAL**2
    c2 = 1.0 - 2.0 * BETA * HVAL**2

    Th0 = jet_of(c0 + T0, at)

    m = np.zeros((D, D), dtype=object)
    for i in range(D):
        for j in range(D):
            m[i, j] = sp.Integer(c1) if i == j else sp.Integer(0)
    for idx in np.ndindex(D, D):
        m[idx] = m[idx] + T1[idx]
    Th1 = _jet_from_object_array(
        np.array(
            [[jet_of(m[i, j], at) for j in range(D)] for i in range(D)], dtype=object
        )
    )

    g2 = np.zeros((D, D, D, D), dtype=object)
    for i in range(D):
        for j in range(D):
            for k in range(D):
                for l in range(D):
                    g2[i, j, k, l] = sp.Rational(1, 2) * (
                        g[i, k] * g[j, l] - g[i, l] * g[j, k]
                    )
    for idx in np.ndindex(D, D, D, D):
        g2[idx] = c2 * g2[idx] + T2[idx]
    Th2 = _jet_from_object_array(
        np.array(
            [
                [
                    [[jet_of(g2[i, j, k, l], at) for l in range(D)] for k in range(D)]
                    for j in range(D)
                ]
                for i in range(D)
            ],
            dtype=object,
        )
    )

    theta = {0: Th0, 1: Th1, "2_cov": Th2, 2: _jet_matrix(np.zeros((D, D)), D)}
    sd = second_derivs_from_theta_jets(desitter_exact(H=HVAL, a0=1.0), POINT, theta)
    return {k: np.asarray(sd[k], dtype=float) for k in TERM_NAMES}


def covariant_derivative_commutators_match_riemann():
    """Validate `dcov` against [nabla_a, nabla_b]T = Riemann terms.

    Vector, covector AND mixed tensor, so an error confined to the treatment of
    upper slots -- which is the bug this reference actually had -- cannot hide.
    """
    g, gam, _gi = geometry()
    T0, T1, T2, _ = perturbations()
    at = {s: float(v) for s, v in zip(COORDS, POINT)}
    at.update(_csub())
    at[sp.Symbol("a1")] = 0.9

    Rm = np.zeros((D, D, D, D), dtype=object)
    for mu in range(D):
        for nu in range(D):
            for rho in range(D):
                for sig in range(D):
                    acc = sp.diff(gam[mu][nu][sig], COORDS[rho]) - sp.diff(
                        gam[mu][nu][rho], COORDS[sig]
                    )
                    for lam in range(D):
                        acc += (
                            gam[mu][rho][lam] * gam[lam][nu][sig]
                            - gam[mu][sig][lam] * gam[lam][nu][rho]
                        )
                    Rm[mu, nu, rho, sig] = sp.expand(acc)
    RmN = np.array(
        [
            [
                [[float(sp.expand(Rm[m, n, r, s].subs(at))) for s in range(D)]
                 for r in range(D)]
                for n in range(D)
            ]
            for m in range(D)
        ]
    )

    V = _zeros(D)
    V[0] = sp.Symbol("a1") * t * x + 1
    V[1] = y**2
    V[2] = z + 2 * t
    V[3] = t * z
    W = np.array([V[i] for i in range(D)], dtype=object)

    out = {}
    for sig, arr in (((1,), V), ((-1,), W), ((1, -1), T1)):
        first = {b: dcov(arr, sig, gam, b) for b in range(D)}
        c2 = {(a, b): dcov(first[b], sig, gam, a) for a in range(D) for b in range(D)}
        vals = _numeric(arr, at)
        worst = 0.0
        for a in range(D):
            for b in range(D):
                lhs = _numeric(c2[a, b], at) - _numeric(c2[b, a], at)
                if sig == (1,):
                    want = np.array(
                        [sum(RmN[m, c, a, b] * vals[c] for c in range(D))
                         for m in range(D)]
                    )
                elif sig == (-1,):
                    want = np.array(
                        [-sum(RmN[c, n, a, b] * vals[c] for c in range(D))
                         for n in range(D)]
                    )
                else:
                    want = np.array(
                        [
                            [
                                sum(RmN[m, c, a, b] * vals[c, n] for c in range(D))
                                - sum(RmN[c, n, a, b] * vals[m, c] for c in range(D))
                                for n in range(D)
                            ]
                            for m in range(D)
                        ]
                    )
                worst = max(worst, float(np.max(np.abs(lhs - want))))
        out[sig] = worst
    return out
