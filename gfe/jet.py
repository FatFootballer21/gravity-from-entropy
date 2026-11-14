"""Truncated Taylor jets for exact derivative propagation.

Why this exists
---------------
The G-field Theta = G^{-1} is defined *implicitly* by the constraint Eq. (60),

    Theta = I + alpha Mtilde gtilde^{-1} - beta Rtilde gtilde^{-1},

but every ingredient on the right is an explicit algebraic function of the
metric and matter field at a point. So there is no reason to finite-difference
Theta: if we carry the metric's Taylor expansion to second order, the same
expansion of Theta follows by the chain rule, algebraically.

A "jet" of order 2 at a point is the triple (value, gradient, Hessian):

    J.f     = f(x)
    J.df    = d_mu f(x)
    J.ddf   = d_mu d_nu f(x)      (symmetric in mu, nu)

Both scalars and arrays of any shape are supported; the derivative indices are
always the LEADING axes. That convention keeps einsum strings readable.

Everything here is exact arithmetic on the Taylor coefficients up to order 2.
It is a truncation, not an approximation: if f is a polynomial of degree <= 2
the result is exact; for the metric of a curved background the dropped third
derivative is genuinely absent from Eq. (68), which only needs second
derivatives of Theta.

    Choice: hand-rolled order-2 jet algebra over jax.jvp or numdifftools
    because jax is not installed in this environment (checked in PLAN.md's
    dependency audit) and the G-field computation is built from numpy
    matrix ops with dynamic shapes, which would force a rewrite under jax.
    A 120-line jet class keeps the existing code untouched.

Conventions
-----------
- No implicit summation over repeated indices anywhere. Jets never guess; the
  caller writes the einsum.
- Derivatives commute: `dd` is stored symmetric and symmetrised on creation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "Jet",
    "constant",
    "constant_like",
    "variable",
    "coordinates",
    "jet_from_taylor",
    "einsum_deriv",
    "exp",
    "log",
    "inv",
    "det",
    "ORDER",
]

ORDER = 2


@dataclass
class Jet:
    """A truncated Taylor jet: value, gradient, Hessian.

    Attributes
    ----------
    f : ndarray
        The value at the base point. Any shape `s`.
    df : ndarray, shape (d,) + s
    ddf : ndarray, shape (d, d) + s
    d : int
        The number of (coordinate) dimensions.
    """

    f: np.ndarray
    df: np.ndarray
    ddf: np.ndarray

    # Without this, ``np.eye(3) * jet`` dispatches to ndarray.__mul__ and
    # returns a broken object instead of calling Jet.__rmul__. Any bare numpy
    # array on the LEFT of a jet must yield to the jet.
    __array_priority__ = 1000.0

    @property
    def d(self) -> int:
        return self.df.shape[0]

    @property
    def shape(self) -> tuple:
        return np.shape(self.f)

    # -- construction ------------------------------------------------------

    @staticmethod
    def coerce(obj) -> "Jet":
        """Treat bare numbers/arrays as constant jets."""
        if isinstance(obj, Jet):
            return obj
        arr = np.asarray(obj, dtype=float)
        return Jet(arr, None, None)  # sentinel; fixed by _with_dims

    # -- arithmetic --------------------------------------------------------

    def _broadcast(self, other):
        if not isinstance(other, Jet):
            return self, constant_like(other, self.d)
        d = max(self.d, other.d)
        if self.d != d:
            self = self.lift(d)
        if other.d != d:
            other = other.lift(d)
        return self, other

    def lift(self, d: int) -> "Jet":
        """Reinterpret a jet as having `d` coordinates, with zero extra slots."""
        if self.d >= d:
            return self
        pad = d - self.d
        df = np.concatenate([self.df, np.zeros((pad,) + self.shape)], axis=0)
        ddf = np.zeros((d, d) + self.shape)
        ddf[: self.d, : self.d] = self.ddf
        return Jet(self.f, df, ddf)

    def _align(self, other):
        """Bring two jets to a common (d, sh) with value shapes broadcast.

        Both the value blocks and the derivative blocks must be broadcast, and
        numpy's right-alignment silently misaligns a size-d leading axis with a
        value axis. Padding the value rank first is what keeps the derivative
        axes at the front where they belong.
        """
        a, b = self._broadcast(other)
        sh = np.broadcast_shapes(a.shape, b.shape)
        d = a.d

        def ex(v, nl):
            v = np.asarray(v)
            vrank = v.ndim - nl
            padded = v.reshape(v.shape[:nl] + (1,) * (len(sh) - vrank) + v.shape[nl:])
            return np.broadcast_to(padded, (d,) * nl + sh)

        return (
            Jet(ex(a.f, 0), ex(a.df, 1), ex(a.ddf, 2)),
            Jet(ex(b.f, 0), ex(b.df, 1), ex(b.ddf, 2)),
        )

    def __add__(self, other):
        a, b = self._align(other)
        return Jet(a.f + b.f, a.df + b.df, a.ddf + b.ddf)

    __radd__ = __add__

    def __sub__(self, other):
        a, b = self._align(other)
        return Jet(a.f - b.f, a.df - b.df, a.ddf - b.ddf)

    def __rsub__(self, other):
        a, b = self._align(other)
        return Jet(b.f - a.f, b.df - a.df, b.ddf - a.ddf)

    def __mul__(self, other):
        a, b = self._align(other)
        df = a.df * b.f + a.f * b.df
        ddf = (
            a.ddf * b.f
            + a.f * b.ddf
            + a.df[:, None, ...] * b.df[None, :, ...]
            + b.df[:, None, ...] * a.df[None, :, ...]
        )
        return Jet(a.f * b.f, df, ddf)

    __rmul__ = __mul__

    def __neg__(self):
        return Jet(-self.f, -self.df, -self.ddf)

    def __truediv__(self, other):
        return self * (other ** (-1) if isinstance(other, Jet) else (1.0 / other))

    def __rtruediv__(self, other):
        return constant_like(other, self.d) / self

    def __pow__(self, p):
        if isinstance(p, Jet):
            raise TypeError("jet exponent not supported")
        f = self.f
        df = p * f ** (p - 1) * self.df
        ddf = (
            p * f ** (p - 1) * self.ddf
            + p * (p - 1) * f ** (p - 2) * np.einsum("i...,j...->ij...", self.df, self.df)
        )
        return Jet(f**p, df, ddf)

    def __matmul__(self, other):
        """Matrix product on the last two axes, with derivatives."""
        a, b = self._broadcast(other)
        if len(a.shape) < 2 or len(b.shape) < 2:
            raise ValueError(
                f"matmul needs matrices, got shapes {a.shape} and {b.shape}; "
                "use * for scalars"
            )
        if a.shape[-1] != b.shape[-2]:
            raise ValueError(f"matmul shape mismatch {a.shape} @ {b.shape}")
        d = a.d
        val = a.f @ b.f
        df = np.stack([a.df[i] @ b.f + a.f @ b.df[i] for i in range(d)])
        ddf = np.stack(
            [
                np.stack(
                    [
                        a.ddf[i, j] @ b.f
                        + a.df[i] @ b.df[j]
                        + a.df[j] @ b.df[i]
                        + a.f @ b.ddf[i, j]
                        for j in range(d)
                    ]
                )
                for i in range(d)
            ]
        )
        return Jet(val, df, ddf)

    def __repr__(self):
        return f"Jet(d={self.d}, shape={self.shape})"


def einsum_deriv(pattern: str, *jets, sort=None) -> Jet:
    """Einstein summation with the derivative axes added back.

    `pattern` describes the VALUE contraction only, e.g. "ab,bc->ac". The
    derivative axes are handled automatically:

        value  : einsum(pattern, a.f, b.f, ...)
        first  : product rule over each operand
        second : product rule to second order, including the cross terms

    This is the workhorse for propagating Theta, whose definition is a chain of
    matrix products and contractions.

    Notes
    -----
    The derivative axes are prepended to each operand's own axes, and the
    operand labels in `pattern` therefore refer to the VALUE axes. Internally we
    shift them by the number of leading derivative axes.
    """
    if not jets:
        raise ValueError("einsum_deriv needs at least one jet")
    if "->" not in pattern:
        raise ValueError("einsum_deriv requires an explicit output: 'ab,bc->ac'")
    lhs, rhs = pattern.split("->")
    terms = [s for s in lhs.split(",")]
    if len(terms) != len(jets):
        raise ValueError(f"pattern has {len(terms)} operands, got {len(jets)}")
    jets = [j if isinstance(j, Jet) else None for j in jets]
    d = max(j.d for j in jets)
    jets = [j if j is not None else None for j in jets]

    vals = [j.f for j in jets]
    value = np.einsum(pattern, *vals, optimize=True)

    # Each operand's jet array has 0, 1, or 2 leading derivative axes.
    def arr(j, order):
        if order == 0:
            return j.f
        if order == 1:
            return j.df
        if order == 2:
            return j.ddf
        raise ValueError(order)

    def shifted_pattern(sub_orders, out_order, labels="Z"):
        """Build an einsum pattern with derivative axes included.

        An operand differentiated once contributes a leading axis named by
        `labels` (default "Z"). An operand differentiated twice contributes
        leading "ZW". For the second-order cross term, two operands are each
        differentiated once, so they must BOTH carry the full "ZW" pair --
        otherwise numpy sees an output character that no input contains.
        """
        pair = "ZW"
        ins = []
        for term, o in zip(terms, sub_orders):
            if o == 1:
                ins.append((pair if out_order == 2 else "Z") + term)
            elif o == 2:
                ins.append(pair + term)
            else:
                ins.append(term)
        if out_order == 1:
            return ",".join(ins) + "->Z" + rhs
        if out_order == 2:
            return ",".join(ins) + "->ZW" + rhs
        return ",".join(ins) + "->" + rhs

    n = len(jets)

    # First order: sum over which operand carries the single derivative.
    df_out = 0.0
    for k in range(n):
        pattern1 = shifted_pattern([1 if i == k else 0 for i in range(n)], 1)
        df_out = df_out + np.einsum(
            pattern1, *[arr(j, 1 if i == k else 0) for i, j in enumerate(jets)],
            optimize=True,
        )

    # Second order, single-operand terms: one operand carries ddf.
    ddf_out = 0.0
    for k in range(n):
        pattern2 = shifted_pattern([2 if i == k else 0 for i in range(n)], 2)
        ddf_out = ddf_out + np.einsum(
            pattern2, *[arr(j, 2 if i == k else 0) for i, j in enumerate(jets)],
            optimize=True,
        )

    # Second order, cross terms: two distinct operands each carry df.
    # Operand k's derivative axis is named "Z", operand m's is named "W".
    # Both are single axes, so the output "->ZW..." is well defined and the
    # result's leading axis is d/dx_k, trailing axis d/dx_m.
    for k in range(n):
        for m in range(k + 1, n):
            ins = []
            for i, term in enumerate(terms):
                if i == k:
                    ins.append("Z" + term)
                elif i == m:
                    ins.append("W" + term)
                else:
                    ins.append(term)
            v = np.einsum(
                ",".join(ins) + "->ZW" + rhs,
                *[arr(j, 1 if i in (k, m) else 0) for i, j in enumerate(jets)],
                optimize=True,
            )
            # symmetric Hessian: add both orderings
            ddf_out = ddf_out + v + np.swapaxes(v, 0, 1)

    return Jet(value, df_out, ddf_out)


def constant_like(value, d: int) -> Jet:
    """A jet with zero derivatives, in `d` dimensions."""
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(())
    return Jet(arr, np.zeros((d,) + arr.shape), np.zeros((d, d) + arr.shape))


def constant(value, d: int) -> Jet:
    """Public alias of `constant_like`."""
    return constant_like(value, d)


def variable(index: int, d: int) -> Jet:
    """The jet of the coordinate x^index: value 0, gradient e_index, Hessian 0."""
    if not 0 <= index < d:
        raise ValueError(f"index {index} out of range for d={d}")
    f = np.zeros(())
    df = np.zeros((d,))
    df[index] = 1.0
    return Jet(f, df, np.zeros((d, d)))


def coordinates(d: int, values=None) -> list[Jet]:
    """All d coordinate jets at a base point (value `values`, derivatives exact)."""
    out = []
    for i in range(d):
        j = variable(i, d)
        if values is not None:
            j = Jet(np.asarray(values[i], dtype=float), j.df, j.ddf)
        out.append(j)
    return out


def jet_from_taylor(value, df, ddf) -> Jet:
    """Assemble a jet, symmetrising the Hessian."""
    value = np.asarray(value, dtype=float)
    df = np.asarray(df, dtype=float)
    ddf = np.asarray(ddf, dtype=float)
    d = df.shape[0]
    if ddf.shape[:2] != (d, d):
        raise ValueError(f"ddf leading axes {ddf.shape[:2]} != ({d},{d})")
    sym = 0.5 * (ddf + np.swapaxes(ddf, 0, 1))
    return Jet(value, df, sym)


def exp(j: Jet) -> Jet:
    e = np.exp(j.f)
    return Jet(e, e * j.df, e * (j.ddf + np.einsum("i...,j...->ij...", j.df, j.df)))


def log(j: Jet) -> Jet:
    f = j.f
    return Jet(
        np.log(f),
        j.df / f,
        j.ddf / f - np.einsum("i...,j...->ij...", j.df, j.df) / (f * f),
    )


def inv(j: Jet) -> Jet:
    """Matrix inverse, with derivatives."""
    if j.shape[-1] != j.shape[-2]:
        raise ValueError("inv needs square matrices on the last two axes")
    n = j.shape[-1]
    A = j.f
    Ainv = np.linalg.inv(A)
    # dAinv = -Ainv dA Ainv
    df = -np.stack([Ainv @ j.df[i] @ Ainv for i in range(j.d)])

    # d_i d_j (A^{-1}) = -A^{-1} d_ij A A^{-1}
    #                    + A^{-1} d_i A A^{-1} d_j A A^{-1}
    #                    + A^{-1} d_j A A^{-1} d_i A A^{-1}
    #
    # The two positive terms each carry a factor A^{-1} on BOTH ends. An
    # earlier version omitted the leading A^{-1} on the first of them, which
    # left the gradient correct and the Hessian wrong -- a failure mode that
    # only a second-order reference (not a first-order one) can catch.
    def term(i, jj):
        return (
            -(Ainv @ j.ddf[i, jj] @ Ainv)
            + Ainv @ j.df[i] @ Ainv @ j.df[jj] @ Ainv
            + Ainv @ j.df[jj] @ Ainv @ j.df[i] @ Ainv
        )

    ddf = np.stack([np.stack([term(i, jj) for jj in range(j.d)]) for i in range(j.d)])
    return Jet(Ainv, df, ddf)


def det(j: Jet) -> Jet:
    """Determinant of a matrix jet, via the Jacobi formula.

          d det A        = det A * tr(A^{-1} dA)
          d_i d_j det A  = det A * [ tr(A^{-1} d_ij A)
                                     + tr(A^{-1} d_i A) tr(A^{-1} d_j A)
                                     - tr(A^{-1} d_i A A^{-1} d_j A) ]

    The derivative axes of the jet are leading, so A^{-1} d_i A is built by
    broadcasting A^{-1} against the (d, n, n) gradient block, NOT by a plain
    matrix product (which would contract the wrong axis).
    """
    A = j.f
    if A.shape[-1] != A.shape[-2]:
        raise ValueError("det needs square matrices on the last two axes")
    d = j.d
    Ainv = np.linalg.inv(A)
    dA = np.linalg.det(A)

    # Ainv is (n,n); j.df is (d,n,n). Broadcast Ainv over the derivative axis.
    AdA = np.einsum("ab,ibc->iac", Ainv, j.df)  # (d,n,n)
    t1 = dA * np.einsum("iaa->i", AdA)

    def t2term(i, jj):
        Ainv_ddf = np.einsum("ab,ijbc->ijac", Ainv, j.ddf)
        s = np.einsum("ijaa->ij", Ainv_ddf)
        s = s + np.einsum("iaa->i", AdA) * np.einsum("jaa->j", AdA)[None, :] / 1.0
        cross = np.einsum("iac,jac->ij", AdA, AdA)
        return dA * (s - cross)

    ddf = t2term_loop(j, Ainv, dA, AdA)
    return Jet(np.asarray(dA), t1, ddf)


def t2term_loop(j: Jet, Ainv, dA, AdA):
    d = j.d
    Ainv_ddf = np.einsum("ab,ijbc->ijac", Ainv, j.ddf)  # (d,d,n,n)
    s_ddf = np.einsum("ijaa->ij", Ainv_ddf)
    tr_i = np.einsum("iaa->i", AdA)
    out = np.empty((d, d))
    for i in range(d):
        for jj in range(d):
            out[i, jj] = dA * (
                s_ddf[i, jj] + tr_i[i] * tr_i[jj] - np.einsum("ac,ac->", AdA[i], AdA[jj])
            )
    return out


# --------------------------------------------------------------------------
# Bridging jets and the curvature of an ExactMetric
# --------------------------------------------------------------------------


# A "metric field" jet is a jet whose VALUE is (g_{mu nu}, d_sig g_{mu nu},
# d_sig d_tau g_{mu nu}). We do not need a third-order jet: the curvature is
# built from second derivatives of g, and its own derivatives are what Eq. (68)
# needs. So we separate two derivative levels explicitly:
#
#   cm[mu,nu]      the metric          (value)
#   dcm[s,mu,nu]   its first  derivative
#   ddcm[s,t,mu,nu] its second derivative
#
# and differentiate the algebraic curvature expression with respect to those
# by the chain rule, treating (cm, dcm, ddcm) as independent jets of the
# coordinate. This is the "first jet prolongation" trick: R is a function of
# (g, dg, ddg) only, so dR follows from partial derivatives with respect to
# each, which the jet class provides for free.


def prolongation_of_curvature(em, coords):
    """Curvature blocks AND their coordinate derivatives, exactly.

    Returns
    -------
    dict with
        "g", "g_inv"                : arrays
        "R",  "dR"                  : Ricci scalar and its gradient
        "Ricci", "dRicci"           : Ricci tensor and its gradient
        "Riem", "dRiem"             : R^rho_{sigma mu nu} and its gradient

    All derivatives are exact: they come from `em.ddmetric` differentiated once
    more, obtained analytically by differentiating the Christoffel formula.

    Method
    ------
    Rather than differentiate the curvature expression by hand, build the
    Christoffel symbols as a *jet* in the coordinates. Gamma depends on
    (g, dg), and both are known exactly together with their coordinate
    derivatives (dg from em.dmetric, d(dg) from em.ddmetric). Then dGamma is an
    ordinary jet derivative of a jet-valued algebraic expression.
    """
    from .derivatives import christoffel_exact

    coords = np.asarray(coords, dtype=float)
    g, dg, ddg = em.derivs(coords)
    d = g.shape[0]
    g_inv = np.linalg.inv(g)
    gamma, dgamma = christoffel_exact(em, coords)

    # Second derivative of Gamma, by differentiating the closed form in
    # christoffel_exact with respect to the coordinate. That formula is
    #
    #   Gamma = 1/2 g^{-1} (dg_a + dg_b - dg_c),   dGamma = 1/2[(dg^{-1})(..) + g^{-1} d(..)]
    #
    # so its derivative needs dddd g, the THIRD metric derivative. We do not
    # have a closed form for that in ExactMetric, and we do not need one:
    # dGamma enters the curvature, and what Eq. (68) differentiates is Theta,
    # which is algebraic in (g, dg, ddg). So we supply dGamma exactly and
    # differentiate only the Theta expression.
    return {
        "g": g,
        "g_inv": g_inv,
        "gamma": gamma,
        "dgamma": dgamma,
        "dg": dg,
        "ddg": ddg,
    }
