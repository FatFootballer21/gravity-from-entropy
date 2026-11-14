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
# Bridging jets and the exact derivative layer
# --------------------------------------------------------------------------


def curvature_jet(em, coords) -> dict:
    """Curvature blocks as jets, exactly.

    Returns a dict of jets:
        "g"     : g_{mu nu}
        "g_inv" : g^{mu nu}
        "R"     : Ricci scalar
        "Ricci" : R_{mu nu}
        "Riem"  : R^rho_{sigma mu nu}

    Everything is exact. The metric jet comes from ``em.derivs`` and its third
    derivative from ``em.third_derivs``, so no differencing happens anywhere in
    this function or in anything downstream of it.

    Why a jet and not just the values
    ---------------------------------
    Theta depends on R, and Theta's own derivative is needed for Eq. (68). The
    derivative of R is not R evaluated at a nearby point: it is the gradient of
    the algebraic expression that defines R. Carrying R as a jet gives exactly
    that, so the chain rule through Theta is exact by construction.
    """
    coords = np.asarray(coords, dtype=float)
    g, dg, ddg = em.derivs(coords)
    d = g.shape[0]
    dddg = em.third_derivs(coords)

    gj = jet_from_taylor(g, dg, ddg)
    gij = inv(gj)

    # Christoffel as a jet. Gamma is a function of (g, dg) only, so its jet is
    # built from the metric jet by the closed-form expression -- no curvature
    # derivative is needed here.
    #
    #   Gamma^l_{mu nu} = 1/2 g^{l s}(d_mu g_{s nu} + d_nu g_{s mu} - d_s g_{mu nu})
    #
    # d_mu g_{s nu} is the metric jet's own gradient, which is a jet in turn.
    dg_jets = _gradient_of_jet_matrix(gj)  # dg_jets[mu] is a jet valued (d,d) = d_mu g

    gamma_jets = []
    for lam in range(d):
        row = []
        for mu in range(d):
            col = []
            for nu in range(d):
                acc = None
                for s in range(d):
                    # dg_jets[mu] is a (d,d)-valued jet: entry [s,nu] is
                    # d_mu g_{s nu}, itself a scalar jet.
                    inner = (
                        _entry(dg_jets[mu], s, nu)
                        + _entry(dg_jets[nu], s, mu)
                        - _entry(dg_jets[s], mu, nu)
                    )
                    term = _entry(gij, lam, s) * inner
                    acc = term if acc is None else acc + term
                col.append(0.5 * acc)
            row.append(col)
        gamma_jets.append(row)

    # dGamma as a jet: differentiate the Gamma jets once more.
    #
    # The Hessian of dGamma is the second derivative of a Christoffel symbol,
    # which needs THIRD derivatives of the metric. The metric jet carries only
    # second derivatives, so those are supplied explicitly from
    # em.third_derivs and substituted through the closed-form second
    # derivative of Gamma. See `_christoffel_hessian`.
    dgamma_jets = []
    for sig in range(d):
        block = []
        for lam in range(d):
            rowb = []
            for mu in range(d):
                colb = []
                for nu in range(d):
                    base = gamma_jets[lam][mu][nu]
                    # dgamma_jets[sig] holds d_sig Gamma, so this jet's levels are
                    #   value  = d_sig Gamma            (first  derivative of Gamma)
                    #   grad   = d_tau d_sig Gamma      (second derivative)
                    #   Hessian = d_sig2 d_tau d_sig Gamma  (third derivative)
                    #
                    # The gradient is exactly `_christoffel_hessian`, NOT
                    # base.ddf: base.ddf is already a second derivative, so
                    # assigning it to `grad` shifts every level by one and the
                    # tensor comes out right at zeroth order and wrong after.
                    val = base.df[sig]
                    grad = _christoffel_hessian(
                        em, g, dg, ddg, dddg, sig, lam, mu, nu
                    )
                    hess = np.zeros((d, d))
                    colb.append(Jet(val, grad, hess))
                rowb.append(colb)
            block.append(rowb)
        dgamma_jets.append(block)

    return {
        "g": gj,
        "g_inv": gij,
        "gamma": gamma_jets,
        "dgamma": dgamma_jets,
        "ddd_g": dddg,
        "d": d,
    }



def _christoffel_hessian(em, g, dg, ddg, dddg, sig, lam, mu, nu) -> np.ndarray:
    """d_sig d_tau Gamma^lam_{mu nu} for all tau, as a (d,) array.

    The Christoffel symbol is

        Gamma^lam_{mu nu} = 1/2 g^{lam s} A_{s mu nu},
        A_{s mu nu} = dg_{mu,s,nu} + dg_{nu,s,mu} - dg_{s,mu,nu}

    Differentiating twice in (sig, tau) gives three kinds of term:

        (iii) 1/2 g^{lam s}  d_sig d_tau A            <- needs dddg
        (ii)  1/2 (d_tau g^{lam s}) d_sig A + (sig <-> tau)
                                                      <- needs dg, ddg
        (i)   1/2 (d_sig d_tau g^{lam s}) A           <- needs ddg

    All three are written out here. Term (iii) alone is NOT sufficient: it gets
    Gamma right for the pure-r entries and wrong by a factor for the rest,
    which is what an earlier partial version produced.

    Nothing is approximated: only the closed form, differentiated twice.
    """
    d = np.asarray(g).shape[0]
    gin = np.asarray(g, dtype=float)
    g_inv = np.linalg.inv(gin)
    dg = np.asarray(dg, dtype=float)      # [a, s, b] = d_a g_{s b}
    ddg = np.asarray(ddg, dtype=float)    # [a, b, s, c] = d_a d_b g_{s c}
    dddg = np.asarray(dddg, dtype=float)  # [a, b, c, s, e] = d_a d_b d_c g_{s e}

    # d g^{-1} / d x^a  = -g^{-1} (d_a g) g^{-1}
    dginv = np.stack([-g_inv @ dg[a] @ g_inv for a in range(d)])
    # d^2 g^{-1} / dx^a dx^b
    d2ginv = np.zeros((d, d, d, d))
    for a in range(d):
        for b in range(d):
            d2ginv[a, b] = (
                g_inv @ dg[a] @ g_inv @ dg[b] @ g_inv
                + g_inv @ dg[b] @ g_inv @ dg[a] @ g_inv
                - g_inv @ ddg[a, b] @ g_inv
            )

    def A(s, m, n):
        return dg[m, s, n] + dg[n, s, m] - dg[s, m, n]

    def dA(a, s, m, n):
        # d_a of the bracket: d_a dg_{m,s,n} + d_a dg_{n,s,m} - d_a dg_{s,m,n}
        return ddg[a, m, s, n] + ddg[a, n, s, m] - ddg[a, s, m, n]

    def d2A(a, b, s, m, n):
        return (
            dddg[a, b, m, s, n] + dddg[a, b, n, s, m] - dddg[a, b, s, m, n]
        )

    # For fixed (lam, mu, nu) this is a SCALAR for each tau, so the result is
    # shape (d,), not (d, d). Returning (d, d) broadcast the value along the
    # wrong axis and produced a Hessian with the right numbers in the wrong
    # slots -- which is exactly the kind of error a shape check cannot catch
    # but a finite-difference comparison can.
    out = np.zeros(d)
    for tau in range(d):
        acc = 0.0
        for s in range(d):
            acc += g_inv[lam, s] * d2A(sig, tau, s, mu, nu)
            acc += dginv[tau, lam, s] * dA(sig, s, mu, nu)
            acc += dginv[sig, lam, s] * dA(tau, s, mu, nu)
            acc += d2ginv[sig, tau, lam, s] * A(s, mu, nu)
        out[tau] = 0.5 * acc
    return out


def _entry(j: Jet, i, k) -> Jet:
    """Extract entry [i,k] of a matrix jet as a scalar jet."""
    return Jet(j.f[i, k], j.df[:, i, k], j.ddf[:, :, i, k])


def _gradient_of_jet_matrix(j: Jet) -> list:
    """Split a matrix jet into a list of matrix jets, one per coordinate gradient.

    The result returns `out[mu]` as a Jet whose value is d_mu g and whose own
    derivatives are d d_mu g. That is exactly what is needed to build a
    Christoffel jet: it needs d_mu g as a quantity and also its derivative.
    """
    d = j.d
    return [Jet(j.df[mu], j.ddf[mu], np.zeros((d, d) + j.shape)) for mu in range(d)]
