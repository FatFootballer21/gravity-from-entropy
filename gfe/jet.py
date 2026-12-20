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
    "gfield_jets_from_theta",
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
        if a.shape == b.shape:
            return a, b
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
        if isinstance(other, (int, float, np.number)):
            c = float(other)
            return Jet(c * self.f, c * self.df, c * self.ddf)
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
        f = np.asarray(self.f, dtype=float)
        if p == 0:
            return constant_like(np.ones_like(f, dtype=float), self.d)
        if p == 1:
            return Jet(f.copy(), self.df.copy(), self.ddf.copy())
        if p == 2:
            df = 2.0 * f * self.df
            ddf = 2.0 * f * self.ddf + 2.0 * np.einsum("i...,j...->ij...", self.df, self.df)
            return Jet(f * f, df, ddf)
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

    def __rmatmul__(self, other):
        return constant_like(other, self.d) @ self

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
    jet_objs = [j for j in jets if isinstance(j, Jet)]
    if not jet_objs:
        raise ValueError("einsum_deriv needs at least one Jet operand")
    d = max(j.d for j in jet_objs)
    jets = [
        j.lift(d) if isinstance(j, Jet) else constant_like(j, d)
        for j in jets
    ]

    vals = [j.f for j in jets]
    opt = len(jets) > 2
    value = np.einsum(pattern, *vals, optimize=opt)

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
            optimize=opt,
        )

    # Second order, single-operand terms: one operand carries ddf.
    ddf_out = 0.0
    for k in range(n):
        pattern2 = shifted_pattern([2 if i == k else 0 for i in range(n)], 2)
        ddf_out = ddf_out + np.einsum(
            pattern2, *[arr(j, 2 if i == k else 0) for i, j in enumerate(jets)],
            optimize=opt,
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
                optimize=opt,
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
            # tr((A^{-1} d_i A)(A^{-1} d_j A)) = sum_{a,c} AdA[i,a,c] AdA[j,c,a].
            # Contracting "ac,ac->" computes tr(X_i X_j^T) instead of tr(X_i X_j),
            # which fails whenever A^{-1} dA is not symmetric.
            out[i, jj] = dA * (
                s_ddf[i, jj] + tr_i[i] * tr_i[jj] - np.einsum("ac,ca->", AdA[i], AdA[jj])
            )
    return out


# --------------------------------------------------------------------------
# Bridging jets and the exact derivative layer
# --------------------------------------------------------------------------


def curvature_jet(em, coords) -> dict:
    """Curvature and the G-field constraint inputs as jets, exactly.

    Returns a dict of jets:
        "g", "g_inv" : metric and its inverse
        "riemann"    : R^rho{}_{sigma mu nu}, FIRST index RAISED, matching
                       gfe.derivatives.riemann_exact exactly. It is NOT the
                       all-lower tensor; lower it with g before using it where
                       a covariant Riemann is needed.
        "d"          : dimension

    plus ``ricci_tensor_jet``/``ricci_scalar_jet`` accessors built on top.

    Method
    ------
    Gamma and its first three derivatives come from the generated tables
    (``em.gamma_tables``) when available, and from hand-derived algebra
    otherwise. Either way, no finite differences are involved.

    Why three derivative levels
    ---------------------------
    D_{mu nu} needs second derivatives of Theta. Theta is algebraic in the
    curvature, so it needs second derivatives of R, which need third derivatives
    of Gamma, which need fourth derivatives of the metric. This function
    therefore requires an ExactMetric with fourth derivatives; it raises if they
    are missing rather than silently truncating at third order, because a
    truncated curvature looks self-consistent and is simply wrong.
    """
    coords = np.asarray(coords, dtype=float)
    g, dg, ddg = em.derivs(coords)
    d = g.shape[0]

    if em.gamma_tables is None:
        raise NotImplementedError(
            f"{em.name} has no generated Christoffel tables; "
            "regenerate with scripts/gen_background_derivs.py"
        )
    if not em.has_fourth_derivatives:
        raise NotImplementedError(
            f"{em.name} has no exact fourth derivatives, needed for d^2 Theta"
        )

    gj = jet_from_taylor(g, dg, ddg)
    gij = inv(gj)

    # Gamma^(0..3) from the generated tables, assembled directly as tensor Jets.
    gam = em.gamma_tables[0](coords)
    g1 = em.gamma_tables[1](coords)
    g2 = em.gamma_tables[2](coords)
    g3 = em.gamma_tables[3](coords)

    G0_arr = np.asarray(gam[()], dtype=float)
    G1_arr = np.stack([g1[(s,)] for s in range(d)])
    G2_arr = np.stack([[g2[(a, b)] for b in range(d)] for a in range(d)])
    G3_arr = np.stack(
        [[[g3[(s, a, b)] for b in range(d)] for a in range(d)] for s in range(d)]
    )

    gamma_jet = Jet(G0_arr, G1_arr, G2_arr)
    # d_sig Gamma^lam_{mu nu}: value axis 0 is sig; df puts derivative axis s
    # first (swapaxes 0,1 on G2_arr[sig, s, ...]); ddf puts (a, b) first
    # (transpose (1, 2, 0, 3, 4, 5) on G3_arr[sig, a, b, ...]).
    dgamma_jet = Jet(
        G1_arr,
        np.swapaxes(G2_arr, 0, 1),
        np.transpose(G3_arr, (1, 2, 0, 3, 4, 5)),
    )

    # R^rho_{sig mu nu} = d_mu Gamma^rho_{sig nu} - d_nu Gamma^rho_{sig mu}
    #                   + Gamma^rho_{mu tau} Gamma^tau_{sig nu}
    #                   - Gamma^rho_{nu tau} Gamma^tau_{sig mu}
    dgam_t = Jet(
        np.transpose(dgamma_jet.f, (1, 2, 0, 3)),
        np.transpose(dgamma_jet.df, (0, 2, 3, 1, 4)),
        np.transpose(dgamma_jet.ddf, (0, 1, 3, 4, 2, 5)),
    )
    gg = einsum_deriv("rmt,tsn->rsmn", gamma_jet, gamma_jet)
    riemann_jet = (
        dgam_t
        - Jet(
            np.swapaxes(dgam_t.f, -2, -1),
            np.swapaxes(dgam_t.df, -2, -1),
            np.swapaxes(dgam_t.ddf, -2, -1),
        )
        + gg
        - Jet(
            np.swapaxes(gg.f, -2, -1),
            np.swapaxes(gg.df, -2, -1),
            np.swapaxes(gg.ddf, -2, -1),
        )
    )

    return _CurvatureDict(
        {
            "g": gj,
            "g_inv": gij,
            "gamma_jet": gamma_jet,
            "dgamma_jet": dgamma_jet,
            "riemann_jet": riemann_jet,
            "d": d,
        }
    )


class _CurvatureDict(dict):
    """Dict returned by `curvature_jet` that lazily materialises legacy object arrays.

    The vectorised pipeline uses `riemann_jet`, `gamma_jet`, `dgamma_jet`.
    Callers/tests that index `"gamma"`, `"dgamma"`, or `"riemann"` still get the
    exact nested scalar-Jet structures on demand without paying object-array
    overhead on every `curvature_jet` call.
    """

    _LAZY = ("gamma", "dgamma", "riemann")

    def __contains__(self, key):
        return key in self._LAZY or super().__contains__(key)

    def __getitem__(self, key):
        if key in self._LAZY and not super().__contains__(key):
            d = super().__getitem__("d")
            if key == "gamma":
                gj = super().__getitem__("gamma_jet")
                val = [
                    [
                        [Jet(float(gj.f[l, m, n]), gj.df[:, l, m, n], gj.ddf[:, :, l, m, n]) for n in range(d)]
                        for m in range(d)
                    ]
                    for l in range(d)
                ]
            elif key == "dgamma":
                dg = super().__getitem__("dgamma_jet")
                val = [
                    [
                        [
                            [Jet(float(dg.f[s, l, m, n]), dg.df[:, s, l, m, n], dg.ddf[:, :, s, l, m, n]) for n in range(d)]
                            for m in range(d)
                        ]
                        for l in range(d)
                    ]
                    for s in range(d)
                ]
            else:
                rj = super().__getitem__("riemann_jet")
                val = np.empty((d, d, d, d), dtype=object)
                for rho in range(d):
                    for sig in range(d):
                        for mu in range(d):
                            for nu in range(d):
                                val[rho, sig, mu, nu] = Jet(
                                    float(rj.f[rho, sig, mu, nu]),
                                    rj.df[:, rho, sig, mu, nu],
                                    rj.ddf[:, :, rho, sig, mu, nu],
                                )
            super().__setitem__(key, val)
            return val
        return super().__getitem__(key)


def ricci_tensor_jet(curv: dict) -> Jet:
    """R_{sigma nu} = R^rho_{sigma rho nu} as a jet.

    The Riemann carries a raised first index, so R_{sigma nu} is the plain sum
    over rho with no metric factor -- mirroring gfe.derivatives.ricci_exact.
    """
    rj = curv["riemann_jet"]
    return Jet(
        np.einsum("rsrn->sn", rj.f),
        np.einsum("arsrn->asn", rj.df),
        np.einsum("abrsrn->absn", rj.ddf),
    )


def ricci_scalar_jet(curv: dict) -> Jet:
    """R = g^{sigma nu} R_{sigma nu} as a jet.

    Note: NOT a trace of R_{mu nu}. On a Lorentzian metric g^{00} = -1, so the
    contraction differs from np.trace by signs on the time components. That same
    trap already bit ``einstein_residual`` once; see docs/notes_calculus.md.
    """
    return einsum_deriv("sn,sn->", curv["g_inv"], ricci_tensor_jet(curv))


def _jet_from_object_array(arr) -> Jet:
    """Assemble a Jet from an object array of scalar jets.

    Building Riemann and Ricci entry by entry is clearer than an einsum of
    jets, and the shapes here are small (d = 4). The cost is object-array
    overhead, which is irrelevant next to the symbolic derivative tables.
    """
    shape = arr.shape

    def stack(attr, nlead):
        # The result must have the DERIVATIVE axes leading, i.e.
        # (d,)*nlead + shape, but np.stack over the grid entries produces
        # shape + (d,)*nlead. The two must be transposed, not merely reshaped:
        # reshaping keeps the axes in the wrong order and silently corrupts the
        # gradient while leaving the VALUE correct. That is exactly how Ricci's
        # spatial derivatives came out as zero with a right-looking value.
        fields = [getattr(arr[idx], attr) for idx in np.ndindex(shape)]
        stacked = np.stack(fields)              # shape + (d,)*nlead
        if nlead == 0:
            return stacked.reshape(shape)
        ndim = stacked.ndim
        axes = list(range(ndim - nlead, ndim)) + list(range(ndim - nlead))
        moved = np.transpose(stacked, axes)
        d = np.asarray(getattr(arr[tuple(0 for _ in shape)], attr)).shape[0]
        return moved.reshape((d,) * nlead + shape)

    return Jet(stack("f", 0), stack("df", 1), stack("ddf", 2))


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


def _jet_matrix(arr, d: int | None = None) -> Jet:
    """Build a matrix jet from a (d,d) array of scalar jets or plain numbers.

    Plain numbers are lifted to constant jets so the same call site handles a
    trivial (zero) matter block and a genuine jet-valued one.
    """
    arr = np.asarray(arr, dtype=object)

    if d is None:
        probe = arr.flat[0]
        if isinstance(probe, Jet):
            d = probe.d
        else:
            # A matrix of plain numbers in d spacetime dimensions has arr.ndim
            # == 2, NOT d. Inferring d from arr.ndim here gave d = 2 for every
            # 4x4 array and silently truncated every derivative to two axes.
            raise ValueError(
                "dimension d is required when the entries are plain numbers; "
                "arr.ndim is the rank of the array, not the spacetime dimension"
            )

    lifted = np.empty(arr.shape, dtype=object)
    for idx in np.ndindex(arr.shape):
        value = arr[idx]
        lifted[idx] = value if isinstance(value, Jet) else constant(float(value), d)
    return _jet_from_object_array(lifted)


def covariant_riemann_jet(curv: dict):
    """`R_{mu nu rho sigma}` (all lower) as a jet, from `curv["riemann_jet"]`.

    `curvature_jet` stores `R^rho_{sigma mu nu}` -- FIRST index raised, matching
    `gfe.derivatives.riemann_exact`. The sector-2 blocks pair with the COVARIANT
    2-form metric `g_(2)`, so the raised object cannot be used there directly:
    doing so mixes a (1,3) object into a (0,4) slot.

    The check that distinguishes the two slots is the sector-2 trace identity of
    gate A, measured on FRW and Schwarzschild:

        Tr[ R_(2) g_(2)^{-1} ] = R          all-lower  -> ratio 1.000000000
                                            raised     -> 1.793700526 R
        Ricc-flat Schwarzschild             all-lower  -> exactly 0
                                            raised     -> -0.0215 (must be 0)

    so the all-lower tensor is the correct slot. See docs/validation.md G.7.
    """
    return einsum_deriv("rl,lsmn->rsmn", curv["g"], curv["riemann_jet"])


def theta_jets(curv: dict, matter_jets: dict, alpha: float, beta: float) -> dict:
    """Theta_(n) as matrix jets, with exact first and second derivatives.

    Mirrors ``gfe.matter.theta_sectors`` block for block, but carries
    derivatives. Theta is pure algebra in the curvature and the metric, so
    building it out of jets gives d Theta and d^2 Theta at no cost beyond the
    curvature derivatives that ``curvature_jet`` already produces.

    Every metric factor is taken from the JET, never from its value. That is
    not cosmetic: g^{-1} and g_(2) both depend on the coordinates on FRW and on
    Schwarzschild, and using their values makes the derivative exact in the
    directions where the metric happens to be constant and wrong by O(1)
    elsewhere -- the failure mode that looks like a convention bug.

    Parameters
    ----------
    curv : dict from ``curvature_jet``
    matter_jets : dict with keys 0, 1, 2 mapping to a scalar jet, a matrix jet
        and a 4-tensor jet respectively (the M-tilde blocks). Pass constant
        zero jets for the pure-curvature check.
    alpha, beta : couplings

    Returns
    -------
    dict with keys 0, 1, 2 mapping to matrix jets.
    """
    d = curv["d"]
    gij = curv["g_inv"]
    # COVARIANT 2-form metric jet: it pairs with the covariant Th2_cov below,
    # exactly as gfe.matter.theta_sectors does at the value level.
    g2j = covariant_form_metric_jet(curv["g"])

    Th0 = (constant(1.0, d) - beta * ricci_scalar_jet(curv)) + alpha * matter_jets[0]
    eye = _jet_matrix(np.eye(d), d)
    # [Theta_(1)]^mu_nu = delta^mu_nu - beta g^{mu rho} R_{rho nu}
    #                     + alpha g^{mu rho} M_{(1), rho nu}
    # First index UPPER, second index LOWER -- matching _cov_deriv_mixed_jet,
    # box_G1 = g @ box_G1_mixed, div2_G1, divdiv_G1, and dressed_ricci_tensor.
    Th1 = (eye - beta * (gij @ ricci_tensor_jet(curv))) + alpha * (
        gij @ matter_jets[1]
    )
    Th2_cov = g2j - beta * covariant_riemann_jet(curv)
    if matter_jets.get(2) is not None:
        Th2_cov = Th2_cov + alpha * matter_jets[2]

    out = {0: Th0, 1: Th1, 2: flatten_2form_jet(g2j, Th2_cov)}
    # Eq. (68)'s sector-2 terms act on the 4-tensor, not on the flattened m x m
    # matrix. Keep it, rather than making callers rebuild it and risk the two
    # diverging.
    out["2_cov"] = Th2_cov
    return out


def gfield_jets_from_theta(curv: dict, theta: dict) -> dict:
    """Invert `theta_jets` to obtain the exact order-2 jets of `G = Theta^{-1}`.

    [P1] Eq. (60) defines `Theta = G^{-1}`, whereas Eq. (64) (`Lambda_G`),
    Eq. (67) (`R_{G mu nu}`), and Eq. (68) (`D_{mu nu}`) all act on `G`, NOT on
    `Theta`. Feeding `Theta` into `D_{mu nu}` flips its sign at O(beta) and
    drops O(beta^2) inverse terms, breaking the contracted Bianchi identity
    `nabla^mu LHS_{mu nu} = 0`.

    Returns
    -------
    dict with keys 0, 1, 2 (mixed `G` blocks) and `"2_cov"` (the covariant
    4-tensor `[G_(2)]_{mu nu rho sigma}` needed by Eq. (68)).
    """
    from .forms import bivector_basis
    from .variations import _unflatten_2form_block

    d = curv["d"]
    G0 = constant(1.0, d) / theta[0]
    G1 = inv(theta[1])
    G2_mix = inv(theta[2])

    # Reconstruct covariant flattened GF = G2_mix @ gF as a jet, then unflatten.
    # Unflattening is a constant linear map, so it commutes with differentiation.
    g2_cov = _antisym_2form_jet(covariant_form_metric_jet(curv["g"]))
    gF_jet = _flatten_cov_2form_jet(g2_cov, bivector_basis(d))
    GF_jet = G2_mix @ gF_jet

    G2_cov = Jet(
        _unflatten_2form_block(GF_jet.f),
        np.stack([_unflatten_2form_block(GF_jet.df[a]) for a in range(d)]),
        np.stack(
            [[_unflatten_2form_block(GF_jet.ddf[a, b]) for b in range(d)] for a in range(d)]
        ),
    )
    return {0: G0, 1: G1, 2: G2_mix, "2_cov": G2_cov}


def _flatten_cov_2form_jet(cov: Jet, basis: list[tuple[int, int]]) -> Jet:
    """Vectorised flattening `flat[i, j] = 2 * cov[mu_i, nu_i, rho_j, sig_j]`."""
    mu = np.array([p[0] for p in basis], dtype=int)
    nu = np.array([p[1] for p in basis], dtype=int)
    return Jet(
        2.0 * cov.f[mu[:, None], nu[:, None], mu[None, :], nu[None, :]],
        2.0 * cov.df[:, mu[:, None], nu[:, None], mu[None, :], nu[None, :]],
        2.0 * cov.ddf[:, :, mu[:, None], nu[:, None], mu[None, :], nu[None, :]],
    )


def _antisym_2form_jet(j: Jet) -> Jet:
    """Antisymmetrise a 4-tensor jet in both slot pairs, as _antisymmetrize_2form does.

    Linear in the entries, so it acts on the value and every derivative level
    identically. Applied explicitly rather than relying on the block already
    being antisymmetric: the raw Riemann and the g2 - beta R combination are
    both only antisymmetric in exact arithmetic.
    """
    from .forms import _antisymmetrize_2form

    return Jet(
        _antisymmetrize_2form(j.f),
        np.stack([_antisymmetrize_2form(j.df[a]) for a in range(j.d)]),
        np.stack([[_antisymmetrize_2form(j.ddf[a, b]) for b in range(j.d)]
                  for a in range(j.d)]),
    )


def _entry4(j: Jet, a, b, c, e) -> Jet:
    """Extract entry [a,b,c,e] of a 4-tensor jet as a scalar jet."""
    return Jet(j.f[a, b, c, e], j.df[:, a, b, c, e], j.ddf[:, :, a, b, c, e])


def flatten_2form_jet(g2_cov: Jet, G2_cov_jet: Jet) -> Jet:
    """Jet-aware ``gfe.forms.flatten_2form``.

    NOT the linear map the reference implementation looks like: the result is
    GF . gF^{-1}, and gF is built from g2_cov, which on a curved background
    DEPENDS ON THE COORDINATES. Differentiating only GF and holding gF^{-1}
    fixed leaves the value exact while the derivative is wrong by O(1) along
    every direction in which g_(2) varies -- the radial and angular directions
    on Schwarzschild, time on FRW. Both factors are carried as jets and the
    inverse is differentiated properly.

    Both parameters are jets so the caller cannot accidentally pass a value for
    a quantity that varies.
    """
    from .forms import bivector_basis

    g2_cov = _antisym_2form_jet(g2_cov)
    G2_cov_jet = _antisym_2form_jet(G2_cov_jet)

    d = g2_cov.f.shape[0]
    basis = bivector_basis(d)
    return _flatten_cov_2form_jet(G2_cov_jet, basis) @ inv(_flatten_cov_2form_jet(g2_cov, basis))


def covariant_form_metric_jet(g_jet: Jet) -> Jet:
    """Covariant [g_(2)]_{mu nu rho sigma} as a jet, from the metric jet.

    (1/2)(g_{mu rho} g_{nu sigma} - g_{mu sigma} g_{nu rho}), matching
    ``gfe.metric.covariant_form_metric``. ``form_metric_jet`` is the
    contravariant counterpart built from the inverse metric; the two are not
    equal and neither is the other's inverse, so using the wrong one leaves a
    wrong normalisation in Theta_(2).
    """
    return 0.5 * (
        einsum_deriv("mr,ns->mnrs", g_jet, g_jet)
        - einsum_deriv("ms,nr->mnrs", g_jet, g_jet)
    )


def form_metric_jet(g_inv_jet: Jet) -> Jet:
    """g_(2)^{mu nu rho sigma} as a jet, from the contravariant metric jet.

    Eq. (P1.28):  g_(2) = (1/2)(g^{mu rho} g^{nu sigma} - g^{mu sigma} g^{nu rho})

    Building this from the metric JET, rather than from the metric's value, is
    what makes the derivative of Theta_(2) correct on a curved background:
    g_(2) depends on the coordinates, so it cannot be treated as a constant when
    flatten_2form divides by it.
    """
    return 0.5 * (
        einsum_deriv("mr,ns->mnrs", g_inv_jet, g_inv_jet)
        - einsum_deriv("ms,nr->mnrs", g_inv_jet, g_inv_jet)
    )
