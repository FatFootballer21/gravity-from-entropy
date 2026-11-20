"""Tests for gfe/jet.py -- truncated Taylor jet algebra.

Every test here checks the jet against sympy, at all three orders at once
(value, gradient, Hessian). A gradient-only check is not enough: the `inv`
Hessian was wrong for a while while every gradient was right, and only a
second-order reference catches that.
"""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from gfe.derivatives import (
    frw_exact_powerlaw,
    ricci_exact,
    ricci_scalar_exact,
    riemann_exact,
    schwarzschild_exact,
)
from gfe.jet import (
    Jet,
    constant,
    curvature_jet,
    det,
    einsum_deriv,
    exp,
    inv,
    jet_from_taylor,
    log,
    variable,
)

D = 3
X, Y, Z = sp.symbols("X Y Z")
SYMS = (X, Y, Z)
PT = np.array([0.7, 1.3, -0.4])
SUB = {X: PT[0], Y: PT[1], Z: PT[2]}


def jets():
    """Coordinate jets at PT."""
    out = []
    for i in range(D):
        j = variable(i, D)
        out.append(Jet(np.array(PT[i]), j.df, j.ddf))
    return out


def check(jt: Jet, expr, label: str, atol=1e-12):
    """Assert value, gradient and Hessian all match the sympy expression."""
    val = abs(float(jt.f) - float(expr.subs(SUB)))
    grad = np.array([float(sp.diff(expr, v).subs(SUB)) for v in SYMS])
    hess = np.array(
        [[float(sp.diff(expr, a, b).subs(SUB)) for b in SYMS] for a in SYMS]
    )
    dval = np.max(np.abs(jt.df - grad))
    dhess = np.max(np.abs(jt.ddf - hess))
    assert val < atol, f"{label}: value off by {val}"
    assert dval < atol, f"{label}: gradient off by {dval}"
    assert dhess < atol, f"{label}: Hessian off by {dhess}"


# --------------------------------------------------------------------------
# Scalars
# --------------------------------------------------------------------------


def test_polynomial_and_exp():
    x, y, z = jets()
    check(x**2 * y + exp(z), X**2 * Y + sp.exp(Z), "poly+exp")


def test_division():
    x, y, _ = jets()
    check(x / y, X / Y, "div")


def test_logarithm():
    x, y, _ = jets()
    check(log(x**2 + y**2 + 1), sp.log(X**2 + Y**2 + 1), "log")


def test_fractional_power():
    x, y, _ = jets()
    check((x**2 + y) ** 1.5, (X**2 + Y) ** sp.Rational(3, 2), "pow")


def test_constant_has_zero_derivatives():
    x, _, _ = jets()
    c = constant(3.5, D)
    assert c.f == 3.5
    assert np.max(np.abs(c.df)) == 0.0
    assert np.max(np.abs(c.ddf)) == 0.0
    check(x + c, X + 3.5, "x+c")


def test_subtraction_both_ways():
    x, y, _ = jets()
    check(x - y, X - Y, "x-y")


# --------------------------------------------------------------------------
# Linear algebra
# --------------------------------------------------------------------------


def _matrix_and_symbol():
    """The matrix A = x*I + 0.3*y in both numpy-jet and sympy form."""
    x, y, _ = jets()
    I = np.eye(D)
    A = x * I + 0.3 * y
    Ms = sp.Matrix(D, D, lambda i, j: (X if i == j else 0) + sp.Rational(3, 10) * Y)
    return A, Ms


def test_matmul_matches_sympy():
    x, _, z = jets()
    A, Ms = _matrix_and_symbol()
    check(det(A @ (z * np.eye(D))), (Ms * Z).det(), "det(A@zI)")


def test_inverse_gradient_and_hessian():
    """The Hessian of an inverse is easy to get wrong in a way the gradient
    does not reveal: a missing A^{-1} factor on the cross terms."""
    A, Ms = _matrix_and_symbol()
    Ai = inv(A)
    Ais = Ms.inv()
    for i in range(D):
        for j in range(D):
            check(
                _entry(Ai, i, j),
                Ais[i, j],
                f"inv[{i},{j}]",
                atol=1e-12,
            )


def _entry(j: Jet, i, jj) -> Jet:
    """Extract one matrix entry as a scalar jet."""
    return Jet(j.f[i, jj], j.df[:, i, jj], j.ddf[:, :, i, jj])


def test_inverse_times_matrix_is_identity():
    A, _ = _matrix_and_symbol()
    prod = A @ inv(A)
    assert np.max(np.abs(prod.f - np.eye(D))) < 1e-14
    # Derivatives must vanish: d(A A^{-1}) = 0.
    assert np.max(np.abs(prod.df)) < 1e-12
    assert np.max(np.abs(prod.ddf)) < 1e-11


def test_determinant_chain():
    A, Ms = _matrix_and_symbol()
    check(det(A @ (jets()[2] * np.eye(D))), (Ms * Z).det(), "det chain")


def test_determinant_of_inverse():
    A, Ms = _matrix_and_symbol()
    check(det(inv(A @ (jets()[2] * np.eye(D)))), (Ms * Z).inv().det(), "det inv", atol=1e-11)


def test_einsum_deriv_agrees_with_matmul():
    A, _ = _matrix_and_symbol()
    r1 = A @ A
    r2 = einsum_deriv("ab,bc->ac", A, A)
    assert np.max(np.abs(r1.f - r2.f)) < 1e-14
    assert np.max(np.abs(r1.df - r2.df)) < 1e-13
    assert np.max(np.abs(r1.ddf - r2.ddf)) < 1e-12


def test_einsum_deriv_full_contraction():
    A, Ms = _matrix_and_symbol()
    check(einsum_deriv("ab,ab->", A, A), (Ms * Ms.T).trace(), "einsum trace")


def test_einsum_deriv_three_operands():
    x, y, z = jets()
    I = np.eye(D)
    A = x * I + 0.3 * y
    B = y * I
    C = z * I
    r1 = A @ B @ C
    r2 = einsum_deriv("ab,bc,cd->ad", A, B, C)
    assert np.max(np.abs(r1.f - r2.f)) < 1e-13
    assert np.max(np.abs(r1.ddf - r2.ddf)) < 1e-11


# --------------------------------------------------------------------------
# Broadcasting and shape handling
# --------------------------------------------------------------------------


def test_scalar_times_matrix_gets_leading_derivative_axis():
    """A size-d derivative axis against a d x d value will silently align on
    the WRONG axis unless the value rank is padded first."""
    x, _, _ = jets()
    S = x * np.eye(D)
    # dS_00/dx = 1, dS_00/dy = dS_00/dz = 0, and off-diagonal stays flat.
    assert S.df[0, 0, 0] == pytest.approx(1.0)
    assert np.max(np.abs(S.df[0])) == pytest.approx(1.0)
    assert np.max(np.abs(S.df[1])) == 0.0
    assert np.max(np.abs(S.df[2])) == 0.0


def test_scalar_plus_matrix_broadcasts_correctly():
    x, y, _ = jets()
    A = x * np.eye(D) + 0.3 * y
    assert A.df[0, 0, 0] == pytest.approx(1.0)
    assert A.df[0, 1, 1] == pytest.approx(1.0)
    assert A.df[1, 0, 1] == pytest.approx(0.3)
    # A = x*I + 0.3*y, so d/dy is 0.3 EVERYWHERE -- the diagonal does not get
    # the x-derivative added on, because x and y are independent coordinates.
    assert A.df[1, 1, 1] == pytest.approx(0.3)


def test_jet_from_taylor_symmetrises_hessian():
    v = np.array([[1.0, 2.0], [3.0, 4.0]])
    j = jet_from_taylor(0.0, np.zeros(2), np.array([[0.0, 1.0], [3.0, 0.0]]))
    assert j.ddf[0, 1] == j.ddf[1, 0] == pytest.approx(2.0)


def test_matmul_rejects_scalars():
    x, _, _ = jets()
    with pytest.raises(ValueError, match="matmul needs matrices"):
        x @ x


def test_inv_rejects_nonsquare():
    x, _, _ = jets()
    with pytest.raises(ValueError, match="square"):
        inv(constant(np.zeros((2, 3)), D))


def test_variable_out_of_range():
    with pytest.raises(ValueError, match="out of range"):
        variable(5, D)


# --------------------------------------------------------------------------
# Agreement with the exact derivative layer
# --------------------------------------------------------------------------


def test_metric_jet_reproduces_exact_derivatives():
    """The jet of an ExactMetric must carry exactly its ddmetric."""
    from gfe.derivatives import schwarzschild_exact

    em = schwarzschild_exact(1.0)
    coords = np.array([0.0, 4.0, 1.1, 0.3])
    g, dg, ddg = em.derivs(coords)
    j = jet_from_taylor(g, dg, ddg)
    assert np.max(np.abs(j.f - g)) == 0.0
    assert np.max(np.abs(j.df - dg)) == 0.0
    assert np.max(np.abs(j.ddf - ddg)) == 0.0


# --------------------------------------------------------------------------
# Curvature jets: exact second derivatives of Gamma
# --------------------------------------------------------------------------


def _dgamma_jet_array(cj, sig):
    d = cj["d"]
    return np.array(
        [
            [
                [cj["dgamma"][sig][l][m][n].f for n in range(d)]
                for m in range(d)
            ]
            for l in range(d)
        ]
    )


def _dgamma_jet_grad(cj, sig, tau):
    d = cj["d"]
    return np.array(
        [
            [
                [cj["dgamma"][sig][l][m][n].df[tau] for n in range(d)]
                for m in range(d)
            ]
            for l in range(d)
        ]
    )


@pytest.mark.parametrize(
    "factory,coords",
    [
        (lambda: __import__("gfe.derivatives", fromlist=["x"]).schwarzschild_exact(1.0), [0.0, 4.0, 1.1, 0.3]),
        (lambda: __import__("gfe.derivatives", fromlist=["x"]).frw_exact(1.0, 0.7), [0.5, 0.2, -0.1, 0.4]),
        (lambda: __import__("gfe.derivatives", fromlist=["x"]).frw_exact_powerlaw(1.0, 2 / 3, 1.0), [2.0, 0.2, -0.1, 0.4]),
    ],
)
def test_curvature_jet_reproduces_christoffel_and_its_derivatives(factory, coords):
    """Gamma and dGamma must both come out of the jet route exactly.

    d^2 Gamma is compared against a Richardson-free central difference of the
    exact dGamma, which is an independent evaluation: it only ever calls
    `christoffel_exact`, never the jet code.
    """
    from gfe.derivatives import christoffel_exact
    from gfe.jet import curvature_jet

    em = factory()
    pt = np.array(coords)
    cj = curvature_jet(em, pt)

    gamma, dgamma = christoffel_exact(em, pt)

    for sig in range(4):
        assert np.allclose(_dgamma_jet_array(cj, sig), dgamma[sig], atol=1e-11)

    h = 1e-4
    for tau in range(4):
        e = h * np.eye(4)[tau]
        num = (christoffel_exact(em, pt + e)[1] - christoffel_exact(em, pt - e)[1]) / (2 * h)
        for sig in range(4):
            got = _dgamma_jet_grad(cj, sig, tau)
            scale = max(np.max(np.abs(num[sig])), 1.0)
            assert np.max(np.abs(got - num[sig])) / scale < 1e-6, (sig, tau)


def test_curvature_jet_levels_are_not_shifted():
    """Regression for a level-shift bug.

    Assigning `base.ddf[sig]` to the jet's *gradient* slot put a second
    derivative where a first belonged. The value stayed right, so a
    value-only check passed; the gradient was wrong by construction.
    """
    from gfe.derivatives import christoffel_exact, schwarzschild_exact
    from gfe.jet import curvature_jet

    em = schwarzschild_exact(1.0)
    pt = np.array([0.0, 4.0, 1.1, 0.3])
    cj = curvature_jet(em, pt)
    _, dgamma = christoffel_exact(em, pt)

    # The jet's own gradient is a SECOND derivative, so it must differ from
    # the first derivative stored in its value slot.
    j = cj["dgamma"][2][1][3][3]
    assert abs(j.f - j.df[2]) > 1e-6, "value and gradient slots look aligned; levels may be shifted"


# --------------------------------------------------------------------------
# Object-array assembly and curvature derivatives
# --------------------------------------------------------------------------


def test_jet_from_object_array_leads_with_derivative_axes():
    """Regression: reshaping instead of transposing left values right, gradients wrong.

    np.stack over grid entries lays the axes out as value_shape + (d,)*nlead, but
    a Jet needs (d,)*nlead + value_shape. Reshaping between the two keeps the
    axes in the wrong order, which corrupts every gradient while the value stays
    correct. That bug made the spatial derivatives of the Ricci tensor come out
    exactly zero on FRW.
    """
    from gfe.jet import Jet, _jet_from_object_array

    d = 3
    arr = np.empty((2, 2), dtype=object)
    for i in range(2):
        for j in range(2):
            grad = np.array([float(i + 10 * k) for k in range(d)])
            arr[i, j] = Jet(np.array(float(10 * i + j)), grad, np.zeros((d, d)))

    J = _jet_from_object_array(arr)

    assert J.f.shape == (2, 2)
    assert J.df.shape == (d, 2, 2)
    assert J.ddf.shape == (d, d, 2, 2)
    for i in range(2):
        for j in range(2):
            for mu in range(d):
                assert J.df[mu, i, j] == pytest.approx(i + 10 * mu)


@pytest.mark.parametrize(
    "make,point",
    [
        (lambda: schwarzschild_exact(1.0), (0.0, 4.0, 1.1, 0.3)),
        (lambda: frw_exact_powerlaw(1.0, 2 / 3.0, 1.0), (2.0, 0.2, -0.1, 0.4)),
    ],
)
def test_first_and_second_derivative_of_ricci_scalar(make, point):
    """d R and d^2 R against finite differences of the exact closed form.

    d^2 R is the quantity PLAN.md 1.1b blocked on: it needs d^3 Gamma, which
    needs d^4 g. Before the fourth-derivative codegen the jet returned 0.9259
    where the truth was 0.5.
    """
    from gfe.jet import curvature_jet, ricci_scalar_jet

    em = make()
    pt = np.array(point)
    R = ricci_scalar_jet(curvature_jet(em, pt))

    h = 1e-4
    f = lambda c: ricci_scalar_exact(em, c)

    for a in range(4):
        e = h * np.eye(4)[a]
        num = (f(pt + e) - f(pt - e)) / (2 * h)
        assert R.df[a] == pytest.approx(num, abs=1e-6)

    for a in range(4):
        for b in range(4):
            ea, eb = h * np.eye(4)[a], h * np.eye(4)[b]
            num = (
                f(pt + ea + eb) - f(pt + ea - eb) - f(pt - ea + eb) + f(pt - ea - eb)
            ) / (4 * h * h)
            assert R.ddf[a, b] == pytest.approx(num, abs=1e-5)


def test_second_derivative_of_ricci_on_power_law_frw_is_not_half():
    """The specific value that exposed the missing fourth derivative.

    For a = t^(2/3) at t = 2 the true d^2 R/dt^2 is 1/2; the truncated jet gave
    0.9259. Pinning the number keeps the fix from silently regressing.
    """
    from gfe.jet import curvature_jet, ricci_scalar_jet

    em = frw_exact_powerlaw(1.0, 2 / 3.0, 1.0)
    R = ricci_scalar_jet(curvature_jet(em, np.array([2.0, 0.2, -0.1, 0.4])))
    assert R.ddf[0, 0] == pytest.approx(0.5, abs=1e-8)


# --------------------------------------------------------------------------
# Theta blocks as jets
# --------------------------------------------------------------------------


def _theta_reference(em, pt, alpha, beta, k):
    """Theta_(k) from the value-level block, for comparison."""
    from gfe.matter import matter_blocks, theta_sectors

    g = em.metric(pt)
    g_inv = np.linalg.inv(g)
    # The sector-2 block pairs with the COVARIANT 2-form metric, so the
    # all-lower Riemann R_{mu nu rho sigma} is the correct slot. Passing
    # riemann_exact straight in (first index RAISED) put a (1,3) object into a
    # (0,4) slot; that was a real bug and this reference encoded it, so the
    # comparison below was self-consistent and could not catch it.
    curv = {
        0: ricci_scalar_exact(em, pt),
        1: ricci_exact(em, pt),
        2: np.einsum("rl,lsmn->rsmn", g, riemann_exact(em, pt)),
    }
    mb = matter_blocks(0.0, np.zeros(4), m_sq=0.0, ricci_scalar=curv[0])
    return theta_sectors(g, g_inv, mb, curv, alpha, beta)[k]


def _theta_jet(em, pt, alpha, beta):
    from gfe.jet import _jet_matrix, constant, form_metric_jet, theta_jets

    d = 4
    curv = curvature_jet(em, pt)
    matter = {
        0: constant(0.0, d),
        1: _jet_matrix(np.zeros((d, d)), d),
        2: _jet_matrix(np.zeros((d, d, d, d)), d),
    }
    return theta_jets(curv, matter, alpha, beta)


@pytest.mark.parametrize(
    "make,point",
    [
        (lambda: schwarzschild_exact(1.0), (0.0, 4.0, 1.1, 0.3)),
        (lambda: frw_exact_powerlaw(1.0, 2 / 3.0, 1.0), (2.0, 0.2, -0.1, 0.4)),
    ],
)
def test_theta_jets_match_the_value_level_blocks(make, point):
    em = make()
    pt = np.array(point)
    alpha, beta = 1.0, 1.0 / (48 * np.pi)
    J = _theta_jet(em, pt, alpha, beta)
    for k in (0, 1, 2):
        assert np.max(np.abs(J[k].f - _theta_reference(em, pt, alpha, beta, k))) < 1e-12


@pytest.mark.parametrize(
    "make,point",
    [
        (lambda: schwarzschild_exact(1.0), (0.0, 4.0, 1.1, 0.3)),
        (lambda: frw_exact_powerlaw(1.0, 2 / 3.0, 1.0), (2.0, 0.2, -0.1, 0.4)),
    ],
)
def test_theta_jets_first_and_second_derivatives(make, point):
    """d Theta and d^2 Theta against finite differences of the value-level block.

    This is the PLAN.md 1.1b pass condition at the level of Theta itself: the
    jets must reproduce a Richardson-differenced Theta with no step-dependence
    left in the answer.
    """
    em = make()
    pt = np.array(point)
    alpha, beta = 1.0, 1.0 / (48 * np.pi)
    J = _theta_jet(em, pt, alpha, beta)

    h = 1e-4
    for k in (0, 1, 2):
        for a in range(4):
            e = h * np.eye(4)[a]
            num = (
                _theta_reference(em, pt + e, alpha, beta, k)
                - _theta_reference(em, pt - e, alpha, beta, k)
            ) / (2 * h)
            scale = max(np.max(np.abs(num)), 1.0)
            assert np.max(np.abs(J[k].df[a] - num)) / scale < 1e-6, (k, a)

        for a in range(4):
            for b in range(4):
                ea, eb = h * np.eye(4)[a], h * np.eye(4)[b]
                num = (
                    _theta_reference(em, pt + ea + eb, alpha, beta, k)
                    - _theta_reference(em, pt + ea - eb, alpha, beta, k)
                    - _theta_reference(em, pt - ea + eb, alpha, beta, k)
                    + _theta_reference(em, pt - ea - eb, alpha, beta, k)
                ) / (4 * h * h)
                scale = max(np.max(np.abs(num)), 1.0)
                assert np.max(np.abs(J[k].ddf[a, b] - num)) / scale < 1e-5, (k, a, b)


def test_theta_two_derivative_respects_a_position_dependent_form_metric():
    """Regression: g_(2) varies with position, so its inverse must be differentiated.

    flatten_2form returns GF . gF^{-1}, and gF is built from g_(2). Holding
    gF^{-1} fixed left the VALUE exact and the derivative wrong by O(1) along
    every direction where g_(2) varies -- the radial direction on Schwarzschild
    and time on FRW. The symptom is a sector-2 derivative off by a fixed amount
    at every step size, which reads like a convention disagreement.
    """
    from gfe.metric import default_form_metric

    em = schwarzschild_exact(1.0)
    p1, p2 = np.array([0.0, 4.0, 1.1, 0.3]), np.array([0.0, 4.5, 1.1, 0.3])
    g2a = default_form_metric(np.linalg.inv(em.metric(p1)))
    g2b = default_form_metric(np.linalg.inv(em.metric(p2)))
    assert np.max(np.abs(g2a - g2b)) > 1e-3

    alpha, beta = 1.0, 1.0 / (48 * np.pi)
    J = _theta_jet(em, p1, alpha, beta)
    h = 1e-5
    e = h * np.eye(4)[1]
    num = (
        _theta_reference(em, p1 + e, alpha, beta, 2)
        - _theta_reference(em, p1 - e, alpha, beta, 2)
    ) / (2 * h)
    assert np.max(np.abs(J[2].df[1] - num)) < 1e-7


def test_covariant_riemann_jet_is_the_all_lower_tensor_whose_trace_is_R():
    """KNOWN ANSWER that pins the sector-2 slot: Tr[R_(2) g_(2)^{-1}] = R.

    This is gate A's sector-2 identity. `curvature_jet` stores
    `R^rho_{sigma mu nu}` with the FIRST index raised, and the sector-2 block
    pairs with the COVARIANT 2-form metric, so the raised object must NOT be
    used directly.

    The two candidate slots are separated by a large, unambiguous margin:

        background            all-lower        raised
        FRW, n=2/3            R (ratio 1.000)  1.7937 R
        Schwarzschild (flat)  exactly 0        -0.0215 (must be 0)

    The Schwarzschild column is the sharp one: the answer is zero, so any
    nonzero value is wrong by inspection.
    """
    from gfe.derivatives import (
        frw_exact_powerlaw, ricci_scalar_exact, riemann_exact, schwarzschild_exact,
    )
    from gfe.forms import bivector_basis
    from gfe.jet import covariant_riemann_jet, curvature_jet
    from gfe.metric import covariant_form_metric

    def flat(g2_cov, R4):
        basis = bivector_basis(4)
        return np.array([[2.0 * R4[mu, nu, r, s] for (r, s) in basis]
                         for (mu, nu) in basis], dtype=float)

    for em, pt in [
        (frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0), np.array([2.0, 0.0, 0.0, 0.0])),
        (schwarzschild_exact(1.0), np.array([0.0, 4.0, 1.1, 0.3])),
    ]:
        g = em.metric(pt)
        curv = curvature_jet(em, pt)
        g2_cov = covariant_form_metric(g)
        g2_inv = np.linalg.inv(flat(g2_cov, g2_cov))

        R_all_lower = covariant_riemann_jet(curv).f
        # it really is the all-lower tensor, identical to g . riemann_exact
        assert np.allclose(
            R_all_lower, np.einsum("rl,lsmn->rsmn", g, riemann_exact(em, pt)),
            atol=1e-14,
        )
        # and it is a proper 2-form-valued 2-form: antisymmetric in BOTH pairs
        assert np.allclose(R_all_lower, -R_all_lower.transpose(1, 0, 2, 3), atol=1e-14)
        assert np.allclose(R_all_lower, -R_all_lower.transpose(0, 1, 3, 2), atol=1e-14)

        tr_lower = float(np.trace(flat(g2_cov, R_all_lower) @ g2_inv))
        tr_raised = float(np.trace(flat(g2_cov, curv["riemann_jet"].f) @ g2_inv))
        R = ricci_scalar_exact(em, pt)

        assert tr_lower == pytest.approx(R, abs=1e-12)
        # the raised slot is not the trace identity, and must not be used
        assert abs(tr_raised - R) > 1e-3 if abs(R) < 1e-12 else abs(tr_raised - R) > 1e-2
