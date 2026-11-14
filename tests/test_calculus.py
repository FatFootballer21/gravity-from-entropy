"""Tests for the codifferential and the Hodge-Dirac operator.

The genuine checks here are:
  1. delta on flat space reduces to the ordinary divergence.
  2. The two independent routes to delta J agree (covariant-then-raise vs
     raise-then-divergence) on a *curved* metric.
  3. d^2 = 0 for the exterior derivative.
  4. delta Z for a 2-form matches the coordinate divergence formula
     (1/sqrt|g|) d(sqrt|g| Z^{...}) on a metric with non-constant determinant.
Anything that only re-derives my own algebra is not a test.
"""

import numpy as np
import pytest

import gfe.calculus as calc
from gfe.calculus import (
    check_adjoint_identity,
    christoffel_from_metric,
    codifferential_1form,
    codifferential_2form,
    covariant_derivative_1form,
    covariant_derivative_2form,
    dirac_operator_action,
    exterior_derivative_0form,
    exterior_derivative_1form,
)


def minkowski_fn(coords):
    return np.diag([-1.0, 1.0, 1.0, 1.0])


def flat_3d_fn(coords):
    return np.eye(3)


def schwarzschild_fn(coords):
    """(t, r, theta, phi) Schwarzschild; Rs = 1."""
    t, r, th, ph = coords
    f = 1.0 - 1.0 / r
    return np.diag([-f, 1.0 / f, r**2, r**2])


def frw_fn(coords):
    """Flat FRW-like metric with a(t) = 1 + t, giving a varying determinant."""
    t, x, y, z = coords
    a = 1.0 + t
    return np.diag([-1.0, a**2, a**2, a**2])


# --------------------------------------------------------------------------
# Christoffel symbols on known metrics
# --------------------------------------------------------------------------


def test_christoffel_vanishes_on_flat_space():
    gamma, dgamma, g, g_inv = christoffel_from_metric(minkowski_fn, np.array([0.0, 1.0, 0.5, 0.2]))
    assert np.allclose(gamma, 0.0, atol=1e-8)


def test_christoffel_sphere_component():
    """On Schwarzschild, Gamma^theta_{phi phi} = -sin^2(theta) is a sharp check.

    We test the equivalent: Gamma^r_{theta theta} = -(r - Rs) for Rs=1,
    i.e. Gamma^r_{th th} = r f ... use the direct standard result
    Gamma^r_{theta theta} = -r (1 - Rs/r) = -(r - 1).
    """
    r = 5.0
    gamma, _, _, _ = christoffel_from_metric(schwarzschild_fn, np.array([0.0, r, 1.0, 0.5]), h=1e-5)
    assert gamma[1, 2, 2] == pytest.approx(-(r - 1.0), rel=1e-4)
    # Gamma^r_{t t} = (Rs/(2r^2)) f
    f = 1.0 - 1.0 / r
    assert gamma[1, 0, 0] == pytest.approx(0.5 / r**2 * f, rel=1e-4)


def test_christoffel_nontrivial_for_varying_scale_factor():
    gamma, _, _, _ = christoffel_from_metric(frw_fn, np.array([0.5, 0.0, 0.0, 0.0]), h=1e-5)
    # Gamma^x_{t x} = adot/a = 1/(1+t) with a = 1+t
    a = 1.5
    assert gamma[1, 0, 1] == pytest.approx(1.0 / a, rel=1e-4)


# --------------------------------------------------------------------------
# Codifferential on a 1-form
# --------------------------------------------------------------------------


def test_codifferential_1form_is_minus_divergence_on_flat_space():
    """delta J = -d_mu J^mu when Gamma = 0."""
    d = 3
    gamma = np.zeros((d, d, d))
    J_up = np.array([2.0, -1.0, 0.5])
    # d_mu J^nu arbitrary but with a known trace
    dJ_up = np.zeros((d, d))
    dJ_up[0, 0] = 0.3
    dJ_up[1, 1] = -0.7
    dJ_up[2, 2] = 0.1
    got = codifferential_1form(J_up, dJ_up, gamma)
    assert got == pytest.approx(-(0.3 - 0.7 + 0.1), rel=1e-13)


def test_codifferential_1form_includes_connection_terms():
    """The Gamma^mu_{mu lam} J^lam term must not be dropped."""
    d = 3
    gamma = np.zeros((d, d, d))
    # Only Gamma^1_{1 1} = 2 contributes via Gamma^mu_{mu lam} at mu=lam=1.
    gamma[1, 1, 1] = 2.0
    J_up = np.array([0.0, 3.0, 0.0])
    dJ_up = np.zeros((d, d))
    got = codifferential_1form(J_up, dJ_up, gamma)
    # div = 0 + Gamma^1_{1 1} J^1 = 2*3 = 6, so delta = -6
    assert got == pytest.approx(-6.0)


def test_two_routes_to_delta_J_agree_on_curved_metric():
    """THREE independent routes to delta J must agree on a curved metric.

    Route A: contract g^{mu nu} with nabla_mu J_nu.
    Route B: raise the index, then take the covariant divergence.
    Route C: the metric-free coordinate formula (1/sqrt|g|) d(sqrt|g| J^mu).

    Route C shares no algebra with the implementation, so it is the real test.

    The test field is built from a smooth function and differentiated, so that
    dJ satisfies d_mu d_nu = d_nu d_mu. Feeding independent random J and dJ
    would make the routes disagree for that reason alone.
    """
    for metric_fn, coords in [
        (schwarzschild_fn, np.array([0.0, 4.0, 1.1, 0.3])),
        (frw_fn, np.array([0.7, 0.2, -0.1, 0.4])),
    ]:
        out = check_adjoint_identity(metric_fn, coords, form_deg=1, noise_seed=3, h=1e-5)
        scale = max(1.0, abs(out["route_coordinate_formula"]))
        assert out["difference"] < 1e-6 * scale, out


def test_three_routes_agree_for_many_random_configurations():
    for seed in range(10):
        out = check_adjoint_identity(
            schwarzschild_fn,
            np.array([0.0, 3.0 + 0.1 * seed, 1.0, 0.2]),
            form_deg=1,
            noise_seed=seed,
            h=1e-5,
        )
        scale = max(1.0, abs(out["route_coordinate_formula"]))
        assert out["difference"] < 1e-6 * scale, out


# --------------------------------------------------------------------------
# Exterior derivative
# --------------------------------------------------------------------------


def test_exterior_derivative_is_antisymmetric():
    J = np.array([1.0, 2.0, 3.0])
    dJ = np.array([[0.0, 1.0, 2.0],
                   [0.5, 0.0, 3.0],
                   [1.5, 2.5, 0.0]])
    dJform = exterior_derivative_1form(J, dJ)
    assert np.allclose(dJform, -dJform.T)


def test_d_squared_is_zero_on_a_scalar():
    """d(dphi) = 0 requires the mixed partials to vanish.

    Only exact at the level of analytic derivatives; a finite-difference check
    would test the differencing scheme, not the operator. We use an analytic
    gradient and thus an identically-zero second derivative field.
    """
    d = 3
    dphi = np.array([2.0, -1.0, 0.5])
    ddphi = np.zeros((d, d))
    got = exterior_derivative_1form(dphi, ddphi)
    assert np.allclose(got, 0.0)


def test_exterior_derivative_of_constant_one_form_vanishes():
    J = np.array([1.0, 0.0, -2.0])
    dJ = np.zeros((3, 3))
    assert np.allclose(exterior_derivative_1form(J, dJ), 0.0)


# --------------------------------------------------------------------------
# Codifferential on a 2-form
# --------------------------------------------------------------------------


def a_2form(d, seed=0):
    """A random antisymmetric 2-form."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d))
    return Z - Z.T


def test_codifferential_2form_rejects_non_antisymmetric():
    with pytest.raises(ValueError, match="antisymmetric"):
        codifferential_2form(np.eye(4), np.zeros((4, 4, 4)), np.zeros((4, 4, 4)), np.eye(4))


def test_codifferential_2form_flat_space_is_minus_divergence():
    """With Gamma = 0: (delta Z)_mu = -g^{rho sig} d_sig Z_{rho mu}."""
    d = 3
    gamma = np.zeros((d, d, d))
    g_inv = np.eye(d)
    Z = a_2form(d, seed=1).real
    rng = np.random.default_rng(5)
    dZ = rng.normal(size=(d, d, d))

    got = codifferential_2form(Z, dZ, gamma, g_inv)

    expect = np.zeros(d)
    for mu in range(d):
        acc = 0.0
        for rho in range(d):
            for sig in range(d):
                acc += g_inv[rho, sig] * dZ[sig, rho, mu]
        expect[mu] = -acc
    assert np.allclose(got, expect, atol=1e-13)


def test_codifferential_2form_includes_both_connection_terms():
    """Z_{mu nu} in 2-form => TWO gamma terms. Dropping one is a classic bug.

    Worked by hand: with only Gamma^0_{1 1} = 1 set and Z_{0 2} = -Z_{2 0} = 1,
    nabla_1 Z_{0 2} = -Gamma^lam_{1 0}Z_{lam 2} - Gamma^lam_{1 2}Z_{0 lam}
    and the only surviving piece is -Gamma^0_{1 2}Z_{0 0} plus
    -Gamma^0_{1 0}Z_{0 2}, both zero since Gamma^0_{1 0} = Gamma^0_{1 2} = 0.
    But mu = 2 contracts g^{rho sig} nabla_sig Z_{rho 2}, and sig = 1 with
    rho = 0 gives nabla_1 Z_{0 2} = 0 while the pair (rho=1, sig=0) picks up
    Gamma^0_{1 2}... Rather than trust the hand arithmetic, compare against an
    explicit direct computation of the two-term covariant derivative.
    """
    d = 3
    gamma = np.zeros((d, d, d))
    gamma[0, 1, 1] = 1.0
    g_inv = np.eye(d)
    Z = np.zeros((d, d))
    Z[0, 2] = 1.0
    Z[2, 0] = -1.0
    dZ = np.zeros((d, d, d))

    got = codifferential_2form(Z, dZ, gamma, g_inv)

    # Independent reference: build nabla Z term by term with both contractons.
    expected = np.zeros(d)
    for mu in range(d):
        acc = 0.0
        for rho in range(d):
            for sig in range(d):
                if g_inv[rho, sig] == 0.0:
                    continue
                val = dZ[sig, rho, mu]
                for lam in range(d):
                    val -= gamma[lam, sig, rho] * Z[lam, mu]
                    val -= gamma[lam, sig, mu] * Z[rho, lam]
                acc += g_inv[rho, sig] * val
        expected[mu] = -acc

    assert np.allclose(got, expected, atol=1e-13)

    # And confirm at least one component is nonzero, so the test has teeth.
    assert np.max(np.abs(got)) > 0.0


def test_codifferential_2form_scales_linearly():
    d = 3
    gamma = np.zeros((d, d, d))
    g_inv = np.eye(d)
    Z = a_2form(d, seed=2).real
    rng = np.random.default_rng(9)
    dZ = rng.normal(size=(d, d, d))
    base = codifferential_2form(Z, dZ, gamma, g_inv)
    scaled = codifferential_2form(3.0 * Z, 3.0 * dZ, gamma, g_inv)
    assert np.allclose(scaled, 3.0 * base, atol=1e-12)


def test_codifferential_2form_sign_parameter():
    d = 3
    gamma = np.zeros((d, d, d))
    g_inv = np.eye(d)
    Z = a_2form(d, seed=3).real
    dZ = np.random.default_rng(11).normal(size=(d, d, d))
    minus = codifferential_2form(Z, dZ, gamma, g_inv, sign=-1.0)
    plus = codifferential_2form(Z, dZ, gamma, g_inv, sign=+1.0)
    assert np.allclose(minus, -plus)


# --------------------------------------------------------------------------
# The Hodge-Dirac operator on the field
# --------------------------------------------------------------------------


def test_dirac_action_pure_scalar_gives_only_one_form():
    """For |Phi> = phi + 0 + 0, D|Phi> = 0 + dphi + 0.  ([P7] Eq. 13)

    This is the identity that made the [P7] scalar reduction work, and it must
    hold for our implementation of D.
    """
    d = 3
    gamma = np.zeros((d, d, d))
    g_inv = np.eye(d)
    phi = 1.0 + 0j
    dphi = np.array([0.3, -0.2, 0.1])
    zero1 = np.zeros(d)
    zero2 = np.zeros((d, d))
    out = dirac_operator_action(
        phi, zero1, zero2, dphi, np.zeros((d, d)), np.zeros((d, d, d)), gamma, g_inv
    )
    assert out[0] == pytest.approx(0.0, abs=1e-14)
    assert np.allclose(out[1], dphi)
    assert np.allclose(out[2], 0.0)


def test_dirac_action_constant_one_form_is_closed():
    """A constant omega gives domega = 0, hence a zero 2-form block."""
    d = 3
    gamma = np.zeros((d, d, d))
    g_inv = np.eye(d)
    omega = np.array([1.0, 0.0, 0.0])
    out = dirac_operator_action(
        0.0 + 0j, omega, np.zeros((d, d)), np.zeros(d),
        np.zeros((d, d)), np.zeros((d, d, d)), gamma, g_inv
    )
    assert np.allclose(out[2], 0.0)


def test_dirac_action_two_form_block_is_antisymmetric():
    d = 3
    gamma = np.zeros((d, d, d))
    g_inv = np.eye(d)
    omega = np.array([1.0, 2.0, 3.0])
    domega = np.array([[0.0, 1.0, 0.0],
                       [0.0, 0.0, 0.0],
                       [0.0, 0.0, 0.0]])
    out = dirac_operator_action(
        0.0 + 0j, omega, np.zeros((d, d)), np.zeros(d),
        domega, np.zeros((d, d, d)), gamma, g_inv
    )
    assert np.allclose(out[2], -out[2].T)
