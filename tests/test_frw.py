"""Gate C, part 1: the FRW reduction from [P3] arXiv:2510.22545.

Checks the five-mode flattened Lagrangian and its Legendre transform, which are
the algebraic content of the FRW thermodynamics. The dynamical content (modified
Friedmann equations, slow roll) from [P4] arXiv:2509.23987 comes in Phase 3.
"""

import numpy as np
import pytest

from gfe.backgrounds.frw import (
    FRW_DEGENERACY,
    frw_degeneracies,
    frw_internal_energy,
    frw_k_temperatures,
    frw_lagrangian,
    frw_metric,
)


def test_degeneracies_sum_to_field_space_dimension():
    """z_k = [1,1,3,3,3] sums to 11 = 1 + 4 + 6 at d=4."""
    assert frw_degeneracies().sum() == 11.0
    assert np.allclose(FRW_DEGENERACY, [1, 1, 3, 3, 3])


def test_metric_is_lorentzian_and_positive_scale_factor():
    g = frw_metric(2.0)
    assert np.linalg.det(g) < 0
    assert g[0, 0] == -1.0
    assert np.allclose(g[1:, 1:], 4.0 * np.eye(3))


def test_metric_rejects_nonpositive_scale_factor():
    with pytest.raises(ValueError, match="scale factor"):
        frw_metric(0.0)


def test_lagrangian_vanishes_at_identity():
    """u_k = 0 <=> G_k = 1 gives L = -sum z_k ln(1) = 0."""
    assert frw_lagrangian(np.zeros(5)) == pytest.approx(0.0, abs=1e-15)


def test_lagrangian_sign_for_small_positive_u():
    """L = -sum z_k ln(1-u_k); with 0 < u_k < 1 each term is positive."""
    u = np.full(5, 0.01)
    assert frw_lagrangian(u) > 0.0


def test_lagrangian_explicit_value():
    """Direct check of the weighted sum for unequal modes."""
    u = np.array([0.01, -0.02, 0.03, 0.0, -0.01])
    expect = -np.sum([1, 1, 3, 3, 3] * np.log1p(-u))
    assert frw_lagrangian(u) == pytest.approx(expect, rel=1e-13)


def test_lagrangian_rejects_u_ge_one():
    u = np.zeros(5)
    u[2] = 1.0
    with pytest.raises(ValueError, match="not positive"):
        frw_lagrangian(u)


def test_internal_energy_is_legendre_transform():
    """E = sum z_k [G_k - 1 - ln G_k] with G_k = 1/(1-u_k)  ([P3] Eq. 36-37).

    Also checks the stated relation E = sum z_k G_k u_k - L.
    """
    u = np.array([0.01, -0.02, 0.03, 0.005, -0.01])
    G = 1.0 / (1.0 - u)
    expect = np.sum(np.array([1, 1, 3, 3, 3]) * (G - 1.0 - np.log(G)))
    assert frw_internal_energy(u) == pytest.approx(expect, rel=1e-13)

    # Legendre form: E = sum z_k G_k u_k - L
    legendre = np.sum(np.array([1, 1, 3, 3, 3]) * G * u) - frw_lagrangian(u)
    assert frw_internal_energy(u) == pytest.approx(legendre, rel=1e-12)


def test_internal_energy_nonnegative():
    """G - 1 - ln G >= 0 for all G > 0, with equality only at G = 1.

    So E >= 0 always, which is what makes E = 2 beta Lambda_G consistent with
    Lambda_G >= 0 ([P1] Eq. 64).
    """
    rng = np.random.default_rng(0)
    for _ in range(50):
        u = rng.uniform(-0.5, 0.8, size=5)
        assert frw_internal_energy(u) >= -1e-14


def test_internal_energy_zero_at_identity():
    assert frw_internal_energy(np.zeros(5)) == pytest.approx(0.0, abs=1e-14)


def test_internal_energy_quadratic_in_small_u():
    """For small u, G - 1 - ln G ~ u^2/2, so E ~ (1/2) sum z_k u_k^2.

    Leading correction is O(u^3): at u=1e-3 that is ~1e-3 relative, so the
    tolerance is set where the expansion, not the arithmetic, allows.
    """
    eps = 1e-3
    u = np.full(5, eps)
    expect = 0.5 * eps**2 * 11.0
    assert frw_internal_energy(u) == pytest.approx(expect, rel=1e-2)


def test_temperatures_match_eq_44():
    """theta_k = G_k - 1 = u_k/(1-u_k)  ([P3] Eq. 44)."""
    u = np.array([0.02, -0.01, 0.1, 0.0, -0.05])
    theta = frw_k_temperatures(u)
    assert np.allclose(theta, u / (1.0 - u))
    assert np.allclose(theta, 1.0 / (1.0 - u) - 1.0)


def test_temperature_linear_in_small_u():
    """theta_k = u_k + O(u_k^2)  ([P3] Eq. 45)."""
    eps = 1e-6
    u = np.full(5, eps)
    assert np.allclose(frw_k_temperatures(u), eps, rtol=1e-5)


def test_temperatures_can_be_negative():
    """[P3]: theta_k may be positive *or* negative. Negative u must give negative."""
    u = np.full(5, -0.1)
    assert np.all(frw_k_temperatures(u) < 0.0)
