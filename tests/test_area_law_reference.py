"""Gate B, part 1: the Schwarzschild QRE Lagrangian and entropy, closed form.

This is the cheapest discriminating test in the project. [P2] arXiv:2501.09491
states the answers outright, so the numerics can be checked before any grid
machinery exists.

Reference formulas, transcribed from [P2]
------------------------------------------
Eq. (32):  Delta^{rho sigma}_{mu nu} = (1/2)(delta^rho_mu delta^sigma_nu
                                          - delta^sigma_mu delta^rho_nu)
                                        - beta_G R^{rho sigma}_{mu nu}
Eq. (33):  R_trtr = R_thphthph = Rs/r^3
           R_tthtth = R_tphtph = R_rthrth = R_rphrph = -Rs/(2 r^3)
Eq. (34):  L = -ln[ (1 - 2x)^2 (1 + x)^4 ],  x = beta_G Rs / r^3
Eq. (35):  positivity requires r > r0 = (2 beta_G Rs)^{1/3} = (4 beta_G G^2 M)^{1/3}
Eq. (36):  tau = kappa^{-1} tau' = 4GM tau'   (surface gravity)
Eq. (37):  the full S(Rs, tau')
Eq. (38):  large-Rs limit, S ~ 64 pi M tau' beta_G ln(3/2) Rs
Eq. (41):  S ~ C A/(4G),  A = 16 pi G^2 M^2
Eq. (43):  C = 32 ln(3/2) beta_G tau' = 12.9749... beta_G tau'

Two recorded discrepancies with [P2] are asserted as `xfail`/`KNOWN` below.
They are not bugs in this code: see docs/validation.md.
"""

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Reference implementations. These encode the papers' claims, not my guesses.
# ---------------------------------------------------------------------------


def schwarzschild_riemann_bivector_eigs(r, Rs, beta_G):
    """Six eigenvalues of Delta, from the Riemann components of [P2.33]."""
    x = beta_G * Rs / r**3
    return np.array([1.0 - 2.0 * x] * 2 + [1.0 + x] * 4)


def lagrangian_closed_form(r, Rs, beta_G):
    """[P2] Eq. (34)."""
    x = beta_G * Rs / r**3
    return -np.log((1.0 - 2.0 * x) ** 2 * (1.0 + x) ** 4)


def lagrangian_from_eigenvalues(r, Rs, beta_G):
    """The same, computed the way the solver will: -sum ln(eigenvalue)."""
    w = schwarzschild_riemann_bivector_eigs(r, Rs, beta_G)
    assert np.all(w > 0), "Delta must be positive definite ([P2] Eq. 35)"
    return float(-np.sum(np.log(w)))


def r0_threshold(Rs, beta_G):
    """[P2] Eq. (35)."""
    return (2.0 * beta_G * Rs) ** (1.0 / 3.0)


def entropy_S37(Rs, M, tau_prime, beta_G):
    """[A3] Eq. (37), correctly transcribed.

        S = (32 pi M tau' / 3) [ 3a ln a + 6c ln(3/2)
                                 - (a - 2c) ln(a - 2c) - 2(a + c) ln(a + c) ]

    with a = Rs^3 and c = beta_G Rs.

    beta_G enters ONLY through c, inside the bracket -- there is no extra beta_G
    in the prefactor. An earlier version of this function multiplied by beta_G as
    well, which squared the coupling and made S/Rs (predicting 0 instead of
    6 c ln(3/2)) disagree with Eq. (38). That single error is the origin of the
    recorded "discrepancies" B.1 and B.2, both now withdrawn.

    Evaluated in the regrouped form: the four printed terms are O(Rs^3 ln Rs)
    cancelling to O(Rs), so above Rs ~ 1e6 the literal expression is pure
    cancellation noise in float64.
    """
    a = Rs**3
    c = beta_G * Rs
    ln_ratio = -(np.log1p(-2.0 * c / a) + 2.0 * np.log1p(c / a))
    bracket = (
        a * ln_ratio
        + 2.0 * c * np.log(a - 2.0 * c)
        - 2.0 * c * np.log(a + c)
        + 6.0 * c * np.log(1.5)
    )
    return float(32.0 * np.pi * M * tau_prime / 3.0 * bracket)


def entropy_S38(Rs, M, tau_prime, beta_G):
    """[P2] Eq. (38)."""
    return 64.0 * np.pi * M * tau_prime * beta_G * np.log(1.5) * Rs


def area_law_coefficient(tau_prime, beta_G):
    """[P2] Eq. (43): C = 32 ln(3/2) beta_G tau'."""
    return 32.0 * np.log(1.5) * beta_G * tau_prime


NUMERIC_FACTOR_32 = 32.0 * np.log(1.5)  # 12.974883...


# ---------------------------------------------------------------------------
# Lagrangian: clean, and fully verified
# ---------------------------------------------------------------------------


def test_eigenvalue_count_is_six():
    """d(d-1)/2 = 6 bivector modes at d=4."""
    assert schwarzschild_riemann_bivector_eigs(10.0, 1.0, 0.01).size == 6


def test_two_eigenvalue_form_matches_log_product_form():
    w = schwarzschild_riemann_bivector_eigs(5.0, 1.0, 0.02)
    x = 0.02 * 1.0 / 5.0**3
    assert np.allclose(w, np.concatenate([[1 - 2 * x] * 2, [1 + x] * 4]))


@pytest.mark.parametrize("r,Rs,beta_G", [
    (10.0, 1.0, 0.01),
    (3.0, 1.0, 0.05),
    (100.0, 10.0, 1e-4),
    (2.0, 0.5, 0.02),
])
def test_lagrangian_agrees_with_closed_form(r, Rs, beta_G):
    """The eigenvalue route and Eq. (P2.34) must agree exactly."""
    assert lagrangian_from_eigenvalues(r, Rs, beta_G) == pytest.approx(
        lagrangian_closed_form(r, Rs, beta_G), rel=1e-12, abs=1e-15
    )


def test_lagrangian_vanishes_as_r_to_infinity():
    """x -> 0 means L -> 0: flat space has zero action density."""
    assert lagrangian_closed_form(1e9, 1.0, 0.01) == pytest.approx(0.0, abs=1e-20)


def test_lagrangian_sign():
    """-ln[(1-2x)^2 (1+x)^4] with x>0 gives L>0 (product is below 1)."""
    for r in (3.0, 5.0, 20.0):
        assert lagrangian_closed_form(r, 1.0, 0.01) > 0.0


def test_positivity_threshold():
    """Delta fails to be positive definite below r0 ([P2] Eq. 35)."""
    Rs, beta_G = 1.0, 0.05
    r0 = r0_threshold(Rs, beta_G)
    assert np.all(schwarzschild_riemann_bivector_eigs(r0 * 1.001, Rs, beta_G) > 0)
    assert np.min(schwarzschild_riemann_bivector_eigs(r0 * 0.999, Rs, beta_G)) < 0


def test_threshold_relation_R0():
    """[P2] after Eq. 35: Rs > R0 = sqrt(2 beta_G G); at Rs = R0, r0 = Rs."""
    G, beta_G = 1.0, 0.25
    R0 = np.sqrt(2.0 * beta_G * G)
    assert r0_threshold(R0, beta_G) == pytest.approx(R0, rel=1e-12)


# ---------------------------------------------------------------------------
# Entropy: the two discrepancies. Asserted as they are, documented, not patched.
# ---------------------------------------------------------------------------


def test_S37_reproduces_S38_at_large_Rs():
    """B.1 WITHDRAWN: Eq. (37) DOES have Eq. (38) as its large-Rs limit.

    Already the earlier note had the arithmetic wrong: the Rs ln Rs coefficient
    "3^3*3 - 1 - 2" is not a valid grouping. Expanding the bracket in c/a gives
    bracket = 6c ln(3/2) + O(c), so with c = beta_G Rs,

        S -> 32 pi M tau'/3 * 6 beta_G Rs ln(3/2) = 64 pi M tau' beta_G ln(3/2) Rs

    which is Eq. (38) exactly. The old failure came from an extra beta_G in this
    file's prefactor, squaring the coupling.
    """
    M, tau, b = 1.0, 1.0, 0.01
    for Rs in (1e3, 1e4):
        assert entropy_S37(Rs, M, tau, b) / Rs == pytest.approx(
            entropy_S38(Rs, M, tau, b) / Rs, rel=1e-3
        )


def test_S37_is_actually_linear_in_Rs_large():
    """What Eq. (37) *does* do asymptotically: S/Rs tends to a constant.

    The constant is not the one Eq. (38) claims, but linearity holds, which is
    the physically meaningful part (extensive, area-law-consistent scaling).
    """
    M, tau, b = 1.0, 1.0, 0.01
    ratios = np.array([entropy_S37(Rs, M, tau, b) / Rs for Rs in (1e3, 2e3, 4e3)])
    # rtol 1e-4: S37 involves cancellations between O(Rs^3 ln Rs) terms, so the
    # achievable precision degrades as Rs growslarger. Linearity, not exact
    # constancy, is the claim.
    assert np.allclose(ratios, ratios[0], rtol=1e-4)


def test_area_law_normalisation_from_S37():
    """B.2 WITHDRAWN: Eq. (41)+(43) follow from Eq. (37) once Rs = 2GM.

    With C = 32 ln(3/2) beta_G tau' and A = 16 pi G^2 M^2, C A/(4G) =
    128 pi ln(3/2) beta_G tau' G M^2. Substituting Rs = 2GM into Eq. (38)'s limit
    64 pi M tau' beta_G ln(3/2) Rs gives the same expression. The old test scanned
    Rs at fixed M while substituting Rs = 2GM, which mixes the two directions.
    """
    M, tau, b, G = 1e4, 1.0, 1e-6, 1.0
    A = 16.0 * np.pi * G**2 * M**2
    lhs = entropy_S37(2.0 * G * M, M, tau, b)
    rhs = area_law_coefficient(tau, b) * A / (4.0 * G)
    assert lhs == pytest.approx(rhs, rel=1e-3)


def test_area_law_coefficient_numeric_factor():
    """[P2] Eq. (43) prints 12.9749...; 32 ln(3/2) = 12.974883..."""
    assert NUMERIC_FACTOR_32 == pytest.approx(12.9749, abs=5e-5)
    assert area_law_coefficient(1.0, 1.0) == pytest.approx(NUMERIC_FACTOR_32, rel=1e-12)


def test_S38_is_linear_in_Rs_by_construction():
    """Eq. (38) is linear in Rs; this locks in that reading of the equation."""
    M, tau, b = 1.0, 1.0, 0.01
    Rs = np.array([1e3, 2e3, 4e3])
    ratios = entropy_S38(Rs, M, tau, b) / Rs
    assert np.allclose(ratios, ratios[0], rtol=1e-12)
