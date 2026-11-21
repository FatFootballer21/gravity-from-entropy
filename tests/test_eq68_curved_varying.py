"""Eq. (68) against an independent symbolic reference, on a curved background.

This is the test the earlier known answers could not provide. Each of them was
blind in one direction -- flat space exercises no connection, ``D = 0`` on de
Sitter holds because ``Theta`` is covariantly constant, and
``T = g_(2) => nabla nabla T = 0`` is blind *by construction* -- and between them
they were blind exactly where the residual lives: a **varying** field on a
**curved** background.

Here the field is an arbitrary non-constant perturbation on de Sitter, and the
eight terms of Eq. (68) are computed twice: once by the library, once by
differentiating the explicit perturbation symbolically. The library matches the
printed formulas to machine precision on all eight terms.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

import eq68_symbolic as E  # noqa: E402


def test_the_symbolic_reference_is_itself_validated():
    """`dcov` must satisfy the Riemann commutator for every slot signature.

    This is what caught the bug in this file's own machinery: upper slots used
    ``Gamma^lam_{a slot}`` where the first index must be the slot's own value, so
    the vector and mixed cases failed by 0.15 and 0.43 while the covector case
    passed at 1e-16. Without this check the disagreement would have been reported
    as a library bug.
    """
    worst = E.covariant_derivative_commutators_match_riemann()
    assert set(worst) == {(1,), (-1,), (1, -1)}
    for sig, err in worst.items():
        assert err < 1e-12, f"slot signature {sig}: commutator error {err:.3e}"


@pytest.mark.parametrize("name", E.TERM_NAMES)
def test_every_eq68_term_matches_on_a_curved_background_with_a_varying_field(name):
    # scalar terms come back as floats, tensor terms as arrays
    ref = np.asarray(E.reference_terms()[name], dtype=float)
    got = np.asarray(E.library_terms()[name], dtype=float)
    assert got.shape == ref.shape
    diff = float(np.max(np.abs(got - ref)))
    assert diff < 1e-12, f"{name}: library disagrees with the paper's formula by {diff:.3e}"


def test_the_curved_varying_check_is_not_vacuous():
    """Most terms must be nonzero, or the comparison above proves nothing.

    `commutator_G2` is exempt and that is expected, not a hole: the contracted
    commutator vanishes on this field for the same reason it vanishes on the
    physical Theta -- it is a symmetry of a field built from the metric and the
    Ricci tensor, not a duplicated term. That it *can* be nonzero is pinned
    separately (`test_sector_two_second_derivative_is_not_trivially_zero`,
    and 2.76e-2 for a random tensor on Schwarzschild).
    """
    ref = E.reference_terms()
    nonzero = [k for k in E.TERM_NAMES if k != "commutator_G2"]
    for k in nonzero:
        assert np.max(np.abs(ref[k])) > 1e-2, f"{k} is essentially zero ({np.max(np.abs(ref[k])):.1e})"
    assert np.max(np.abs(ref["commutator_G2"])) < 1e-12


def test_the_field_really_is_non_constant():
    """Guard against a perturbation whose second derivatives are all zero.

    If the perturbation were linear in the coordinates, every second covariant
    derivative in Eq. (68) would vanish and the test would pass trivially.
    """
    ref = E.reference_terms()
    assert np.max(np.abs(ref["hess_G0"])) > 1e-2   # sector 0 varies
    assert np.max(np.abs(ref["div2_G1"])) > 1e-2   # sector 1 varies
    assert np.max(np.abs(ref["term5"])) > 1e-2     # sector 2 varies


def test_D_is_linear_in_the_field_so_g_vs_theta_only_flips_the_sign():
    """Closes the "should D act on G rather than Theta?" lead.

    ``G = Theta^-1 = 2 I - Theta + O(beta^2)``, and every term of Eq. (68) is a
    second covariant derivative, so D is LINEAR in the field and annihilates the
    covariantly constant background: ``D(G) = -D(Theta)`` exactly.

    That means feeding G instead of Theta cannot reduce ``|nabla.LHS|`` by
    anything beyond O(beta^2) -- it flips the sign and leaves the magnitude
    alone. An earlier measurement of this appeared to improve the residual by 3x;
    it was an artifact of the way that experiment built the field.
    """
    from gfe.derivatives import frw_exact_powerlaw
    from gfe.jet import _jet_matrix, constant, curvature_jet, theta_jets
    from gfe.variations import D_tensor_terms, second_derivs_from_theta_jets

    em = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
    pt = np.array([2.0, 0.3, 0.2, 0.1])
    beta = 1e-2
    zero = {
        0: constant(0.0, 4),
        1: _jet_matrix(np.zeros((4, 4)), 4),
        2: _jet_matrix(np.zeros((4, 4, 4, 4)), 4),
    }
    curv = curvature_jet(em, pt)
    th = theta_jets(curv, zero, 1.0, beta)
    th0 = theta_jets(curv, zero, 1.0, 0.0)
    g = em.metric(pt)

    def d_of(t):
        sd = second_derivs_from_theta_jets(em, pt, t)
        total, _ = D_tensor_terms(None, sd, g)
        return np.asarray(total, dtype=float)

    d_theta = d_of(th)
    d_g = d_of(
        {
            0: 2 * th0[0] - th[0],
            1: 2 * th0[1] - th[1],
            "2_cov": 2 * th0["2_cov"] - th["2_cov"],
            2: th[2],
        }
    )

    assert np.max(np.abs(d_theta)) > 1e-4          # not vacuous
    assert np.max(np.abs(d_g + d_theta)) < 1e-12   # D(G) = -D(Theta) exactly
