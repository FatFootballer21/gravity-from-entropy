"""de Sitter: the one background where Eq. (68)'s ``D_munu`` has a closed form.

Constant curvature makes ``Theta_(n)`` proportional to the default ``n``-form
metric, hence **covariantly constant**, and every term of Eq. (68) is a second
covariant derivative of ``Theta``. So ``D_{munu} = 0`` identically, at every
``beta``, with no approximation anywhere.

Why this background is worth shipping a table for
-------------------------------------------------
The other closed-form checks cannot see an index-structure error:

* flat space gives ``D = 0`` too, but for the trivial reason, and it exercises no
  connection at all;
* the ``T = g_(2) => nabla nabla T = 0`` check (``tests/test_variations.py``) is
  blind by construction -- *every* contraction of a covariantly constant tensor
  vanishes, right or wrong, so it passed while ``term5``/``term6`` were missing a
  metric factor.

de Sitter is curved, has ``R = 12H^2 != 0``, ``Lambda_G != 0`` and a connection
that varies from point to point, and still has a specified answer. That
combination is what makes it the strongest known-answer test available here.
"""

from __future__ import annotations

import numpy as np
import pytest

from gfe.derivatives import (
    christoffel_exact,
    desitter_exact,
    ricci_exact,
    ricci_scalar_exact,
    riemann_exact,
)
from gfe.jet import _jet_matrix, constant, curvature_jet, theta_jets
from gfe.variations import D_tensor_terms, second_derivs_from_theta_jets

D = 4
H = 0.7


@pytest.fixture(scope="module")
def ds():
    em = desitter_exact(H=H, a0=1.0)
    return em, np.array([0.3, 0.4, -0.2, 0.7])


def _zero_matter():
    return {
        0: constant(0.0, D),
        1: _jet_matrix(np.zeros((D, D)), D),
        2: _jet_matrix(np.zeros((D, D, D, D)), D),
    }


def test_de_sitter_closed_forms(ds):
    """R = 12H^2, R_munu = 3H^2 g, R_munurs = H^2(g g - g g), K = 24H^4."""
    em, pt = ds
    g = em.metric(pt)
    g_inv = np.linalg.inv(g)

    assert ricci_scalar_exact(em, pt) == pytest.approx(12.0 * H * H, abs=1e-12)
    assert np.max(np.abs(ricci_exact(em, pt) - 3.0 * H * H * g)) < 1e-12

    riemann = riemann_exact(em, pt)  # R^a_{bcd}
    cov = np.einsum("ma,abcd->mbcd", g, riemann)
    target = H * H * (
        np.einsum("mr,ns->mnrs", g, g) - np.einsum("ms,nr->mnrs", g, g)
    )
    assert np.max(np.abs(cov - target)) < 1e-12

    up = np.einsum("ma,nb,rc,sd,mnrs->abcd", g_inv, g_inv, g_inv, g_inv, cov)
    assert np.einsum("abcd,abcd->", cov, up) == pytest.approx(24.0 * H**4, abs=1e-12)


@pytest.mark.parametrize("beta", [1e-4, 1e-2, 5e-2])
def test_D_munu_vanishes_identically_on_de_sitter(ds, beta):
    """The known answer: D_{munu} = 0 at every beta, on a curved background."""
    em, pt = ds
    curv = curvature_jet(em, pt)
    theta = theta_jets(curv, _zero_matter(), 1.0, beta)
    sd = second_derivs_from_theta_jets(em, pt, theta)
    dten, _ = D_tensor_terms(None, sd, em.metric(pt))
    assert np.max(np.abs(dten)) < 1e-10


def test_the_de_sitter_check_is_not_vacuous():
    """Guard: the same code must give a NONZERO D where it should.

    Without this, a pipeline that silently returned zeros would 'pass' the
    de Sitter test above.
    """
    from gfe.derivatives import frw_exact_powerlaw

    em = frw_exact_powerlaw(1.0, 2.0 / 3.0, 1.0)
    pt = np.array([2.0, 0.3, 0.2, 0.1])
    curv = curvature_jet(em, pt)
    theta = theta_jets(curv, _zero_matter(), 1.0, 1e-2)
    sd = second_derivs_from_theta_jets(em, pt, theta)
    dten, _ = D_tensor_terms(None, sd, em.metric(pt))
    assert np.max(np.abs(dten)) > 1e-4


def test_de_sitter_dchristoffel_matches_finite_differences(ds):
    """The generated d(Gamma) table agrees with an FD of the Gamma table.

    This compares TWO generated tables that were produced by different symbolic
    routes (Gamma differentiated once, versus Gamma evaluated twice), so it is a
    genuine independence check on the codegen rather than a tautology.
    """
    em, pt = ds
    _, dgamma = christoffel_exact(em, pt)
    h = 1e-5
    for s in range(D):
        e = np.zeros(D)
        e[s] = h
        fd = (
            christoffel_exact(em, pt + e)[0] - christoffel_exact(em, pt - e)[0]
        ) / (2.0 * h)
        assert np.max(np.abs(fd - dgamma[s])) < 1e-6
        if s == 0:
            # In flat slicing Gamma depends on t alone, so d_s Gamma vanishes
            # identically for spatial s. Only the time direction is non-vacuous.
            assert np.max(np.abs(dgamma[s])) > 1e-3
