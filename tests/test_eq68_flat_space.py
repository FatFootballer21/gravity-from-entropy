"""Eq. (68) checked term by term on FLAT space, where every formula is exact.

Why flat space
--------------
On a flat background the Levi-Civita connection vanishes, so ``nabla = d`` and
every term of Eq. (68) becomes an ordinary partial-derivative expression with
explicit metric factors. That removes the two things that made the earlier
closed-form checks weak:

* no curvature is needed, so nothing can cancel "because the background is
  symmetric" -- the earlier ``T = g_(2) => nabla nabla T = 0`` test passed for
  *any* contraction, and so could not see an index-structure error at all;
* the metric is ``diag(-1, 1, 1, 1)``, so a missing factor of ``g_{mu tau}`` is
  a SIGN error in the time row rather than an O(1) rescaling that might hide
  inside a tolerance.

This test is what distinguished the terms of Eq. (68) the code gets exactly
right -- ``hess_G0``, ``box_G0``, ``divdiv_G1``, ``term5``, ``term6`` -- from
the two it did not: ``div2_G1``, which had been collapsed onto ``box_G1``, and
``box_G1``, which was the box of the MIXED tensor rather than the covariant one
Eq. (68) writes. See ``docs/validation.md`` I.6 and I.8.

The tensors below are deliberately generic quadratics in the coordinates with
ALL index positions populated. A sparse or symmetric choice is what let the
degeneracies hide: with ``x0*x1``-type components, ``eta^{ab}`` contractions
vanish identically and the test cannot fail.
"""

from __future__ import annotations

import numpy as np
import pytest

import gfe.jet as jet_module
from gfe.derivatives import flat_metric
from gfe.jet import Jet, _jet_from_object_array, _jet_matrix
from gfe.variations import second_derivs_from_theta_jets

D = 4
ETA = np.diag([-1.0, 1.0, 1.0, 1.0])
ETA_INV = np.linalg.inv(ETA)
X = np.array([0.7, 0.4, -0.3, 0.9])


def _quadratic_jet(c: float, p: int, q: int) -> Jet:
    """Exact jet, at X, of ``c * x_p * x_q``."""
    df = np.zeros(D)
    df[p] += c * X[q]
    df[q] += c * X[p]
    ddf = np.zeros((D, D))
    ddf[p, q] += c
    ddf[q, p] += c
    return Jet(c * X[p] * X[q], df, ddf)


def _tensor_jet(shape: tuple[int, ...], rng: np.random.Generator) -> Jet:
    grid = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        grid[idx] = _quadratic_jet(
            rng.uniform(-1.0, 1.0), rng.integers(0, D), rng.integers(0, D)
        )
    return _jet_from_object_array(grid)


@pytest.fixture
def flat_curvature(monkeypatch):
    """Give `second_derivs_from_theta_jets` a synthetic flat curvature.

    `curvature_jet` insists on generated Christoffel tables, which `flat_metric`
    does not have. `second_derivs_from_theta_jets` reads only `d`, `g` and
    `g_inv` from the curvature dict, so a constant jet pair is an exact stand-in,
    and `christoffel_exact` on flat returns identically zero on its own.
    """
    curv = {"d": D, "g": _jet_matrix(ETA, D), "g_inv": _jet_matrix(ETA_INV, D)}
    monkeypatch.setattr(jet_module, "curvature_jet", lambda em, coords: curv)


def _value(x) -> float:
    return float(np.asarray(x).reshape(-1)[0]) if np.ndim(x) else float(x)


def _mat(x) -> np.ndarray:
    return np.array([[_value(x[i, j]) for j in range(D)] for i in range(D)])


def _run(rng: np.random.Generator):
    # A scalar jet with a DIAGONAL quadratic, so that Box G_(0) = eta^{mn} d_m
    # d_n G_(0) cannot vanish by accident: with an off-diagonal x_p x_q term it
    # would, since eta is diagonal.
    T0 = _quadratic_jet(rng.uniform(-1.0, 1.0), 0, 0) + _quadratic_jet(
        rng.uniform(-1.0, 1.0), 1, 1
    )
    T1 = _tensor_jet((D, D), rng)
    T2 = _tensor_jet((D, D, D, D), rng)
    theta = {
        0: T0,
        1: T1,
        "2_cov": T2,
        2: _jet_matrix(np.zeros((D, D)), D),
    }
    sd = second_derivs_from_theta_jets(flat_metric(), X, theta)

    d0 = np.asarray(T0.ddf)                      # (mu, nu)
    # Jet puts the DERIVATIVE axes first, so `ddf` of a (1,1) tensor jet is
    # (a, b, i, j) and of a 4-tensor jet is (a, b, i, j, k, l). Transposing to
    # (component..., derivative...) is not cosmetic: the shapes differ in
    # general and a wrong order is a silent mis-contraction.
    d1 = np.transpose(np.asarray(T1.ddf), (2, 3, 0, 1))      # (i, j, a, b)
    d2 = np.transpose(np.asarray(T2.ddf), (2, 3, 4, 5, 0, 1))  # (i,j,k,l,a,b)

    expected = {}
    expected["hess_G0"] = d0
    expected["box_G0"] = np.einsum("mn,mn->", ETA_INV, d0)
    # div2_G1_{nu mu} = g^{rho a} d_a d_{(nu} [G_(1)]_{|rho| mu)}
    #                 = (1/2)(d_a d_nu [G_(1)]^a{}_mu + d_a d_mu [G_(1)]^a{}_nu)
    div2 = np.zeros((D, D))
    for nu in range(D):
        for mu in range(D):
            div2[nu, mu] = sum(d1[a, mu, a, nu] for a in range(D))
    expected["div2_G1"] = 0.5 * (div2 + div2.T)
    # box_G1_{mu nu} = eta^{rho sig} d_sig d_rho (eta_{mu tau} [G_(1)]^tau{}_nu)
    box1 = np.zeros((D, D))
    for mu in range(D):
        for nu in range(D):
            box1[mu, nu] = sum(
                ETA_INV[rho, sig] * ETA[mu, tau] * d1[tau, nu, sig, rho]
                for rho in range(D)
                for sig in range(D)
                for tau in range(D)
            )
    expected["box_G1"] = box1
    # divdiv_G1 = d_a d_b [G_(1)]^{ab} with only the SECOND slot raised:
    #   g^{rho a} g^{eta b} d_a d_b (g_{rho tau} [G_(1)]^tau{}_eta)
    #       = g^{eta b} d_a d_b [G_(1)]^a{}_eta
    expected["divdiv_G1"] = sum(
        ETA_INV[b, eta] * d1[a, eta, a, b]
        for a in range(D)
        for b in range(D)
        for eta in range(D)
    )
    # term5_{mu nu} = eta^{eta a} eta^{rho b} d_a d_b [G_(2)]_{mu rho nu eta}
    # term6_{mu nu} = eta^{rho a} eta^{eta b} d_a d_b [G_(2)]_{eta mu rho nu}
    t5 = np.zeros((D, D))
    t6 = np.zeros((D, D))
    for mu in range(D):
        for nu in range(D):
            for e in range(D):
                for r in range(D):
                    for a in range(D):
                        for b in range(D):
                            w = ETA_INV[e, a] * ETA_INV[r, b]
                            t5[mu, nu] += w * d2[mu, r, nu, e, a, b]
                            t6[mu, nu] += w * d2[e, mu, r, nu, a, b]
    expected["term5"] = t5
    expected["term6"] = t6
    return sd, expected


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_every_eq68_term_matches_its_flat_space_formula(flat_curvature, seed):
    rng = np.random.default_rng(seed)
    sd, expected = _run(rng)
    for name, want in expected.items():
        got = np.asarray(sd[name], dtype=float).reshape(want.shape)
        scale = max(1.0, float(np.max(np.abs(want))))
        assert np.max(np.abs(got - want)) < 1e-11 * scale, (
            f"{name}: got {got} want {want}"
        )


def test_div2_g1_and_box_g1_are_not_the_same_tensor(flat_curvature):
    """Eq. (68)'s term 2 has ONE free derivative index; term 3 is a box.

    They therefore cannot coincide, and a version of the code in which they do
    is wrong. This guards the specific defect that survived for a long time
    because both terms were built from the same symmetrised contraction.
    """
    rng = np.random.default_rng(11)
    sd, _ = _run(rng)
    div2 = np.asarray(sd["div2_G1"], dtype=float)
    box1 = np.asarray(sd["box_G1"], dtype=float)
    assert np.max(np.abs(div2 - box1)) > 1e-3


def test_the_flat_space_check_is_not_vacuous(flat_curvature):
    """Every term must be measurably nonzero, or the comparison proves nothing."""
    rng = np.random.default_rng(5)
    sd, expected = _run(rng)
    for name, want in expected.items():
        assert np.max(np.abs(want)) > 1e-3, f"{name} vanished: test is vacuous"
