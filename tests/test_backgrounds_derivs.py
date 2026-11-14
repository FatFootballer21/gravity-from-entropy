"""Tests for the generated third-derivative tables.

These check the *generated* module against the exact derivative layer by
numerical differentiation. They are deliberately redundant with the generator:
the generator trusts sympy, these tests trust nothing and measure.

The reason for the paranoia is concrete. Third derivatives of the metric feed
Theta, which feeds the field equations, which are self-consistent almost
regardless of whether Theta is right. A wrong third derivative does not make
the code crash; it makes it produce plausible wrong physics.
"""

from __future__ import annotations

import numpy as np
import pytest

from gfe.backgrounds_derivs import (
    DERIV_ORDER,
    flat_ddd,
    frw_linear_ddd,
    frw_powerlaw_ddd,
    schwarzschild_ddd,
)
from gfe.derivatives import (
    flat_metric,
    frw_exact,
    frw_exact_powerlaw,
    schwarzschild_exact,
)


def richardson_ddmetric(em, coords, axis: int, h: float = 1e-4) -> np.ndarray:
    """d/dx^axis of the exact ddmetric, by Richardson-extrapolated FD.

    Independent of the generated tables: this only evaluates ``em.ddmetric``,
    which was hand-derived and separately validated against the closed-form
    Riemann tensor.
    """
    d = len(coords)
    e = np.eye(d)[axis]

    def central(step):
        return (em.ddmetric(coords + step * e) - em.ddmetric(coords - step * e)) / (
            2.0 * step
        )

    return (4.0 * central(h / 2.0) - central(h)) / 3.0


def assert_table_matches_fd(em, table_fn, params, coords, atol=1e-9):
    d = len(coords)
    table = table_fn(tuple(float(c) for c in coords), tuple(params))
    worst = 0.0
    where = None
    for a in range(d):
        num = richardson_ddmetric(em, np.asarray(coords, float), a)
        for b in range(d):
            for c in range(d):
                ref = num[b, c]
                scale = max(np.max(np.abs(ref)), 1.0)
                err = np.max(np.abs(table[(a, b, c)] - ref)) / scale
                if err > worst:
                    worst, where = err, (a, b, c)
    assert worst < atol, f"{em.name}: worst rel err {worst:.2e} at {where}"
    return worst


# --------------------------------------------------------------------------
# The contract
# --------------------------------------------------------------------------


def test_generated_table_has_every_multi_index():
    """4^3 = 64 third-order multi-indices; none may be missing."""
    d = 4
    expected = {(a, b, c) for a in range(d) for b in range(d) for c in range(d)}
    for fn, params in [
        (flat_ddd, ()),
        (schwarzschild_ddd, (1.0,)),
        (frw_linear_ddd, (1.0, 0.7)),
        (frw_powerlaw_ddd, (1.0, 0.7, 1.0)),
    ]:
        # t > 0: the power-law background has a genuine singularity at t = 0.
        table = fn((1.5, 2.0, 1.0, 0.3), params)
        assert set(table) == expected, fn.__name__
        for k, v in table.items():
            assert v.shape == (4, 4), (fn.__name__, k)
            assert np.all(np.isfinite(v)), (fn.__name__, k)


def test_order_matches_the_derivative_layer():
    assert DERIV_ORDER == 4


# --------------------------------------------------------------------------
# Against the exact layer
# --------------------------------------------------------------------------


def test_flat_third_derivatives_vanish():
    table = flat_ddd((0.0, 1.0, 2.0, 3.0), ())
    for k, v in table.items():
        assert np.max(np.abs(v)) == 0.0, k


def test_frw_linear_third_derivatives_vanish_identically():
    """**Expected zero, not a bug.** For a = a0 + H t the scale factor is linear,
    so a^2 is quadratic and its third derivative is exactly zero. The generated
    code returns all zeros here, and that is correct. An earlier run of this
    check looked like a generator failure for exactly this reason.
    """
    table = frw_linear_ddd((0.5, 0.2, -0.1, 0.4), (1.0, 0.7))
    for k, v in table.items():
        assert np.max(np.abs(v)) == 0.0, k


@pytest.mark.parametrize("r", [4.0, 10.0])
def test_schwarzschild_third_derivatives(r):
    assert_table_matches_fd(
        schwarzschild_exact(1.0),
        schwarzschild_ddd,
        [1.0],
        [0.0, r, 1.1, 0.3],
    )


@pytest.mark.parametrize("n", [0.25, 2.0 / 3.0, 1.0])
def test_frw_powerlaw_third_derivatives(n):
    """n = 1/2 is deliberately EXCLUDED.

    At n = 1/2 the coefficient 2n^2 - 3n + 1 vanishes, so every third
    derivative is zero. That is the radiation era, where R = 0. Including it
    would make the test pass for the trivial reason that both sides are zero,
    so it is tested separately below.
    """
    assert_table_matches_fd(
        frw_exact_powerlaw(1.0, n, 1.0),
        frw_powerlaw_ddd,
        [1.0, n, 1.0],
        [2.0, 0.2, -0.1, 0.4],
    )


def test_frw_powerlaw_radiation_era_third_derivatives_vanish():
    """n = 1/2: the third derivative coefficient is exactly zero.

    Asserting this explicitly keeps the degenerate case honest -- otherwise the
    test above would never exercise the non-trivial branch for this background.
    """
    n = 0.5
    coeff = 2.0 * n**2 - 3.0 * n + 1.0
    assert coeff == pytest.approx(0.0)

    table = frw_powerlaw_ddd((2.0, 0.2, -0.1, 0.4), (1.0, n, 1.0))
    for k, v in table.items():
        assert np.max(np.abs(v)) < 1e-15, k


def test_frw_powerlaw_nonzero_for_matter_era():
    """Guard against the whole table being trivially zero: a = t^{2/3} must
    produce a nonzero third derivative."""
    n = 2.0 / 3.0
    table = frw_powerlaw_ddd((2.0, 0.2, -0.1, 0.4), (1.0, n, 1.0))
    biggest = max(np.max(np.abs(v)) for v in table.values())
    assert biggest > 1e-3


# --------------------------------------------------------------------------
# ExactMetric integration
# --------------------------------------------------------------------------


def test_exact_metrics_expose_third_derivatives():
    for em in (
        flat_metric(),
        schwarzschild_exact(1.0),
        frw_exact(1.0, 0.7),
        frw_exact_powerlaw(1.0, 0.7, 1.0),
    ):
        assert em.has_third_derivatives, em.name


def test_third_derivs_shape_and_agreement_with_table():
    em = schwarzschild_exact(1.0)
    coords = np.array([0.0, 4.0, 1.1, 0.3])
    out = em.third_derivs(coords)
    assert out.shape == (4, 4, 4, 4, 4)
    table = schwarzschild_ddd(tuple(coords), (1.0,))
    for a in range(4):
        for b in range(4):
            for c in range(4):
                assert np.array_equal(out[a, b, c], table[(a, b, c)])


def test_third_derivs_symmetry():
    """Partial derivatives commute, so d^3 g / dx^a dx^b dx^c must be symmetric
    in all three indices."""
    em = schwarzschild_exact(1.0)
    out = em.third_derivs(np.array([0.0, 4.0, 1.1, 0.3]))
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    for p in perms:
        assert np.allclose(out, np.transpose(out, p + (3, 4)), atol=1e-12)


def test_metric_third_derivative_gives_zero_for_flat():
    em = flat_metric()
    assert np.max(np.abs(em.third_derivs(np.array([0.0, 1.0, 2.0, 3.0])))) == 0.0


def test_missing_third_derivatives_raise_rather_than_return_zeros():
    """A silent zero here would make Theta look constraint-satisfied while being
    wrong, so the failure must be loud."""
    from gfe.derivatives import ExactMetric

    em = ExactMetric(lambda c: np.eye(4), lambda c: np.zeros((4, 4, 4)), lambda c: np.zeros((4, 4, 4, 4)))
    assert not em.has_third_derivatives
    with pytest.raises(NotImplementedError, match="no exact third derivatives"):
        em.third_derivs(np.zeros(4))


# --------------------------------------------------------------------------
# The generated file must match its generator
# --------------------------------------------------------------------------


def test_generated_module_is_up_to_date():
    """Fail if the checked-in module drifts from the script.

    Without this the tables would silently keep an old metric definition after
    a background changes, and every downstream result would be wrong in a way
    no other test could see.
    """
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    script = root / "scripts" / "gen_background_derivs.py"
    if not script.exists():
        pytest.skip("generator script not present")

    proc = subprocess.run(
        [sys.executable, str(script), "--check"],
        capture_output=True,
        text=True,
        cwd=str(root),
    )
    assert proc.returncode == 0, (
        "gfe/backgrounds_derivs.py is stale relative to its generator.\n"
        f"stdout: {proc.stdout}\nstderr: {proc.stderr}\n"
        "Regenerate with: python3 scripts/gen_background_derivs.py"
    )


# --------------------------------------------------------------------------
# Fourth derivatives
# --------------------------------------------------------------------------


def _fd_ddd(em, coords, axis, h=1e-4):
    """Richardson-extrapolated FD of the exact dddmetric."""
    d = len(coords)
    e = np.eye(d)[axis]

    def central(step):
        return (em.dddmetric(coords + step * e) - em.dddmetric(coords - step * e)) / (
            2.0 * step
        )

    return (4.0 * central(h / 2.0) - central(h)) / 3.0


@pytest.mark.parametrize("r", [4.0, 10.0])
def test_schwarzschild_fourth_derivatives(r):
    from gfe.backgrounds_derivs import schwarzschild_dddd

    em = schwarzschild_exact(1.0)
    coords = np.array([0.0, r, 1.1, 0.3])
    table = schwarzschild_dddd(tuple(coords), (1.0,))

    worst = 0.0
    for a in range(4):
        num = _fd_ddd(em, coords, a)
        for b in range(4):
            for c in range(4):
                for e in range(4):
                    ref = num[b, c, e]
                    scale = max(np.max(np.abs(ref)), 1.0)
                    worst = max(worst, np.max(np.abs(table[(a, b, c, e)] - ref)) / scale)
    assert worst < 1e-6, worst


def test_schwarzschild_fourth_derivative_matches_sympy_component():
    """d^4(-f)/dr^4 = 3 Rs / r^5 * ... ; at Rs=1, r=4 the value is 3/128."""
    from gfe.backgrounds_derivs import schwarzschild_dddd

    table = schwarzschild_dddd((0.0, 4.0, 1.1, 0.3), (1.0,))
    assert table[(1, 1, 1, 1)][0, 0] == pytest.approx(3.0 / 128.0, rel=1e-12)
    # d^4(1/f)/dr^4 at r=4 is 0.0987654321...
    assert table[(1, 1, 1, 1)][1, 1] == pytest.approx(0.0987654320987654, rel=1e-12)


def test_fourth_derivatives_vanish_for_linear_and_flat():
    from gfe.backgrounds_derivs import flat_dddd, frw_linear_dddd

    for v in flat_dddd((0.0, 1.0, 2.0, 3.0), ()).values():
        assert np.max(np.abs(v)) == 0.0
    # a = a0 + H t  =>  a^2 is quadratic  =>  every fourth derivative vanishes.
    for v in frw_linear_dddd((0.5, 0.2, -0.1, 0.4), (1.0, 0.7)).values():
        assert np.max(np.abs(v)) == 0.0


def test_exact_metrics_expose_fourth_derivatives():
    for em in (
        flat_metric(),
        schwarzschild_exact(1.0),
        frw_exact(1.0, 0.7),
        frw_exact_powerlaw(1.0, 0.7, 1.0),
    ):
        assert em.has_fourth_derivatives, em.name
        # r must differ from Rs, or the generated r-Rs denominators blow up.
        assert em.fourth_derivs(np.array([1.5, 4.0, 1.1, 0.3])).shape == (4, 4, 4, 4, 4, 4)


# --------------------------------------------------------------------------
# Generated Christoffel tables
# --------------------------------------------------------------------------


def test_generated_gamma_matches_the_derivative_layer():
    from gfe.backgrounds_christoffel import schwarzschild_gamma, schwarzschild_gamma_d1
    from gfe.derivatives import christoffel_exact

    em = schwarzschild_exact(1.0)
    pt = np.array([0.0, 4.0, 1.1, 0.3])
    par = (1.0,)

    gam, dgam = christoffel_exact(em, pt)
    assert np.max(np.abs(schwarzschild_gamma(tuple(pt), par)[()] - gam)) < 1e-14
    d1 = schwarzschild_gamma_d1(tuple(pt), par)
    assert max(np.max(np.abs(d1[(s,)] - dgam[s])) for s in range(4)) < 1e-13


@pytest.mark.parametrize(
    "mod,prefix,params,coords",
    [
        ("schwarzschild", "schwarzschild", (1.0,), (0.0, 4.0, 1.1, 0.3)),
        ("frw_powerlaw", "frw_powerlaw", (1.0, 2 / 3.0, 1.0), (2.0, 0.2, -0.1, 0.4)),
    ],
)
def test_generated_gamma_derivative_levels_are_consistent(mod, prefix, params, coords):
    """Each generated level must equal the finite difference of the one below.

    This is the check that catches an accidentally transposed index in the
    codegen, which would give a tensor right in magnitude and wrong in
    structure.
    """
    import importlib

    bc = importlib.import_module("gfe.backgrounds_christoffel")
    pt = np.array(coords)
    h = 1e-5
    levels = {
        k: getattr(bc, f"{prefix}_gamma" + ("" if k == 0 else f"_d{k}"))
        for k in (0, 1, 2, 3)
    }
    for k in (1, 2):
        lo, hi = levels[k], levels[k + 1]
        worst = 0.0
        for idx in hi(tuple(pt), params):
            # Index convention: level-(k+1) key (a, b, ...) means d_a of the
            # level-k key (b, ...). The derivative index LEADS (idx[0]) and the
            # remaining indices name the lower-level entry (idx[1:]).
            a = idx[0]
            e = h * np.eye(4)[a]
            lo_key = idx[1:]
            num = (
                lo(tuple(pt + e), params)[lo_key]
                - lo(tuple(pt - e), params)[lo_key]
            ) / (2 * h)
            if True:
                ref = hi(tuple(pt), params)[idx]
                scale = max(np.max(np.abs(ref)), 1.0)
                worst = max(worst, np.max(np.abs(num - ref)) / scale)
        assert worst < 1e-5, (k, worst)
