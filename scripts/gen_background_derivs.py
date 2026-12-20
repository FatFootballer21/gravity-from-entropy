"""Generate exact third-derivative tables for the background metrics.

Why generate instead of hand-derive
-----------------------------------
PLAN.md task 1.1b needs d(Theta). Theta depends on the curvature, which depends
on second derivatives of the metric, so d(Theta) needs THIRD derivatives of the
metric. Four backgrounds times 4^3 multi-indices times 16 entries is exactly the
kind of hand algebra that produces a silent factor of two three weeks later.

This repo already paid for that lesson: the sympy cross-check of dGamma found a
wrong Christoffel index, which gave a non-symmetric Ricci tensor and would have
been very hard to spot by eye.

So: derive symbolically, freeze the result into a plain-numpy module, and check
the frozen result against the symbolic source in the tests.

Usage
-----
    python3 scripts/gen_background_derivs.py            # write the module
    python3 scripts/gen_background_derivs.py --check     # non-zero exit if stale

The generated module needs no sympy at import time, so `gfe/` stays sympy-free.

Simplification
--------------
`sympy.simplify` is deliberately NOT applied per entry. It was measured at ~42
minutes for a 256-entry table here, and `lambdify` gives correct (if longer)
expressions without it. Uses `sp.cse` to share repeated subexpressions instead,
which is fast and helps a lot.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import sympy as sp

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "gfe" / "backgrounds_derivs.py"

ORDER = 4


# --------------------------------------------------------------------------
# Backgrounds, symbolically
# --------------------------------------------------------------------------


def _flat():
    t, x, y, z = sp.symbols("t x y z", real=True)
    return dict(
        name="flat",
        coords=[t, x, y, z],
        g=sp.diag(-1, 1, 1, 1),
        params=[],
    )


def _schwarzschild():
    t, r, th, ph = sp.symbols("t r theta phi", real=True)
    Rs = sp.Symbol("Rs", positive=True)
    f = 1 - Rs / r
    return dict(
        name="schwarzschild",
        coords=[t, r, th, ph],
        g=sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(th) ** 2),
        params=[Rs],
    )


def _frw_linear():
    t, x, y, z = sp.symbols("t x y z", real=True)
    a0 = sp.Symbol("a0", positive=True)
    Hc = sp.Symbol("H", positive=True)
    a = a0 + Hc * t
    return dict(
        name="frw_linear",
        coords=[t, x, y, z],
        g=sp.diag(-1, a**2, a**2, a**2),
        params=[a0, Hc],
    )


def _frw_powerlaw():
    t, x, y, z = sp.symbols("t x y z", positive=True)
    a0 = sp.Symbol("a0", positive=True)
    n = sp.Symbol("n", positive=True)
    t0 = sp.Symbol("t0", positive=True)
    a = a0 * (t / t0) ** n
    return dict(
        name="frw_powerlaw",
        coords=[t, x, y, z],
        g=sp.diag(-1, a**2, a**2, a**2),
        params=[a0, n, t0],
    )


def _desitter():
    """de Sitter in flat slicing, a(t) = a0 exp(H t).

    Worth generating in its own right, not just as another FRW: on de Sitter the
    curvature is CONSTANT, so Theta_(n) is proportional to the default n-form
    metric and is therefore covariantly constant. That makes D_{mu nu} vanish
    IDENTICALLY at every beta -- a closed-form known answer on a CURVED
    background, which flat space cannot provide and which the
    ``T = g_(2) => nabla nabla T = 0`` check only partly covers.
    """
    t, x, y, z = sp.symbols("t x y z", real=True)
    a0 = sp.Symbol("a0", positive=True)
    Hc = sp.Symbol("H", positive=True)
    a = a0 * sp.exp(Hc * t)
    return dict(
        name="desitter",
        coords=[t, x, y, z],
        g=sp.diag(-1, a**2, a**2, a**2),
        params=[a0, Hc],
    )


def _painleve_gullstrand():
    """Schwarzschild in Painleve-Gullstrand coordinates (non-diagonal g_01 != 0).

        ds^2 = -(1 - Rs/r) dt^2 + 2 sqrt(Rs/r) dt dr + dr^2 + r^2 dOmega^2

    Exact Ricci-flat metric with non-diagonal g_{mu nu}, non-diagonal g^{mu nu},
    and non-diagonal 2-form metric g_(2). Tests every metric-slot contraction
    with g_{mu nu} != 0 (mu != nu) while preserving the exact coordinate-invariant
    Schwarzschild checks (R_{mu nu} = 0, K = 12 Rs^2 / r^6, Lambda_G invariance,
    and nabla.LHS = 0 at finite beta).
    """
    t = sp.Symbol("t", real=True)
    r = sp.Symbol("r", positive=True)
    th, ph = sp.symbols("theta phi", real=True)
    Rs = sp.Symbol("Rs", positive=True)
    v = sp.sqrt(Rs / r)
    g = sp.Matrix([
        [-(1 - Rs / r), v, 0, 0],
        [v, 1, 0, 0],
        [0, 0, r**2, 0],
        [0, 0, 0, r**2 * sp.sin(th) ** 2],
    ])
    return dict(
        name="painleve_gullstrand",
        coords=[t, r, th, ph],
        g=g,
        params=[Rs],
    )


def _desitter_pg():
    """de Sitter in Painleve-Gullstrand coordinates (non-diagonal g_01 = -H r).

        ds^2 = -(1 - H^2 r^2) dt^2 - 2 H r dt dr + dr^2 + r^2 dOmega^2

    Maximally symmetric curved background with non-diagonal g_{mu nu},
    non-diagonal Ricci tensor R_{mu nu} = 3 H^2 g_{mu nu} != 0, and non-diagonal
    2-form metric g_(2). Tests Gate A (Tr X_(n) = 12 H^2), D_{mu nu} = 0 at
    every beta, Lambda_G coordinate invariance vs flat-sliced de Sitter, and
    nabla.LHS = 0 on a non-diagonal non-Ricci-flat metric.
    """
    t = sp.Symbol("t", real=True)
    r = sp.Symbol("r", positive=True)
    th, ph = sp.symbols("theta phi", real=True)
    Hc = sp.Symbol("H", positive=True)
    g = sp.Matrix([
        [-(1 - Hc**2 * r**2), -Hc * r, 0, 0],
        [-Hc * r, 1, 0, 0],
        [0, 0, r**2, 0],
        [0, 0, 0, r**2 * sp.sin(th) ** 2],
    ])
    return dict(
        name="desitter_pg",
        coords=[t, r, th, ph],
        g=g,
        params=[Hc],
    )


BACKGROUNDS = (
    _flat,
    _schwarzschild,
    _frw_linear,
    _frw_powerlaw,
    _desitter,
    _painleve_gullstrand,
    _desitter_pg,
)


def multi_indices(d: int, k: int):
    if k == 0:
        yield ()
        return
    for i in range(d):
        for rest in multi_indices(d, k - 1):
            yield (i,) + rest


# --------------------------------------------------------------------------
# Emission
# --------------------------------------------------------------------------


def build_module() -> str:
    """Emit a module with one function per background, returning a table."""
    lines = [
        '"""Generated by scripts/gen_background_derivs.py -- do not edit by hand.',
        "",
        "Exact third partial derivatives of the background metrics, used by",
        "gfe/derivatives.py to differentiate the G-field constraint (PLAN.md 1.1b).",
        "",
        "Each generated function returns a dict mapping a 3-tuple of coordinate",
        "indices to the (4,4) array d^3 g / dx^a dx^b dx^c at one point.",
        "",
        "Regenerate:  python3 scripts/gen_background_derivs.py",
        "Verify:      python3 scripts/gen_background_derivs.py --check",
        "",
        "The formulas were differentiated symbolically from the metric itself by",
        "the script, so they carry the same authority as the metric definitions.",
        "No sympy is imported at runtime.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "import math",
        "from math import sqrt",
        "",
        "import numpy as np",
        "",
        "DERIV_ORDER = 4",
        "",
    ]

    for factory in BACKGROUNDS:
        for order, suffix, label in ((3, "ddd", "third"), (4, "dddd", "fourth")):
            spec = factory()
            d = len(spec["coords"])
            params = spec["params"]
            indices = list(multi_indices(d, order))

            lines.append("")
            lines.append(f"def {spec['name']}_{suffix}(coords, params):")
            lines.append(
                f'    """d^{order} g for the {spec["name"]} background ({label} partial derivatives)."""'
            )
            lines.append("    t, r, theta, phi = coords")

            all_exprs = []
            for idx in indices:
                deriv = sp.diff(spec["g"], *[spec["coords"][i] for i in idx])
                for mu in range(d):
                    for nu in range(d):
                        all_exprs.append(sp.together(deriv[mu, nu]))

            if all(e == 0 for e in all_exprs):
                lines.append(
                    f"    return {{idx: np.zeros((4, 4)) for idx in _INDICES_{order}}}"
                )
                lines.append("")
                continue

            if params:
                pn = [str(p) for p in params]
                rhs = "params[0]" if len(pn) == 1 else "params"
                lines.append("    " + ", ".join(pn) + " = " + rhs)

            replacements, reduced = sp.cse(all_exprs, optimizations="basic")
            if replacements:
                lines.append("")
                for sym, sub in replacements:
                    lines.append(f"    {sym} = {sp.printing.lambdarepr.lambdarepr(sub)}")

            lines.append("")
            lines.append("    out = {}")
            pos = 0
            for idx in indices:
                vals = []
                for _ in range(d * d):
                    e = reduced[pos]
                    pos += 1
                    vals.append(
                        "0.0"
                        if e == 0
                        else f"float({sp.printing.lambdarepr.lambdarepr(e)})"
                    )
                lines.append(
                    f"    out[{idx}] = np.array([{', '.join(vals)}]).reshape(4, 4)"
                )
            lines.append("    return out")
            lines.append("")

    lines.append("")
    for order in (3, 4):
        lines.append(f"_INDICES_{order} = [")
        for idx in multi_indices(4, order):
            lines.append(f"    {idx},")
        lines.append("]")
        lines.append("")

    lines.append("_TABLES = {}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    text = build_module()
    ctgt = ROOT / "gfe" / "backgrounds_christoffel.py"
    ctext = build_christoffel_module()
    if args.check:
        stale = []
        if (TARGET.read_text() if TARGET.exists() else "") != text:
            stale.append(str(TARGET))
        if (ctgt.read_text() if ctgt.exists() else "") != ctext:
            stale.append(str(ctgt))
        if stale:
            print(f"{', '.join(stale)} stale; regenerate", file=sys.stderr)
            return 1
        print("up to date")
        return 0

    TARGET.write_text(text)
    print(f"wrote {TARGET}")

    ctgt.write_text(ctext)
    print(f"wrote {ctgt}")
    return 0



# --------------------------------------------------------------------------
# Christoffel symbols and their derivatives, generated
# --------------------------------------------------------------------------

CHRISTOFFEL_ORDERS = (2, 3)


def build_christoffel_module() -> str:
    """Generate Gamma^(k) for k = 0..3, symbolically, per background.

    Hand-deriving d^3 Gamma is exactly the kind of algebra PLAN.md 1.1b chose
    codegen to avoid: it is 4^4 index combinations times three metric-derivative
    levels, and a single transposed index produces a tensor that is right in
    magnitude and wrong in structure.

    Each function returns a dict keyed by the tuple of derivative indices,
    mapping to the (d,d,d) array d^k Gamma^lam_{mu nu}.
    """
    lines = [
        '"""Generated by scripts/gen_background_derivs.py -- do not edit by hand.',
        "",
        "Christoffel symbols and their partial derivatives, differentiated",
        "symbolically from each background metric.",
        "",
        "Keyed by a tuple of coordinate indices; each value has shape (4,4,4)",
        "with layout [lam, mu, nu].",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "import math",
        "from math import sqrt",
        "",
        "import numpy as np",
        "",
        "CHRISTOFFEL_ORDERS = (2, 3)",
        "",
    ]

    for factory in BACKGROUNDS:
        spec = factory()
        coords = spec["coords"]
        params = spec["params"]
        g = spec["g"]
        d = len(coords)

        g_inv = g.inv()
        dg = [[[sp.diff(g[m, n], coords[s]) for n in range(d)] for m in range(d)] for s in range(d)]

        gamma = [[[None] * d for _ in range(d)] for _ in range(d)]
        for lam in range(d):
            for mu in range(d):
                for nu in range(d):
                    acc = 0
                    for s in range(d):
                        acc += g_inv[lam, s] * (dg[mu][s][nu] + dg[nu][s][mu] - dg[s][mu][nu])
                    gamma[lam][mu][nu] = sp.together(sp.Rational(1, 2) * acc)

        for order in (0, 1, 2, 3):
            fname = f"{spec['name']}_gamma" + ("" if order == 0 else f"_d{order}")
            lines.append("")
            lines.append(f"def {fname}(coords, params):")
            lines.append(f'    """d^{order} Gamma for the {spec["name"]} background."""')
            lines.append("    t, r, theta, phi = coords")

            indices = [()] if order == 0 else list(multi_indices(d, order))
            all_exprs = []
            for idx in indices:
                for lam in range(d):
                    for mu in range(d):
                        for nu in range(d):
                            e = gamma[lam][mu][nu]
                            if idx:
                                e = sp.diff(e, *[coords[i] for i in idx])
                            all_exprs.append(sp.together(e))

            if all(e == 0 for e in all_exprs):
                lines.append(
                    f"    return {{idx: np.zeros((4,4,4)) for idx in _CIND_{order}}}"
                )
                lines.append("")
                continue

            if params:
                pn = [str(p) for p in params]
                rhs = "params[0]" if len(pn) == 1 else "params"
                lines.append("    " + ", ".join(pn) + " = " + rhs)

            reps, red = sp.cse(all_exprs, optimizations="basic")
            if reps:
                lines.append("")
                for sym, sub in reps:
                    lines.append(f"    {sym} = {sp.printing.lambdarepr.lambdarepr(sub)}")

            lines.append("")
            lines.append("    out = {}")
            pos = 0
            per = d * d * d
            for idx in indices:
                vals = []
                for _ in range(per):
                    e = red[pos]
                    pos += 1
                    vals.append("0.0" if e == 0 else f"float({sp.printing.lambdarepr.lambdarepr(e)})")
                lines.append(f"    out[{idx}] = np.array([{', '.join(vals)}]).reshape(4,4,4)")
            lines.append("    return out")
            lines.append("")

    for order in (0, 1, 2, 3):
        lines.append(f"_CIND_{order} = [")
        if order == 0:
            lines.append("    (),")
        else:
            for idx in multi_indices(4, order):
                lines.append(f"    {idx},")
        lines.append("]")
        lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())

