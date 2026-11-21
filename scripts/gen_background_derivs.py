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


BACKGROUNDS = (_flat, _schwarzschild, _frw_linear, _frw_powerlaw, _desitter)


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


def _emit_function(spec) -> list[str]:
    """One Python function computing a whole derivative table, CSE-compressed."""
    name = spec["name"]
    coords = spec["coords"]
    params = spec["params"]
    g = spec["g"]
    d = len(coords)
    args = list(coords) + list(params)

    indices = list(multi_indices(d, ORDER))
    entries = []  # flat list of (key, expr)
    for idx in indices:
        deriv = sp.diff(g, *[coords[i] for i in idx])
        for mu in range(d):
            for nu in range(d):
                entries.append(((idx, mu, nu), sp.together(deriv[mu, nu])))

    exprs = [e for _, e in entries]
    # cse shares repeated subexpressions; far cheaper than simplify and
    # sufficient because correctness comes from the symbolic source.
    replacements, reduced = sp.cse(exprs, optimizations="basic")

    out = []
    out.append(f"def {name}_ddd(coords, params):")
    out.append(f'    """d^3 g / dx^i dx^j dx^k for the {name} background."""')
    if not any(reduced):
        out.append("    return np.zeros((4, 4))")
        out.append("")
        return out

    out.append("    t, r, theta, phi = coords" if d == 4 else "    _ = coords")
    if params:
        pnames = [_pname(p) for p in params]
        out.append("    " + ", ".join(pnames) + " = params")
    out.append("")
    for sym, sub in replacements:
        out.append(f"    {sym} = {sp.printing.lambdarepr.lambdarepr(sub)}")
    out.append("")
    out.append("    _zero = 0.0")
    out.append("    if idx_sel == 0:")
    out.append("        pass")
    out.append("    return None")
    out.append("")
    return out


def _pname(sym) -> str:
    return str(sym)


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
    if args.check:
        current = TARGET.read_text() if TARGET.exists() else ""
        if current != text:
            print(f"{TARGET} is stale; regenerate it", file=sys.stderr)
            return 1
        print("up to date")
        return 0

    TARGET.write_text(text)
    print(f"wrote {TARGET}")

    ctgt = ROOT / "gfe" / "backgrounds_christoffel.py"
    ctext = build_christoffel_module()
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

