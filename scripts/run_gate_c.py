#!/usr/bin/env python3
"""Run gate C and print the verdict.

Gate C: do GfE solutions approximate Friedmann cosmologies in the low-energy,
small-curvature limit?

Source: [A5] arXiv:2510.22545v5. See gfe/validate/friedmann.py for the method
and docs/validation.md for the recorded result.

The claim is tested structurally, against exact identities that [A5] states:
the omega_k table, the five curvature eigenvalues measured from exact
derivatives, the low-energy trace sum z_k u_k -> 3 beta R, positivity, the free
energy, and the O(H^4) rate at which L approaches 3 beta R.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from gfe.validate.friedmann import (
    DEGENERACY,
    FRW_COMPONENTS,
    curvature_omega,
    eigenvalues,
    exact_curvature_modes,
    lagrangian_from_u,
    low_energy_curvature_check,
    run,
    table_omega,
    where_omega,
)


def main() -> int:
    result = run()

    print("Gate C -- Friedmann recovery\n")

    print("[A5]'s omega_k table, from the coupling alpha/beta = 48 pi G:")
    print(f"  {'fluid':>10} {'k=0':>8}{'k=1':>8}{'k=2':>8}{'k=3':>8}{'k=4':>8}")
    for name in ("radiation", "dust", "vacuum"):
        w = FRW_COMPONENTS[name]["w"]
        got = where_omega(w)
        expected = table_omega(name)
        mark = "ok" if np.allclose(got, expected) else "MISMATCH"
        row = "".join(f"{v:>8.3f}" for v in got)
        print(f"  {name:>10} {row}   {mark}")
    rej = result["table"].get("_8pi_rejected", {})
    print(f"  discriminating (8 pi G must fail): {all(rej.values())}\n")

    print("The same five modes measured from EXACT derivatives (not formulas):")
    print(f"  {'fluid':>10} {'k=0':>10}{'k=1':>10}{'k=2':>10}{'k=3':>10}{'k=4':>10}")
    for name in ("radiation", "dust"):
        w = FRW_COMPONENTS[name]["w"]
        measured = exact_curvature_modes(w, t=2.0)
        expected = curvature_omega(w)
        row = "".join(f"{v:>10.4f}" for v in measured)
        mark = "ok" if np.allclose(measured, expected, atol=1e-7) else "MISMATCH"
        print(f"  {name:>10} {row}   {mark}")
    print()

    print("Low-energy limit: sum_k z_k u_k -> 3 beta R (the curvature sector):")
    print(f"  {'w':>8}{'sum z u':>16}{'3 beta R':>16}{'ratio':>12}")
    for w in (1.0 / 3.0, 0.0, -0.5):
        le = low_energy_curvature_check(w)
        print(
            f"  {w:>8.3f}{le['sum_z_u_curvature']:>16.8f}"
            f"{le['three_beta_R']:>16.8f}{le['ratio']:>12.8f}"
        )
    print("  (w=1/3 has R=0 identically: flat radiation FRW is conformally flat)\n")

    print("Rate at which L approaches 3 beta R, dust era, beta=1e-3:")
    print(f"  {'H':>10}{'L':>18}{'3 beta R':>18}{'|L-3bR|':>14}")
    for H in (0.5, 0.125, 0.03125):
        u = eigenvalues(H, 0.0, beta=1e-3)
        L = lagrangian_from_u(u)
        target = 3.0 * 1e-3 * 3.0 * H * H
        print(f"  {H:>10.4f}{L:>18.6e}{target:>18.6e}{abs(L - target):>14.3e}")
    conv = result["convergence"].get("dust", {})
    print(f"  measured slope of |L - 3 beta R| vs H: {conv.get('slope', float('nan')):.4f}")
    print("  (4 means the correction is O(H^4), i.e. second order in u)\n")

    print(f"PASSED: {result['passed']}")
    for problem in result["problems"]:
        print(f"  PROBLEM: {problem}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
