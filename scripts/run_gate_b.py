#!/usr/bin/env python3
"""Run gate B and print the verdict.

Gate B: does the Schwarzschild QRE obey the area law S = C A/(4G)?

See gfe/validate/area_law.py for the method and docs/validation.md for the
recorded result. Gate B passes. Note it tests the SCALING only: the absolute
magnitude is fixed by the free normalisation tau', and S > 0 is not a
requirement of the theory (see docs/formalism.md §7 item 7).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from gfe.validate.area_law import R0, closed_form, entropy, run


def main() -> int:
    result = run()

    print("Gate B -- Schwarzschild area law\n")
    for label, block in result["results"].items():
        print(f"{label}   C = 32 ln(3/2) beta tau' = {block['C_expected']:.6f}")
        print(f"  {'M':>8}{'Rs':>10}{'S':>18}{'S / (C A/4G)':>16}")
        for row in block["rows"]:
            print(
                f"  {row['M']:>8.0f}{row['Rs']:>10.1f}"
                f"{row['S']:>18.6f}{row['ratio_to_area_law']:>16.9f}"
            )
        print(f"  doubling M scales S by : {block['doubling_ratio']:.7f}  (expect 4)")
        print(f"  S -> 0 as Rs -> R_0    : {block['vanishing_at_boundary']}")
        print()

    # Independent cross-check against [A3] Eq. 37, transcribed verbatim.
    print("Cross-check of the numerical integral against [A3] Eq. 37:")
    print(f"  {'M':>8}{'numeric S':>18}{'closed form':>18}{'rel':>12}")
    for M in (50.0, 100.0, 200.0):
        beta = 0.01
        R_s = 2.0 * M
        num = entropy(R_s, M, beta)
        clo = closed_form(R_s, M, beta)
        print(f"  {M:>8.0f}{num:>18.6f}{clo:>18.6f}{abs(num - clo) / abs(clo):>12.2e}")

    print()
    print(f"PASSED: {result['passed']}")
    if not result["passed"]:
        print("  see docs/validation.md Gate B")
    return 0


if __name__ == "__main__":
    sys.exit(main())
