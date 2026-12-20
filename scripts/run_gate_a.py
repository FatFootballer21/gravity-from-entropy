#!/usr/bin/env python3
"""Run gate A and print the verdict.

Gate A: does the GQRE action reduce to 3 beta R at leading order, so that the
field equations become Einstein's with the right Newton constant?

See gfe/validate/gr_limit.py for the method and docs/validation.md for the
recorded result. Gate A PASSES: all three sectors contribute R and L = 3 beta R
to 1e-9 (the earlier Finding A.1 was a wrong-slot bug in our 2-form metric and
is withdrawn).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from gfe.validate.gr_limit import run


def main() -> int:
    result = run()

    print("Gate A -- GR limit\n")
    print(f"{'background':<16}{'R':>12}{'Tr0/R':>10}{'Tr1/R':>10}{'Theta2/R':>12}")
    for label, s in result["sectors"].items():
        print(
            f"{label:<16}{s['R']:>12.6f}"
            f"{s['trace_0'] / s['R']:>10.6f}"
            f"{s['trace_1'] / s['R']:>10.6f}"
            f"{s['theta2_ratio_to_R']:>12.6f}"
        )

    print()
    print(f"sectors 0,1 give exactly R : {result['sectors_0_1_agree_with_R']}")
    print(f"sector 2 gives R           : {result['sector_2_agrees_with_R']}")
    print(f"L linear in beta           : {result['linear_in_beta']}"
          f"  (slope {result['slope']['slope']:.6f})")
    print(f"L = 3 beta R               : {result['lagrangian_coefficient']:.9f}"
          f" x (target 1.0)")
    fe = result["field_equation"]
    print(f"Eq. (66)-(68) -> 3 G_munu  : {result['field_equation_reduces_to_gr']}"
          f"  (slope {fe['slope']:.4f}, rel_err {fe['smallest_beta_rel_error']:.3e},"
          f" Lambda_G {fe['smallest_beta_lambda_G']:.3e})")

    print()
    print(f"PASSED: {result['passed']}")
    if not result["passed"]:
        print(f"  {result['finding_A1']}")
        print("  See docs/validation.md Finding A.1.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
