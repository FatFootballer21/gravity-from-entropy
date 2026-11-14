"""Gate B: Schwarzschild QRE obeys the area law.

Structural checks (see docs/validation.md §B.3):
  1. L(r) matches [P2] Eq. 34
  2. integrated S matches [P2] Eq. 37
  3. S linear in Rs for large Rs
  4. S -> 0 as Rs -> R0
The coefficient check is contested; see validation.md §B.1-B.2.
"""

from __future__ import annotations

__all__ = ["integrate_entropy", "run"]


def integrate_entropy(*args, **kwargs):
    raise NotImplementedError("Phase 2: numerical integration over the Schwarzschild volume")


def run(*args, **kwargs):
    raise NotImplementedError("Gate B: structural checks live in tests/ for now")
