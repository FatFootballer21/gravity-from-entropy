"""Gate A: the low-coupling limit must reproduce Einstein-Hilbert with Lambda=0.

Target: L -> 3 beta R at leading order in alpha, beta (P1.45); equations reduce
to R_{mu nu} - (1/2) R g_{mu nu} = 8 pi G T_{mu nu}.

STATUS: blocked on docs/formalism.md §7 open item 3 (beta <-> G_N matching).
"""

from __future__ import annotations

__all__ = ["run"]


def run(*args, **kwargs):
    raise NotImplementedError("Gate A: blocked on beta <-> G_N matching (open item 3)")
