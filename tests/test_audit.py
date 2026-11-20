"""Regression guard for `scripts/audit_known_answers.py`.

The audit script is the executable form of the standing rule "run the method on
a case whose answer is already known". Sections A-F are fast (~5 s) and every
check in them has a closed-form or identity-based answer, so they belong in the
test suite. Section G (divergence of the full field equation) is deliberately
NOT included: it takes ~30 s and it currently reports an unexplained O(beta)
residual, which is tracked in docs/validation.md I.3 rather than asserted here.
Run `python3 scripts/audit_known_answers.py` to see it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import audit_known_answers as audit  # noqa: E402


@pytest.fixture(scope="module")
def results():
    audit._RESULTS.clear()
    audit.section_a()
    audit.section_b()
    audit.section_c()
    audit.section_d()
    audit.section_e()
    audit.section_f()
    return list(audit._RESULTS)


def test_every_known_answer_check_passes(results):
    """Every check in sections A-F must pass."""
    failures = [(s, n, m, t) for s, ok, m, t, n in results if not ok]
    assert not failures, "failed checks:\n" + "\n".join(
        f"  {s}: {n}  measured {m:.3e}  tol {t:.0e}" for s, n, m, t in failures
    )
    assert len(results) >= 70, f"only {len(results)} checks ran; expected >= 70"


def test_the_audit_actually_exercises_several_backgrounds(results):
    """Guard against the audit silently skipping everything.

    Each section needs a background that has generated Christoffel tables. If the
    tables went missing the sections would print SKIP and still 'pass', so pin
    the count of checks that actually ran in each section.
    """
    per_section: dict[str, int] = {}
    for section, _, _, _, _ in results:
        per_section[section] = per_section.get(section, 0) + 1
    for section in ("A", "B", "C", "D", "E", "F"):
        assert per_section.get(section, 0) >= 4, (
            f"section {section} ran {per_section.get(section, 0)} checks, expected >= 4"
        )


def test_metric_compatibility_is_measured_not_assumed(results):
    """`nabla_mu g = 0` is the check most likely to be vacuous.

    It holds identically only if both metric and connection are right, and it is
    trivially satisfied on flat space. Require the non-flat backgrounds and a
    tight deviation, so a wrong einsum free index cannot hide.
    """
    names = [n for s, ok, _, _, n in results if s == "A" and ok]
    for bg in ("schwarzschild", "frw-linear", "frw-powerlaw", "de-sitter"):
        assert bg in names, f"metric compatibility not checked on {bg}"
    devs = [m for s, ok, m, _, n in results if s == "A" and n in
            ("schwarzschild", "frw-linear", "frw-powerlaw", "de-sitter")]
    assert max(devs) < 1e-9


def test_commutator_and_metric_hessian_checks_are_present(results):
    """Sections B and C are the ones that caught the missing d(Gamma).

    Keep them pinned: if a future refactor drops them, the exact bug they found
    becomes invisible again.
    """
    names = [n for _, _, _, _, n in results]
    assert any("commutator = curvature" in n for n in names)
    assert any("nabla nabla g = 0" in n for n in names)
    commutator = [m for s, _, m, _, n in results if s == "B"]
    assert max(commutator) < 1e-9
