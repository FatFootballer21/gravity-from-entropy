"""Regression guard for `scripts/audit_known_answers.py`.

The audit script is the executable form of the standing rule "run the method on
a case whose answer is already known". All sections A-G -- including Section G
(the contracted Bianchi identity `nabla.LHS = 0` at finite beta on all four
curved backgrounds, plus exact `D_munu = 0` on de Sitter) -- run here as part
of the test suite.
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
    audit.section_g()
    return list(audit._RESULTS)


def test_every_known_answer_check_passes(results):
    """Every check in sections A-G must pass."""
    failures = [(s, n, m, t) for s, ok, m, t, n in results if not ok]
    assert not failures, "failed checks:\n" + "\n".join(
        f"  {s}: {n}  measured {m:.3e}  tol {t:.0e}" for s, n, m, t in failures
    )
    assert len(results) >= 90, f"only {len(results)} checks ran; expected >= 90"


def test_the_audit_actually_exercises_several_backgrounds(results):
    """Guard against the audit silently skipping everything.

    Each section needs a background that has generated Christoffel tables. If the
    tables went missing the sections would print SKIP and still 'pass', so pin
    the count of checks that actually ran in each section.
    """
    per_section: dict[str, int] = {}
    for section, _, _, _, _ in results:
        per_section[section] = per_section.get(section, 0) + 1
    for section in ("A", "B", "C", "D", "E", "F", "G"):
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


def test_section_g_contracted_bianchi_and_desitter_D_checks_are_present(results):
    """Section G pins `nabla^mu LHS_{mu nu} = 0` at finite beta on every curved
    background and exact `D_{mu nu} = 0` on de Sitter."""
    g_checks = [(n, ok, m) for s, ok, m, _, n in results if s == "G"]
    div_checks = {n: m for n, ok, m in g_checks if "nabla.LHS = 0" in n and ok}
    for bg in ("schwarzschild", "frw-linear", "frw-powerlaw", "de-sitter"):
        matching = [m for n, m in div_checks.items() if n.startswith(bg)]
        assert matching, f"Section G nabla.LHS = 0 not checked on {bg}"
        assert max(matching) < 1e-8, f"{bg} nabla.LHS = {max(matching):.3e}"

    ds_D = [m for n, ok, m in g_checks if "D_munu = 0" in n and ok]
    assert len(ds_D) >= 3, f"expected >= 3 de Sitter D=0 checks, got {len(ds_D)}"
    assert max(ds_D) < 1e-10
