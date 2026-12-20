# GfE — Gravity from Entropy (numerical)

Numerical solver for G. Bianconi's **Gravity from Entropy (GfE)** theory of
quantum gravity: gravity derived from the Geometric Quantum Relative Entropy
(GQRE) between the spacetime metric and the metric induced by matter + curvature.

This repository implements the GQRE action and the modified field equations
numerically, and validates them against three reference results.

## Status

**Gates A, B, and C all PASS; Phase 3 Rungs 1–3 and Phase 3.1 (`gfe/simulate.py`) DONE (contracted Bianchi `∇·LHS = 0`, 4D dressed-matter Noether identity, on-shell FRW `(00)+(ij)` solver, dynamical order-reduced FRW simulator tracking `Λ_G(t)`, `w_eff(t)`, `w_Λ(t)`, `E_00(t)`).**

- Formalism specification: [docs/formalism.md](docs/formalism.md) (all convention open items resolved).
- Validation & audit record: [docs/validation.md](docs/validation.md) (Gates A–C, finite-$\beta$ checks, and the full known-answer audit).
- Forward plan: [PLAN.md](PLAN.md).
- Test suite: **427 passed, 0 xfailed**; known-answer audit: **90/90 passed** (all sections A–G enforced in `tests/test_audit.py`).

## Scope of v1

In scope:

- the GQRE action, evaluated numerically for a given metric + matter config;
- the modified field equations (Eq. 66–68), with exact order-2 Taylor jets (`gfe/jet.py`) and symbolically generated background derivative/Christoffel tables;
- validation gates: GR limit (Gate A), Schwarzschild area law (Gate B), Friedmann recovery (Gate C);
- Phase 3 FRW dynamics (`gfe/frw_dynamics.py`) and dynamical order-reduced FRW scalar-field simulation (`gfe/simulate.py`).

Run the validation gates and known-answer audit with:

```bash
python3 scripts/run_gate_a.py           # L = 3 beta R, to 1e-9
python3 scripts/run_gate_b.py           # S -> C A/(4G), to 5e-9
python3 scripts/run_gate_c.py           # sum z_k u_k -> 3 beta R exactly
python3 scripts/audit_known_answers.py  # 90 known-answer checks incl. div.LHS = 0
python3 scripts/report_finite_beta.py   # finite-beta FRW vacuum & scalar numbers
python3 scripts/run_frw_simulation.py   # Phase 3.1 dynamical FRW scalar simulations
```

Results and the exact identities each gate asserts are in `docs/validation.md`.

Out of scope in v1 (deferred, see plan notes):

- ghost / tachyonic spin-2 analysis;
- the ΛGfE extension;
- canonical quantization;
- exact symbolic results at scale;
- automated arXiv monitoring.

## Installation

```bash
python3 -m pip install -e ".[dev]"
```

## Layout

```
docs/formalism.md                   computational spec locked down from the papers
docs/validation.md                  results of Gates A–C, audit history, finite-beta report
docs/literature.md                  annotated GfE corpus
docs/notes_calculus.md              working notes on the codifferential
docs/second_derivatives_comparison.md  FD vs analytic second-derivative benchmark
PLAN.md                             remaining work, in order, with pass conditions
gfe/metric.py                       Lorentzian metric, connection, curvature, form metrics
gfe/forms.py                        0/1/2-form sectors, flattening, spectra, KL/Lambda_G
gfe/derivatives.py                  exact metric derivatives + curvature (7 backgrounds, incl. non-diagonal PG)
gfe/backgrounds_derivs.py           generated exact 3rd & 4th metric derivatives
gfe/backgrounds_christoffel.py      generated exact Christoffel tables (orders 0..3)
gfe/jet.py                          order-2 Taylor jets, curvature/Theta/G-field jets
gfe/calculus.py                     covariant/exterior/codifferential operators on n-forms
gfe/matter.py                       Dirac-Kahler field, matter blocks/jets, scalar T_{mu nu}
gfe/variations.py                   modified field equations (Eq. 66-68), beta <-> G_N
gfe/frw_dynamics.py                 Phase 3 flat-FRW mode basis & Hamiltonian constraint
gfe/backgrounds/                    flat, Schwarzschild, FRW helpers
gfe/validate/                       Gate A (gr_limit), Gate B (area_law), Gate C (friedmann)
gfe/simulate.py                     Phase 3.1 dynamical FRW scalar simulator (RK4/RK45)
scripts/run_gate_{a,b,c}.py         validation gate runners
scripts/audit_known_answers.py      90 known-answer checks across all layers (A–G)
scripts/report_finite_beta.py       finite-beta FRW vacuum and scalar dressing report
scripts/run_frw_simulation.py       Phase 3.1 FRW simulation runner
scripts/gen_background_derivs.py    symbolic generator for backgrounds_{derivs,christoffel}.py
scripts/arxiv_watch.py              (deferred) literature monitor
tests/                              427 pytest tests (incl. A–G audit, Rung 3, Phase 3.1, non-diagonal PG)
```

## Tests

```bash
python3 -m pytest -q
```

## Key references

The full GfE corpus, read and catalogued. See `docs/literature.md` for what each
one means for this project.

### Bianconi — the theory

| Ref | arXiv | Role |
|---|---|---|
| *Quantum entropy couples matter with geometry* (2024) | 2404.08556 | discrete/cell-complex precursor |
| *Gravity from entropy*, PRD (2025) | 2408.14391 | **the theory**; Eqs. (40)-(68) are what we implement |
| *QRE of the Schwarzschild black-hole and the area law* (2025) | 2501.09491 | gate B, Eqs. (34)-(43) |
| *Beyond holography: entropic quantum gravity foundations of image processing* (2025) | 2503.14048 | Perona-Malik = gradient flow of GfE |
| *Thermodynamics of the GfE theory* (2025) | 2510.22545 | gate C, FRW + first law |
| *Λ-Gravity from Entropy* (2026) | 2610.34496 | ΛGfE: Weyl stationarity, trace-free gravity |

### Independent groups

| Ref | arXiv | Role |
|---|---|---|
| Thattarampilly, Zheng — *Inflation from entropy* (2025) | 2509.23987 | **gate C reference**: modified Friedmann + slow roll |
| Thattarampilly, Zheng, Kakkat — *Spherically symmetric BH in GfE* (2026) | 2602.13694 | r^-4 corrections, evaporation |
| Pereira — *Vacuum GfE: Stability, Spectra, Exact Waves* (2026) | 2607.18518 | tachyonic spin-2, a R + b R_mn R^mn |
| Pereira — *GW and Matter Constraints in GfE* (2026) | 2609.03082 | FLRW hyperbolicity obstruction |
| Pereira, Thattarampilly, Kakkat — *Scalar Black-Holes in GfE* (2026) | 2611.09737 | no scalar hair |
| Gohar — *Gravity from generalized entropy* (2026) | 2610.19106 | Tsallis/Renyi/Sharma-Mittal; ghost-free branches |
