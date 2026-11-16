# GfE — Gravity from Entropy (numerical)

Numerical solver for G. Bianconi's **Gravity from Entropy (GfE)** theory of
quantum gravity: gravity derived from the Geometric Quantum Relative Entropy
(GQRE) between the spacetime metric and the metric induced by matter + curvature.

This repository implements the GQRE action and the modified field equations
numerically, and validates them against three reference results.

## Status

Phase 0 (formalism lock-down) — see `docs/formalism.md`.
The computational spec is the single source of truth; code follows it, not the
other way round.

## Scope of v1

In scope:

- the GQRE action, evaluated numerically for a given metric + matter config;
- the modified field equations, solved numerically;
- validation gates: GR limit, Schwarzschild area law, Friedmann recovery.

All three validation gates pass. Run them with

```
python3 scripts/run_gate_a.py    # L = 3 beta R, to 1e-9
python3 scripts/run_gate_b.py    # S -> C A/(4G), to 5e-9
python3 scripts/run_gate_c.py    # sum z_k u_k -> 3 beta R exactly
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
docs/formalism.md      formalism locked down from the papers (Phase 0)
docs/validation.md     results of the three validation gates
PLAN.md                remaining work, in order, with pass conditions
gfe/metric.py          Lorentzian metric, connection, curvature
gfe/forms.py           0/1/2-form sectors, induced metrics, flattening
gfe/derivatives.py     exact metric derivatives + curvature
gfe/calculus.py        covariant/exterior/codifferential operators on n-forms
gfe/matter.py          Dirac-Kahler field -> induced metric, theta sectors
gfe/variations.py      modified field equations (Eq. 66-68), beta <-> G_N
gfe/backgrounds/       flat, Schwarzschild, FRW
gfe/validate/          gr_limit, area_law, friedmann
gfe/simulate.py        (Phase 6) first simulation
tests/
scripts/arxiv_watch.py (deferred) literature monitor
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
