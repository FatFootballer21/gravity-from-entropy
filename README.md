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
gfe/metric.py          Lorentzian metric, connection, curvature
gfe/forms.py           0/1/2-form sectors, induced metrics, flattening
gfe/matter.py          Dirac-Kahler field -> induced metric
gfe/qre.py             GQRE action kernel
gfe/variations.py      numerical functional derivatives, G-field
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

| Ref | arXiv | Role |
|---|---|---|
| Bianconi, *Gravity from entropy*, PRD (2025) | 2408.14391 | the theory; Eqs. (40)-(68) are what we implement |
| Bianconi, *QRE of the Schwarzschild black-hole and the area law* | 2501.09491 | gate B, Eqs. (34)-(43) |
| Bianconi, *Thermodynamics of the GfE theory* | 2510.22545 | gate C, FRW + first law |

Critique literature (out of scope but read before trusting results):
2607.18518 (tachyonic spin-2), 2609.03082 (FLRW hyperbolicity),
2610.19106 (generalized entropies).
