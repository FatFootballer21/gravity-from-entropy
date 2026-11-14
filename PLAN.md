# PLAN.md — remaining work

**Project:** numerical solver for Bianconi's *Gravity from Entropy* (GfE).
**Home:** `/Users/tudoreftimie/Documents/glitch_project_2.0`
**Last updated:** at commit `ddc4437`, suite = 121 passed, 2 xfailed.

This file is the forward-looking counterpart to `docs/formalism.md` (the
specification, with equations and sources) and `docs/validation.md` (results and
discrepancies already found). It records **what is not done yet, in the order it
should be done, with the check that would prove each step finished.**

Scope reminder: v1 is Python, laptop-scale, user only, no publication deadline.
Three gates define "done": **A** GR limit, **B** Schwarzschild area law,
**C** Friedmann recovery. Ghost/tachyonic analysis and literature monitoring are
explicitly deferred.

---

## Where we are

Implemented and tested:

| Module | What it does | State |
|---|---|---|
| `gfe/metric.py` | metric, Christoffel, Riemann, Ricci | done |
| `gfe/forms.py` | form-degree metrics, flattening, `N_(n)`, spectra | done |
| `gfe/calculus.py` | covariant derivatives, exterior derivative, `δ` on 1- and 2-forms, `D|Φ⟩` | done, 3-route verified |
| `gfe/matter.py` | `M_(n)` blocks, `Θ_(n)`, theta sectors | done; general-ζ branch consistency-only |
| `gfe/variations.py` | field equations Eq. (66)–(68), `β ↔ G_N` | done; `D` tensor needs a derivative scheme |
| `gfe/backgrounds/*` | flat, Schwarzschild, FRW | done; Schwarzschild had a `sin²θ` bug, fixed |
| `gfe/validate/*` | the three gates | **all three are stubs** |
| `gfe/simulate.py` | Phase 6 first simulation | empty by design |

Resolved blockers (previously blocking everything):

- **Open item 3 (β ↔ G_N) — RESOLVED.** `β = ℓ_P⁴/(48π G_N)`, i.e. `β = 1/(48π)`
  in Planck units, from [P6] Eq. (83)–(86) cross-checked against [P8] Eq. 3.
  **Consequence:** `κ = 8πG_N` forces **`α′ = 1/6`**. No paper states this
  explicitly — it is an open question, see §"Open questions" below.
- **Open items 1, 2, 4 (matter blocks, `_div_zeta`, `n!` factors) — RESOLVED.**

---

## Phase 1 — finish the field-equation layer

### 1.1 A real derivative scheme for `D_tensor_terms` — **DONE (analytic)**

**Chosen: analytic primary.** See `docs/second_derivatives_comparison.md` for the
measurements. `gfe/derivatives.py` supplies exact `g, ∂g, ∂∂g` per background;
`second_derivs_of_gfield` builds the eight Eq. (68) inputs from it.

Result: Schwarzschild Ricci is now flat to **5e-17** (was 1e-8 by FD), and
`D_{μν}` matches a closed form on flat space to 7e-8.

**Pass condition (met):** on Schwarzschild, `D_{μν}` with a constant G-field
returns exactly zero; on flat space with `G_(0) = exp(−r²)`, `D_{μν}` matches
`(□g_{μν} − ∇_μ∇_ν)G_(0)` to 7e-8. Both are tests now.

### 1.1b Differentiate the constraint, not a closed form — **DONE**

**Chosen route: symbolically generated third derivatives (option C).**

**Done:**
- `scripts/gen_background_derivs.py` derives `∂³g` and `∂⁴g` symbolically per
  background, and the Christoffel symbols with their first three derivatives,
  freezing all of it into `gfe/backgrounds_derivs.py` and
  `gfe/backgrounds_christoffel.py` (no sympy at runtime). `--check` detects
  drift from the generator.
- `ExactMetric.third_derivs()` / `.fourth_derivs()`; both raise rather than
  returning zeros if absent. A silently-zero fourth derivative makes the
  Hessian of Θ look plausible while being wrong.
- `gfe.jet.curvature_jet()` builds Riemann from the generated Christoffels.
  Riemann and R are exact to 2e-16, and `∂R` / `∂²R` agree with finite
  differences of the closed forms at the FD floor (1e-13 / 6e-10 on
  Schwarzschild, 1.7e-9 / 2.6e-10 on power-law FRW). Before the fourth
  derivatives existed, `∂²R` returned 0.9259 where the truth is 0.5.
- `gfe.jet.theta_jets()` gives exact `∂Θ` and `∂²Θ` (≤1.5e-8 on all three
  backgrounds, most sectors far better).
- `gfe.variations.second_derivs_from_theta_jets()` builds all eight inputs of
  Eq. (68) from those jets with **no finite difference anywhere**.
- `docs/validation.md` D.1 is resolved: [P1] Eq. (57) is a typo. The raised-index
  Θ₁ is the only form that reproduces Eq. (20); measured, not argued.

**Remaining:** wire `second_derivs_from_theta_jets` into the gate-A driver so
that `D_μν` is produced by the exact route end to end, then compare its
`D_μν` against the old differenced route to confirm the step-dependence is gone.

**Bugs this step caught, all value-right/derivative-wrong:** reshaping instead
of transposing in `_jet_from_object_array`; holding `gF^{-1}` fixed in
`flatten_2form_jet` when `g_(2)` varies; using `g^{-1}`'s value in Θ₁; skipping
the antisymmetrisation in the jet flattening; inferring the spacetime dimension
from `arr.ndim`; and lowering Θ₁'s index before differentiating it.

### 1.2 Close open item 5 — the `τ = κ⁻¹τ′` integration scale

**Problem.** [P2] Eq. (36) uses `τ = κ⁻¹τ′` with `κ⁻¹ = 4GM`. Gate B's
normalisation depends on it and it is not yet consistent with anything.

**Pass condition:** a written derivation in `docs/formalism.md` showing where
`4GM` comes from, plus one test asserting the dimensional consistency of the
entropy density under the rescaling.
**Estimate:** single session.
**Tools:** read P2 around Eq. 36, sympy for dimensions.

---

### 1.3 Close open item 6 — which `ℓ_P` power in the measure

**Problem.** `1/ℓ_P^d` in [P1] Eq. 44 vs `1/ℓ_P^4` in [P2]. Either is `1/ℓ_P^4`
at `d = 4` (so possibly no discrepancy at all), but it must be checked whether
the `G` in `ℓ_P = (ℏG/c³)^{1/2}` is Newton's constant or a reused symbol.

**Pass condition:** a stated convention in `docs/formalism.md` §6 plus a test
pinning the measure factor.
**Estimate:** part of a session.
**Tools:** read, sympy.

---

### 1.4 Close open item 7 — overall sign of `L`

**Problem.** [P2] Eq. (34) gives `L = −ln[(1−2x)²(1+x)⁴]`, which is **positive**
for `x > 0`, while Eq. (11) defines `L := −Tr ln(G̃g̃⁻¹)` with an explicit
leading minus on the entropy elsewhere. An overall sign does not change the area-law
*scaling* but does change whether `S > 0`. Needs a stated convention before gate B
reports numbers.

**Pass condition:** an explicit statement of the sign convention in
`docs/formalism.md` §6, a test asserting `S > 0` for Schwarzschild.
**Estimate:** part of a session.
**Tools:** read, pytest.

**Suggestion:** do 1.2–1.4 together as a single "close the open items" session —
they are all convention/derivation work, no new code.

---

## Phase 2 — the three gates

Order matters: A is cheapest and now unblocked; B needs the integration machinery;
C needs both.

### 2.1 Gate A — GR limit (`gfe/validate/gr_limit.py`)

**Target.** In the low-coupling limit the action → `3βR` and Eq. (66) → Einstein's
equations with `Λ = 0`.

**Sub-tasks.**

1. The `3βR` slope check. Expand `L` to leading order in `α, β` and verify the
   coefficient of `R` is `3β` — a log-log slope of the `R`-dependence. This is
   now decidable since `β` is known.
2. Confirm the Einstein normalisation: `κ = α/β = 8πG_N` **iff** `α′ = 1/6`
   (already asserted in `check_gr_limit`). Decide whether `α′ = 1/6` is an input
   or a prediction — see "Open questions".
3. Run `einstein_residual` on a weak-field background with `β ≠ 0` and a
   *non-constant* G-field, and check the `O(β)` correction is of the expected
   size.

**Complication already identified** (`docs/formalism.md` §8c, finding C.1):
`G_(2) = I` is **not** the GR limit — terms 3–4 of Eq. (67) trace the Riemann
tensor and give Gauss–Bonnet. So gate A must either discard the Euler piece at
the equation-of-motion level, or restrict to Ricci-flat backgrounds. Decide which
and document it.

**Pass condition:** the `R` coefficient equals `3β` to 1e-8; `einstein_residual`
on weak-field Schwarzschild with `G = I` is zero in the scalar/one-form sector to
<1e-6 (already true, needs promoting from test to `run()`).
**Estimate:** 1 session.
**Tools:** numpy, matplotlib (log-log plot), pytest.

#### Result — RUN, and it **FAILS** on the coefficient (`gfe/validate/gr_limit.py`, `scripts/run_gate_a.py`)

Decompose `Θ_(n) = I_(n) − βX_(n)`; then `L = β Σ Tr X_(n)` to leading order, so
"`3βR`" is exactly `Tr X₀ + Tr X₁ + Tr X₂ = 3R`.

| background | R | Tr X₀/R | Tr X₁/R | Θ₂/R | L coeff |
|---|---|---|---|---|---|
| FRW a=t^(2/3) | 0.333333 | 1.000000 | 1.000000 | **74.285** | — |
| FRW a=t^(1/4) | −0.333333 | 1.000000 | 1.000000 | **1.125000** | **3.125** |
| FRW linear | 1.208087 | 1.000000 | 1.000000 | **35.075** | — |

- **Sub-task 1 FAILS.** `L` is exactly linear in β (log-log slope 0.999982 over
  four decades) but the coefficient is **3.125 = 25/8**, not 3.
- **Sub-task 2 PASSES.** Sectors 0 and 1 each give exactly `R` to 1e-10, so
  `κ = α/β = 8πG_N ⟺ α′ = 1/6` is untouched.
- **Sub-task 3** not run: it is a separate `einstein_residual` check.

**Why: finding A.1 (docs/validation.md).** Sector 2 fails. Its bivector-basis
trace is not `R`, is not a fixed multiple of `R` (9/8 vs 74 vs 35 — nothing can
absorb it), and is **nonzero on Ricci-flat Schwarzschild** where the answer must
be 0. Cause: `Θ₂` is dressed through the 2-form metric `g_(2)`, which on a
Lorentzian background is **indefinite** (diagonal −0.8165 on time–space
bivectors, +0.6667 on space–space), so the trace is a signed, chart-dependent
sum. The double contraction `g^{ab}g^{cd}R_{acbd}` *does* equal `R` identically
and reproduces it to machine precision — but it is a different object from the
bivector trace that Eq. (42) actually sums.

This is C.1 made concrete, and matches [B6]: the spin-2 ghost is absent when
curvature enters only through its **scalar trace**, which is exactly what sector
2 does not do.

**Not a code bug** — checked three ways: Euclidean signature gives `g_(2) = 1`
exactly (normalisation right), the block matches `theta_sectors` to 1e-12, and
the failure is invariant under step size and chart. 12 tests in
`tests/test_gate_a.py` pin both the failure and the correct parts around it, so a
future "fix" cannot quietly pass the wrong thing.

**Also fixed while running this gate:** `riemann_exact` returns
`R^ρ_{σμν}` with the **first index RAISED**, not all-lower as the `curvature_jet`
docstring (written last session) claimed. Treating it as all-lower gives
plausible-looking nonsense — that is where the first, spurious 74x number came
from. Both docstrings now state the convention explicitly.

**Blocked on:** a literature decision about whether [P1] Eq. (42) intends the
bivector trace or a fully-contracted scalar in the `n=2` sector. That is a
reading question, not a numerical one.

---

### 2.2 Gate B — Schwarzschild area law (`gfe/validate/area_law.py`)

**Target.** Integrate [P2] Eq. (34) over the Schwarzschild volume and compare to
Eq. (37); verify the area-law scaling.

**Sub-tasks.**

1. `integrate_entropy(...)`: numerical integration of `L(r)` over the volume
   `4π ∫ r² dr` from `R_0` to some `R`, using the now-correct
   `schwarzschild_metric`.
2. Reproduce [P2] Eq. (37) to 1e-6.
3. Verify `S` linear in `R_s` for large `R_s`.
4. Verify `S → 0` as `R_s → R_0`.

**Known obstructions — do not lose these:**

- **Discrepancy B.1.** Eq. (37) does **not** asymptote to Eq. (38): the
  `R_s ln R_s` coefficient cancels exactly (`3³·3 − 1 − 2 = 0`), and `S/R_s` is
  `8.15e-3` from Eq. (37) vs `8.15e-1` from Eq. (38) — **a factor 100**. Tests
  `test_S37_reproduces_S38_at_large_Rs` (strict xfail).
- **Discrepancy B.2.** Eq. (41)+(43) are inconsistent with Eq. (37): `C·A/(4G)`
  scales as `GM²` but Eq. (37) does not. Test
  `test_area_law_normalisation_from_S37` (strict xfail).

**Consequence:** gate B is **structural, not coefficient-based**, until the
factor-100 question is resolved. Report scaling laws and consistency, not an
absolute `S = A/4G` prediction.

**Pass condition:** `integrate_entropy` reproduces Eq. (37) to 1e-6; scaling
checks pass. The two xfails stay xfail unless the papers are amended.
**Estimate:** 1–2 sessions.
**Tools:** numpy, scipy.integrate, matplotlib, pytest.

---

### 2.3 Gate C — Friedmann recovery (`gfe/validate/friedmann.py`)

**Target.** [P4] arXiv:2509.23987's modified Friedmann equations, with the control
variable `x = 2βGH²` and its two regimes.

**Already-known structure** (from `docs/formalism.md`):

```
L = −Σ_{k=0..4} z_k ln(1 − u_k),   z = [1,1,3,3,3]
G_k = 1/(1−u_k),  θ_k = u_k/(1−u_k),  E = 2βλ_𝒢 = Σ z_k[G_k − 1 − ln G_k]
control variable x = 2βGH²
regimes: 0 < x ≲ 0.08   and   0.12 ≲ x < 1/6;   λ_𝒢 diverges as x → 1/6
```

**Sub-tasks.**

1. Verify `E(x)` against the closed form on both branches.
2. Solve the modified Friedmann equations numerically and check that for small
   `x` the solution tracks the standard FRW expansion.
3. Locate and characterise the `x → 1/6` divergence: does it act as a bounce, a
   singularity, or a hard limit?
4. Verify convergence of the solution as `α, β → 0`.

**Complication.** arXiv:2609.03082 (independent) finds an FLRW hyperbolicity
obstruction unless `Ḣ = K/a²`. Phase 6 perturbation work must respect that; for
gate C itself (background only) it should not bite, but confirm rather than assume.

**Pass condition:** `E(x)` matches the closed form to 1e-10; the small-`x` solution
converges to standard Friedmann as `β → 0` at the expected rate.
**Estimate:** 2 sessions.
**Tools:** numpy, scipy.integrate / solve_ivp, matplotlib.

---

## Phase 3 — beyond the three gates

Only start once A, B and C pass.

### 3.1 `gfe/simulate.py` — first simulation

Two candidate targets, needs a decision when we get there:

| Option | Pro | Con |
|---|---|---|
| Spherically symmetric relaxation | reuses all gate-B machinery; tests the field equations in a setting where answers are known | only static |
| FRW background evolution with `Λ_G` tracked | exercises `Λ_G` dynamically, the theory's distinctive feature | needs gate C solid first |

Must respect the arXiv:2609.03082 hyperbolicity condition if perturbing off FRW.

### 3.2 The general-ζ branch needs a real reference

`M_(2) ∝ (dω)⊗(dω)` and the `−δζ` cross term are wired but only
*internally* consistent (reduces to scalar case, zero iff `ω` closed, gains
`|δω|²`). No closed form exists in the literature. Either find one, derive one,
or keep treating that branch as provisional.

### 3.3 Deferred by design (not in v1)

- Ghost / tachyonic analysis. Note the independent results if we ever get there:
  2607.18518 (Pereira) `m₂² = −6/(5β)`, `m₀² = 3/(5β)`, `A = 3β/ℓ_P⁴`;
  2610.19106 (Gohar) ghost removed if `F″(1) = 0`.
- Literature monitoring — `scripts/arxiv_watch.py` works but needs
  `SSL_CERT_FILE=$(python3 -c "import certifi;print(certifi.where())")` on this
  machine. Never disable verification.
- Λ-Gravity (arXiv:2610.34496) — Weyl stationarity modulo volume constraint →
  trace-free Einstein equations. Out of v1 scope.

---

## Open questions

Not blockers, but they should not be lost.

1. **Is `α′ = 1/6` an input or a prediction?** `κ = α/β = 8πG_N` with the now-known
   `β` forces `α′ = 1/6`. No paper states it. Either it is implicit in their unit
   conventions, or there is a residual factor still to find. Worth one careful pass
   through [P1] §III before gate A reports a number.
2. **The factor 100 in gate B** (discrepancy B.1). Possibly a factor-of-2 or
   factor-of-10 unit slip in Eq. (38), possibly a real error. Until resolved, gate
   B reports scaling only.
3. **Eq. (68) index conventions.** [P1] Eq. (66)–(68) and [P7]/[P6] differ in where
   the two-form indices sit. `dressed_ricci_tensor` currently requires a *consistent*
   block but does not verify the convention. Worth a symbolic check on a
   non-diagonalizable background where index placement actually matters.

---

## Suggested sequence

1. **1.1** — derivative scheme for `D_tensor_terms` (the real gap; needs a decision)
2. **1.2 + 1.3 + 1.4** — close open items 5, 6, 7 in one session (conventions only)
3. **2.1** — gate A (now unblocked, cheapest)
4. **2.2** — gate B (structural only)
5. **2.3** — gate C
6. **3.1** — first simulation

Rough scale: ~7–10 working sessions to all three gates green, leaving the
1–3 month envelope comfortable.
