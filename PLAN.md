# PLAN.md — remaining work

**Project:** numerical solver for Bianconi's *Gravity from Entropy* (GfE).
**Home:** `/Users/tudoreftimie/Documents/glitch_project_2.0`
**Last updated:** gates A, B and C all **PASS**; Phase 3 Rungs 1–3, Phase 3.1 (`gfe/simulate.py`), and all hygiene & hardening items **DONE** (Gate A finite-`β` `einstein_residual`, non-diagonal Painlevé–Gullstrand Schwarzschild & de Sitter backgrounds, general Dirac–Kähler [P1] Eq. (45)–(46) low-coupling reference); 90/90 audit checks in `tests/test_audit.py`; suite = **427 passed, 0 xfailed**.

This file is the forward-looking counterpart to `docs/formalism.md` (the
specification, with equations and sources) and `docs/validation.md` (results and
discrepancies already found). It records **what is not done yet, in the order it
should be done, with the check that would prove each step finished.**

Scope reminder: v1 is Python, laptop-scale, user only, no publication deadline.
Three gates defined v1 "done": **A** GR limit, **B** Schwarzschild area law,
**C** Friedmann recovery (all passed). Phase 4 extends the solver to
observational cosmology, confronting GfE dark-energy predictions against DESI
BAO, Type Ia Supernovae, Planck CMB distance priors, and Cosmic Chronometers.
Ghost/tachyonic analysis and literature monitoring remain deferred.

---

## Where we are

Implemented and tested:

| Module | What it does | State |
|---|---|---|
| `gfe/metric.py` | metric, Christoffel, Riemann, Ricci, covariant/contravariant form metrics | done |
| `gfe/forms.py` | form-degree metrics, flattening, `N_(n)`, spectra, cancellation-free `Λ_G` + `lambda_G_grad_from_jets` | done |
| `gfe/derivatives.py` | exact metric derivatives + curvature (flat, Schwarzschild, FRW linear/power-law, de Sitter, non-diagonal PG Schwarzschild & PG de Sitter) | done |
| `gfe/backgrounds_{derivs,christoffel}.py` | symbolically generated 3rd/4th metric derivatives and Christoffel orders 0–3 | done |
| `gfe/jet.py` | vectorised order-2 Taylor jets, `curvature_jet`, `theta_jets`, `gfield_jets_from_theta` | done |
| `gfe/calculus.py` | covariant derivatives, exterior derivative, `δ` on 1- and 2-forms, `D\|Φ⟩` | done, 3-route verified |
| `gfe/matter.py` | `M_(n)` blocks, `scalar_matter_jets`, `canonical_scalar_matter_jets`, bare & dressed `T_μν`, `Θ_(n)`, `low_coupling_dirac_kahler_lagrangian` | done (general-ζ verified against [P1] Eq. 45–46) |
| `gfe/variations.py` | field equations Eq. (66)–(68), exact jet `D_μν`, `β ↔ G_N` | done; `∇·LHS = 0` verified to `1e-11` |
| `gfe/frw_dynamics.py` | flat-FRW `(H, Ḣ)` mode basis, vacuum constraint, exact FRW Christoffel jets, full Eq. (66)–(68) `(00)+(ij)` solver, `w_eff`/`w_Λ` | **done (Phase 3 Rungs 1–3)** |
| `gfe/backgrounds/*` | flat, Schwarzschild, FRW helpers | done |
| `gfe/validate/*` | Gate A (`gr_limit`), Gate B (`area_law`), Gate C (`friedmann`) | **done — all three gates pass** |
| `gfe/simulate.py` | Phase 3.1 dynamical order-reduced flat-FRW scalar-field simulator (`RK4`/`RK45`) | **done (Phase 3.1)** |
| `gfe/cosmo/*` | Phase 4 observational cosmology: distances, DESI/SNe/CMB/CC datasets & likelihoods, M1–M3 GfE models, fitting | **planned (Phase 4)** |

Resolved blockers (previously blocking everything):

- **Open item 3 & 6 (`β ↔ G_N` and `ℓ_P` powers) — RESOLVED.** From [P6] Eq. (Geff)–(betamatch),
  `G_eff = ℓ_P⁴/(48πβ)` inverts to `β = ℓ_P⁴/(48π G_N) = β′ℓ_P²` with `β′ = 1/(48π)`
  (the two forms coincide on the physical locus `G_N = ℓ_P²` in `c = ℏ = 1`).
  **Consequence:** `κ_GR = α/(6β) = 8πG_N` forces **`α′ = 1`** at every `ℓ_P`
  (`α = α′ℓ_P⁴`, with `ℓ_P^d = ℓ_P⁴` at `d = 4` — closed, not open). Confirmed
  independently by [A5]'s `ω_k` table (`α/β = 48πG_N`) and by measuring `κ = α/(2β) = 24πG_N`
  on an exact GR massless-scalar solution (`tests/test_matter.py`).
- **Open items 1, 2, 4, 5, 7 — RESOLVED.**
- **Open divergence residual (`∇·LHS ≠ 0`, `docs/validation.md` §I.3–I.12) — RESOLVED.**
  Caused by three implementation bugs (missing `−Γ^λ_{ab}∇_λ T` in second covariant
  derivatives of sectors 1 and 2, mirrored in `tests/eq68_symbolic.py`; feeding `Θ`
  instead of `𝒢 = Θ⁻¹` into `D` and `Λ_G`; and unsymmetrised `div2_G1` / `R_G`).
  With those fixed, `∇·LHS = 0` holds to `5e-12`–`6e-11` on all four curved
  backgrounds (see `docs/validation.md` §J).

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

### 1.2–1.4 Closed — open items 5, 6, 7 — **DONE**

All three were resolved from the source text of [P1] (2408.14391v7), [P2]
(2602.13694v1) and [P6] (2607.18518v1), read from the LaTeX e-prints rather than
from the earlier notes. **Two of the three premises were wrong.**

**Item 5 — the `τ = κ⁻¹τ′` scale does not exist.**
No such equation is in the published [P2]. It was read from an earlier draft and
conflated two unrelated `κ`s: the surface-gravity symbol `κ` of black-hole
thermodynamics and the Einstein coupling `κ = α/β` of Eq. (66). [P2] actually
uses Lemaître/null time `τ = r − t`, with `h′(t,r)` meaning `dh/dτ`. **No
integration-time rescaling is needed anywhere**, and gate B must not add one.

**Item 6 — no `ℓ_P`-power discrepancy in the measure, but a real one in `β`.**
[P1] Eq. (44) writes `ℓ_P^{-d}` and [P2] writes `ℓ_pl^{-4}` with
`ℓ_pl = (ℏG/c³)^{1/2}` — Newton's `G`, and they agree at `d = 4`. Table:

| object | dimension | reason |
|---|---|---|
| `L` | 0 | trace of logarithms |
| `√⎯g d⁴x` | length⁴ | makes `S` dimensionless |
| `R` | length⁻² | measured: exponent `−2.0000000000` |
| **`β`** | **length²** | `L = 3βR` |
| `α` | length⁴ | multiplies `M` (length⁻⁴) |

So `β = β′ℓ_P²` with `β′ = 1/(48π)`, equivalently `β = ℓ_P⁴/(48πG_N)`.

**This note has now been wrong in both directions, and the second time was the
subtle one.** An early version had `β = ℓ_P⁴/(48πG_N)` — correct. A later audit
recomputed `[ℓ_P²/G_N]` as **length²** when it is **dimensionless**, declared
the `ℓ_P⁴` form wrong, and changed it to `ℓ_P²/(48πG_N)`. That returns `β′`, not
`β`, and is right only at `ℓ_P = 1`; every gate runs in Planck units, so nothing
caught it. Decisive source: [P6] Eq. (Geff) states
`G_eff = ℓ_P⁴/(48πβ)`, which inverts to `β = ℓ_P⁴/(48πG_N)` with no freedom,
and [P6]'s `A = 3β/ℓ_P⁴` only has the right dimension for that `β`.
Restored; `alpha_prime_implied` is now `1` at *every* `ℓ_P`, not just `ℓ_P = 1`.

**Also `α = α′ℓ_P^d` vs `α′ℓ_P⁴` is not a discrepancy** — at `d = 4`, the only
case used, they are the same expression ([P1] line 556 is speaking of `d = 4`
when it writes `ℓ_P⁴`).

**Item 7 — there is no sign error.**
[P1] Eq. (action) → (L2a) gives `L = −Tr_M ln(G̃g̃⁻¹) = −Σ ln λ′` with **no extra
overall minus**, and `S = +ℓ_P⁻⁴∫√⎯g L`. To `O(β)`, `L = 3βR`, so **`L > 0 ⟺
R > 0`** — on an `R < 0` background the leading term is negative. That is not a
defect: QRE is non-negative only for density matrices, and [P1] line 173
explicitly disclaims that (`G̃` need only be invertible).
**Consequence: `S > 0` is NOT a gate-B consistency check.** Gate B tests the area
*scaling*. The `L = −ln[(1−2x)²(1+x)⁴]` expression in the old note is not in the
published [P2] and is dropped.

**Also recorded:** the general-`ℓ_P` form of `β` is **not** open. It is fixed by
[P6] Eq. (Geff), and the two forms `ℓ_P²/(48π)` and `ℓ_P⁴/(48πG_N)` coincide
because `G_N = ℓ_P²` in `c = ℏ = 1`. Formerly flagged `[OPEN, narrow]`; now
`[CLOSED]` in `docs/formalism.md` §7 item 6.

3 new tests pin the three resolutions; `beta_from_newton` and 2 older tests
corrected.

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
2. Confirm the Einstein normalisation: `κ_GR = α/(6β) = 8πG_N` **iff** `α′ = 1`
   (asserted in `check_gr_limit`). It is a prediction, and three independent
   measurements agree on it — see `docs/formalism.md` §6.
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

#### Result — RUN, and it **PASSES** (`gfe/validate/gr_limit.py`, `scripts/run_gate_a.py`)

| background | R | Tr X₀/R | Tr X₁/R | Θ₂/R |
|---|---|---|---|---|
| FRW a=t^(2/3) | 0.333333 | 1.000000000 | 1.000000000 | 1.000000000 |
| FRW a=t^(1/4) | −0.333333 | 1.000000000 | 1.000000000 | 1.000000000 |
| FRW linear | 1.208087 | 1.000000000 | 1.000000000 | 1.000000000 |

- **Sub-task 1 PASSES.** `L = 3βR` to 1e-9; log-log slope 0.999988 over four
  decades.
- **Sub-task 2 PASSES, then CORRECTED.** `κ_GR = α/(6β) = 8πG_N ⟺ α′ = 1`. The
  earlier `κ = α/β ⟹ α′ = 1/6` was wrong by the factor 6; see
  `docs/formalism.md` §6 and §7 item 0.
- **Sub-task 3** not run: a separate `einstein_residual` check.

**An earlier pass of this gate reported a FAILURE. That was a bug here.** The
2-form metric was built from `g⁻¹` (contravariant) and passed to `flatten_2form`
as the `gF` factor while `G₍₂₎` was covariant, leaving a wrong normalisation —
74× R on one background, 9/8 × R on another, nonzero on Ricci-flat Schwarzschild.
Recorded then as "finding A.1" and blamed on mutual inconsistency between
[P1] Eq. (42) and (45). **Withdrawn.**

Fixed: added `metric.covariant_form_metric(g)` and `jet.covariant_form_metric_jet`
with explicit docstrings, corrected all four value-level call sites
(`forms.flatten_form`, `matter.theta_sectors`, `variations._theta_blocks_from_g`,
`variations.vacuum_gfield_blocks`) plus the jet layer. Both papers agree with the
theory: [P1] §III states the trace identity explicitly, and [B5] App. A supplies
the normalisation `2K_ab = 2R_abab/(g_aa g_bb)`, whose sum over pairs is exactly
`R` — measured to machine precision on all three backgrounds, the check that
settled it.

**Also corrected while running this gate:** `riemann_exact` returns
`R^ρ_{σμν}` with the **first index RAISED**, not all-lower as the `curvature_jet`
docstring claimed. Both docstrings now say so.

*(The `ℓ_P` powers and `β = ℓ_P⁴/(48πG_N)` normalisation were subsequently closed in 1.2–1.4 above.)*

### 2.2 Gate B — Schwarzschild area law — **DONE**

`gfe/validate/area_law.py`, `scripts/run_gate_b.py`.

#### Result: **PASSES**

Source is **[A3] arXiv:2501.09491v3** (not [P2], which has no entropy section at
all — correcting an earlier mis-attribution in these notes).

$$L(r) = -\ln\left[\left(1-2\beta G\frac{R_s}{r^3}\right)^{2}
\left(1+\beta G\frac{R_s}{r^3}\right)^{4}\right],\quad
r > r_0 = (2\beta GR_s)^{1/3}$$

$$S = \frac{\tau'}{\ell_P^4}\int_{r_0}^{R_s}\!dr\,4\pi r^2\sqrt{|g|}\,L,
\qquad \tau = 4GM\tau'$$

| `M` | `R_s` | `S` | `S/(CA/4G)` |
|---|---|---|---|
| 50 | 100 | 4076.174829 | 0.999998767 |
| 200 | 400 | 65218.872665 | 0.999999923 |
| 800 | 1600 | 1043502.037765 | 0.999999995 |

with `C = 32 ln(3/2) β τ′ = 12.974883 β τ′`.

All sub-tasks pass: independent quadrature reproduces [A3] Eq. 37 verbatim to
**3e-10**; `S/(CA/4G) → 1` monotonically (residual is the expected `O(1/M²)`);
doubling `M` scales `S` by `4.0000001`; `C/β` constant to 1e-8 over 40× in `β`;
`S → 0` as `R_s → R_0`.

#### B.1 and B.2 — **WITHDRAWN, both were bugs in my test file**

The recorded "factor 100" and the Eq. 41/43 inconsistency were a single error:
`entropy_S37` in `tests/test_area_law_reference.py` multiplied by `beta_G` **in
the prefactor as well as** inside the bracket, squaring the coupling. The paper
has `beta_G` only inside the bracket, via `c = beta_G R_s`.

Symbolic check: expanding in `c/a` gives `bracket = 6c ln(3/2) + O(c)`, so

$$S \to \frac{32\pi M\tau'}{3}\cdot 6\beta_G R_s\ln\tfrac32
      = 64\pi M\tau'\beta_G\ln\tfrac32\,R_s$$

which is Eq. (38) **exactly**, and with `R_s = 2GM` it gives Eq. (41)/(43).

Two secondary traps found while settling this:

- **The printed Eq. 37 cannot be evaluated in float64** beyond `R_s ~ 1e6`: four
  terms of `O(R_s³ ln R_s)` cancel to `O(R_s)`, losing ~13 of 16 digits.
  Measured `bracket/R_s` = 0.0243279065 (50-digit truth) but 0.0164 at
  `R_s = 1e6` and −171.8 at `1e8`. Both `closed_form` and the reference
  implementation now use the regrouped `log1p` form, accurate to `1e12`.
- **`r_0` is a logarithmic singularity of `L`**, so a uniform grid converges only
  as `1/n_r` (`9.7e-4` at `n_r = 2e4`, still `6.9e-6` at `2e6`). Adaptive
  `quad` reaches `1e-8` with a few hundred evaluations. Its `IntegrationWarning`
  is roundoff noise near the edge, not inaccuracy (identical at subdivision
  limits 400/2000/10000), and is suppressed in `entropy()`.

**Deliberately NOT asserted:** `S > 0` (per §7 item 7, `G` need not be a density
matrix) and the absolute magnitude (`S ∝ τ'`, a free normalisation). Only the
scaling is tested.

`test_S37_reproduces_S38_at_large_Rs` and
`test_area_law_normalisation_from_S37` are now **passing asserts**, not xfails.

### 2.3 Gate C — Friedmann recovery — **DONE**

`gfe/validate/friedmann.py`, `scripts/run_gate_c.py`.

#### Result: **PASSES**

Source is **[A5] arXiv:2510.22545v5**. The claim tested is its abstract:
*"In the low energy, small curvature regime with perfect-fluid matter and
radiation, GfE solutions are well approximated by Friedmann cosmologies."*

[A5] is explicit that Friedmann universes are **approximate, not exact** GfE
solutions — they insert `G~ g~⁻¹ = I~` into the full action by analogy with a
mean-field solution (their Ginzburg-criterion remark). Gate C therefore tests the
*scaling structure*, which is where [A5] makes exact statements.

#### The coupling that makes the table work

> [A5] line 263 fixes `α'/(3β') = 16π`, so **`α/β = 48πG`, not `8πG`**.

Measured: with `48πG` all five `ω_k` reproduce exactly; with `8πG`, `k=1,2` are
wrong for all three fluids. This is an **independent confirmation of the `48π`**
in the gate-B `β` convention — two papers, two routes, same number.

| fluid | `ω₀` | `ω₁` | `ω₂` | `ω₃` | `ω₄` |
|---|---|---|---|---|---|
| radiation | 0 | 15/2 | −1/2 | −2 | 2 |
| dust | 3 | 21/4 | −3/4 | −1 | 2 |
| vacuum | 12 | −3/2 | −3/2 | 2 | 2 |

#### The low-energy limit is exactly gate A

$$\sum_k z_k\,\omega_k^{\rm curv} = 3R/H^2 \quad\text{for every } w$$

so `Σ z_k u_k → 3βR`: gate A's `L = 3βR` recovered in FRW variables, by a route
that shares no code with gate A. The **matter** part shifts this to `−9(w−1)`;
the two coincide only at `w = 0`, which is why a dust-only check would miss it.
`curvature_omega` and `where_omega` are separate functions and the difference is
asserted in tests.

Rate: `|L − 3βR| ~ H⁴`, measured slope **4.0002** — second order in `u`, as
`L = Σ z_k(u_k + u_k²/2 + …)` predicts.

#### Checks

1. All three table rows, plus the discriminating test that `8πG` fails.
2. The five curvature modes measured from the **exact-derivative layer**, not the
   formula under test — agree to 1e-7. This is what keeps the gate
   non-circular; it caught that `R_0i^0i` needs the *middle* index treatment
   (`g^00 g^ii g_{0p}R^p{}_{i0i}`), not a naive slot.
3. `Σ z_k u_k^curv = 3βR` to 1e-12 for `w ∈ {0, −1/2, −1/3}`.
4. `L` finite and `E ≥ 0` for `t ≫ √ω_max`.
5. The `O(H⁴)` rate above.

#### Three printed errors in [A5] Eq. (Rk)

None changes any result; the table is correct.

1. **`R_0^0 = 3ȧ/a` is dimensionally wrong** — must be `3ä/a`. Measured on
   `a = t^(2/3)` at `t=2`: exact `R^0_0 = −1/6`, correct `3ä/a = −1/6`,
   printed `3ȧ/a = +1`.
2. `R_i^{ji}` should be `R_i^i` (no sum on `j`).
3. `R_ij^{ij}` likewise needs no sum.

#### Excluded deliberately

- **Radiation era:** flat radiation FRW is conformally flat, `R = 0` identically,
  so the ratio is `0/0`. `L` does *not* vanish there — the matter term
  `−α·18wH²` remains, giving `L = O(H²)` and slope 2. Correct physics; the check
  is restricted to `w ≠ 1/3`.
- **de Sitter (`w = −1`):** no power-law history; signalled, not extrapolated.

#### What gate C does NOT claim

It does not solve a modified Friedmann equation. It checks that `L` *evaluated
on* a Friedmann background with `G~ = I~` reduces to `3βR` at the stated order —
exactly the approximation [A5] makes. A genuinely modified `H(a)` would need the
`β ↔ G_N` map beyond the `ℓ_P²` convention, which no paper pins; attempting it
would repeat the gates A/B failure mode.

#### Side effect: open item 0 recorded

`α/β = 48πG` (needed for the table) and the Einstein limit looked incompatible
with `κ = α/β = 8πG`, by a factor 6. **Resolved:** the correct relation is
`κ_GR = α/(6β)`, with `6 = 2 × 3` (stress-energy convention times `L → 3βR`).
Then `α/β = 48πG` and `κ_GR = 8πG` hold simultaneously at `α′ = 1`, and
`α′/(3β′) = 16π` reproduces [A5]'s own condition. Recorded in
`docs/formalism.md` §6 and §7 item 0.

## Phase 3 — beyond the three gates

Gates A, B, and C all pass, and the full Eq. (66)–(68) pipeline now satisfies the
contracted Bianchi identity `∇·LHS = 0` to `1e-11`.

### 3.0 FRW dynamics & matter sector (Rungs 1–3)

- **Rung 1 — DONE** (`gfe/frw_dynamics.py`): general flat-FRW `(H, Ḣ)` mode basis
  `A = [12, 3, 3, 2, 2]`, `B = [6, 3, 1, 2, 0]`, `Σ z_k mode_k = 3R` verified on
  arbitrary expansion histories.
- **Rung 2 — DONE** (`gfe/frw_dynamics.py`): vacuum Hamiltonian constraint
  `C = L − H L_H − Ḣ L_Ḣ`, proving no self-accelerating flat-FRW vacuum (`C ≤ 0`,
  equality only at `H = 0`).
- **Rung 3 — DONE** (`gfe/frw_dynamics.py`, `gfe/matter.py`, `gfe/forms.py`, `tests/test_frw_rung3.py`):
  - Exact order 0–3 flat-FRW Christoffel tables attached to `frw_from_a` / `frw_taylor` plus pure-numpy `frw_from_hubble(H, Ḣ, Ḧ, H⃛)`, verified to `1e-16` against codegen backgrounds and to `1e-8` via `∇·LHS = 0` on arbitrary non-codegen histories.
  - Exact dressed scalar stress-energy `dressed_scalar_stress_energy` and canonical real-scalar matter jets `canonical_scalar_matter_jets` (`M_(0) = V(ψ)`, `M_(1) = ½ ∂_μψ ∂_νψ`, `κ = α/(2β) = 24πG_N`), satisfying the **exact 4D off-shell Noether identity** `∇^μ(LHS_μν − κ T^G_μν) + κ(∇_μ J^μ − G_(0) V′(ψ)) ∂_νψ = 0` to `2.6e-9` across all four spacetime components on curved FRW with inhomogeneous massive matter.
  - Full off-shell Eq. (66)–(68) FRW evaluator `frw_field_equations` (`E_00` independent of `(H⃛, φ⃛)`, `E_ii` 4th/3rd order), order-reduced `(ij)` solver `solve_hdot_from_ij`, and coupled on-shell `(00)+(ij)+EOM` solver `solve_frw_on_shell` — verifying mutual consistency `|Ḣ_(ij) − Ḣ_(00)| = O(β²)` (`1.5e-8` at `β = 10⁻⁴`).
  - Exact jet-level `lambda_G_grad_from_jets`, `lambda_G_fluid`, `w_eff`, and `w_Λ = −1 − Λ̇_G/(3H Λ_G)` verified on de Sitter (`w_Λ = −1`), vacuum power laws (`w_Λ → −1 + 4/(3n) = 1 + 2 w_eff`), and slow-roll scalar inflation (`w_eff, w_Λ → −1`).

### 3.1 `gfe/simulate.py` — first simulation — **DONE**

Implemented the order-reduced free-evolution flat-FRW scalar-field simulator
(`simulate_frw`, `simulate_frw_gr`, `compare_with_gr`, `massless_gr_analytic`)
plus CLI report `scripts/run_frw_simulation.py` and 7 regression tests in
`tests/test_simulate.py`.

- Vectorised `gfe/jet.py` (`curvature_jet`, `ricci_tensor_jet`,
  `ricci_scalar_jet`, `covariant_form_metric_jet`, `form_metric_jet`,
  `_flatten_cov_2form_jet`, `Jet._align`, `Jet.__mul__`, `einsum_deriv`), cutting
  `frw_field_equations` from `450 ms/call` to `25.8 ms/call` (**17.4×** faster)
  with lazy backwards-compatible `_CurvatureDict` access for legacy keys.
- Initializes `(H_0, Ḣ_0, φ̈_0)` on-shell via `solve_frw_on_shell`, then freely
  evolves `(N, H, φ, φ̇)` using `(ij)` + dressed EOM (`solve_hdot_from_ij`) with
  warm-started Newton guesses, never re-imposing `(00)` during integration.
- Verified (`docs/validation.md` §L):
  - `|H_GfE − H_GR| = O(β)` (`max|ΔH|/β ≈ 0.134–0.152`), while free-evolution
    constraint drift stays `|E_00(t)| = O(β²)` (`1.06e-3 → 1.04e-5 → 8.53e-8` at
    `β = 10⁻², 10⁻³, 10⁻⁴`, `n_steps=40`).
  - Massless stiff scalar: dressed Noether charge `a³[G_(1)]⁰₀φ̇` drifts at
    `O(β²)` (`4.45e-7` at `β = 10⁻³`), **1,362×** tighter than the `O(β)` bare
    charge `a³φ̇` (`6.06e-4`).
  - Slow-roll massive scalar (`φ₀=0.8, φ̇₀=−0.05, m²=0.25`): smooth accelerating
    evolution tracking `Λ_G(t)`, `w_eff(t)`, `w_Λ(t)`, and exact continuity
    `−ρ̇_Λ = 3H(ρ_Λ + p_Λ)` to `< 1e-13`.

The optional secondary target (static spherically symmetric relaxation around
Schwarzschild to probe `O(β²)` / `C³` corrections) remains unstarted.
Must respect the arXiv:2609.03082 hyperbolicity condition if perturbing off FRW.

### 3.2 The general-ζ branch external reference — **DONE**

Added `low_coupling_dirac_kahler_lagrangian` in `gfe/matter.py` implementing
[P1] Eq. (45)–(46) directly from the covariant form inner products, and verified
the general `(φ, ω, ζ)` branch against it on both curved FRW and non-diagonal
Painlevé–Gullstrand de Sitter (`tests/test_matter.py`): exact linear trace
agreement to `1e-11`, full nonlinear GQRE Lagrangian `-Σ ln λ` linear
convergence across three decades (`1e-4..1e-6`, zero warnings), and individual
non-vacuous sensitivity checks on `ω`, `dω`, `ζ`, `dζ`, the `dφ·δζ` cross-term,
`m²`, and `ξR`.

### 3.3 Deferred by design (not in v1)

- Ghost / tachyonic analysis. Note the independent results if we ever get there:
  2607.18518 (Pereira) `m₂² = −6/(5β)`, `m₀² = 3/(5β)`, `A = 3β/ℓ_P⁴`;
  2610.19106 (Gohar) ghost removed if `F″(1) = 0`.
- Literature monitoring — `scripts/arxiv_watch.py` works but needs
  `SSL_CERT_FILE=$(python3 -c "import certifi;print(certifi.where())")` on this
  machine. Never disable verification.
- Linear cosmological perturbations ($f\sigma_8$, full CMB $C_\ell$): deferred
  because Pereira [B4] (arXiv:2609.03082) established a tensor hyperbolicity
  obstruction on FLRW off $\dot H = K/a^2$. Phase 4 therefore restricts strictly
  to **background geometric probes** (BAO, SNe Ia, CMB distance priors, Cosmic
  Chronometers), which depend only on $H(z)$ and are immune to perturbation
  ambiguities.
- *(Previously deferred, now promoted into Phase 4.2)* Λ-Gravity from Entropy
  ([A6], arXiv:2610.34496) — constant Weyl-stationarity $\Lambda$ plus dynamical
  entropic $\Lambda_G(z)$ corrections, tested as Model M2 below.

---

## Phase 4 — Observational cosmology & dark energy verification (DESI + SNe + CMB + CC)

**Goal:** confront GfE's dynamical dark-energy and modified-expansion predictions
against real late-time and geometric cosmological observations — specifically
**DESI DR2 BAO**, **Type Ia Supernovae** (Pantheon+ / DES-Y5 / Union3),
**Planck 2018 CMB compressed distance priors**, and **Cosmic Chronometers $H(z)$** —
benchmarked directly against flat $\Lambda$CDM and CPL $w_0 w_a$CDM.

### Physical framing & honest expectations (recorded before running)

Three structural facts already proven by Phases 1–3 govern what the data can
test and prevent circular interpretation:

1. **Planck-scale vs phenomenological coupling $\tilde\beta \equiv \beta H_0^2$.**
   At the microscopic Planck matching $\beta = \ell_P^2 / (48\pi)$, today's
   dimensionless curvature is $\beta H_0^2 \sim 10^{-123}$, making all GfE
   corrections unobservable in late-time cosmology. Phase 4 therefore treats
   $\tilde\beta \equiv \beta H_0^2 \ge 0$ as a **free phenomenological IR
   coupling** to measure what values of $\tilde\beta$ are allowed, preferred, or
   excluded by DESI + SNe + CMB + CC (and converts the bound to an energy scale
   $M_\beta = \beta^{-1/2}$).
2. **High-redshift admissibility ceiling ($1 - u_k(z) > 0$).**
   The GQRE logarithm requires every eigenvalue of $\Theta_{(n)}$ to remain
   strictly positive (`1 - u_k(z) > 0`). Since curvature grows as
   $H(z)^2 \propto (1+z)^3$ in matter domination (and $(1+z)^4$ in radiation),
   requiring admissibility up to $z_{\text{Ly}\alpha} = 2.33$ already bounds
   $\tilde\beta \lesssim O(10^{-3})$, and requiring admissibility through
   recombination $z_* \approx 1090$ bounds $\tilde\beta$ dramatically tighter.
   Phase 4 explicitly reports **both** late-time-only ($z \le 2.33$) and
   full-history ($z \le z_*$) constraints.
3. **Why three progressive GfE model variants are tested.**
   Phase 3 Rung 2 proved flat-FRW pure-curvature vacuum has no self-accelerating
   solution ($C \le 0$). Testing all three variants separates (a) whether pure
   GfE with matter can mimic dark energy at all, (b) whether $\Lambda$GfE
   entropic corrections improve or worsen the fit to DESI's evolving-DE hint,
   and (c) whether GfE modifies scalar-field quintessence trajectories in a
   DESI-testable direction.

---

### 4.1 Observational data, distance engine & baseline likelihoods — **DONE**

**Implemented modules:**
- `gfe/cosmo/__init__.py`
- `gfe/cosmo/distances.py`: exact vectorized composite Gauss–Legendre flat-FRW
  distances ($D_M, D_H, D_V, D_A, D_L, \mu$), exact Fermi–Dirac massive-neutrino
  evolution ($\sum m_\nu = 0.06\,\text{eV}$, $N_{\text{eff}} = 3.044$), exact
  baryon-photon sound horizon $r_s(z)$ with Aizpuru et al. (2021,
  `arXiv:2106.00428`) $z_d$ and RECFAST-calibrated $z_*$ (matching Planck 2018
  $r_d = 147.09\,\text{Mpc}$, $r_s(z_*) = 144.43\,\text{Mpc}$,
  $100\theta_* = 1.0411$), and CMB compressed distance priors.
- `gfe/cosmo/datasets.py` + `scripts/fetch_cosmo_data.py` + `data/cosmo/`:
  reproducible loaders with SHA-256 verification (`data/cosmo/manifest.json`,
  16 files) and pre-factorized Cholesky covariance matrices:
  1. **DESI DR2 BAO** (`arXiv:2503.14738`, Table IV — 13 measurements + $13\times 13$
     covariance) and **DESI DR1 BAO** (`arXiv:2404.03002`, 12 measurements + cov).
  2. **Type Ia Supernovae** — **Union3** (Rubin et al. 2023, 22 binned nodes +
     $22\times 22$ cov), **Pantheon+** (Brout et al. 2022, 1590 Hubble-flow SNe
     at `zHD > 0.01` + stat+sys cov), and **DES-Y5** (DES Collaboration 2024,
     1829 SNe + `covsys_000 + diag(MUERR_FINAL^2)`), all with shift-stabilized
     exact analytic $M_B$ marginalization.
  3. **Planck 2018 CMB compressed distance priors** — official DESI DR2 Eq. (35)
     CamSpec $(\theta_*, \omega_b, \omega_{bc})$ prior (default) plus Chen,
     Huang & Wang (2019, `arXiv:1808.05724`, Table I) flat $w$CDM and $\Lambda$CDM
     $(R, \ell_A, \omega_b)$ priors.
  4. **Cosmic Chronometers $H(z)$** — Moresco et al. (2012/2015/2016) 15 BC03
     measurements + Moresco et al. (2020, `arXiv:2003.07362`) full systematic
     covariance (`IMF`, `stlib`, `mod_ooo`/`mod`).
- `gfe/cosmo/likelihoods.py`: Cholesky $\chi^2$/$\log\mathcal{L}$ evaluators,
  `JointLikelihood`, and multi-start `fit_lcdm` / `fit_cpl` baseline fitters
  with Hessian uncertainties and AIC/BIC.
- `tests/test_cosmo_likelihoods.py` (14 tests, all pass, zero warnings).

**Verified pass conditions:**
1. Closed-form Einstein–de Sitter, de Sitter, and pure-radiation distances match
   to `< 1e-12` relative error.
2. Analytic $M_B$ marginalization matches explicit 1D numerical profiling on
   Union3, Pantheon+, and DES-Y5 to `< 1e-10` (exact fixed-$M_B$ check `< 1e-11`,
   shift invariance `< 1e-10`).
3. Baseline fits reproduce published DESI DR2 (`arXiv:2503.14738`) Table V/VI:
   - `DESI DR2` $\Lambda$CDM: $\Omega_m = 0.2975 \pm 0.0086$, $r_d h = 101.54 \pm 0.74\,\text{Mpc}$ (pub: $0.2975 \pm 0.0086$, $101.54 \pm 0.73$).
   - `DESI DR2 + CMB` $\Lambda$CDM: $\Omega_m = 0.3006 \pm 0.0038$, $H_0 = 68.35 \pm 0.30$ (pub full Planck+ACT: $0.3027 \pm 0.0036$, $68.17 \pm 0.28$).
   - `DESI DR2 + CMB` CPL: $\Omega_m = 0.351$, $H_0 = 63.70$, $w_0 = -0.444$, $w_a = -1.650$, $\Delta\chi^2 = 8.08$ (pub: $0.353 \pm 0.021$, $63.6^{+1.6}_{-2.1}$, $-0.42 \pm 0.21$, $-1.75 \pm 0.58$).
   - `DESI DR2 + CMB + Pantheon+` CPL: $\Omega_m = 0.3109 \pm 0.0057$, $w_0 = -0.853 \pm 0.056$, $w_a = -0.524 \pm 0.219$, $\Delta\chi^2 = 7.60$.
   - `DESI DR2 + CMB + Union3` CPL: $\Omega_m = 0.3266 \pm 0.0088$, $w_0 = -0.685 \pm 0.091$, $w_a = -0.995 \pm 0.312$, $\Delta\chi^2 = 13.83$.
   - `DESI DR2 + CMB + DES-Y5` CPL: $\Omega_m = 0.3187 \pm 0.0057$, $w_0 = -0.766 \pm 0.059$, $w_a = -0.780 \pm 0.238$, $\Delta\chi^2 = 18.01$.

---

### 4.2 Cosmological GfE model ladder (M1, M2, M3)

**Modules:**
- `gfe/cosmo/models.py`: unified interface returning $H(z)$, $H'(z)$,
  $w_{\text{eff}}(z)$, $w_{\text{DE}}(z)$, $w_\Lambda(z)$, $\Lambda_G(z)$,
  admissibility margin $\min_k(1 - u_k(z))$, and `(00)` constraint diagnostic
  $E_{00}(z)$ for five models:
  - **Baseline B0 — Flat $\Lambda$CDM** ($\Omega_m, H_0, \omega_b$ or $r_d$).
  - **Baseline B1 — Flat CPL $w_0 w_a$CDM** ($\Omega_m, H_0, \omega_b, w_0, w_a$).
  - **Model M1 — Pure GfE + matter & radiation ($\Lambda = 0$):**
    extends the Phase 3 FRW machinery to include pressureless matter
    $\rho_m(z) = \rho_{m0}(1+z)^3$ and radiation $\rho_r(z) = \rho_{r0}(1+z)^4$
    with $\tilde\beta = \beta H_0^2$ as the sole modification to GR. Solves the
    order-reduced modified Friedmann equation for $H(z)$ (checking both the
    [A5] mean-field / value-level modified Friedmann equation and the full
    Eq. (66)–(68) `(00)+(ij)` order-reduced system), explicitly mapping the
    domain boundary $1 - u_k(z) = 0$.
  - **Model M2 — $\Lambda$GfE ([A6], constant $\Lambda$ + dynamical GfE corrections):**
    adds the constant Weyl-stationarity cosmological constant $\Lambda$ to
    Model M1, so $\Omega_\Lambda$ is fixed by spatial flatness ($E_{00}(z=0)=0$)
    and $\tilde\beta = \beta H_0^2 \ge 0$ is a single extra physical parameter
    controlling the zero-free-shape entropic dark-energy correction
    ($\Lambda_G(z)$ + $R_G \ne 3R$ + $D_{\mu\nu}$). Smoothly recovers flat
    $\Lambda$CDM as $\tilde\beta \to 0$.
  - **Model M3 — GfE + dynamical scalar dark energy (extending Phase 3.1):**
    extends `gfe/simulate.py` to evolve a canonical real scalar $\phi(t)$
    (supporting both quadratic $V(\phi) = \frac{1}{2}m^2\phi^2$ and thawing
    exponential $V(\phi) = V_0 e^{-\lambda\phi}$) together with background
    dust + radiation $\rho_m(a) + \rho_r(a)$ from high redshift to $z = 0$
    (or backward from $z = 0$ on-shell initial data), tracking $H(z)$,
    $w_{\text{eff}}(z)$, $w_\Lambda(z)$, $\Lambda_G(z)$, and $E_{00}(z)$, and
    comparing $\tilde\beta > 0$ directly against $\tilde\beta = 0$ GR quintessence.
- `tests/test_cosmo_models.py`.

**Pass conditions:**
1. As $\tilde\beta \to 0$: M1 reduces to Einstein–de Sitter (with radiation),
   M2 reduces to exact flat $\Lambda$CDM (`max |H_M2/H_LCDM - 1| < 1e-8`), and
   M3 reduces to exact GR quintessence + dust/radiation (`< 1e-8`).
2. Full Eq. (66)–(68) consistency: on M2 and M3, the order-reduced trajectory
   maintains free-evolution $|E_{00}(z)| = O(\tilde\beta^2)$ across the entire
   evaluated redshift range (verified by decade scaling $\tilde\beta = 10^{-3} \to 10^{-4}$).
3. Admissibility guard: any parameter point violating $1 - u_k(z) > 0$ on the
   required redshift interval returns a clean domain-rejection sentinel
   ($\log\mathcal{L} = -\infty$) rather than NaN or silent clipping.

---

### 4.3 Statistical inference, model comparison & experimental report

**Modules & scripts:**
- `gfe/cosmo/fit.py`: maximum-likelihood optimization (multi-start Nelder–Mead /
  L-BFGS-B + profile likelihood scan in $\tilde\beta$), Fisher / Hessian errors
  plus lightweight affine-invariant MCMC posterior sampling (pure numpy or
  `emcee` if installed), and information criteria ($\chi^2_{\min}$,
  $\Delta\chi^2$, $\Delta\text{AIC}$, $\Delta\text{BIC}$, 68% / 95% CL bounds
  on $\tilde\beta = \beta H_0^2$ and implied scale $M_\beta = \beta^{-1/2}$).
- `scripts/run_desi_experiment.py`: reproducible CLI driver running the full
  model matrix (`B0`, `B1`, `M1`, `M2`, `M3`) across dataset combinations:
  1. `DESI DR2` alone,
  2. `DESI DR2 + CC`,
  3. `DESI DR2 + CMB`,
  4. `DESI DR2 + CMB + Pantheon+` (plus `DES-Y5` and `Union3` cross-checks),
  5. `DESI DR2 + CMB + SNe + CC`.
- `tests/test_cosmo_fit.py` (including synthetic-data recovery tests verifying
  the fitter recovers injected $\Lambda$CDM and injected $\tilde\beta > 0$
  signals with unbiased posteriors).
- Report written to `docs/validation.md` (§N) and a standalone summary in
  `docs/desi_experiment.md` (tables of $\chi^2$, $\Delta\text{AIC}/\Delta\text{BIC}$,
  95% CL bounds on $\tilde\beta$, reconstructed $w_{\text{eff}}(z)$ & $w_\Lambda(z)$
  vs DESI CPL, and an honest verdict on whether GfE explains, matches, or is
  constrained by DESI + dark-energy observations).

**Pass conditions:**
1. Synthetic injection-recovery test recovers injected $\Lambda$CDM
   ($\tilde\beta = 0$) and injected $\Lambda$GfE ($\tilde\beta > 0$) parameters
   within $1\sigma$.
2. Full dataset matrix runs reproducibly end-to-end with verified data
   checksums, clean domain-boundary handling, and explicit comparison of
   late-time-only ($z \le 2.33$) vs CMB-anchored ($z \le z_*$) constraints on
   $\tilde\beta$.
3. Every negative/null result (e.g., if pure GfE M1 fails to accelerate or if
   DESI+CMB tightens $\tilde\beta \ll 1$ and disfavors GfE over CPL) is reported
   verbatim as a scientific constraint, never massaged.

---

## Open questions

Not blockers, but they should not be lost.

1. ~~**Is `α′ = 1/6` an input or a prediction?**~~ **RESOLVED: `α′ = 1` (prediction).**
2. ~~**The factor 100 in gate B (discrepancy B.1).**~~ **WITHDRAWN:** transcription
   bug in our own test prefactor; Eq. (37) → (38) → (41)/(43) hold exactly.
3. ~~**Eq. (66)–(68) on a non-diagonal metric.**~~ **RESOLVED:** added generated
   non-diagonal Painlevé–Gullstrand Schwarzschild (`g_01 = √(Rs/r)`) and
   Painlevé–Gullstrand de Sitter (`g_01 = −Hr`) backgrounds in `gfe/derivatives.py`
   (`tests/test_nondiagonal_metric.py`); Gate A traces, `Λ_G` coordinate
   invariance, `D_μν = 0` on PG de Sitter, `O(β²)` protection on PG Schwarzschild,
   `∇·LHS = 0` (`< 1e-9`), and the full 4D massive-scalar Noether identity
   (`∇^μ E_μν + κ(∇_μ J^μ − G_(0)V′)∂_νψ = 0`, `< 1e-7`) all pass with zero
   metric-slot discrepancies.

---

## Remaining sequence

Phases 1, 2, 3.0, 3.1, all hygiene & hardening items, and Phase 4.1 (verified
observational datasets, distance engine, and DESI DR2 Table V/VI baseline
likelihoods) are complete. What remains:

1. **Phase 4.2 (`gfe/cosmo/models.py`)** — cosmological background solvers for
   all three GfE model variants (M1 pure GfE + matter, M2 $\Lambda$GfE,
   M3 GfE + dynamical scalar dark energy) with exact GR limits, $O(\tilde\beta^2)$
   constraint monitoring, and high-$z$ admissibility bounds.
2. **Phase 4.3 (`gfe/cosmo/fit.py`, `scripts/run_desi_experiment.py`)** —
   joint parameter estimation, model comparison ($\Delta\chi^2$, AIC/BIC),
   95% CL bounds on $\tilde\beta = \beta H_0^2$, reconstructed $w_{\text{eff}}(z)$
   / $w_\Lambda(z)$, and full experimental report (`docs/desi_experiment.md` +
   `docs/validation.md` §N).
3. **Optional deferred physics target** — static spherically symmetric relaxation
   around Schwarzschild to probe the $O(\beta^2)$ ($r^{-4}$ / $C^3$) corrections.
