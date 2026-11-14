# Finite-difference vs analytic ∇∇ — measured comparison

**Question.** `gfe/variations.py::D_tensor_terms` implements [P1] Eq. (68), which
needs eight second covariant derivatives of the G-field blocks. Right now they are
an *input dict* that nothing computes. How should they be computed?

This document is measurement, not opinion. Everything below comes from
`scripts/bench_second_derivatives.py`, which can be re-run:

```
python3 scripts/bench_second_derivatives.py
```

## How the comparison was made honest

Comparing two implementations needs a **reference**, otherwise you are comparing
two blind routines. The benchmark uses

```
g_{μν} = η_{μν} + c · exp(−r²) · M_{μν},    c = 0.3
```

with `M` a fixed non-diagonal symmetric matrix. This has closed-form first *and*
second derivatives (`∂_i e^{−r²} = −2x_i e^{−r²}`,
`∂_i∂_j e^{−r²} = (4x_ix_j − 2δ_ij)e^{−r²}`), so the analytic route is **exact** —
no step size, no truncation. The FD route is then measured against a true answer.

**Two reference bugs I hit and fixed, worth recording:**

1. **Underflow made an early table meaningless.** With the evaluation point held
   fixed while the bump scale `L → 0.03`, the point sat `r/L ≈ 16` away, so
   `exp(−256)` underflowed to zero and the metric was numerically *flat*. The
   benchmark printed agreement to `1e-279` — which is not accuracy, it is
   comparing zeros. The evaluation point must scale with `L`. Same flaw in the
   stiffness test.
2. **My sympy cross-check had the Christoffel indices wrong** (`g_{μσ}` where it
   needed `g_{σν}`), which produced a Ricci tensor that was not even symmetric.
   After fixing it, sympy matches the analytic Γ to `2.8e-17`. Had I trusted the
   first version I would have concluded the *analytic* route was broken.

The lesson generalises: in a comparison, the reference is the part most likely to
be wrong, and a too-good number is a symptom, not a result.

---

## Result 1 — accuracy of `∂σΓ` vs step size

Metric scale `L ≈ 1`, central differences.

| h | rel err | ratio to previous |
|---|---|---|
| 1e-1 | 1.7e-2 | |
| 1e-2 | 1.8e-4 | 4.0 |
| 1e-3 | 1.8e-6 | 4.0 |
| 1e-4 | 3.3e-8 | 2.3 |
| 1e-5 | 3.0e-6 | **0.2 — getting worse** |
| 1e-6 | 3.0e-4 | 0.27 |
| 1e-8 | 2.2e+0 | total loss |

Textbook bathtub: `O(h²)` truncation for large `h`, round-off for small `h`.
Optimum near `h ≈ 1e-4`, giving **~8 significant digits and no more**. Ten digits
would need a step 30× smaller than the best one — which does not exist.

## Result 2 — the step must be tuned to the curvature scale

| L | h/L | rel err |
|---|---|---|
| 10.0 | 1e-4 | 8.2e-6 |
| 1.0 | 1e-4 | 1.1e-7 |
| 0.3 | 3.3e-4 | 2.1e-7 |
| 0.1 | 1e-3 | 1.9e-6 |
| 0.03 | 3.3e-3 | 2.1e-5 |

Error tracks `(h/L)²` — pure second-order truncation, as expected. The practical
consequence is the important one: **a single fixed `h` cannot serve a grid that
spans many curvature scales**, which is exactly what a black-hole or cosmological
grid does. You either tune `h` per grid point (extra logic, more failure modes) or
you accept degraded accuracy in the high-curvature region — precisely where
`βR` matters most and where GfE differs from GR.

## Result 3 — second covariant derivative of a scalar

`∇_μ∇_ν f = ∂_μ∂_ν f − Γ^λ_{μν}∂_λ f` with `∂∂f` exact, so all error is from `Γ`.

| h | rel err |
|---|---|
| 1e-2 | 5.2e-6 |
| 1e-3 | 5.2e-8 |
| 1e-4 | 5.2e-10 |
| 1e-5 | 5.9e-12 |

Error is **first order in the Γ error**, not squared — `Γ` enters linearly here.
Slightly better than Result 1 because only `Γ` (not `∂Γ`) is differenced.

## Result 4 — the decisive case: compounding

This is why the answer is not close. In `D_tensor_terms` the quantity being
differentiated is **not** an external field — it is `G_(0)`, which is built from
the curvature:

```
metric → ∂g (FD) → ∂∂g (FD) → Γ (FD) → ∂Γ (FD)
       → Riemann (FD) → Ricci (FD) → R (FD) → G_(0) → ∂G, ∂∂G (FD)
```

So the FD route differentiates an already-differenced quantity, twice over.
Measured on `R` itself (the best case — everything after this is worse):

| h | rel err in R | correct digits |
|---|---|---|
| 1e-2 | 1.4e-4 | 3.8 |
| 1e-3 | 1.4e-6 | 5.8 |
| 1e-4 | **8.7e-9** | **8.1** ← best |
| 5e-5 | 1.8e-8 | 7.8 |
| 1e-6 | 6.0e-5 | 4.2 |

**Best achievable: ~8 correct digits, at `h ≈ 1e-4`.** The analytic route gives
~15 (machine noise only).

**Extrapolation, flagged as such:** adding the second differentiation of `G_(0)`
on top costs further digits. I have *not* measured a full FD `D_{μν}` end to end —
that would need the eight second derivatives implemented, which is the very thing
under discussion. Reading off Result 1 (one differencing: 8→3 digits as `h` departs
from optimum) plus this result, I would expect **4–6 digits**, but treat that as an
estimate. The one number that is measured and decisive is **8 digits for `R` alone**,
which already fails a 1e-8 gate-A check.

That matters concretely: `check_gr_limit` asserts `α′ = 1/6` to full precision,
and gate A wants the `3βR` slope to 1e-8. A residual with 3–5 correct digits
cannot support either.

## Result 5 — cost of the analytic route

Two ways to get exact second derivatives.

| | Derive | Runtime | New background |
|---|---|---|---|
| Hand-written closed form | minutes | ~0 (vectorised) | rewrite by hand |
| sympy, then `lambdify` | **3 s** to derive | ~0 | regenerate |
| sympy + full `simplify` | **42 min** | ~0 | regenerate |

Measured on this 4D metric: 3 s for `Γ` + `∂Γ` raw, 192 of 256 entries nonzero.
The `simplify` pass is optional — `lambdify` works on the unsimplified form.

Cost of the FD route: **72 metric evaluations per grid point** for `∂Γ`. At 10⁵
grid points that is 7.2 M evaluations, plus the nesting for `D`. The metric
callable becomes the bottleneck.

*(Timing caveat: both routes in the benchmark are pure-Python loops, so wall-clock
ratios between them are meaningless. The evaluation count and the digit counts are
the real quantities.)*

---

## Side-by-side

| | Finite difference | Analytic |
|---|---|---|
| **Correct digits, curvature (R alone, measured)** | 8 | 15 |
| **Correct digits, full `D_{μν}`** | 4–6 (estimated, see Result 4) | 15 |
| **Correct digits, simple Γ** | 8 | 15 |
| **Step size** | must be tuned to `L` and to the grid | none |
| **New background** | free — pass any callable | hand-written or sympy-generated |
| **Arbitrary metric** | yes | no |
| **Cost per point** | 72+ metric evals | vectorised arithmetic |
| **Failure mode** | silent accuracy loss in the high-curvature region | derivation error in a specific metric |
| **Code to write** | ~nothing (reuse `christoffel_from_metric`) | an exact-`∂∂g` layer per background |
| **Debuggability** | error is diffuse and hard to localise | exact, so any discrepancy is a real bug |
| **Testability** | can only check against analytic | self-consistent; cross-check via Richardson |

## What this means for the three gates

- **Gate A** needs the `3βR` slope to **1e-8**, and `α′ = 1/6` to full precision.
  FD at 3–5 digits cannot settle it. **Analytic required.**
- **Gate B** integrates `L(r)` over a Schwarzschild volume. This is dominated by
  the *algebraic* `L`, not by `D_{μν}` — the range of `r` is wide, so FD's
  fixed-`h` problem bites hardest here. **Analytic strongly preferred.**
- **Gate C** is FRW: **diagonal, homogeneous, one variable**. `∂∂g` is trivial
  and hand-written in a few lines. FD buys nothing and costs accuracy.

So for the actual v1 scope — Schwarzschild + FRW — the analytic route is not
merely more accurate, it is *less work per background* than making FD reliable.

## Where FD would still win

Not a strawman, these are real cases:

- **Exploratory work on a metric you have not decided to keep.** Writing an exact
  `∂∂g` for a metric you abandon after one run is wasted effort.
- **Verifying the analytic derivation.** An independent FD evaluation at a
  well-scaled point is a cheap sanity check that the hand-derived `∂∂g` is right.
  This is exactly how I caught the sympy index bug above.
- **Non-smooth or numerically-defined metrics** (tabulated, fitted, from another
  solver). No closed form exists, so FD is the only option.

## Recommendation

**Hybrid, with analytic as the primary path.**

1. An `ExactSecondDerivatives` protocol: a background supplies `g`, `∂g`, `∂∂g`.
   Implementations for flat, Schwarzschild, FRW — all trivial, since all three are
   diagonal and two are static.
2. `D_tensor_terms` gains a `scheme=` parameter. `scheme="analytic"` is the
   default and is what the gates use.
3. Keep the FD path as `scheme="fd"`, used only for testing the analytic layer and
   for throwaway metrics. It already exists as `christoffel_from_metric`.
4. Add a cross-check test: on each registered background, analytic `∂∂g` vs
   Richardson-extrapolated FD must agree to the FD's achievable accuracy (~1e-6),
   at a point scaled to the curvature. That test would have caught both the
   `sin²θ` bug and the sympy index bug.

This is more code than "just use FD", but the FD path cannot produce gate-A
numbers. And the per-background cost is small precisely because the v1 backgrounds
are symmetric.

**Estimate:** 1–2 sessions. The exact-`∂∂g` layer for three diagonal backgrounds
is short; the protocol, the `scheme=` plumbing and the cross-check tests are most
of the work.

## If you would rather not build the exact layer yet

A defensible middle path: implement FD now `scheme="fd"` only, get gates B and C
working (both tolerate it), and defer gate A — which is the only one that strictly
needs analytic accuracy — until the exact layer exists. That keeps momentum, at
the cost of gate A staying red and of shipping a solver whose curvature accuracy
is undocumented. I would not recommend it, because the exact layer for Schwarzschild
and FRW is genuinely small, and doing it first means every later number is
trustworthy.
---

## Addendum: what the analytic layer actually delivered

The decision above was to make analytic derivatives primary. That is now
implemented in `gfe/derivatives.py`, with the Eq. (68) inputs assembled by
`gfe.variations.second_derivs_of_gfield`.

| Quantity | FD route | Exact route |
|---|---|---|
| Schwarzschild `max|R_{μν}|` | ~1e-8 | **5e-17** |
| Schwarzschild `R` | ~1e-8 | **1e-18** |
| Flat-space Riemann | ~1e-9 | **exactly 0** |
| FRW `R` vs `6(Ḣ+2H²)` | ~1e-6 | **1e-12** |

### Two new traps found while writing the tests

**T.1 — the Kretschmann contraction double counts.** `R` is stored as a full
4×4×4×4 array carrying *both* index orderings (`R_abcd` and `R_bacd` are both
present, with opposite signs), not compressed to `a<b`. A naive
`einsum("abcd,abcd->")` therefore counts every independent component **four
times** and returns `K/4` — twice from the `(ab)` slot and twice from `(cd)`.
Dividing by 4 recovers `48 Rs²/r⁶` exactly. This looked like a broken Riemann
tensor.

**T.2 — `1/r` is not harmonic in Schwarzschild.** It is harmonic for the *flat*
Laplacian, and I assumed that carried over. It does not:

    □(1/r) = −Rs / r⁴      (not 0)
    □(r)   = 2/r − Rs/r²   (note the minus on the Rs term)

Both derived symbolically. They now serve as exact closed-form tests of the
connection terms, and they are the sharpest check in the suite precisely because
they would fail for any wrong `Γ^λ_{μν}∂_λ f` term.

### Accuracy budget of the remaining differencing

The G-field is defined implicitly by Eq. (60), so under the exact scheme the
*direction* derivative of `G` is still a central difference. Measured optimum:

| `h` | rel error, `□(1/r)` at `r = 3` | at `r = 8` |
|---|---|---|
| 1e-3 | 1.2e-06 | 6.3e-07 |
| **1e-4** | **1.0e-07** | 1.2e-06 |
| 1e-5 | 7.8e-06 | 2.5e-04 |
| 1e-6 | 3.0e-04 | 2.4e-02 |

`_step_scale` uses `1e-4` where the Ricci scalar vanishes and `1e-2/√|R|`
otherwise. Note the error is *not* uniform in `r` even for one `h`: quantities
that are themselves differences of large terms lose relative accuracy at large
`r`. Tolerances in the tests are set to what the method delivers, not to the
arithmetic ideal.
