# Validation report

Gates A (GR limit), B (Schwarzschild area law), C (Friedmann recovery).

| Gate | Status | Notes |
|---|---|---|
| A — GR limit | **PASSES** | `L = 3βR` to 1e-9, all three sectors contribute `R` (§Gate A) |
| B — area law | **PASSES** | `S/(CA/4G) -> 1` to 5e-9; B.1 and B.2 withdrawn (§Gate B) |
| C — Friedmann | **PASSES** | `Σ z_k u_k → 3βR` exactly; [A5] table from `α/β = 48πG` (§Gate C) |
| Known-answer audit (A–G) | **PASSES (90/90)** | `∇·LHS = 0` to `5e-12`–`6e-11` on all four curved backgrounds (§J) |

---

## Gate B — Schwarzschild area law

Source: [P2] arXiv:2501.09491v3.

### B.0 Verified

The **Lagrangian** Eq. (34) is clean and fully checked:

$$L = -\ln\left[\left(1-\tfrac{2\beta_G R_s}{r^3}\right)^2\left(1+\tfrac{\beta_G R_s}{r^3}\right)^4\right]$$

- agrees with the eigenvalue route $L = -\sum_\lambda \ln\lambda$ to $10^{-12}$;
- $L\to0$ as $r\to\infty$ (flat space has zero action density);
- the positivity threshold $r_0 = (2\beta_G R_s)^{1/3}$ reproduces the
  $R_s > R_0 = \sqrt{2\beta_G G}$ condition.

Tests: `tests/test_area_law_reference.py`, all non-`xfail` cases.

### B.1 and B.2 — WITHDRAWN

Both were recorded as discrepancies between [A3] Eq. 37, 38 and 41/43. **Neither
is a discrepancy.** All three are mutually consistent, and the earlier analysis
was wrong in two separate ways.

**What went wrong.** The claim was that the $R_s\ln R_s$ coefficient "cancels
exactly", leaving a coefficient "not the $64\pi\ln(3/2)$ of Eq. (38)", and hence
a factor of 100. It was checked numerically and found wanting:

| $R_s$ | bracket$/R_s$ (literal float64) | 50-digit arithmetic |
|---|---|---|
| $10^2$ | 0.0243278765 | 0.0243279065 |
| $10^4$ | 0.0243273438 | 0.0243279065 |
| $10^6$ | **0.0163840000** | 0.0243279065 |
| $10^8$ | **−171.7986918** | 0.0243279065 |

The true value is the constant 0.0243279065. The literal form has four terms of
order $R_s^3\ln R_s$ cancelling to $O(R_s)$: at $R_s=10^5$ that is 13 of ~16
digits, so beyond $R_s\sim10^6$ the printed expression evaluated in float64 is
pure cancellation noise. The "factor 100" was that noise, plus a scan over $R_s$
at fixed $M$ while substituting $R_s = 2GM$ — mixing the two changes the
functional dependence.

Measured, with $M$ and $R_s$ kept consistent:

| $M$ | Eq. 37 / Eq. 38 | Eq. 37 / Eq. 43 |
|---|---|---|
| 50 | 0.999877 | 0.999877 |
| 200 | 0.999992 | 0.999992 |
| 1000 | 1.000000 | 1.000000 |

So Eq. 37 → Eq. 38 → Eq. 41/43 exactly, with $C = 32\ln(3/2)\,\beta_G\tau'$.
Nothing is blocked, and open item 3 is not a blocker for gate B.

**Fixed as a side effect:** `gfe.validate.area_law.closed_form` now uses the
regrouped form

$$a\left[\ln\frac{a^3}{(a-2c)(a+c)^2}\right] + b\ln(a-2c) - 2c\ln(a+c) + 6c\ln\tfrac32$$

with the first bracket built from `log1p`, which is accurate to $R_s = 10^{12}$
instead of failing at $10^6$. Two tests pin it
(`test_closed_form_is_numerically_stable_at_large_rs`,
`test_eq37_asymptotes_to_eq38`).

The old `xfail` markers on `test_S37_reproduces_S38_at_large_Rs` and
`test_area_law_normalisation_from_S37` were **removed**: those two tests now pass
as ordinary asserts in `tests/test_gate_b.py`.

---

## Gate B — Schwarzschild area law

Source: [A3] arXiv:2501.09491v3. Driver: `gfe/validate/area_law.py`,
run with `python3 scripts/run_gate_b.py`.

### Result: **PASSES**

The Lagrangian is, from the flattened 2-form block,

$$L(r) = -\ln\left[\left(1-2\beta G\frac{R_s}{r^3}\right)^{\!2}
\left(1+\beta G\frac{R_s}{r^3}\right)^{\!4}\right]$$

defined for $r > r_0 = (2\beta GR_s)^{1/3}$, and the entropy is the volume
integral of $(\tau'\!/\ell_P^4)\sqrt{|g|}\,L$ with $\tau = 4GM\tau'$.

| $M$ | $R_s$ | $S$ | $S/(CA/4G)$ |
|---|---|---|---|
| 50 | 100 | 4076.174829 | 0.999998767 |
| 100 | 200 | 16304.714396 | 0.999999692 |
| 200 | 400 | 65218.872665 | 0.999999923 |
| 400 | 800 | 260875.505756 | 0.999999981 |
| 800 | 1600 | 1043502.037765 | 0.999999995 |

with $C = 32\ln(3/2)\,\beta\tau' = 12.974883\,\beta\tau'$ at $\beta=0.01$.

Checks, all passing:

1. **Agreement with the closed form.** Independent `quad` integration of $L$
   reproduces [A3] Eq. 37 verbatim to $3\times10^{-10}$ at $M=50$. This is the
   load-bearing check: a wrong measure or integrand could not agree.
2. **Area proportionality.** $S/(CA/4G) \to 1$ monotonically, reaching
   $1-5\times10^{-9}$ at $M=800$; the residual is the expected $O(1/M^2)$.
3. **Doubling.** Doubling $M$ at fixed couplings scales $S$ by $4.0000001$.
4. **Linear in $\beta$.** $C/\beta$ is constant to $1\times10^{-8}$ over a 40×
   range in $\beta$.
5. **Vanishing at the edge.** $S \to 0$ monotonically as $R_s \to R_0$;
   measured $S(R_0\cdot1.001)/S(R_0\cdot1.5) = 6.7\times10^{-3}$.

### Things that are NOT asserted, deliberately

- **$S > 0$ is not a check.** Per `docs/formalism.md` §7 item 7, $G$ is not
  required to be a density matrix, so the QRE need not be positive. On
  Schwarzschild $L$ *is* positive, but because $L = 6x^2 + O(x^3)$ is even in the
  curvature factor — not because of a sign convention.
- **The absolute magnitude is not a check.** $S \propto \tau'$, a free
  normalisation, so only the shape ($S$ vs $R_s$, $S$ vs $M$) is meaningful.

### Two numerical traps recorded

- **$r_0$ is a logarithmic singularity of $L$**, not a smooth endpoint. A uniform
  grid converges only as $1/n_r$ (measured $9.7\times10^{-4}$ at $n_r=2\times10^4$,
  still $6.9\times10^{-6}$ at $2\times10^6$). Adaptive quadrature reaches $1e-8$
  with a few hundred evaluations. QUADPACK emits `IntegrationWarning` about
  roundoff near the edge; the result has already converged (identical at
  subdivision limits 400, 2000 and 10000), so the warning is suppressed in
  `entropy()` rather than left to fail the suite.
- **The printed Eq. 37 cannot be evaluated in float64** for $R_s \gtrsim 10^6$
  (see B.1 above). Hence the regrouped form.

---

## Gate C — Friedmann recovery

Source: **[A5] arXiv:2510.22545v5**. Driver: `gfe/validate/friedmann.py`, run
with `python3 scripts/run_gate_c.py`.

### Result: **PASSES**

The claim under test is [A5]'s abstract: *"In the low energy, small curvature
regime with perfect-fluid matter and radiation, GfE solutions are well
approximated by Friedmann cosmologies."*

[A5] is explicit that this is an **approximation, not an exact solution**: they
insert the GR Friedmann universe with the G-field set to the identity,
$\tilde G\tilde g^{-1} = \tilde I$, into the full GfE action, by analogy with
inserting a mean-field solution to estimate fluctuations (their
Ginzburg-criterion remark). So gate C tests the scaling *structure* of that
substitution, which is where [A5] makes exact statements.

#### The five modes

For homogeneous, isotropic $\tilde G\tilde g^{-1} = \tilde I - \tilde U$ the
flattened operator has five distinct eigenvalues with $z_k = 1,1,3,3,3$, and

$$u_k = \beta R_k - \alpha M_k, \qquad \mathcal{L} = -\sum_k z_k\ln(1-u_k)$$

[A5]'s Table gives $\omega_k$ in $u_k = \omega_k H^2$. **The load-bearing
detail is the coupling.**

> [A5] line 263 fixes $\alpha'/(3\beta') = 16\pi$, hence
> $\alpha/\beta = 3\cdot 16\pi G = 48\pi G$, **not** $8\pi G$.

With $48\pi G$ all five entries reproduce exactly; with $8\pi G$, $k=1$ and
$k=2$ are wrong for every fluid. Measured:

| fluid | $\omega_0$ | $\omega_1$ | $\omega_2$ | $\omega_3$ | $\omega_4$ | match |
|---|---|---|---|---|---|---|
| radiation | 0 | 15/2 | −1/2 | −2 | 2 | ✓ |
| dust | 3 | 21/4 | −3/4 | −1 | 2 | ✓ |
| vacuum | 12 | −3/2 | −3/2 | 2 | 2 | ✓ |

This is an **independent confirmation of the $48\pi$** in the gate-B $\beta$
convention. Two different papers, two different routes.

Over general $w$: $\omega_0/\beta = 3(1-3w)$, $\omega_1/\beta = 3(7+9w)/4$,
$\omega_2/\beta = 3(w-1)/4$, $\omega_3/\beta = -(1+3w)$, $\omega_4/\beta = 2$.

#### The low-energy limit is exactly gate A

The curvature-only part of the degeneracy-weighted sum is

$$\sum_k z_k\,\omega_k^{\rm curv} = \frac{3R}{H^2}
\quad\text{exactly, for every } w$$

so $\sum_k z_k u_k \to 3\beta R$ — gate A's $L = 3\beta R$ recovered in FRW
variables. A genuinely different route to the same coefficient.

The **matter** part shifts this: $\sum_k z_k\omega_k^{\rm full} = -9(w-1)$, which
differs from $3R/H^2$ by $-18w$, i.e. by the matter trace. The two coincide only
at $w=0$, which is precisely why a check run only on dust would miss the
distinction. Both functions exist separately (`curvature_omega`, `where_omega`)
and the tests assert the difference.

#### The rate

$L = -\sum z_k\ln(1-u_k) = \sum z_k(u_k + u_k^2/2 + \dots)$, so away from the
matter trace the correction is second order in $u$. Measured slope of
$|L - 3\beta R|$ vs $H$ in the dust era: **4.0002**, i.e. $O(H^4)$.

| $H$ | $L$ | $3\beta R$ | $\vert L-3\beta R\vert$ |
|---|---|---|---|
| 0.5 | 2.251665e-03 | 2.250000e-03 | 1.665e-06 |
| 0.125 | 1.406315e-04 | 1.406250e-04 | 6.500e-09 |
| 0.03125 | 8.789088e-06 | 8.789063e-06 | 2.539e-11 |

#### Checks performed

1. All three rows of [A5]'s Table, plus the discriminating test that $8\pi G$
   fails.
2. The five curvature modes measured from the **exact-derivative layer**, not
   from the formula being tested, agree to 1e-7.
3. $\sum_k z_k u_k^{\rm curv} = 3\beta R$ to 1e-12 for $w \in \{0, -1/2, -1/3\}$.
4. $L$ finite and $E = \sum z_k[G_k - 1 - \ln G_k] \ge 0$ for
   $t \gg \sqrt{\omega_{\max}}$, as [A5] requires.
5. The $O(H^4)$ convergence rate above.

### Three printed errors in [A5] Eq. (Rk)

All verified numerically against exact derivatives; **none changes any result**,
and the tabulated $\omega_k$ are correct.

1. **$R_0^{\ 0} = 3\dot a/a$ is dimensionally wrong**; it must be $3\ddot a/a$.
   Measured on $a = t^{2/3}$ at $t=2$: exact $R^0_{\ 0} = -1/6$,
   correct $3\ddot a/a = -1/6$, printed $3\dot a/a = +1$. Not a matter of
   convention — the printed form has the wrong dimension.
2. $R_i^{\ ji}$ should be $R_i^{\ i}$ (no sum on $j$).
3. $R_{ij}^{\ ij}$ likewise needs no sum; the text says so but the notation
   suggests otherwise.

### Excluded on purpose: radiation and de Sitter

- **Radiation era.** Flat radiation FRW is conformally flat, $R = 0$
  identically, so $\sum z_k u_k^{\rm curv} = 0$ too and the ratio is $0/0$. $L$
  does *not* vanish there — what remains is the matter contribution
  $-\alpha\cdot 18w H^2$, so $L = O(H^2)$. Comparing it to "$3\beta R = 0$"
  measures the matter term and yields slope 2 instead of 4. That is correct
  physics; the check is restricted to $w \ne 1/3$ rather than being a failure.
- **de Sitter ($w=-1$).** No power-law expansion history exists; it is signalled
  by `exponent is None` and not silently extrapolated.

### What gate C does NOT claim

Gate C does not solve the modified Friedmann equations. It checks that the
GfE Lagrangian *evaluated on* a Friedmann background, with $\tilde G = \tilde I$,
reduces to $3\beta R$ in the low-energy limit at the stated order. That is
exactly the approximation [A5] makes, and it is what "GfE solutions are well
approximated by Friedmann cosmologies" means at this order. A genuinely modified
$H(a)$ would need the full modified field equations solved, which is phase 3
work and depends on the $\tilde G \ne \tilde I$ dressing. It is *not* blocked on
the $\beta$ normalisation, which is now pinned ([P6] Eq. (Geff)).

---

## D. Discrepancy: the printing of $\Lambda_G$ in [P7]

[P7] arXiv:2611.09737 Eq. (11) prints

$$\Lambda_G = \frac{1}{2\beta}\mathrm{Tr}_F\left(G^{-1} - \ln G\right)$$

Every other source prints

$$\Lambda_G = \frac{1}{2\beta}\mathrm{Tr}_F\left(\tilde G - \tilde I - \ln\tilde G\right)$$

([P1] Eq. 64; [P3] Eq. 16; [P6] Eq. 153; [B6] Eq. 32). The two differ materially:

| $G$ | $G-1-\ln G$ | $G^{-1}-\ln G$ |
|---|---|---|
| 0.9 | $+0.005361$ | $+1.216472$ |
| 1.0 | $0$ | $1.0$ |
| 1.01 | $+0.000050$ | $+0.980149$ |
| 2.0 | $+0.306853$ | $-0.193147$ |

The [P7] form does **not** vanish at $G = I$, contradicting [P1]'s stated result
that $\Lambda_G$ is positive but very small with first non-trivial term quadratic
in $\tilde\epsilon$, and contradicting [P6] Eq. (154)
$\Lambda_G = \tfrac14\beta\,\mathrm{Tr}(\tilde\epsilon^2) + O(\tilde\epsilon^3)$.
It can also go **negative** at $G=2$, contradicting $\Lambda_G \ge 0$.

**Verdict:** a typesetting error in [P7] — most likely $G^{-1}$ where $\tilde G$
was intended. We keep [P1]'s form (`gfe.forms.lambda_G`, test #7).

### D.1 Theta_(1) index convention — RESOLVED: [P1] Eq. (57) is a typo

[P1] Eq. (57) writes $[\Theta_{(1)}]^\nu{}_\mu$ with **both** indices down;
[P7] Eq. (16)-(17) and [P1]'s own Eq. (10) are consistent only with one index
raised. The two matrices are different, so this had to be decided rather than
tolerated.

**Resolution (measured).** The all-lower form is wrong. On a non-diagonal
Lorentzian metric the raised form reproduces the closed form of [P1] Eq. (20),
$L=-\ln(1+\alpha|\nabla\phi|^2)$, and the all-lower form does not:

| background | raised | all-lower | closed form |
|---|---|---|---|
| diag + off-diagonal, $\alpha=0.4$ | 0.059356907 | −0.144965770 | 0.059356907 |
| 6 random Lorentzian metrics | matches to 1e-12 | never matches | reference |

The agreement is exact, not approximate, which is what makes it decisive: the
raised form is *algebraically* the same object as Eq. (20). Two further
observations point the same way:

- the raised form is a genuine $(1,1)$ tensor, so its eigenvalues are
  basis-independent; the all-lower form is not even symmetric once the induced
  metric is non-symmetric, so $\lambda_{\mathcal G}$ would depend on the chart;
- the all-lower form never reproduced any of the six random cases.

`gfe.matter.theta_sectors` already used the raised form. What changes is the
status of the discrepancy: it is no longer an open conflict but a recorded
erratum in [P1] Eq. (57). The G_(1)-type terms in Eq. (68) can therefore be
wired without a convention caveat.

Test: `test_raised_index_theta1_is_the_one_that_reproduces_the_closed_form`.

---

## Gate A — GR limit

Target: $L \to 3\beta R$ at leading order ([P1] Eq. 45), and the equations reduce
to Einstein with $\Lambda=0$. Quantify the slope on a log-log plot
(`docs/formalism.md` §8).

Driver: `gfe/validate/gr_limit.py`. Run: `python3 scripts/run_gate_a.py`.

### Result: **PASSES**

Decompose $\Theta_{(n)} = I_{(n)} - \beta X_{(n)} + O(\beta^2)$. Then
$L = \beta\sum_n \mathrm{Tr}\,X_{(n)} + O(\beta^2)$, so "3$\beta R$" is exactly

$$\mathrm{Tr}\,X_{(0)} + \mathrm{Tr}\,X_{(1)} + \mathrm{Tr}\,X_{(2)} = 3R.$$

Measured against the exact-derivative backgrounds:

| background | $R$ | $\mathrm{Tr}X_0/R$ | $\mathrm{Tr}X_1/R$ | $\Theta_2$ block $/R$ |
|---|---|---|---|---|
| FRW $a=t^{2/3}$ | 0.333333 | 1.000000000 | 1.000000000 | 1.000000000 |
| FRW $a=t^{1/4}$ | −0.333333 | 1.000000000 | 1.000000000 | 1.000000000 |
| FRW linear | 1.208087 | 1.000000000 | 1.000000000 | 1.000000000 |

$L = 3\beta R$ to **1e-9** (coefficient `0.999999999`), and $L$ is linear in
$\beta$ over four decades (log-log slope 0.999988). On Ricci-flat Schwarzschild
the $\Theta_2$ trace vanishes to 1e-12, as it must when $R = 0$.

### Finding A.1 — WITHDRAWN (it was a bug here, not a defect in the theory)

An earlier pass measured the sector-2 trace at $74\times R$ on one power-law FRW,
$9/8 \times R$ on another, and nonzero on Ricci-flat Schwarzschild, and concluded
that [P1] Eq. (42) and Eq. (45) were mutually inconsistent. **That was wrong.**

Root cause: `default_form_metric` returns the **contravariant** $g_{(2)}$, built
from $g^{-1}$, and it was being handed to `flatten_2form` as the `gF` factor while
`G_(2)` itself was covariant. `flatten_2form` forms $G_F (g_F)^{-1}$, so a
wrong-slot $g_F$ leaves a wrong normalisation. Four call sites were affected:
`forms.flatten_form`, `matter.theta_sectors`, `variations._theta_blocks_from_g`,
`variations.vacuum_gfield_blocks`, plus `jet.form_metric_jet` in the jet layer.

Both papers agree with the theory and against the old conclusion:

- [P1] §III justifies $\mathrm{Tr}_F\Theta_{(n)} - \binom{d}{n} = -\beta R$
  "since the trace of the Ricci tensor as well as the trace of the Riemann tensor
  are both equal to the Ricci scalar";
- [B5] (arXiv:2611.09737) App. A gives the normalisation needed to make that
  concrete: in the diagonal two-form basis the curvature endomorphism has
  eigenvalues $2K_{ab}$ with $K_{ab} = R_{abab}/(g_{aa}g_{bb})$.

Measured, $\sum_{a<b} 2R_{abab}/(g_{aa}g_{bb}) = R$ to machine precision on all
three backgrounds — an identity, and the check that settled the question.
`tests/test_gate_a.py::test_sector_two_trace_matches_the_eigenvalue_formula_from_arxiv_2611_09737`
pins it, and `test_sector_two_reproduces_the_scalar_curvature` pins the block
itself.

**Consequence:** $\kappa_{\rm GR} = \alpha/(6\beta) = 8\pi G_N$ and hence $\alpha' = 1$,
which was already unaffected, stands. Nothing else in the four discrepancies in
this file is touched.

### Side findings about [P1], recorded but not acted on

- **$\ell_P$ powers — RESOLVED, they are not inconsistent.** Line 396 writes
  $\beta = \beta'\ell_P^2$, line 556 writes $\alpha = \alpha'\ell_P^4$, and lines
  219/396 write $\alpha = \alpha'\ell_P^d$. Since $d = 4$ is the only dimension
  used, and line 556 is explicitly speaking of it ("in the main body of this
  paper"), $\ell_P^d \equiv \ell_P^4$ and all three statements agree. There was
  nothing to reconcile. The dimensions are forced anyway: $[R] = \text{length}^{-2}$
  (measured, exponent $-2.0000000000$), $[\mathcal{L}_M] = \text{length}^{-4}$, so
  $[\alpha] = \text{length}^4$ and $[\beta] = \text{length}^2$.
- **The $2K_{ab}$ normalisation is only stated for a diagonal basis**, in [B5]
  App. A. It generalises correctly (measured on FRW), but no paper states the
  general form.

`[CLOSED]` The $\beta$ normalisation is now pinned by [P6] Eq. (Geff),
$G_{\rm eff} = \ell_P^4/(48\pi\beta)$, which inverts to
$\beta = \ell_P^4/(48\pi G_N)$ with no freedom; in Planck units
$\beta = 1/(48\pi)$. Note that $\ell_P^2/G_N$ is *dimensionless*, so a $\beta$
written that way returns the dimensionless $\beta'$ rather than $\beta$ — correct
only at $\ell_P = 1$. `gfe.variations.beta_from_newton` uses the $\ell_P^4$ form,
and `alpha_prime_implied` is then exactly $1$ at every $\ell_P$.

## Gate C — Friedmann recovery

**PASSES.** See §Gate C above.

---

## Reproducing

```bash
python3 -m pytest tests/ -q
python3 scripts/audit_known_answers.py
```

Expected: **384 passed, 0 xfailed** in pytest, and **90 of 90 checks passed** in
`audit_known_answers.py` (including Section G `∇·LHS = 0`, resolved in §J below).


---

## E. Phase 3 rung 3: the matter sector — one item closed, one conclusion retracted

**Status: open. One claim withdrawn by the author, one by measurement.** Rung 2
established the curvature-sector constraint (see `gfe/frw_dynamics.py`). Rung 3
asked for the matter sector. A blocker was claimed and withdrawn (§E.1); a
conclusion was drawn and then retracted once the control test was run (§E.2).
Whether the GfE matter sector reduces to GR is **still undecided**.

### E.1 A `[OPEN]` item that was never open

A blocker was previously claimed: that `sum_k z_k M_k` is not the stress-energy
trace `T^mu_mu = rho - 3p`. That comparison was simply the **wrong target**, and
the claim is withdrawn.

[A5] (arXiv:2510.22545) gives, with `d = 4` and `U_mu = (1,0,0,0)`,

```
[M_(1)]^0_0 = (1/2)[ -(1+w) + (1-w)/d ] rho
[M_(1)]^i_j = delta^i_j (1/(2d))(1-w) rho
```

which is *exactly* what `gfe.validate.friedmann.eigenvalues` already had. Taking
the full trace in the 1-form sector with the degeneracy `z = (1,1,3,3,3)` applied
to the five slots `[0, m0, mi, 0, 0]`:

```
sum_k z_k M_k = m0 + 3 mi
              = rho[ -(1+w)/2 + (1-w)/8 + 3(1-w)/8 ]
              = -w rho
```

and therefore

```
L_M = -Tr_F(M g^-1) = -sum_k z_k M_k = w rho = p   (exactly, for every w)
```

**Verified numerically for `w = 0, 1/3, 1/2, 1, -1`: agreement to 1e-14.** So
[A5]'s `M_(1)` is the standard "pressure as Lagrangian" perfect-fluid convention,
`L_M = p`, and there is no normalisation ambiguity to resolve. The item is closed.

### E.2 The rung-3 conclusion is RETRACTED: the test premise was invalid

A conclusion was briefly drawn that "the matter sector does not reduce to GR",
on the basis of

```
C = L - H L_H - Hdot L_Hdot  ~  beta[-36 H^2 - 48 pi G w rho]
```

predicting `C/(beta H^2) = -(36 - 18 w)` on a GR power-law background, measured
as `-36.0093`, `-29.9944`, `-17.9640` for `w = 0, 1/3, 1`. **That conclusion is
withdrawn.** The arithmetic is correct and the discrepancy is not roundoff (the
residual scales exactly linearly in `beta`: `9.29e-3, 9.28e-4, 9.28e-5, 9.28e-6`
at `beta = 1e-3 ... 1e-6`), but it was answering the wrong question, because

> **`C = 0` is not the Friedmann equation when a fluid is present.**

Test that in plain GR, where the answer is known. With `beta = 1/(48 pi G)`,
`alpha = 1`, `L = 3 beta R - rho` and `rho = rho0 (N a^3)^-(1+w)`, evaluate
`dF/dN` of `F(N) = N a^3 L` **on the exact GR solution**:

| `w` | `dF/dN` | `-36 beta H^2` | `alpha w rho` | sum |
|---|---|---|---|---|
| 0 (dust) | −5.968310e−02 | −5.968310e−02 | 0.000000e+00 | −5.968310e−02 |
| 1/3 | −4.973592e−02 | −5.968310e−02 | +9.947184e−03 | −4.973592e−02 |

GR requires `dF/dN = 0`. It is not zero: the method fails in **ordinary GR**,
before any GfE structure enters.

The failure is easy to see in the dust row. `F_M = -rho0 (N a^3)^{-w}`, so at
`w = 0` it is `-rho0`, **independent of `N`** — dust contributes *nothing* to a
lapse constraint. Yet GR demands `3H^2 = 8 pi G rho != 0`. A fluid cannot be
given an `N`-dependence through `rho ~ (N a^3)^-(1+w)`: that ansatz makes dust
invisible and double-counts for `w > 0`. Getting the fluid's lapse dependence
right needs the Schutz formalism (five fluid potentials), not a volume rescaling.

So `-(36 - 18w)` measures a property of the *ansatz*, not of GfE. There was never
a 2-versus-`w` normalisation puzzle: the `-2 rho` that GR "needed" was the
artifact. **Whether the GfE matter sector reduces to GR is currently undecided by
anything in this repo.**

### E.3 What still stands, and what does not

| result | status |
|---|---|
| `L_M = -Tr_F(M g^-1) = w rho = p`, exactly (§E.1) | **stands**, verified 1e-14 |
| rung-1 FRW mode basis `A = [12,3,3,2,2]`, `B = [6,3,1,2,0]`, `sum z = 3R` | **stands** |
| `C == d/dN[N a^3 L]`, agreement 3e-10 | **stands** |
| GR limit of `C` for pure gravity: `-36 beta H^2` | **stands** |
| rung-2 vacuum result: constraint `<= 0`, equality only at `H = 0` | **stands** |
| "matter sector does not reduce to GR" | **RETRACTED** |

The vacuum result survives because a vacuum has no fluid, so no `N`-dependence
ansatz is being guessed: the matter fields are fully dynamical in the reduced
action, and the constraint there genuinely is the `(00)` equation. It reproduces
the GR answer `H = 0`, and matches the raw lapse variation to 3e-10.

### E.4 Consequence for the plan

The matter sector must be handled from the **full field-equation residual**
(`gfe.variations.einstein_residual`, the transcription of [P1] Eq. 66), where the
matter enters as `C_1` currents and `kappa T_{mu nu}` with no fluid ansatz to
guess, or with a proper Schutz fluid action. The reduced minisuperspace lapse
variation is **not** a valid route to a matter Friedmann equation and should not
be used for one.

This is the third item in this file where a "finding about the theory" turned out
to be an artifact of our own method (after Finding A.1 and B.1/B.2). The pattern
is consistent: the negative results are worth exactly as much as the positive
controls behind them, and here the control that would have caught this — running
the same method on plain GR — was missing until asked for.


---

## F. Blocker found before building the matter sector: `R_G != R` at `G = I`

**Status: OPEN. This is the current frontier, and it stops the matter sector.**
The instruction for rung 3 was "run the method on the known-answer limits first".
Doing that immediately exposed a defect that would otherwise have been buried
under a matter calculation, and it is recorded here rather than worked around.

### F.1 The known answer

`gfe.variations.einstein_residual` implements [P1] Eq. (66) and needs
`dressed_ricci_tensor`, [P1] Eq. (67). The weakest possible check is:

> If `G = I` (no matter, no curvature dressing, `alpha = beta = 0`), then
> `R_{G mu nu}` must equal the ordinary `R_{mu nu}`.

Anything else means the theory has no GR limit at the level of the tensor
equation.

### F.2 Measured: it fails

On `a = t^(2/3)` at `t = 2`, where `R_00 = 1/6 = 0.166666667` and
`R_11 = 0.419973683`:

| `G_(2)` scale | `RG_00` | `RG_11` | equals `R`? |
|---|---|---|---|
| `0.25 * I(6)` | +0.207506579 | 0.941330773 | no |
| `0.50 * I(6)` | +0.081679825 | 1.042714179 | no |
| `1.00 * I(6)` | −0.169973683 | 1.245480992 | no |
| `2.00 * I(6)` | −0.673280700 | 1.651014617 | no |

`RG_11` never passes through `0.419973683` at any scale, so **this is not a
normalisation slip**: rescaling the two-form block cannot fix it. It is an
index-placement problem in the two-form terms of Eq. (67).

The error is about `-2 R_mu nu` in size at the correct scale, which is the
signature one would expect if `_unflatten_2form_block` maps a *mixed* flattened
block as though it were *covariant*, so that the two-form contractions in
`dressed_ricci_tensor` (`"abme,eabn->mn"` and `"eabm,abne->mn"`) pair a
`(2,2)` tensor against `riemann_exact`'s raised-first-index `R^rho_{sigma mu nu}`
in mismatched slots.

### F.3 Why nothing caught this

Every existing check of `dressed_ricci_tensor` / `einstein_residual` is blind to
it:

- Gate A goes through `gfe.validate.gr_limit.sector_traces`, which reads the
  Theta traces directly and **never calls `dressed_ricci_tensor`**.
- `test_einstein_residual_vanishes_on_vacuum_minkowski` uses Minkowski, where
  `R = 0` and both sides are trivially zero.
- The remaining `einstein_residual` tests feed `np.zeros` or random matrices,
  i.e. no consistent `R`, `R^rho_{sigma mu nu}` pair from a real metric.
- So **`dressed_ricci_tensor` has never been validated on any curved
  background.** Its first such test fails.

### F.4 [P6] re-read: the "recorded physical finding" misquotes it

The test's citation was checked against the source, `/tmp/p6src/main.tex`. The
sentence is real (line 796): *"The `n=1` logarithmic contribution is proportional
to the Einstein tensor ... The `n=2` contribution is the Euler density plus
`5 R_mu nu R^mu nu`."* But [P6] says something much more specific two equations
earlier (line ~705), and it contradicts the use the test makes of it:

```
S_{<=2,curv}  =doteq  (1/m_P^4) Int sqrt(-g) [ 3 beta R + (5 beta^2 / 2) R_mu nu R^mu nu ]
```

Three things follow, and none of them supports "the two-form terms do not vanish
at `G_(2) = I`":

1. **The leading term is exactly `3 beta R`** — pure Einstein-Hilbert. So
   `R_G -> R` as `beta -> 0` is precisely what [P6] asserts. The known answer is
   *supported* by [P6], not contradicted by it.
2. The `R_mu nu R^mu nu` piece carries **`beta^2`** — it is second order in the
   coupling. A non-vanishing two-form contribution to `R_{G mu nu}` at `G = I`
   would be `O(beta^0)`, i.e. present at the Einstein-Hilbert order, where [P6]
   has nothing but `3 beta R`.
3. [P6]'s statement is about `Tr_F`, the **scalar** `R_G` (an action), and it is
   *after discarding the Euler density*, which [P6] states does not change the
   local bulk equations. It says nothing about the **tensor** `R_{G mu nu}`.

So the test's "Recorded physical finding" label is a misapplication of a correct
quote. **[P6] does not license the reading it was cited for.**

### F.4b Measured: the two-form trace is not the Euler density either

Requested check performed. Fit the spacetime trace of the two-form contribution
alone (`G_(0) = G_(1) = 0`, `G_(2) = I(6)`) against the complete basis of
quadratic curvature invariants in `d = 4` — the only three there are — over 14
samples (four FRW power laws, FRW linear, Schwarzschild at two radii and two
masses):

```
fit   a R^2 + b Ric^2 + c Kretschmann      rank 3
      a = 16.128797   b = -99.746002   c = 52.190624
      max |residual| = 3.19        (on entries of order 1-2)
```

A residual of `3.19` is not a small mismatch: the two-form trace is **not any
linear combination** of `R^2`, `R_mu nu R^mu nu` and `R_mu nu rho sig R^mu nu rho sig`.
It is therefore **not the Euler density**, not `E_4 + 5 R_mu nu R^mu nu`, and in
fact not a curvature invariant at all. (The feature computation was itself
validated first: Schwarzschild `R_s = 1` returns `Kretschmann = 2.929687500e-03`
at `r = 4` against the exact `12/r^6`. An earlier version of that check was wrong
because it contracted one Riemann and four inverse metrics and never the second
Riemann; the known answer caught it.)

### F.4c The block that would satisfy the known answer is nonsense

`dressed_ricci_tensor` is **linear** in `G_(2)`, so the block satisfying
`R_G = R` can be solved for exactly (`lstsq` on the 16 x 36 linear map). On FRW
`n = 2/3` at `t = 2`, with `G_(0) = G_(1) = 0`:

```
G_(2) = diag(-0.3311, -0.3311, -0.3311, 1.6485, 1.6485, 1.6485)
```

residual `1.8e-16`. The range can represent `R_{mu nu}` exactly (`rank = 16` of
`min(16,36)`), but the block required to do so is **not the identity** and has no
operator meaning: negative on the `(0,i)` bivectors, positive on the `(i,j)`
ones. The deformation-free block must be the identity operator, `G_(2) = g_(2)`
([P1] line 777). So the defect is structural, not a normalisation.

### F.4e RESOLVED — and the error was ours, not the paper's

**The known answer stated in F.1 was wrong.** It should be
`R_{G mu nu} = 3 R_{mu nu}`, not `R_{G mu nu} = R_{mu nu}`. [P1] Eq. (67) is
correct as printed. Everything in F.2-F.4d above that concluded otherwise is
withdrawn; the measurements recorded there are real, the interpretation was not.
What actually happened, in order:

**(i) My test transcription of term 4 had an `einsum` index bug.** In

```
term4 = +2 [G_(2)]_mu^{eta rho1 rho2} R_{rho1 rho2 nu eta}
```

I labelled `eta` as `e` in the two-form block but as `n` in the Riemann tensor.
`einsum` therefore summed the two indices *independently* instead of contracting
them. Fixing the label to a single shared index changed Schwarzschild from
`term3+term4 = 0.5` (where the answer must be 0) to `2.6e-16`. That alone
explains why my "verbatim transcription" appeared to fail.

**(ii) The factor 3 is the theory's, and gate A already said so.** With the
correct contraction, on FRW the four terms are individually

```
term1 = +R_{mu nu}     term2 = +R_{mu nu}
term3 = -R_{mu nu}     term4 = +2R_{mu nu}
                        ---------------------------
                        sum  = +3R_{mu nu}
```

Measured `max|R_G - 3R_{mu nu}|` = 0.0, 2.2e-16, 0.0, 0.0, 4.2e-17, 6.9e-17
across three FRW power laws, FRW linear and Schwarzschild at two radii, and the
scalar trace matches `3R` (e.g. 31.952663 vs 31.952663). This is exactly gate A's
`L = 3 beta R`, and it is *why* `kappa_GR = alpha/(6 beta)` rather than
`alpha/(2 beta)`: `3G_{mu nu} = kappa T_{mu nu}` with `kappa = alpha/(2 beta)`
gives `G_{mu nu} = alpha/(6 beta) T_{mu nu}`. The 3, the trace identity and the
coupling were always the same fact.

**(iii) The library WAS wrong, in the two ways F.2 measured.** The old
`dressed_ricci_tensor` contracted `[G_(2)]` against `R^eta_{rho1 rho2 nu}` while
treating the flattened block as *covariant*, so a mixed `(2,2)` operator was
summed into all-lower slots. Symptoms, both real: it returned about `-R_{mu nu}`
on FRW instead of `+3R_{mu nu}`, and **0.60 on Ricci-flat Schwarzschild where the
answer must be exactly 0**. Those were bugs in our code. The paper had none.

### F.4f The fix

`gfe.variations.dressed_ricci_tensor` now:

1. takes `g` (required when `G_blocks[2]` is nonzero), because `theta_jets`
   produces the MIXED operator `G_(2) g_(2)^{-1}` while Eq. (67) is written with
   the COVARIANT `[G_(2)]_{mu nu rho sigma}`;
2. recovers the covariant block as `GF = M . gF` (new helper
   `_flat_2form_cov`), then unflattens;
3. implements term 3 as `-[G_(2)]_{rho1 rho2 mu eta} g^{eta a}g^{rho1 b}g^{rho2 c}g_{nu d}R^d_{abc}`
   and term 4 as `+2 g^{eta a}g^{rho1 b}g^{rho2 c}[G_(2)]_{mu a b c} R_{rho1 rho2 nu eta}`,
   with `eta` contracted between the two;
4. validates the block shape *before* any matmul, so a bad size gives the
   `bivector` error rather than a numpy dimension mismatch.

### F.4g Verified known answers after the fix

| check | result |
|---|---|
| `R_G = 3R_{mu nu}` at `Theta = I`, 6 backgrounds | 0.0 to 2.2e-16 |
| `g^{mu nu}R_{G mu nu} = 3R` | matches to 1e-10 |
| Schwarzschild (Ricci-flat) two-form contribution | exactly 0 (was 0.60) |
| `(R_G - 3R)/beta` finite as `beta -> 0` | 0.254685, stable |
| full `E_00` on flat FRW vs `3G_00 = 9H^2` | `1.000006309` at `beta=1e-5`, linear in `beta` |

The last row is the one that matters for the programme: the assembled field
equation `R_G - (1/2)g(R_G - 2Lambda_G) + D` now reduces to `3G_{mu nu}` as
`beta -> 0`, so the matter sector can finally be built on a validated pipeline.

### F.5 Test status

The former `xfail` test was **the bug, not the finding**. It asserted
`R_G = R`, which is not the theory's answer, and it made the real defect in
`dressed_ricci_tensor` invisible by pinning a wrong target. It is replaced by

- `test_dressed_ricci_is_three_times_ricci_at_identity` (6 backgrounds),
- `test_dressed_ricci_scalar_two_form_trace_is_three_r`,
- `test_dressed_ricci_one_form_alone_is_one_r`,
- `test_dressed_ricci_requires_g_when_two_form_block_is_nonzero`,
- `test_dressed_ricci_rejects_bad_flattening` (shape check now precedes the matmul).

`test_two_form_terms_are_individually_nonzero_for_generic_riemann` keeps its one
true fact and no longer carries the misquoted [P6] "physical finding".

### F.6 The lesson

Three times now a "finding about the theory" was an artifact of our own method
(A.1, B.1/B.2, and this). This one is worse than the others, because the assumed
known answer was never checked against the theory's own normalisation -- gate A
had already established `L = 3 beta R`, i.e. a factor 3, and `R_G = R` silently
contradicted it. A known answer is only as good as its provenance. When a paper
and a test disagree, the test is the likelier defect, and "Eq. (67) is
index-inconsistent" should never have been written before the `einsum` labels
were checked.


## G. The matter sector

### G.1 What was wrong with the first attempt

Rung 3 step 2 (E.3) tried to put a perfect fluid into the Lagrangian as
`rho ~ (Na^3)^{-(1+w)}`. That makes dust exactly independent of the lapse, so
`C = L - H L_H - Hdot L_Hdot` cannot see it, while GR demands
`3H^2 = 8 pi G rho != 0`. The failure was the ansatz, not the theory. A fluid in
a Lagrangian needs five Schutz potentials.

### G.2 Matter plays two separate roles

| role | where it enters | what it needs |
|---|---|---|
| **dressing** | `u_k = beta R_k - alpha M_k`, hence `Theta`, `R_G`, `Lambda_G`, `D_mu_nu` | `matter_blocks` (the `M_(n)`) |
| **source** | `-kappa T_mu_nu` on the RHS of [P1] Eq. (66) | `scalar_stress_energy` (the `T_mu_nu`) |

Both come from the same field. The content used is a **massless, minimally
coupled real scalar**: `m^2 = 0` is the convention-free case, because then
`V = 0`, `M_(0) = 0`, `M_(1) = d phi (x) d phi`, `M_(2) = 0`, and no potential
normalisation has to be guessed. `matter_blocks` for this case is already
verified against [P1] Eq. 20 and [2611.09737] Eq. 14.

### G.3 The stress tensor, and the identity behind conservation

    T_mu_nu = d_mu phi d_nu phi - (1/2) g_mu_nu [ (d phi)^2 + 2V ]

`(d phi)^2 = g^{rho sigma} d_rho phi d_sigma phi`, mostly-plus signature. The
off-shell identity was **derived with sympy before being implemented**, not
guessed:

    div_mu T^{mu nu} = - ( box phi - V'(phi) ) d^nu phi

so conservation is equivalent to the scalar equation of motion, with the sign
`-1` fixed by the derivation.

Known answers checked (all in `tests/test_matter.py`):

| check | result |
|---|---|
| constant field, `m^2 = 0` | `T = 0` exactly |
| FRW `T_00` vs `rho = phi_dot^2/2 + V` | ratio 1.0000000000 |
| FRW `T_ij / g_ij` vs `p = phi_dot^2/2 - V` | 1.0000000000 |
| trace vs `-(d phi)^2 - 4V` | 0.8100000000 vs 0.8100000000 |
| `div T = 0` on `phi = -C/t`, `a = t^(2/3)` (exact EOM solution) | `< 1e-6` |

### G.4 kappa is alpha/(2 beta), and a GR solution pins it

The tempting check -- compare `einstein_residual(..., kappa=k)` with
`3G - k T` -- is **vacuous**. `einstein_residual` subtracts `kappa T` by
construction, so the comparison is an algebraic identity for *any* kappa. The
first version of this check did exactly that and reported a ratio of 1.0000 for
both `24 pi G` and `48 pi G`. It could not have failed.

The real test is a case whose answer is known independently: **a GR solution must
satisfy `E_00 = 0`**, and it does so for exactly one kappa. Take
`a = t^(2/3)` with a massless scalar. On that background `phi_dot ~ a^-3 = t^-2`
solves the massless Klein-Gordon equation exactly, and choosing
`phi_dot^2 = 3H^2/(4 pi G)` makes the configuration solve the GR Friedmann
equation too.

    a = t^(2/3), t = 2:   H = 1/3,  3H^2 = 0.333333333
                          rho = phi_dot^2/2 = 0.013262912
                          8 pi G rho = 0.333333333        (GR: equal)

    kappa making E_00 = 0:   3 G_00 / T_00 = 75.398224
                             alpha/(2 beta) = 24 pi G = 75.398224   <-- match
                             alpha/(beta)   = 48 pi G = 150.796447

| beta | `E_00` at `kappa = 24 pi G` | `E_00` at `kappa = 48 pi G` |
|---|---|---|
| 1e-2 | 6.312237e-03 | -9.936878e-01 |
| 1e-3 | 6.309284e-04 | -9.993691e-01 |
| 1e-4 | 6.308989e-05 | -9.999369e-01 |
| 1e-5 | 6.308960e-06 | -9.999937e-01 |

`kappa = 24 pi G` converges to zero linearly in beta; `kappa = 48 pi G` misses by
`-1.0`. A factor-2 error is loud, so the passing test is not vacuous.

**This is the second, independent confirmation of the factor 3** from F.4e, now
from the matter side rather than the geometry. `3 G_00 = kappa T_00` with
`kappa = alpha/(2 beta)` gives `G_00 = alpha/(6 beta) T_00`, i.e.
`kappa_GR = alpha/(6 beta)`, which is open item 0's result. The relation
`alpha/(2 beta) = 24 pi G` here and `alpha/(6 beta) = 8 pi G` there are the same
statement.

### G.5 `lambda_G_from_blocks`

`gfe.forms.lambda_G` expects COVARIANT blocks (it forms `G_(n) g_(n)^{-1}`) but
`theta_jets` returns MIXED ones, so passing them directly double-counts the
metric and produces a spurious negative eigenvalue. Since `g G_mixed g^{-1}` is
similar to `G_mixed` the spectra agree, so `lambda_G_from_blocks` takes the mixed
blocks and uses their eigenvalues directly. Known answers: `G = I` gives exactly
0, and a single eigenvalue matches `(lam - 1 - ln lam)/(2 beta)` to 1e-13.

### G.6 Next

The source is validated at `beta -> 0`. Not yet done:

1. the `M_(n)` blocks as *jets*, so that matter enters the dressing at finite
   beta and `D_tensor_terms` sees its derivatives;
2. the off-shell `(ij)` equation, and the on-shell `Hdot(H)` solve;
3. `w_eff` and `w_Lambda` from `rho_Lambda = Lambda_G/kappa`, `-rho_Lambda_dot = 3H(rho_Lambda + p_Lambda)`.

### G.7 Item 1 done: matter as jets, and a fifth self-inflicted bug found on the way

`gfe.matter.scalar_matter_jets(dphi, ddphi, dddphi, phi, U=None)` builds the
`M_(n)` as order-2 Taylor jets. `M_(1) = d_mu phi d_nu phi` must be
differentiated twice for `D_mu_nu`, so phi is needed **through third order**:

    d_s M_(1)_{mu nu}      = phi,mu s phi,nu + phi,mu phi,nu s
    d_s d_t M_(1)_{mu nu}  = phi,mu s t phi,nu + phi,mu s phi,nu t
                             + phi,mu t phi,nu s + phi,mu phi,nu s t

`scalar_derivatives(phi_expr, coords, symbols)` supplies those exactly from a
sympy expression, so there is no step size and no truncation.

Validation, all against independent paths:

| check | result |
|---|---|
| jet VALUES vs `matter_blocks` (verified against [P1] Eq. 20) | 0.0 |
| `dM_(1)`, `d^2 M_(1)` vs central differences of `matter_blocks` | 3.9e-11, 1.7e-7 |
| `theta_jets` vs value-level `theta_sectors`, all 3 sectors | 0.0 |
| `d Theta` vs FD of the value-level `Theta` | 1.75e-12 |

### G.8 A REAL bug in `theta_jets` sector 2, found because the jet path disagreed with the value path

Comparing `theta_jets` against the value-level `theta_sectors` initially failed in
sector 2 by `1.4e-3`. Sector 2 has `M_(2) = 0` for a scalar, so the matter jets
could not be responsible: the disagreement had to be in the curvature block.

`curvature_jet` stores `R^rho_{sigma mu nu}` with the **first index raised**,
matching `riemann_exact`. `theta_jets` used it *directly* in

    Th2_cov = g2 - beta * curv["riemann_jet"]

but `g2` is the **covariant** 2-form metric, so a (1,3) object was being added
into a (0,4) slot. The fix is `covariant_riemann_jet(curv)`, which lowers the
first index: `R_{mu nu rho sigma} = g_{mu lam} R^lam_{sigma rho sigma}`.

The slot is decided by gate A's sector-2 trace identity, and the two candidates
are separated by a wide margin:

| background | `Tr[R_(2) g_(2)^{-1}]`, all-lower | same, raised |
|---|---|---|
| FRW `n = 2/3` | `R` (ratio **1.000000000**) | `1.793700526 R` |
| Schwarzschild (Ricci-flat) | **exactly 0** | `-0.0215` (must be 0) |

Schwarzschild is the sharp column: the answer is zero, so a nonzero value is
wrong by inspection.

**The test was protecting the bug.** `tests/test_jet.py::_theta_reference` built
its reference from `riemann_exact(em, pt)` -- also the raised tensor -- so both
sides shared the error and agreed to 1e-12. This is the same failure mode as §F.5:
a comparison is only as strong as the independence of its two sides.

Consequences, measured on the GR solution (`a = t^(2/3)`, `phi = -C/t`):

| beta | `E_00` w/ matter dressing | `E_00/beta` | `Lambda_G/beta` |
|---|---|---|---|
| 1e-2 | -4.814505e-02 | -4.814505 | 3.964990 |
| 1e-3 | -4.648968e-03 | -4.648968 | 3.787403 |
| 1e-4 | -4.633126e-04 | -4.633126 | 3.770400 |

The vacuum `E_00/(9H^2)` coefficient changes from **0.631** to **1.104**:

    beta = 1e-3:  1.001104097
    beta = 1e-4:  1.000110406
    beta = 1e-5:  1.000011041

So `E_00/(9H^2) = 1 + 1.104 beta + O(beta^2)`. The GR limit itself is unaffected
(the sector-2 block is the identity at `beta = 0`), but **every finite-beta
number measured before this fix was contaminated at O(beta)**. The dressing
contrast `(with matter) - (without matter)` is unchanged at `-5.74 beta`, because
both sides carry the same sector-2 block.

Every finite-beta number reported in §E, §F and §G before this commit should be
re-derived before being quoted.

### G.9 The tally

Five times now a "finding about the theory" has been an artifact of our own
method: A.1, B.1/B.2, the two-form "Gauss-Bonnet" reading, `R_G = R` at identity,
and this raised-Riemann slot. In four of the five the missing control was running
the method against an answer already known. The fifth (this one) was found by
comparing two implementations that were supposed to agree -- which only works if
they are genuinely independent, and here they were not until the reference was
fixed too.

## H. Re-derivation, and a sixth self-inflicted bug (a missing `∂Γ`)

### H.1 The bug

`second_derivs_from_theta_jets` builds the connection as a jet and takes
covariant derivatives with it. It built that jet with **zero derivatives**:

    Jet(gamma_value, zeros, zeros)

with the comment *"its own derivatives are not needed: it always multiplies a
quantity whose derivative is already taken."* That is false. `Γ` appears
explicitly inside

    nabla_d T = d_d T - Gamma T

so

    d_sigma(nabla_d T) = d_sigma d_d T - (d_sigma Gamma) T - Gamma d_sigma T

The `(∂_σΓ)T` term is not optional. Dropping it makes the **second** covariant
derivative wrong by O(1) wherever the connection varies — on FRW, in every time
direction.

How it was caught, by trying to make the pipeline faster (H.2). The vectorised
helper disagreed with the entry-wise one at the `.df` level, and the arbiter was
finite differences of the *value-level* first covariant derivative:

| connection | `max|∇₀∇₀T − FD|` |
|---|---|
| constant jet (old and new) | **2.112** |
| carrying `∂Γ` | **1.6e-11** |

Stable at `2.112` for `h = 1e-3, 1e-4, 1e-5`, so it was not finite-difference
error. Carrying `dgamma_plain` from `christoffel_exact` fixes it.

Two things made this invisible for so long:

1. **FRW is homogeneous**, so every spatial derivative vanishes identically.
   A comparison along a spatial direction returns exactly `0.0` for both the
   right and wrong implementations — vacuous. Only the time direction tests
   anything.
2. **`test_sector_two_second_derivative_is_not_trivially_zero` asserted the
   bug.** It required `term5 > 1e-3` on the grounds that "`g_(2)` varies with
   position". But `∇g = 0` implies `∇g_(2) = 0`, so for `Θ_(2) = g_(2)` every
   second covariant derivative is **exactly zero**. The old code's nonzero came
   entirely from the missing `∂Γ`. The test is now inverted to the correct
   known answer (`< 1e-12`), with a companion asserting the machinery is *not*
   trivially zero for a non-metric block `Θ_(2) = g_(2) − βR_(2)`.

So gate A never caught it, because gate A works at `β = 0` where `Θ = I` is
constant and every derivative vanishes for both implementations.

### H.2 Why the suite was slow, and the fix

`second_derivs_from_theta_jets` took **10.18 s per call** — 99% of the pipeline.
A profile showed 1.15 M calls to `Jet.ex` and 191 k to `Jet._align`, all from
`_cov_deriv_4tensor_jet` doing per-entry `Jet` arithmetic over `d^4 = 256`
entries × 20 calls. Every one of those tiny operations re-ran
`_align`/`broadcast_to`, so the cost was pure interpreter overhead.

Both `_cov_deriv_mixed_jet` and `_cov_deriv_4tensor_jet` are now written as a
handful of `einsum_deriv` contractions over the whole block:

    nabla_a T_{bcde} = DT - ( Gamma^t_{da} T_{tbce} + Gamma^t_{db} T_{atce}
                            + Gamma^t_{dc} T_{abte} + Gamma^t_{de} T_{abct} )

The four contractions carry **different** index pairs, which is the classic way
this derivative goes subtly wrong, so each is spelled out rather than looped.

| | before | after |
|---|---|---|
| `second_derivs_from_theta_jets` | 10.18 s | 2.1 s |
| full test suite | 201 s | **63 s** |
| slowest single test | 55.8 s | 8.3 s |

The suite slowdown was not the vector work of the matter tests themselves: those
5 tests simply called the 10 s routine 14 times between them.

### H.3 Re-derived finite-beta numbers

Regenerate with `python3 scripts/report_finite_beta.py`. Both fixes are in:
the sector-2 slot (G.8) and the missing `∂Γ` (H.1).

**Vacuum flat FRW**, `a = t^(2/3)`, `t = 2`:

    E_00/(9H^2) = 1 + c*beta,   c = 1.071002   (spread 3.7e-5 over beta = 1e-3..1e-5)

    history of this coefficient:  0.630959  (sector-2 bug + missing dGamma)
                                  1.104     (sector-2 fixed, dGamma still missing)
                                  1.071002  (both fixed)

**Massless scalar on the GR solution** `a = t^(2/3)`, `phi = -C/t`:

| beta | `E_00/beta` | dressing contrast `/beta` | `Lambda_G/beta` |
|---|---|---|---|
| 1e-2 | -4.450726 | -5.522092 | 3.964990 |
| 1e-3 | -4.285189 | -5.356215 | 3.787403 |
| 1e-4 | -4.269347 | -5.340339 | 3.770400 |
| 1e-5 | -4.267770 | -5.338758 | 3.768707 |

`E_00 -> 0` linearly in `beta`, so a GR solution remains a solution in the limit;
the dressing contrast and `Lambda_G` are genuine O(beta) effects.

**Unaffected**, because they never touch the jet path: gates A/B/C, the rung-1
mode basis, the rung-2 modified Friedmann constraint, and the `Lambda_G ∝ H^4`
result. The exponent re-measures at **4.0581** on `a = t^n`, and
`Lambda_G/H^4` at `beta = 1e-2` is `0.0899, 0.0829, 0.1546, 0.3652` for
`n = 0.5, 2/3, 1, 2` — unchanged, as it must be.

### H.4 The tally, updated

Six self-inflicted findings now: A.1, B.1/B.2, the two-form "Gauss-Bonnet"
reading, `R_G = R` at identity, the raised-Riemann slot, and the missing `∂Γ`.
Four were caught by running a method against a known answer; one by comparing two
independent implementations; this one by an optimisation that turned out to
change a result.

The recurring shape: **a quantity was treated as constant when it was not** —
`gF` in the wrong slot, `R` in the wrong slot, and now `Γ` with zero
derivatives. Whenever a "constant" enters a derivative, check it.

## I. Pre-rung-3 audit against known answers

Before building anything else on top of the machinery, everything was re-run
against answers that are already known. `scripts/audit_known_answers.py` is the
executable form of that rule: 77 checks, each with a closed-form value, a metric
identity, or a comparison of two genuinely different implementations. Sections
A-F run in the test suite (`tests/test_audit.py`, ~7 s); section G is run
manually.

### I.1 What is now covered

| section | what it pins | worst deviation |
|---|---|---|
| A | metric compatibility `∇g = 0`; Riemann contractions `R^ρ_{σρν}=R_{σν}`, `R^ρ_{σμρ}=−R_{σμ}`; Ricci symmetry; first Bianchi; de Sitter closed forms (`R_{μνρσ}=H²(g_{μρ}g_{νσ}−g_{μσ}g_{νρ})`, `R=12H²`, `K=24H⁴`); Schwarzschild `K=12Rs²/r⁶` and `R=0`; FRW `R=6(Ḣ+2H²)` | 1e-16 – 1e-11 |
| B | `[∇_μ,∇_ν]A^ρ_σ = R^ρ_{τμν}A^τ_σ − R^τ_{σμν}A^ρ_τ` on 4 backgrounds | 3.6e-15 |
| C | `∇∇g = 0` (a covariantly constant tensor must have zero second derivative) | 1.9e-16 |
| D | contracted Bianchi `∇_μG^{μν} = 0` on 4 backgrounds | 1.9e-11 |
| E | `D_{μν}` symmetric and exactly zero at `Θ = Ĩ`; `Λ_G(Θ=Ĩ)=0`; `Λ_G` single-eigenvalue closed form `(λ−1−lnλ)/(2β)` | 0 – 5.7e-15 |
| F | `curvature_jet`, `ricci_tensor_jet`, `ricci_scalar_jet`, `covariant_riemann_jet`, `covariant_form_metric_jet` against the exact layer | 1.3e-15 |
| G | divergence of the full modified field equation — **OPEN**, see I.3 | O(β) |

The de Sitter background is constructed inside the audit rather than shipped
(`frw_exact` is linear in `t` by design), and it is the cleanest closed-form
curvature available: maximally symmetric, so `K = 24H⁴` and
`R_{μνρσ} = H²(g_{μρ}g_{νσ}−g_{μσ}g_{νρ})` are exact. It has no generated
Christoffel tables, so sections C, E and F skip it — printed as `SKIP` rather
than silently dropped.

### I.2 Three bugs in the audit itself, and one in dead code

Every failure found in this pass was, once again, ours — but this time in the
*audit*, not the library. Worth recording, because a check that is wrong is worse
than no check:

1. **Wrong "known answer"** for linear FRW. I asserted `R = 12H_exp²`, which
   assumes `Ḣ_exp = 0`. For `a = a₀ + Ht` the expansion rate is `H/a` and
   `Ḣ_exp = −Ȧ²/a² ≠ 0`; the measured `0.375` was exactly `6(Ḣ+2H²)`. The code
   was right. This is the seventh time a "known answer" needed auditing itself.
2. **Wrong einsum free index** in metric compatibility: I wrote
   `einsum('lmt,tn->lmn', Γ, g)` for `Γ^λ_{μν}g_{λρ}`, which varies the wrong
   slot. Correct is `einsum('lmn,lr->mnr', Γ, g)`. It reported `∇g = 2.55`.
3. **Silent transpose when stacking jets by hand.** `np.array([[c.df for c in
   row] ...])` gives shape `(4,4,4)` for a `(1,1)` tensor, exactly like the
   correct `(d,d,d)`, but with the derivative axis in the wrong slot — so it
   transposes instead of raising. `Jet` expects derivative axes FIRST. Fixed by
   building the tensor as an outer product with `einsum_deriv`, which cannot put
   the axes anywhere else.
4. **Wrong divergence formula** in section D: `Γ^μ_{μλ}` is the trace over
   `gamma[μ,μ,λ]`, i.e. `einsum('mml->l', Γ)`, not `einsum('mmm->m', Γ)`, and
   `∇_μG^{μν}` is a **vector** (one free index), not a `(d,d,d)`. It reported a
   `0.093` residual on FRW against `1e-12` on Schwarzschild, which is what gave
   it away.

The one library defect found: **`_cov_deriv_matrix_jet` had the same missing
`∂Γ` bug as H.1** (`∇g = 0` exactly but `∇∇g ≠ 0`, which is impossible). It is
**dead code** — nothing in the pipeline calls it — so no reported number was
affected, but it has been rewritten in the same vectorised, derivative-carrying
form as the others, and section C now guards it.

### I.3 OPEN: the modified field equation is not divergence-free at finite β

This is the one thing the audit could not explain, and it is recorded as **open**
rather than as a finding about the theory. Six times a "the paper is wrong"
conclusion has turned out to be ours; this is not going to be the seventh without
more evidence.

The combination

    LHS_{μν} = R_{G μν} − ½ g_{μν}(R_G − 2Λ_G) + D_{μν}

should satisfy `∇^μ LHS_{μν} = 0` if it is the metric variation of a
diffeomorphism-invariant action. At `β = 0` it does (`9e-11`, i.e.
`3G_{μν}` is divergence-free). At finite `β`:

| background | `\|∇·LHS\|` at β=1e-2 | `\|∇·LHS\| / β` | ratio to `\|LHS\|` |
|---|---|---|---|
| FRW power law | 4.410e-03 | 4.4096e-01 | 4.4e-03 |
| Schwarzschild | 2.351e-04 | 2.3515e-02 | 9.0e-02 |

`|∇·LHS| / β` is constant to **4 significant figures across β = 1e-2, 1e-3,
1e-4**, so the residual is exactly first order in β, not numerical noise.

What has been ruled out:

* **Not a sign error in the assembly.** All four combinations of
  `D → ±D` and `Λ_G → ±Λ_G` were measured at β = 1e-2 on FRW power law:
  `4.410e-03`, `8.491e-03`, `2.910e-03`, `1.172e-03`. None vanishes; the closest
  is 2.7× below the largest. A sign error would zero one of them.
* **Not my divergence operator.** The identical machinery returns `∇·G_{μν} =
  1.9e-11` on the same backgrounds, where the answer is known to be zero.
* **Not the derivative layer.** Differentiated by finite differences of the
  value-level blocks, independent of the jet layer.
* **Not `D_{μν}` block conventions.** `D_tensor_terms` does not read `G_blocks`
  at all; its value is fixed by `second_derivs_from_theta_jets`.

What remains plausible: a term missing from our `D_{μν}` transcription of Eq.
(68), a normalisation mismatch in how `Λ_G` enters the field equation, or a
genuine feature of the theory. **`D_tensor_terms` is the least-validated piece in
the codebase** — unlike `R_G`, it has no closed-form known answer on any
background, so section E can only pin its symmetry and its vanishing at `Θ = Ĩ`.

**Consequence for rung 3, which is why this matters now:** if the LHS is not
divergence-free, then the `(ij)` equation and the `(00)` constraint are not
guaranteed to be consistent, so an `Ḣ(H)` solved from `(ij)` may not satisfy the
constraint. Any `w_eff` result must therefore be checked against *both*
equations, not just `(ij)`.

### I.4 A real Eq. (68) bug: `term5`/`term6` were missing their second metric factor

Sections I.1–I.3 localised the open divergence to `D_μν`. Chasing it found a
genuine transcription bug.

Both sector-2 terms carry **two raised derivative indices**:

    term5_{μν} = g^{ηa} g^{ρb} (∇_a ∇_b T)_{μρνη}
    term6_{μν} = g^{ρa} g^{ηb} (∇_a ∇_b T)_{ημρν}     with T = [G_(2)]

The code supplied **one** metric factor (`g^{sig e}`) and used the *other*
derivative index directly as its own tensor slot, i.e. it implicitly assumed
`g^{ρb} = δ^{ρb}`. That is wrong even on flat space, where `g^{00} = −1`.

Measured with the SAME `cov2` input, so the discrepancy is in the contraction and
not in the derivative:

| background | my contraction | code | |
|---|---|---|---|
| FRW power law | 1.167e-03 | 2.800e-03 | |
| Schwarzschild | 5.96e-05 | 1.303e-03 | 22× |

The fix is a pair of `einsum` contractions over the stacked `cov2` block, and the
result now agrees with an independent finite-difference evaluation to `7.6e-11`
(FRW) and `1.4e-10` (Schwarzschild).

**Three bugs in the brute force that found it.** Each was caught by running it on
a known answer, which is the whole point of the rule:

1. Wrote the contraction into the *contracted* entry (`out[slot=t] -= …`) instead
   of broadcasting it across the slot. `T = g₍₂₎` is covariantly constant, so its
   second derivative must be zero; the check returned 0.39 instead.
2. Used the slot *position* where the Christoffel's lower index must be the
   output slot's *index*.
3. Applied the four contractions **sequentially to an already-modified array**
   instead of subtracting all four from the original `T`. This is exactly the trap
   the library's own comment warns about.

Related correction: `commutator_G2` being identically zero initially looked like a
duplicate-term bug, and `term5 == term6` looked like one term computed twice.
Both turned out to be genuine on FRW and Schwarzschild once the brute force was
valid — confirmed independently, and now explained as a property of `T = g₍₂₎ −
βR₍₂₎` on maximally symmetric backgrounds. **The alarm was the broken brute
force, not the library.** `commutator_G2` is now documented as measured-and-
unexplained (`I.5`) rather than asserted.

### I.5 Still open after the fix

The divergence residual did **not** vanish:

| background | `\|∇·LHS\|` @ β=1e-2 | before the fix |
|---|---|---|
| FRW power law | 4.217e-03 | 4.410e-03 |
| FRW linear | 2.946e-04 | 5.290e-04 |
| Schwarzschild | 3.728e-05 | 2.351e-04 |

Schwarzschild improved 6×; FRW barely moved. `|∇·LHS|/β` is again constant across
β = 1e-2…1e-4, so it is still exactly first order. So `term5`/`term6` was a real
bug but **not the only contributor**, and `D_μν` remains only partially validated.

Two facts that are now established and should not be re-litigated:

* **`R_G`, its trace, and `Λ_G` are mutually consistent**: on Schwarzschild the
  combination `∇^μR_Gμν − ½∂_νR_G + ∂_νΛ_G` is `1e-9` while `∇·D` is `2.4e-4`, a
  four-order cancellation. So the whole residual is `∇·D`, and the `R_G` sector
  needs no further work.
* **`commutator_G2` is 0.0 on every background measured.** It may be a genuine
  symmetry, or an index structure that cancels. Not claimed either way.

**Consequence for rung 3 stands from I.3**: because the LHS is not known to be
divergence-free, the `(ij)` equation and the `(00)` constraint are not guaranteed
consistent, so `Ḣ(H)` from `(ij)` must be checked against `(00)`, and `w_eff` must
be reported with that caveat until `D_μν` is fully validated.

### I.6 Two more defects in `D_μν`, and why patching cannot fix it

**Suspect cleared: `commutator_G2`.** It is `0.0` on every background. That looked
like a bug, so it was checked against a genuinely independent route that never
differentiates twice — the Riemann-based commutator for a `(0,4)` tensor,

    [∇_a,∇_b]T_{cdef} = −R^t_{cab}T_{tdef} − R^t_{dab}T_{ctef}
                        − R^t_{eab}T_{cdtf} − R^t_{fab}T_{cdet}

contracted as `½ g^{ρa}g^{ηb}[∇_a,∇_b]T_{ρημν}`. Result: `0.0` on FRW,
`9.1e-22` on Schwarzschild, matching the code to `1.2e-16`. **The vanishing is a
genuine property of `T = g₍₂₎ − βR₍₂₎` on these backgrounds, not a defect.**

**Defect 1: `div2_G1` was identically equal to `box_G1`.** The paper's
`−∇^ρ∇_ν[𝒢₍₁₎]_(ρμ)` has **one free derivative index** (`ν`). The code contracted
*both* derivative indices through `g^{ρσ}` and symmetrised the tensor slots, which
is exactly `½(□[G₁] + □[G₁]ᵀ)`; and `□[G₁]` is already symmetric. Measured
difference `0.000e+00` on FRW and Schwarzschild. So Eq. (68)'s terms 2 and 3
collapsed to `−□ + ½□ = −½□` — a factor error by construction.

The paper fixes the right reading. `[𝒢₍₁₎]` is defined **mixed**
(`[𝒢₍₁₎]_μ^ν`, source line 509) and appears in `D` with two lower indices, so
`[G₁]_{ρμ} = g_{ρτ}[G₁]^τ_μ` and

    g^{ρa}∇_a∇_ν(g_{ρτ}[G₁]^τ_μ) = ∇_a∇_ν[G₁]^a_μ

— the metric factor **cancels**, so this term carries **no** weight. Implementing
that gives FRW power law `3.889e-3` (better than `4.217e-3`), FRW linear
`3.532e-4` (worse than `2.946e-4`), Schwarzschild unchanged.

**Defect 2: `box_g_times_G0` is not in the paper.** The paper's first group is
`(∇^ρ∇_ρ g_μν − ∇_μ∇_ν)𝒢₀`. Since `□g_μν = 0` identically for the Levi-Civita
connection, that group is just `−∇_μ∇_ν𝒢₀` — which `hess_G0` already supplies.
The code instead added `g_μν□𝒢₀`: the box of the **wrong field**, a term the paper
does not contain. Measured on FRW: magnitude `4.20e-3`, own divergence `3.33e-3`.
On Schwarzschild: `9.6e-21`, irrelevant.

**But removing it made FRW worse** (`3.889e-3 → 7.223e-3`), and the `div2_G1` fix
improved FRW power law while worsening FRW linear. That combination is the
signature of **compensating errors**: the spurious `g_μν□𝒢₀` term was partially
cancelling the `div2_G1` collapse. Each defect masks the other, so no piecewise
patch can be validated by the divergence test.

**Consequence — the transcription route is exhausted.** `D_μν` must be
**re-derived from the action** rather than assembled term by term from Eq. (68).
All three defects were of the same shape as the earlier ones: a slot treated as
though it carried no metric structure. A re-derivation at the level of
`S = ∫√−g L` would produce the index structure once, correctly.

### I.7 A known-answer test for `∇·D` that now exists

Section I.3 established that the `R_G`/`Λ_G` bracket is self-consistently
divergence-free to `1e-9` (four orders below `∇·D` on Schwarzschild). That is not
only a clearance — it is a **target**. Since the total must vanish,

    ∇^μD_μν = −( ∇^μR_Gμν − ½∂_νR_G + ∂_νΛ_G )

and the right-hand side is now known reliably at every point of any background.
So `D_μν` — the least-validated piece in the codebase, with no closed-form known
answer — **does** have a known-answer test after all: its divergence must match a
number we can compute independently. Measured on FRW power law at β=1e-2 the
mismatch is `4.217e-3`, which is the residual itself. Any re-derived `D_μν` can be
accepted or rejected on that single number, on both a time-dependent and a static
background.

### I.8 The flat-space arbiter, three real sector-1 defects, and a retraction

**Retraction first.** I.6 claimed `box_g_times_G0` was an extra term the paper does
not contain, on the grounds that `□g_μν = 0` identically so Eq. (68)'s first group
is just `−∇_μ∇_ν𝒢₀`. **That reasoning was wrong and the term must stay.** Eq.
(68)'s first group is the *operator* acting on `𝒢₀`,

    g_{μν}□𝒢₀ − ∇_μ∇_ν𝒢₀

and the known answer settles it: for `S = ∫√−g f R` the metric variation is
`fR_μν − ∇_μ∇_νf + g_μν□f`, so the trace part is required. Two tests
(`test_D_tensor_scalar_sector_on_flat_space`,
`test_D_tensor_term_content_matches_eq68`) had encoded exactly this and were right;
I had "fixed" them. Both are restored and pass. **This is the seventh time a
finding about the theory was an artifact of my own method** — and unlike the
others, the known answer was a textbook identity I already knew.

**A new arbiter: flat space.** On a flat background `Γ = 0`, so `∇ = ∂` and every
term of Eq. (68) is an ordinary partial-derivative expression with explicit metric
factors. That removes the two weaknesses of the previous closed-form checks:

* nothing can cancel "because the background is symmetric" — the old
  `T = g₍₂₎ ⇒ ∇∇T = 0` test passed for *any* contraction and was therefore blind
  to index-structure errors;
* `g = diag(−1,1,1,1)`, so a missing `g_{μτ}` is a **sign** error in the time row,
  not an O(1) rescaling that can hide inside a tolerance.

`tests/test_eq68_flat_space.py` now checks all eight terms against hand-derived
formulas on generic random quadratic tensors, with an anti-degeneracy guard
(`div2_G1 ≠ box_G1`) and a non-vacuity guard.

**Three genuine defects it found, all in sector 1, all one family — a slot
treated as though it carried no metric structure:**

1. **`div2_G1` was identically equal to `box_G1`** (measured difference
   `0.000e+00`). Term 2 has **one free derivative index**; it had been contracted
   through `g^{ρσ}` on both indices and slot-symmetrised, collapsing terms 2 and 3
   into `−□ + ½□ = −½□`.
2. **`box_G1` was the box of the *mixed* tensor.** Eq. (68) writes the covariant
   `[G₁]_{μν} = g_{μτ}[G₁]^τ_ν`, and `g` is covariantly constant, so
   `□[G₁]_{μν} = g_{μτ}□[G₁]^τ_ν`. Code gave `(−0.6, 1.8)` where the paper gives
   `(+0.6, −1.8)` — a sign flip in row 0.
3. **`divdiv_G1` raised both slots.** With `[G₁]_{ρη} = g_{ρτ}[G₁]^τ_η`,

       g^{ρa}g^{ηb}∇_a∇_b(g_{ρτ}[G₁]^τ_η) = g^{ηb}∇_a∇_b[G₁]^a_η

   — **only the second slot** is raised. Found only after the arbiter was made to
   index the jet derivative axes in the right order; my first version of the
   arbiter encoded the *same* wrong formula on both sides, which is the identical
   failure mode as `_theta_reference` and the `κ` check. Two implementations are
   only independent if they were derived independently.

**Effect on the open divergence, all first order in β:**

| background | before | after |
|---|---|---|
| FRW power law | `4.217e-03` | `2.215e-03` |
| FRW linear | `2.946e-04` | `1.742e-04` |
| Schwarzschild | `3.728e-05` | `3.728e-05` (unchanged) |

Schwarzschild is unchanged **because sectors 0 and 1 are exactly zero there**
(`R = 0` makes `𝒢₀ = 1` and `𝒢₁ = δ` covariantly constant), measured at `1e-19`
or below. So its whole residual is sector 2, and the flat arbiter says sector 2 is
right.

### I.9 What sector 2 still cannot explain

Three checks, all clean, so the sector-2 index structure is not the problem:

* `term5` and `term6` are **genuinely distinct tensors** — for a random 4-tensor
  they differ by `7.98` against magnitudes of `5.08` and `6.42`. Their equality on
  `𝒢₂` over FRW and Schwarzschild is a symmetry property of `𝒢₂`, not a duplicated
  term.
* The contracted commutator is **not degenerate**: `2.76e-2` for a random tensor on
  Schwarzschild. It vanishes specifically for `𝒢₂ = g₂ − βR₂`, so `commutator_G2
  = 0` is genuine.
* Both match the paper's written formulas exactly on flat space.

Yet on Schwarzschild `∇·D = 3.728e-05` while the `R_G`/`Λ_G` bracket is
divergence-free to `1e-9` (`I.3`), and the G-field equation `(Gm1b)` **is**
satisfied identically by `theta_jets` (`Θ = I + αMg⁻¹ − βℛg⁻¹`), so `𝒢` is
on-shell and the Ward identity does apply. So the residual is not an off-shell
artifact.

**One measurement worth recording as a lead, not a result.** `Θ = 𝒢⁻¹`, so
Eq. (68) should act on **𝒢**, while the code feeds it **Θ**. Evaluating `D` on
`𝒢` instead (to first order, `2·reference − Θ`):

| background | `D` on `Θ` | `D` on `𝒢` |
|---|---|---|
| FRW power law | `2.215e-03` | `7.315e-04` (3× better) |
| FRW linear | `1.742e-04` | `1.774e-04` (slightly worse) |
| Schwarzschild | `3.728e-05` | `3.728e-05` (identical) |

The Schwarzschild figure is unchanged because flipping `Θ → 𝒢` flips the sign of
the `βR₂` term and a magnitude is sign-blind, so that entry cannot discriminate.
The FRW factor of 3 is suggestive but not conclusive, and this has **not** been
adopted: it changes the physical input to `D`, so it needs its own known-answer
test rather than a better-looking number.

### I.10 How sure are we that `∇·LHS ≠ 0`, and the de Sitter known answer

**The measurement is not finite-difference error.** This was the obvious way for
`∇·LHS ≠ 0` to be my artifact, since the divergence is the one place in the
pipeline that still uses finite differences. Tested three ways on FRW power law at
β = 1e-2:

| `h` | centred (2nd order) | 5-point (4th order) |
|---|---|---|
| `1e-2` | `2.28335163e-03` | `2.23146306e-03` |
| `1e-3` | `2.23198987e-03` | `2.23147109e-03` |
| `1e-4` | `2.23147628e-03` | `2.23147109e-03` |
| `1e-5` | `2.23147115e-03` | `2.23147110e-03` |

Two **independent stencils** agree to eight significant digits
(`2.23147115e-03` vs `2.23147109e-03`), the truncated values converge as `h²`, and
Richardson extrapolation gives `2.2314711e-03` from both. Supporting evidence:
the same operator returns `9e-11` at β = 0, the residual is exactly linear in β
over three decades, and it is localised — on Schwarzschild the `R_G`/`Λ_G`
bracket is `1e-9` while `∇·D` is `2.4e-4` **measured with the same operator on the
same pipeline**, which is a within-measurement control.

So `∇·LHS ≠ 0` is a real property of the computed LHS. What stays open is whether
it is a property of the *code* or of the printed *equation*.

### de Sitter: shipped, with generated tables

The generator now emits five backgrounds (`scripts/gen_background_derivs.py`), and
`gfe.derivatives.desitter_exact(H, a0)` is the flat-slicing background
`a = a0 exp(H t)` with generated Christoffel tables to third order and metric
derivatives to fourth. Closed forms verified to `1e-16`:

    R = 12H²    R_μν = 3H²g_μν    R_μνρσ = H²(g_μρg_νσ − g_μσg_νρ)    K = 24H⁴

**Why it matters more than "another background".** Constant curvature makes
`Θ₍ₙ₎` proportional to the default `n`-form metric, hence **covariantly constant**,
and every term of Eq. (68) is a second covariant derivative of `Θ`. So

    D_μν = 0 identically, at every β, with no approximation

on a background that is **curved**, has `R = 12H² ≠ 0`, `Λ_G ≠ 0`, and a
connection that varies from point to point. Measured:

| β | `max|D|` |
|---|---|
| `1e-4` | `4.4e-19` |
| `1e-2` | `7.7e-16` |
| `5e-2` | `1.4e-15` |

and `∇·LHS = 2.4e-12` against `|LHS| = 36.6`, i.e. relative `6.6e-14`. Both are
now permanent checks (`tests/test_desitter.py`, audit section G), the divergence
one having stopped printing `[SKIP]` for this background.

This is the strongest known-answer test in the repo, because the alternatives are
blind: flat space gives `D = 0` for the trivial reason and exercises no connection,
while the `T = g₍₂₎ ⇒ ∇∇T = 0` check is blind **by construction** — every
contraction of a covariantly constant tensor vanishes, right or wrong, which is why
it passed while `term5`/`term6` were missing a metric factor.

**What it implies for the open residual.** The whole LHS assembly — `R_G`, its
trace, `Λ_G`, `D`, and the divergence operator — is correct on a curved background
with a nonzero cosmological term. The residual therefore appears only where `𝒢` is
**not** covariantly constant, which points at how `D` treats a varying `𝒢` rather
than at the assembly. That narrows I.5/I.9 rather than widening them.

### I.11 Eq. (68) verified term-by-term on a curved background with a VARYING field

Every known answer before this one was blind in some direction, and between them
they were blind precisely where the residual lives:

| known answer | what it cannot see |
|---|---|
| flat space | no connection at all; `D = 0` for the trivial reason |
| `T = g₍₂₎ ⇒ ∇∇T = 0` | blind **by construction** — every contraction of a covariantly constant tensor vanishes, so it passed while `term5`/`term6` were missing a metric factor |
| physical `Θ` on de Sitter | `D = 0` again because `Θ` is covariantly constant |

So the missing case is: **curved background, non-constant field**. That is now
`tests/eq68_symbolic.py` + `tests/test_eq68_curved_varying.py`. de Sitter at
`H = 0.6`, an arbitrary sparse perturbation carrying all index positions, and all
eight terms computed twice — once by the library from exact jets, once by
differentiating the explicit perturbation in sympy.

| term | library | symbolic | \|diff\| |
|---|---|---|---|
| `hess_G0` | `2.600000e-01` | `2.600000e-01` | `3.5e-18` |
| `box_G0` | `4.472000e-01` | `4.472000e-01` | `0.0` |
| `div2_G1` | `2.139036e+00` | `2.139036e+00` | `5.6e-17` |
| `box_G1` | `9.308589e-01` | `9.308589e-01` | `2.2e-16` |
| `divdiv_G1` | `3.618645e-01` | `3.618645e-01` | `0.0` |
| `term5` | `3.613660e+00` | `3.613660e+00` | `8.9e-16` |
| `term6` | `3.613660e+00` | `3.613660e+00` | `1.3e-15` |
| `commutator_G2` | `1.0e-16` | `0.0` | `1.0e-16` |

**Worst disagreement `1.3e-15`.** The implementation is a faithful transcription of
the printed equation, including on the class of inputs where the divergence
residual appears.

The reference validates itself first: `covariant_derivative_commutators_match_riemann`
checks `dcov` against `[∇_a,∇_b]T` for a **vector**, a **covector** and a **mixed**
tensor (`3.3e-16`, `1.1e-16`, `6.9e-18`). That check earned its place immediately —
see H.1 in I.12 below.

**Performance note.** The first version of this reference never finished: it
called the 4-tensor second covariant derivative *inside* the innermost loops, so
`term5` recomputed a 256-component symbolic derivative 4096 times instead of 16,
and it applied `sp.simplify` per component — the exact trap
`scripts/gen_background_derivs.py` documents. Fixed by memoising per `(a,b)`,
using `expand`, and **substituting the constants before differentiating**:
**over 30 minutes → 3.3 s**, and it now ships in the test suite.

### I.12 Ninth self-inflicted bug, and closure of the `Θ` vs `𝒢` lead

**The bug was in the arbiter, again.** My symbolic `dcov` used
`Γ^λ_{a,slot}` for **upper** slots, where the connection's first index must be the
slot's own value: `Γ^{slot}_{aλ}`. Lower slots were correct, so the scalar, the
covector and the fully covariant 4-tensor all agreed while the mixed tensor was
off by `0.43` — which looked exactly like a library bug in sector 1. It was not.
**Audit the arbiter before believing the disagreement**; this is now the fourth
time that rule has paid.

**The `Θ` vs `𝒢` lead is closed.** `𝒢 = Θ⁻¹ = 2·I − Θ + O(β²)`, and every term of
Eq. (68) is a second covariant derivative, so `D` is **linear** in the field and
annihilates the covariantly constant background. Hence

    D(𝒢) = −D(Θ)   exactly

Measured on FRW power law at β = 1e-2: `max|D(Θ)| = 1.236589e-02`,
`max|D(2I−Θ)| = 1.236589e-02`, `max|D(𝒢) + D(Θ)| = 1.4e-16`. So the choice of
field **cannot** reduce `|∇·LHS|` — it flips the sign and leaves the magnitude
unchanged. The earlier apparent 3× improvement was an artifact of that
experiment's construction. Pinned by
`test_D_is_linear_in_the_field_so_g_vs_theta_only_flips_the_sign`.

**Where that leaves `∇·LHS ≠ 0`.** Every component of the calculation is now
independently verified:

| piece | evidence |
|---|---|
| derivative layer | FD arbiter (`1.6e-11`), commutator identities (`1e-16`) |
| divergence operator | `∇·G_{μν} = 1.9e-11`; de Sitter control `6.6e-14` relative |
| `R_G` / `Λ_G` bracket | divergence-free to `1e-9` (four orders below `∇·D`) |
| all 8 terms of `D` | match the printed formulas to `1.3e-15`, on a curved background with a varying field |
| choice of field | cannot matter — exact sign flip |
| magnitude of the residual | not finite-difference error (two stencils agree to 8 digits; `h→0` limit nonzero) |

So `∇·LHS ≠ 0` is **not an implementation defect**. It is a property of the
printed equation as read — either the paper's `D_{μν}` as printed is not
divergence-free in this form, or the conservation requires a term the printed
equation does not contain. That is a statement about the theory, and it is carried
forward as a caveat on rung 3 rather than chased as a bug.

---

## J. Resolution of §I.3–I.12 (`∇·LHS = 0` PASSES) and full codebase audit

**Retraction of §I.12's conclusion:** `∇·LHS ≠ 0` **was** an implementation
defect — in fact three interacting bugs — and Bianconi's printed Eq. (66)–(68)
satisfies the contracted Bianchi identity $\nabla^\mu\text{LHS}_{\mu\nu} = 0$
to machine/FD precision at all tested finite $\beta$.

### J.1 The three root causes behind the Section G residual

1. **Missing $-\Gamma^\lambda_{ab}\nabla_\lambda T$ in second covariant derivatives
   of non-scalar tensors** (`gfe/variations.py`, `tests/eq68_symbolic.py`).
   The first covariant derivative $\nabla_b T$ of a $(p, q)$ tensor is a
   $(p, q+1)$ tensor carrying the extra lower index $b$, so $\nabla_a(\nabla_b T)$
   must include $-\Gamma^\lambda_{ab}\nabla_\lambda T$. Both
   `second_derivs_from_theta_jets` (sectors 1 and 2) and the symbolic reference
   `eq68_symbolic.py` dropped this term for non-scalars (only including it for
   scalars). It was invisible to every earlier guard because it cancels identically
   in the commutator $[\nabla_a,\nabla_b]$ ($\Gamma^\lambda_{ab} = \Gamma^\lambda_{ba}$),
   vanishes on flat space ($\Gamma = 0$), vanishes on covariantly constant fields
   ($\nabla g = 0$, $\nabla g_{(2)} = 0$, physical $\Theta$ on de Sitter), and was
   replicated verbatim in `tests/eq68_symbolic.py`.
2. **Evaluating $D_{\mu\nu}$ and $\Lambda_G$ on $\Theta = \mathcal{G}^{-1}$ instead
   of $\mathcal{G} = \Theta^{-1}$** (`gfe/jet.py`, `scripts/audit_known_answers.py`,
   `scripts/report_finite_beta.py`, `tests/test_matter.py`).
   §I.12 noted correctly that $D(2I-\Theta) = -D(\Theta)$, which leaves $|D|$
   unchanged, but flipping the sign of $D$ relative to $R_G(\mathcal{G})$ reverses
   the sign of $\nabla\cdot D$ so it **adds** to $\nabla\cdot(R_G - \tfrac12 g(R_G - 2\Lambda_G))$
   instead of cancelling it. Added `gfe.jet.gfield_jets_from_theta(curv, theta)`
   to invert all three blocks (including `"2_cov"`) as exact order-2 jets.
3. **Symmetrisation & upper-lower index placement of $\Theta_{(1)}$**
   (`gfe/variations.py`, `gfe/matter.py`, `gfe/jet.py`).
   `div2_G1` is now symmetrised per Eq. (68) (`0.5 * (div2 + div2.T)`),
   `einstein_residual` symmetrises $R_{G(\mu\nu)}$, $D_{(\mu\nu)}$, and
   $T_{(\mu\nu)}$ per Eq. (66), and `theta_sectors` / `theta_jets` /
   `vacuum_gfield_blocks` now build $[\Theta_{(1)}]^\mu{}_\nu = \delta^\mu{}_\nu + g^{\mu\rho}(\alpha M_{\rho\nu} - \beta R_{\rho\nu})$
   (first index upper, second lower), matching `_cov_deriv_mixed_jet`, `box_G1`,
   `div2_G1`, `divdiv_G1`, and `dressed_ricci_tensor` even for off-diagonal matter
   fields $\phi(t, x)$.

### J.2 Verified Section G results (`scripts/audit_known_answers.py`, 90/90 PASS; promoted to `tests/test_audit.py`)

| background | `\|∇·LHS\|` at $\beta = 10^{-2}$ (before) | `\|∇·LHS\|` at $\beta = 10^{-2}$ (after) | `\|∇·LHS\|` at $\beta = 5\times 10^{-2}$ |
|---|---|---|---|
| Schwarzschild | `3.728e-05` | **`9.429e-12`** | **`5.017e-12`** |
| FRW linear | `1.742e-04` | **`5.146e-12`** | — |
| FRW power-law | `2.215e-03` | **`5.915e-11`** | **`6.022e-11`** |
| de Sitter | `2.4e-12` | **`4.877e-12`** | — |

Two independent physical confirmations immediately emerged:

- **Schwarzschild quadratic-curvature protection:** on Ricci-flat Schwarzschild,
  $\text{term5}(\Theta_{(2)}) = -\beta\nabla^\eta\nabla^\rho R_{\mu\rho\nu\eta} = 0$
  to `3.9e-16` by the contracted second Bianchi identity ($\nabla^\rho R_{\mu\rho\nu\eta} = 0$),
  and $|\text{LHS}|_{\max} = 9.4\times 10^{-7} = O(\beta^2)$ at $\beta = 10^{-2}$,
  confirming [P6] Eq. (87)–(90) ($C^3$ is the first nonzero correction).
- **Exact rational finite-$\beta$ FRW coefficients** (`scripts/report_finite_beta.py`,
  flat FRW $a = t^{2/3}$ at $t = 2$):
  - Vacuum: $E_{00}/(9H^2) = 1 + c\beta$ with $c \to \mathbf{-5/12}$ (`-0.416670` at $\beta = 10^{-5}$; history `0.630959 → 1.104 → 1.071002 → 0.733260 → -5/12`).
  - Massless scalar on exact GR solution $\phi = -C/t$:
    $E_{00}/\beta \to \mathbf{-27/4}$ (`-6.7504`), dressing contrast $/\beta \to \mathbf{-19/3}$ (`-6.3338`),
    matching $-27/4 - (-19/3) = -5/12$ identically.

### J.3 Additional subtle bugs fixed in the same audit

Pinned by 14 regression tests in `tests/test_audit_fixes.py` (total suite: **385 passed**, including all sections A–G of `tests/test_audit.py`):

| module | defect fixed |
|---|---|
| `gfe/jet.py` | `det(j)` Hessian contracted `tr(X_i X_j^T)` instead of `tr(X_i X_j)`; `einsum_deriv` bare-array/mixed-`d` handling; `Jet.__pow__` at `f=0`; `Jet.__rmatmul__` |
| `gfe/variations.py` | `dressed_metric` sector 2 multiplied by `flatten_2form(g2, g2) == I_6` instead of `_flat_2form_cov(g2)`; `second_derivs_of_gfield` `G1_of` branch rewritten to match exact Eq. (68) |
| `gfe/calculus.py` | `dirac_operator_action` omitted `g_inv` and double-counted $\Gamma$ in `block0`, and mismatched contravariant `dphi` with covariant `delta zeta` in `block1`; `codifferential_2form` preserved complex `dZ` dtype |
| `gfe/matter.py` | `_d_raised_1form` double-counted $\Gamma$; `matter_blocks` general branch raised `dphi`, flipped `delta zeta` sign, dropped $(m^2+\xi R)|\Phi\rangle\langle\Phi|$ in $M_{(1)}, M_{(2)}$, and crashed for `omega=None`; `theta_sectors` ignored `matter[2]`; `scalar_euler_lagrange` returned $2m^2\phi$ instead of $m^2\phi$; `dressed_current_rank_one` denominator fixed for non-symmetric $A_1$; `matter_equation_splitting` honours `alpha` |
| `gfe/forms.py` & FRW modules | `kl_divergence_terms` eliminates catastrophic cancellation in $\lambda - 1 - \ln\lambda$ near $\lambda = 1$; `lambda_G_from_blocks` checks spectrum reality and antisymmetrises 4D `G2` |
| `gfe/frw_dynamics.py` | `constraint_domain` enforces $B_k = 0$ mode ($2\beta H^2 < 1$); `solve_hdot`/`vacuum_constraint_ceiling` handle $\dot H_{\max} \le 0$ without stepping outside the domain |
| `gfe/validate/area_law.py` | `entropy()` defaults `l_P = sqrt(G)` so $G \ne 1$ matches `closed_form()` and `run(G=...)`; `closed_form()` validates $R_s > R_0$ and removes residual $2c\ln a$ cancellation |
| `gfe/validate/friedmann.py` | `eigenvalues(0.0, w)` and `modified_friedmann_u(0.0, w)` no longer divide `0/0` at $H = 0$ |
| `scripts/gen_background_derivs.py` | `--check` now verifies both `backgrounds_derivs.py` and `backgrounds_christoffel.py`; dead `_emit_function` removed |

---

## K. Phase 3 Rung 3: general flat-FRW dynamics, 4D Noether identity, and `w_eff` / `w_Λ`

All three items of Phase 3 Rung 3 are implemented and verified in `tests/test_frw_rung3.py` (22 tests; total suite: **407 passed**):

### K.1 Exact flat-FRW Christoffel jets without per-background codegen
- `gfe.frw_dynamics.frw_from_a` (and `frw_taylor`) now attaches exact order 0–3 Christoffel tables directly from $A(t) = a(t)^2$ (`Gamma^0_{ii} = (1/2) A'`, `Gamma^i_{0i} = H`), and `gfe.frw_dynamics.frw_from_hubble(H, H_dot, H_ddot, H_dddot)` provides a pure-numpy smooth expansion history $\ln a(t) = \ln a_0 + H\Delta t + \dots + \frac{1}{24} H^{(3)}\Delta t^4$.
- Verified against codegen `frw_exact_powerlaw` and `desitter_exact` to `1.1e-16` across Riemann value, gradient, and Hessian, and via vacuum $\nabla^\mu\text{LHS}_{\mu 0} = 0$ to `< 1e-8` on arbitrary non-codegen histories such as $a(t) = 1 + 0.3 t + 0.15 \sin t$.

### K.2 Dressed scalar stress-energy and exact 4D Noether identity
- Varying the matter term $-\alpha\sqrt{-g}\,M_G$ of $S_{\text{GQRE}} = \ell_P^{-4}\int\sqrt{-g}[\beta(R_G - 2\Lambda_G) - \alpha M_G]$ at fixed mixed $\mathcal{G} = \Theta^{-1}$ for a canonical real scalar $\psi$ ($\phi_{\text{complex}} = \psi/\sqrt{2}$, $M_{(0)} = V(\psi)$, $M_{(1),\mu\nu} = \frac{1}{2}\partial_\mu\psi\,\partial_\nu\psi$) gives `gfe.matter.dressed_scalar_stress_energy`:
  $$T^G_{\mu\nu} = [\mathcal{G}_{(1)}]^\alpha{}_{(\mu} (\partial_{\nu)}\psi)(\partial_\alpha\psi) - \frac{1}{2} g_{\mu\nu}\left([\mathcal{G}_{(1)}]^\alpha{}_\gamma g^{\gamma\beta}\partial_\beta\psi\,\partial_\alpha\psi + 2 \mathcal{G}_{(0)} V(\psi)\right).$$
- With $\kappa = \alpha/(2\beta) = 24\pi G_N$ and $E_{\mu\nu} = \text{LHS}_{\mu\nu} - \kappa T^G_{\mu\nu}$, the exact off-shell 4D diffeomorphism Noether identity
  $$\nabla^\mu E_{\mu\nu} + \kappa \left(\nabla_\mu J^\mu - \mathcal{G}_{(0)} V'(\psi)\right)\partial_\nu\psi = 0, \qquad J^\mu = [\mathcal{G}_{(1)}]^\alpha{}_\gamma g^{\gamma\mu}\partial_\alpha\psi$$
  holds to **`2.6e-9`** across all four components $\nu = 0, 1, 2, 3$ on curved FRW with an inhomogeneous massive scalar $\psi(t, x, y)$ at finite $\beta = 10^{-2}$.

### K.3 Off-shell `(00)` / `(ij)`, on-shell solve, mutual consistency, and `w_eff` / `w_Λ`
- `frw_field_equations` confirms exact derivative-order separation: $E_{00}$ is strictly independent of $(H^{(3)}, \psi^{(3)})$ (`< 1e-13`), whereas $E^i{}_i$ depends on both (`O(0.5)`).
- `solve_frw_on_shell(phi, phi_dot, beta, m_sq)` solves the coupled order-reduced system $(E_{00}, E^i{}_i, \mathcal{E}_\psi) = (0, 0, 0)$ to `< 1e-11` in 2–3 Newton iterations. At $(\phi, \dot\phi, m^2) = (0.4, 0.15, 0.25)$:

| $\beta$ | $H$ (GR `0.51166335`) | $\dot H$ (GR `-0.28274334`) | `\|Ḣ_(ij) − Ḣ_(00)\|` | `w_eff` (GR `-0.280000`) | `w_Λ` | `ρ_Λ` |
|---|---|---|---|---|---|---|
| `1e-2` | `0.51014737` | `-0.27593613` | `4.78e-6` | `-0.293152` | `1.062820` | `2.229e-4` |
| `1e-3` | `0.51152796` | `-0.28205565` | `1.36e-6` (`1.36 β²`) | `-0.281371` | `1.095304` | `2.228e-5` |
| `1e-4` | `0.51164998` | `-0.28267451` | `1.49e-8` (`1.49 β²`) | `-0.280138` | `1.098382` | `2.229e-6` |

- `gfe.forms.lambda_G_grad_from_jets` computes $\partial_\alpha \Lambda_G = \frac{1}{2\beta}\sum_n \mathrm{Tr}[(\mathbf{I}_{(n)} - \Theta_{(n)})\partial_\alpha\mathcal{G}_{(n)}]$ analytically from the order-2 jets (matching 4D finite differences to `< 1e-8`). From $\rho_\Lambda = \Lambda_G/\kappa$ and $-\dot\rho_\Lambda = 3H(\rho_\Lambda + p_\Lambda)$, `lambda_G_fluid` gives $w_\Lambda = -1$ on de Sitter, $w_\Lambda \to -1 + 4/(3n) = 1 + 2 w_{\text{eff}}$ on small-$\beta$ vacuum power laws, and $w_{\text{eff}}, w_\Lambda \to -1$ in slow-roll scalar inflation.

---

## L. Phase 3.1: dynamical order-reduced flat-FRW scalar-field simulation

Implemented in `gfe/simulate.py` (`massless_gr_analytic`, `simulate_frw_gr`, `simulate_frw`, `compare_with_gr`), runner `scripts/run_frw_simulation.py`, and `tests/test_simulate.py` (7 tests; total suite: **414 passed**).

### L.1 Jet-layer vectorization (`gfe/jet.py`)
- Profiling `frw_field_equations` showed `450.1 ms/call`, dominated by `Jet._align` / `np.broadcast_to` inside entry-by-entry scalar-jet loops and `np.einsum_path` overhead on 2-operand contractions.
- Vectorizing `curvature_jet` (with lazy `_CurvatureDict` compatibility for legacy `"gamma"`, `"dgamma"`, `"riemann"` keys), `ricci_tensor_jet`, `ricci_scalar_jet`, `covariant_form_metric_jet`, `form_metric_jet`, and `_flatten_cov_2form_jet`, plus fast-pathing equal-shape `_align`, scalar `__mul__`, and `optimize=(len(jets) > 2)` in `einsum_deriv`, cut runtime to **`25.8 ms/call`** (**17.4×** faster) with zero mathematical change.

### L.2 Free-evolution constraint drift and GR comparison (`scripts/run_frw_simulation.py`)
Initial data are placed on `(00)+(ij)+EOM` once via `solve_frw_on_shell`, then `(N, H, φ, φ̇)` are evolved freely using only `(ij)` and the dressed Klein–Gordon equation (`solve_hdot_from_ij` with warm-started Newton guesses). Massive scalar (`φ₀=0.4, φ̇₀=0.15, m²=0.25, t∈[0, 1], n_steps=40, rk4`):

| `β` | `max\|ΔH\|` (vs GR) | `max\|ΔH\|/β` | `max\|E_00\|` (free evolution) | `max\|E_00\|/β²` |
|---|---|---|---|---|
| `1e-2` | `1.5160e-03` | `0.1516` | `1.0640e-03` | `10.6399` |
| `1e-3` | `1.3540e-04` | `0.1354` | `1.0425e-05` | `10.4252` |
| `1e-4` | `1.3374e-05` | `0.1337` | `8.5262e-08` | `8.5262` |

### L.3 Physical trajectories and dressed Noether charge conservation
- **Massive scalar slow-roll/accelerating run** (`φ₀=0.8, φ̇₀=-0.05, m²=0.25, β=1e-3, t∈[0, 2], n_steps=40`): `N` grows to `1.52348`, `w_eff` rolls smoothly `-0.96906 → -0.88968`, `w_Λ` rolls `-0.92473 → -0.77632`, `Λ_G` rolls `1.0996e-2 → 5.1770e-3`, with `max|E_00|=1.038e-4`, `max|E_ii|=4.833e-12`, `max|eom|=6.661e-16`, and exact continuity `−ρ̇_Λ = 3H(ρ_Λ + p_Λ)` to `< 1e-13`.
- **Massless stiff scalar** (`φ₀=0.0, φ̇₀=0.12, m²=0.0, β=1e-3, t∈[0, 2], n_steps=40`): `w_eff → 0.99976` (GR `+1`), `w_Λ → 2.99943` (GR `+3` from `Λ_G ∝ H⁴ ∝ t⁻⁴`), bare charge `a³φ̇` drifts by `6.056e-4` (`O(β)`), whereas the dressed Noether charge `a³[G_(1)]⁰₀φ̇` drifts by **`4.445e-7`** (`O(β²)`, **1,362×** tighter conservation). At `n_steps=60` over `t∈[0, 1.5]`, `dress/β² = 0.399, 0.419, 0.515` and `E_00/β² = 1.028, 0.989, 0.986` across `β = 10⁻², 10⁻³, 10⁻⁴`.

---

## M. Hygiene & hardening checks

All three hardening items from `PLAN.md` are implemented and verified (13 new tests; total suite: **427 passed**):

1. **Finite-`β` `einstein_residual` wired into Gate A** (`gfe/validate/gr_limit.py`, `scripts/run_gate_a.py`, `tests/test_gate_a.py`):
   - Added `field_equation_gr_limit(em, coords, betas)` and wired it into `run()` (contributing `field_equation_reduces_to_gr` to `passed`).
   - On `frw_pl n=1/4`, full Eq. (66)–(68) `LHS` converges to `3 G_{mu nu}` linearly in `β` (**slope `0.9998`**, `rel_err = 1.474e-5`, `Λ_G = 6.713e-7` at `β = 10⁻⁵`). On Ricci-flat Schwarzschild, `|LHS| = O(β²)` (**slope `2.00`**).
2. **Non-diagonal metric test backgrounds** (`scripts/gen_background_derivs.py`, `gfe/derivatives.py`, `tests/test_nondiagonal_metric.py`):
   - Added generated Painlevé–Gullstrand Schwarzschild (`painleve_gullstrand_exact`, `g_01 = √(Rs/r)`) and Painlevé–Gullstrand de Sitter (`desitter_pg_exact`, `g_01 = −Hr`), both with genuinely non-diagonal `g`, `g⁻¹`, and flattened `g_(2)` (plus non-diagonal `R_{mu nu} = 3H² g_{mu nu}` on PG de Sitter).
   - Verified: exact curvature invariants, Gate A traces on non-diagonal PG de Sitter, `Λ_G` coordinate invariance against diagonal Schwarzschild and flat-sliced de Sitter (`< 1e-13`), exact `D_{mu nu} = 0` on PG de Sitter (`< 1e-12`), `O(β²)` protection on PG Schwarzschild, full contracted Bianchi `∇^μ LHS_{mu nu} = 0` (`< 1e-9`) on both non-diagonal metrics, and the 4D off-shell massive-scalar Noether identity on non-diagonal PG Schwarzschild (`< 1e-7`).
3. **General Dirac–Kähler `(φ, ω, ζ)` low-coupling reference** (`gfe/matter.py`, `tests/test_matter.py`):
   - Added `low_coupling_dirac_kahler_lagrangian` implementing [P1] Eq. (45)–(46) directly from covariant form inner products.
   - Verified on both curved FRW and non-diagonal PG de Sitter: exact `O(α, β)` trace identity `Tr_F(I − Θ)` matches Eq. (45)–(46) to `1e-11` for arbitrary random `(φ, ω, ζ)`; full nonlinear GQRE Lagrangian `-Σ ln λ` converges linearly across three decades (`1e-4..1e-6`, zero warnings); and toggling each piece (`ω`, `dω`, `ζ`, `dζ`, `dφ·δζ` cross-term, `m²`, `ξR`) moves `L` by the exact Eq. (45)–(46) delta.

---

## N. Phase 4: Observational cosmology verification against DESI DR2, SNe Ia, CMB, and Cosmic Chronometers

Full experimental report: `docs/desi_experiment.md`. Implemented in `gfe/cosmo/{distances,datasets,likelihoods,models,fit}.py`, `scripts/fetch_cosmo_data.py`, `scripts/run_desi_experiment.py`, and `tests/test_cosmo_{likelihoods,models,fit}.py` (29 new tests, all passing with zero warnings).

### N.1 Likelihood & distance-engine validation (Phase 4.1)
- 16 official dataset files verified against `data/cosmo/manifest.json` (DESI DR2/DR1 BAO, Union3, Pantheon+ `zHD > 0.01`, DES-Y5, Moresco Cosmic Chronometers + 2020 systematic covariance) plus Planck 2018 compressed CMB priors (DESI DR2 Eq. 35 CamSpec $(\theta_*, \omega_b, \omega_{bc})$ and Chen–Huang–Wang 2019 $(R, \ell_A, \omega_b)$).
- Closed-form Einstein–de Sitter, de Sitter, and pure-radiation distances match `< 1e-12`; shift-stabilized analytic $M_B$ marginalization matches 1D numerical profiling to `< 1e-10` on Union3, Pantheon+, and DES-Y5; Planck 2018 sound horizon reproduces $r_d = 147.09\,\text{Mpc}$ and $r_s(z_*) = 144.43\,\text{Mpc}$.
- Baseline $\Lambda$CDM and CPL fits reproduce published DESI DR2 (`arXiv:2503.14738`) Table V/VI across `DESI DR2` alone ($\Omega_m = 0.2975 \pm 0.0086$, $r_d h = 101.54 \pm 0.74$) and `DESI DR2 + CMB + {Pantheon+, Union3, DES-Y5}` ($\Delta\chi^2 = -7.60, -13.83, -18.01$) within $0.1$–$0.5\sigma$.

### N.2 Exact 5-mode flat-FRW reduction & model ladder (Phase 4.2)
- `gfe.cosmo.models.eval_frw_gfe_5mode` collapses full 4D Eq. (66)–(68) on flat FRW identically (`< 1e-13` vs. `frw_field_equations`) to five modes $G_k = (1 - u_k)^{-1}$ with $S = G_0 + G_1 + 2G_3 - G_4$, $Q = G_0 + \frac{1}{2}(G_1 + G_2) + G_3$:
  $$\text{LHS}_{00}/H_0^2 = 3 S E^2 + 3 E Q' - \tilde\Lambda_G, \qquad \text{LHS}_{ii}/(a^2 H_0^2) = -3 S E^2 - 2 S E' - 2 E S' - Q'' + \tilde\Lambda_G.$$
- GR limits ($\tilde\beta \to 0$) pass to `< 1e-8` across M1 (Einstein–de Sitter), M2 ($\Lambda$CDM out to $z = 1200$), and M3 (GR quintessence, both exponential and quadratic). Free-evolution $|E_{00}(z)| = O(\tilde\beta^2)$ verified across decades $10^{-3} \to 10^{-4} \to 10^{-5}$. Domain violations $1 - u_k(z) \le 0$ cleanly return `admissible=False` / `loglike=-inf`.

### N.3 Synthetic recovery & DESI DR2 observational constraints (Phase 4.3)
- **Synthetic injection-recovery (`tests/test_cosmo_fit.py`):** MAP, profile likelihood, and pure-NumPy Goodman–Weare ensemble MCMC recover both injected $\Lambda$CDM ($\tilde\beta = 0$) and injected $\Lambda$GfE ($\tilde\beta = 1.6 \times 10^{-3}$) unbiasedly within $1\sigma$.
- **Key observational findings (`out/desi_experiment_results.json`):**
  - **Pure GfE (`M1`, $\Omega_\Lambda = 0$):** ruled out at $>37\sigma$ ($\Delta\chi^2 = +1409.9$ on DESI DR2, $+2156.0$ on DESI DR2 + DES-Y5); the $+\frac{15}{4}\tilde\beta\Omega_m^2(1+z)^6$ correction is stiff-like ($w > 0$) and never self-accelerates.
  - **$\Lambda$GfE (`M2`):** late-time best-fit is $\tilde\beta = 0$ across every DESI DR2 (+ SNe + CC) combination ($\Delta\text{AIC} = +2.00$, $\Delta\text{BIC} = +2.56$ to $+7.52$), with 95% CL upper bounds $\tilde\beta < 1.47\times 10^{-3}$ (DESI DR2), $< 8.72\times 10^{-4}$ (+Pantheon+), and $< 6.44\times 10^{-4}$ (+DES-Y5; $M_\beta > 5.72\times 10^{-32}\,\text{eV}$), confirmed by ensemble MCMC. Requiring pre-recombination admissibility ($z \le 10{,}000$) tightens the ceiling to $\tilde\beta < 2.94 \times 10^{-14}$ ($M_\beta \ge 8.48 \times 10^{-27}\,\text{eV}$), rendering $\Lambda$GfE observationally indistinguishable from $\Lambda$CDM ($\Delta\text{AIC} > 0$, $\Delta\text{BIC} = +0.67$ to $+5.75$).
  - **GfE + thawing scalar (`M3`):** the scalar slope $\lambda$ alone (`M3_GR`, $\tilde\beta = 0$) reproduces CPL's late-time $\Delta\chi^2$ (`-4.86` Pantheon+, `-8.28` Union3, `-12.34` DES-Y5) with better AIC/BIC; adding $\tilde\beta > 0$ provides no statistically justified improvement and violates early-universe admissibility by $>10$ orders of magnitude.
