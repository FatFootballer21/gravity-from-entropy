# Validation report

Gates A (GR limit), B (Schwarzschild area law), C (Friedmann recovery).

| Gate | Status | Notes |
|---|---|---|
| A — GR limit | not started | needs Phase 2 field equations |
| B — area law | **partially verified** | Lagrangian ✓, entropy formulas have 2 discrepancies (§B.1, §B.2) |
| C — Friedmann | not started | needs Phase 2-3 |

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

### B.1 Discrepancy: Eq. (37) does not asymptote to Eq. (38)

**Claimed:** Eq. (38) says $S \to 64\pi M\tau'\beta_G\ln(3/2)\,R_s$ for large $R_s$.

**What Eq. (37) actually gives.** Writing $a=R_s^3$, $b=\beta_GR_s$, the bracket is

$$3a\ln a + 6b\ln\tfrac32 - (a-2b)\ln(a-2b) - 2(a+b)\ln(a+b)$$

At large $R_s$, the leading pieces are
$3\ln a - \ln a - 2\ln a = (3-1-2)\ln a = 0$.
The $R_s\ln R_s$ coefficient **cancels exactly**. What survives is
$O(1)\cdot\ln R_s$ plus $O(b)=O(\beta_G R_s)$ terms, so

$$S \propto \beta_G R_s + O(\ln R_s),$$

linear in $R_s$ but with a coefficient set by the $\beta_G R_s\ln 3/2$ and
$\beta_G R_s\ln(a)$ terms, **not** by the $64\pi\ln(3/2)$ of Eq. (38).

Numerically, for $M=\tau'=1$, $\beta_G=10^{-2}$: $S/R_s \to 8.152\times10^{-3}$
from Eq. (37), versus $8.152\times10^{-1}$ from Eq. (38) — a factor of **100**.

**Reading:** almost certainly a dropped factor in one of the two printed
equations (a $1/100$ here is suspiciously close to $1$ vs. $\ln(R_s)$-vs-$\ln(R_s^3)$
bookkeeping), or an erratum. Either way **the two cannot both be right**.

**Consequence for the project:** Gate B must be defined against Eq. (37) — the
explicit integral — not against Eq. (38)/(41)/(43). Do not hard-code
$C \approx 12.9749\beta_G\tau'$ as a target.

Test: `test_S37_reproduces_S38_at_large_Rs` (`xfail`, strict).

### B.2 Discrepancy: Eq. (41)+(43) are inconsistent with Eq. (37)

**Claimed:** $S \simeq C\frac{A}{4G}$ with $A = 16\pi G^2M^2$ and
$C = 32\ln(3/2)\beta_G\tau'$.

Substituting: $C A/(4G) = 32\ln\tfrac32\,\beta_G\tau' \cdot 4\pi G M^2
= 128\pi\ln\tfrac32\,\beta_G\tau'\,G M^2$.

That scales as $G M^2$. Eq. (37) at $R_s = 2GM$ scales very differently in $M$
because of the $\ln$ terms. The two expressions are not the same function of $M$.

**Consequence:** the normalisation of $\beta_G$ (whether it equals the $\beta$ of
[P1], and what power of $\ell_P$ / $G$ it carries) is **not fixed** by [P2] alone.
This is open item 3 in `docs/formalism.md` §7, promoted to a *confirmed*
blocker for Gate B rather than a suspicion.

Test: `test_area_law_normalisation_from_S37` (`xfail`, strict).

### B.3 What Gate B can be, given B.1 and B.2

Since the coefficient is contested, define Gate B as **structural**, not
numerical:

1. $L(r)$ matches Eq. (34) to machine precision on the positivity domain.
   *Already passing.*
2. $S(R_s)$ from numerically integrating (P2.34) over the Schwarzschild volume
   matches Eq. (37) to the achievable tolerance.
3. $S(R_s)$ is linear in $R_s$ for large $R_s$ (extensivity / area-law scaling).
   *Holds for Eq. (37); test passing.*
4. The $r_0$ cutoff and $S\to0$ as $R_s\to R_0$ behaviour.

Only after an erratum or the $\beta_G\leftrightarrow G_N$ matching is settled
should item (5), the *coefficient* $C$, be checked against a number.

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

**Consequence:** $\kappa = \alpha/\beta = 8\pi G_N$ and hence $\alpha' = 1/6$,
which was already unaffected, stands. Nothing else in the four discrepancies in
this file is touched.

### Side findings about [P1], recorded but not acted on

- **Dimension inconsistency.** Line 396 writes $\beta = \beta'\ell_P^2$, while
  line 556 writes $\alpha = \alpha'\ell_P^4$ and lines 219/396 write
  $\alpha = \alpha'\ell_P^d$. These cannot all hold for general $d$.
- **The $2K_{ab}$ normalisation is only stated for a diagonal basis**, in [B5]
  App. A. It generalises correctly (measured on FRW), but no paper states the
  general form.

`[OPEN]` The $\beta = 1/(48\pi)$ Planck-unit normalisation was derived earlier
under open item 3 and should be re-derived against the source text in light of
the $\ell_P^2$ vs $\ell_P^4$ inconsistency above.

## Gate C — Friedmann recovery

Not started. Phase 3. Depends on [P3].

---

## Reproducing

```bash
python3 -m pytest tests/ -q
```

Expected: 39 passed, 2 xfailed. The two `xfail`s are B.1 and B.2 above and are
marked `strict=True` so that if a future version of the paper (or a correction
found in the literature) makes those equations consistent, the suite will
*loudly* tell us rather than silently keep them excluded.
