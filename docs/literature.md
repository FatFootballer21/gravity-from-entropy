# Literature map for GfE

Every paper connected to the 2025 "Gravity from Entropy" programme, what it says,
and what it means for this project. **All twelve have been read in full**, not
just abstracts. Status column says whether we depend on it.

Statuses: **CORE** (we implement it), **REF** (validation target), **RISK**
(undermines an assumption), **CONTEXT** (background only).

---

## A. Bianconi — the theory

### A1. *Quantum entropy couples matter with geometry* — arXiv:2404.08556 (2024) — CONTEXT

The **discrete precursor**, 33 pages. Same idea but on higher-order networks
(cell complexes) rather than a continuum manifold:
- topological spinors live on nodes, edges and higher-cells, play the role of matter;
- discrete Dirac operators depend on the network metric and on gauge fields via a
  discrete minimal substitution;
- the action has two terms: $-\ln$ of the metric volume (which gives the
  *entropy of the geometry* in vacuum) and the QRE between network metric and
  induced metric.

**Why it matters here:** it explains where the two-piece structure of the
continuum action comes from, and it is the reason the vacuum term is not
arbitrary. It also demonstrates that the construction works with a *sum over
cells*, which is closer to a numerical discretisation than the continuum
formulation — worth revisiting if the continuum grid gets awkward.

### A2. *Gravity from entropy* — arXiv:2408.14391v7, PRD (2025) — **CORE**

The theory. Implemented in `gfe/`. Key equations as catalogued in
`docs/formalism.md`: 24-37 (Dirac-Kähler field, induced metric), 40-44 (GQRE
action), 45-47 (low-coupling limit giving $3\beta R$), 49-53 (G-field Lagrange
multipliers), 55-68 (equations of motion).

Also contains the warm-up scalar scenario (Eq. 14-20), which is our test #5.

### A3. *The QRE of the Schwarzschild black-hole and the area law* — arXiv:2501.09491v3, Entropy 27, 266 (2025) — **REF (gate B)**

Closed-form result, Eq. 34:
$L = -\ln[(1-2x)^2(1+x)^4]$, $x=\beta_G R_s/r^3$.
Eq. 37 gives $S(R_s,\tau')$; Eq. 38 its large-$R_s$ form; Eq. 41-43 the area law.

**Two internal inconsistencies found** in this paper — see `docs/validation.md`
§B.1, §B.2. This is the most consequential finding for the project so far.

### A4. *Beyond holography: the entropic quantum gravity foundations of image processing* — arXiv:2503.14048v3 (2025) — CONTEXT

Proves the **Perona–Malik** anisotropic-diffusion algorithm is exactly the gradient
flow maximising the GfE action, in the Euclidean warm-up scenario (image support
metric vs. metric induced by the image).

**Why it matters here:** this is a free, cheap, *visualisable* test of the action
maximisation machinery, on a 2-D grid, with a known algorithm to compare against.
Consider it as an optional extra validation for `gfe/qre.py` — it exercises the
gradient-flow direction of the theory, which the GR-limit gate does not.

### A5. *Thermodynamics of the Gravity from Entropy theory* — arXiv:2510.22545v5 (2025) — **REF (gate C)**

Most useful paper for gate C. Gives concretely:
- Eq. 32: FRW reduction $L = -\sum_{k=0}^{4} z_k\ln(1-u_k)$, with degeneracies
  $z_k = 1$ for $k\in\{0,1\}$ and $z_k=3$ otherwise. **This is directly
  implementable** — five flattened eigenvalue modes for FRW.
- Eq. 33: internal energy density $E = 2\beta\Lambda_G$.
- Eq. 34-37: $G_k = \partial L/\partial u_k = 1/(1-u_k)$ (the **Legendre
  transform**), and $E = \sum_k z_k[G_k - 1 - \ln G_k]$.
- Eq. 44-45: temperature $\theta_k = G_k - 1 = u_k/(1-u_k) \approx u_k$.
- Eq. 47: **first law** $\delta\epsilon_k = \theta_k\delta s_k - \pi_k\delta v$.
- Entropy non-decreasing; total GQRE per unit volume not increasing.

**Methodological caution from the paper itself (p.7):** they treat Friedmann
universes as *approximate* GfE solutions with $\tilde G = \tilde I$, and insert
them into the full action, by explicit analogy with mean-field theory / the
Ginzburg criterion. So the FRW results are not exact GfE solutions. Gate C must
reproduce this same approximation, and the convergence claim is about
low-energy/small-curvature, not about exactness.

### A6. *Λ-Gravity from Entropy* — arXiv:2610.34496v1 (Oct 2026) — **exists; CONTEXT for v1**

**Yes, it exists**, and it is by Bianconi. 18 pages. Read in full.

It is a **generalisation** of GfE, not a restatement. The construction:
- introduce the local volume $\omega$, identified on shell with $\sqrt{-g}$, via a
  Lagrange multiplier $\Lambda$ enforcing $C[\omega,g] = \omega - \sqrt{-g} = 0$
  (Eq. 29);
- $L_{\Lambda GfE} = L_{GfE} + L_\Lambda$ with
  $L_\Lambda = 6\beta\Lambda\,\omega(\omega - \sqrt{-g})$ (Eq. 30-31);
- $\Lambda$ is **not** obtained by varying $\omega$ (that would force
  $\Lambda = 0$ and change nothing). Instead $\Lambda$ is fixed by demanding
  **local Weyl stationarity of the action modulo the volume constraint** — a
  principle distinct from ordinary Weyl gauge symmetry;
- low-energy/small-curvature: $\Lambda = R/4 + \kappa T/4$ (Eq. 39), and the
  equations become the **trace-free Einstein equations**
  $R_{\mu\nu} - \frac14 g_{\mu\nu}R = \kappa(T_{\mu\nu} - \frac14 Tg_{\mu\nu})$
  (Eq. 41);
- hence any vacuum-energy contribution $\rho_{vac}g_{\mu\nu}$ cancels — this is a
  **cosmological-constant-problem** paper;
- Bianchi identity forces $\nabla_\mu\Lambda = 0$ on shell (Eq. 42-43), so
  $\Lambda$ is constant.

Two dark-energy contributions: the emergent dynamical $\Lambda_G$ from GfE, plus
the constant $\Lambda$. The theory **cannot predict $\Lambda$'s value**.

**Why it stays out of v1:** you scoped to GfE as-is. But note carefully — this
paper *changes the field equations*, so if you ever want to compare your solver
against the ΛGfE literature, gate A's target shifts from Einstein to
trace-free Einstein. Worth keeping the hook: `L_Λ` is a two-line addition once
the G-field machinery exists.

---

## B. Independent groups

### B1. Thattarampilly & Zheng — *Inflation from entropy* — arXiv:2509.23987v3, EPJC 85, 1433 (2025) — **REF (gate C, most important find)**

**I had missed this paper entirely until this review.** It is the most directly
useful reference for gate C, and it independently validates the programme.

- Derives modified Friedmann equations from GfE; recovers standard Friedmann when
  higher-order terms are negligible.
- Uses the slow-roll parameters $\epsilon = -\dot H/H^2$, $\eta = -d\epsilon/dN$,
  and the variable $x = 2\beta G H^2$ (or $GH^2$).
- Finds **two regimes**: $0 < x \lesssim 0.08$ and $0.12 \lesssim x < 1/6$.
  Slow roll is broken near $x \sim 0.08$.
- Inflationary solutions with no extra matter fields; $\Lambda_G$ large as
  $x \to 1/6$, driving accelerated expansion.
- Also finds a **phantom-like** regime for $0.08M_{pl} \lesssim H \lesssim 0.11M_{pl}$
  with $\epsilon$ small and **negative**.
- Claims a viable CMB spectrum assuming standard slow-roll-to-observable relations.

**Action item for gate C:** this paper's equations are a better target than the
thermodynamics paper, because they are *dynamical* (Friedmann evolution) rather
than thermodynamic bookkeeping. Gate C should reproduce (a) the modified
Friedmann equations, (b) the $x \ll 1/6$ slow-roll behaviour $\epsilon \to 0$,
and ideally (c) the two-regime structure. The $x \to 1/6$ divergence of $\Lambda_G$
is a sharp, cheap numerical probe.

`[OPEN]` item for `docs/formalism.md`: this paper sets $\beta = 1/2$ in places.
That is a *third* normalisation convention alongside [P1]'s $3\beta R$ and [P2]'s
$\beta_G$. Resolving this bears directly on open item 3.

### B2. Thattarampilly, Zheng, Kakkat — *Spherically symmetric black holes in GfE and spontaneous emission* — arXiv:2602.13694v1 (Feb 2026) — REF

- Schwarzschild receives **perturbative $r^{-4}$ corrections**; consistent with
  current strong-field tests (S2 orbit, EHT constraints).
- Inherent higher-order geometric stresses drive mass evolution.
- Large-$M$ limit: **constant** background evaporation rate $-\beta/24$
  ("entropic leakage"); intermediate scales: recovers $\dot M \propto M^{-2}$
  Hawking scaling from a purely classical response.

**Relevance:** this is the closest thing to a *numerical black-hole solution* in
the GfE literature, and it is exactly the kind of output your Phase 2-3 solver
should be able to produce. It also gives a second, independent handle on $\beta$
(through $-\beta/24$).

### B3. Pereira — *Vacuum GfE: Stability, Spectra, and Exact Waves* — arXiv:2607.18518v1 — **RISK**

26 pages, the most technically serious critique.

- Minkowski Hessian is **exactly** that of quadratic gravity
  $A R + B R_{\mu\nu}R^{\mu\nu}$, with
  $A = 3\beta/\ell_P^4$, $B = 5\beta^2/(2\ell_P^4)$ (Eq. 212).
- Spectrum (Eq. 213): massless graviton, scalar $m_0^2 = 3/(5\beta)$,
  **opposite-residue spin-2 with $m_2^2 = -6/(5\beta) = -2m_0^2$**.
- For $\beta > 0$ (needed for correct Einstein normalisation) the spin-2 branch is
  **tachyonic**.
- Explicitly: *"No point on the GfE coupling ray combines conventional Einstein
  normalization with non-tachyonic nonzero scalar and spin-2 sectors."*
- Every 4-D Ricci-flat metric solves the local bulk equations through quadratic
  order; square-zero Ricci-flat pp-waves are exact local vacuum solutions.

**Note for gate A:** the $A = 3\beta/\ell_P^4$ coefficient is *independently
confirms* the $3\beta R$ of [P1] Eq. 45. That is a useful cross-check — and it
means the coefficient in `docs/formalism.md` §6 is solid even though the
$\beta \leftrightarrow G_N$ matching is not.

### B4. Pereira — *Gravitational Waves and Matter Constraints in GfE* — arXiv:2609.03082v1 — **RISK**

- On generic FLRW backgrounds the tensor sector has a **hyperbolicity obstruction**:
  nonzero real TT characteristics only when $\dot H = K/a^2$.
- Away from that locus the temporal principal roots become complex → high-frequency
  non-hyperbolicity.
- A rank theorem: one foundational multiplet cannot supply the isotropic bivector
  response needed to fix it; $N \geq 2$ multiplets are the first not excluded.

**Direct consequence for Phase 6:** any FLRW perturbation simulation will hit this.
Restrict to the locus $\dot H = K/a^2$, or expect the failure and report it as a
reproduction of B4.

### B5. Pereira, Thattarampilly, Kakkat — *Scalar Black-Holes in GfE* — arXiv:2611.09737v1 — REF

- Dirac–Kähler matter equation splits into a scalar equation **plus a two-form
  consistency condition**; the latter is automatic for a radial scalar.
- An exact integral identity forbids regular, minimally coupled, static scalar hair
  with $m^2 \geq 0$ on the "identity-connected branch".
- Non-minimal coupling $\xi$ can evade sign arguments in a limited curvature region,
  but a finite interval of $\xi$ still admits no branch bifurcating from vacuum.

**Relevance:** this one is written at exactly the level of detail
`docs/formalism.md` needs. It may resolve open items 1-2 (the $M_{(1)}$/$M_{(2)}$
projections) — **read it again closely when deriving those.**

### B6. Gohar — *Gravity from generalized entropy* — arXiv:2610.19106v1 — RISK / OPPORTUNITY

Extends GQRE to Tsallis, Rényi, Sharma–Mittal (**GfGE**):
- linearised GfE spectrum contains a **healthy scalar and a Planck-scale
  tachyonic spin-2 ghost** — consistent with B3;
- the ghost is removed if curvature enters **only through its scalar trace**, or if
  the entropy generator is flat to quadratic order at the identity
  ($F''(1) = 0$);
- that second branch gives **exact GR for Tsallis at $q=0$**, and ghost-free
  $f(R,L_m)$ for Rényi and Sharma–Mittal;
- on shell, the auxiliary G-field $\propto$ the tensor in **Wald's entropy formula**;
- horizon entropy for analytic generators: area term + constant + $1/\text{area}$
  corrections;
- Table I gives $m_2^2 = -6/(5\beta)$, $m_0^2 = 3/(5\beta)$ for GfE, matching B3.

**Opportunity:** `F''(1)=0` is a one-line change to the flattening layer
(replace the log with a different generator). If you later want to escape the
ghost without abandoning the framework, GfGE is the documented route, and the
trace-projected branch keeps everything else intact.

---

## C. What changed in the project after this review

1. **Gate C reference changed.** arXiv:2509.23987 (inflation) is now the primary
   target, not just the thermodynamics paper. Its modified Friedmann equations and
   two-regime structure are concrete and reproducible.
2. **`docs/formalism.md` §6 gained a third normalisation convention** to reconcile
   ($\beta$, $\beta_G$, and the $\beta=1/2$ of B1).
3. **Gate A's coefficient got independent confirmation** from B3 ($A=3\beta/\ell_P^4$),
   so §6's $3\beta$ is safe even though the $G_N$ matching is not.
4. **Phase 6 has a known failure mode** (B4) to design around rather than discover.
5. **An optional extra test surfaced** (A4, Perona–Malik) for validating the
   action's gradient flow on a 2-D grid.
6. **ΛGfE (A6) is confirmed real** but stays out of v1; `L_Λ` is a cheap later
   addition, and it would move gate A's target to trace-free Einstein.

## D. Papers still not read

None known. The searches run were
`all:"gravity from entropy"`, `all:"entropic quantum gravity"`,
`all:"inflation from entropy"`, and `au:Bianconi AND all:entropy` (35 hits, filtered
to the GfE-relevant ones). Citation-chasing from B2's reference list is what
surfaced B1. If a further GfE paper appears, `scripts/arxiv_watch.py` will catch it.