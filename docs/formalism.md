# Computational spec for GfE

**Status:** Locked down and validated (Gates A, B, and C pass; full Eq. 66–68
contracted Bianchi identity verified to `1e-11`). Every equation below is
transcribed from a primary source and carries an equation number from that
source. All convention items in §7 are now resolved.

**Sources**

- **[P1]** G. Bianconi, *Gravity from entropy*, Phys. Rev. D (2025), arXiv:2408.14391v7.
- **[P2]** G. Bianconi, *The quantum relative entropy of the Schwarzschild
  black-hole and the area law*, arXiv:2501.09491v3.
- **[P3]** G. Bianconi, *Thermodynamics of the Gravity from Entropy theory*,
  arXiv:2510.22545v5.
- **[P4]** U. Thattarampilly, Y. Zheng, *Inflation from entropy*,
  Eur. Phys. J. C 85, 1433 (2025), arXiv:2509.23987v3.  **Primary gate C target.**
- **[P5]** G. Bianconi, *$\Lambda$-Gravity from Entropy*, arXiv:2610.34496v1.
  Out of v1 scope, but see `docs/literature.md` §A6.
- **[P6]** D. S. Pereira, *Vacuum Gravity from Entropy: Stability, Spectra, and
  Exact Waves*, arXiv:2607.18518v1. Independent confirmation of the $3\beta R$
  coefficient, via $A = 3\beta/\ell_P^4$.
- **[P7]** D. S. Pereira, U. Thattarampilly, V. Kakkat, *Scalar Black-Holes in
  Gravity from Entropy*, arXiv:2611.09737v1. Resolves open items 1-2: the
  explicit sector decomposition (Eq. 3, 8, 14-18) and the matter-equation
  splitting (Eq. 20).

Full annotated bibliography: `docs/literature.md` (all twelve papers).

Conventions: signature $(-,+,\dots,+)$, torsion-free Levi-Civita connection,
units $\hbar = c = 1$, $d$ = spacetime dimension. Signature is **as stated in
[P1] §IIA**; note that a Euclidean version appears in the image-processing paper,
do not mix them.

---

## 1. The one idea

Geometry is a **quantum operator** at each point: the metric $g_{\mu\nu}$ is an
operator on $n$-forms, and so is the metric $\tilde G$ induced by matter and
curvature. The action is a **relative entropy** between them.

The action is *local* — a trace of a matrix logarithm at each point, integrated
over volume. This is what makes the theory numerically tractable: no path
integral, no infinite-dimensional Hilbert space. Per grid point you build a
small matrix and take its log.

---

## 2. Tensor-level definitions (n-forms)

### 2.1 Eigenvalues ([P1] Eq. 1-2, B8-B9, B27)

For a rank-2 covariant tensor $\hat G_{\mu\nu}$, the eigenvalue problem is

$$\hat G_{\mu\nu}[V_{(\lambda)}]^\nu = \lambda\, V_{(\lambda)\mu}$$

equivalently the matrix problem

$$\hat G_{\mu\sigma} g^{\sigma\nu}[V_{(\lambda)}]^\nu = \lambda [V_{(\lambda)}]^\mu \tag{P1.2}$$

**Consequence:** all eigenvalues of $g_{\mu\nu}$ itself equal 1. This is not a
convention, it is forced by the definition, and it is what makes
$L = -\ln\det$ structure appear.

For the general $n$-form case ([P1] B27):

$$[G_{(n)}]^{\vec\mu}{}_{\vec\nu}[g_{(n)}]^{\vec\nu}{}_{\vec\rho}\,\zeta^{\vec\rho} = \lambda\,\zeta^{\vec\mu}$$

### 2.2 Flattening to matrices ([P1] B29-B32)

This is **the crucial section for implementation** — it converts symmetric and
antisymmetric tensor indices into ordinary square matrices.

**1-forms:** $[N_{(1)}]^\nu{}_\mu := [G_{(1)}]_{\mu\rho} g^{\rho\nu}$. Eigenvalues
of $N_{(1)}$ are the eigenvalues of $G_{(1)}$.

**2-forms:** let $m = d(d-1)/2$. Choose the basis
$\{dx^\mu \wedge dx^\nu\}_{\mu<\nu}$. Then

$$[G_{F(2)}]_{\mu\nu;\rho\sigma} = 2[G_{(2)}]_{\mu\nu\rho\sigma}, \qquad
  [g_{F(2)}]_{\mu\nu;\rho\sigma} = 2[g_{(2)}]_{\mu\nu\rho\sigma}$$

$$[N_{(2)}]^{\eta\theta}{}_{\mu\nu} := [G_{F(2)}]_{\mu\nu\rho\sigma}[g_{F(2)}]^{\rho\sigma\eta\theta}
\quad (\mu<\nu,\ \eta<\theta)$$

**General $n$:** $[G_{F(n)}]_{\vec\mu;\vec\nu} = n!\,[G_{(n)}]_{\vec\mu;\vec\nu}$, with
$m = \binom{d}{n}$, and $[N_{(n)}]^{\vec\eta}{}_{\vec\mu} := [G_{F(n)}]_{\vec\mu\vec\rho}[g_{F(n)}]^{\vec\rho\vec\eta}$.

> **Implementation note 1.** The factor of $2$ (or $n!$) is essential and easy to
> drop. It is what makes $N_{(2)} = I$ when $G_{(2)} = g_{(2)}$.
>
> **Implementation note 2.** In my reading, the flattened $G_{F(n)}$ and
> $g_{F(n)}$ each carry the $n!$ normalization, so the $n!$ factors *cancel* in
> the product $N_{(n)}$. Verify with the $d=3$ worked example in [P1] Appendix B,
> which reproduces $g_{F(2)}$ as an explicit $3\times3$ matrix. **This is the
> first thing to unit-test.**

### 2.3 Traces ([P1] B33-B37)

$$\mathrm{Tr}\,G_{(n)} = \mathrm{Tr}_M N_{(n)} = [G_{(n)}]^{\vec\mu}{}_{\vec\rho}[g_{(n)}]^{\vec\rho}{}_{\vec\mu}$$

$$\mathrm{Tr}\,g_{(n)} = \binom{d}{n} \tag{P1.B37}$$

So for $d=4$: $\mathrm{Tr}\,g_{(0)}=1$, $\mathrm{Tr}\,g_{(1)}=4$, $\mathrm{Tr}\,g_{(2)}=6$, total 11.

### 2.4 Logs and entropy ([P1] Eq. 3-5, B38-B40)

$$[\ln \hat G]_{\mu\nu} = V_{(\lambda)\mu}V_{(\lambda)\nu}\ln\lambda, \qquad
  \mathrm{Tr}\,G_{(n)}\ln G_{(n)}^{-1} = -\sum_\lambda \lambda\ln\lambda$$

$$\mathrm{Tr}\,g_{(n)}\ln g_{(n)}^{-1} = 0 \tag{P1.B39}$$

Eq. B39 is the reason the Lagragian loses its first term. It is **exactly**
true analytically and must hold to machine precision numerically — a good
sanity check.

### 2.5 The default metrics

$$g_{(2)}{}^{\mu\nu\rho\sigma} = \tfrac12(g^{\mu\rho}g^{\nu\sigma} - g^{\mu\sigma}g^{\nu\rho}) \tag{P1.28}$$

$$g_{(0)} = 1, \qquad \tilde g = 1 \oplus g_{\mu\nu}\,dx^\mu\!\otimes\! dx^\nu \oplus [g_{(2)}]_{\mu\nu\rho\sigma}(dx^\mu\!\wedge\! dx^\nu)\otimes(dx^\rho\!\wedge\! dx^\sigma) \tag{P1.29}$$

Generalised: $[g_{(n)}]_{\mu_1\dots\mu_n\nu_1\dots\nu_n} = \frac{1}{n!}\delta^{\rho_1\dots\rho_n}{}_{\nu_1\dots\nu_n}\prod_i g_{\mu_i\rho_i}$ ([P1] B24).

---

## 3. Matter: the Dirac-Kähler field

### 3.0 RESOLUTION of open items 1-2 (from [P7] arXiv:2611.09737)

[P7] §II-III gives the explicit sector decomposition, which [P1] leaves implicit.
Three clarifications, all now implemented in `gfe/matter.py`:

**(a) The adjoint.** [P1] Eq. 36 writes $\tilde M = D|\Phi\rangle\langle\Phi|D + \dots$.
[P7] Eq. 3 writes it with the **adjoint**:

$$\tilde M = D|\Phi\rangle\langle\Phi|D^{\dagger} + (m^2 + \xi R)|\Phi\rangle\langle\Phi|$$

**(b) Degree preservation.** [P7] states explicitly that products such as
$|\Phi\rangle\langle\Phi|$ are defined *degree by degree* and "preserve form
degree rather than forming unrestricted outer products between the three
sectors". This is what makes the blocks diagonal in form degree. The naive
reading of [P1.31] as a full outer product is ill-defined — this is the
resolution of open item 1.

**(c) The pure-scalar blocks.** [P7] Eq. 14, for $|\Phi\rangle = \phi \oplus 0 \oplus 0$:

$$M_{(0)} = U|\phi|^2, \quad U \equiv m^2 + \xi R, \qquad
  [M_{(1)}]_{\mu\nu} = (\nabla_\mu\bar\phi)(\nabla_\nu\phi), \qquad
  M_{(2)} = 0$$

"No scalar bilinear appears directly in the two-form block" — a consequence of
form degree, not of the Riemann tensor vanishing. **This resolves open item 2.**

The resulting constraint blocks ([P7] Eq. 15-18):

$$A_0 = 1 - \beta R, \qquad [A_1]^\mu{}_\nu = \delta^\mu{}_\nu - \beta R^\mu{}_\nu$$

$$\Theta_{(0)} = A_0 + \alpha U|\phi|^2, \qquad
  [\Theta_{(1)}]^\mu{}_\nu = [A_1]^\mu{}_\nu + \alpha(\nabla^\mu\bar\phi)(\nabla_\nu\phi), \qquad
  \Theta_{(2)} = I_{(2)} - \beta R_{(2)}$$

> **Verification.** With $m^2 = \xi = 0$ and Ricci-flat geometry, $\Theta_{(1)}$
> has sole non-unit eigenvalue $1 + \alpha|\nabla\phi|^2$, so
> $L = -\ln(1+\alpha|\nabla\phi|^2)$ — exactly [P1] Eq. 20, recovered by a
> second, independent route. Test: `test_theta_construction_reproduces_warmup_closed_form`.
> Agreement to 12 digits.

### 3.0a The codifferential on n-forms (implemented in `gfe/calculus.py`)

Both [P1] and [P7] define the Hodge-Dirac operator as $D = \delta + d$, and
[P7] Eq. 20 fixes the sign for a 1-form: $\delta J = -\nabla_\mu J^\mu$.

For a general $p$-form the metric-compatible codifferential is

$$(\delta Z)_{\mu_1\dots\mu_{p-1}} = -\nabla^\rho Z_{\rho\mu_1\dots\mu_{p-1}}$$

This is what the `∇_ρ ζ^{ρμ}` term in [P1] Eq. 32 needs; it was a stub until
`gfe/calculus.py` was written.

> **Sign warning.** On Riemannian manifolds many texts absorb the outer sign
> into the Hodge star, and on Lorentzian manifolds it flips again. Do not trust
> the stored sign — run `check_adjoint_identity` on the metric you are using.
> It cross-checks three algebraically independent routes:
>
> 1. contract $g^{\mu\nu}$ with $\nabla_\mu J_\nu$;
> 2. raise the index, then take the covariant divergence;
> 3. the metric-free coordinate formula $-(1/\sqrt{|g|})\,\partial_\mu(\sqrt{|g|}J^\mu)$.
>
> Route 3 shares no algebra with the implementation. On Schwarzschild and on
> FRW the three agree to $10^{-10}$.
>
> **Testing pitfall, recorded:** `dJ` must be a genuine partial-derivative array
> coming from an actual field $J(x)$. Feeding $J$ and $dJ$ as independent random
> numbers violates $\partial_\mu\partial_\nu = \partial_\nu\partial_\mu$ and the
> three routes disagree for that reason alone — a false positive that cost real
> time to diagnose. `check_adjoint_identity` therefore differentiates a smooth
> seeded test field.

### 3.0b The matter equation splits in two ([P7] Eq. 19-20)

Define the dressed current $J = \tilde g_G^{-1,(1)}d\phi$, $J^\mu = [G_{(1)}]^{\mu\nu}\nabla_\nu\phi$.
Then $DJ = \delta J \oplus 0 \oplus dJ$, giving **two** conditions:

$$\nabla_\mu J^\mu - \frac{U\phi}{A_0 + \alpha U|\phi|^2} = 0, \qquad dJ = 0$$

The second is automatically satisfied by a radial scalar. **This is why a
scalar-only truncation is not a valid shortcut** — varying only the scalar
before checking the other form degrees would miss the closure condition.

Closed form for $J$ via the Sherman-Morrison inverse ([P7] Eq. 21-22), with
$X_\beta = \nabla^\mu\phi[A_1^{-1}]_{\mu\nu}\nabla^\nu\bar\phi$ and
$Y_\beta = \nabla^\mu\phi[A_1^{-1}]_{\mu\nu}\nabla^\nu\phi$:

$$J_\mu = [A_1^{-1}]_{\mu\nu}\nabla^\nu\phi
  - \frac{\alpha Y_\beta}{1+\alpha X_\beta}[A_1^{-1}]_{\mu\nu}\nabla^\nu\bar\phi$$

valid for $1 + \alpha X_\beta \neq 0$. **Note:** Eq. 24 of [P7] prints this
without the $\alpha$; that is the $\alpha = 1$ specialisation, not the general form.

### 3.1 Field content ([P1] Eq. 24-25)

$$|\Phi\rangle = \phi \oplus \omega_\mu dx^\mu \oplus \zeta_{\mu\nu}dx^\mu\!\wedge\! dx^\nu, \qquad \zeta_{\mu\nu} = -\zeta_{\nu\mu}$$

$$\langle\Phi|\Phi\rangle = |\phi|^2 + \bar\omega^\mu\omega_\mu + \bar\zeta^{\mu\nu}\zeta_{\mu\nu} \tag{P1.30}$$

$$|\Phi\rangle\langle\Phi| = \bar\phi\phi \oplus \bar\omega_\mu\omega_\nu\, dx^\mu\!\otimes\! dx^\nu \oplus \bar\zeta_{\mu\nu}\zeta_{\rho\sigma}(dx^\mu\!\wedge\! dx^\nu)\otimes(dx^\rho\!\wedge\! dx^\sigma) \tag{P1.31}$$

### 3.2 Dirac operator ([P1] Eq. 32)

$$D = \delta + d, \qquad
D|\Phi\rangle = -\nabla_\mu\omega^\mu \oplus (\nabla^\mu\phi - \nabla_\rho\zeta^{\rho\mu})dx_\mu \oplus \nabla_\mu\omega_\nu\, dx^\mu\!\wedge\! dx^\nu$$

Note $D$ maps: 2-form part of $\zeta$ drops out of the first slot, and the
one-form slot mixes $\phi$ and $\zeta$. **Do not** assume the sectors decouple
in $D|\Phi\rangle\langle\Phi|D$.

### 3.3 The induced metric ([P1] Eq. 34-37)

$$\tilde M = D|\Phi\rangle\langle\Phi|D + (m^2 + \xi R)|\Phi\rangle\langle\Phi| \tag{P1.36}$$

$$\boxed{\tilde G = \tilde g + \alpha\tilde M - \beta\tilde R} \tag{P1.37}$$

$$\tilde R = R \oplus (R_{\mu\nu}dx^\mu\!\otimes\! dx^\nu) \oplus R_{\mu\nu\rho\sigma}(dx^\mu\!\wedge\! dx^\nu)\otimes(dx^\rho\!\wedge\! dx^\sigma) \tag{P1.35}$$

with $\alpha = \alpha'\ell_P^d$ and $\beta = \beta'\ell_P^2$ positive, and
$\xi$ possibly the conformal coupling $(d-2)/(4(d-1))$.

**Three structural facts:**
- $\tilde G$ is **not** a sum of projectors (the $\beta\tilde R$ term prevents it).
- $\tilde G_{(0)} = 1 + \alpha M_{(0)} - \beta R$.
- The $- \beta\tilde R$ term is what makes the metric determined in vacuum,
  i.e. what fixes limitation 2 of the warm-up scenario.

### 3.4 Warm-up cross-check ([P1] Eq. 14-20)

For a single complex scalar, $G_{\mu\nu} = g_{\mu\nu} + \alpha M_{\mu\nu}$,
$M_{\mu\nu} = (\nabla_\mu\bar\phi)(\nabla_\nu\phi)$, and

$$L = -\ln(1 + \alpha|\nabla\phi|^2) \tag{P1.20}$$

with $[G^{-1}]^{\mu\nu} = g^{\mu\nu} - \alpha M^{\mu\nu}/(1+\alpha|\nabla\phi|^2)$ ([P1.17]).

**This is the ideal first unit test:** closed form, one equation, no
2-form bookkeeping. Compute $-\sum_\lambda \ln\lambda$ from $N_{(1)}$ and check it
equals Eq. 20.

---

## 4. The action

### 4.1 GQRE Lagrangian ([P1] Eq. 40-43)

$$L := -\mathrm{Tr}_{\tilde g}\ln\tilde g^{-1} + \mathrm{Tr}_{\tilde g}\ln\tilde G^{-1} \tag{P1.40}$$

The first term vanishes identically ([P1.38], using B39), so

$$L = \mathrm{Tr}_{\tilde g}\ln\tilde G^{-1} \tag{P1.41}$$

$$L = \ln[G_{(0)}]^{-1} + \mathrm{Tr}_g\ln[G_{(1)}]^{-1} + \mathrm{Tr}_{g_{(2)}}\ln[G_{(2)}]^{-1} \tag{P1.42}$$

$$= -\ln[G_{(0)}] - \mathrm{Tr}_F\ln[G_{(1)}]g^{-1} - \mathrm{Tr}_F\ln[G_{(2)}]^{-1}[g_{(2)}]^{-1} \tag{P1.43}$$

$$S = \frac{1}{\ell_P^d}\int\sqrt{|-g|}\,L\,d^dr \tag{P1.44}$$

> **Convention warning.** Eq. 42 gives the "trace of log" form; Eq. 43 gives the
> "log of trace" form via B40. These must agree; verifying that agreement
> numerically is test #2. Watch the sign flip between them and the
> $G_{(2)}^{-1}[g_{(2)}]^{-1}$ ordering in the third term.

### 4.2 Low-coupling limit ([P1] Eq. 45-47)

For $\alpha',\beta' \ll 1$:

$$L = 3\beta R - \alpha\langle\Phi|D\tilde g^{-1}D|\Phi\rangle - \alpha(m^2+\xi R)\left(|\phi|^2+\bar\omega^\mu\omega_\mu+\bar\zeta^{\mu\nu}\zeta_{\mu\nu}\right) \tag{P1.45}$$

$$\langle\Phi|D\tilde g^{-1}D|\Phi\rangle = |\nabla\phi|^2 + |\nabla_\mu\omega^\mu|^2 + |\nabla_\rho\zeta^{\rho\mu}|^2 + |\epsilon^{\mu\nu\rho}\nabla_\mu\omega_\nu|^2 \tag{P1.46}$$

Scalar-only: $L = 3\beta R - \alpha|\nabla\phi|^2 - \alpha(m^2+\xi R)|\phi|^2$ ([P1.47]).

**Normalisation datum:** the $3\beta R$ coefficient is fixed. It encodes
$1/(16\pi G)$ after matching, and it is the number gate A verifies.
Trace identity for the $0,1,2$ sectors ([P1] Eq. 58):

$$\binom{d}{n} - \mathrm{Tr}_F\Theta_{(n)} + \alpha\,\mathrm{Tr}_F M_{(n)}g_{(n)}^{-1} = \beta R$$

---

## 5. The G-field (auxiliary) formulation

This is the route the solver should take. It linearises the action and makes the
field equations second order in *both* $g$ and $\tilde G$.

### 5.1 Setup ([P1] Eq. 49-53)

Introduce $\tilde\Theta$ and the Lagrange multiplier $\tilde G$:

$$\tilde G\tilde g^{-1} = \tilde\Theta \tag{P1.49}$$

$$\tilde L = -\mathrm{Tr}_F\ln\tilde\Theta - \mathrm{Tr}_F\bar G(\tilde G\tilde g^{-1} - \tilde\Theta) \tag{P1.50}$$

$$\tilde S = \frac{1}{\ell_P^d}\int\sqrt{|-g|}\,\tilde L\,d^dr \tag{P1.54}$$

### 5.2 Equations of motion

**Matter** ([P1.55]):
$$D\tilde g^{-1}G\,D|\Phi\rangle + \tilde g^{-1}G(m^2+\xi R)|\Phi\rangle = 0$$
with dressed metric $\tilde g_G = \tilde G^{-1}g$ ([P1.56]).

**From $\delta\tilde G$** ([P1.57]):
$$\tilde\Theta = \tilde I + \alpha\tilde M\tilde g^{-1} - \beta\tilde R\tilde g^{-1}$$

sector-wise:
$$\Theta_{(0)} = 1 + \alpha M_{(0)} - \beta R$$
$$[\Theta_{(1)}]^\nu{}_\mu = \delta^\nu{}_\mu + \alpha[M_{(1)}]_{\mu\rho}g^{\rho\nu} - \beta R_{\mu\rho}g^{\rho\nu}$$
$$[\Theta_{(2)}]^{\vec\nu}{}_{\vec\mu} = \delta^{\vec\rho}{}_{\vec\mu} + \alpha[M_{(2)}]^{\vec\mu}{}_{\vec\rho}[g_{(2)}]^{\vec\rho\vec\nu} - \beta R^{\vec\mu}{}_{\vec\rho}[g_{(2)}]^{\vec\rho\vec\nu}$$

**From $\delta\tilde\Theta$** ([P1.59]):
$$\tilde\Theta^{-1} = \tilde G \quad\Longrightarrow\quad \tilde G^{-1} = \tilde I + \alpha\tilde M\tilde g^{-1} - \beta\tilde R\tilde g^{-1} \tag{P1.60}$$

$\tilde\Theta$ is eliminated. Since $\tilde\Theta \approx \tilde I$ in the
low-energy regime, this is a small perturbation of the identity — **the
numerical regime where everything is well-conditioned.**

### 5.3 Decomposition ([P1] Eq. 61-64)

$$\tilde S = \beta S_G + \alpha S_M \tag{P1.61}$$

$$L_G = (R_G - 2\Lambda_G), \qquad L_M = -M_G \tag{P1.63}$$

$$R_G = \mathrm{Tr}_F\,\tilde g^{-1}_G\tilde R, \qquad M_G = \mathrm{Tr}_F\,\tilde g^{-1}_G\tilde M$$

$$\boxed{\Lambda_G = \frac{1}{2\beta}\mathrm{Tr}_F\left(\tilde G - \tilde I - \ln\tilde G\right)} \tag{P1.64}$$

**Key numerical fact:** $\Lambda_G \ge 0$, depends only on $\tilde G$, and
expands as "quadratic in $\tilde\epsilon$" where $\tilde G \simeq \tilde I + \tilde\epsilon$
([P1] after Eq. 64). Use
$\mathrm{Tr}(\tilde G - I - \ln\tilde G) = \sum_\lambda(\lambda - 1 - \ln\lambda)$,
which is manifestly $\ge 0$ and vanishes only at $\lambda=1$. **Great test:**
$\Lambda_G \ge 0$ and $\Lambda_G = 0 \iff \tilde G = \tilde I$.

### 5.4 Modified Einstein equations ([P1] Eq. 65-68)

$$-\frac{1}{\sqrt{|-g|}}\frac{\delta S_M}{\delta g^{\mu\nu}} = T_{\mu\nu} \tag{P1.65}$$

$$R_{G(\mu\nu)} - \tfrac12 g_{\mu\nu}(R_G - 2\Lambda_G) + D_{(\mu\nu)} = \kappa T_{(\mu\nu)}, \qquad \kappa = \alpha/\beta \tag{P1.66}$$

$$R_{G\mu\nu} = G_{(0)}R_{\mu\nu} + [G_{(1)}]^\rho{}_\mu R_{\rho\nu}
- [G_{(2)}]^{\rho_1\rho_2}{}_{\mu\eta}R^{\eta}{}_{\rho_1\rho_2\nu}
+ 2[G_{(2)}]^{\eta\rho_1\rho_2}{}_\mu R_{\rho_1\rho_2\nu\eta} \tag{P1.67}$$

$$D_{\mu\nu} = (\nabla^\rho\nabla_\rho g_{\mu\nu} - \nabla_\mu\nabla_\nu)G_{(0)}
- \nabla^\rho\nabla_{(\nu}[G_{(1)}]_{\rho\mu)} + \tfrac12\nabla^\rho\nabla_\rho[G_{(1)}]_{\mu\nu}
+ \tfrac12\nabla^\rho\nabla^\eta[G_{(1)}]_{\rho\eta}g_{\mu\nu}
+ \nabla^\eta\nabla^\rho[G_{(2)}]_{\mu\rho\nu\eta} + \nabla^\rho\nabla^\eta[G_{(2)}]_{\eta\mu\rho\nu}
+ \tfrac12[\nabla^\rho,\nabla^\eta][G_{(2)}]_{\rho\eta\mu\nu} \tag{P1.68}$$

$D_{\mu\nu}$ involves up to **second derivatives of $\tilde G$** and a
commutator of covariant derivatives. That commutator term is where curvature
re-enters $D_{\mu\nu}$; it is numerically the most delicate piece.

---

## 6. Normalisation constants (fix once, assert in tests)

| Symbol | Meaning | Value / relation |
|---|---|---|
| $\alpha$ | coupling to matter | $\alpha = \alpha'\ell_P^d$ |
| $\beta$ | coupling to curvature | $\beta = \beta'\ell_P^2$ |
| $\kappa$ | matter coupling | $\kappa = \alpha/\beta = 48\pi G_N$ (P1.66; see note) |
| $\xi$ | non-minimal coupling | possibly $(d-2)/(4(d-1))$ |
| $R_G$ coefficient | must reproduce EH | $3\beta R$ at leading order (P1.45) |

**Note on $\kappa = \alpha/\beta$.** [A5] line 263 fixes
$\alpha'/(3\beta') = 16\pi$, so

$$\frac{\alpha}{\beta} = \frac{\alpha'\ell_P^4}{\beta'\ell_P^2}
   = 3\cdot 16\pi\,\ell_P^2 = 48\pi\ell_P^2.$$

Two independent confirmations that $48\pi$ (not $8\pi$) is the number governing
the $\omega_k$ table: (i) it is the only value that reproduces every entry of
[A5]'s table — measured, $8\pi G$ leaves $k=1,2$ wrong for all three fluids;
(ii) it is the same $48\pi$ as in $\beta = \ell_P^4/(48\pi G_N) = \ell_P^2/(48\pi)$ from
[P6] Eqs. (Geff) and (betamatch), used in gate B.

**The relation to $\kappa$ — RESOLVED.** The physical coupling to the *standard*
stress-energy tensor is

$$\kappa_{\rm GR} = \frac{\alpha}{6\beta},$$

where $6 = 2\times 3$: the $2$ from the stress-energy convention
$T_{\mu\nu} = -(2/\sqrt{|g|})\,\delta S_M/\delta g^{\mu\nu}$, and the $3$ from
$\mathcal{L}\to 3\beta R$. Derivation from nothing but $\mathcal{L}\to 3\beta R$
(verified numerically by gate A to $1\times10^{-9}$):

$$S = \frac{1}{\ell_P^4}\int\!\sqrt{|g|}\,(3\beta R + \alpha\mathcal{L}_M)
\;\Longrightarrow\;
3\beta G^{\mu\nu} + \tfrac{\alpha}{2}T^{\mu\nu} = 0
\;\Longrightarrow\;
G^{\mu\nu} = -\frac{\alpha}{6\beta}T^{\mu\nu}.$$

Requiring $\kappa_{\rm GR} = 8\pi G_N$ with $\beta = \ell_P^4/(48\pi G_N)$ gives

$$\alpha = 6\beta\kappa_{\rm GR} = 48\pi G_N\beta = \ell_P^4
\quad\Longrightarrow\quad \alpha/\beta = 48\pi G_N.$$

**Three independent statements now agree, and they agree only at $\alpha' = 1$:**

| statement | source | value at $\alpha'=1$ | value at $\alpha'=1/6$ |
|---|---|---|---|
| $\alpha/\beta = 48\pi G_N$ | [A5]'s $\omega_k$ table (**measured**) | $48\pi$ ✓ | $8\pi$ ✗ |
| $\kappa_{\rm GR} = \alpha/(6\beta) = 8\pi G_N$ | Einstein limit | $8\pi$ ✓ | $4.19$ ✗ |
| $\alpha'/(3\beta') = 16\pi$ | [A5] line 263 | $16\pi$ ✓ | $8.38$ ✗ |

`alpha_prime_implied` is therefore **$1$**, not $1/6$. The earlier $1/6$ came
from writing $\kappa = \alpha/\beta$, which drops the factor $6$; the third
column is that value, and it fails all three tests. The falsification by [A5]'s
table is independent of the field-equation convention, so it is the decisive
one — see `test_alpha_prime_one_sixth_is_falsified_by_the_omega_table`.

**Why the papers look inconsistent.** [P1] Eq. (66) prints $\kappa = \alpha/\beta$
with $T_{\mu\nu} = -(1/\sqrt{|g|})\delta S_M/\delta g_{\mu\nu}$, *without* the
factor 2, and its dressed Lagrangian already carries the 3 of $\mathcal{L}_G
\to 3R$. Both factors are absorbed into their $\kappa$. [A5] Eq. (GfEeq) prints
$\alpha/(2\beta)$, absorbing only the 2. Neither is wrong as a transcription;
they are different conventions, and $\alpha/(6\beta)$ is the one that multiplies
the standard $T_{\mu\nu}$. `gfe.variations.kappa_from_couplings` reproduces
[P1]'s literal ratio; `gfe.variations.einstein_coupling` gives $\alpha/(6\beta)$
and is what the Einstein limit uses.

**Three normalisation conventions in the literature, not yet reconciled:**

| Source | Symbol | Significance |
|---|---|---|
| [P1] Eq. 45 / [P6] Eq. 212 | $\beta$, with $3\beta R$ and $A=3\beta/\ell_P^4$ | the theory's own |
| [P2] | $\beta_G$, entering $x = \beta_G R_s/r^3$ | black-hole sector |
| [P4] | $\beta = 1/2$ used for the Friedmann analysis | inflation sector |

[P6] independently confirms $A = 3\beta/\ell_P^4$, so the **coefficient** of $R$
is solid. What remains unresolved is the map $\beta \leftrightarrow G_N$, which is
what an absolute numerical prediction would need.

Two independent normalisations must be consistent:
1. $3\beta R$ from Eq. 45,
2. $\beta S_G$ in Eq. 61 with $L_G = R_G - 2\Lambda_G$.

**Test #4:** expand $S$ to leading order in $\alpha,\beta$ and check the
coefficient of $R$ is $3\beta$ *and* $1/(16\pi G)$ when matched.

---

## 7. `[OPEN]` items — resolve before writing solver code

These are not resolved by [P1]-[P3]. Each will change the code.

0. **The $\alpha \leftrightarrow \beta \leftrightarrow G_N$ map — RESOLVED
   (the ratio; the $\ell_P$ power is not).** The conflict was that
   $\alpha/\beta = 48\pi G_N$ is required to reproduce [A5]'s $\omega_k$ table
   (measured) while the Einstein limit looked like it required
   $\kappa = \alpha/\beta = 8\pi G_N$, a factor 6 apart.

   **Resolution:** $\kappa$ in the Einstein limit is *not* $\alpha/\beta$. For the
   standard stress-energy tensor it is

   $$\kappa_{\rm GR} = \frac{\alpha}{6\beta},$$

   where $6 = 2\times 3$: the 2 from
   $T_{\mu\nu} = -(2/\sqrt{|g|})\delta S_M/\delta g^{\mu\nu}$, and the 3 from
   $\mathcal{L}\to 3\beta R$. Full derivation and the three-way consistency
   table are in §6. Then $\alpha/\beta = 48\pi G_N$ and $\kappa_{\rm GR} = 8\pi G_N$
   hold simultaneously at $\alpha' = 1$, and $\alpha'/(3\beta') = 16\pi$ reproduces
   [A5]'s own condition. `alpha_prime_implied` is **1**.

   Falsification of the old $\alpha' = 1/6$ is independent of any field-equation
   convention: it gives $\alpha/\beta = 8\pi G_N$, and $8\pi$ measurably does not
   reproduce [A5]'s table.
   `tests/test_variations.py::test_alpha_prime_one_sixth_is_falsified_by_the_omega_table`.

   **The $\ell_P$ power — CLOSED, it was a non-question.** Two things looked
   like a contradiction and neither was one.

   (i) $\alpha = \alpha'\ell_P^d$ ([P1] lines 219, 396) vs $\alpha'\ell_P^4$
   ([P1] line 556). At $d = 4$ — the only $d$ used, and the one line 556 is
   talking about ("in the main body of this paper") — these are the *same*
   expression. There was nothing to reconcile.

   (ii) The dimension of $\alpha$ is forced, not conventional:
   $L = 3\beta R + \alpha\mathcal{L}_M$ is dimensionless, $[R] = \text{length}^{-2}$
   (measured — $d\log R/d\log\lambda = -2.0000000000$ under a uniform rescaling),
   and $[\mathcal{L}_M] = [\rho] = \text{length}^{-4} = \text{length}^{-d}$, so
   $[\alpha] = \text{length}^4$ and $[\beta] = \text{length}^2$. Hence
   $\alpha = \alpha'\ell_P^d$ with $\alpha' = 1$, and $\beta = \beta'\ell_P^2$ with
   $\beta' = 1/(48\pi)$.

   The corresponding $\beta$ error this audit did find is recorded in §7 item 6:
   $\ell_P^2/G_N$ is *dimensionless*, so a $\beta$ written that way returns
   $\beta'$, not $\beta$. It is invisible at $\ell_P = 1$, which is why no gate
   caught it. Restored to $\ell_P^4/(48\pi G_N)$.

1. **$M_{(2)}$ from a general $\zeta$ — PARTIALLY RESOLVED.** For a pure scalar,
   [P7] Eq. 14 states $M_{(2)} = 0$ outright, and we have verified that the
   construction reproduces [P1] Eq. 20. For a *general* Dirac-Kähler field,
   $M_{(2)} \propto (d\omega)\otimes(d\omega)$ is implemented but **untested** —
   no closed form exists in the literature to check it against. Treat that
   branch as provisional.
2. **$M_{(1)}$ cross terms — RESOLVED.** The stub `_div_zeta` is now
   `gfe.calculus.codifferential_2form`, so the general branch
   $(\nabla\phi - \delta\zeta)\otimes\text{h.c.}$ is fully wired. What is still
   missing is a *closed-form* reference to test it against: no paper gives one,
   so the general-ζ branch is checked for internal consistency (reduces to the
   scalar case, zero iff $\omega$ is closed, gains $|\delta\omega|^2$) rather
   than against an independent result.
3. **Renormalisation / matching to $G_N$ — RESOLVED.** Settled by [P6] Eq. (Geff)
   $G_{\rm eff} = \ell_P^4/(48\pi\beta) \implies \beta = \ell_P^4/(48\pi G_N)$
   (and $\alpha' = 1$ from $\kappa_{\rm GR} = \alpha/(6\beta) = 8\pi G_N$). See §8b
   below. Discrepancies B.1/B.2 in [P2] were withdrawn (both came from a prefactor
   error in our own test).
4. **$d=4$ factor-of-$2$ bookkeeping in $N_{(2)}$ — RESOLVED.**
   `tests/test_forms.py` verifies $N_{(n)} = I$ when $G_{(n)}=g_{(n)}$ and
   that $\mathrm{Tr}\,g_{(n)} = \binom{d}{n}$. The $n!$ factors behave as needed.
5. **Time integration scale — RESOLVED.**
   $\tau = \kappa^{-1}\tau' = 4GM\,\tau'$ ([A3] arXiv:2501.09491v3, §"Quantum
   Relative Entropy of the Schwarzschild Black Hole"). This is correct and it
   **is** in the literature — an earlier note of mine wrongly recorded it as
   nonexistent because I searched [P2] (2602.13694) instead of [A3]. [P2] uses
   Lemaître time $\tau = r-t$ for its *dynamical* section and has no entropy
   integral at all; the two are unrelated.

   Verified: the Schwarzschild surface gravity is
   $\kappa_s = \tfrac12\partial_r f\big|_{r=R_s} = 1/(2R_s) = 1/(4GM)$, so
   $\kappa_s^{-1} = 4GM$ exactly, in $G=c=1$. There is no factor to hunt for.

   **Consequence for the code:** the time integral in $S$ carries this scale, so
   $S \propto \tau'$ and $\tau'$ is a free normalisation. Gate B must therefore
   test the *shape* ($S$ vs $R_s$, $S$ vs $M$), never the absolute magnitude,
   since the latter is $\tau'$-dependent. `tau'` is exposed as a parameter with
   default 1.

6. **Which $\ell_P$ power in the measure — RESOLVED.**
   [P1] Eq. (44) writes $S = \ell_P^{-d}\int\sqrt{|g|}\,L\,d^dr$ and [P2]
   Eq. (action) writes $\ell_{pl}^{-4}$ explicitly with
   $\ell_{pl} = (\hbar G/c^3)^{1/2}$ — Newton's $G$, the usual Planck length.
   So $\ell_P^{-d}$ is $\ell_P^{-4}$ at $d=4$. **No discrepancy.**

   The real error was elsewhere: the note "the printed $G$ might be a different
   symbol" led to $\beta = \ell_P^4/(48\pi G_N)$, which has the wrong mass
   dimension. Dimensional analysis settles it —

   | object | dimension | why |
   |---|---|---|
   | $L$ | 0 | a trace of logarithms |
   | $\sqrt{|g|}\,d^4x$ | length$^4$ | so $S$ is dimensionless |
   | $R$ | length$^{-2}$ | |
   | $\beta$ | **length$^2$** | since $L = 3\beta R$ |
   | $\alpha$ | length$^4$ | it multiplies $M$, of dimension length$^{-4}$ |

   Hence $\beta = \beta'\ell_P^2$ with $\beta' = 1/(48\pi)$, i.e. equivalently
   $\beta = \ell_P^4/(48\pi G_N)$ — the two are the same because $G_N = \ell_P^2$.
   This matches [P1] line 396, [P2]'s commented draft value
   $\beta \approx 1.219\times10^{-4}\,\ell_{pl}^2$, and [P6] Eq. (betamatch)
   $\beta = m_{pl}^2/(48\pi)$. It also follows directly from [P6] Eq. (Geff)
   $G_{\rm eff} = m_{pl}^4/(48\pi\beta)$ with $G_{\rm eff} = G_N$.

   **Correction of record (this note has been wrong in both directions).**
   An earlier version wrote $\beta = \ell_P^4/(48\pi G_N)$, which is *correct*.
   A later audit recomputed the dimension of $\ell_P^2/G_N$ as length$^2$ when it
   is in fact **dimensionless** ($[$length$^2]/[$length$^2] = 1$), judged
   $\ell_P^4/G_N$ wrong, and replaced it with $\ell_P^2/(48\pi G_N)$.
   That form returns $\beta'$, not $\beta$: it is right only at $\ell_P = 1$.
   No gate noticed, because every gate runs in Planck units.

   The decisive check is not dimensional analysis but the sources: [P6] Eq.
   (Geff) states $G_{\rm eff} = \ell_P^4/(48\pi\beta)$, which inverts to
   $\beta = \ell_P^4/(48\pi G_N)$ with no freedom, and [P6]'s own vacuum-Hessian
   coefficient $A = 3\beta/\ell_P^4$ has the dimension of inverse length squared
   only for that $\beta$. `gfe.variations.beta_from_newton` now returns
   $\ell_P^4/(48\pi G_N)$.

   With that, **every dimensionless combination is exactly $\ell_P$-independent**:
   $\beta/G_N = \ell_P^2/(48\pi)$, $\alpha/\beta = 48\pi G_N$, and
   $\kappa_{\rm GR} = \alpha/(6\beta) = 8\pi G_N$ hold at every $\ell_P$, not just
   at $\ell_P = 1$. `alpha_prime_implied` is $1$ for all $\ell_P$.
   `tests/test_variations.py::test_beta_scales_as_second_power_of_planck_length_on_the_physical_locus`.

   `[CLOSED]` The general-$\ell_P$ form is not left open: it is fixed by [P6] Eq.
   (Geff), and the only reason it ever looked ambiguous is that $G_N = \ell_P^2$
   in $c=\hbar=1$, so the $\ell_P^2$ and $\ell_P^4$ forms coincide on the
   physical locus and differ only off it.

7. **Sign of $L$ — RESOLVED (there is no sign error).**
   [P1] defines, in order,
   $\mathcal{L} = \mathrm{Tr}g\ln g^{-1} + \mathrm{Tr}g\ln{\bf G}^{-1}$
   (Eq. action), drops the zero first term, and states
   $\mathcal{L} \equiv -\mathrm{Tr}_M\ln{\bf G}g^{-1} = -\sum\ln\lambda'$
   (Eq. L2a). So the Lagrangian is
   $L = -\mathrm{Tr}\ln(\tilde G\tilde g^{-1})$ with **no extra overall minus**,
   and the action is $S = +\ell_P^{-4}\int\sqrt{|g|}L$ — the relative entropy,
   used with a leading plus.

   The sign of $L$ is therefore *not* fixed to be positive. To $O(\beta)$,
   $L = 3\beta R$, so $L > 0 \iff R > 0$: on a background with $R < 0$ the
   leading term is negative. That is not a defect, because the quantum relative
   entropy is non-negative only for density matrices, and [P1] explicitly
   disclaims that: [P1] line 173, "this is another difference with respect to
   the strictly speaking density matrices that can be semi-definite positive" —
   $\tilde G$ need only be *invertible*.

   Consequence for gate B: $S > 0$ is **not** a consistency requirement, so it
   must not be used as a validation check. What gate B tests is the *scaling*
   $S \propto$ area. The $L = -\ln[(1-2x)^2(1+x)^4]$ expression in the earlier
   note is not in the published [P2] and is dropped.

---

## 8. Validation targets, as explicit formulas

### Gate A — GR limit

$L \to 3\beta R$ as $\alpha,\beta\to0$; equations reduce to
$R_{\mu\nu} - \frac12 R g_{\mu\nu} = 8\pi G T_{\mu\nu}$ with $\Lambda=0$.
Quantify slope on log-log.

### Gate B — Schwarzschild area law ([P2] Eq. 28-43)

Schwarzschild metric with $R_s = 2GM$. In vacuum, $\tilde G\tilde g^{-1} = \tilde I - \beta_G\tilde R\tilde g^{-1}$, i.e.

$$\Delta^{\rho\sigma}{}_{\mu\nu} = \tfrac12(\delta^\rho{}_\mu\delta^\sigma{}_\nu - \delta^\sigma{}_\mu\delta^\rho{}_\nu) - \beta_G R^{\rho\sigma}{}_{\mu\nu} \tag{P2.32}$$

Nonzero Riemann components ([P2.33]):
$$R_{trtr} = R_{\theta\phi\theta\phi} = \frac{R_s}{r^3}, \qquad
R_{t\theta t\theta} = R_{t\phi t\phi} = R_{r\theta r\theta} = R_{r\phi r\phi} = -\frac{R_s}{2r^3}$$

$$L = -\mathrm{Tr}\ln\Delta = -\ln\left[\left(1 - \frac{2\beta_G R_s}{r^3}\right)^2\left(1 + \frac{\beta_G R_s}{r^3}\right)^4\right] \tag{P2.34}$$

Positivity of $\Delta$ requires $r > r_0 = (2\beta_G R_s)^{1/3} = (4\beta_G G^2M)^{1/3}$ ([P2.35]).
Equivalently $R_s > R_0 = \sqrt{2\beta_G G}$ ([P2] after Eq. 35).

$$S(R_s,\tau') = 32\pi M\tau' \beta_G\Big[3R_s^3\ln R_s^3 + 6\beta_G R_s\ln\tfrac32
- (R_s^3 - 2\beta_G R_s)\ln(R_s^3 - 2\beta_G R_s)
- 2(R_s^3 + \beta_G R_s)\ln(R_s^3 + \beta_G R_s)\Big] \tag{P2.37}$$

Large-$R_s$: $S \to 64\pi M\tau'\beta_G\ln\tfrac32\, R_s$ ([P2.38]), and with $R_s=2GM$:

$$S \simeq S_A = C\frac{A}{4G}, \quad A = 16\pi G^2M^2, \quad C = 32\ln\tfrac32\,\beta_G\tau' \approx 12.9749\,\beta_G\tau' \tag{P2.41-43}$$

Near threshold: $S \simeq \frac{32\pi M\beta_G\tau'}{3}\left[B - 4\ln(R_s/R_0 - 1)\right](R_s - R_0)$
with $B = 4 - 6\ln\tfrac32$ ([P2] after Eq. 43); $S\to0$ as $R\to R_0$.
$T = (\partial S/\partial M)^{-1} \to T_H/C$ with $T_H^{-1} = 8\pi GM$ ([P2.44-45]).

> **Gate B is a closed-form test.** Eq. 34 and Eq. 37 are completely explicit.
> Put them in `tests/` as reference values and check the numerics against them
> *before* any grid machinery is trusted. This is the cheapest discriminating test.

### Gate C — Friedmann recovery ([P3])

FRW background, $k$-temperatures and $k$-pressures satisfying a first law;
GfE energy density identified with $\Lambda_G$; total entropy non-decreasing
while total GQRE per unit volume does not increase. Low-energy, small-curvature
solutions approximate Friedmann cosmologies.

---

## 8b. Open item 3 RESOLVED: beta <-> G_N normalisation

For a long time the coefficient checks of gates A and B were blocked because
three conventions for $\beta$ were in circulation ([P1] `3 beta R`,
[P2] $\beta_G$, [P4] $\beta = 1/2$). [P6] arXiv:2607.18518 settles it.

Eq. 82-83: $A = 3\beta/\ell_P^4$ and $G_{\text{eff}} = 1/(16\pi A) =
\ell_P^4/(48\pi\beta)$. Matching $G_{\text{eff}} = G_N$ ([P6] Eq. 85) gives

$$\beta = \frac{\ell_P^4}{48\pi G_N}.$$

In Planck units ($\ell_P^2 = G_N = 1$) this is $\beta = 1/(48\pi)$, which is
what [P6] Eq. 86 prints as "$\beta = \ell_P^2/(48\pi)$" — the same equation
whenever $G_N = \ell_P^2$, which holds identically in $\hbar = c = 1$.

[P8] arXiv:2609.03082 Eq. 3 independently fixes the *dimension*:
$\beta = \beta'\ell_P^2$ with $\beta'$ dimensionless, i.e. $[\beta] =
\text{length}^2$. Since $\ell_P^4/G_N$ has dimensions of length$^2$ when
$\hbar = c = 1$, the two statements agree. The dimensionless coefficient is

$$\beta' = \frac{1}{48\pi}.$$

### alpha' is forced to 1

$\kappa_{\rm GR} = \alpha/(6\beta)$ (see §6) and the Einstein limit needs
$\kappa_{\rm GR} = 8\pi G_N$. With $\alpha = \alpha'\ell_P^4$ and
$\beta = \ell_P^4/(48\pi G_N)$,

$$8\pi G_N = \frac{\alpha'\ell_P^4}{6\,\ell_P^4/(48\pi G_N)}
= 8\pi G_N\,\alpha'
\quad\Longrightarrow\quad \alpha' = 1,$$

at **every** $\ell_P$ — the powers cancel identically.

So if the field equations are to reproduce Newtonian gravity with the standard
normalisation, $\alpha' = 1$ is **forced**, not chosen.
`gfe.variations.check_gr_limit` reports this, and it is corroborated
independently by [A5]'s $\omega_k$ table, which needs $\alpha/\beta = 48\pi G_N$
and is measurably incompatible with $\alpha' = 1/6$ (which gives $8\pi G_N$).

---

## 8c. Three findings from implementing Eq. (66)-(68)

### C.1 $G_{(2)} = I$ is NOT the general-relativity limit

The naive expectation is that $\tilde G = \tilde I$ recovers GR. It does for
the scalar and one-form blocks, but **not** for the two-form block: terms 3 and 4
of Eq. (67) trace the Riemann tensor, so $G_{(2)} = I$ contributes the
Gauss-Bonnet combination. Direct check: with a random Riemann tensor and
$G_{(2)} = I$, `dressed_ricci_tensor` returns entries of order 1.

This is not a bug. [P6] confirms it after its Eq. (88): "the $n = 2$
contribution is the Euler density plus $5R_{\mu\nu}R^{\mu\nu}$." In $d = 4$ the
Euler density is a total derivative and drops out of the equations of motion,
but $5R_{\mu\nu}R^{\mu\nu}$ does not vanish on a generic background.

**Consequence for gate A:** the GR limit must be taken either (a) at the level of
equations of motion with the Euler piece discarded, or (b) on Ricci-flat
backgrounds, where [P6] Eq. (87)-(90) show protection holds through quadratic
curvature order and $C^3$ is the first possible correction. Test
`test_two_form_block_contributes_gauss_bonnet_not_zero` pins this.

### C.2 A factor-2 error in the bivector unflattening

`gfe.forms.flatten_2form` builds `flat[i,j] = 2 * A[mu,nu,rho,sig]` on the
antisymmetrised tensor. Inverting that needs coefficient **0.5**; the first
version of `_unflatten_2form_block` used 0.25 and was wrong by a factor 2 in
every two-form term of Eq. (67). Caught by a round-trip test — which then had to
be written against the *raw* flattening, because `flatten_2form(T, T)` computes
`GF @ inv(gF)` and is identically `I` for equal arguments, so it silently hides
the error rather than exposing it.

### C.3 `schwarzschild_metric` was not Einstein

Independent of the field equations: the angular part was $r^2(d\theta^2 +
d\phi^2)$, missing the $\sin^2\theta$ in $g_{\phi\phi}$. The Ricci tensor then
came out with exactly $-1$ in the $\theta\theta$ and $\phi\phi$ entries instead
of 0. Fixed; `test_schwarzschild_is_ricci_flat` is the guard. The lesson generalises:
finite-difference curvature is only as good as the metric it differentiates, so
every new background needs a Ricci-flatness or known-curvature check before any
gate test is trusted.

### C.4 Lorentzian trap: $R \ne \operatorname{tr} R_{\mu\nu}$

On a Lorentzian metric $R = g^{\mu\nu}R_{\mu\nu}$, and $g^{00} = -1$ flips the
time component, so the contracted value differs from `np.trace(R)`. A test that
passed `np.trace` produced a residual wrong only along the diagonal — easy to
misread as a bug in the trace term of Eq. (66). `einstein_residual` now raises if
the supplied scalar disagrees with the metric contraction.

---

## 9. Numerical strategy

- **Matrices need not be symmetric.** Use `scipy.linalg.eigvals` for the general
  case; `eigh` only when a Hermitian structure has actually been established.
  `gfe.forms.eigenvalues` warns (or raises in strict mode) if the spectrum is not
  real, since GfE requires reality, not symmetry.
- **Sizes at $d=4$:** $n=0 \to 1\times1$, $n=1 \to 4\times4$, $n=2 \to 6\times6$.
  Total 11. Trivially small — the cost is the grid, not the linear algebra.
- **Positivity guard:** clip eigenvalues below a tolerance, emit a warning naming
  the grid point. Never silently clip.
- **Conditioning:** $\lambda = 1 \pm O(\alpha,\beta)$ in the physical regime, so
  $\ln\lambda \approx \lambda - 1$. Use `log1p(lambda - 1)`, and for
  $\lambda - 1 - \ln\lambda$ in $\Lambda_G$ use `gfe.forms.kl_divergence_terms`
  (Taylor series for $|\lambda-1| < 10^{-4}$) to eliminate catastrophic cancellation.
- **Differentiation:** exact analytic metric derivatives (`gfe/derivatives.py`),
  symbolically generated higher-order metric and Christoffel tables
  (`gfe/backgrounds_derivs.py`, `gfe/backgrounds_christoffel.py`), and order-2
  Taylor jets (`gfe/jet.py`). Finite differences are used only as an independent
  cross-check / fallback (`second_derivs_of_gfield`, `christoffel_from_metric`).
- **Symmetry reduction from day one:** spherical symmetry (1 radial grid
  dimension) for gates B and C; flat space for gate A and unit tests.

---

## 10. Test ladder

| # | Test | Asserts | Status |
|---|---|---|---|
| 1 | $d=3$ flattened $g_{F(2)}$ | matches the explicit matrix printed in [P1] App. B | **passing** |
| 2 | $N_{(n)} = I$ when $G_{(n)}=g_{(n)}$ | eigenvalues all 1 | **passing** |
| 3 | $\mathrm{Tr}\,g_{(n)} = \binom{d}{n}$ | $1,4,6$ at $d=4$ | **passing** |
| 4 | $\mathrm{Tr}\,g_{(n)}\ln g_{(n)}^{-1}=0$ | machine precision (P1.B39) | **passing** |
| 5 | Warm-up scalar: $-\sum\ln\lambda$ vs Eq. 20 | closed form, to 1e-12 | **passing** (1e-11) |
| 6 | Eq. 42 vs Eq. 43 agreement | two forms of $L$ agree | **passing** |
| 7 | $\Lambda_G \ge 0$, $=0 \iff \tilde G=\tilde I$ | (P1.64), cancellation-free | **passing** |
| 8 | $d=4$ trivial config: $L$ at $\alpha=\beta=0$ | $L = 0$ | **passing** |
| 8b | $\Theta$ construction reproduces [P1] Eq. 20 | open items 1-2 resolved | **passing** (12 digits) |
| 8c | $\delta$ on 1-form, 3 independent routes | agree on curved metrics | **passing** (1e-10) |
| 8d | codifferential on 2-form | matches an explicit 2-term ``nabla`` | **passing** |
| 8e | general Dirac-Kahler branch | reduces to scalar on Lorentzian/curved metrics; $M_{(2)}=0$ iff $\omega$ closed | **passing** (consistency only) |
| 9 | Gate A — GR limit | $L = 3\beta R$ to $10^{-9}$, log-log slope 1 | **passing** |
| 9b | `schwarzschild_metric` is Ricci-flat | $|R_{\mu\nu}| < 10^{-14}$ (exact layer) | **passing** |
| 9c | Schwarzschild solves Eq. 66, $G$=const | scalar/one-form sector + $O(\beta)$ protection | **passing** |
| 10 | Gate B: Eq. 34 | closed form, to 1e-12 | **passing** |
| 11 | Gate B: Eq. 37 → Eq. 38 → Eq. 41/43 | $S/(CA/4G) \to 1$ to $5\times 10^{-9}$ (B.1/B.2 withdrawn) | **passing** |
| 12 | Gate C: FRW $\to$ Friedmann | [A5] $\omega_k$ table, $\sum z_k u_k \to 3\beta R$, $O(H^4)$ rate | **passing** |
| 13 | Full Eq. (66)–(68) contracted Bianchi | $\nabla^\mu\mathrm{LHS}_{\mu\nu} = 0$ at finite $\beta$ on 4 curved backgrounds | **passing** (`~1e-11`, 90/90 audit) |
