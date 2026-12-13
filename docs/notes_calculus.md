# Working notes: the codifferential

Kept because two of these cost real debugging time.

## The sign is not free

`D = delta + d`, and [P7] Eq. 20 states `delta J = -nabla_mu J^mu`. For a p-form,

    (delta Z)_{mu_1 ... mu_{p-1}} = -nabla^rho Z_{rho mu_1 ... mu_{p-1}}

On Riemannian manifolds the outer sign is often absorbed into the Hodge star, and
on Lorentzian manifolds it flips again. So: never trust a stored sign. Run
`gfe.calculus.check_adjoint_identity` on the metric you actually use.

## The false-positive trap

The first version of the cross-check generated `J` and `dJ` as independent random
arrays. The three routes then disagreed by O(1) and it looked like a bug in
`covariant_derivative_1form`.

It was not. `dJ` must be a genuine partial-derivative array from a field `J(x)`,
otherwise `d_mu d_nu != d_nu d_mu` and the routes cannot agree — for reasons that
have nothing to do with the codifferential.

**Lesson:** when cross-checking a differential operator, the test data must
satisfy the same integrability constraints as real fields. Generate the
derivatives, do not invent them.

## The dtype trap

`covariant_derivative_1form` originally allocated `dtype=J.dtype`. With a real
`J` and a complex `dJ` (which happens constantly — `grad phi` is complex) NumPy
silently truncates the imaginary part, and because `pyproject.toml` promotes
`RuntimeWarning` to an error this surfaced as a test failure rather than as
quietly wrong physics. Now `covariant_derivative_1form`, `covariant_derivative_2form`,
and `codifferential_2form` all use `np.result_type(...)` across inputs.

## Three routes, one of which is independent

| Route | What it does | Shares algebra with the impl? |
|---|---|---|
| A | contract `g^{mu nu}` with `nabla_mu J_nu` | yes |
| B | raise the index, then covariant divergence | partly |
| C | `-(1/sqrt\|g\|) d_mu(sqrt\|g\| J^mu)` | **no** |

Route C is the one with teeth. A and B can both be wrong in the same way; C
cannot share that mistake. All three agree to 1e-10 on Schwarzschild and FRW.

## Numerical notes

- `christoffel_from_metric` uses central differences with `h = 1e-5` in
  *coordinate* units. Too small and differencing noise dominates; too large and
  higher-derivative terms contaminate. For exact work, use `gfe/derivatives.py`
  and `gfe/jet.py` (which supply exact analytic derivatives and generated
  Christoffel tables); `christoffel_from_metric` remains as a metric-callable
  fallback/cross-check.
- `dirac_operator_action` and `matter_blocks` compute `delta omega = -g^{mu nu} nabla_mu omega_nu`
  directly via `covariant_derivative_1form` rather than forming `d_mu omega^nu`,
  avoiding the trap of passing `nabla_mu omega^nu` into `codifferential_1form`
  (which would double-count `Gamma^mu_{mu lam} omega^lam`).
- Near the Schwarzschild horizon (`f -> 0`) the connection blows up. Do not test
  at `r = 1.0` with `Rs = 1`; the current tests use `r = 3..5`.
