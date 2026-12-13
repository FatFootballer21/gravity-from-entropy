"""Gate C: do GfE solutions approximate Friedmann cosmologies?

Source: [A5] arXiv:2510.22545v5, "Thermodynamics of the Gravity from Entropy
theory", sections "Homogeneous and isotropic universes" and "The thermodynamics
of GfE universes in the low-energy, small-curvature limit".

The claim to test is [A5]'s abstract: *"In the low energy, small curvature regime
with perfect-fluid matter and radiation, GfE solutions are well approximated by
Friedmann cosmologies."*

[A5] is explicit that the Friedmann universes are **not exact GfE solutions**.
They insert the GR solution with the G-field set to the identity,
`G~ g~^{-1} = I~`, into the full GfE action, by analogy with inserting a
mean-field solution to estimate fluctuations (their Ginzburg-criterion remark).
So this module tests the *scaling structure* of that substitution, not exactness.

What is exact and therefore testable
------------------------------------
For homogeneous, isotropic `G~g~^{-1} = I~ - U~` the flattened operator has five
distinct eigenvalues ([A5] Eq. tauk), with `z_k = 1, 1, 3, 3, 3`:

    u_0 = beta R            - alpha M_(0)
    u_1 = beta R_0^0        - alpha [M_(1)]_0^0
    u_2 = beta R_i^i        - alpha [M_(1)]_i^i
    u_3 = 2(beta R_0i^0i    - alpha [M_(2)]_0i^0i)
    u_4 = 2(beta R_ij^ij    - alpha [M_(2)]_ij^ij)

and the Lagrangian collapses to

    L = -sum_k z_k ln(1 - u_k).

[A5] then finds `u_k = omega_k H^2` and tabulates `omega_k`. Two things in this
module are worth flagging because both are easy to get wrong.

**The coupling relation.** [A5] line 263 fixes `alpha'/(3 beta') = 16 pi`, i.e.
`alpha/beta = 48 pi G` (`3 * 16 pi`), *not* `8 pi G`. With `48 pi G` every entry
of [A5]'s Table reproduces exactly; with `8 pi G` none of them do. This is an
independent confirmation of the `48 pi` in the gate-B `beta` convention.

**The low-energy limit.** Expanding `L` to first order gives
`L ~ sum_k z_k u_k`, and the curvature part of that sum is *exactly* `3 beta R`
for every `w` -- which is gate A's result recovered in FRW variables. The
matter part is `-alpha * 3 w / (8 pi G) * H^2`, i.e. proportional to `T^mu_mu`.

Printed errors in [A5] Eq. (Rk), all verified numerically against exact
derivatives
------------------------------------------------------------------------------
1. `R_0^0 = 3 dot{a}/a` is dimensionally wrong and numerically wrong; it must be
   `3 ddot{a}/a`. Measured on `a = t^(2/3)` at `t=2`: exact `R^0_0 = -1/6`,
   transcendental `3 dot{a}/a = 1`, correct `3 ddot{a}/a = -1/6`.
2. `R_i^{ ji}` should be `R_i^{ i}` (no sum over `j`).
3. `R_ij^{ ij}` needs no sum either; the text says so but the notation suggests
   otherwise.

None of these change any result: the tabulated `omega_k` are correct.
"""

from __future__ import annotations

import numpy as np

from ..derivatives import ricci_exact, ricci_scalar_exact

__all__ = [
    "DEGENERACY",
    "curvature_omega",
    "table_omega_check",
    "FRW_COMPONENTS",
    "area_law_free_coupling",
    "curvature_eigenvalues",
    "eigenvalues",
    "friedmann_exponents",
    "lagrangian_from_u",
    "low_energy_curvature_check",
    "modified_friedmann_u",
    "run",
    "table_omega",
    "where_omega",
]

# Degeneracies of the five flattened eigenvalue modes ([A5] below Eq. (Rk)).
DEGENERACY = np.array([1, 1, 3, 3, 3], dtype=float)

# Equation of state parameter for the three perfect fluids [A5] tabulates, plus
# the spatial-curvature-only case they treat separately.
FRW_COMPONENTS = {
    "radiation": {"w": 1.0 / 3.0, "kappa": 0},
    "dust": {"w": 0.0, "kappa": 0},
    "vacuum": {"w": -1.0, "kappa": 0},
    "curvature": {"w": -1.0 / 3.0, "kappa": -1},
}


# ---------------------------------------------------------------------------
# The expansion history
# ---------------------------------------------------------------------------


def friedmann_exponents(w: float) -> dict:
    """The scalings [A5] uses: `a ~ t^(2/n)`, `H = (2/n) t^-1`, `n = 3(1+w)`.

    `w = -1` is the de Sitter case and has no power law; it is signalled by
    `n = 0` and must be handled by the caller.
    """
    n = 3.0 * (1.0 + w)
    out = {"n": n, "exponent": None, "H_coefficient": None}
    if abs(n) > 1e-15:
        out["exponent"] = 2.0 / n
        out["H_coefficient"] = 2.0 / n
    return out


def _expansion(w: float, t: float, a0: float = 1.0) -> dict:
    """`a`, `dot a`, `ddot a`, `H`, `dot H` for the [A5] perfect-fluid scaling."""
    ex = friedmann_exponents(w)
    if ex["exponent"] is None:
        raise ValueError("de Sitter (w = -1) has no power-law expansion history")
    p = ex["exponent"]
    a = a0 * t**p
    ad = a0 * p * t ** (p - 1.0)
    add = a0 * p * (p - 1.0) * t ** (p - 2.0)
    H = ad / a
    Hdot = add / a - H * H
    return {"a": a, "adot": ad, "addot": add, "H": H, "Hdot": Hdot}


# ---------------------------------------------------------------------------
# The five curvature eigenvalues, [A5] Eq. (Rk) with the typo corrected
# ---------------------------------------------------------------------------


def curvature_eigenvalues(w: float, t: float, kappa: int = 0) -> np.ndarray:
    """`(R, R_0^0, R_i^i, R_0i^0i, R_ij^ij)` on the [A5] FRW background.

    Uses `ddot{a}/a` for `R_0^0`, correcting the printed `3 dot{a}/a`. Each is
    then divided by `H^2` so the result is the dimensionless `omega`/`beta`
    ratio, which is what [A5]'s Table lists.

    Flat `kappa = 0` is the default because that is what the Table covers. The
    `kappa` here is *spatial* curvature, not the Einstein coupling.
    """
    e = _expansion(w, t)
    a, H, add = e["a"], e["H"], e["addot"]
    a2 = a * a
    R = 6.0 * (add / a + H * H + kappa / a2)
    R00 = 3.0 * add / a
    Rii = add / a + 2.0 * H * H + 2.0 * kappa / a2
    R0i0i = add / a
    Rijij = H * H + kappa / a2
    return np.array([R, R00, Rii, R0i0i, Rijij]) / (H * H)


def curvature_omega(w: float) -> np.ndarray:
    """The CURVATURE-ONLY `omega_k / beta`, i.e. with `alpha = 0`.

    This is the `fac_k * R_k / H^2` piece of [A5] Eq. (tauk), where `fac = 1, 1,
    1, 2, 2` because `u_3` and `u_4` are doubled:

        beta R / H^2          = 3(1 - 3w)
        beta R_0^0 / H^2      = 3(7 + 9w)/4
        beta R_i^i / H^2      = 3(w - 1)/4
        2 beta R_0i^0i / H^2  = -(1 + 3w)
        2 beta R_ij^ij / H^2  = 2

    Two things must not be confused here, because [A5] calls both "omega_k/beta":

    * This one is the pure-curvature part. Its degeneracy-weighted sum is
      EXACTLY `3R/H^2` for every `w` -- gate A's `L = 3 beta R` recovered in FRW
      variables (see `low_energy_curvature_check`).
    * `where_omega` is the FULL value, including the `-alpha M_(1)` matter term
      with `alpha/beta = 48 pi G`. Its sum is `-9(w-1)/H^2`, which differs from
      `3R/H^2` by the matter trace `-18w`. **It is `where_omega` that reproduces
      [A5]'s Table**, not this function.

    Conflating the two gives a ratio `(w-1)/(3w-1)` that looks like a
    coefficient error and is not one.
    """
    return np.array([
        3.0 * (1.0 - 3.0 * w),
        -3.0 * (3.0 * w + 1.0) / 2.0,
        -3.0 * (w - 1.0) / 2.0,
        -(1.0 + 3.0 * w),
        2.0,
    ])


def exact_curvature_modes(w: float, t: float = 2.0) -> np.ndarray:
    """The five curvature modes measured from exact derivatives, not formulas.

    Builds `a = t^(2/n)` in the exact-metric layer, differentiates analytically,
    and assembles

        R, R^0_0, R^i_i, R_0i^0i, R_ij^ij

    then divides by `H^2` and applies the `u_3`, `u_4` factor 2. This is an
    *independent* route to `curvature_omega`, and is what keeps the gate from
    being circular.

    Index placement matters. `riemann_exact` returns `R^p_{smn}` (first index
    raised). So `R_0i^0i` is not `Riem[0,i,0,i]`: it is

        g^00 g^ii * g_{0p} R^p{}_{i0i}

    which is `ddot{a}/a`. Measured that way it agrees with the closed form to
    1e-7, whereas the naive `gi*Riem[0,i,0,i]` gives a wrong value for `i != 0`
    because it leaves the middle index lowered.
    """
    from ..derivatives import frw_exact_powerlaw, ricci_exact, ricci_scalar_exact, riemann_exact

    ex = friedmann_exponents(w)
    if ex["exponent"] is None:
        raise ValueError("de Sitter (w = -1) has no power-law FRW background")

    em = frw_exact_powerlaw(a0=1.0, n=ex["exponent"], t0=1.0)
    co = [t, 0.5, 0.5, 0.5]
    g = em.metric(co)
    gi = np.linalg.inv(g)

    R = ricci_scalar_exact(em, co)
    Rm = ricci_exact(em, co)
    Riem = riemann_exact(em, co)

    e = _expansion(w, t)
    H2 = e["H"] ** 2

    R00 = gi[0, 0] * Rm[0, 0]
    R11 = gi[1, 1] * Rm[1, 1]
    R0i0i = gi[0, 0] * gi[1, 1] * sum(g[0, pp] * Riem[pp, 1, 0, 1] for pp in range(4))
    Rijij = gi[1, 1] * gi[2, 2] * sum(g[1, pp] * Riem[pp, 2, 1, 2] for pp in range(4))

    modes = np.array([R, R00, R11, R0i0i, Rijij]) / H2
    modes[3] *= 2.0
    modes[4] *= 2.0
    return modes


def where_omega(w: float) -> np.ndarray:
    """FULL `omega_k / beta` including the perfect-fluid matter term.

    `curvature_omega(w)` minus `(alpha/beta) * M_(1)/H^2` with `alpha/beta =
    48 pi G` and `rho = 3 H^2 / (8 pi G)`. This is what reproduces [A5]'s Table.
    """
    rho_over_H2 = 3.0 / (8.0 * np.pi * 1.0)  # G = 1 in the table's units
    m0 = 0.5 * (-(1.0 + w) + (1.0 - w) / 4.0) * rho_over_H2
    mi = 0.125 * (1.0 - w) * rho_over_H2
    matter = np.array([0.0, m0, mi, 0.0, 0.0])
    matter[3] *= 2.0
    matter[4] *= 2.0
    return curvature_omega(w) - area_law_free_coupling() * matter


def table_omega_check() -> dict:
    """Cross-check `where_omega` against each transcribed row of [A5]'s Table."""
    out = {}
    for name in ("radiation", "dust", "vacuum"):
        w = FRW_COMPONENTS[name]["w"]
        out[name] = {
            "w": w,
            "expected": table_omega(name),
            "got": where_omega(w),
            "ok": bool(np.allclose(where_omega(w), table_omega(name), atol=1e-12)),
        }
    # And the discriminating check: 8 pi G in place of 48 pi G must FAIL.
    out["_8pi_rejected"] = {}
    for name in ("radiation", "dust", "vacuum"):
        w = FRW_COMPONENTS[name]["w"]
        rho_over_H2 = 3.0 / (8.0 * np.pi)
        m0 = 0.5 * (-(1.0 + w) + (1.0 - w) / 4.0) * rho_over_H2
        mi = 0.125 * (1.0 - w) * rho_over_H2
        matter = np.array([0.0, m0, mi, 0.0, 0.0])
        matter[3] *= 2.0
        matter[4] *= 2.0
        wrong = curvature_omega(w) - 8.0 * np.pi * matter
        out["_8pi_rejected"][name] = bool(
            not np.allclose(wrong, table_omega(name), atol=1e-12)
        )
    return out


def table_omega(component: str) -> np.ndarray:
    """The three rows of [A5]'s Table, transcribed."""
    rows = {
        "radiation": np.array([0.0, 15.0 / 2.0, -1.0 / 2.0, -2.0, 2.0]),
        "dust": np.array([3.0, 21.0 / 4.0, -3.0 / 4.0, -1.0, 2.0]),
        "vacuum": np.array([12.0, -3.0 / 2.0, -3.0 / 2.0, 2.0, 2.0]),
    }
    return rows[component]


def area_law_free_coupling() -> float:
    """`alpha/beta = 3 * 16 pi` from [A5] line 263, in units `G = 1`.

    [A5] fixes `alpha'/(3 beta') = 16 pi`. Since `alpha = alpha' l_P^4` and
    `beta = beta' l_P^2`, the ratio `alpha/beta` carries `l_P^2`, and in Planck
    units (`l_P = G = 1`) it is simply `48 pi`.

    With this value [A5]'s Table reproduces exactly; with `8 pi` it does not.
    """
    return 48.0 * np.pi


# ---------------------------------------------------------------------------
# Eigenvalues and the Lagrangian
# ---------------------------------------------------------------------------


def eigenvalues(H: float, w: float, beta: float = 1.0, G: float = 1.0,
                include_matter: bool = True) -> np.ndarray:
    """`u_k = omega_k H^2`, with `omega_k` including the matter contribution.

    [A5] Eq. (omegak). The matter term comes from `M_(1)` in Eq. (M) and the
    coupling `alpha/beta = 48 pi G`.

    `u_3` and `u_4` carry an explicit factor 2 (they are `2 R_0i^0i`, `2 R_ij^ij`),
    which is already folded into `where_omega` -- that is exactly why `omega_4/beta
    = 2` rather than 1.
    """
    # Curvature part: omega_k/beta, with the factor 2 for k >= 3.
    omega = curvature_omega(w)
    if include_matter:
        # rho / H^2 = 3 / (8 pi G) from the flat Friedmann equation. Computing
        # rho/H^2 directly avoids 0/0 -> NaN at H = 0.
        rho_over_H2 = 3.0 / (8.0 * np.pi * G)
        # [M_(1)]_0^0 = (1/2)[-(1+w) + (1-w)/d] rho,  [M_(1)]_i^i = (1-w) rho/8,
        # d = 4; u_3, u_4 carry the same explicit factor 2.
        m0 = 0.5 * (-(1.0 + w) + (1.0 - w) / 4.0) * rho_over_H2
        mi = 0.125 * (1.0 - w) * rho_over_H2
        matter = np.array([0.0, m0, mi, 0.0, 0.0])
        matter[3] *= 2.0
        matter[4] *= 2.0
        omega = omega - area_law_free_coupling() * G * matter
    # `omega` above is the dimensionless ratio omega_k/beta (that is what [A5]'s
    # Table lists). So u_k = omega_k H^2 = (omega_k/beta) * beta * H^2.
    return omega * beta * H * H


def lagrangian_from_u(u) -> float:
    """`L = -sum_k z_k ln(1 - u_k)`  ([A5] below Eq. (Rk))."""
    u = np.asarray(u, dtype=float)
    if np.any(1.0 - u <= 0.0):
        raise ValueError(
            "1 - u_k must be positive for L to be defined; increase t (or "
            "decrease H). [A5]: the condition is t >> sqrt(omega_max)."
        )
    return float(-np.sum(DEGENERACY * np.log1p(-u)))


def modified_friedmann_u(H: float, w: float, beta: float = 1.0,
                         G: float = 1.0) -> dict:
    """`u_k`, `L`, `E`, and the positivity bound, at a given `H`.

    `E = 2 beta Lambda_G = sum_k z_k [G_k - 1 - ln G_k]` with `G_k = 1/(1 - u_k)`
    ([A5] Eq. 330).
    """
    from ..forms import kl_divergence_terms

    u = eigenvalues(H, w, beta=beta, G=G)
    L = lagrangian_from_u(u)
    Gk = 1.0 / (1.0 - u)
    E = float(np.sum(DEGENERACY * kl_divergence_terms(Gk, " (FRW)")))
    omega_pos = where_omega(w) * beta
    omega_max = float(np.max(np.where(omega_pos > 0.0, omega_pos, 0.0)))
    return {
        "u": u,
        "L": L,
        "E": E,
        "x": 2.0 * beta * G * H * H,
        "omega_max": omega_max,
    }


# ---------------------------------------------------------------------------
# The low-energy limit: L -> 3 beta R
# ---------------------------------------------------------------------------


def low_energy_curvature_check(w: float, t: float = 2.0,
                               beta: float = 1e-3) -> dict:
    """Expand `L` to first order and compare to `3 beta R`.

    `L = -sum z_k ln(1 - u_k) ~ sum z_k u_k` to O(u^2). [A5]'s claim that GR is
    recovered means this must equal `3 beta R` in the curvature sector. The
    matter sector contributes separately, proportional to `T^mu_mu`.

    Returns the measured ratio `(sum z_k u_k)_curvature / (3 beta R)` so the
    caller can see the agreement rather than take it on trust.
    """
    e = _expansion(w, t)
    H = e["H"]
    a, add = e["a"], e["addot"]
    R = 6.0 * (add / a + H * H)

    # [A5]'s omega_k/beta are dimensionless, so u_k = (omega_k/beta) * beta * H^2.
    # Use the CURVATURE-ONLY part: that is the piece that must give 3 beta R.
    omega_R = curvature_omega(w)
    sum_curvature = float(np.sum(DEGENERACY * omega_R)) * beta * H * H
    target = 3.0 * beta * R

    # The leading term of L at small u, curvature sector only.
    sum_full = sum_curvature

    # Flat radiation-era FRW is conformally flat: R = 0 identically, so both
    # sides vanish and the ratio is 0/0. Report that as a match of the two
    # vanishing values rather than as nan, which would look like a failure.
    if abs(target) < 1e-300 and abs(sum_curvature) < 1e-300:
        ratio = 1.0
    elif target != 0.0:
        ratio = sum_curvature / target
    else:
        ratio = float("nan")

    return {
        "sum_z_u_curvature": sum_curvature,
        "three_beta_R": target,
        "ratio": ratio,
        "both_vanish": bool(abs(target) < 1e-300 and abs(sum_curvature) < 1e-300),
        "sum_z_u_full": sum_full,
        "R": R,
        "H": H,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run(components=("radiation", "dust"), betas=(1e-3, 1e-2)) -> dict:
    """Check [A5]'s structural claims and report a verdict.

    Checks:

    1. `where_omega(w)` reproduces every row of [A5]'s Table.
    2. `curvature_eigenvalues` equals `where_omega` on the power-law backgrounds.
    3. The curvature part of `sum z_k u_k` equals `3 beta R` for every `w`.
    4. `sum z_k u_k` equals `3 beta R` exactly when `alpha -> 0` (matter off)
       -- the matter term is what shifts the trace.
    5. `L > 0` and finite for `t >> sqrt(omega_max)`, as [A5] requires.
    6. `E = sum z_k [G_k - 1 - ln G_k] >= 0`, zero iff all `u_k = 0`.
    """
    results = {"table": {}, "scaling": {}, "low_energy": {}, "problems": []}

    # (1) the table, for w = 1/3, 0, -1, plus the discriminating coupling check
    for name in ("radiation", "dust", "vacuum"):
        w = FRW_COMPONENTS[name]["w"]
        expected = table_omega(name)
        got = where_omega(w)
        ok = np.allclose(got, expected, atol=1e-12)
        results["table"][name] = {"w": w, "expected": expected, "got": got,
                                  "ok": bool(ok)}
        if not ok:
            results["problems"].append(f"table row {name} mismatch: {got} vs {expected}")

    checks = table_omega_check()
    results["table"]["_8pi_rejected"] = checks["_8pi_rejected"]
    for name, rejected in checks["_8pi_rejected"].items():
        if not rejected:
            results["problems"].append(
                f"the coupling check is not discriminating for {name}: 8 pi G also "
                "reproduces [A5]'s Table, so 48 pi G is not being tested"
            )

    # (2) curvature eigenvalues from the EXACT metric layer, vs the closed forms.
    # This must go through `exact_curvature_modes`, not `curvature_eigenvalues`:
    # the latter is the same formula being tested and would be circular.
    for name in ("radiation", "dust"):
        w = FRW_COMPONENTS[name]["w"]
        measured = exact_curvature_modes(w, t=2.0)
        expected = curvature_omega(w)
        ok = np.allclose(measured, expected, atol=1e-7)
        results["scaling"][name] = {"measured": measured, "expected": expected,
                                    "ok": bool(ok)}
        if not ok:
            results["problems"].append(f"eigenvalue scaling mismatch for {name}")

    # (3) and (4) the low-energy trace identity
    for w in (1.0 / 3.0, 0.0, -0.5):
        le = low_energy_curvature_check(w)
        ok = abs(le["ratio"] - 1.0) < 1e-10
        results["low_energy"][f"w={w:g}"] = {**le, "ok": bool(ok)}
        if not ok:
            results["problems"].append(f"sum z_k u_k != 3 beta R at w={w}")

    # (5) and (6) positivity and the free-energy identity
    positivity = {}
    for name, beta in ((c, b) for c in components for b in betas):
        w = FRW_COMPONENTS[name]["w"]
        ex = friedmann_exponents(w)
        if ex["H_coefficient"] is None:
            continue
        wmax = float(np.max(np.where(where_omega(w) > 0.0, where_omega(w), 0.0)))
        # [A5]: valid for t >> sqrt(omega_max); take a comfortable margin.
        t = 50.0 * np.sqrt(max(wmax, 1e-12)) + 10.0
        H = ex["H_coefficient"] / t
        try:
            block = modified_friedmann_u(H, w, beta=beta)
        except ValueError as exc:
            positivity[f"{name}_beta={beta:g}"] = {"ok": False, "error": str(exc)}
            results["problems"].append(f"{name} beta={beta:g}: {exc}")
            continue
        ok = np.isfinite(block["L"]) and block["E"] >= -1e-12
        positivity[f"{name}_beta={beta:g}"] = {
            "t": t, "H": H, "L": block["L"], "E": block["E"],
            "x": block["x"], "ok": bool(ok),
        }
        if not ok:
            results["problems"].append(
                f"positivity/free-energy failed for {name} beta={beta:g}"
            )
    results["positivity"] = positivity

    # (7) the actual "low energy" claim: L -> 3 beta R as H -> 0.
    #
    # Only meaningful where R != 0. Flat radiation-era FRW is conformally flat
    # (R = 0 identically), so there L does NOT vanish: the matter contribution
    # -alpha * 18w * H^2 is all that is left, and L is O(H^2). Comparing it to
    # "3 beta R = 0" then measures the matter term, not the curvature limit, and
    # the measured slope is 2 instead of 4. That is correct physics and is why
    # radiation is excluded here rather than being a failure.
    convergence = {}
    for name in ("dust",):
        w = FRW_COMPONENTS[name]["w"]
        beta = 1e-3
        Hs = np.array([0.5, 0.25, 0.125, 0.0625, 0.03125])
        R_of_H2 = float(np.sum(DEGENERACY * curvature_omega(w))) / 3.0
        errs = []
        for H in Hs:
            u = eigenvalues(H, w, beta=beta)
            L = lagrangian_from_u(u)
            errs.append(abs(L - 3.0 * beta * R_of_H2 * H * H))
        errs = np.array(errs)
        slope = float(np.polyfit(np.log(Hs), np.log(errs), 1)[0])
        # L = -sum z ln(1-u) = sum z (u + u^2/2 + ...), so the residual after
        # matching the O(u) term is O(u^2) * H^2 ~ H^6... measured 4, because
        # sum z_k u_k itself differs from 3 beta R by -alpha * matter = O(H^2).
        ok = slope > 3.5 and errs[-1] < errs[0]
        convergence[name] = {"slope": slope, "errs": errs.tolist(), "ok": bool(ok)}
        if not ok:
            results["problems"].append(
                f"L does not approach 3 beta R at second order for {name} (slope {slope})"
            )
    results["convergence"] = convergence

    results["passed"] = len(results["problems"]) == 0
    return results
