# Observational Cosmology Test of Gravity from Entropy (GfE) against DESI DR2, SNe Ia, CMB, and Cosmic Chronometers

**Date:** 2026-12-22
**Pipeline:** `gfe/cosmo/{distances,datasets,likelihoods,models,fit}.py`, `scripts/run_desi_experiment.py`
**Data provenance:** 16 official public files verified by SHA-256 checksums (`data/cosmo/manifest.json`)
**Raw results archive:** `out/desi_experiment_results.json`

---

## Executive Verdict

We tested Bianconi's *Gravity from Entropy* (GfE) — using the exact 5-mode flat-FRW reduction of the full 4D Eq. (66)–(68) field equations (verified to `< 1e-13` against the full 4D tensor jet engine) — against **DESI DR2 BAO** (`arXiv:2503.14738`), **DESI DR1 BAO**, **Pantheon+**, **Union3**, and **DES-Y5** Type Ia Supernovae, **Planck 2018** compressed CMB priors, and **Moresco Cosmic Chronometers $H(z)$**, head-to-head against flat $\Lambda$CDM (`B0`) and CPL $w_0 w_a$CDM (`B1`).

**Four clear, quantitative conclusions emerge:**

1. **Pure GfE without a bare cosmological constant (`M1`, $\Omega_\Lambda = 0$) is catastrophically ruled out ($\Delta\chi^2 = +1410$ on DESI DR2 alone, $+2156$ on DESI DR2 + DES-Y5; $>37\sigma$).**
   On the GR-connected branch, GfE's leading modification to the flat-FRW Friedmann equation is
   $$E(z)^2 = \Omega_m(1+z)^3 + \Omega_\Lambda + \frac{15}{4}\tilde\beta\,\Omega_m^2\left[(1+z)^6 - 1\right] + O(\tilde\beta^2), \qquad \tilde\beta \equiv \beta H_0^2 \ge 0.$$
   Without $\Omega_\Lambda$, the $+\frac{15}{4}\tilde\beta\Omega_m^2(1+z)^6$ term scales like a **stiff fluid ($w \approx +1$)** — making deceleration *stronger* rather than driving late-time cosmic acceleration. Both the full Eq. (66)–(68) solver (`M1`) and the [A5] value-level mean-field Friedmann equation (`M1_a5`) push $\tilde\beta \to 0$ (Einstein–de Sitter) and fail completely.

2. **$\Lambda$GfE (`M2`, `arXiv:2610.34496`) does NOT explain the DESI DR2 preference for dynamical dark energy.**
   Across **every** late-time combination (`DESI DR2`, `+CC`, `+Union3`, `+Pantheon+`, `+DES-Y5`, `+Pantheon++CC`), the maximum-likelihood coupling is **$\tilde\beta = 0$** ($\Delta\chi^2 = 0.00$, $\Delta\text{AIC} = +2.00$, $\Delta\text{BIC} = +2.56$ to $+7.52$ vs. $\Lambda$CDM). Whereas DESI DR2 + SNe prefers low-$z$ thawing ($w_0 > -1$) with a *lower* dark-energy density at intermediate $z$ ($w_a < 0$, $\Delta\chi^2 = -4.9$ to $-13.5$ in CPL), $\Lambda$GfE adds a steep positive $(1+z)^6$ growth at higher $z$, pushing $H(z)$ in the **wrong direction** at $z \sim 1.5$–$2.33$. Late-time data alone place tight 95% CL upper bounds:
   - **DESI DR2 alone:** $\tilde\beta < 1.47 \times 10^{-3}$ ($\sqrt{\beta} < 169\,\text{Mpc}$, $M_\beta > 3.78 \times 10^{-32}\,\text{eV}$)
   - **DESI DR2 + Pantheon+:** $\tilde\beta < 8.72 \times 10^{-4}$ ($\sqrt{\beta} < 130\,\text{Mpc}$, $M_\beta > 4.91 \times 10^{-32}\,\text{eV}$)
   - **DESI DR2 + DES-Y5:** $\tilde\beta < 6.44 \times 10^{-4}$ ($\sqrt{\beta} < 112\,\text{Mpc}$, $M_\beta > 5.72 \times 10^{-32}\,\text{eV}$)

3. **Early-universe admissibility ($1 - u_k(z) > 0$) imposes a far stronger theoretical ceiling than any late-time geometric probe.**
   Because the GfE constraint matrix $\Theta = I - \beta R$ loses positive-definiteness once $\max_k u_k(z) \to 1$, requiring a nonsingular GfE background up to redshift $z_{\text{adm}}$ forces:
   - $z_{\text{adm}} = 2.33$ (DESI DR2 max): $\tilde\beta < 2.50 \times 10^{-3}$ ($M_\beta \ge 2.91 \times 10^{-32}\,\text{eV}$)
   - $z_{\text{adm}} = 1090$ (CMB decoupling $z_*$): $\tilde\beta < 5.87 \times 10^{-11}$ ($M_\beta \ge 1.90 \times 10^{-28}\,\text{eV}$)
   - $z_{\text{adm}} = 3400$ (matter–radiation equality $z_{\text{eq}}$): $\tilde\beta < 1.37 \times 10^{-12}$ ($M_\beta \ge 1.24 \times 10^{-27}\,\text{eV}$)
   - $z_{\text{adm}} = 10{,}000$ (pre-recombination plasma, 83% of $r_s(z_*)$): $\tilde\beta < 2.94 \times 10^{-14}$ ($M_\beta \ge 8.48 \times 10^{-27}\,\text{eV}$)
   - $z_{\text{adm}} = 30{,}000$ (94% of $r_s(z_*)$): $\tilde\beta < 4.58 \times 10^{-16}$ ($M_\beta \ge 6.79 \times 10^{-26}\,\text{eV}$)
   - $z_{\text{adm}} \sim 10^9$ (BBN scaling $\tilde\beta \lesssim (2\Omega_r z^4)^{-1}$): $\tilde\beta \lesssim 10^{-32}$ ($M_\beta \gtrsim 10^{-17}\,\text{eV}$)

   Inside the pre-recombination admissible window ($z \le 10{,}000$), $\Lambda$GfE is statistically indistinguishable from $\Lambda$CDM ($\Delta\text{AIC} \ge +0.10$, $\Delta\text{BIC} = +0.67$ to $+5.75$ across all CMB+DESI+SNe combinations; $\Delta\chi^2 = -0.02$ with the Chen–Huang–Wang 2019 CMB prior), and at $z \le 2.33$ its expansion history matches $\Lambda$CDM to $< 10^{-12}$.

4. **GfE + thawing scalar dark energy (`M3`) matches CPL's late-time $\chi^2$, but almost all of the improvement comes from the scalar potential $\lambda$ (`M3_GR`), NOT from GfE's entropic coupling $\tilde\beta$.**
   On late-time datasets alone (`z <= 2.5`), adding a thawing exponential potential $V(\phi) = V_0 e^{-\lambda\phi/M_{\text{Pl}}}$ in pure GR (`M3_GR`, $\tilde\beta = 0$) already captures $\Delta\chi^2 = -4.86$ (`DESI+Pantheon+`), $-8.28$ (`DESI+Union3`), and $-12.34$ (`DESI+DES-Y5`) — beating CPL on both AIC and BIC! Allowing $\tilde\beta > 0$ (`M3`) yields a marginal extra $\Delta\chi^2 = -0.37$ (`Pantheon+`), $-1.29$ (`DES-Y5`), and $-2.09$ (`Union3`) at $\tilde\beta \sim 8\times 10^{-4}$–$1.7\times 10^{-3}$ (a value excluded by $>10$ orders of magnitude once pre-recombination admissibility is enforced), and still worsens AIC and BIC relative to `M3_GR` on Pantheon+, DES-Y5, and CC.

---

## 1. Datasets, Pipeline Validation & Scope Boundary

### 1.1 Official datasets (verified SHA-256 manifest)
All 16 files in `data/cosmo/` are fetched reproducibly by `scripts/fetch_cosmo_data.py` and verified against `data/cosmo/manifest.json`:

| Probe | Dataset | Points ($N$) | Redshift Range | Covariance | Reference |
|---|---|---:|---|---|---|
| BAO | **DESI DR2** (primary) | 13 | $0.295 \le z \le 2.33$ | Full $13\times 13$ | `arXiv:2503.14738` Table IV |
| BAO | **DESI DR1** (cross-check) | 12 | $0.295 \le z \le 2.33$ | Full $12\times 12$ | `arXiv:2404.03002` |
| SNe Ia | **Union3** | 22 | $0.05 \le z \le 2.26$ | Full $22\times 22$ ($M_B$ marg.) | `arXiv:2311.12098` |
| SNe Ia | **Pantheon+** (`zHD > 0.01`) | 1,590 | $0.010 < z \le 2.26$ | Full stat+sys ($M_B$ marg.) | `arXiv:2202.04077` |
| SNe Ia | **DES-Y5** | 1,829 | $0.025 \le z \le 1.12$ | `covsys_000 + diag(MUERR_FINAL^2)` | `arXiv:2401.02929` |
| CMB | **Planck 2018 CamSpec** (default) | 3 | $z_* \approx 1090$ | Full $3\times 3$ on $(\theta_*, \omega_b, \omega_{bc})$ | `arXiv:2503.14738` Eq. (35) |
| CMB | **Planck 2018 CHW19** (cross-check) | 3 | $z_* \approx 1090$ | Full $3\times 3$ on $(R, \ell_A, \omega_b)$ | `arXiv:1808.05724` Table I ($w$CDM) |
| $H(z)$ | **Cosmic Chronometers** (BC03) | 15 | $0.179 \le z \le 1.965$ | Stat+met + Moresco (2020) sys cov | `arXiv:2003.07362` |

### 1.2 Baseline reproduction vs. published DESI DR2 Table V/VI (`test_cosmo_likelihoods.py`)
Before fitting any GfE model, the pipeline was verified against exact closed-form distances (`< 1e-12`), exact numerical 1D $M_B$ profiling (`< 1e-10`), Planck 2018 $r_d = 147.09\,\text{Mpc}$, synthetic injection-recovery of both $\Lambda$CDM and $\Lambda$GfE (`test_cosmo_fit.py`), and published DESI DR2 Table V/VI baselines:

| Combination | Model | Our Pipeline | Published DESI DR2 Table V/VI |
|---|---|---|---|
| **DESI DR2** | $\Lambda$CDM | $\Omega_m = 0.2975 \pm 0.0086$, $r_d h = 101.54 \pm 0.74$ | $0.2975 \pm 0.0086$, $101.54 \pm 0.73$ |
| **DESI DR2 + CMB** | $\Lambda$CDM | $\Omega_m = 0.3006 \pm 0.0038$, $H_0 = 68.35 \pm 0.30$ | $0.3027 \pm 0.0036$, $68.17 \pm 0.28$ |
| **DESI DR2 + CMB** | CPL | $\Omega_m = 0.351$, $H_0 = 63.70$, $w_0 = -0.444$, $w_a = -1.650$ ($\Delta\chi^2 = -8.08$) | $0.353 \pm 0.021$, $63.6^{+1.6}_{-2.1}$, $-0.42 \pm 0.21$, $-1.75 \pm 0.58$ |
| **DESI DR2 + CMB + Pantheon+** | CPL | $\Omega_m = 0.3109 \pm 0.0057$, $w_0 = -0.853 \pm 0.056$, $w_a = -0.524 \pm 0.219$ ($\Delta\chi^2 = -7.60$) | $0.3114 \pm 0.0057$, $-0.838 \pm 0.055$, $-0.62^{+0.22}_{-0.19}$ |
| **DESI DR2 + CMB + Union3** | CPL | $\Omega_m = 0.3266 \pm 0.0088$, $w_0 = -0.685 \pm 0.091$, $w_a = -0.995 \pm 0.312$ ($\Delta\chi^2 = -13.83$) | $0.3275 \pm 0.0086$, $-0.667 \pm 0.088$, $-1.09^{+0.31}_{-0.27}$ |
| **DESI DR2 + CMB + DES-Y5** | CPL | $\Omega_m = 0.3187 \pm 0.0057$, $w_0 = -0.766 \pm 0.059$, $w_a = -0.780 \pm 0.238$ ($\Delta\chi^2 = -18.01$) | $0.3191 \pm 0.0056$, $-0.752 \pm 0.057$, $-0.86^{+0.23}_{-0.20}$ |

### 1.3 Scope boundary
Only homogeneous flat-FRW **background geometric observables** ($H(z)$, $D_M, D_H, D_V, D_L, r_d, \theta_*$) are tested. Linear cosmological perturbations ($f\sigma_8$, full CMB $C_\ell$, weak lensing) are explicitly outside scope due to the FLRW tensor hyperbolicity obstruction identified by Pereira (`arXiv:2609.03082`).

---

## 2. Theoretical Admissibility Ceilings $\tilde\beta_{\max}(z_{\text{adm}})$

In GfE, the auxiliary field $\mathcal{G} = \Theta^{-1}$ is well-defined only while $1 - u_k(z) > 0$ across all five flat-FRW form modes ($z_k = (1, 1, 3, 3, 3)$). Because $u_k \propto \tilde\beta E(z)^2$ grows rapidly with redshift ($\propto (1+z)^3$ in matter domination, $\propto (1+z)^4$ in radiation domination), the domain boundary imposes a strict theoretical ceiling $\tilde\beta_{\max}(z_{\text{adm}})$ computed via bisection at fiducial Planck/DESI cosmology ($H_0 = 68.17\,\text{km s}^{-1}\text{Mpc}^{-1}$, $\Omega_m = 0.303$):

| Epoch | $z_{\text{adm}}$ | M2 ($\Lambda$GfE) $\tilde\beta_{\max}$ | Implied $\sqrt{\beta}_{\max}$ | Implied $M_{\beta,\min} = \beta^{-1/2}$ | M1 (pure GfE) $\tilde\beta_{\max}$ |
|---|---:|---:|---:|---:|---:|
| DESI DR2 max redshift | $2.33$ | $2.50 \times 10^{-3}$ | $220\,\text{Mpc}$ | $2.91 \times 10^{-32}\,\text{eV}$ | $7.79 \times 10^{-4}$ |
| Late-time fit box | $2.50$ | $2.16 \times 10^{-3}$ | $204\,\text{Mpc}$ | $3.13 \times 10^{-32}\,\text{eV}$ | $6.71 \times 10^{-4}$ |
| CMB photon decoupling ($z_*$) | $1{,}090$ | $5.87 \times 10^{-11}$ | $33.7\,\text{kpc}$ | $1.90 \times 10^{-28}\,\text{eV}$ | $2.06 \times 10^{-11}$ |
| Matter–radiation equality ($z_{\text{eq}}$) | $3{,}400$ | $1.37 \times 10^{-12}$ | $5.15\,\text{kpc}$ | $1.24 \times 10^{-27}\,\text{eV}$ | $5.93 \times 10^{-13}$ |
| Pre-recombination (83% of $r_s$) | $10{,}000$ | $2.94 \times 10^{-14}$ | $754\,\text{pc}$ | $8.48 \times 10^{-27}\,\text{eV}$ | $1.41 \times 10^{-14}$ |
| Deep radiation (94% of $r_s$) | $30{,}000$ | $4.58 \times 10^{-16}$ | $94.2\,\text{pc}$ | $6.79 \times 10^{-26}\,\text{eV}$ | $2.28 \times 10^{-16}$ |

> **Methodological audit note (UV tail of $r_s$):** Because 65.3% of the sound horizon $r_s(z_*)$ accumulates at $z > 2000$ (43.1% at $z > 3400$, 16.8% at $z > 10{,}000$), an initial run that terminated `M2` at $z_{\max} = 1150$ and rescaled the $z > 1150$ GR tail by $E(z_{\max})/E_{\text{GR}}(z_{\max})$ produced a spurious $\Delta\chi^2 = -4.92$ Early-Dark-Energy artifact at $\tilde\beta = 7.2\times 10^{-12}$ (a point already inadmissible past $z \approx 2000$). Removing that tail rescaling and integrating honestly through $z_{\max} = 10{,}000$ eliminated the artifact cleanly.

---

## 3. Late-Time Model Comparison ($z \le 2.5$, No CMB Wall)

In the late-time-only regime, $\tilde\beta$ is allowed up to the late-time admissibility ceiling ($2.16 \times 10^{-3}$) to give GfE maximum freedom to fit DESI DR2, SNe Ia, and Cosmic Chronometers. All $\Delta\chi^2$, $\Delta\text{AIC}$, and $\Delta\text{BIC}$ are reported relative to flat $\Lambda$CDM (`B0`):

### 3.1 DESI DR2 alone ($N = 13$) & DESI DR1 cross-check ($N = 12$)

| Dataset | Model | $k$ | $\chi^2_{\min}$ | $\Delta\chi^2$ | $\Delta\text{AIC}$ | $\Delta\text{BIC}$ | Best-Fit Parameters |
|---|---|---:|---:|---:|---:|---:|---|
| **DESI DR2** | `B0` ($\Lambda$CDM) | 2 | `10.27` | `+0.00` | `+0.00` | `+0.00` | $\Omega_m=0.2975,\ r_d h=101.5$ |
| **DESI DR2** | `B1` (CPL) | 4 | `5.62` | `-4.65` | `-0.65` | `+0.48` | $\Omega_m=0.387,\ w_0=-0.179,\ w_a=-2.72$ |
| **DESI DR2** | `M1` (pure GfE) | 2 | `1420.18` | `+1409.91` | `+1409.91` | `+1409.91` | $\tilde\beta=0$ (EdS, $\Omega_m=1$) |
| **DESI DR2** | `M1_a5` ([A5] mean-field) | 2 | `1420.18` | `+1409.91` | `+1409.91` | `+1409.91` | $\tilde\beta=0$ (EdS, $\Omega_m=1$) |
| **DESI DR2** | `M2` ($\Lambda$GfE) | 3 | `10.27` | `+0.00` | `+2.00` | `+2.56` | $\Omega_m=0.2975,\ r_d h=101.5,\ \tilde\beta=0$ |
| **DESI DR2** | `M3_GR` (GR scalar) | 3 | `8.47` | `-1.80` | `+0.20` | `+0.76` | $\Omega_m=0.308,\ \lambda=1.023$ |
| **DESI DR2** | `M3` (GfE + scalar) | 4 | `6.72` | `-3.55` | `+0.45` | `+1.58` | $\Omega_m=0.262,\ \lambda=1.297,\ \tilde\beta=1.57\times 10^{-3}$ |
| **DESI DR1** | `B0` ($\Lambda$CDM) | 2 | `12.74` | `+0.00` | `+0.00` | `+0.00` | $\Omega_m=0.2939,\ r_d h=101.9$ |
| **DESI DR1** | `B1` (CPL) | 4 | `8.59` | `-4.15` | `-0.15` | `+0.82` | $\Omega_m=0.400,\ w_0=-0.016,\ w_a=-3.50$ |
| **DESI DR1** | `M2` ($\Lambda$GfE) | 3 | `12.58` | `-0.16` | `+1.84` | `+2.32` | $\Omega_m=0.284,\ \tilde\beta=7.43\times 10^{-4}$ |

### 3.2 DESI DR2 + SNe Ia & Cosmic Chronometers ($z \le 2.5$)

| Dataset ($N$) | Model | $k$ | $\chi^2_{\min}$ | $\Delta\chi^2$ | $\Delta\text{AIC}$ | $\Delta\text{BIC}$ | Key Extra Parameters |
|---|---|---:|---:|---:|---:|---:|---|
| **DESI DR2 + CC** (28) | `B0` | 3 | `16.52` | `+0.00` | `+0.00` | `+0.00` | $H_0=67.46,\ \Omega_m=0.2976,\ r_d=150.5$ |
| | `B1` | 5 | `12.73` | `-3.79` | `+0.21` | `+2.87` | $w_0=-0.300,\ w_a=-2.305$ |
| | `M1` | 3 | `1438.54` | `+1422.02` | `+1422.02` | `+1422.02` | $\tilde\beta \approx 0$ |
| | `M2` | 4 | `16.52` | `+0.00` | `+2.00` | `+3.33` | $\tilde\beta=0$ |
| | `M3_GR` | 4 | `14.81` | `-1.71` | `+0.29` | `+1.62` | $\lambda=1.007$ |
| | `M3` | 5 | `13.14` | `-3.37` | `+0.63` | `+3.29` | $\lambda=1.322,\ \tilde\beta=1.73\times 10^{-3}$ |
| **DESI DR2 + Union3** (35) | `B0` | 2 | `38.81` | `+0.00` | `+0.00` | `+0.00` | $\Omega_m=0.3037,\ r_d h=101.1$ |
| | `B1` | 4 | `28.78` | `-10.03` | `-6.03` | `-2.92` | $w_0=-0.696,\ w_a=-1.006$ |
| | `M1` | 2 | `1715.71` | `+1676.89` | `+1676.89` | `+1676.89` | $\tilde\beta=0$ |
| | `M2` | 3 | `38.81` | `+0.00` | `+2.00` | `+3.56` | $\tilde\beta=0$ |
| | `M3_GR` | 3 | `30.53` | `-8.28` | `-6.28` | `-4.72` | $\lambda=1.103$ |
| | `M3` | 4 | `28.45` | `-10.37` | `-6.37` | `-3.26` | $\lambda=1.298,\ \tilde\beta=1.73\times 10^{-3}$ |
| **DESI DR2 + Pantheon+** (1603) | `B0` | 2 | `1416.14` | `+0.00` | `+0.00` | `+0.00` | $\Omega_m=0.3042,\ r_d h=101.0$ |
| | `B1` | 4 | `1411.28` | `-4.86` | `-0.86` | `+9.90` | $w_0=-0.891,\ w_a=-0.215$ |
| | `M1` | 2 | `3521.33` | `+2105.19` | `+2105.19` | `+2105.19` | $\tilde\beta=0$ |
| | `M2` | 3 | `1416.14` | `+0.00` | `+2.00` | `+7.38` | $\tilde\beta=0$ |
| | `M3_GR` | 3 | `1411.28` | `-4.86` | `-2.86` | `+2.52` | $\lambda=0.825$ |
| | `M3` | 4 | `1410.91` | `-5.23` | `-1.23` | `+9.53` | $\lambda=0.930,\ \tilde\beta=8.48\times 10^{-4}$ |
| **DESI DR2 + DES-Y5** (1842) | `B0` | 2 | `1658.96` | `+0.00` | `+0.00` | `+0.00` | $\Omega_m=0.3103,\ r_d h=100.5$ |
| | `B1` | 4 | `1645.45` | `-13.52` | `-9.52` | `+1.52` | $w_0=-0.783,\ w_a=-0.726$ |
| | `M1` | 2 | `3814.97` | `+2156.00` | `+2156.00` | `+2156.00` | $\tilde\beta=0$ |
| | `M2` | 3 | `1658.96` | `+0.00` | `+2.00` | `+7.52` | $\tilde\beta=0$ |
| | `M3_GR` | 3 | `1646.63` | `-12.34` | `-10.34` | `-4.82` | $\lambda=1.021$ |
| | `M3` | 4 | `1645.33` | `-13.63` | `-9.63` | `+1.41` | $\lambda=1.157,\ \tilde\beta=1.46\times 10^{-3}$ |
| **DESI DR2 + Pantheon+ + CC** (1618) | `B0` | 3 | `1422.35` | `+0.00` | `+0.00` | `+0.00` | $H_0=67.15,\ \Omega_m=0.3042,\ r_d=150.4$ |
| | `B1` | 5 | `1417.59` | `-4.76` | `-0.76` | `+10.02` | $w_0=-0.894,\ w_a=-0.192$ |
| | `M2` | 4 | `1422.35` | `+0.00` | `+2.00` | `+7.39` | $\tilde\beta=0$ |
| | `M3_GR` | 4 | `1417.58` | `-4.77` | `-2.77` | `+2.62` | $\lambda=0.821$ |
| | `M3` | 5 | `1417.31` | `-5.04` | `-1.04` | `+9.74` | $\lambda=0.910,\ \tilde\beta=7.33\times 10^{-4}$ |

---

## 4. CMB-Anchored Model Comparison ($z \le 10{,}000$)

Once Planck 2018 CMB constraints are included and `M2` is integrated honestly across the pre-recombination plasma ($z \le 10{,}000$, where 83% of $r_s(z_*)$ forms and $\tilde\beta_{\max} = 2.94 \times 10^{-14}$), late-time GfE corrections vanish to $< 10^{-12}$. Only a tiny ($\sim 0.1\%$) pre-recombination sound-horizon shift remains near the $z=10{,}000$ domain wall (which vanishes completely by $z_{\text{adm}} = 30{,}000$ or BBN):

| Dataset ($N$) | Model | $k$ | $\chi^2_{\min}$ | $\Delta\chi^2$ | $\Delta\text{AIC}$ | $\Delta\text{BIC}$ | Key Parameters |
|---|---|---:|---:|---:|---:|---:|---|
| **DESI DR2 + CMB** (16) | `B0` | 3 | `15.22` | `+0.00` | `+0.00` | `+0.00` | $H_0=68.35,\ \Omega_m=0.3006$ |
| | `B1` | 5 | `7.14` | `-8.08` | `-4.08` | `-2.53` | $w_0=-0.444,\ w_a=-1.650$ |
| | `M2` | 4 | `13.11` | `-2.11` | `-0.11` | `+0.67` | $\tilde\beta=2.65\times 10^{-14}$ (at wall) |
| | `M3_GR` | 4 | `15.22` | `+0.00` | `+2.00` | `+2.78` | $\lambda=0.144$ |
| **DESI DR2 + CMB (CHW19)** (16) | `B0` | 3 | `14.27` | `+0.00` | `+0.00` | `+0.00` | $H_0=68.52,\ \Omega_m=0.3011$ |
| | `B1` | 5 | `6.86` | `-7.40` | `-3.40` | `-1.86` | $w_0=-0.457,\ w_a=-1.612$ |
| | `M2` | 4 | `14.25` | `-0.02` | `+1.98` | `+2.75` | $\tilde\beta=5.30\times 10^{-15}$ |
| **DESI DR2 + CMB + Pantheon+** (1606) | `B0` | 3 | `1421.00` | `+0.00` | `+0.00` | `+0.00` | $H_0=68.24,\ \Omega_m=0.3020$ |
| | `B1` | 5 | `1413.40` | `-7.60` | `-3.60` | `+7.16` | $w_0=-0.853,\ w_a=-0.526$ |
| | `M2` | 4 | `1419.37` | `-1.63` | `+0.37` | `+5.75` | $\tilde\beta=2.48\times 10^{-14}$ |
| | `M3_GR` | 4 | `1418.43` | `-2.57` | `-0.57` | `+4.81` | $\lambda=0.622$ |
| **DESI DR2 + CMB + Union3** (38) | `B0` | 3 | `43.64` | `+0.00` | `+0.00` | `+0.00` | $H_0=68.25,\ \Omega_m=0.3018$ |
| | `B1` | 5 | `29.81` | `-13.83` | `-9.83` | `-6.56` | $w_0=-0.687,\ w_a=-0.991$ |
| | `M2` | 4 | `41.86` | `-1.78` | `+0.22` | `+1.85` | $\tilde\beta=2.65\times 10^{-14}$ |
| | `M3_GR` | 4 | `39.96` | `-3.68` | `-1.68` | `-0.05` | $\lambda=0.796$ |
| **DESI DR2 + CMB + DES-Y5** (1845) | `B0` | 3 | `1664.70` | `+0.00` | `+0.00` | `+0.00` | $H_0=68.13,\ \Omega_m=0.3034$ |
| | `B1` | 5 | `1646.69` | `-18.01` | `-14.01` | `-2.97` | $w_0=-0.766,\ w_a=-0.781$ |
| | `M2` | 4 | `1662.85` | `-1.85` | `+0.15` | `+5.67` | $\tilde\beta=2.65\times 10^{-14}$ |
| | `M3_GR` | 4 | `1655.75` | `-8.95` | `-6.95` | `-1.43` | $\lambda=0.829$ |
| **DESI DR2 + CMB + Pantheon+ + CC** (1621) | `B0` | 3 | `1427.22` | `+0.00` | `+0.00` | `+0.00` | $H_0=68.24,\ \Omega_m=0.3021$ |
| | `B1` | 5 | `1419.87` | `-7.35` | `-3.35` | `+7.43` | $w_0=-0.856,\ w_a=-0.507$ |
| | `M2` | 4 | `1425.31` | `-1.90` | `+0.10` | `+5.49` | $\tilde\beta=2.63\times 10^{-14}$ |
| | `M3_GR` | 4 | `1424.67` | `-2.55` | `-0.55` | `+4.84` | $\lambda=0.622$ |

---

## 5. Upper Bounds on $\tilde\beta = \beta H_0^2$ (Profile Likelihood & Ensemble MCMC)

### 5.1 1D Profile-Likelihood Bounds for $\Lambda$GfE (`M2`)

| Dataset | Best $\tilde\beta$ | 68% CL ($\Delta\chi^2=1$) | 95% CL 1-sided ($\Delta\chi^2=2.71$) | 95% CL 2-sided ($\Delta\chi^2=3.84$) | $\sqrt{\beta}$ (95% 2s) | $M_\beta = \beta^{-1/2}$ (95% 2s) |
|---|---:|---:|---:|---:|---:|---:|
| **DESI DR2** | `0.00` | `< 6.99e-4` | `< 1.23e-3` | `< 1.47e-3` | `< 169 Mpc` | `> 3.78e-32 eV` |
| **DESI DR2 + CC** | `0.00` | `< 6.67e-4` | `< 1.19e-3` | `< 1.44e-3` | `< 165 Mpc` | `> 3.87e-32 eV` |
| **DESI DR2 + Union3** | `0.00` | `< 3.26e-4` | `< 7.27e-4` | `< 9.42e-4` | `< 135 Mpc` | `> 4.73e-32 eV` |
| **DESI DR2 + Pantheon+** | `0.00` | `< 3.03e-4` | `< 6.80e-4` | `< 8.72e-4` | `< 130 Mpc` | `> 4.91e-32 eV` |
| **DESI DR2 + DES-Y5** | `0.00` | `< 1.99e-4` | `< 4.81e-4` | `< 6.44e-4` | `< 112 Mpc` | `> 5.72e-32 eV` |
| **DESI DR2 + CMB** ($z \le 10^4$) | Wall-limited | — | — | `< 2.94e-14` (adm.) | `< 754 pc` | `> 8.48e-27 eV` |

### 5.2 Goodman–Weare Ensemble MCMC Cross-Check (Flat Prior $\tilde\beta \ge 0$)

| Dataset | Acceptance | Post-Burn Samples | $\tilde\beta$ Median | 68% Upper | 95% Upper |
|---|---:|---:|---:|---:|---:|
| **DESI DR2** | `0.61` | 1,760 | `3.88e-4` | `6.70e-4` | `1.51e-3` |
| **DESI DR2 + Union3** | `0.60` | 1,760 | `1.57e-4` | `2.73e-4` | `8.85e-4` |
| **DESI DR2 + CC** | `0.49` | 1,760 | `1.26e-4` | `1.86e-4` | `4.75e-4` |

The Bayesian ensemble MCMC 95% credible upper bounds agree closely with the frequentist profile-likelihood bounds (`1.51e-3` vs. `1.47e-3` on DESI DR2; `8.85e-4` vs. `9.42e-4` on DESI DR2 + Union3), confirming unimodal, boundary-peaked posteriors at $\tilde\beta = 0$.

---

## 6. Reconstructed $w_{\text{eff}}(z)$, $w_{\text{DE}}(z)$, and $w_\Lambda(z)$ vs. DESI CPL

Evaluating $\Lambda$GfE (`M2`) at the late-time `DESI DR2 + Pantheon+` 95% CL upper bound ($\tilde\beta = 8.72 \times 10^{-4}$, $H_0 = 68.0$, $\Omega_m = 0.305$) illustrates *why* $\Lambda$GfE cannot mimic DESI's CPL signal:

| $z$ | $w_{\text{eff}}(z)$ | $w_{\text{DE}}(z)$ (M2 @ 95% CL) | $w_{\text{DE}}(z)$ (DESI+PP CPL) | $w_\Lambda(z)$ | $\tilde\Lambda_G(z)$ | $\delta E(z)/E_{\Lambda\text{CDM}}$ |
|---:|---:|---:|---:|---:|---:|---:|
| `0.00` | `-0.6943` | `-0.9991` | `-0.853` | `-0.7727` | `2.70e-2` | `+0.000%` |
| `0.30` | `-0.5072` | `-0.9957` | `-0.974` | `-0.5135` | `3.53e-2` | `+0.050%` |
| `0.50` | `-0.3998` | `-0.9898` | `-1.028` | `-0.2941` | `4.53e-2` | `+0.104%` |
| `0.70` | `-0.3120` | `-0.9783` | `-1.070` | `-0.0635` | `6.12e-2` | `+0.179%` |
| `1.00` | `-0.2134` | `-0.9425` | `-1.116` | `+0.2557` | `1.03e-1` | `+0.337%` |
| `1.50` | `-0.1099` | `-0.7882` | `-1.168` | `+0.6497` | `2.63e-1` | `+0.750%` |
| `2.00` | `-0.0451` | `-0.4410` | `-1.203` | `+0.9120` | `6.56e-1` | `+1.418%` |
| `2.33` | `-0.0095` | `-0.1026` | `-1.221` | `+1.0534` | `1.16e+0` | `+2.056%` |

- **DESI CPL** prefers $w_{\text{DE}}(z)$ starting **above $-1$ at $z = 0$** ($w_0 \approx -0.75$ to $-0.85$) and **decreasing below $-1$** at $z \gtrsim 0.5$ ($w_a < 0$).
- **$\Lambda$GfE (`M2`)** does the **exact opposite**: $w_{\text{DE}}(z)$ starts pinned to **$-1$ at $z = 0$** (`-0.9991`, because the $(1+z)^6 - 1$ perturbation vanishes at $z = 0$) and **rises steeply toward $0$ and $+1$ at high $z$** (`-0.103` at $z = 2.33$), driven by $w_\Lambda(z) \to 1 + 2 w_{\text{eff}} \approx +1$ as $\Lambda_G \propto \beta H^4 \propto (1+z)^6$.
- Because this $(1+z)^6$ excess increases $H(z)$ at $z = 1.5$–$2.33$, DESI DR2 Lyman-$\alpha$ and QSO BAO plus SNe Ia tightly constrain $\tilde\beta$ toward zero.

---

## 7. Figures & Reproducibility

Generated figures (saved in `figs/` by `scripts/plot_desi_experiment.py`):

- `figs/fig1_desi_bao_residuals.png` — DESI DR2 BAO distance residuals ($D_M/r_d$, $D_V/r_d$, $D_H/r_d$) vs. $\Lambda$CDM, CPL, and $\Lambda$GfE (`M2`).
- `figs/fig2_eos_w_de_vs_desi.png` — Effective dark-energy equation of state $w_{\text{DE}}(z)$ and expansion-rate shift $\Delta H(z)/H_{\Lambda\text{CDM}}$ contrasting DESI CPL, GR thawing scalar (`M3_GR`), and $\Lambda$GfE (`M2`) + analytic $O(\tilde\beta)$ curve.
- `figs/fig3_profile_likelihood_and_admissibility.png` — Late-time 1D profile-likelihood bounds $\Delta\chi^2(\tilde\beta)$ alongside the cosmic admissibility ceiling $\tilde\beta_{\max}(z_{\text{adm}})$ from DESI ($z=2.33$) through CMB ($z_*=1090$, $z=10^4$) to BBN ($z\sim 10^9$).
- `figs/fig4_model_comparison_aic_bic.png` — $\Delta\text{AIC}$ and $\Delta\chi^2$ relative to $\Lambda$CDM across all late-time ($z \le 2.5$) and CMB-anchored ($z \le 10{,}000$) probe combinations.

To reproduce every number and figure in this report from scratch:

```bash
python3 scripts/fetch_cosmo_data.py --verify
python3 -m pytest tests/test_cosmo_likelihoods.py tests/test_cosmo_models.py tests/test_cosmo_fit.py -v
python3 scripts/run_desi_experiment.py
python3 scripts/plot_desi_experiment.py
```
