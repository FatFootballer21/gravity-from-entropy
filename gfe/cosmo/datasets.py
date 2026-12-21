"""Official cosmological dataset loaders with full covariance matrices.

Reads the verified files fetched by ``scripts/fetch_cosmo_data.py`` into
``data/cosmo/`` and provides pre-factorized Cholesky decompositions for fast
chi-squared evaluation:

- DESI DR2 BAO (arXiv:2503.14738, 13 points + 13x13 covariance)
- DESI DR1 BAO (arXiv:2404.03002, 12 points + 12x12 covariance)
- Union3 SNe Ia (Rubin et al. 2023, arXiv:2311.12098, 22 binned points + cov)
- Pantheon+ SNe Ia (Brout et al. 2022, arXiv:2202.04077, 1590 Hubble-flow SNe + stat+sys cov)
- DES-Y5 SNe Ia (DES Collaboration 2024, arXiv:2401.02929, 1829 SNe + stat+sys cov)
- Planck 2018 compressed CMB priors (DESI DR2 Eq. 35 CamSpec (theta_*, omega_b, omega_bc)
  and Chen, Huang & Wang 2019 arXiv:1808.05724 (R, l_A, omega_b))
- Cosmic Chronometers H(z) (Moresco et al. 2012/2015/2016 + Moresco et al. 2020
  arXiv:2003.07362 systematic covariance)
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "cosmo"

_VALID_BAO_QUANTITIES = frozenset({"DV_over_rs", "DM_over_rs", "DH_over_rs"})


def _symmetrize_and_factor(cov: np.ndarray, name: str, asym_tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Validate symmetry & positive-definiteness and return (sym_cov, lower_chol)."""
    cov = np.asarray(cov, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"{name}: covariance must be square, got shape {cov.shape}.")
    if not np.all(np.isfinite(cov)):
        raise ValueError(f"{name}: covariance contains non-finite entries.")
    max_asym = float(np.max(np.abs(cov - cov.T)))
    scale = max(1.0, float(np.max(np.abs(cov))))
    if max_asym > asym_tol * scale:
        raise ValueError(f"{name}: covariance is not symmetric (max |C - C^T| = {max_asym:.3e}).")
    sym_cov = 0.5 * (cov + cov.T)
    chol = cholesky(sym_cov, lower=True, check_finite=False)
    return sym_cov, chol


def _read_flattened_cov(path: Path) -> np.ndarray:
    """Read a Cobaya/CosmoMC covariance file whose first token is N followed by N*N floats."""
    raw = np.fromstring(path.read_text(encoding="utf-8"), sep=" ")
    if raw.size < 2:
        raise ValueError(f"Covariance file {path} is empty or malformed.")
    n = int(round(raw[0]))
    if raw.size != 1 + n * n:
        raise ValueError(
            f"Covariance file {path}: expected {1 + n * n} numbers for N={n}, got {raw.size}."
        )
    return raw[1:].reshape(n, n)


def verify_manifest(data_dir: Path | str | None = None) -> dict[str, str]:
    """Verify SHA-256 checksums of all files recorded in ``manifest.json``."""
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Dataset manifest not found at {manifest_path}. "
            "Run `python3 scripts/fetch_cosmo_data.py` first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified: dict[str, str] = {}
    for rel, meta in manifest.items():
        path = root / rel
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset file: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != meta["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {rel}: expected {meta['sha256']}, got {digest}."
            )
        verified[rel] = digest
    return verified


@dataclass(frozen=True)
class BAODataset:
    """BAO distance-ratio dataset with full covariance matrix."""

    name: str
    z: np.ndarray
    values: np.ndarray
    quantities: tuple[str, ...]
    cov: np.ndarray
    chol: np.ndarray

    @property
    def n_points(self) -> int:
        return int(self.values.size)


@dataclass(frozen=True)
class SNDataset:
    """Type Ia Supernova Hubble-diagram dataset with precomputed Cholesky factors."""

    name: str
    z_hd: np.ndarray
    z_hel: np.ndarray
    mu_obs: np.ndarray
    cov: np.ndarray
    chol: np.ndarray
    l_inv_ones: np.ndarray
    ones_cinv_ones: float

    @property
    def n_points(self) -> int:
        return int(self.mu_obs.size)


@dataclass(frozen=True)
class CMBDataset:
    """Compressed CMB Gaussian distance-prior dataset."""

    name: str
    observables: tuple[str, ...]
    mean: np.ndarray
    cov: np.ndarray
    chol: np.ndarray
    reference: str
    z_star_method: str = "recfast"
    rb_convention: str = "exact"

    @property
    def n_points(self) -> int:
        return int(self.mean.size)


@dataclass(frozen=True)
class CCDataset:
    """Cosmic Chronometers H(z) dataset with statistical + systematic covariance."""

    name: str
    z: np.ndarray
    Hz: np.ndarray
    err_stat_met: np.ndarray
    cov: np.ndarray
    chol: np.ndarray
    includes_sys_cov: bool

    @property
    def n_points(self) -> int:
        return int(self.Hz.size)


def _load_desi_bao(mean_path: Path, cov_path: Path, name: str) -> BAODataset:
    z_list: list[float] = []
    val_list: list[float] = []
    qty_list: list[str] = []
    for raw_line in mean_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 3:
            raise ValueError(f"{name}: malformed BAO mean line: {raw_line!r}")
        z_list.append(float(parts[0]))
        val_list.append(float(parts[1]))
        qty = parts[2]
        if qty not in _VALID_BAO_QUANTITIES:
            raise ValueError(f"{name}: unknown BAO quantity {qty!r}")
        qty_list.append(qty)

    z = np.asarray(z_list, dtype=float)
    values = np.asarray(val_list, dtype=float)
    cov = np.loadtxt(cov_path, dtype=float)
    if cov.shape != (values.size, values.size):
        raise ValueError(f"{name}: cov shape {cov.shape} != ({values.size}, {values.size})")
    sym_cov, chol = _symmetrize_and_factor(cov, name)
    return BAODataset(
        name=name,
        z=z,
        values=values,
        quantities=tuple(qty_list),
        cov=sym_cov,
        chol=chol,
    )


def load_desi_dr2(data_dir: Path | str | None = None) -> BAODataset:
    """Load DESI DR2 BAO (arXiv:2503.14738, Table IV, 13 points + 13x13 cov)."""
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    base = root / "desi_dr2"
    return _load_desi_bao(
        base / "desi_gaussian_bao_ALL_GCcomb_mean.txt",
        base / "desi_gaussian_bao_ALL_GCcomb_cov.txt",
        name="DESI_DR2_BAO",
    )


def load_desi_dr1(data_dir: Path | str | None = None) -> BAODataset:
    """Load DESI DR1 BAO (arXiv:2404.03002, 12 points + 12x12 cov)."""
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    base = root / "desi_dr1"
    return _load_desi_bao(
        base / "desi_2024_gaussian_bao_ALL_GCcomb_mean.txt",
        base / "desi_2024_gaussian_bao_ALL_GCcomb_cov.txt",
        name="DESI_DR1_BAO",
    )


def _build_sn_dataset(
    name: str,
    z_hd: np.ndarray,
    z_hel: np.ndarray,
    mu_obs: np.ndarray,
    cov: np.ndarray,
) -> SNDataset:
    sym_cov, chol = _symmetrize_and_factor(cov, name)
    ones = np.ones(mu_obs.size, dtype=float)
    l_inv_ones = solve_triangular(chol, ones, lower=True, check_finite=False)
    ones_cinv_ones = float(np.dot(l_inv_ones, l_inv_ones))
    return SNDataset(
        name=name,
        z_hd=np.asarray(z_hd, dtype=float),
        z_hel=np.asarray(z_hel, dtype=float),
        mu_obs=np.asarray(mu_obs, dtype=float),
        cov=sym_cov,
        chol=chol,
        l_inv_ones=l_inv_ones,
        ones_cinv_ones=ones_cinv_ones,
    )


def load_union3(data_dir: Path | str | None = None) -> SNDataset:
    """Load Union3 SNe Ia (Rubin et al. 2023, arXiv:2311.12098, 22 binned points)."""
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    base = root / "sn" / "Union3"
    z_cmb: list[float] = []
    z_hel: list[float] = []
    mb: list[float] = []
    for raw_line in (base / "lcparam_full.txt").read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        z_cmb.append(float(parts[1]))
        z_hel.append(float(parts[2]))
        mb.append(float(parts[4]))

    cov = _read_flattened_cov(base / "mag_covmat.txt")
    return _build_sn_dataset(
        name="Union3",
        z_hd=np.asarray(z_cmb, dtype=float),
        z_hel=np.asarray(z_hel, dtype=float),
        mu_obs=np.asarray(mb, dtype=float),
        cov=cov,
    )


def load_pantheon_plus(
    data_dir: Path | str | None = None,
    *,
    z_min: float = 0.01,
    exclude_calibrators: bool = False,
) -> SNDataset:
    """Load Pantheon+ SNe Ia (Brout et al. 2022, arXiv:2202.04077).

    Matches Cobaya's standard ``sn.pantheonplus`` (without SH0ES Cepheid
    anchors) by applying the Hubble-flow cut ``zHD > 0.01`` (1590 SNe) and
    slicing the full ``STAT+SYS`` covariance matrix.
    """
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    base = root / "sn" / "PantheonPlus"
    lines = (base / "Pantheon+SH0ES.dat").read_text(encoding="utf-8").splitlines()
    header = lines[0].split()
    i_zhd = header.index("zHD")
    i_zhel = header.index("zHEL")
    i_mb = header.index("m_b_corr")
    i_cal = header.index("IS_CALIBRATOR")

    rows = [ln.split() for ln in lines[1:] if ln.strip()]
    z_hd = np.array([float(r[i_zhd]) for r in rows], dtype=float)
    z_hel = np.array([float(r[i_zhel]) for r in rows], dtype=float)
    mb = np.array([float(r[i_mb]) for r in rows], dtype=float)
    is_cal = np.array([int(r[i_cal]) for r in rows], dtype=int)

    cov_full = _read_flattened_cov(base / "Pantheon+SH0ES_STAT+SYS.cov")
    if cov_full.shape[0] != z_hd.size:
        raise ValueError(f"Pantheon+: data length {z_hd.size} != cov size {cov_full.shape[0]}")

    mask = z_hd > z_min
    if exclude_calibrators:
        mask = mask & (is_cal == 0)

    idx = np.nonzero(mask)[0]
    cov_sub = cov_full[np.ix_(idx, idx)]
    return _build_sn_dataset(
        name="PantheonPlus",
        z_hd=z_hd[idx],
        z_hel=z_hel[idx],
        mu_obs=mb[idx],
        cov=cov_sub,
    )


def load_des_y5(data_dir: Path | str | None = None) -> SNDataset:
    """Load DES-Y5 SNe Ia (DES-SN5YR, arXiv:2401.02929, 1829 SNe).

    Combines the official systematic covariance ``covsys_000.txt`` with the
    diagonal statistical + intrinsic variance ``MUERR_FINAL^2`` matching
    Cobaya's ``sn.desy5`` likelihood.
    """
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    base = root / "sn" / "DESY5"
    z_hd_list: list[float] = []
    z_hel_list: list[float] = []
    mu_list: list[float] = []
    err_list: list[float] = []
    with (base / "DES-SN5YR_HD.csv").open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            z_hd_list.append(float(row["zHD"]))
            z_hel_list.append(float(row["zHEL"]))
            mu_list.append(float(row["MU"]))
            err_list.append(float(row["MUERR_FINAL"]))

    z_hd = np.asarray(z_hd_list, dtype=float)
    z_hel = np.asarray(z_hel_list, dtype=float)
    mu = np.asarray(mu_list, dtype=float)
    err = np.asarray(err_list, dtype=float)

    cov_sys = _read_flattened_cov(base / "covsys_000.txt")
    if cov_sys.shape[0] != z_hd.size:
        raise ValueError(f"DESY5: data length {z_hd.size} != cov size {cov_sys.shape[0]}")
    cov_tot = cov_sys.copy()
    cov_tot[np.diag_indices_from(cov_tot)] += err * err
    return _build_sn_dataset(
        name="DESY5",
        z_hd=z_hd,
        z_hel=z_hel,
        mu_obs=mu,
        cov=cov_tot,
    )


def load_planck2018_cmb(prior_set: str = "desi_dr2_theta") -> CMBDataset:
    """Load compressed Planck 2018 CMB distance priors.

    Supported ``prior_set`` options:
    - ``"desi_dr2_theta"`` (default): Official DESI DR2 Appendix A / Eq. (35)
      (arXiv:2503.14738) CamSpec compressed early-universe Gaussian prior on
      ``(theta_*, omega_b, omega_bc)`` (late-time lensing/ISW-free, ideal for
      dynamical dark energy and modified gravity comparisons with DESI DR2).
    - ``"chw2019_wcdm"``: Chen, Huang & Wang (2019, arXiv:1808.05724, Table I)
      Planck 2018 TT,TE,EE+lowE flat wCDM compressed distance prior on
      ``(R, l_A, omega_b)``.
    - ``"chw2019_lcdm"``: Chen, Huang & Wang (2019, arXiv:1808.05724, Table I)
      Planck 2018 TT,TE,EE+lowE flat LCDM compressed distance prior on
      ``(R, l_A, omega_b)``.
    """
    if prior_set == "desi_dr2_theta":
        mean = np.array([0.01041, 0.02223, 0.14208], dtype=float)
        cov = 1e-9 * np.array(
            [
                [0.006621, 0.12444, -1.1929],
                [0.12444, 21.344, -94.001],
                [-1.1929, -94.001, 1488.4],
            ],
            dtype=float,
        )
        sym_cov, chol = _symmetrize_and_factor(cov, "Planck2018_DESI_DR2")
        return CMBDataset(
            name="Planck2018_DESI_DR2",
            observables=("theta_star", "omega_b", "omega_bc"),
            mean=mean,
            cov=sym_cov,
            chol=chol,
            reference="DESI DR2 (arXiv:2503.14738) Appendix A, Eq. (35) CamSpec",
            z_star_method="recfast",
            rb_convention="exact",
        )

    if prior_set == "chw2019_wcdm":
        mean = np.array([1.7502, 301.471, 0.02236], dtype=float)
        sigma = np.array([0.0046, 0.0895, 0.00015], dtype=float)
        corr = np.array(
            [
                [1.00, 0.46, -0.66],
                [0.46, 1.00, -0.33],
                [-0.66, -0.33, 1.00],
            ],
            dtype=float,
        )
        cov = np.outer(sigma, sigma) * corr
        sym_cov, chol = _symmetrize_and_factor(cov, "Planck2018_CHW2019_wCDM")
        return CMBDataset(
            name="Planck2018_CHW2019_wCDM",
            observables=("R", "l_A", "omega_b"),
            mean=mean,
            cov=sym_cov,
            chol=chol,
            reference="Chen, Huang & Wang (2019, arXiv:1808.05724) Table I flat wCDM",
            z_star_method="recfast",
            rb_convention="chw2019",
        )

    if prior_set == "chw2019_lcdm":
        mean = np.array([1.74963, 301.80845, 0.02237], dtype=float)
        sigma = np.array([0.00426, 0.08721, 0.00015], dtype=float)
        corr = np.array(
            [
                [1.00, 0.46, -0.66],
                [0.46, 1.00, -0.33],
                [-0.66, -0.33, 1.00],
            ],
            dtype=float,
        )
        cov = np.outer(sigma, sigma) * corr
        sym_cov, chol = _symmetrize_and_factor(cov, "Planck2018_CHW2019_LCDM")
        return CMBDataset(
            name="Planck2018_CHW2019_LCDM",
            observables=("R", "l_A", "omega_b"),
            mean=mean,
            cov=sym_cov,
            chol=chol,
            reference="Chen, Huang & Wang (2019, arXiv:1808.05724) Table I flat LCDM",
            z_star_method="hu_sugiyama",
            rb_convention="chw2019",
        )

    raise ValueError(
        f"Unknown CMB prior_set {prior_set!r}; expected one of "
        "'desi_dr2_theta', 'chw2019_wcdm', 'chw2019_lcdm'."
    )


def load_cosmic_chronometers(
    data_dir: Path | str | None = None,
    *,
    include_sys_cov: bool = True,
    sps_model: str = "mod_ooo",
) -> CCDataset:
    """Load Moresco Cosmic Chronometers H(z) with optional systematic covariance.

    Reads ``HzTable_MM_BC03.dat`` (15 correlated Moresco et al. 2012/2015/2016
    BC03 measurements) and constructs the full systematic covariance matrix
    from ``data_MM20.dat`` following Moresco et al. (2020, arXiv:2003.07362):
        C_ij = diag(errHz^2) + H_i H_j * sum_X [eta_X(z_i) * eta_X(z_j)]
    for X in {IMF, stlib, sps_model} (with ``sps_model`` in {"mod_ooo", "mod"}).
    """
    if sps_model not in ("mod_ooo", "mod"):
        raise ValueError(f"sps_model must be 'mod_ooo' or 'mod', got {sps_model!r}")

    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    base = root / "cc" / "data"

    z_list: list[float] = []
    hz_list: list[float] = []
    err_list: list[float] = []
    for raw_line in (base / "HzTable_MM_BC03.dat").read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        z_list.append(float(parts[0]))
        hz_list.append(float(parts[1]))
        err_list.append(float(parts[2]))

    z = np.asarray(z_list, dtype=float)
    Hz = np.asarray(hz_list, dtype=float)
    err = np.asarray(err_list, dtype=float)
    cov = np.diag(err * err)

    if include_sys_cov:
        mm20_rows: list[list[float]] = []
        for raw_line in (base / "data_MM20.dat").read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            mm20_rows.append([float(x) for x in line.split()])
        mm20 = np.asarray(mm20_rows, dtype=float)
        z_grid = mm20[:, 0]
        eta_imf = np.interp(z, z_grid, mm20[:, 1]) / 100.0
        eta_stlib = np.interp(z, z_grid, mm20[:, 2]) / 100.0
        sps_col = 4 if sps_model == "mod_ooo" else 3
        eta_sps = np.interp(z, z_grid, mm20[:, sps_col]) / 100.0

        cov_sys = (
            np.outer(eta_imf * Hz, eta_imf * Hz)
            + np.outer(eta_stlib * Hz, eta_stlib * Hz)
            + np.outer(eta_sps * Hz, eta_sps * Hz)
        )
        cov = cov + cov_sys

    sym_cov, chol = _symmetrize_and_factor(cov, "CosmicChronometers_MM_BC03")
    return CCDataset(
        name="CosmicChronometers_MM_BC03",
        z=z,
        Hz=Hz,
        err_stat_met=err,
        cov=sym_cov,
        chol=chol,
        includes_sys_cov=include_sys_cov,
    )
