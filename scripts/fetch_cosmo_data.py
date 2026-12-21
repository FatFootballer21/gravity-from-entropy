#!/usr/bin/env python3
"""Fetch official public cosmological datasets into ``data/cosmo/`` with SHA-256 verification.

Downloads:
1. DESI DR2 BAO (arXiv:2503.14738) & DESI DR1 BAO (arXiv:2404.03002) from
   ``CobayaSampler/bao_data``.
2. Type Ia Supernovae — Union3, Pantheon+, and DES-Y5 from
   ``CobayaSampler/sn_data`` (reading each ``.dataset`` file to resolve the
   exact data and covariance filenames).
3. Cosmic Chronometers H(z) + Moresco et al. (2020) systematic covariance
   ingredients from ``gitlab.com/mmoresco/CCcovariance``.

Planck 2018 compressed CMB distance priors (Chen, Huang & Wang 2019,
arXiv:1808.05724, Table I) are small 3-element published tables stored directly
in ``gfe/cosmo/datasets.py``.

Usage
-----
    python3 scripts/fetch_cosmo_data.py           # download all & write manifest.json
    python3 scripts/fetch_cosmo_data.py --verify  # verify existing files against manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import certifi

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "cosmo"
MANIFEST_PATH = DATA_DIR / "manifest.json"

BAO_BASE = "https://raw.githubusercontent.com/CobayaSampler/bao_data/master"
SN_BASE = "https://raw.githubusercontent.com/CobayaSampler/sn_data/master"
SN_API = "https://api.github.com/repos/CobayaSampler/sn_data/contents"
CC_API = "https://gitlab.com/api/v4/projects/mmoresco%2FCCcovariance/repository/tree"
CC_RAW = "https://gitlab.com/mmoresco/CCcovariance/-/raw/master"


def _ssl_context() -> ssl.SSLContext:
    return ssl.create_default_context(cafile=certifi.where())


def _fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "gfe-cosmo-fetcher/1.0"})
    with urllib.request.urlopen(req, context=_ssl_context(), timeout=60) as resp:
        return resp.read()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _save(rel_path: str, url: str, manifest: dict[str, dict]) -> bytes:
    dest = DATA_DIR / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = _fetch_bytes(url)
    dest.write_bytes(data)
    digest = _sha256(data)
    manifest[rel_path] = {
        "url": url,
        "bytes": len(data),
        "sha256": digest,
    }
    print(f"  saved {rel_path:<58} ({len(data):>10,} B)")
    return data


def _parse_dataset_file(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def fetch_bao(manifest: dict[str, dict]) -> None:
    print("Fetching DESI DR2 & DR1 BAO...")
    files = [
        ("desi_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt", f"{BAO_BASE}/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt"),
        ("desi_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt", f"{BAO_BASE}/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt"),
        ("desi_dr1/desi_2024_gaussian_bao_ALL_GCcomb_mean.txt", f"{BAO_BASE}/desi_2024_gaussian_bao_ALL_GCcomb_mean.txt"),
        ("desi_dr1/desi_2024_gaussian_bao_ALL_GCcomb_cov.txt", f"{BAO_BASE}/desi_2024_gaussian_bao_ALL_GCcomb_cov.txt"),
    ]
    for rel, url in files:
        _save(rel, url, manifest)


def _fetch_sn_dir(subdir: str, manifest: dict[str, dict]) -> None:
    entries = json.loads(_fetch_bytes(f"{SN_API}/{subdir}").decode("utf-8"))
    dataset_files = [e["name"] for e in entries if e["name"].endswith(".dataset")]
    if not dataset_files:
        raise RuntimeError(f"no .dataset file found in CobayaSampler/sn_data/{subdir}")
    # Prefer config.dataset or full_long.dataset if multiple exist
    chosen = None
    for pref in ("config.dataset", "full_long.dataset", "desy5.dataset"):
        if pref in dataset_files:
            chosen = pref
            break
    if chosen is None:
        chosen = sorted(dataset_files)[0]

    ds_bytes = _save(f"sn/{subdir}/{chosen}", f"{SN_BASE}/{subdir}/{chosen}", manifest)
    cfg = _parse_dataset_file(ds_bytes.decode("utf-8", errors="replace"))
    for key in ("data_file", "mag_covmat_file", "covmat_file", "pecz_covmat_file"):
        fname = cfg.get(key)
        if not fname:
            continue
        # Some .dataset files include the subdir prefix (e.g. "Union3/lcparam_full.txt")
        if fname.startswith(f"{subdir}/"):
            remote_rel = fname
            local_rel = f"sn/{fname}"
        else:
            remote_rel = f"{subdir}/{fname}"
            local_rel = f"sn/{subdir}/{fname}"
        url = f"{SN_BASE}/{urllib.parse.quote(remote_rel)}"
        _save(local_rel, url, manifest)


def fetch_sne(manifest: dict[str, dict]) -> None:
    print("Fetching Type Ia Supernovae (Union3, Pantheon+, DES-Y5)...")
    # Discover exact directory names in CobayaSampler/sn_data
    root_entries = json.loads(_fetch_bytes(SN_API).decode("utf-8"))
    dirs = {e["name"] for e in root_entries if e["type"] == "dir"}
    for candidates in (("Union3",), ("PantheonPlus",), ("DESY5", "DES-Y5", "DES-SN5YR")):
        found = next((c for c in candidates if c in dirs), None)
        if found is None:
            print(f"  [WARN] none of {candidates} found in CobayaSampler/sn_data ({sorted(dirs)})")
            continue
        _fetch_sn_dir(found, manifest)


def fetch_cc(manifest: dict[str, dict]) -> None:
    print("Fetching Cosmic Chronometers H(z) + Moresco (2020) covariance...")
    tree = json.loads(_fetch_bytes(f"{CC_API}?recursive=true&per_page=100").decode("utf-8"))
    # Download data files (.dat, .txt, .csv) under data/ or root
    wanted = [
        item["path"]
        for item in tree
        if item["type"] == "blob"
        and any(item["path"].lower().endswith(ext) for ext in (".dat", ".txt", ".csv", ".py"))
        and ("data" in item["path"].lower() or "hz" in item["path"].lower() or "cov" in item["path"].lower())
    ]
    if not wanted:
        raise RuntimeError(f"could not locate CC data files in mmoresco/CCcovariance: {[i['path'] for i in tree]}")
    for path in sorted(wanted):
        url = f"{CC_RAW}/{urllib.parse.quote(path)}"
        _save(f"cc/{path}", url, manifest)


def verify_manifest() -> int:
    if not MANIFEST_PATH.exists():
        print(f"Missing manifest: {MANIFEST_PATH}", file=sys.stderr)
        return 1
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    bad = 0
    for rel, info in sorted(manifest.items()):
        p = DATA_DIR / rel
        if not p.exists():
            print(f"  [MISSING] {rel}", file=sys.stderr)
            bad += 1
            continue
        got = _sha256(p.read_bytes())
        if got != info["sha256"]:
            print(f"  [MISMATCH] {rel}: expected {info['sha256']}, got {got}", file=sys.stderr)
            bad += 1
    if bad:
        print(f"Verification FAILED ({bad} file(s) missing or modified).", file=sys.stderr)
        return 1
    print(f"Verified {len(manifest)} dataset files against {MANIFEST_PATH}.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="verify files against manifest.json")
    args = ap.parse_args()
    if args.verify:
        return verify_manifest()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}
    fetch_bao(manifest)
    fetch_sne(manifest)
    fetch_cc(manifest)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote manifest ({len(manifest)} files) to {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
