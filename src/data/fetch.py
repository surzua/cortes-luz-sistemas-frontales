"""Reproducible raw-data provenance verifier and fetcher based on 02_data_manifest.json."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "02_data_manifest.json"
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_raw_path(item: dict[str, object]) -> Path:
    raw_local = Path(str(item["local_path"]))
    if raw_local.exists():
        return raw_local
    return RAW_DIR / raw_local.name


def verify_or_fetch_raw_data(timeout_seconds: float = 30.0) -> list[Path]:
    """Verify existing raw datasets against manifest SHA-256, downloading only if missing."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entries = manifest.get("verified_files", [])
    if not entries:
        raise RuntimeError(f"No verified_files entries found in {MANIFEST_PATH}")

    verified_paths: list[Path] = []
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for entry in entries:
        expected_sha = str(entry["sha256"]).lower()
        source_url = str(entry["source_url"])
        target = _resolve_raw_path(entry)

        if target.exists():
            actual_sha = compute_sha256(target).lower()
            if actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for {target.name}: expected {expected_sha}, got {actual_sha}"
                )
            verified_paths.append(target)
            continue

        if not source_url.startswith(("http://", "https://")):
            raise FileNotFoundError(f"Missing local raw file {target} (source={source_url})")

        resp = httpx.get(source_url, follow_redirects=True, timeout=timeout_seconds)
        resp.raise_for_status()
        target.write_bytes(resp.content)
        actual_sha = compute_sha256(target).lower()
        if actual_sha != expected_sha:
            target.unlink(missing_ok=True)
            raise ValueError(
                f"Downloaded {source_url} failed SHA-256 check: expected {expected_sha}, got {actual_sha}"
            )
        verified_paths.append(target)

    return verified_paths


if __name__ == "__main__":
    paths = verify_or_fetch_raw_data()
    print(f"Verified {len(paths)} raw dataset(s): {[p.name for p in paths]}")
