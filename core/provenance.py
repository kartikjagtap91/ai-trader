"""Shared runtime environment provenance, canonical JSON serialization, and SHA-256 hashing."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

TRACKED_PACKAGES: Tuple[str, ...] = (
    "scikit-learn",
    "numpy",
    "pandas",
    "scipy",
    "joblib",
    "pyarrow",
)

DEFAULT_LOCKFILE_NAMES: Tuple[str, ...] = (
    "requirements.lock",
    "poetry.lock",
    "uv.lock",
    "Pipfile.lock",
)


def _normalize_for_canonical(obj: Any) -> Any:
    """Recursively normalize Python values for deterministic canonical JSON serialization."""
    if obj is None or isinstance(obj, (bool, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float is not allowed in canonical JSON: {obj!r}")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, str):
        return unicodedata.normalize("NFC", obj)
    if isinstance(obj, Path):
        return unicodedata.normalize("NFC", obj.as_posix())
    if isinstance(obj, dict):
        return {
            unicodedata.normalize("NFC", str(k)): _normalize_for_canonical(v)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_canonical(v) for v in obj]
    raise TypeError(f"Unsupported type for canonical JSON: {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    """Serialize a Python object into deterministic, pure-ASCII canonical JSON."""
    normalized = _normalize_for_canonical(obj)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def sha256_canonical(obj: Any) -> str:
    """Return the SHA-256 hex digest of the canonical JSON representation of obj."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest of an existing file."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Cannot compute SHA-256; file not found: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_file(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    return sha256_file(path)


def get_git_commit_info(project_root: Optional[Path] = None) -> Dict[str, Any]:
    """Query current Git HEAD commit and dirty state without fabricating unavailable values."""
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parent.parent
    try:
        head_proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if head_proc.returncode != 0:
            return {"git_available": False, "git_commit": None, "git_dirty": None}
        commit_sha = head_proc.stdout.strip()
        if not commit_sha:
            return {"git_available": False, "git_commit": None, "git_dirty": None}

        status_proc = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        git_dirty = bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else None
        return {
            "git_available": True,
            "git_commit": commit_sha,
            "git_dirty": git_dirty,
        }
    except Exception:
        return {"git_available": False, "git_commit": None, "git_dirty": None}


def _extract_blas_lapack_summary() -> Optional[Dict[str, Any]]:
    """Safely extract BLAS/LAPACK build summary from NumPy when available, or return None."""
    try:
        import numpy as np  # noqa: WPS433

        cfg = getattr(getattr(np, "__config__", None), "CONFIG", None)
        if not isinstance(cfg, dict):
            return None
        build_deps = cfg.get("Build Dependencies")
        if not isinstance(build_deps, dict):
            return None
        summary: Dict[str, Any] = {}
        for lib in ("blas", "lapack"):
            info = build_deps.get(lib)
            if isinstance(info, dict):
                summary[lib] = {
                    "name": info.get("name"),
                    "version": info.get("version"),
                    "found": info.get("found"),
                }
        return summary or None
    except Exception:
        return None


def capture_runtime_environment(
    project_root: Optional[Path] = None,
    requirements_file: Optional[Path] = None,
    lockfile_paths: Optional[Sequence[Path]] = None,
    packages: Iterable[str] = TRACKED_PACKAGES,
) -> Dict[str, Any]:
    """Capture deterministic, non-volatile runtime environment metadata without secrets."""
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parent.parent

    pkg_versions: Dict[str, Optional[str]] = {}
    for pkg in packages:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = None

    req_path = Path(requirements_file) if requirements_file is not None else (root / "requirements.txt")
    req_sha = _sha256_file(req_path)

    candidate_locks = (
        [Path(p) for p in lockfile_paths]
        if lockfile_paths is not None
        else [root / name for name in DEFAULT_LOCKFILE_NAMES]
    )
    lockfile_hashes: Dict[str, Dict[str, Any]] = {}
    any_lock_present = False
    for lp in candidate_locks:
        lp_sha = _sha256_file(lp)
        present = lp_sha is not None
        if present:
            any_lock_present = True
        lockfile_hashes[lp.name] = {
            "present": present,
            "sha256": lp_sha,
        }

    return {
        "python_version": platform.python_version(),
        "platform_info": platform.platform(),
        "os_system": platform.system() or None,
        "os_release": platform.release() or None,
        "cpu_arch": platform.machine() or None,
        "packages": pkg_versions,
        "requirements_manifest": {
            "filename": req_path.name,
            "present": req_sha is not None,
            "sha256": req_sha,
        },
        "lockfile_present": any_lock_present,
        "lockfiles": lockfile_hashes,
        "blas_lapack_summary": _extract_blas_lapack_summary(),
        "thread_env": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        },
    }


def compute_environment_hash(env_dict: Dict[str, Any]) -> str:
    """Compute the SHA-256 fingerprint of a captured environment dictionary."""
    return sha256_canonical(env_dict)
