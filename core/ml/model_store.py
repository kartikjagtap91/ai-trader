"""Versioned model artifact & metadata persistence with SHA-256 integrity and atomic writes."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib

from config import DATA_DIR
from core.ml.dataset_builder import FEATURE_COLUMNS, FEATURE_VERSION
from core.ml.model_comparison import ModelComparisonResult
from core.provenance import (
    capture_runtime_environment,
    compute_environment_hash,
    get_git_commit_info,
    sha256_file,
)

METADATA_SCHEMA_VERSION = "model_meta_v2"


class ArtifactIntegrityError(ValueError):
    """Raised when a model artifact fails SHA-256 or legacy provenance verification."""


def _atomic_write_text(dest: Path, content: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_joblib_dump(obj: Any, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            joblib.dump(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class ModelStore:
    """Manages saved versioned ML artifacts and training metadata per horizon."""

    def __init__(self, models_dir: Optional[Path] = None):
        self.models_dir = Path(models_dir) if models_dir is not None else (DATA_DIR / "models")
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def _horizon_dir(self, horizon: int) -> Path:
        d = self.models_dir / f"horizon_{horizon}d"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _allocate_version_dir(self, h_dir: Path) -> Tuple[str, Path]:
        base = datetime.now().strftime("v%Y%m%d_%H%M%S")
        for seq in range(0, 1000):
            version = base if seq == 0 else f"{base}_{seq:03d}"
            v_dir = h_dir / version
            try:
                v_dir.mkdir(parents=True, exist_ok=False)
                return version, v_dir
            except FileExistsError:
                continue
        raise RuntimeError(f"Could not allocate unique model version directory in {h_dir}")

    def save(
        self,
        result: ModelComparisonResult,
        n_stocks: int,
        n_samples: int,
        data_max_timestamp: str,
    ) -> str:
        """Atomically save trained pipelines, calibrator, SHA-256, and provenance; return version tag."""
        h_dir = self._horizon_dir(result.horizon)
        version, v_dir = self._allocate_version_dir(h_dir)

        model_path = v_dir / "model.joblib"
        meta_path = v_dir / "metadata.json"

        try:
            artifact = {
                "horizon": result.horizon,
                "best_model_name": result.best_model_name,
                "clf_pipeline": result.clf_pipeline,
                "reg_pipeline": result.reg_pipeline,
                "calibrator": result.calibrator,
                "feature_columns": FEATURE_COLUMNS,
                "feature_version": FEATURE_VERSION,
                "oof_downside_p20_pct": result.oof_downside_p20_pct,
                "reliability_score": result.reliability_score,
            }
            _atomic_joblib_dump(artifact, model_path)
            artifact_sha256 = sha256_file(model_path)

            train_env = capture_runtime_environment()
            train_env_hash = compute_environment_hash(train_env)
            git_info = get_git_commit_info()

            meta = {
                "metadata_schema_version": METADATA_SCHEMA_VERSION,
                "version": version,
                "horizon": result.horizon,
                "best_model_name": result.best_model_name,
                "feature_version": FEATURE_VERSION,
                "feature_columns": FEATURE_COLUMNS,
                "trained_at": datetime.now().isoformat(timespec="seconds"),
                "n_stocks": n_stocks,
                "n_samples": n_samples,
                "data_max_timestamp": data_max_timestamp,
                "reliability_score": result.reliability_score,
                "oof_downside_p20_pct": result.oof_downside_p20_pct,
                "unavailable_models": result.unavailable_models,
                "evaluation_reports": [asdict(r) for r in result.reports],
                "artifact_sha256": artifact_sha256,
                "artifact_hash_status": "VERIFIED",
                "historically_verified": True,
                "train_environment": train_env,
                "train_env_hash": train_env_hash,
                "git_commit": git_info["git_commit"],
                "git_dirty": git_info["git_dirty"],
                "git_available": git_info["git_available"],
            }
            _atomic_write_text(meta_path, json.dumps(meta, indent=2))
            _atomic_write_text(
                h_dir / "latest.json",
                json.dumps({"latest_version": version, "artifact_sha256": artifact_sha256}, indent=2),
            )
            return version
        except Exception:
            shutil.rmtree(v_dir, ignore_errors=True)
            raise

    def load_version(
        self,
        horizon: int,
        version: str,
        expected_sha256: Optional[str] = None,
        allow_legacy_unhashed: bool = True,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Verify metadata & artifact SHA-256 BEFORE deserializing model.joblib."""
        h_dir = self._horizon_dir(horizon)
        v_dir = h_dir / version
        meta_path = v_dir / "metadata.json"
        model_path = v_dir / "model.joblib"

        if not meta_path.exists() or not model_path.exists():
            raise FileNotFoundError(f"Missing model artifact or metadata for {horizon}d {version} in {v_dir}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        actual_sha256 = sha256_file(model_path)

        if expected_sha256 is not None and actual_sha256 != expected_sha256:
            raise ArtifactIntegrityError(
                f"Artifact SHA-256 mismatch for {horizon}d {version}: "
                f"expected={expected_sha256}, actual={actual_sha256}"
            )

        stored_sha256 = meta.get("artifact_sha256")
        if stored_sha256 is not None:
            if actual_sha256 != stored_sha256:
                raise ArtifactIntegrityError(
                    f"Stored metadata SHA-256 mismatch for {horizon}d {version}: "
                    f"metadata={stored_sha256}, actual={actual_sha256}"
                )
            meta["artifact_hash_status"] = "VERIFIED"
            meta["historically_verified"] = True
        else:
            if not allow_legacy_unhashed:
                raise ArtifactIntegrityError(
                    f"Legacy artifact {horizon}d {version} has no stored artifact_sha256 "
                    "and allow_legacy_unhashed=False."
                )
            meta["artifact_sha256"] = actual_sha256
            meta["artifact_hash_status"] = "LEGACY_UNVERIFIED_DYNAMIC_HASH"
            meta["historically_verified"] = False

        artifact = joblib.load(model_path)
        return artifact, meta

    def load_latest(
        self,
        horizon: int,
        expected_sha256: Optional[str] = None,
        allow_legacy_unhashed: bool = True,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Load latest saved model artifact and metadata with pointer + pre-deserialization hash checks."""
        h_dir = self._horizon_dir(horizon)
        latest_file = h_dir / "latest.json"
        if not latest_file.exists():
            return None, None
        try:
            ptr = json.loads(latest_file.read_text(encoding="utf-8"))
            version = ptr.get("latest_version")
            if not version:
                return None, None
            ptr_sha256 = ptr.get("artifact_sha256")
            if ptr_sha256 is not None:
                meta_path = h_dir / version / "metadata.json"
                if meta_path.exists():
                    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    stored_meta_sha = raw_meta.get("artifact_sha256")
                    if stored_meta_sha is not None and ptr_sha256 != stored_meta_sha:
                        raise ArtifactIntegrityError(
                            f"latest.json SHA-256 mismatch with metadata.json for {horizon}d {version}: "
                            f"latest_ptr={ptr_sha256}, metadata={stored_meta_sha}"
                        )
            effective_expected = expected_sha256 if expected_sha256 is not None else ptr_sha256
            artifact, meta = self.load_version(
                horizon=horizon,
                version=version,
                expected_sha256=effective_expected,
                allow_legacy_unhashed=allow_legacy_unhashed,
            )
            if meta is not None:
                meta["latest_pointer_hash_status"] = (
                    "VERIFIED" if ptr_sha256 is not None else "LEGACY_POINTER_NO_HASH"
                )
            return artifact, meta
        except ArtifactIntegrityError:
            raise
        except Exception:
            return None, None

    def list_saved_horizons(self) -> List[int]:
        horizons = []
        for p in self.models_dir.glob("horizon_*d"):
            if (p / "latest.json").exists():
                try:
                    h = int(p.name.replace("horizon_", "").replace("d", ""))
                    horizons.append(h)
                except ValueError:
                    continue
        return sorted(horizons)
