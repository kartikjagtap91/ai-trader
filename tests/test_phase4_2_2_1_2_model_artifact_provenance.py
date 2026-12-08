"""Deterministic tests for Phase 4.2.2.1.2: Model Artifact Provenance & Integrity."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime

import joblib
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor

from core.ml import model_store as ms_mod
from core.ml.model_comparison import ModelComparisonResult
from core.ml.model_store import METADATA_SCHEMA_VERSION, ArtifactIntegrityError, ModelStore
from core.provenance import compute_environment_hash, get_git_commit_info, sha256_file


def _make_dummy_comparison(horizon: int = 5) -> ModelComparisonResult:
    clf = DummyClassifier(strategy="prior").fit([[0.0], [1.0]], [0, 1])
    reg = DummyRegressor(strategy="mean").fit([[0.0], [1.0]], [0.01, -0.01])
    return ModelComparisonResult(
        horizon=horizon,
        best_model_name="Dummy",
        clf_pipeline=clf,
        reg_pipeline=reg,
        calibrator=None,
        reports=[],
        oof_downside_p20_pct=-3.5,
        reliability_score=50.0,
        unavailable_models={},
    )


def test_save_records_exact_sha256_env_and_git_info(tmp_path):
    store = ModelStore(models_dir=tmp_path / "models")
    ver = store.save(_make_dummy_comparison(5), n_stocks=10, n_samples=500, data_max_timestamp="2026-12-03")
    v_dir = store.models_dir / "horizon_5d" / ver

    expected_sha = hashlib.sha256((v_dir / "model.joblib").read_bytes()).hexdigest()
    assert sha256_file(v_dir / "model.joblib") == expected_sha

    meta = json.loads((v_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["metadata_schema_version"] == METADATA_SCHEMA_VERSION
    assert meta["artifact_sha256"] == expected_sha
    assert meta["artifact_hash_status"] == "VERIFIED"
    assert meta["historically_verified"] is True
    assert meta["train_env_hash"] == compute_environment_hash(meta["train_environment"])
    assert "git_available" in meta and "git_commit" in meta and "git_dirty" in meta


def test_unavailable_git_sets_none_without_fabricating(tmp_path, monkeypatch):
    def fake_run(*args, **kwargs):
        raise FileNotFoundError("git not installed")

    monkeypatch.setattr(subprocess, "run", fake_run)
    info = get_git_commit_info(project_root=tmp_path)
    assert info == {"git_available": False, "git_commit": None, "git_dirty": None}

    store = ModelStore(models_dir=tmp_path / "models")
    ver = store.save(_make_dummy_comparison(5), n_stocks=5, n_samples=100, data_max_timestamp="2026-12-03")
    _, meta = store.load_version(5, ver)
    assert meta["git_available"] is False
    assert meta["git_commit"] is None
    assert meta["git_dirty"] is None


def test_tampering_detected_before_joblib_load_and_propagates_through_load_latest(tmp_path, monkeypatch):
    store = ModelStore(models_dir=tmp_path / "models")
    ver = store.save(_make_dummy_comparison(5), n_stocks=5, n_samples=100, data_max_timestamp="2026-12-03")
    model_path = store.models_dir / "horizon_5d" / ver / "model.joblib"

    # Tamper with artifact bytes
    model_path.write_bytes(b"corrupted-or-tampered-bytes")

    # Prove joblib.load is NEVER invoked when verification fails
    def fail_if_called(*args, **kwargs):
        raise AssertionError("joblib.load must NOT be called on tampered artifact!")

    monkeypatch.setattr(joblib, "load", fail_if_called)

    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        store.load_version(5, ver)

    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        store.load_latest(5)


def test_expected_sha256_mismatch_fails_closed(tmp_path):
    store = ModelStore(models_dir=tmp_path / "models")
    ver = store.save(_make_dummy_comparison(5), n_stocks=5, n_samples=100, data_max_timestamp="2026-12-03")

    with pytest.raises(ArtifactIntegrityError, match="expected="):
        store.load_version(5, ver, expected_sha256="0" * 64)

    with pytest.raises(ArtifactIntegrityError, match="expected="):
        store.load_latest(5, expected_sha256="f" * 64)


def test_legacy_unhashed_model_compatibility_and_rejection(tmp_path):
    store = ModelStore(models_dir=tmp_path / "models")
    ver = store.save(_make_dummy_comparison(5), n_stocks=5, n_samples=100, data_max_timestamp="2026-12-03")
    v_dir = store.models_dir / "horizon_5d" / ver
    meta_path = v_dir / "metadata.json"

    # Simulate legacy metadata without artifact_sha256 or new provenance keys
    legacy_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for k in ("artifact_sha256", "artifact_hash_status", "historically_verified", "metadata_schema_version"):
        legacy_meta.pop(k, None)
    meta_path.write_text(json.dumps(legacy_meta, indent=2), encoding="utf-8")

    # Allowed explicitly -> loads with LEGACY_UNVERIFIED_DYNAMIC_HASH and historically_verified=False
    art, loaded_meta = store.load_version(5, ver, allow_legacy_unhashed=True)
    assert art["best_model_name"] == "Dummy"
    assert loaded_meta["artifact_hash_status"] == "LEGACY_UNVERIFIED_DYNAMIC_HASH"
    assert loaded_meta["historically_verified"] is False
    assert loaded_meta["artifact_sha256"] == sha256_file(v_dir / "model.joblib")

    # Disallowed -> fails closed
    with pytest.raises(ArtifactIntegrityError, match="allow_legacy_unhashed=False"):
        store.load_version(5, ver, allow_legacy_unhashed=False)


def test_failed_save_cleans_up_and_preserves_previous_latest(tmp_path, monkeypatch):
    store = ModelStore(models_dir=tmp_path / "models")
    ver1 = store.save(_make_dummy_comparison(5), n_stocks=5, n_samples=100, data_max_timestamp="2026-12-02")

    # Simulate failure during metadata write on second save
    orig_atomic = ms_mod._atomic_write_text

    def fail_on_meta(dest, content):
        if dest.name == "metadata.json":
            raise OSError("Simulated disk failure")
        return orig_atomic(dest, content)

    monkeypatch.setattr(ms_mod, "_atomic_write_text", fail_on_meta)
    with pytest.raises(OSError, match="Simulated disk failure"):
        store.save(_make_dummy_comparison(5), n_stocks=5, n_samples=200, data_max_timestamp="2026-12-03")

    # Previous valid latest version must remain intact and no stray dir/tmp left behind
    h_dir = store.models_dir / "horizon_5d"
    dirs = [p.name for p in h_dir.iterdir() if p.is_dir()]
    assert dirs == [ver1]
    assert list(h_dir.glob("*.tmp")) == []

    monkeypatch.setattr(ms_mod, "_atomic_write_text", orig_atomic)
    art, meta = store.load_latest(5)
    assert art is not None and meta is not None
    assert meta["version"] == ver1


def test_same_second_save_collision_prevention_and_api_compatibility(tmp_path, monkeypatch):
    store = ModelStore(models_dir=tmp_path / "models")

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 8, 15, 45, 0)

    monkeypatch.setattr(ms_mod, "datetime", FixedDatetime)
    v1 = store.save(_make_dummy_comparison(5), n_stocks=5, n_samples=100, data_max_timestamp="2026-12-02")
    v2 = store.save(_make_dummy_comparison(5), n_stocks=6, n_samples=120, data_max_timestamp="2026-12-03")

    assert v1 != v2
    assert v1 == "v20261208_154500"
    assert v2 == "v20261208_154500_001"
    assert store.list_saved_horizons() == [5]

    art, meta = store.load_latest(5)
    assert meta["version"] == v2
    assert meta["n_stocks"] == 6
    assert meta["n_samples"] == 120
    assert meta["latest_pointer_hash_status"] == "VERIFIED"


def test_latest_pointer_hash_consistency_checks(tmp_path, monkeypatch):
    store = ModelStore(models_dir=tmp_path / "models")
    ver = store.save(_make_dummy_comparison(5), n_stocks=5, n_samples=100, data_max_timestamp="2026-12-03")
    h_dir = store.models_dir / "horizon_5d"
    latest_path = h_dir / "latest.json"
    v_dir = h_dir / ver
    model_path = v_dir / "model.joblib"
    real_sha = sha256_file(model_path)

    # 1. Pointer hash matches metadata and artifact
    art, meta = store.load_latest(5)
    assert art is not None and meta is not None
    assert meta["latest_pointer_hash_status"] == "VERIFIED"
    assert meta["artifact_sha256"] == real_sha

    # 2. Pointer hash differs from metadata -> fails closed before joblib.load()
    def fail_if_called(*args, **kwargs):
        raise AssertionError("joblib.load must NOT be called when latest.json mismatches metadata!")

    monkeypatch.setattr(joblib, "load", fail_if_called)
    latest_path.write_text(json.dumps({"latest_version": ver, "artifact_sha256": "a" * 64}), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="latest.json SHA-256 mismatch"):
        store.load_latest(5)

    # 3. Pointer hash matches metadata, but actual artifact bytes differ -> fails closed before joblib.load()
    latest_path.write_text(json.dumps({"latest_version": ver, "artifact_sha256": real_sha}), encoding="utf-8")
    model_path.write_bytes(b"tampered-artifact-bytes")
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        store.load_latest(5)


def test_legacy_latest_pointer_without_hash_explicitly_labeled(tmp_path):
    store = ModelStore(models_dir=tmp_path / "models")
    ver = store.save(_make_dummy_comparison(5), n_stocks=5, n_samples=100, data_max_timestamp="2026-12-03")
    h_dir = store.models_dir / "horizon_5d"
    latest_path = h_dir / "latest.json"
    meta_path = h_dir / ver / "metadata.json"

    # Legacy latest.json without artifact_sha256 and legacy metadata without artifact_sha256
    latest_path.write_text(json.dumps({"latest_version": ver}), encoding="utf-8")
    legacy_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for k in ("artifact_sha256", "artifact_hash_status", "historically_verified", "metadata_schema_version"):
        legacy_meta.pop(k, None)
    meta_path.write_text(json.dumps(legacy_meta, indent=2), encoding="utf-8")

    art, meta = store.load_latest(5, allow_legacy_unhashed=True)
    assert art is not None and meta is not None
    assert meta["latest_pointer_hash_status"] == "LEGACY_POINTER_NO_HASH"
    assert meta["artifact_hash_status"] == "LEGACY_UNVERIFIED_DYNAMIC_HASH"
    assert meta["historically_verified"] is False
