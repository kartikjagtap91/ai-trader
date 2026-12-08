"""Deterministic tests for Phase 4.2.2.1.1: Shared Environment Provenance & CostConfig Foundation."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json

import pytest

from config import CostConfig
from core import provenance
from core.backtester import calculate_indian_txn_cost
from core.provenance import (
    canonical_json,
    capture_runtime_environment,
    compute_environment_hash,
    sha256_canonical,
)


def test_identical_environments_produce_identical_fingerprints_and_hashes(tmp_path, monkeypatch):
    req = tmp_path / "requirements.txt"
    req.write_text("pandas==2.2.3\n", encoding="utf-8")
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.setattr(provenance, "_extract_blas_lapack_summary", lambda: {"blas": {"name": "openblas", "version": "0.3.26", "found": True}})

    env1 = capture_runtime_environment(project_root=tmp_path)
    env2 = capture_runtime_environment(project_root=tmp_path)

    assert env1 == env2
    assert compute_environment_hash(env1) == compute_environment_hash(env2)
    assert len(compute_environment_hash(env1)) == 64


def test_missing_optional_packages_handled_safely(tmp_path, monkeypatch):
    def fake_version(name: str) -> str:
        if name == "pyarrow":
            raise importlib.metadata.PackageNotFoundError(name)
        if name == "scipy":
            raise importlib.metadata.PackageNotFoundError(name)
        return "1.0.0-mock"

    monkeypatch.setattr(importlib.metadata, "version", fake_version)
    env = capture_runtime_environment(project_root=tmp_path)
    assert env["packages"]["pyarrow"] is None
    assert env["packages"]["scipy"] is None
    assert env["packages"]["numpy"] == "1.0.0-mock"
    assert len(compute_environment_hash(env)) == 64


def test_missing_dependency_and_lock_files_represented_correctly(tmp_path):
    env = capture_runtime_environment(project_root=tmp_path)
    assert env["requirements_manifest"]["present"] is False
    assert env["requirements_manifest"]["sha256"] is None
    assert env["lockfile_present"] is False
    assert all(info["present"] is False and info["sha256"] is None for info in env["lockfiles"].values())


def test_existing_dependency_and_lockfile_sha256_values_are_correct(tmp_path):
    req = tmp_path / "requirements.txt"
    req_bytes = b"numpy==2.2.4\nscikit-learn==1.6.1\n"
    req.write_bytes(req_bytes)

    lock = tmp_path / "requirements.lock"
    lock_bytes = b"numpy==2.2.4 --hash=sha256:abc\n"
    lock.write_bytes(lock_bytes)

    env = capture_runtime_environment(project_root=tmp_path)
    assert env["requirements_manifest"]["present"] is True
    assert env["requirements_manifest"]["sha256"] == hashlib.sha256(req_bytes).hexdigest()
    assert env["lockfile_present"] is True
    assert env["lockfiles"]["requirements.lock"]["present"] is True
    assert env["lockfiles"]["requirements.lock"]["sha256"] == hashlib.sha256(lock_bytes).hexdigest()


def test_blas_unavailable_does_not_break_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "_extract_blas_lapack_summary", lambda: None)
    env = capture_runtime_environment(project_root=tmp_path)
    assert env["blas_lapack_summary"] is None
    assert len(compute_environment_hash(env)) == 64


def test_thread_env_vars_captured_without_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("KITE_API_SECRET", "super_secret_do_not_capture")

    env = capture_runtime_environment(project_root=tmp_path)
    assert env["thread_env"] == {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}
    serialized = canonical_json(env)
    assert "super_secret_do_not_capture" not in serialized
    assert "KITE_API_SECRET" not in serialized


def test_cost_config_new_fields_default_to_zero_and_compatible():
    cfg_default = CostConfig()
    assert cfg_default.stamp_duty_buy_pct == 0.0
    assert cfg_default.dp_sell_charge_inr == 0.0
    assert cfg_default.bid_ask_spread_pct == 0.0

    # Positional construction of the original 8 fields remains compatible
    cfg_pos = CostConfig(0.0003, 20.0, 0.001, 0.00025, 0.0000325, 0.000001, 0.18, 0.0005)
    assert cfg_pos == cfg_default


def test_cost_config_serialization_deterministic_and_rejects_non_finite():
    cfg1 = CostConfig(stamp_duty_buy_pct=-0.0, dp_sell_charge_inr=15.93, bid_ask_spread_pct=0.0004)
    cfg2 = CostConfig(stamp_duty_buy_pct=0.0, dp_sell_charge_inr=15.93, bid_ask_spread_pct=0.0004)

    j1 = cfg1.to_canonical_json()
    j2 = cfg2.to_canonical_json()
    assert j1 == j2
    assert sha256_canonical(cfg1.to_canonical_dict()) == sha256_canonical(cfg2.to_canonical_dict())
    parsed = json.loads(j1)
    assert list(parsed.keys()) == sorted(parsed.keys())

    with pytest.raises(ValueError, match="finite"):
        CostConfig(stamp_duty_buy_pct=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        CostConfig(bid_ask_spread_pct=float("inf"))


def test_existing_transaction_cost_calculations_unchanged():
    base_cfg = CostConfig()
    custom_new_fields = CostConfig(stamp_duty_buy_pct=0.00015, dp_sell_charge_inr=15.93, bid_ask_spread_pct=0.001)

    buy_base = calculate_indian_txn_cost(100_000.0, "BUY", base_cfg, is_delivery=True)
    sell_base = calculate_indian_txn_cost(100_000.0, "SELL", base_cfg, is_delivery=True)
    buy_custom = calculate_indian_txn_cost(100_000.0, "BUY", custom_new_fields, is_delivery=True)
    sell_custom = calculate_indian_txn_cost(100_000.0, "SELL", custom_new_fields, is_delivery=True)

    assert buy_base == buy_custom
    assert sell_base == sell_custom
