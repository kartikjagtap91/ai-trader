"""Versioned model artifact & metadata persistence using joblib + JSON."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib

from config import DATA_DIR
from core.ml.dataset_builder import FEATURE_COLUMNS, FEATURE_VERSION
from core.ml.model_comparison import ModelComparisonResult


class ModelStore:
    """Manages saved versioned ML artifacts and training metadata per horizon."""

    def __init__(self, models_dir: Optional[Path] = None):
        self.models_dir = Path(models_dir) if models_dir is not None else (DATA_DIR / "models")
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def _horizon_dir(self, horizon: int) -> Path:
        d = self.models_dir / f"horizon_{horizon}d"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save(
        self,
        result: ModelComparisonResult,
        n_stocks: int,
        n_samples: int,
        data_max_timestamp: str,
    ) -> str:
        """Save trained classifier, regressor, calibrator, and metadata; return version tag."""
        h_dir = self._horizon_dir(result.horizon)
        version = datetime.now().strftime("v%Y%m%d_%H%M%S")
        v_dir = h_dir / version
        v_dir.mkdir(parents=True, exist_ok=True)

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
        joblib.dump(artifact, v_dir / "model.joblib")

        meta = {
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
        }
        (v_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (h_dir / "latest.json").write_text(json.dumps({"latest_version": version}, indent=2), encoding="utf-8")
        return version

    def load_latest(self, horizon: int) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Load latest saved model artifact and metadata for a horizon, or (None, None)."""
        h_dir = self._horizon_dir(horizon)
        latest_file = h_dir / "latest.json"
        if not latest_file.exists():
            return None, None
        try:
            ptr = json.loads(latest_file.read_text(encoding="utf-8"))
            version = ptr.get("latest_version")
            if not version:
                return None, None
            v_dir = h_dir / version
            artifact = joblib.load(v_dir / "model.joblib")
            meta = json.loads((v_dir / "metadata.json").read_text(encoding="utf-8"))
            return artifact, meta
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
