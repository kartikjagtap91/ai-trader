"""Phase 2 Multi-Stock Machine Learning Engine for AI Trader 2.0."""

from core.ml.dataset_builder import (
    FEATURE_COLUMNS,
    FEATURE_VERSION,
    HORIZONS,
    build_multi_stock_dataset,
    compute_stock_features,
)
from core.ml.model_comparison import ModelComparisonResult, train_and_compare_horizon
from core.ml.model_store import ModelStore
from core.ml.predictor import MultiStockPredictor
from core.ml.ranker import RankingConfig, rank_stocks

__all__ = [
    "FEATURE_COLUMNS",
    "FEATURE_VERSION",
    "HORIZONS",
    "ModelComparisonResult",
    "ModelStore",
    "MultiStockPredictor",
    "RankingConfig",
    "build_multi_stock_dataset",
    "compute_stock_features",
    "rank_stocks",
    "train_and_compare_horizon",
]
