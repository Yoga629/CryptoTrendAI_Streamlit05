"""Model loading and inference pipeline for CryptoTrend AI (XGBoost Standalone)."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import warnings

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.feature_engineering import extract_model_features

DEFAULT_CLASS_MAP = {
    -1: "SHORT",
    0: "HOLD",
    1: "LONG",
}


class ModelLoadError(Exception):
    """Raised when model artifacts cannot be loaded or fail validation."""


class PredictionError(Exception):
    """Raised when inference fails on input features."""


@dataclass
class ModelArtifacts:
    """Container for loaded XGBoost model and preprocessing artifacts."""

    model: XGBClassifier
    imputer: Any
    label_encoder: Any
    features: list[str]
    metadata: dict[str, Any]


@dataclass
class PredictionResult:
    """Structured prediction output for the latest closed 1H candle."""

    signal: str
    raw_class: int
    confidence: float
    probabilities: dict[str, float]
    candle_timestamp: pd.Timestamp
    features_used: dict[str, float]


def load_model_artifacts(models_dir: str | Path = "models") -> ModelArtifacts:
    """Load XGBoost model, imputer, label encoder, feature list, and metadata.

    Args:
        models_dir: Directory containing the model artifacts.

    Returns:
        ModelArtifacts instance.

    Raises:
        ModelLoadError: If any artifact is missing, unreadable, or invalid.
    """
    base = Path(models_dir)
    required_files = [
        "xgboost_model.json",
        "imputer.pkl",
        "label_encoder.pkl",
        "features.pkl",
        "metadata.json",
    ]
    missing_files = [name for name in required_files if not (base / name).exists()]
    if missing_files:
        raise ModelLoadError(f"Artifact model tidak ditemukan: {missing_files}")

    try:
        model = XGBClassifier()
        model.load_model(str(base / "xgboost_model.json"))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            imputer = joblib.load(base / "imputer.pkl")
            label_encoder = joblib.load(base / "label_encoder.pkl")

        # Compatibility shim for SimpleImputer pickled with scikit-learn <= 1.6
        if not hasattr(imputer, "_fill_dtype") and hasattr(imputer, "_fit_dtype"):
            imputer._fill_dtype = imputer._fit_dtype

        features = list(joblib.load(base / "features.pkl"))
        with open(base / "metadata.json", "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except Exception as exc:
        raise ModelLoadError(f"Gagal memuat artifact model: {exc}") from exc

    if len(features) != 13:
        raise ModelLoadError(
            f"Jumlah fitur pada features.pkl harus 13, ditemukan {len(features)}."
        )

    booster_features = model.get_booster().feature_names
    if booster_features is not None and list(booster_features) != features:
        raise ModelLoadError(
            "Urutan/nama fitur pada xgboost_model.json tidak sesuai dengan features.pkl."
        )

    if not hasattr(label_encoder, "classes_") or len(label_encoder.classes_) != 3:
        raise ModelLoadError("LabelEncoder tidak valid atau jumlah kelas bukan 3.")

    return ModelArtifacts(
        model=model,
        imputer=imputer,
        label_encoder=label_encoder,
        features=features,
        metadata=metadata,
    )


def _resolve_class_name(raw_label: int, metadata: dict[str, Any]) -> str:
    """Map integer class (-1, 0, 1) to human-readable signal name."""
    meta_classes = metadata.get("classes", {})
    if str(raw_label) in meta_classes:
        return str(meta_classes[str(raw_label)])
    return DEFAULT_CLASS_MAP.get(int(raw_label), str(raw_label))


def predict_latest_candle(
    featured_df: pd.DataFrame,
    artifacts: ModelArtifacts,
) -> PredictionResult:
    """Run inference on the latest closed candle in featured_df.

    Args:
        featured_df: DataFrame containing Timestamp and all 13 engineered features.
        artifacts: Loaded ModelArtifacts.

    Returns:
        PredictionResult with signal, probabilities, confidence, and timestamp.

    Raises:
        PredictionError: If input is empty or inference fails.
    """
    if featured_df is None or featured_df.empty:
        raise PredictionError("Data fitur kosong, tidak dapat melakukan prediksi.")

    latest_row = featured_df.iloc[[-1]]
    candle_timestamp = pd.Timestamp(latest_row["Timestamp"].iloc[0])

    try:
        X_latest = extract_model_features(latest_row, artifacts.features)
        X_imputed_arr = artifacts.imputer.transform(X_latest)
        X_imputed = pd.DataFrame(
            X_imputed_arr,
            columns=artifacts.features,
            index=X_latest.index,
        )

        pred_encoded = artifacts.model.predict(X_imputed)
        proba_row = artifacts.model.predict_proba(X_imputed)[0]

        raw_class = int(
            artifacts.label_encoder.inverse_transform(
                np.asarray(pred_encoded, dtype=int)
            )[0]
        )
        signal = _resolve_class_name(raw_class, artifacts.metadata)

        # Map each encoded index -> label_encoder.classes_ -> signal name
        probabilities: dict[str, float] = {}
        for idx, orig_label in enumerate(artifacts.label_encoder.classes_):
            label_name = _resolve_class_name(int(orig_label), artifacts.metadata)
            probabilities[label_name] = float(proba_row[idx]) * 100.0

        confidence = float(max(probabilities.values()))
        features_used = {
            col: float(X_imputed[col].iloc[0]) for col in artifacts.features
        }
    except Exception as exc:
        raise PredictionError(f"Proses prediksi gagal: {exc}") from exc

    return PredictionResult(
        signal=signal,
        raw_class=raw_class,
        confidence=confidence,
        probabilities=probabilities,
        candle_timestamp=candle_timestamp,
        features_used=features_used,
    )
