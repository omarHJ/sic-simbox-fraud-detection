"""Load and validate the three Voyager XGBoost checkpoints."""

import math
from pathlib import Path

import joblib


WINDOWS = (1, 6, 24)


def load_xgboost_registry(model_dir):
    """
    Load the trained XGBoost pipeline for each window.

    Each checkpoint must contain:
    - A fitted prediction pipeline.
    - The expected 16 input features.
    - The correct model name and window metadata.
    - A valid frozen threshold.

    Does not retrain models or change thresholds.
    """

    directory = Path(model_dir)

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Model directory not found: {directory}"
        )

    registry = {}
    reference_features = None

    for hours in WINDOWS:
        path = directory / f"xgboost_{hours}h.joblib"

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {hours}h XGBoost checkpoint: {path}"
            )

        bundle = joblib.load(path)

        if not isinstance(bundle, dict):
            raise ValueError(
                f"Invalid {hours}h checkpoint bundle."
            )

        pipeline = bundle.get("pipeline")
        features = bundle.get("feature_cols")
        metadata = bundle.get("metadata")

        if not callable(getattr(pipeline, "predict_proba", None)):
            raise ValueError(
                f"The {hours}h checkpoint has no prediction pipeline."
            )

        if (
            not isinstance(features, list)
            or len(features) != 16
            or not all(
                isinstance(name, str) and name
                for name in features
            )
            or len(set(features)) != 16
        ):
            raise ValueError(
                f"The {hours}h checkpoint has invalid features."
            )

        if not isinstance(metadata, dict):
            raise ValueError(
                f"The {hours}h checkpoint has invalid metadata."
            )

        if str(metadata.get("model_name", "")).lower() != "xgboost":
            raise ValueError(
                f"The {hours}h checkpoint is not XGBoost."
            )

        if metadata.get("window_hours") != hours:
            raise ValueError(
                f"The {hours}h checkpoint has incorrect window metadata."
            )

        try:
            threshold = float(metadata["threshold"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(
                f"The {hours}h checkpoint is missing a valid threshold."
            ) from None

        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(
                f"The {hours}h checkpoint has an invalid threshold."
            )

        if reference_features is None:
            reference_features = features
        elif features != reference_features:
            raise ValueError(
                f"The {hours}h checkpoint uses a different feature order."
            )

        registry[hours] = bundle

    return registry


def get_window_bundle(registry, window_hours):
    """Select the trained model matching an observation window."""

    if window_hours not in WINDOWS:
        raise ValueError(
            f"Unsupported observation window: {window_hours}"
        )

    if window_hours not in registry:
        raise ValueError(
            f"No model loaded for the {window_hours}h window."
        )

    return registry[window_hours]