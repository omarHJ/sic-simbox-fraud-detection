"""Voyager SIM-box fraud detection API."""

import os

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException

from api import db

from api.case_summaries import (
    create_alert_case_summary,
    review_alert_case_summary,
)

from api.model_registry import (
    WINDOWS,
    get_window_bundle,
    load_xgboost_registry,
)

from api.schemas import (
    PredictRequest,
    PredictResponse,
    StatusUpdate,
    SummaryGenerateRequest,
    SummaryReviewRequest,
)

from api.xai import explain_xgboost_alert


THRESHOLD = float(
    os.getenv("ALERT_THRESHOLD", "0.5")
)

BUDGET = int(
    os.getenv("DAILY_ALERT_BUDGET", "10")
)


# =========================================================
# SINGLE-MODEL LOADING (BACKWARD COMPATIBILITY)
# =========================================================

def load_model():
    """Load the original single-model checkpoint."""

    path = Path(
        os.getenv(
            "MODEL_PATH",
            "models/checkpoints/final.joblib",
        )
    )

    return joblib.load(path) if path.exists() else None


# =========================================================
# FROZEN THRESHOLD
# =========================================================

def get_model_threshold(bundle, model_name):
    """
    Read the frozen XGBoost threshold from its metadata.

    Never optimize thresholds using test predictions.
    """

    if bundle is None:
        return THRESHOLD

    if model_name.lower() != "xgboost":
        return THRESHOLD

    metadata = bundle.get("metadata", {})

    if "threshold" not in metadata:
        raise HTTPException(
            503,
            "XGBoost checkpoint is missing its "
            "frozen classification threshold.",
        )

    try:
        threshold = float(metadata["threshold"])

    except (TypeError, ValueError):
        raise HTTPException(
            503,
            "Invalid XGBoost threshold.",
        ) from None

    if (
        not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise HTTPException(
            503,
            "Invalid XGBoost threshold.",
        )

    return threshold


# =========================================================
# TRAINING-ONLY SHAP BACKGROUND
# =========================================================

def load_xai_background(bundle):
    """
    Load training observations matching one checkpoint.

    The same training file can provide reference data
    for all three observation windows.

    Validation and test rows are not allowed.
    """

    if bundle is None:
        return None

    metadata = bundle.get("metadata", {})

    model_name = str(
        metadata.get("model_name", "")
    ).lower()

    if model_name != "xgboost":
        return None

    path_text = os.getenv("XAI_TRAIN_PATH")

    if not path_text:
        return None

    path = Path(path_text)

    if not path.is_file():
        raise FileNotFoundError(
            f"SHAP training data not found: {path}"
        )

    training = pd.read_parquet(path)

    required = {
        "split",
        "window_hours",
        "is_window_complete",
    }

    feature_cols = list(bundle["feature_cols"])

    missing = (
        required | set(feature_cols)
    ) - set(training.columns)

    if missing:
        raise ValueError(
            "SHAP training data is missing columns: "
            f"{sorted(missing)}"
        )

    # Reject any file containing validation/test rows.

    if not (
        training["split"]
        .astype(str)
        .str.lower()
        .eq("train")
        .all()
    ):
        raise ValueError(
            "SHAP background must contain "
            "training rows only."
        )

    window_hours = metadata.get("window_hours")

    if window_hours not in WINDOWS:
        raise ValueError(
            "Invalid checkpoint observation window."
        )

    training = training.loc[
        training["window_hours"].eq(window_hours)
    ].copy()

    # Strict complete-window policy for 1h and 6h.

    if window_hours in (1, 6):

        if not (
            training["is_window_complete"]
            .isin([True, False])
            .all()
        ):
            raise ValueError(
                "Invalid window-completeness metadata."
            )

        training = training.loc[
            training["is_window_complete"].eq(True)
        ].copy()

    if training.empty:
        raise ValueError(
            "No eligible training observations "
            f"for the {window_hours}h window."
        )

    return training[feature_cols].copy()


# =========================================================
# MODEL SCORING
# =========================================================

def score(bundle, rows):
    """
    Score observations using one fitted checkpoint.

    The caller must pass rows matching the model window.
    """

    if bundle is None:

        if os.getenv("DEMO_MODEL") != "1":
            raise HTTPException(
                503,
                "No model loaded. Add final.joblib "
                "or set DEMO_MODEL=1.",
            )

        fake = [
            min(
                1.0,
                (row.features.get("out_contacts") or 0)
                / 50,
            )
            for row in rows
        ]

        return "DEMO (not a real model)", fake

    cols = bundle["feature_cols"]
    metadata = bundle.get("metadata", {})

    for row in rows:

        missing = [
            col for col in cols
            if col not in row.features
        ]

        if missing:
            raise HTTPException(
                422,
                f"SIM {row.sim_id} is missing "
                f"features: {missing}",
            )

        trained_window = metadata.get("window_hours")

        if (
            trained_window
            and row.window_hours != trained_window
        ):
            raise HTTPException(
                422,
                "Model was trained on the "
                f"{trained_window}h window only.",
            )

    X = pd.DataFrame(
        [row.features for row in rows]
    )[cols]

    X = (
        X.astype(float)
        .replace({None: np.nan})
    )

    probabilities = bundle[
        "pipeline"
    ].predict_proba(X)[:, 1]

    return (
        metadata.get("model_name", "model"),
        probabilities,
    )


# =========================================================
# APPLICATION STARTUP
# =========================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    db.init_db()

    # Original single-model state.
    app.state.bundle = None
    app.state.xai_background = None

    # New multi-window state.
    app.state.model_registry = None
    app.state.xai_backgrounds = {}

    model_directory = os.getenv(
        "XGBOOST_MODEL_DIR", ""
    ).strip()

    if model_directory:

        # Load and validate 1h, 6h and 24h models.
        registry = load_xgboost_registry(
            model_directory
        )

        app.state.model_registry = registry

        # Each model gets its matching training-only
        # SHAP background.
        app.state.xai_backgrounds = {
            hours: load_xai_background(bundle)
            for hours, bundle in registry.items()
        }

    else:

        # Preserve the previous single-model behavior.
        app.state.bundle = load_model()

        app.state.xai_background = (
            load_xai_background(app.state.bundle)
        )

    yield


app = FastAPI(
    title="Voyager SIM-box detection",
    lifespan=lifespan,
)


# =========================================================
# HEALTH
# =========================================================

@app.get("/health")
def health():

    loaded = (
        app.state.bundle is not None
        or app.state.model_registry is not None
    )

    return {
        "status": "ok",
        "model_loaded": loaded,
    }


# =========================================================
# MODEL ROUTING
# =========================================================

def score_by_window(rows):
    """
    Score every observation using its matching model.

    Returns:
        response_model_name
        list of prediction contexts in original row order

    Each context contains:
        row, score, bundle, model_name,
        threshold, SHAP background
    """

    registry = app.state.model_registry

    # ---------------------------------------------
    # Original single-model mode
    # ---------------------------------------------

    if registry is None:

        model_name, scores = score(
            app.state.bundle,
            rows,
        )

        threshold = get_model_threshold(
            app.state.bundle,
            model_name,
        )

        contexts = [
            (
                row,
                float(value),
                app.state.bundle,
                model_name,
                threshold,
                app.state.xai_background,
            )
            for row, value in zip(rows, scores)
        ]

        return model_name, contexts

    # ---------------------------------------------
    # New multi-window XGBoost mode
    # ---------------------------------------------

    contexts = [None] * len(rows)

    for hours in WINDOWS:

        # Identify observations belonging to this window.
        indices = [
            index
            for index, row in enumerate(rows)
            if row.window_hours == hours
        ]

        if not indices:
            continue

        bundle = get_window_bundle(
            registry,
            hours,
        )

        window_rows = [
            rows[index]
            for index in indices
        ]

        model_name, scores = score(
            bundle,
            window_rows,
        )

        threshold = get_model_threshold(
            bundle,
            model_name,
        )

        background = (
            app.state.xai_backgrounds.get(hours)
        )

        # Restore original input order.
        for index, value in zip(indices, scores):

            contexts[index] = (
                rows[index],
                float(value),
                bundle,
                model_name,
                threshold,
                background,
            )

    if any(context is None for context in contexts):
        raise HTTPException(
            503,
            "One or more observations could not be scored.",
        )

    return "xgboost", contexts


# =========================================================
# PREDICTION WITH SHAP
# =========================================================

@app.post(
    "/predict",
    response_model=PredictResponse,
)
def predict(request: PredictRequest):

    response_model_name, contexts = score_by_window(
        request.rows
    )

    predictions = []

    for (
        row,
        fraud_score,
        bundle,
        model_name,
        threshold,
        background,
    ) in contexts:

        is_alert = bool(
            fraud_score >= threshold
        )

        reasons = []
        structured_explanation = None

        if (
            is_alert
            and bundle is not None
            and model_name.lower() == "xgboost"
            and background is not None
        ):

            xai_result = explain_xgboost_alert(
                bundle=bundle,
                features=row.features,
                training_background=background,
                sim_id=row.sim_id,
                threshold=threshold,
                expected_score=fraud_score,
            )

            reasons = xai_result["reasons"]

            structured_explanation = {
                **xai_result["explanation"],

                # Preserve real identifiers and window
                # for the case-summary workflow.
                "run_id": row.run_id,
                "window_hours": row.window_hours,
            }

        item = row.model_dump(
            exclude={"features"}
        )

        item.update({
            "score": fraud_score,
            "is_alert": is_alert,
            "reasons": reasons,
        })

        if is_alert:

            db.save_alert({
                **item,
                "model_name": model_name,
                "explanation": structured_explanation,
            })

        predictions.append(item)

    return {
        "model_name": response_model_name,
        "predictions": predictions,
    }


# =========================================================
# ALERT LISTING
# =========================================================

@app.get("/alerts")
def alerts():

    used = {}
    output = []

    for alert in db.list_alerts():

        key = (
            alert["run_id"],
            alert["observation_day"],
            alert["window_hours"],
        )

        used[key] = used.get(key, 0) + 1

        if used[key] <= BUDGET:
            output.append(alert)

    return output


# =========================================================
# FRAUD REVIEW
# =========================================================

@app.patch("/alerts/{alert_id}")
def review(
    alert_id: int,
    update: StatusUpdate,
):

    if not db.set_status(
        alert_id,
        update.status,
    ):
        raise HTTPException(
            404,
            "Alert not found",
        )

    return {
        "id": alert_id,
        "status": update.status,
    }


# =========================================================
# GENERATE CASE SUMMARY
# =========================================================

@app.post("/alerts/{alert_id}/summary")
def generate_alert_summary(
    alert_id: int,
    request: SummaryGenerateRequest,
):

    alert = db.get_alert(alert_id)

    if alert is None:
        raise HTTPException(
            404,
            "Alert not found",
        )

    existing = alert.get("summary")

    if existing is not None:
        return existing

    try:
        summary = create_alert_case_summary(
            alert,
            enable_llm=request.use_llm,
        )

    except (ValueError, TypeError) as error:
        raise HTTPException(
            409,
            str(error),
        ) from None

    saved = db.save_summary_if_absent(
        alert_id,
        summary,
    )

    if not saved:

        current = db.get_alert(alert_id)

        if current is None:
            raise HTTPException(
                404,
                "Alert not found",
            )

        if current.get("summary") is None:
            raise HTTPException(
                409,
                "Summary could not be saved.",
            )

        return current["summary"]

    return summary


# =========================================================
# GET CASE SUMMARY
# =========================================================

@app.get("/alerts/{alert_id}/summary")
def get_alert_summary(alert_id: int):

    alert = db.get_alert(alert_id)

    if alert is None:
        raise HTTPException(
            404,
            "Alert not found",
        )

    summary = alert.get("summary")

    if summary is None:
        raise HTTPException(
            404,
            "No summary has been generated "
            "for this alert.",
        )

    return summary


# =========================================================
# APPROVE OR REJECT CASE SUMMARY
# =========================================================

@app.patch("/alerts/{alert_id}/summary")
def review_alert_summary(
    alert_id: int,
    request: SummaryReviewRequest,
):

    alert = db.get_alert(alert_id)

    if alert is None:
        raise HTTPException(
            404,
            "Alert not found",
        )

    existing = alert.get("summary")

    if existing is None:
        raise HTTPException(
            404,
            "No summary has been generated "
            "for this alert.",
        )

    try:
        reviewed = review_alert_case_summary(
            existing,
            decision=request.decision,
            reviewer=request.reviewer,
            notes=request.notes,
        )

    except (ValueError, TypeError) as error:
        raise HTTPException(
            409,
            str(error),
        ) from None

    saved = db.save_reviewed_summary(
        alert_id,
        reviewed,
    )

    if not saved:
        raise HTTPException(
            409,
            "Summary changed or has already "
            "been reviewed.",
        )

    return reviewed