"""Connect saved fraud alerts to verified AI case summaries."""

import math

from src.evaluation.case_summary import (
    generate_case_summary,
    review_summary,
    validate_explanation,
)

from src.evaluation.llm_client import (
    OpenRouterClient,
)


def create_alert_case_summary(
    alert: dict,
    *,
    enable_llm: bool = False,
    llm=None,
) -> dict:
    """
    Generate an evidence-verified summary for a saved alert.

    Safeguards:
    - Require an existing SHAP explanation.
    - Verify its mathematical consistency.
    - Verify that it belongs to the selected alert.
    - Never change the model's score or threshold.
    - Never automatically approve a summary.

    When enable_llm is False, a deterministic summary
    is generated without contacting an external provider.

    When enable_llm is True, OpenRouter is used unless
    an alternative callable is supplied for testing.
    """

    if not isinstance(alert, dict):
        raise TypeError("Alert must be a dictionary.")

    required = {
        "sim_id",
        "model_name",
        "score",
        "window_hours",
        "explanation",
    }

    missing = required - set(alert)

    if missing:
        raise ValueError(
            f"Alert is missing fields: {sorted(missing)}"
        )

    explanation = alert["explanation"]

    if explanation is None:
        raise ValueError(
            "This alert has no SHAP explanation. "
            "A verified explanation is required "
            "before generating a case summary."
        )

    # Validates the mathematical relationship:
    # sigmoid(base_value + sum(SHAP values)) = fraud score.
    verified = validate_explanation(explanation)

    # Prevent associating another SIM's explanation
    # with this alert.
    if verified["sim_id"] != str(alert["sim_id"]):
        raise ValueError(
            "SHAP explanation belongs to a different SIM."
        )

    if (
        verified["model_name"].casefold()
        != str(alert["model_name"]).casefold()
    ):
        raise ValueError(
            "SHAP model does not match the alert model."
        )

    try:
        alert_score = float(alert["score"])
    except (TypeError, ValueError):
        raise ValueError(
            "Alert score must be numeric."
        ) from None

    if not math.isfinite(alert_score):
        raise ValueError(
            "Alert score must be finite."
        )

    if not math.isclose(
        verified["fraud_score"],
        alert_score,
        rel_tol=1e-4,
        abs_tol=1e-5,
    ):
        raise ValueError(
            "SHAP fraud score differs from saved alert score."
        )

    if "window_hours" in verified:
        if (
            verified["window_hours"]
            != int(alert["window_hours"])
        ):
            raise ValueError(
                "SHAP observation window does not match alert."
            )

    if not verified["flagged"]:
        raise ValueError(
            "The saved SHAP explanation is not flagged."
        )

    # By default, no external LLM request is made.
    if enable_llm:
        selected_llm = (
            llm if llm is not None
            else OpenRouterClient()
        )
    else:
        if llm is not None:
            raise ValueError(
                "Set enable_llm=True to supply an LLM."
            )

        selected_llm = None

    # The existing summary generator enforces evidence
    # selection rules and starts every summary as pending.
    return generate_case_summary(
        verified,
        llm=selected_llm,
    )


def review_alert_case_summary(
    summary: dict,
    *,
    decision: str,
    reviewer: str,
    notes: str | None = None,
) -> dict:
    """
    Approve or reject a case summary.

    This reviews the summary text only.
    It does not confirm or dismiss the underlying
    SIM-box fraud alert.
    """

    return review_summary(
        summary,
        decision=decision,
        reviewer=reviewer,
        notes=notes,
    )