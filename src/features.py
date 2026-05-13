from __future__ import annotations
import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["total_startup_cycle_days"] = out["contract_cycle_days"] + out["regulatory_cycle_days"] + out["ethics_approval_cycle_days"]
    out["document_risk_score"] = out["missing_startup_documents_count"] * (1 - out["startup_document_completion_rate"]) * 10
    out["recruitment_capacity_gap"] = out["site_enrollment_target"] - (
        out["screening_capacity_per_month"] * out["planned_study_duration_months"] * out["expected_randomization_rate"]
    )
    out["query_burden_score"] = (
        3 * out["baseline_query_rate"]
        + 5 * out["missing_data_rate_first_month"]
        + 0.15 * out["data_entry_lag_days"]
        + 0.1 * out["monitoring_findings_count"]
    )
    out["adoption_risk_score"] = (
        (1 - out["edc_adoption_score"])
        + (1 - out["etmf_adoption_score"])
        + (1 / (1 + out["system_login_frequency"]))
        + (1 - out["staff_training_completion_rate"])
    )
    out["composite_operational_risk_score"] = (
        0.25 * out["document_risk_score"]
        + 0.20 * out["query_burden_score"]
        + 0.20 * out["adoption_risk_score"]
        + 0.20 * out["site_turnover_rate"]
        + 0.15 * (1 - out["site_engagement_score"])
    )
    return out
