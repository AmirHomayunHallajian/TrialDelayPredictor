from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import RANDOM_SEED


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_clinical_ops_data(n_rows: int = 2200, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    countries = ["USA", "Canada", "Germany", "UK", "Spain", "India", "Brazil", "Australia"]
    regions = ["North America", "Europe", "Asia-Pacific", "Latin America"]
    therapeutic_areas = ["Oncology", "Cardiology", "Neurology", "Immunology", "Rare Disease"]
    phases = ["Phase I", "Phase II", "Phase III", "Phase IV"]
    tiers = ["Tier 1", "Tier 2", "Tier 3"]

    df = pd.DataFrame({
        "site_id": [f"S{i:05d}" for i in range(1, n_rows + 1)],
        "study_id": rng.choice([f"ST{j:03d}" for j in range(1, 121)], size=n_rows),
        "country": rng.choice(countries, size=n_rows),
        "region": rng.choice(regions, size=n_rows, p=[0.35, 0.30, 0.20, 0.15]),
        "therapeutic_area": rng.choice(therapeutic_areas, size=n_rows),
        "study_phase": rng.choice(phases, size=n_rows, p=[0.15, 0.30, 0.40, 0.15]),
        "site_tier": rng.choice(tiers, size=n_rows, p=[0.25, 0.45, 0.30]),
    })
    df["study_complexity_score"] = rng.integers(30, 95, n_rows)
    df["planned_study_duration_months"] = rng.integers(6, 49, n_rows)
    df["global_enrollment_target"] = rng.integers(120, 3000, n_rows)
    df["site_experience_years"] = np.round(rng.uniform(1, 25, n_rows), 1)
    df["previous_trials_count"] = rng.integers(0, 120, n_rows)
    df["historical_enrollment_rate"] = np.round(rng.uniform(0.4, 1.4, n_rows), 3)
    df["historical_screen_failure_rate"] = np.round(rng.uniform(0.05, 0.55, n_rows), 3)
    df["historical_query_resolution_days"] = np.round(rng.uniform(2, 18, n_rows), 2)
    df["historical_protocol_deviation_rate"] = np.round(rng.uniform(0.01, 0.30, n_rows), 3)
    df["site_staff_count"] = rng.integers(4, 65, n_rows)
    df["site_turnover_rate"] = np.round(rng.uniform(0.02, 0.40, n_rows), 3)
    df["planned_activation_days"] = rng.integers(20, 160, n_rows)
    df["contract_cycle_days"] = rng.integers(10, 120, n_rows)
    df["regulatory_cycle_days"] = rng.integers(8, 140, n_rows)
    df["ethics_approval_cycle_days"] = rng.integers(7, 120, n_rows)
    df["startup_document_completion_rate"] = np.round(rng.uniform(0.45, 1.0, n_rows), 3)
    df["missing_startup_documents_count"] = rng.integers(0, 13, n_rows)
    df["site_initiation_visit_delay_days"] = rng.integers(0, 50, n_rows)
    df["site_enrollment_target"] = rng.integers(8, 180, n_rows)
    df["screening_capacity_per_month"] = np.round(rng.uniform(1, 35, n_rows), 2)
    df["expected_randomization_rate"] = np.round(rng.uniform(0.2, 0.95, n_rows), 3)
    df["competing_trials_count"] = rng.integers(0, 11, n_rows)
    df["distance_to_patient_population_score"] = np.round(rng.uniform(0.1, 1.0, n_rows), 3)
    df["recruitment_staff_availability_score"] = np.round(rng.uniform(0.1, 1.0, n_rows), 3)
    df["baseline_query_rate"] = np.round(rng.uniform(0.05, 0.8, n_rows), 3)
    df["avg_query_resolution_days_first_month"] = np.round(rng.uniform(1.0, 25.0, n_rows), 2)
    df["missing_data_rate_first_month"] = np.round(rng.uniform(0.01, 0.35, n_rows), 3)
    df["edc_adoption_score"] = np.round(rng.uniform(0.2, 1.0, n_rows), 3)
    df["data_entry_lag_days"] = np.round(rng.uniform(0.2, 18.0, n_rows), 2)
    df["monitoring_findings_count"] = rng.integers(0, 22, n_rows)
    df["staff_training_completion_rate"] = np.round(rng.uniform(0.4, 1.0, n_rows), 3)
    df["protocol_training_days_late"] = rng.integers(0, 35, n_rows)
    df["system_login_frequency"] = np.round(rng.uniform(0.5, 12.0, n_rows), 2)
    df["etmf_adoption_score"] = np.round(rng.uniform(0.2, 1.0, n_rows), 3)
    df["site_engagement_score"] = np.round(rng.uniform(0.1, 1.0, n_rows), 3)

    s_act = (-0.7 + 0.16 * df["missing_startup_documents_count"] + 0.010 * df["contract_cycle_days"] + 0.009 * df["regulatory_cycle_days"] + 0.008 * df["ethics_approval_cycle_days"] - 2.0 * df["startup_document_completion_rate"] + 0.05 * df["site_initiation_visit_delay_days"] - 1.1 * df["staff_training_completion_rate"] + rng.normal(0, 0.75, n_rows))
    s_rec = (-0.1 - 2.0 * df["historical_enrollment_rate"] - 0.10 * df["screening_capacity_per_month"] + 0.30 * df["competing_trials_count"] - 0.9 * df["recruitment_staff_availability_score"] + 1.7 * df["historical_screen_failure_rate"] + 0.02 * df["site_enrollment_target"] + rng.normal(0, 0.85, n_rows))
    s_q = (-1.0 + 3.0 * df["missing_data_rate_first_month"] + 2.1 * df["baseline_query_rate"] - 2.0 * df["edc_adoption_score"] + 0.08 * df["data_entry_lag_days"] + 0.07 * df["monitoring_findings_count"] - 0.7 * df["staff_training_completion_rate"] + rng.normal(0, 0.75, n_rows))

    df["activation_delay_risk"] = rng.binomial(1, _sigmoid(s_act))
    df["recruitment_underperformance_risk"] = rng.binomial(1, _sigmoid(s_rec))
    df["query_delay_risk"] = rng.binomial(1, _sigmoid(s_q))
    multi_flag = (df[["activation_delay_risk", "recruitment_underperformance_risk", "query_delay_risk"]].sum(axis=1) >= 2).astype(float)
    s_int = (-1.8 + 1.1 * multi_flag + 0.09 * df["monitoring_findings_count"] - 1.2 * df["site_engagement_score"] - 0.7 * df["staff_training_completion_rate"] + 0.8 * df["site_turnover_rate"] + rng.normal(0, 0.85, n_rows))
    df["intervention_needed"] = rng.binomial(1, _sigmoid(s_int))
    return df
