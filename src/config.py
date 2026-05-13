from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUT_DATA_DIR = DATA_DIR / "outputs"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

RANDOM_SEED = 42

TARGET_COLUMNS = [
    "activation_delay_risk",
    "recruitment_underperformance_risk",
    "query_delay_risk",
    "intervention_needed",
]

IDENTIFIER_COLUMNS = ["site_id", "study_id"]

CATEGORICAL_COLUMNS = [
    "country",
    "region",
    "therapeutic_area",
    "study_phase",
    "site_tier",
]

NUMERIC_COLUMNS = [
    "study_complexity_score",
    "planned_study_duration_months",
    "global_enrollment_target",
    "site_experience_years",
    "previous_trials_count",
    "historical_enrollment_rate",
    "historical_screen_failure_rate",
    "historical_query_resolution_days",
    "historical_protocol_deviation_rate",
    "site_staff_count",
    "site_turnover_rate",
    "planned_activation_days",
    "contract_cycle_days",
    "regulatory_cycle_days",
    "ethics_approval_cycle_days",
    "startup_document_completion_rate",
    "missing_startup_documents_count",
    "site_initiation_visit_delay_days",
    "site_enrollment_target",
    "screening_capacity_per_month",
    "expected_randomization_rate",
    "competing_trials_count",
    "distance_to_patient_population_score",
    "recruitment_staff_availability_score",
    "baseline_query_rate",
    "avg_query_resolution_days_first_month",
    "missing_data_rate_first_month",
    "edc_adoption_score",
    "data_entry_lag_days",
    "monitoring_findings_count",
    "staff_training_completion_rate",
    "protocol_training_days_late",
    "system_login_frequency",
    "etmf_adoption_score",
    "site_engagement_score",
]
