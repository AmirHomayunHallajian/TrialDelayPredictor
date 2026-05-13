from src.data_generation import generate_synthetic_clinical_ops_data
from src.features import engineer_features

def test_engineered_features_created():
    df = engineer_features(generate_synthetic_clinical_ops_data(200))
    for c in ["total_startup_cycle_days","document_risk_score","recruitment_capacity_gap","query_burden_score","adoption_risk_score","composite_operational_risk_score"]:
        assert c in df.columns
        assert df[c].notna().all()
