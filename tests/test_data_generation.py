from src.data_generation import generate_synthetic_clinical_ops_data
from src.config import TARGET_COLUMNS

def test_generation_basic():
    df = generate_synthetic_clinical_ops_data(500)
    assert not df.empty
    for c in TARGET_COLUMNS:
        assert c in df.columns
        assert set(df[c].unique()).issubset({0,1})
        assert df[c].nunique() == 2
