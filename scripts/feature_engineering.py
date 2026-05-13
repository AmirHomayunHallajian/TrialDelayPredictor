import pandas as pd
from src.config import PROCESSED_DATA_DIR
from src.features import engineer_features

if __name__ == "__main__":
    df = pd.read_csv(PROCESSED_DATA_DIR / "clinical_ops_site_data.csv")
    out = engineer_features(df)
    out.to_csv(PROCESSED_DATA_DIR / "clinical_ops_features.csv", index=False)
    print(f"Saved features with shape {out.shape}")
