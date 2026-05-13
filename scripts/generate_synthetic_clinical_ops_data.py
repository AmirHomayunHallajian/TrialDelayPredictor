from src.data_generation import generate_synthetic_clinical_ops_data
from src.config import PROCESSED_DATA_DIR, TARGET_COLUMNS

if __name__ == "__main__":
    df = generate_synthetic_clinical_ops_data()
    out_path = PROCESSED_DATA_DIR / "clinical_ops_site_data.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path} with shape {df.shape}")
    print("Target prevalence:")
    for c in TARGET_COLUMNS:
        print(f"- {c}: {df[c].mean():.3f}")
    print(df.describe().T[["mean", "std", "min", "max"]].head(10))
