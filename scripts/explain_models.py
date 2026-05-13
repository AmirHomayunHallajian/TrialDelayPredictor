import matplotlib.pyplot as plt
import pandas as pd
from src.config import PROCESSED_DATA_DIR, TARGET_COLUMNS, IDENTIFIER_COLUMNS, MODEL_DIR, REPORT_DIR, FIGURE_DIR
from src.modeling import load_model
from src.explainability import extract_feature_importance

if __name__ == "__main__":
    df = pd.read_csv(PROCESSED_DATA_DIR / "clinical_ops_features.csv")
    feat_cols = [c for c in df.columns if c not in TARGET_COLUMNS + IDENTIFIER_COLUMNS]
    all_imp = []
    notes = ["# Business Interpretation", "", "Synthetic data demonstration outputs.", ""]
    for t in TARGET_COLUMNS:
        m = load_model(str(MODEL_DIR / f"{t}_best_model.joblib"))
        imp = extract_feature_importance(m, df[feat_cols], df[t]).head(12)
        imp["target"] = t
        all_imp.append(imp)
        plt.figure(figsize=(7,4)); plt.barh(list(reversed(imp['feature'][:10])), list(reversed(imp['importance'][:10]))); plt.tight_layout(); plt.savefig(FIGURE_DIR / f"feature_importance_{t}.png"); plt.close()
        notes += [f"## {t}", "Top drivers suggest focused operational support at site level.", ""]
    pd.concat(all_imp).to_csv(REPORT_DIR / "feature_importance_by_target.csv", index=False)
    (REPORT_DIR / "business_interpretation.md").write_text("\n".join(notes))
    print("Explainability outputs created.")
