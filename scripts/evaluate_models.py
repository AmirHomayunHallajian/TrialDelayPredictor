import matplotlib.pyplot as plt
import pandas as pd
from src.config import PROCESSED_DATA_DIR, REPORT_DIR, FIGURE_DIR, TARGET_COLUMNS

if __name__ == "__main__":
    metrics = pd.read_csv(REPORT_DIR / "model_metrics.csv")
    best = metrics.sort_values("roc_auc", ascending=False).groupby("target").head(1)
    df = pd.read_csv(PROCESSED_DATA_DIR / "clinical_ops_features.csv")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4)); plt.bar(best["target"], best["roc_auc"]); plt.xticks(rotation=25); plt.tight_layout(); plt.savefig(FIGURE_DIR / "roc_auc_comparison.png"); plt.close()
    plt.figure(figsize=(8, 4)); plt.bar(best["target"], best["f1"]); plt.xticks(rotation=25); plt.tight_layout(); plt.savefig(FIGURE_DIR / "f1_comparison.png"); plt.close()
    prev = [df[t].mean() for t in TARGET_COLUMNS]
    plt.figure(figsize=(8, 4)); plt.bar(TARGET_COLUMNS, prev); plt.xticks(rotation=25); plt.tight_layout(); plt.savefig(FIGURE_DIR / "target_prevalence.png"); plt.close()

    summary = ["# Model Performance Summary", "", "Best model per target by ROC-AUC:", ""]
    for _, r in best.iterrows():
        summary.append(f"- {r['target']}: {r['model']} (ROC-AUC={r['roc_auc']:.3f}, F1={r['f1']:.3f})")
    (REPORT_DIR / "model_performance_summary.md").write_text("\n".join(summary))
    print("Evaluation artifacts refreshed.")
