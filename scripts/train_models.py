from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import PROCESSED_DATA_DIR, MODEL_DIR, REPORT_DIR, TARGET_COLUMNS, IDENTIFIER_COLUMNS, CATEGORICAL_COLUMNS, RANDOM_SEED
from src.modeling import get_candidate_models, build_pipeline, save_model
from src.evaluation import evaluate_binary_model

if __name__ == "__main__":
    df = pd.read_csv(PROCESSED_DATA_DIR / "clinical_ops_features.csv")
    feature_cols = [c for c in df.columns if c not in TARGET_COLUMNS + IDENTIFIER_COLUMNS]
    cat_cols = [c for c in CATEGORICAL_COLUMNS if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    rows = []
    md = ["# Model Performance Summary", ""]
    for target in TARGET_COLUMNS:
        X = df[feature_cols]
        y = df[target]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=RANDOM_SEED, stratify=y)
        best_auc, best_name, best_pipe, best_metrics = -1, "", None, None
        for name, est in get_candidate_models(RANDOM_SEED).items():
            pipe = build_pipeline(name, est, cat_cols, num_cols)
            pipe.fit(X_train, y_train)
            prob = pipe.predict_proba(X_test)[:, 1]
            pred = (prob >= 0.5).astype(int)
            metrics = evaluate_binary_model(y_test, pred, prob)
            metrics.update({"target": target, "model": name})
            rows.append(metrics)
            if metrics["roc_auc"] > best_auc:
                best_auc, best_name, best_pipe, best_metrics = metrics["roc_auc"], name, pipe, metrics
        save_model(best_pipe, str(MODEL_DIR / f"{target}_best_model.joblib"))
        md += [f"## {target}", f"Best model: **{best_name}**", f"ROC-AUC: {best_metrics['roc_auc']:.3f} | F1: {best_metrics['f1']:.3f}", ""]
    metrics_df = pd.DataFrame(rows)
    REPORT_DIR.mkdir(exist_ok=True, parents=True)
    metrics_df.to_csv(REPORT_DIR / "model_metrics.csv", index=False)
    Path(REPORT_DIR / "model_performance_summary.md").write_text("\n".join(md))
    print("Training complete.")
