import numpy as np
import pandas as pd
from src.config import PROCESSED_DATA_DIR, OUTPUT_DATA_DIR, TARGET_COLUMNS, MODEL_DIR
from src.modeling import load_model

if __name__ == "__main__":
    df = pd.read_csv(PROCESSED_DATA_DIR / "clinical_ops_features.csv")
    feature_cols = [c for c in df.columns if c not in TARGET_COLUMNS + ["site_id", "study_id"]]
    proba_cols = {}
    for t in TARGET_COLUMNS:
        model = load_model(str(MODEL_DIR / f"{t}_best_model.joblib"))
        proba_cols[t.replace("_risk", "_probability").replace("intervention_needed", "intervention_probability")] = model.predict_proba(df[feature_cols])[:, 1]
    out = df[["site_id", "study_id", "country", "region", "therapeutic_area", "study_phase"]].copy()
    for k,v in proba_cols.items(): out[k]=v
    out["overall_risk_score"] = out[[c for c in out.columns if c.endswith("probability")]].mean(axis=1)
    out["risk_segment"] = pd.cut(out["overall_risk_score"], bins=[-0.01,0.35,0.65,1.01], labels=["Low Risk","Medium Risk","High Risk"])
    OUTPUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_DATA_DIR / "site_risk_scores.csv", index=False)
    study = out.groupby("study_id").agg(number_of_sites=("site_id","count"), high_risk_sites=("risk_segment", lambda s: int((s=="High Risk").sum())), mean_activation_delay_probability=("activation_delay_probability","mean"), mean_recruitment_underperformance_probability=("recruitment_underperformance_probability","mean"), mean_query_delay_probability=("query_delay_probability","mean"), mean_intervention_probability=("intervention_probability","mean"), mean_overall_risk_score=("overall_risk_score","mean")).reset_index()
    study.to_csv(OUTPUT_DATA_DIR / "study_risk_summary.csv", index=False)
    country = out.groupby("country").agg(number_of_sites=("site_id","count"), high_risk_sites=("risk_segment", lambda s: int((s=="High Risk").sum())), mean_overall_risk_score=("overall_risk_score","mean"), mean_activation_delay_probability=("activation_delay_probability","mean"), mean_recruitment_underperformance_probability=("recruitment_underperformance_probability","mean"), mean_query_delay_probability=("query_delay_probability","mean")).reset_index()
    country.to_csv(OUTPUT_DATA_DIR / "country_risk_summary.csv", index=False)
    top = out.sort_values(["intervention_probability","overall_risk_score"], ascending=False).head(100).copy()
    top.insert(0,"rank", np.arange(1,len(top)+1))
    def rec(r):
        probs=[r.activation_delay_probability,r.recruitment_underperformance_probability,r.query_delay_probability,r.intervention_probability]
        labels=["Start-up support","Recruitment support","Data-quality support","Site engagement intervention"]
        return labels[int(np.argmax(probs))] if max(probs)>0.5 else "General monitoring"
    top["recommended_action"]=top.apply(rec, axis=1)
    top[["rank","site_id","study_id","country","therapeutic_area","risk_segment","activation_delay_probability","recruitment_underperformance_probability","query_delay_probability","intervention_probability","recommended_action"]].to_csv(OUTPUT_DATA_DIR / "intervention_priority_list.csv", index=False)
    print("Dashboard outputs created.")
