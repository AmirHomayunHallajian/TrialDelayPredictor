from src.data_generation import generate_synthetic_clinical_ops_data
from src.features import engineer_features
from src.modeling import get_candidate_models, build_pipeline
from src.evaluation import evaluate_binary_model
from src.config import TARGET_COLUMNS, CATEGORICAL_COLUMNS

def test_pipeline_fit_predict():
    df = engineer_features(generate_synthetic_clinical_ops_data(300))
    feature_cols = [c for c in df.columns if c not in TARGET_COLUMNS + ["site_id","study_id"]]
    cat = [c for c in CATEGORICAL_COLUMNS if c in feature_cols]
    num = [c for c in feature_cols if c not in cat]
    model = list(get_candidate_models().items())[0]
    pipe = build_pipeline(model[0], model[1], cat, num)
    X, y = df[feature_cols], df[TARGET_COLUMNS[0]]
    pipe.fit(X, y)
    prob = pipe.predict_proba(X)[:,1]
    pred = (prob>0.5).astype(int)
    m = evaluate_binary_model(y, pred, prob)
    assert ((prob >=0) & (prob<=1)).all()
    assert "roc_auc" in m and "f1" in m
