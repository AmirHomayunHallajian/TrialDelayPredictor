from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def extract_feature_importance(pipeline, x: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    pre = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    names = pre.get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
    elif hasattr(model, "coef_"):
        vals = np.abs(model.coef_).ravel()
    else:
        perm = permutation_importance(pipeline, x, y, n_repeats=5, random_state=42)
        vals = perm.importances_mean
    df = pd.DataFrame({"feature": names, "importance": vals}).sort_values("importance", ascending=False)
    return df
