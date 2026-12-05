"""SHAP explanations for a fitted model pipeline (AI course)."""

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression


def _positive_class_values(raw):
    """Return the positive-class SHAP values as a (samples, features) array.

    Depending on the SHAP version and model, the explainer returns a list of
    arrays, a 3-D array (samples, features, classes) or a plain 2-D array.
    """
    if isinstance(raw, list):
        return np.asarray(raw[1])
    raw = np.asarray(raw)
    return raw[:, :, 1] if raw.ndim == 3 else raw


def compute_shap_importance(pipeline, X_background, X_explain):
    """Mean absolute SHAP value of every gene the pipeline selected.

    Args:
        pipeline: fitted pipeline (imputer -> selector -> [scaler] -> classifier).
        X_background: training features, used by the linear explainer.
        X_explain: held-out features to explain.

    Returns:
        pandas Series (gene -> importance), sorted from most to least important.
    """
    preprocessing = pipeline[:-1]
    classifier = pipeline.named_steps["classifier"]
    selected = pipeline.named_steps["feature_selection"].get_support()
    gene_names = X_explain.columns[selected]

    background = preprocessing.transform(X_background)
    explained = preprocessing.transform(X_explain)

    if isinstance(classifier, LogisticRegression):
        explainer = shap.LinearExplainer(classifier, background)
    else:
        explainer = shap.TreeExplainer(classifier)

    values = _positive_class_values(explainer.shap_values(explained))
    importance = np.abs(values).mean(axis=0)
    return pd.Series(importance, index=gene_names).sort_values(ascending=False)