"""SHAP explanations, global and per reservation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap


def _values(model: Any, X: pd.DataFrame) -> np.ndarray:
    values = shap.TreeExplainer(model).shap_values(X)
    if isinstance(values, list):  # some versions return one array per class
        values = values[1]
    return np.asarray(values)


def global_importance(model: Any, X: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute SHAP value per feature, in log-odds."""
    importance = np.abs(_values(model, X)).mean(axis=0)
    table = pd.DataFrame({"feature": X.columns, "mean_abs_shap": importance})
    return table.sort_values("mean_abs_shap", ascending=False, ignore_index=True)


def explain_one(model: Any, row: pd.DataFrame, top: int = 6) -> pd.DataFrame:
    """The features pushing one reservation towards or away from a cancellation."""
    contributions = _values(model, row)[0]
    table = pd.DataFrame(
        {
            "feature": row.columns,
            "value": [str(v) for v in row.iloc[0].tolist()],
            "shap": contributions,
        }
    )
    order = table["shap"].abs().sort_values(ascending=False).index
    return table.loc[order].head(top).reset_index(drop=True)
