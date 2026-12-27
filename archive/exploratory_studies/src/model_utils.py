"""Fold-local preprocessing for the predictive studies."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class FoldFeatures(BaseEstimator, TransformerMixin):
    """Recompute year/group z-scores from training players only."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        # WHAT: Learn cohort means and standard deviations from training players; WHY: prevent leakage.
        raw = [c[:-2] for c in self.columns if c.endswith("_z")]
        self.means_ = X.groupby(["draft_year", "drill_group"])[raw].mean()
        self.stds_ = X.groupby(["draft_year", "drill_group"])[raw].std().replace(0, np.nan)
        return self

    def transform(self, X):
        # WHAT: Apply training cohort statistics and leave unsupported groups missing; WHY: no invented scores.
        keys = pd.MultiIndex.from_frame(X[["draft_year", "drill_group"]])
        values = {}
        for col in self.columns:
            if col.endswith("_z"):
                raw = col[:-2]
                means = self.means_[raw].reindex(keys).to_numpy()
                stds = self.stds_[raw].reindex(keys).to_numpy()
                values[col] = (X[raw].to_numpy() - means) / stds
            else:
                values[col] = X[col].to_numpy()
        return pd.DataFrame(values, index=X.index)


def pipeline(columns, estimator):
    # WHAT: Fit z-scores, imputation and scaling within each fold; WHY: keep test players unseen.
    return Pipeline([("features", FoldFeatures(columns)),
                     ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("scaler", StandardScaler()), ("model", estimator)])
