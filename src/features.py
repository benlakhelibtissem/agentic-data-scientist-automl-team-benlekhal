"""Engineered numeric features, fitted on training folds only."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class Engineer(BaseEstimator, TransformerMixin):
    """Add log1p of skewed non-negative columns and products of numeric column pairs."""

    def __init__(self, max_pair_columns: int = 8):
        self.max_pair_columns = max_pair_columns

    def fit(self, X, y=None):
        num = X.select_dtypes("number")
        self.log_ = [c for c in num if num[c].min() >= 0 and num[c].skew() > 1]
        varied = [c for c in num if num[c].nunique() > 2]
        self.pairs_ = list(combinations(varied[: self.max_pair_columns], 2))
        return self

    def transform(self, X):
        new = {f"{c}_log": np.log1p(X[c].clip(lower=0)) for c in self.log_}
        new.update({f"{a}_x_{b}": X[a] * X[b] for a, b in self.pairs_})
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)
