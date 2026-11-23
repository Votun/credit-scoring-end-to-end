from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin
from sklearn.metrics import roc_auc_score
from sklearn.utils.validation import check_is_fitted
from optbinning import OptimalBinning
import pandas as pd
import numpy as np

class BinningEstimator(BaseEstimator, TransformerMixin):
    def __init__(self, min_bin_size=0.05, max_n_bins=5):
        self.min_bin_size = min_bin_size
        self.max_n_bins = max_n_bins

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("Binning is supervised, y is required")
        if isinstance(y, pd.Series):
            y = y.reindex(X.index)
        else:
            y = pd.Series(np.asarray(y), index=X.index)
        self.bin_dict_ = {}
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        for feature in X.columns:
            dtype = "categorical" if not pd.api.types.is_numeric_dtype(X[feature]) else "numerical"
            opt_binning = OptimalBinning(name=feature,
                                         min_bin_size=self.min_bin_size,
                                         max_n_bins=self.max_n_bins,
                                         monotonic_trend="auto",
                                         dtype=dtype)
            mask = X[feature].notna()
            x_col = X.loc[mask, feature].values
            if dtype == "categorical":
                x_col = X.loc[mask, feature].astype(str).values
            y_col = y.loc[mask].values
            opt_binning.fit(x_col, y_col)
            self.bin_dict_[feature] = opt_binning
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, 'bin_dict_')
        missing = [f for f in self.bin_dict_ if f not in X.columns]
        if missing:
            raise ValueError(f"Features missing at transform time: {missing}")
        out = pd.DataFrame(index=X.index)
        for feature in self.bin_dict_:
            woe = pd.Series(np.nan, index=X.index)
            mask = X[feature].notna()
            dtype = "categorical" if not pd.api.types.is_numeric_dtype(X[feature]) else "numerical"
            if dtype == "categorical":
                woe.loc[mask] = self.bin_dict_[feature].transform(X.loc[mask, feature].astype(str).values)
            else:
                woe.loc[mask] = self.bin_dict_[feature].transform(X.loc[mask, feature].values)
            out[feature + "_woe"] = woe.fillna(0.0)
        return out

    def get_binning(self):
        check_is_fitted(self, 'bin_dict_')
        return self.bin_dict_

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'bin_dict_')
        return np.asarray([f + "_woe" for f in self.bin_dict_])


class BaseFilter(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.5, how = 'less'):
        self.threshold = threshold
        self.how = how
        self.step = None

    def _validate_X(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                f"{self.__class__.__name__} requires a pandas DataFrame, "
                f"got {type(X).__name__}."
            )
        return X

    def _compute_scores(self, X, y=None):
        """Return a pd.Series of per-feature scores (indexed like X.columns)."""
        raise NotImplementedError

    def fit(self, X, y=None):
        X = self._validate_X(X)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        scores = self._compute_scores(X, y)
        self.report_ = scores
        if self.how == 'less':
            self.support_ = np.asarray(scores <= self.threshold, dtype=bool)
        else:
            self.support_ = np.asarray(scores >= self.threshold, dtype=bool)
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = self._validate_X(X)
        return X.loc[:, self.get_feature_names_out(input_features=X.columns)]


    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        if input_features is not None:
            input_features = np.asarray(input_features, dtype=object)
            if not np.array_equal(input_features, self.feature_names_in_):
                raise ValueError(
                    "input_features should match the features seen during fit."
                )
        return self.feature_names_in_[self.support_]

    def get_support(self, indices=False):
        check_is_fitted(self)
        return np.flatnonzero(self.support_) if indices else self.support_

    def get_report(self):
        check_is_fitted(self)
        res = pd.DataFrame(index=self.feature_names_in_)
        res.index.name = 'feature'
        res['kept'] = False
        res.loc[self.get_feature_names_out(), 'kept'] = True
        res[self.step + ' value'] = self.report_

        dropped = ~res['kept']
        res.loc[dropped, 'step'] = self.step#'Покрытие (пропуски)'
        res.loc[dropped, 'metric'] = '%'
        res.loc[dropped, 'threshold'] = self.threshold
        if self.how == 'less':
            res.loc[dropped, 'reason'] = res.loc[dropped, self.step + ' value'].astype(str) + ' > ' + str(self.threshold)
        else:
            res.loc[dropped, 'reason'] = res.loc[dropped, self.step + ' value'].astype(str) + ' < ' + str(self.threshold)
        return res.reset_index()

class NanFilter(BaseFilter):
    def __init__(self, threshold=0.5, how='less'):
        self.threshold = threshold
        self.step = 'Покрытие (пропуски)'
        self.how = how


    def _compute_scores(self, X, y=None):
        na_rates = X.isna().mean()
        return na_rates


class GiniFilter(BaseFilter):
    def __init__(self, threshold=0.1, how='more'):
        self.threshold = threshold
        self.step = 'Джини'
        self.how = how


    def _compute_scores(self, X, y=None):
        return np.asarray([2*roc_auc_score(y, -X[factor]) - 1 for factor in X.columns])

class IvFilter(BaseFilter):
    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.step = 'Information Value'

    def _compute_report(self, X, y=None):
        pass