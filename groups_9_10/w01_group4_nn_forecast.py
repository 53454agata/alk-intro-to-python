"""Group 4 (w01) - Neural network sales forecasting.

Authors: Lakshita, Emaan, Paulina, Nikolas
"""
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor
from ml_base import Analysis, weekday_dummies


class NetForecaster(Analysis):
    """Compare neural network and linear regression sales forecasts.

    Usage: model = NetForecaster(train).fit(); model.score(test)
    """
    required_columns = ["revenue", "weekday"]

    def __init__(self, train, extra=("day_number",), hidden=(32,), scale_target=True, seed=0):
        super().__init__(train)
        self.extra = list(extra)
        self.hidden = hidden
        self.scale_target = scale_target
        self.seed = seed
        for column in self.extra:
            if column not in self.data.columns:
                raise ValueError(f"Missing column: {column}")

    def _features(self, days):
        """Create weekday dummy columns and additional features."""
        for column in ["weekday"] + self.extra:
            if column not in days.columns:
                raise ValueError(f"Missing column: {column}")
        return pd.concat([weekday_dummies(days), days[self.extra]], axis=1)

    def fit(self):
        """Train both models, store training MAE in GBP and return self."""
        X = self._features(self.data)
        y = self.data["revenue"]
        self.net = make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=self.hidden, max_iter=5000, random_state=self.seed))
        if self.scale_target:
            self.net = TransformedTargetRegressor(regressor=self.net, transformer=StandardScaler())
        self.net.fit(X, y)
        self.linear = LinearRegression().fit(X, y)
        self.baseline = y.mean()
        self.results_ = {
            "train_mae_net": round(np.mean(np.abs(y - self.net.predict(X)))),
            "train_mae_linear": round(np.mean(np.abs(y - self.linear.predict(X))))
        }
        return self

    def predict(self, days):
        """Return a NumPy array of neural network forecasts in GBP, including one-row inputs."""
        self.check_fitted()
        return self.net.predict(self._features(days))

    def score(self, test):
        """Return test MAE in whole GBP for network, linear model and training-mean baseline."""
        self.check_fitted()
        if "revenue" not in test.columns:
            raise ValueError("Missing column: revenue")
        X = self._features(test)
        y = test["revenue"]
        return {
            "net": round(np.mean(np.abs(y - self.net.predict(X)))),
            "linear": round(np.mean(np.abs(y - self.linear.predict(X)))),
            "baseline": round(np.mean(np.abs(y - self.baseline)))
        }

    def seed_spread(self, test, seeds=range(5)):
        """Return a Series indexed by seed containing test network MAE in GBP."""
        self.check_fitted()
        results = {}
        for seed in seeds:
            model = NetForecaster(self.data, extra=self.extra, hidden=self.hidden,
                                  scale_target=self.scale_target, seed=seed).fit()
            results[seed] = model.score(test)["net"]
        return pd.Series(results, name="MAE")
