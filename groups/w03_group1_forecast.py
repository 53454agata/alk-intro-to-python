"""Group 1 (w03) - Forecast: Forecast daily revenue from the weekday and optional extra columns using a linear regression.

Authors: Paweł Żabka, Wiktor Tarchalski, Jan Rutkowski, Wiktor Zeszut, Maciej Łukasiak
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from ml_base import Analysis, weekday_dummies


class SalesForecaster(Analysis):
    """Forecast daily revenue from the weekday and optional extra columns using a linear regression.

    Usage:
        train, test = time_split(daily)
        model = SalesForecaster(train, extra=["temp_mean", "rain_mm"]).fit()
        model.predict(days)       # NumPy array of predicted revenue
        model.score(test)         # MAE on the test table, whole GBP
        model.coefficients()      # fitted coefficients, rounded to 0 decimals
    """
    required_columns = ["revenue", "weekday"]

    def __init__(self, train, extra=None):
        """Store the training table and the extra columns (None means []).
        Raises ValueError if a required or extra column is not in the table."""
        super().__init__(train)
        self.extra = list(extra) if extra is not None else []
        missing = [c for c in self.extra if c not in self.data.columns]
        if missing:
            raise ValueError(f"data is missing the columns {missing}")
        self.model_ = None

    def _features(self, data):
        """Build the X matrix: weekday dummies + the extra columns."""
        return pd.concat([weekday_dummies(data), data[self.extra]], axis=1)

    def fit(self):
        """Fit a LinearRegression of revenue on weekday dummies plus the extra columns.
        Stores the coefficients (intercept first) in self.results_ and returns self."""
        X = self._features(self.data)
        y = self.data["revenue"]
        self.model_ = LinearRegression().fit(X, y)
        self.results_ = pd.Series([self.model_.intercept_, *self.model_.coef_],
                                   index=["intercept", *X.columns])
        return self

    def predict(self, days):
        """Return a NumPy array of predicted revenue for a DataFrame with weekday
        and the extra columns. Must work for a single day."""
        self.check_fitted()
        X = self._features(days)
        return self.model_.predict(X)

    def score(self, test):
        """Return the mean absolute error (MAE) on a table with revenue, rounded to whole GBP."""
        self.check_fitted()
        predicted = self.predict(test)
        return round(float(np.mean(np.abs(test["revenue"].to_numpy() - predicted))))

    def coefficients(self):
        """Return self.results_ rounded to 0 decimals."""
        self.check_fitted()
        return self.results_.round(0)
