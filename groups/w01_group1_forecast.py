"""Group 1 (w01) - forecast: can we forecast tomorrow's sales from the weekday (and the weather)?

Authors: Ege, Filip, Mati (Mateusz)
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from ml_base import WEEKDAYS, Analysis, weekday_dummies


class SalesForecaster(Analysis):
    """Forecast the daily revenue with a linear regression on the weekday + optional extra columns.

    The weekday becomes 0/1 columns (Monday = reference day) with weekday_dummies(), so the model
    can predict any table - also ONE single day.

    Usage:
        train, test = time_split(daily)
        model = SalesForecaster(train, extra=["temp_mean", "rain_mm"]).fit()
        model.coefficients()        # GBP per weekday / per extra unit, "intercept" first
        model.score(test)           # mean absolute error on days the model has never seen
        model.predict(test)         # NumPy array of predicted revenue

    Args:
        train: DataFrame with at least the columns revenue, weekday and every column in `extra`
        extra: list of more columns to use as features, e.g. ["temp_mean", "rain_mm"]; None = []

    Raises:
        TypeError:  train is not a DataFrame (from Analysis)
        ValueError: revenue / weekday or a column of `extra` is missing
    """
    required_columns = ["revenue", "weekday"]

    def __init__(self, train, extra=None):
        super().__init__(train)                                   # checks the table + makes a copy - FIRST
        self.extra = [] if extra is None else list(extra)
        missing = [c for c in self.extra if c not in self.data.columns]
        if missing:
            raise ValueError(f"extra columns {missing} are not in the table")

    def _features(self, days):
        """X for the model: weekday 0/1 columns + the extra columns (always the same columns, in the same order)."""
        return pd.concat([weekday_dummies(days), days[self.extra]], axis=1)

    def fit(self):
        """Fit a LinearRegression of revenue on the weekday dummies + the extra columns.

        Stores in self.results_ a Series of the coefficients, "intercept" first,
        and in self.train_mean_ the mean training revenue (for the baseline). Returns self.
        """
        X = self._features(self.data)
        self.model_ = LinearRegression().fit(X, self.data["revenue"])
        self.train_mean_ = self.data["revenue"].mean()
        self.results_ = pd.Series([self.model_.intercept_, *self.model_.coef_],
                                  index=["intercept", *X.columns])
        return self

    def predict(self, days):
        """Predicted revenue (GBP) for every row of `days` - works for one single day too.

        Args:
            days: DataFrame with the column weekday and the extra columns

        Returns:
            NumPy array, one number per row

        Raises:
            RuntimeError: fit() was not called
            ValueError:   a needed column is missing or a weekday is not a real weekday name
        """
        self.check_fitted()
        if not isinstance(days, pd.DataFrame):
            raise TypeError("days must be a pandas DataFrame")
        missing = [c for c in ["weekday", *self.extra] if c not in days.columns]
        if missing:
            raise ValueError(f"days is missing the columns {missing}")
        wrong = set(days["weekday"]) - set(WEEKDAYS)
        if wrong:
            raise ValueError(f"unknown weekday(s) {sorted(wrong)} - use 'Monday', 'Tuesday', ...")
        return self.model_.predict(self._features(days))

    def score(self, test):
        """Mean absolute error (MAE) on a table with revenue, rounded to whole GBP.

        Raises:
            RuntimeError: fit() was not called
            ValueError:   revenue (or another needed column) is missing
        """
        self.check_fitted()
        if "revenue" not in test.columns:
            raise ValueError("test needs the column revenue")
        return round(float(np.mean(np.abs(test["revenue"] - self.predict(test)))))

    def baseline_score(self, test):
        """MAE of the baseline 'always the training mean', rounded to whole GBP - every model must beat it.

        Raises:
            RuntimeError: fit() was not called
        """
        self.check_fitted()
        return round(float(np.mean(np.abs(test["revenue"] - self.train_mean_))))

    def coefficients(self):
        """self.results_ rounded to 0 decimals: GBP per weekday (vs Monday) / per unit of each extra column.

        Raises:
            RuntimeError: fit() was not called
        """
        self.check_fitted()
        return self.results_.round(0)
