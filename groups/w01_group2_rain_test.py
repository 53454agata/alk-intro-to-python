"""Group 2 (w01) - rain_test: is the difference in revenue between rainy and dry days real, or just luck?

A shuffle (permutation) test as a class: we compare the real difference with the differences we get
when we shuffle the "rainy" labels at random. Also gives the Welch t-test for comparison.

Authors: K., P., P.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from ml_base import Analysis


class RainTest(Analysis):
    """Shuffle test: do rainy days have a different mean revenue than dry days?

    A day is "rainy" when rain_mm >= threshold. Two-sided: it does not matter whether rain
    makes revenue go up or down.

    Usage:
        test = RainTest(daily, threshold=1.0).fit()
        test.results_          # {"rainy_days", "dry_days", "difference", "difference_pct", "p_value"}
        test.t_test()          # p-value of the t-test, for comparison
        test.is_significant()  # True / False
        test.plot()            # histogram of the shuffled differences
    """
    required_columns = ["revenue", "rain_mm"]

    def __init__(self, daily, threshold=1.0, n_shuffles=1000, seed=0):
        """
        Args:
            daily: DataFrame with the columns revenue and rain_mm (one row per day)
            threshold: mm of rain from which a day counts as rainy (>= threshold), must be >= 0
            n_shuffles: how many times the labels are shuffled, must be >= 1
            seed: seed for np.random.default_rng - the same seed gives the same p-value

        Raises:
            TypeError: daily is not a DataFrame (from Analysis)
            ValueError: a column is missing (from Analysis), threshold < 0 or n_shuffles < 1
        """
        super().__init__(daily)
        if threshold < 0:
            raise ValueError(f"threshold must be 0 or more (mm of rain), got {threshold}")
        if n_shuffles < 1:
            raise ValueError(f"n_shuffles must be at least 1, got {n_shuffles}")
        self.threshold = threshold
        self.n_shuffles = n_shuffles
        self.seed = seed
        self.shuffled_ = None

    def _groups(self):
        """(rainy revenue, dry revenue) as two NumPy arrays."""
        rainy = (self.data["rain_mm"] >= self.threshold).to_numpy()
        revenue = self.data["revenue"].to_numpy(dtype=float)
        return revenue[rainy], revenue[~rainy]

    def fit(self):
        """Run the shuffle test.

        real difference = mean revenue on rainy days - mean revenue on dry days.
        Then the rainy/dry labels are shuffled n_shuffles times and the difference is computed again
        (kept in self.shuffled_). p-value = share of shuffles at least as far from 0 as the real
        difference, in EITHER direction (two-sided).

        Stores in self.results_ the dict {"rainy_days", "dry_days", "difference" (GBP, rounded),
        "difference_pct" (% of the dry mean, 1 decimal), "p_value" (3 decimals)} and returns self.

        Raises:
            ValueError: with this threshold all days are rainy or all days are dry (nothing to compare)
        """
        labels = (self.data["rain_mm"] >= self.threshold).to_numpy()
        revenue = self.data["revenue"].to_numpy(dtype=float)
        if labels.all() or not labels.any():
            raise ValueError(f"with threshold={self.threshold} mm there are {labels.sum()} rainy days "
                             f"out of {len(labels)} - we need both rainy and dry days")

        def difference(lab):
            return revenue[lab].mean() - revenue[~lab].mean()

        real = difference(labels)
        rng = np.random.default_rng(self.seed)
        self.shuffled_ = np.array([difference(rng.permutation(labels)) for _ in range(self.n_shuffles)])
        p_value = np.mean(np.abs(self.shuffled_) >= abs(real))       # two-sided: abs() on both sides

        dry_mean = revenue[~labels].mean()
        self.results_ = {
            "rainy_days": int(labels.sum()),
            "dry_days": int((~labels).sum()),
            "difference": round(float(real)),
            "difference_pct": round(float(real / dry_mean * 100), 1),
            "p_value": round(float(p_value), 3),
        }
        return self

    def t_test(self):
        """p-value of the Welch t-test (scipy.stats.ttest_ind, equal_var=False), 3 decimals.

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        rainy, dry = self._groups()
        return round(float(stats.ttest_ind(rainy, dry, equal_var=False).pvalue), 3)

    def is_significant(self, alpha=0.05):
        """True if the shuffle-test p-value is smaller than alpha.

        Raises:
            RuntimeError: if fit() was not called
            ValueError: alpha is not between 0 and 1
        """
        self.check_fitted()
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
        return bool(self.results_["p_value"] < alpha)

    def plot(self):
        """Histogram of the shuffled differences with a red line at the real difference. Returns the Axes.

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(self.shuffled_, bins=40, color="lightgray", edgecolor="gray", label="shuffled (pure luck)")
        ax.axvline(self.results_["difference"], color="red", linewidth=2, label="real difference")
        ax.set(xlabel="rainy mean - dry mean revenue [GBP]", ylabel="number of shuffles",
               title=f"rain >= {self.threshold} mm: p = {self.results_['p_value']}")
        ax.legend()
        return ax