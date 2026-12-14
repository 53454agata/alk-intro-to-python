"""Group 6 (w03) - network_menu: which network is good enough, and the cheapest one for our free server.

Authors: Hubert, Malcolm
"""
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ml_base import FASHION_LABELS, ImageAnalysis, show_image      # NO keras here - the website has none


class NetworkMenu(ImageAnalysis):
    """A menu of trained networks: size, accuracy and speed side by side, and which one is cheapest.

    Usage:
        menu = NetworkMenu(X_test, y_test, {"dense16": net_a, "cnn8": net_b}).fit()
        menu.results_              # the menu table, sorted by weights
        menu.cheapest(0.85)         # name of the smallest network with at least 85% accuracy
        menu.accuracy_per_kind()    # accuracy of every network on every kind
        menu.plot()                 # accuracy over the number of weights
    """

    # ------------------------------------------------------------------ STAND-IN (Hubert's part)
    # __init__ and fit() below are a working stand-in written so the three methods further down could be
    # tested. Hubert's version replaces them; the rest of the class only needs self.networks and self.results_.

    def __init__(self, images, labels, networks):
        """Store the photos and the networks.

        Args:
            images: NumPy array (number of photos, 28, 28)
            labels: NumPy array of labels 0-9
            networks: dict {name: network from load_network()}, at least 2

        Raises:
            TypeError: if a network is not a loaded network
            ValueError: if fewer than 2 networks are given
        """
        super().__init__(images, labels)
        if not isinstance(networks, dict):
            raise TypeError("networks must be a dict {name: network}")
        if len(networks) < 2:
            raise ValueError("a menu needs at least 2 networks")
        self.networks = {name: self.check_network(network) for name, network in networks.items()}

    def fit(self):
        """Read all photos with every network and time it. Stores the menu table in self.results_ and returns self.

        Columns: weights, file_kb, accuracy (3 decimals), ms_per_1000 (milliseconds per 1,000 photos).
        Sorted by weights.
        """
        rows = {}
        for name, network in self.networks.items():
            start = time.perf_counter()
            read = network.predict(self.images)
            seconds = time.perf_counter() - start
            rows[name] = {
                "weights": network.n_params,
                "file_kb": network.file_kb,
                "accuracy": round(float((read == self.labels).mean()), 3),
                "ms_per_1000": round(1_000_000 * seconds / len(self.images), 1),
            }
        table = pd.DataFrame(rows).T.astype({"weights": int, "file_kb": int})
        self.results_ = table.sort_values("weights")
        return self

    # ------------------------------------------------------------------ Malcolm's part

    def _exact_accuracy(self):
        """Accuracy of every network, NOT rounded (counted once, then kept).

        The menu table rounds to 3 decimals, which can lift 84.95% to 85.0%. Comparing a bar with the
        rounded number would let a network that is just below the bar pass, so cheapest() uses this instead.
        """
        if getattr(self, "_exact_", None) is None:
            self._exact_ = pd.Series({name: float((network.predict(self.images) == self.labels).mean())
                                      for name, network in self.networks.items()})
        return self._exact_

    def cheapest(self, min_accuracy):
        """Name of the network with the fewest weights that reaches min_accuracy, or None.

        The exact (not rounded) accuracy is compared with min_accuracy.

        Args:
            min_accuracy: the accuracy the shop asks for, e.g. 0.85

        Returns:
            str or None: the network's name, None if no network reaches min_accuracy

        Raises:
            RuntimeError: if fit() was not called
            ValueError: if min_accuracy is not in (0, 1]
        """
        self.check_fitted()
        if not 0 < min_accuracy <= 1:
            raise ValueError("min_accuracy must be in (0, 1]")
        exact = self._exact_accuracy().reindex(self.results_.index)
        good = self.results_[exact >= min_accuracy]
        if good.empty:
            return None
        return good["weights"].idxmin()

    def accuracy_per_kind(self):
        """Accuracy of every network on every kind of clothing.

        Returns:
            DataFrame: rows = the 10 kind names, columns = the networks (smallest first),
            values = the share of that kind's photos the network reads right (3 decimals).

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        kinds = np.array(FASHION_LABELS)[self.labels]             # the real kind name of every photo
        table = {}
        for name, network in self.networks.items():
            right = network.predict(self.images) == self.labels   # True/False for every photo
            table[name] = pd.Series(right).groupby(kinds).mean().round(3)
        return pd.DataFrame(table)[list(self.results_.index)]     # columns in the order of results_

    def plot(self):
        """Accuracy over the number of weights (log x axis), one labelled point per network.

        Returns:
            matplotlib Axes

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(self.results_["weights"], self.results_["accuracy"])
        for name, row in self.results_.iterrows():
            ax.annotate(name, (row["weights"], row["accuracy"]), textcoords="offset points", xytext=(6, 6))
        ax.set_xscale("log")
        ax.set_xlabel("Weights (log scale)")
        ax.set_ylabel("Accuracy on the test photos")
        ax.set_title("Is bigger better?")
        return ax
