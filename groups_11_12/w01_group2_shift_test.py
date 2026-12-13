"""Group 2 (w01) - shift_test: how far can a photo be off-centre before the networks read it wrong?

Authors: Szymon, Maksymilian, Antoni
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ml_base import FASHION_LABELS, ImageAnalysis


class ShiftTest(ImageAnalysis):
    """Moves the photos to the right and checks how the accuracy of each network drops.

    Usage:
        model = ShiftTest(X_test, y_test, {"dense": dense, "cnn": cnn}).fit()
        model.results_
        model.tolerance("cnn")
        model.read("cnn", X_test[5], 3)
        model.plot()
    """

    def __init__(self, images, labels, networks, shifts=(0, 1, 2, 3, 4, 5, 6)):
        """images, labels: e.g. X_test, y_test
        networks: dict {name: network from load_network()}, at least one
        shifts: whole numbers 0-27

        Raises TypeError (not a dict / not a network) or ValueError (no networks / bad shift).
        """
        super().__init__(images, labels)
        if not isinstance(networks, dict):
            raise TypeError("networks must be a dict, e.g. {'cnn': cnn}")
        if len(networks) == 0:
            raise ValueError("networks needs at least one network")
        for network in networks.values():
            self.check_network(network)
        for s in shifts:
            if s not in range(28):
                raise ValueError(f"a shift must be a whole number 0-27, got {s}")
        self.networks = networks
        self.shifts = list(shifts)

    @staticmethod
    def shift_images(images, pixels):
        """Returns a copy of the photo(s) moved `pixels` to the right (negative = left).

        The empty columns are 0 (black), no wrap-around. Works for many photos or one photo (28, 28).
        """
        moved = np.zeros_like(images)
        if pixels > 0:
            moved[..., pixels:] = images[..., :-pixels]
        elif pixels < 0:
            moved[..., :pixels] = images[..., -pixels:]
        else:
            moved[...] = images
        return moved

    def fit(self):
        """For every shift: accuracy of every network on all moved photos -> self.results_ (DataFrame). Returns self."""
        rows = []
        for s in self.shifts:
            moved = self.shift_images(self.images, s)
            row = {"shift": s}
            for name, network in self.networks.items():
                row[name] = round(float((network.predict(moved) == self.labels).mean()), 3)
            rows.append(row)
        self.results_ = pd.DataFrame(rows).set_index("shift")
        return self

    def tolerance(self, name, min_accuracy=0.8):
        """The biggest shift where network `name` still has at least `min_accuracy`, or None.

        Raises RuntimeError before fit(), ValueError for an unknown name.
        """
        self.check_fitted()
        if name not in self.networks:
            raise ValueError(f"unknown network: {name}")
        good = self.results_.index[self.results_[name] >= min_accuracy]
        if len(good) == 0:
            return None
        return int(good.max())

    def read(self, name, image, pixels):
        """The kind name (e.g. "Sneaker") that network `name` reads in ONE photo moved by `pixels`.

        Raises RuntimeError before fit(), ValueError for an unknown name or a photo that is not (28, 28).
        """
        self.check_fitted()
        if name not in self.networks:
            raise ValueError(f"unknown network: {name}")
        if image.shape != (28, 28):
            raise ValueError("image must be ONE photo (28, 28)")
        moved = self.shift_images(image, pixels)
        label = self.networks[name].predict(moved[np.newaxis])[0]   # predict wants a batch: (1, 28, 28)
        return FASHION_LABELS[label]

    def plot(self):
        """Accuracy over the shift, one line per network. Returns the Axes. Raises RuntimeError before fit()."""
        self.check_fitted()
        ax = self.results_.plot(marker="o", figsize=(6, 3.5))
        ax.set_xlabel("pixels moved to the right")
        ax.set_ylabel("accuracy")
        ax.set_title("Accuracy of moved photos")
        return ax
