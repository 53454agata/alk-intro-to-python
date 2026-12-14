"""Group 2 (w03) - shift_test: how far off-centre can a customer's photo be before our networks fail?

Card 2 of classes 11+12. Moves the test photos to the right by 0, 1, 2, ... pixels and measures how
the accuracy of every network drops - a dense network, a CNN, and a CNN trained on moved photos.

Authors: Agata, Cristina, Zuzanna
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ml_base import FASHION_LABELS, ImageAnalysis      # NO keras here - the website has none


class ShiftTest(ImageAnalysis):
    """Measure the accuracy of one or more networks on photos moved sideways by a few pixels.

    Usage:
        model = ShiftTest(X_test, y_test, {"dense": dense, "cnn": cnn}).fit()
        model.results_                  # DataFrame: one row per shift, one column per network
        model.tolerance("cnn")          # biggest shift where the CNN still reaches 80%
        model.read("cnn", X_test[0], 3) # what the CNN reads in photo 0 moved 3 pixels right
        model.plot()                    # accuracy over the shift
    """

    def __init__(self, images, labels, networks, shifts=(0, 1, 2, 3, 4, 5, 6)):
        """Check and store the photos, the networks and the shifts.

        Args:
            images:   NumPy array (n, 28, 28), pixels 0-255 - e.g. X_test
            labels:   one label 0-9 per photo - e.g. y_test
            networks: dict {name: network from load_network()}, at least one, e.g. {"dense": dense, "cnn": cnn}
            shifts:   the moves to test, whole numbers 0-27 (pixels to the right)

        Raises:
            TypeError:  images not a NumPy array, networks not a dict, or a value that is not a network
            ValueError: labels don't match the photos, no networks, or a shift that is not a whole number 0-27
        """
        super().__init__(images, labels)
        if not isinstance(networks, dict):
            raise TypeError("networks must be a dict {name: network}, e.g. {'dense': dense, 'cnn': cnn}")
        if len(networks) == 0:
            raise ValueError("networks must contain at least one network")
        self.networks = {str(name): self.check_network(net) for name, net in networks.items()}

        shifts = list(shifts)
        if len(shifts) == 0:
            raise ValueError("shifts must contain at least one shift")
        for s in shifts:
            if isinstance(s, bool) or not isinstance(s, (int, np.integer)) or not 0 <= s <= 27:
                raise ValueError(f"every shift must be a whole number 0-27, got {s!r}")
        self.shifts = sorted(set(int(s) for s in shifts))

    @staticmethod
    def shift_images(images, pixels):
        """Move every photo `pixels` to the right (negative = left). Empty columns become 0, NO wrap-around.

        Works for ONE photo (28, 28) and for a batch (n, 28, 28) - it moves along the last axis (the columns).
        A move of 28 or more pixels gives an empty (all 0) photo.

        Raises:
            TypeError: if pixels is not a whole number
        """
        if isinstance(pixels, bool) or not isinstance(pixels, (int, np.integer)):
            raise TypeError(f"pixels must be a whole number, got {pixels!r}")
        images = np.asarray(images)
        moved = np.zeros_like(images)
        width = images.shape[-1]
        if pixels == 0:
            moved[...] = images
        elif abs(pixels) >= width:
            pass                                          # moved completely out of the photo
        elif pixels > 0:
            moved[..., pixels:] = images[..., :-pixels]
        else:
            moved[..., :pixels] = images[..., -pixels:]
        return moved

    def fit(self):
        """For every shift and every network: the accuracy on ALL photos moved right by that many pixels.

        Stores a DataFrame (index `shift`, one column per network, 3 decimals) in self.results_ and returns self.
        """
        rows = {}
        for s in self.shifts:
            moved = self.shift_images(self.images, s)
            rows[s] = {name: round(float((net.predict(moved) == self.labels).mean()), 3)
                       for name, net in self.networks.items()}
        self.results_ = pd.DataFrame.from_dict(rows, orient="index")[list(self.networks)]
        self.results_.index.name = "shift"
        return self

    def _check_name(self, name):
        if name not in self.networks:
            raise ValueError(f"unknown network {name!r} - choose one of {list(self.networks)}")

    def tolerance(self, name, min_accuracy=0.8):
        """The biggest tested shift at which network `name` still reaches `min_accuracy` (int), or None.

        Raises:
            RuntimeError: if fit() was not called
            ValueError:   unknown network name, or min_accuracy not between 0 and 1
        """
        self.check_fitted()
        self._check_name(name)
        if isinstance(min_accuracy, bool) or not isinstance(min_accuracy, (int, float)) or not 0 < min_accuracy <= 1:
            raise ValueError(f"min_accuracy must be a number in (0, 1], got {min_accuracy!r}")
        good = self.results_.index[self.results_[name] >= min_accuracy]
        return int(good.max()) if len(good) else None

    def read(self, name, image, pixels):
        """The kind NAME (e.g. "Sneaker") network `name` reads in ONE photo (28, 28) moved by `pixels`.

        Raises:
            RuntimeError: if fit() was not called
            ValueError:   unknown network name, or the photo is not (28, 28)
            TypeError:    pixels is not a whole number
        """
        self.check_fitted()
        self._check_name(name)
        image = np.asarray(image)
        if image.shape != (28, 28):
            raise ValueError(f"image must be ONE photo of shape (28, 28), got {image.shape}")
        moved = self.shift_images(image, pixels)
        return FASHION_LABELS[int(self.networks[name].predict(moved)[0])]

    def plot(self, ax=None):
        """Accuracy over the shift, one line per network. Returns the matplotlib Axes.

        Raises:
            RuntimeError: if fit() was not called
        """
        self.check_fitted()
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 3.5))
        self.results_.plot(marker="o", ax=ax)
        ax.axhline(0.1, color="gray", linestyle=":", label="guessing (10%)")
        ax.set(xlabel="shift (pixels to the right)", ylabel="accuracy on the test photos",
               title="How far off-centre can a photo be?", ylim=(0, 1))
        ax.legend()
        return ax
