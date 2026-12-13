"""Group 3 (w03) - cnn_explainer: where in the photo does the CNN look?

Authors: Jarosław, Jan, Mikołaj
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ml_base import FASHION_LABELS, ImageAnalysis, show_image      # NO keras here - the website has none


class CNNExplainer(ImageAnalysis):
    """Cover squares of a photo and see where the CNN was looking.

    Usage:
        model = CNNExplainer(X_test, y_test, network).fit()
        model.hot_squares("Sneaker")
        model.plot(0)
    """

    def __init__(self, images, labels, network, patch=4, per_kind=20):
        super().__init__(images, labels)               # checks the photos and stores copies
        self.network = self.check_network(network)
        if patch not in (1, 2, 4, 7, 14):              # these are the divisors of 28
            raise ValueError("patch must divide 28: 1, 2, 4, 7 or 14")
        if not any(layer["kind"] == "Conv2D" for layer in network.layers):
            raise ValueError("this network has no Conv2D layer - use the CNN")
        self.patch = patch
        self.per_kind = per_kind

    def importance(self, index):
        """How much the probability of the REAL kind drops when we cover each square.

        Returns a 2-D array, shape (28/patch, 28/patch). A big number = that square mattered.
        """
        if not 0 <= index < len(self.images):
            raise ValueError(f"index must be between 0 and {len(self.images) - 1}")

        photo = self.images[index]
        real = int(self.labels[index])
        before = float(self.network.predict_proba(photo)[0, real])

        patch = self.patch
        n_side = 28 // patch                          # 7 when patch is 4
        n_squares = n_side * n_side                   # 49 covered copies, one predict_proba call
        covered = np.repeat(photo[np.newaxis], n_squares, axis=0)
        for k in range(n_squares):
            row, col = divmod(k, n_side)
            covered[k, row * patch:(row + 1) * patch, col * patch:(col + 1) * patch] = 0

        after = self.network.predict_proba(covered)[:, real]
        return (before - after).reshape(n_side, n_side)

    def fit(self):
        """Read every photo, then average the importance maps of the first per_kind photos of each kind."""
        self.predictions_ = self.network.predict(self.images)

        buckets = {name: [] for name in FASHION_LABELS}
        for i, label in enumerate(self.labels):
            name = FASHION_LABELS[int(label)]
            if len(buckets[name]) < self.per_kind:
                buckets[name].append(self.importance(i))

        self.results_ = {}
        for name, maps in buckets.items():
            if maps:                                    # skip a kind if we have no photo of it
                self.results_[name] = np.mean(maps, axis=0)
        return self

    def hot_squares(self, name, k=3):
        """The k squares that matter most for this kind (from the average map)."""
        self.check_fitted()
        if name not in self.results_:
            raise ValueError(f"unknown kind {name!r} - use one of {list(self.results_)}")
        a_map = self.results_[name]
        # argsort is smallest-first, so we flip it
        order = np.argsort(a_map, axis=None)[::-1][:k]
        rows = []
        for rank in order:
            row, col = np.unravel_index(int(rank), a_map.shape)
            rows.append({"row": int(row), "col": int(col),
                         "importance": round(float(a_map[row, col]), 3)})
        return pd.DataFrame(rows)

    def mistakes(self):
        """Indices of the photos the network got wrong."""
        self.check_fitted()
        return np.flatnonzero(self.predictions_ != self.labels)

    def feature_maps(self, index):
        """What the first Conv2D layer outputs for one photo: shape (26, 26, 16)."""
        self.check_fitted()
        if not 0 <= index < len(self.images):
            raise ValueError(f"index must be between 0 and {len(self.images) - 1}")
        layer = 0
        for i, info in enumerate(self.network.layers):
            if info["kind"] == "Conv2D":
                layer = i
                break
        return self.network.layer_output(self.images[index], layer)[0]

    def plot(self, index):
        """Three pictures: the photo, its importance map, the average map of its kind.

        The photo has a 0–6 scale and red boxes on its own 3 strongest squares.
        """
        self.check_fitted()
        if not 0 <= index < len(self.images):
            raise ValueError(f"index must be between 0 and {len(self.images) - 1}")

        kind = FASHION_LABELS[int(self.labels[index])]
        read = FASHION_LABELS[int(self.predictions_[index])]
        this_map = self.importance(index)
        fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.2))
        show_image(self.images[index], ax=axes[0], title=f"real: {kind}\nread: {read}")
        add_square_scale(axes[0], 28 // self.patch, self.patch)
        for row, col in top_squares(this_map, 3):
            draw_square(axes[0], row, col, self.patch)

        axes[1].imshow(this_map, cmap="Reds", vmin=0)
        axes[1].set_title("this photo")
        add_square_scale(axes[1], this_map.shape[0], 1)
        for row, col in top_squares(this_map, 3):
            draw_square(axes[1], row, col, 1)

        axes[2].imshow(self.results_[kind], cmap="Reds", vmin=0)
        axes[2].set_title(f"average {kind}")
        add_square_scale(axes[2], self.results_[kind].shape[0], 1)
        fig.tight_layout()
        return fig


def add_square_scale(ax, n_side, patch):
    """Label the squares 0, 1, 2, … so a row/col from the table can be counted on the picture."""
    centers = [i * patch + (patch - 1) / 2 for i in range(n_side)]
    ax.set_xticks(centers)
    ax.set_yticks(centers)
    ax.set_xticklabels([str(i) for i in range(n_side)])
    ax.set_yticklabels([str(i) for i in range(n_side)])
    ax.tick_params(length=0, labelsize=8)
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    for i in range(n_side + 1):
        pos = i * patch - 0.5
        ax.axhline(pos, color="0.35", linewidth=0.4)
        ax.axvline(pos, color="0.35", linewidth=0.4)
    ax.set_xlim(-0.5, n_side * patch - 0.5)
    ax.set_ylim(n_side * patch - 0.5, -0.5)


def top_squares(a_map, k=3):
    """The (row, col) of the k biggest values. Row 0 is the top."""
    order = np.argsort(a_map, axis=None)[::-1][:k]
    return [tuple(int(v) for v in np.unravel_index(int(rank), a_map.shape)) for rank in order]


def draw_square(ax, row, col, patch):
    ax.add_patch(plt.Rectangle((col * patch - 0.5, row * patch - 0.5), patch, patch,
                               fill=False, edgecolor="red", linewidth=2))
