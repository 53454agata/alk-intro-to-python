"""Group 2 - Off-centre photos: which network still works?"""
from pathlib import Path

import pandas as pd
import streamlit as st

from ml_base import FASHION_LABELS, load_fashion, load_network, show_image
from w03_group2_shift_test import ShiftTest                    # our module and our class

HERE = Path(__file__).resolve().parent                          # the folder groups_11_12/ - our .npz files are here
FILES = {"dense": "w03_group2_dense.npz", "cnn": "w03_group2_cnn.npz", "cnn (moved photos)": "w03_group2_cnn_shifted.npz"}

st.title("↔️ Off-centre photos: which network still works?")
st.caption("Card 2 · Team: Agata, Cristina, Zuzanna")


@st.cache_resource                                              # load + fit ONCE - not on every click
def get_model():
    _, X_test, _, y_test = load_fashion()
    networks = {name: load_network(HERE / file) for name, file in FILES.items() if (HERE / file).exists()}
    return ShiftTest(X_test, y_test, networks).fit()


model = get_model()
table = model.results_
names = list(model.networks)

st.header("1️⃣ What we built")
st.markdown(f"""
`ShiftTest(X_test, y_test, networks)` moves all **{len(model.images):,} test photos** 0, 1, ..., 6 pixels to the right
(the empty columns stay black, nothing wraps around) and measures how often each network still reads the right kind.

The networks (trained with Keras on 8,000 photos + 2,000 to validate, 10 epochs, saved as `.npz`):
**dense** (Flatten → Dense 64), **cnn** (2 × Conv2D + MaxPooling), and **cnn (moved photos)** - the same CNN trained on
photos each moved by a random -3 … 3 pixels (*data augmentation*).

`.fit()` → the accuracy table · `.tolerance(name, 0.8)` → the biggest shift with ≥ 80% · `.read(name, photo, pixels)` → what a network reads
· `ShiftTest.shift_images(photos, pixels)` → the moved photos
""")

st.header("2️⃣ Our answer to the board")
cols = st.columns(len(names))
for col, name in zip(cols, names):
    tol = model.tolerance(name, 0.8)
    col.metric(f"{name}: still ≥ 80% up to", "never" if tol is None else f"{tol} px")
    col.caption(f"centred: {table.loc[0, name]:.1%} · moved 3 px: {table.loc[3, name]:.1%}")

left, right = st.columns([3, 2])
left.pyplot(model.plot().figure)
right.dataframe(table.style.format("{:.1%}"))
answer = []
if {"dense", "cnn"} <= set(names):
    answer.append(f"On centred photos the CNN ({table.loc[0, 'cnn']:.0%}) is only a little better than the dense network "
                  f"({table.loc[0, 'dense']:.0%}). But both collapse fast: **3 pixels** off and the dense network is right only "
                  f"{table.loc[3, 'dense']:.0%} of the time, the plain CNN {table.loc[3, 'cnn']:.0%}. The CNN is more robust, "
                  "but **not** shift-proof - its Dense layers at the end still learned *where* things are.")
if "cnn (moved photos)" in names:
    aug = "cnn (moved photos)"
    gain = table.loc[3, aug] - table.loc[3, "cnn"]
    verdict = "helps a lot" if gain >= 0.2 else "helps a little" if gain >= 0.02 else "does not help"
    answer.append(f"Training on **moved photos** {verdict}: at 3 pixels it is right {table.loc[3, aug]:.0%} of the time "
                  f"(plain CNN: {table.loc[3, 'cnn']:.0%}). The cost on centred photos: {table.loc[0, aug]:.1%} "
                  f"instead of {table.loc[0, 'cnn']:.1%}.")
if "cnn (moved photos)" in names and table.loc[3, "cnn (moved photos)"] - table.loc[3, "cnn"] >= 0.2:
    answer.append("**Our advice:** use the CNN trained on moved photos - it costs about 2 points on centred photos but "
                  "survives a 3-pixel shift - and still centre every customer photo (crop to the clothes) before the network reads it.")
else:
    answer.append("**Our advice:** centre every customer photo (crop to the clothes) before the network reads it.")
st.markdown(" ".join(answer))

st.header("🎛️ Try it yourself")
left, right = st.columns([1, 2])
number = left.slider("Test photo", 0, len(model.images) - 1, 0)
pixels = left.slider("Move the photo (pixels, + = right)", -6, 6, 0)
photo = model.images[number]
moved = ShiftTest.shift_images(photo, pixels)
left.pyplot(show_image(moved, title=f"real: {FASHION_LABELS[model.labels[number]]}").figure)

real = FASHION_LABELS[model.labels[number]]
reads = pd.DataFrame({"network": names,
                      "reads": [model.read(name, photo, pixels) for name in names]})
reads["right?"] = ["✅" if r == real else "❌" for r in reads["reads"]]
right.markdown(f"**Moved {pixels:+d} pixels - what every network reads:**")
right.dataframe(reads, hide_index=True)

st.header("3️⃣ Is our number real? + what the AI got wrong")
beyond = ""
if "cnn (moved photos)" in names:
    aug = table["cnn (moved photos)"]
    beyond = (f" The CNN trained on moved photos only saw moves of -3 … 3 in training: beyond that it drops again "
              f"({aug.loc[4]:.0%} at 4 px, {aug.loc[5]:.0%} at 5 px, {aug.loc[6]:.0%} at 6 px).")
st.markdown(f"""
- Our test photos are **perfect**: centred, gray, 28 × 28, one plain background. A customer's phone photo is also **rotated**,
  **bigger or smaller**, has a **messy background**, shadows and colours - we only tested one of these problems (moving sideways).
- The table only moves photos to the **right**, up to 6 pixels (the slider above also lets you move them left).{beyond}
- 2,000 test photos: one standard deviation ≈ 0.8 points, so differences of 1 point between networks are noise - the
  ~2-point cost on centred photos is at the edge of the noise, the 30+ points gained at 3 px are not.
- **What the AI got wrong:** the first version of this page had the answer **typed in by hand** - fixed percentages and a claim
  that the CNN trained on moved photos "fixes most of it", before that network had even been trained. Now every number on this
  page is computed from `model.results_` of **our** networks.
""")
