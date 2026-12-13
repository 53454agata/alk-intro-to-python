"""Group 3 - Where does the network look?"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from ml_base import FASHION_LABELS, load_fashion, load_network, show_image
from w03_group3_cnn_explainer import CNNExplainer, add_square_scale, draw_square

HERE = Path(__file__).resolve().parent                          # groups_11_12/ - the .npz file is next to this page

st.title("🔍 Where does the network look?")
st.caption("Card 3 · Team: Jarosław, Jan, Mikołaj")


@st.cache_resource                                              # load + fit ONCE - fit covers 200 photos
def get_model():
    _, X_test, _, y_test = load_fashion()
    network = load_network(HERE / "w03_group3_cnn.npz")
    return CNNExplainer(X_test, y_test, network).fit()  # refit if the class changes


model = get_model()
accuracy = float((model.predictions_ == model.labels).mean())

st.header("1️⃣ What we built")
st.markdown(
    """
We built `CNNExplainer(X_test, y_test, network)`.

It covers one square of a photo with black, then checks how much the probability of the **real** kind drops.
A big drop means the network was using that square.

The network is our CNN, trained for 10 epochs on 10,000 photos and saved as `w03_group3_cnn.npz`.

- `.fit()` reads every test photo and builds an average map for each kind.
- `.plot(index)` shows one photo, the map of that photo, and the average map of its kind.
"""
)

st.header("2️⃣ Our answer to the board")
st.metric("Accuracy on the test photos", f"{accuracy:.1%}")
kind = st.selectbox("Kind", FASHION_LABELS, index=FASHION_LABELS.index("Shirt"))
kind_id = FASHION_LABELS.index(kind)
photo_ids = np.flatnonzero(model.labels == kind_id)[:model.per_kind]
avg_photo = model.images[photo_ids].mean(axis=0)

left, right = st.columns(2)
n_side = 28 // model.patch
fig, ax = plt.subplots(figsize=(3.6, 3.8))
show_image(avg_photo, ax=ax, title=f"average {kind}")
add_square_scale(ax, n_side, model.patch)
for _, square in model.hot_squares(kind).iterrows():
    draw_square(ax, int(square["row"]), int(square["col"]), model.patch)
left.pyplot(fig)

fig, ax = plt.subplots(figsize=(3.6, 3.8))
ax.imshow(model.results_[kind], cmap="Reds", vmin=0)
ax.set_title(f"average map: {kind}")
add_square_scale(ax, n_side, 1)
right.pyplot(fig)
st.caption("Numbers on the axes are the square row and column (0 = top / left). Red boxes = the 3 hottest.")
st.write("Hottest squares (row 0 = top, col 0 = left):")
st.dataframe(model.hot_squares(kind), hide_index=True)
st.markdown(
    f"""
The CNN is right on **{accuracy:.1%}** of the test photos. A correct label can still come from the wrong part of the picture.

On the average maps the hottest squares sit on the object itself:

- **Sneaker** — the shoe (sole and upper), not the empty corners.
- **Bag** — the body and the handle.
- **Shirt** — the front: upper chest and the middle of the torso, not the sleeves.

On a mistake the hot squares often mark a piece that two similar kinds share, for example a shirt and a pullover.
Covering the black background with black changes nothing, so those squares stay quiet even if the empty corner is a clue.
"""
)

st.header("🎛️ Try it yourself")
only_mistakes = st.checkbox("Only mistakes")
if only_mistakes:
    choices = model.mistakes().tolist()
    number = st.select_slider("Test photo (a mistake)", options=choices, value=choices[0])
else:
    number = st.slider("Test photo", 0, len(model.images) - 1, 0)

real_name = FASHION_LABELS[int(model.labels[number])]
read_name = FASHION_LABELS[int(model.predictions_[number])]
probs = model.network.predict_proba(model.images[number])[0]
real_p = float(probs[int(model.labels[number])])
read_p = float(probs[int(model.predictions_[number])])
col_real, col_read = st.columns(2)
col_real.metric(f"Real: {real_name}", f"{real_p:.0%}")
col_read.metric(f"Network reads: {read_name}", f"{read_p:.0%}")
st.bar_chart(pd.Series(probs, index=FASHION_LABELS, name="probability"))
st.caption("These are the 10 probabilities for this photo. The tallest bar is the label the network reads. The red squares are a different number: how much the real kind's probability drops when that square is covered.")

st.pyplot(model.plot(number))
st.caption("Red boxes here are the 3 hottest squares of this one photo, not the average of the kind.")
if real_name != read_name:
    st.subheader(f"Network read {read_name}, not {real_name}")
    read_id = FASHION_LABELS.index(read_name)
    read_ids = np.flatnonzero(model.labels == read_id)[:model.per_kind]
    read_photo = model.images[read_ids].mean(axis=0)
    photo_col, map_col = st.columns(2)
    fig, ax = plt.subplots(figsize=(3.6, 3.8))
    show_image(read_photo, ax=ax, title=f"average {read_name}")
    add_square_scale(ax, n_side, model.patch)
    for _, square in model.hot_squares(read_name).iterrows():
        draw_square(ax, int(square["row"]), int(square["col"]), model.patch)
    photo_col.pyplot(fig)
    fig, ax = plt.subplots(figsize=(3.6, 3.8))
    ax.imshow(model.results_[read_name], cmap="Reds", vmin=0)
    ax.set_title(f"average map: {read_name}")
    add_square_scale(ax, n_side, 1)
    map_col.pyplot(fig)
    st.caption(
        f"This is where the network usually looks for a {read_name}. "
        f"The third picture above is the average {real_name} — the real kind."
    )

st.subheader("16 feature maps (first Conv2D layer)")
maps = model.feature_maps(number)
fig, axes = plt.subplots(2, 8, figsize=(10, 3))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(maps[:, :, i], cmap="gray_r")
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
st.pyplot(fig)

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown(
    """
- Our photos are centred, gray and 28×28, with a plain background. A customer's phone photo is none of that,
  so a square that matters here might not matter on their picture.
- Covering the black background with black does not change the probability, so the map stays quiet there
  even if the network is using "there is nothing in the corner" as a clue.
- **AI:** the first `importance` called `predict_proba` once per square (49 times). It was correct but slow.
  We switched to 49 copies and **one** call, like the hint on the card. `hot_squares` also sorted the smallest
  drops first, so the table showed the background — we reversed the sort.
"""
)
