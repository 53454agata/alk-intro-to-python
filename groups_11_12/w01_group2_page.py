"""Group 2 - Customers' photos are never centred: which network copes?"""
from pathlib import Path

import streamlit as st

from ml_base import FASHION_LABELS, load_fashion, load_network, show_image
from w01_group2_shift_test import ShiftTest

HERE = Path(__file__).resolve().parent

st.title("↔️ Customers' photos are never centred: which network still works?")
st.caption("Card 2 · Team: Szymon, Maksymilian, Antoni")


@st.cache_resource
def get_model():
    _, X_test, _, y_test = load_fashion()
    networks = {
        "dense": load_network(HERE / "w01_group2_dense.npz"),
        "cnn": load_network(HERE / "w01_group2_cnn.npz"),
        "cnn_shifted": load_network(HERE / "w01_group2_cnn_shifted.npz"),
    }
    return ShiftTest(X_test, y_test, networks).fit()


model = get_model()

st.header("1️⃣ What we built")
st.markdown("""
Our class `ShiftTest` moves all 2,000 test photos 0-6 pixels to the right and checks how many photos each network still
reads right. We compare 3 networks (Keras, 10 epochs):
- **dense** - a normal dense network
- **cnn** - a convolutional network
- **cnn_shifted** - the same CNN, but trained on photos moved randomly by -3 to 3 pixels

`fit()` makes the accuracy table, `tolerance(name)` gives the biggest move with at least 80% accuracy,
`read(name, photo, pixels)` says what a network sees in one moved photo, `plot()` draws the chart.
""")

st.header("2️⃣ Our answer to the board")
col1, col2, col3 = st.columns(3)
col1.metric("dense: 80% up to", f"{model.tolerance('dense')} pixels")
col2.metric("cnn: 80% up to", f"{model.tolerance('cnn')} pixels")
col3.metric("cnn_shifted: 80% up to", f"{model.tolerance('cnn_shifted')} pixels")

st.pyplot(model.plot().figure)
st.dataframe(model.results_)

st.markdown("""
- The normal networks break very fast: with a photo moved 3 pixels the dense network gets only 29% right, the CNN 54%.
- The CNN trained on moved photos still gets 82% at 3 pixels. It only learned moves up to 3 pixels, so at 5-6 it also drops.
- The cost: on perfectly centred photos it is 2.2 points worse (84.2% vs 86.4%).
- **Our answer:** use cnn_shifted, because customers' photos are never centred. A small loss on centred photos is worth it.
""")

st.header("🎛️ Try it yourself")
number = st.slider("Test photo", 0, len(model.images) - 1, 0)
pixels = st.slider("Move the photo (negative = left)", -6, 6, 3)

photo = model.images[number]
real = FASHION_LABELS[model.labels[number]]
st.pyplot(show_image(ShiftTest.shift_images(photo, pixels), title=f"real: {real}").figure)

for name in model.networks:
    answer = model.read(name, photo, pixels)
    if answer == real:
        st.write(f"**{name}** reads: {answer} ✅")
    else:
        st.write(f"**{name}** reads: {answer} ❌")

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown("""
- Our test photos are clean studio photos: gray, 28 × 28, black background. A real customer's photo can also be rotated,
  zoomed, darker or have a different background, and we only tested left-right moves. So in the shop it will be worse.
- **AI:** its first test of our numbers failed - NumPy and Python rounded 0.2835 differently (0.284 vs 0.283).
  We fixed the test with `float()`.
""")
