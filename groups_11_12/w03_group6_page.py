"""Group 6 - Which network is good enough and cheapest?"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from ml_base import FASHION_LABELS, load_fashion, load_network, show_image
from w03_group6_network_menu import NetworkMenu

HERE = Path(__file__).resolve().parent              # the folder groups_11_12/ - our .npz files are here
NAMES = ["dense16", "dense256", "cnn8", "cnn32"]     # our four networks: w03_group6_<name>.npz

st.title("🍽️ Which network is good enough - and cheapest for our free server?")
st.caption("Card 6 · Team: Hubert, Malcolm, Paweł, Wiktor")


@st.cache_resource                                   # load the 4 networks + fit the menu ONCE - not on every click
def get_menu():
    _, X_test, _, y_test = load_fashion()
    networks = {name: load_network(HERE / f"w03_group6_{name}.npz") for name in NAMES}
    menu = NetworkMenu(X_test, y_test, networks).fit()
    readings = {name: net.predict(X_test) for name, net in networks.items()}     # what every network reads, every photo
    return menu, networks, readings


menu, networks, readings = get_menu()
table = menu.results_
X_test, y_test = menu.images, menu.labels

st.header("1️⃣ What we built")
st.markdown(f"""
Four networks, trained in our notebook with Keras on 8,000 photos (+ 2,000 to validate), 10 epochs each:
two **dense** networks with 16 and 256 neurons, and two **CNNs** with 8 + 16 and 32 + 64 filters.

`NetworkMenu(X_test, y_test, networks)` puts them on one menu. `.fit()` lets every network read all
**{len(X_test):,} test photos** (it never saw them), times it and builds the table: weights, file size, accuracy and
milliseconds per 1,000 photos, smallest network first. `.cheapest(min_accuracy)` → the network with the fewest
weights that is still good enough · `.accuracy_per_kind()` → the accuracy of every network on every kind · `.plot()` → accuracy over weights.
""")

st.header("2️⃣ Our answer to the board")
best = table["accuracy"].idxmax()
cheap85 = menu.cheapest(0.85)
col1, col2, col3 = st.columns(3)
col1.metric("Cheapest network with at least 85%", cheap85 or "none")
if cheap85:
    col2.metric(f"{cheap85}: accuracy / weights", f"{table.loc[cheap85, 'accuracy']:.1%}",
                f"{table.loc[cheap85, 'weights']:,} weights", delta_color="off")
col3.metric(f"Most accurate: {best}", f"{table.loc[best, 'accuracy']:.1%}",
            f"{table.loc[best, 'weights']:,} weights", delta_color="off")

left, right = st.columns([1, 1])
left.dataframe(table.rename(columns={"weights": "weights", "file_kb": "file size (KB)", "accuracy": "accuracy",
                                     "ms_per_1000": "ms per 1,000 photos"}))
right.pyplot(menu.plot().figure)

ratio = table.loc["dense256", "weights"] / table.loc["cnn32", "weights"]
st.markdown(f"""
**Bigger is not always better.** dense256 has {ratio:.1f}× the weights of cnn32 and is
{"less" if table.loc["dense256", "accuracy"] < table.loc["cnn32", "accuracy"] else "not more"} accurate:
the CNN looks at small 3 × 3 patches, so it needs far fewer weights for the same job.
**But a CNN is slower** for its size: each filter is used at 26 × 26 = 676 places in the photo, so it does many more
multiplications per photo than it has weights. Look at the *ms per 1,000 photos* column.
""")

st.subheader("🎛️ How good is good enough?")
min_accuracy = st.slider("Minimum accuracy the board wants", 0.80, 0.90, 0.85, 0.005, format="%.3f")
choice = menu.cheapest(min_accuracy)
if choice is None:
    st.warning(f"No network reaches {min_accuracy:.1%}. We would need a bigger network or more photos.")
else:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cheapest network", choice)
    c2.metric("Accuracy", f"{table.loc[choice, 'accuracy']:.1%}")
    c3.metric("Weights / file", f"{table.loc[choice, 'weights']:,}", f"{table.loc[choice, 'file_kb']} KB", delta_color="off")
    c4.metric("ms per 1,000 photos", f"{table.loc[choice, 'ms_per_1000']:,.0f}")

with st.expander("Accuracy on every kind - which kinds does a bigger network fix?"):
    per_kind = menu.accuracy_per_kind()
    st.dataframe(per_kind)
    gain = (per_kind[best] - per_kind[table.index[0]]).sort_values(ascending=False)
    hardest = per_kind.mean(axis=1).idxmin()
    st.caption(f"{best} vs the smallest network ({table.index[0]}): the biggest gains are on "
               f"{', '.join(gain.index[:3])}. The hardest kind for all of them: {hardest}.")

st.header("🎛️ Try it yourself: what does every network read?")
disagree = np.flatnonzero(np.ptp(np.array(list(readings.values())), axis=0) > 0)     # photos where the networks don't agree
only_disagree = st.checkbox(f"Only the {len(disagree)} photos where the networks disagree")
photos = disagree if only_disagree else np.arange(len(X_test))
position = st.slider("Test photo", 0, len(photos) - 1, 0)
number = int(photos[position])

left, right = st.columns([1, 2])
left.pyplot(show_image(X_test[number], title=f"real: {FASHION_LABELS[y_test[number]]}").figure)
rows = []
for name in table.index:                                         # smallest network first, like the menu
    probabilities = networks[name].predict_proba(X_test[number])[0]
    kind = int(np.argmax(probabilities))
    rows.append({"network": name, "reads": FASHION_LABELS[kind], "sure": f"{probabilities.max():.0%}",
                 "right?": "✅" if kind == y_test[number] else "❌"})
right.dataframe(pd.DataFrame(rows).set_index("network"))

st.header("3️⃣ Is our number real? + what the AI got wrong")
if cheap85:
    right_photos = int((readings[cheap85] == y_test).sum())               # the exact count, not rounded
    exact_line = (f"{cheap85} reads {right_photos:,} of {len(y_test):,} photos right = {right_photos / len(y_test):.2%}"
                  f" - one or two photos decide if it passes 85% or not.")
else:
    exact_line = "No network passes 85%, so the board would need a bigger network or more training photos."
st.markdown(f"""
- **Rounding:** the menu rounds every accuracy to 3 decimals. {exact_line}
- **The noise of the test:** {len(X_test):,} test photos means one standard deviation is about ±0.8 points.
  Networks that are less than ~1.5 points apart are not really different, so "the cheapest with 85%" can flip
  with another training run. Move the slider around 85% and see how fast the answer changes.
- **The times depend on the computer:** this free server is slower than our laptops and shared with other pages,
  so the milliseconds change on every visit. Compare the networks with each other, not with a stopwatch.
- **Our photos are easy:** centred, gray, 28 × 28, plain background. A customer's phone photo is none of that,
  so the real accuracy of every network will be lower.
- **AI:** the AI's first version rounded the accuracy to 3 decimals *before* `cheapest()` compared it with the minimum,
  so a network with 84.95% counted as "at least 85%". We only noticed it when we counted the right photos by hand.
""")
