"""Group 2 - Is the rain effect real?"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from ml_base import load_daily
from w01_group2_rain_test import RainTest

st.title("🌧️ Is the rain effect real?")
st.caption("Card 2 · Team: K., P., P.")

daily = load_daily()


@st.cache_resource                       # 1000 shuffles per threshold - compute each threshold only once
def rain_test(threshold):
    return RainTest(daily, threshold=threshold).fit()


@st.cache_resource
def thursday_vs_sunday():
    # the SAME class on the weekday: "rain_mm" = 1 on Thursdays, 0 on Sundays -> "rainy" = Thursday
    two_days = daily[daily["weekday"].isin(["Thursday", "Sunday"])]
    two_days = two_days.assign(rain_mm=(two_days["weekday"] == "Thursday").astype(float))
    return RainTest(two_days, threshold=1).fit()


st.header("1️⃣ What we built")
st.markdown("""
`RainTest(daily, threshold=1.0)` - a **shuffle test**: is the revenue on rainy days (`rain_mm >= threshold`) really different from dry days?
- `.fit()` → real difference (rainy mean − dry mean), then **1000 times** shuffles the rainy/dry labels at random
  and computes the difference again → **p-value** = share of shuffles at least as extreme (both directions)
- `.t_test()` → the same question with the classic Welch t-test · `.is_significant()` → p < 0.05? · `.plot()` → the histogram below
""")

st.header("2️⃣ Our answer to the board")
rows = []
for threshold in [1, 2, 5, 10]:
    test = rain_test(threshold)
    rows.append({"rainy day =": f"rain ≥ {threshold} mm", **test.results_, "t-test p": test.t_test(),
                 "significant?": "yes" if test.is_significant() else "no"})
weekday = thursday_vs_sunday()
rows.append({"rainy day =": "Thursday (vs Sunday)", **weekday.results_, "t-test p": weekday.t_test(),
             "significant?": "yes" if weekday.is_significant() else "no"})
table = pd.DataFrame(rows).rename(columns={"rainy_days": "rainy days", "dry_days": "dry days",
                                           "difference": "difference (GBP)", "difference_pct": "difference (%)",
                                           "p_value": "shuffle p"})
st.dataframe(table, hide_index=True)

col1, col2 = st.columns(2)
col1.metric("Rain (≥ 1 mm): p-value", rain_test(1).results_["p_value"], f"{rain_test(1).results_['difference_pct']}% revenue",
            delta_color="off")
col2.metric("Thursday vs Sunday: p-value", weekday.results_["p_value"], f"{weekday.results_['difference_pct']}% revenue",
            delta_color="off")
st.markdown("""
**No - don't plan campaigns around rain.** With every threshold the p-value is far above 0.05, and the effect even
**changes sign** (+4% at 1 mm, −11% at 5 mm, +8% at 10 mm) - that is what noise looks like.
The weekday is a **real** effect: Thursdays bring about 2.5× the revenue of Sundays, and not one of 1000 shuffles came close.
""")

st.header("🎛️ Try it yourself")
threshold = st.slider("A day is rainy from ... mm of rain", 0.5, 15.0, 1.0, step=0.5)
test = rain_test(threshold)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rainy days", test.results_["rainy_days"])
c2.metric("Dry days", test.results_["dry_days"])
c3.metric("Difference", f"{test.results_['difference_pct']:+.1f}%")
c4.metric("p-value", test.results_["p_value"])
ax = test.plot()
st.pyplot(ax.figure)
plt.close(ax.figure)
st.caption("Grey = differences we get by pure luck (shuffled labels). Red = the real difference. "
           "If the red line sits in the middle of the grey hill, rain explains nothing.")

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown("""
- **Trying thresholds until one is significant** (p-hacking): with 30 thresholds on the slider, a few could look
  "significant" by pure luck - at alpha = 0.05 we expect 1 in 20 tests to be a false alarm. Pick the threshold **before** looking.
- **Few rainy days:** at 10 mm there are only 7 rainy days - one big order on one of them changes everything.
- **Hidden factors:** rain falls more in some months and on some weekdays; the season and weekday effect are much bigger than rain.
- **AI:** the AI assistant installed `scipy` into a different Python than the one our notebook runs on, so `from scipy import stats`
  still failed. Fix: `%pip install scipy` inside the notebook installs into the notebook's own Python.
""")