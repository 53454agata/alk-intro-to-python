"""Group 1 - Can we forecast tomorrow's sales?"""
import datetime as dt

import numpy as np
import pandas as pd
import streamlit as st

from ml_base import load_daily, time_split
from w03_group1_forecast import SalesForecaster

st.title("🔮 Can we forecast tomorrow's sales?")
st.caption("Card 1 · Team: Paweł, Wiktor, Jan, Wiktor, +1 Maciek")

daily = load_daily()
train, test = time_split(daily)

OPTIONS = {
    "weekday only": [],
    "weekday + weather": ["temp_mean", "rain_mm"],
    "weekday + trend": ["day_number"],
    "weekday + trend + weather": ["day_number", "temp_mean", "rain_mm"],
}
models = {name: SalesForecaster(train, extra=extra).fit() for name, extra in OPTIONS.items()}
baseline_mae = round(float(np.mean(np.abs(test["revenue"] - train["revenue"].mean()))))

st.header("1️⃣ What we built")
st.markdown("""
`SalesForecaster(train, extra=None)` - a linear regression that forecasts the revenue of a day from its
**weekday** and optional extra columns (temperature, rain, trend).
`.fit()` → learns one coefficient per weekday + per extra column · `.predict(days)` → revenue in GBP ·
`.score(test)` → mean absolute error (MAE) · `.coefficients()` → the fitted numbers.

We train on **Dec 2010 - Sep 2011** and test on **Oct - Dec 2011** (days the model has never seen).
""")

st.header("2️⃣ Our answer to the board")
table = pd.DataFrame(
    [{"model": "baseline (always the training mean)", "extra columns": "-", "test MAE (GBP)": baseline_mae}]
    + [{"model": name, "extra columns": ", ".join(OPTIONS[name]) or "-", "test MAE (GBP)": m.score(test)}
       for name, m in models.items()]
).set_index("model")
best = table["test MAE (GBP)"].drop(index=table.index[0]).idxmin()

col1, col2 = st.columns(2)
col1.metric(f"Best model: {best}", f"£{table.loc[best, 'test MAE (GBP)']:,}",
            delta=f"£{table.loc[best, 'test MAE (GBP)'] - baseline_mae:,} vs baseline", delta_color="inverse")
col2.metric("Baseline (training mean)", f"£{baseline_mae:,}")
st.dataframe(table)

temp_name = min([n for n in OPTIONS if "temp_mean" in OPTIONS[n]], key=lambda n: table.loc[n, "test MAE (GBP)"])
temp_coef = models[temp_name].coefficients()["temp_mean"]
st.markdown(f"""
**Does the weather help?** Compare *weekday only* with *weekday + weather*, and *weekday + trend* with
*weekday + trend + weather*: the difference in MAE is what the weather adds.
In the model *{temp_name}*, every **+1 °C** changes the forecast by **£{temp_coef:,.0f}**.
Does that make sense? The colder months are also the months before Christmas, when a gift shop sells the most.
So the temperature probably stands in for the **season**, not for a real weather effect.
""")

st.header("🎛️ Try it yourself")
c1, c2, c3 = st.columns(3)
day = c1.date_input("Day", dt.date(2011, 12, 1), min_value=dt.date(2010, 12, 1), max_value=dt.date(2012, 12, 31))
temp = c2.slider("Mean temperature (°C)", -5.0, 30.0, 8.0, 0.5)
rain = c3.slider("Rain (mm)", 0.0, 30.0, 0.0, 0.5)
model_name = st.selectbox("Model", list(OPTIONS), index=3)

weekday = pd.Timestamp(day).day_name()
if weekday == "Saturday":
    st.warning(f"The shop has no Saturday sales in the training data - pick another day.")
else:
    one_day = pd.DataFrame({
        "weekday": [weekday],
        "day_number": [(pd.Timestamp(day) - pd.Timestamp("2010-12-01")).days],
        "temp_mean": [temp],
        "rain_mm": [rain],
    })
    forecast = models[model_name].predict(one_day)[0]
    st.metric(f"Forecast for {weekday}, {day:%d %b %Y}", f"£{forecast:,.0f}")

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown("""
- **Season, not weather:** the test months (Oct-Dec) are colder *and* the pre-Christmas peak. A temperature
  coefficient can look useful only because cold = Christmas. One year of data cannot separate the two.
- **Trend outside the data:** `day_number` assumes the growth goes on in a straight line - for dates far
  after Dec 2011 the forecast is a guess.
- **AI:** the first draft declared `class SalesForecaster(train, extra=None):` directly in the class header
  (invalid Python) instead of inheriting from `Analysis` - and a first version of this page assumed `predict()`
  raises a `ValueError` for an invalid weekday like Saturday, which it doesn't; we replaced that with an
  explicit check instead.
""")
