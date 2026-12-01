"""Group 1 - Can we forecast tomorrow's sales?"""
import pandas as pd
import streamlit as st

from ml_base import WEEKDAYS, load_daily, time_split
from w01_group1_forecast import SalesForecaster

MODELS = {
    "weekday only": [],
    "+ weather": ["temp_mean", "rain_mm"],
    "+ trend": ["day_number"],
    "+ trend + weather": ["day_number", "temp_mean", "rain_mm"],
}

st.title("🔮 Can we forecast tomorrow's sales?")
st.caption("Card 1 · Team: Ege, Filip, Mati (Mateusz)")

daily = load_daily()
train, test = time_split(daily)                      # train = Dec 2010 - Sep 2011, test = Oct - Dec 2011
models = {name: SalesForecaster(train, extra=extra).fit() for name, extra in MODELS.items()}
best = models["+ trend + weather"]

st.header("1️⃣ What we built")
st.markdown(f"""
`SalesForecaster(train, extra=[...])` - a **linear regression** that forecasts the revenue of a day from its
**weekday** (+ optional extra columns such as temperature, rain or the trend `day_number`).
`.fit()` → coefficients · `.predict(days)` → revenue per day · `.score(test)` → mean absolute error (MAE).
Trained on **{len(train)} days** (Dec 2010 - Sep 2011), tested on the **{len(test)} days after** (Oct - Dec 2011) it had never seen.
""")

st.header("2️⃣ Our answer to the board")
baseline = best.baseline_score(test)
col1, col2 = st.columns(2)
col1.metric("Baseline error: always the mean", f"£{baseline:,}")
col2.metric("Best model error (trend + weather)", f"£{best.score(test):,}",
            f"{best.score(test) / baseline - 1:.0%} vs baseline", delta_color="inverse")
table = pd.DataFrame({
    "extra columns": ["-"] + [", ".join(extra) or "-" for extra in MODELS.values()],
    "test MAE (GBP)": [baseline] + [m.score(test) for m in models.values()],
}, index=["baseline (always the mean)", *models])
st.dataframe(table)

chart = pd.DataFrame({"actual revenue": test["revenue"], "forecast (trend + weather)": best.predict(test)})
st.line_chart(chart)
st.write("Coefficients of the best model (GBP; weekdays compared with Monday):")
st.dataframe(best.coefficients().rename("GBP"))
st.markdown("""
**The weather alone does not help** (MAE about the same as weekday only). Weather **+ trend** gives the best forecast -
but the temperature coefficient is **negative** (colder → more sales). That is not "cold weather makes people buy",
it is the **season**: the cold months are the Christmas shopping months.
""")

st.header("🎛️ Try it yourself")
c1, c2, c3 = st.columns(3)
day = c1.date_input("Day", pd.Timestamp("2011-11-15"),
                    min_value=pd.Timestamp("2010-12-01"), max_value=pd.Timestamp("2012-03-31"))
temp = c2.slider("Mean temperature (°C)", -5.0, 30.0, 8.0, 0.5)
rain = c3.slider("Rain (mm)", 0.0, 30.0, 0.0, 0.5)
day = pd.Timestamp(day)
if day.day_name() == "Saturday":
    st.warning("The shop never sells on Saturdays - pick another day.")
else:
    one_day = pd.DataFrame({                       # ONE row with the SAME columns the model was trained on
        "weekday": [day.day_name()],
        "day_number": [(day - pd.Timestamp("2010-12-01")).days],
        "temp_mean": [temp],
        "rain_mm": [rain],
    })
    st.metric(f"Forecast for {day.day_name()}, {day:%d %b %Y}", f"£{best.predict(one_day)[0]:,.0f}")

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown(f"""
- The test months (Oct - Dec) are the **Christmas season**: mean revenue £{test['revenue'].mean():,.0f} vs £{train['revenue'].mean():,.0f}
  in training. A model trained on 10 months has never seen a Christmas, so every model under-forecasts. With only one year we
  can't separate *weather* from *season* - the temperature coefficient is a season effect.
- `day_number` is a straight line: it keeps growing forever, so forecasts far into 2012 are not trustworthy.
- **AI:** <one concrete moment when the AI's code was wrong or misleading>
""")
