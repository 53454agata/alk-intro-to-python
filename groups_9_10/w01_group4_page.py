"""Group 4 - Does a neural network forecast sales better?"""
import streamlit as st
import pandas as pd
from ml_base import load_daily, time_split
from w01_group4_nn_forecast import NetForecaster

st.title("📈 Can Neural Networks Forecast Sales Better?")
st.caption("Card 4 · Team: Lakshita, Emaan, Paulina, Nikolas")

daily = load_daily()
train, test = time_split(daily)

@st.cache_resource
def get_model(extra, scale_target):
    return NetForecaster(train, extra=extra, hidden=(32,), scale_target=scale_target, seed=0).fit()

@st.cache_data
def get_seed_spread(extra, scale_target):
    return get_model(extra, scale_target).seed_spread(test, seeds=range(5))

st.header("1. What we built")
st.markdown("""
We developed a sales forecasting system comparing neural network regression,
linear regression and average historical revenue (baseline).
Models are trained on past sales and evaluated on unseen future sales using
Mean Absolute Error (MAE). A lower MAE indicates better forecasting performance.
""")
options = {
    "Weekday only": (),
    "Weekday + trend": ("day_number",),
    "Weekday + trend + weather": ("day_number", "temp_mean", "rain_mm")
}
selected = st.selectbox("Select forecasting features", list(options), index=2)
extra = options[selected]
scale_target = st.checkbox("Scale the revenue target", value=True)
model = get_model(extra, scale_target)

st.header("2. Our answer to the board")
scores = model.score(test)
col1, col2, col3 = st.columns(3)
col1.metric("Neural network MAE", f"£{scores['net']:,}")
col2.metric("Linear regression MAE", f"£{scores['linear']:,}")
col3.metric("Baseline MAE", f"£{scores['baseline']:,}")
chart_data = pd.DataFrame({"MAE (£)": {
    "Neural network": scores["net"], "Linear regression": scores["linear"],
    "Baseline": scores["baseline"]}})
st.bar_chart(chart_data)
names = {"net": "Neural network", "linear": "Linear regression", "baseline": "Baseline"}
best = min(scores.values())
winners = ", ".join(names[k] for k, v in scores.items() if v == best)
st.success(f"Lowest test MAE: {winners} with £{best:,}.")
st.markdown("""
The neural network is not always better. With weekday and trend information,
our original experiment gave a neural network MAE of £13,879 compared with
£18,558 for linear regression. With weather information included, linear
regression achieved £12,554, outperforming the network's £13,143.
Target scaling reduced neural network MAE from £42,519 to £13,879 in our
trend experiment. A more complex model does not necessarily produce better forecasts.
""")
st.subheader("Does randomness affect performance?")
if st.checkbox("Show random seed comparison"):
    spread = get_seed_spread(extra, scale_target)
    st.bar_chart(spread)
    col1, col2, col3 = st.columns(3)
    col1.metric("Mean MAE", f"£{spread.mean():,.0f}")
    col2.metric("Standard deviation", f"£{spread.std():,.0f}")
    col3.metric("MAE range", f"£{spread.max() - spread.min():,}")

st.header("Try it yourself")
weekday = st.selectbox("Choose weekday", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
day_number = st.number_input("Days since 1 December 2010", min_value=0, max_value=500, value=350)
temperature = st.slider("Temperature (°C)", -10.0, 35.0, 12.0)
rain = st.slider("Rainfall (mm)", 0.0, 50.0, 2.0)
new_day = pd.DataFrame({"weekday": [weekday], "day_number": [day_number],
                        "temp_mean": [temperature], "rain_mm": [rain]})
prediction = model.predict(new_day)[0]
st.metric("Predicted daily revenue", f"£{prediction:,.0f}")
st.caption("Only the selected features are used by the forecasting model.")

st.header("3. Is our number real?")
st.markdown("""
### Limitations
- Our dataset contains only 305 sales days.
- Seasonal patterns may change over time.
- Neural networks are sensitive to random initialization.
- Weather forecasts may differ from actual weather.
- Predictions outside the training period may be unreliable.
- Comparing several settings on the same test period does not establish which setting will generalise best.

### AI disclosure
- ChatGPT assisted with class specifications, model implementation, tests and Streamlit code.
- The module initially failed to import because its directory was not on Python's search path.
- We corrected the import path and reloaded the module.
- We used real dataset results rather than AI-generated performance estimates.
- The unscaled neural network produced a ConvergenceWarning, indicating training reached its iteration limit before converging.
""")
