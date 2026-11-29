"""Group 3 - Which customers will come back?"""
import streamlit as st

from ml_base import load_customers
from w03_group3_returning import ReturnPredictor

st.title("🔁 Which customers will come back?")
st.caption("Card 3 · Team: Natalia, Agata, Cristina")

# the data and our model (orders + recency_days)
customers = load_customers()
model = ReturnPredictor(customers).fit()
results = model.results_

# ---------------------------------------------------------------- 1
st.header("1️⃣ What we built")
st.markdown("""
`ReturnPredictor(customers, features)` - a logistic regression that guesses if a customer
who bought between Dec 2010 and Aug 2011 buys again between Sep and Dec 2011.

`.fit()` → trains on 75% of the customers, tests on the other 25% ·
`.probability(orders=..., recency_days=...)` → chance that one customer comes back ·
`.confusion()` → right and wrong guesses on the test customers
""")

# ---------------------------------------------------------------- 2
st.header("2️⃣ Our answer to the board")
col1, col2, col3 = st.columns(3)
col1.metric("Model accuracy", f"{results['accuracy']:.1%}")
col2.metric("Baseline (always the most common answer)", f"{results['baseline_accuracy']:.1%}")
col3.metric("Test customers", results["n_test"])

st.subheader("Confusion matrix (test customers)")
st.dataframe(model.confusion())
st.markdown("""
- **actual 0, predicted 1**: we think they come back, they don't → we **don't** send a voucher and lose the customer.
- **actual 1, predicted 0**: we think they leave, they come back anyway → we send a voucher **for nothing**.
""")

st.subheader("Which features matter?")
feature_options = ["orders", "recency_days", "tenure_days", "revenue", "avg_order", "products"]
chosen = st.multiselect("Pick the features for the model", feature_options, default=["orders", "recency_days"])
if len(chosen) == 0:
    st.warning("Pick at least one feature.")
else:
    other_model = ReturnPredictor(customers, features=chosen).fit()
    st.write(f"Accuracy with {chosen}: **{other_model.results_['accuracy']:.1%}** "
             f"(baseline {other_model.results_['baseline_accuracy']:.1%})")

# ---------------------------------------------------------------- try it
st.header("🎛️ Try it yourself")
orders = st.slider("Number of orders (Dec 2010 - Aug 2011)", 1, 50, 3)
recency = st.slider("Days since the last purchase (on 1 Sep 2011)", 0, 275, 60)

chance = model.probability(orders=orders, recency_days=recency)    # computed WITH OUR CLASS
st.metric("Chance that this customer comes back", f"{chance:.0%}")
if chance < 0.5:
    st.write("👉 Probably won't come back alone - a voucher could help.")
else:
    st.write("👉 Probably comes back alone - no voucher needed.")

# ---------------------------------------------------------------- 3
st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown("""
- **Compare with the baseline:** accuracy alone looks good, but always guessing the most common answer is already quite accurate.
  What counts is how much **better** than the baseline we are.
- **Season:** "coming back" is measured Sep - Dec, the Christmas season, when many customers buy anyway.
  In another season the model could be worse.
- **AI:** the AI wrote the code, but we did not take its numbers on trust - we checked the baseline by hand and it matched (59.4%).
""")
