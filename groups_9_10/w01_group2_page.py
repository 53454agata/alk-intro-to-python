"""w01 group 2 - Card 2 (svm_tuner): the project notebook as a plain Python script.

Run it from the class_9_10 folder:   python w01_group2_project.py
The module and the page are separate files: groups_9_10/w01_group2_svm_tuner.py and groups_9_10/w01_group2_page.py
"""
try:
    display                     # exists in Jupyter
except NameError:
    display = print             # plain Python: print instead

# ==============================================================================
# # <div style="text-align: center"> Group project: Tuning & neural networks for our gift shop 🧠🛒 → on the class website 🌐
#
# ### <span style="color:red"> CLASS: w01 &nbsp;&nbsp; GROUP NUMBER: 2 &nbsp;&nbsp; CARD: 2 &nbsp;&nbsp; MEMBERS: EGE , MAKSYM , ANTEK </span>
#
# **Before you start:** save a copy of this notebook as `w01_groupN_project.ipynb` (N = your group number). Keep it in today's folder
# (next to `ml_base.py` and the folders `data/` and `groups_9_10/`).

# ==============================================================================
# ## 🎯 The mission
# The board of our gift shop has read about **neural networks** and asks two questions: *are they better than last week's models?* and
# *can we make every model better by tuning its settings?* Six cards, one page each, on our **class website** - in the new section
# *Classes 9+10*.
#
# Like last week: **one class** that inherits from `Analysis` (in `ml_base.py`), works like scikit-learn (**create → `fit()` → use**),
# and **one Streamlit page** that imports it. **Your presentation is your page.**
# New on the page: `@st.cache_resource` (Part 3) - your model is trained **once**, not on every click.
#
# ### ⏱️ Timeline (55 min + presentations)
# | Time | Step |
# |---|---|
# | 0-5 min | Read your card, split the roles (everybody codes! one *web person*, one *test person*) |
# | 5-15 | **Step 1-3 - Spec**: the module with the class line, the method signatures + docstrings, and your tests - *before* any body |
# | 15-32 | **Build**: AI writes bodies, tests decide. **Step 4**: answer your card's business question |
# | 32-45 | **Step 5 - Your page**: fill in the template, test it with `preview()` |
# | 45-50 | **Step 6 - Publish**: send your 2 files to GitHub (pull request) - into the folder **`groups_9_10/`** |
# | 50-55 | Rehearse: everybody clicks through the page once and can explain `fit()` |
# | then | 🎲 **Random group, random presenter - from the live website**: 3 min + 1 question about your code |

# ==============================================================================
# ## ✅ Definition of done = how you are graded (0-2 points each, max 10)
#
# | Criterion | 0 | 1 | 2 |
# |---|---|---|---|
# | **Works** | doesn't run | runs, but wrong/unchecked numbers | runs on the real data and the numbers make sense (you checked one by hand!) |
# | **Tested & safe** | no tests | some asserts | ≥ 2 asserts per method **+** bad input raises a clear error (`ValueError`, or `RuntimeError` before `fit()`) |
# | **Reusable** | code only in the notebook | `.py` module, weak docstrings | `.py` module with a class and docstrings good enough that another group could use it with `help()` |
# | **Explained** | presenter can't explain | explains *what*, not *how* | presenter explains any line I point at + honest AI log + **one reason the number might not be real** |
# | **Published** 🌐 | no page | page only on your laptop, or it crashes online | **live on the class website**: the 3 sections, at least **one widget that calls your class**, no error, first names only |
#
# **Submission (today, 23:59, Blackboard):** `w01_groupN_project.ipynb` **+** `w01_groupN_<module>.py` **+** `w01_groupN_page.py` - one upload per group,
# all full names in the notebook (on the **website**: first names only - it is public).

# ==============================================================================
# ---
# # ⚙️ Setup (run it, don't change it)

# ==============================================================================
# %load_ext autoreload    # notebook only
# %autoreload 2    # notebook only

import sys
sys.path.insert(0, "groups_9_10")       # today's modules live in the folder groups_9_10/ - exactly like on the website

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)   # "the network stopped before it settled" - a warning, not an error

from ml_base import (load_digits_table, load_customers, load_titanic, load_daily, load_cars, titanic_split, time_split,
                     weekday_dummies, show_digit, PIXELS, WEEKDAYS, Analysis, expect_error, preview, stop_preview)

digits = load_digits_table()      # Cards 1, 6: one row per handwritten digit
customers = load_customers()      # Card 2:     one row per customer
titanic = load_titanic()          # Card 3:     one row per passenger
daily = load_daily()              # Card 4:     one row per day with sales
cars = load_cars()                # Card 5:     one row per car
print("digits", digits.shape, "| customers", customers.shape, "| titanic", titanic.shape,
      "| daily", daily.shape, "| cars", cars.shape)

# ==============================================================================
# ### 📖 The five tables
#
# | Table | One row = | Target | Important columns |
# |---|---|---|---|
# | **`digits`** (1,797) | one handwritten digit, 8 × 8 pixels | `digit` (0-9) | `p0` … `p63` = the pixels row by row, **0 (white) … 16 (black)**; the list of names: `PIXELS`. One row as a picture: `show_digit(digits.loc[i, PIXELS])` |
# | **`customers`** (3,306) | a customer who bought Dec 2010 - Aug 2011 | `returned` (1 = bought again Sep - Dec 2011) | `orders`, `revenue`, `recency_days`, `tenure_days`, `products` - long tails → `np.log1p` |
# | **`titanic`** (891) | a passenger | `survived` | `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked` · **`titanic_split(titanic)`** → `X_train, X_test, y_train, y_test` with 8 numeric columns, ages filled (Part 1) |
# | **`daily`** (305) | a day with sales | `revenue` (GBP) | `weekday`, `day_number` (trend), `temp_mean`, `rain_mm`, ... · `time_split(daily)` → train (to Sep 2011), test (Oct - Dec) · `weekday_dummies()` |
# | **`cars`** (201) | a car from 1985 | `price` (USD) | `horsepower` (2 missing), `engine-size`, `curb-weight`, `city-mpg`, `width` - already cleaned (`"?"` → NaN) |
#
# ### 🧬 Your class inherits from `Analysis` (the same as last week)
# | You get | What it does |
# |---|---|
# | `MyClass(data)` | checks `data` is a DataFrame (`TypeError`) with the `required_columns` (`ValueError`), stores a **copy** in `self.data`, sets `self.results_ = None` |
# | `self.check_fitted()` | raises `RuntimeError` if `fit()` hasn't been called - call it at the start of every method except `fit()` |
# | `print(obj)` | `MyClass(305 rows, fitted)` |
#
# All cards have **extra arguments** → write your own `__init__` and call `super().__init__(data)` **first**.
#
# ### ⚠️ Three things from Parts 1-2 you will need
# - `MLPClassifier(hidden_layer_sizes=(64,), ...)` / `MLPRegressor(hidden_layer_sizes=(32,), ...)` - always write **`hidden_layer_sizes=`**
#   (in new scikit-learn the first positional argument of `MLPRegressor` is something else!).
# - Networks want **small inputs**: pixels `/ 16`, other columns `StandardScaler` (inside a `make_pipeline`).
# - Choose settings on **training / validation** data (or cross-validation) - the **test** part is opened once.

# ==============================================================================
help(Analysis)

# ==============================================================================
# ---
# # 🃏 The cards
# Class names, method names and arguments are **requirements**. Your file names: **`groups_9_10/w01_groupN_<module>.py`** and
# **`groups_9_10/w01_groupN_page.py`** (e.g. group 2 → `groups_9_10/w01_group2_svm_tuner.py` + `groups_9_10/w01_group2_page.py`).
# The website finds your page by this name.

# ==============================================================================
# ## Card 1 - `digit_reader` - can a network read handwritten order numbers? ✍️
# Works on `digits`. Our shop gets order forms by post; every order number has **6 digits**.
#
# | Method | Does / returns |
# |---|---|
# | `DigitReader(digits, hidden=(64,), alpha=0.0001)` | `required_columns = ["digit"]`; `hidden` must be a **tuple** of positive ints (e.g. `(64,)`, `(32, 16)`), otherwise `ValueError` |
# | `.fit()` | `X` = the `PIXELS` columns, `y` = `digit`; `train_test_split(..., test_size=0.25, random_state=0, stratify=y)`; keep the test part in `self.X_test_` (pixels 0-16) and `self.y_test_`; `MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, max_iter=500, random_state=0)` trained on the pixels **/ 16**; `self.results_` = **dict** `{"accuracy", "baseline_accuracy", "n_train", "n_test"}` (test part; baseline = `DummyClassifier`); returns `self` |
# | `.predict(image)` | the digit (**int**) for ONE image - an 8×8 array or 64 values, 0-16; not 64 values or outside 0-16 → `ValueError` (Task 4!) |
# | `.probabilities(image)` | **Series**, index 0-9: the probability of each digit (3 decimals) |
# | `.confusion()` | **DataFrame** 10×10 on the test images: rows `real 0` … `real 9`, columns `read 0` … `read 9` |
#
# **Business question:** How often will a whole **6-digit** order number be read right? Which digits get confused? How much does a bigger or
# smaller network change it? What happens on **dirty scans** (add noise: `np.clip(image + rng.normal(0, 4, 64), 0, 16)`)?
# **Your page must have:** accuracy next to the baseline · a test-image slider (+ noise slider) → the image, what the network reads, the probabilities.
#
# *Useful:* `from sklearn.neural_network import MLPClassifier`; `from sklearn.dummy import DummyClassifier`;
# `pd.DataFrame(values.reshape(1, 64) / 16, columns=PIXELS)` = one image as a one-row table with the training column names;
# `from sklearn.metrics import confusion_matrix`; on a page: `st.pyplot(show_digit(image).figure)`, `st.bar_chart(series)`

# ==============================================================================
# ## Card 2 - `svm_tuner` - can tuning make last week's return model better? 🎛️
# Works on `customers`. Target: `returned`. Last week's logistic regression reached ~68% (baseline 59%). Does a **tuned SVM** do better?
#
# | Method | Does / returns |
# |---|---|
# | `ReturnTuner(customers, features=("orders", "revenue", "recency_days", "tenure_days", "products"), C_values=(0.1, 1, 10, 100), gamma_values=(0.01, 0.1, 1, 10))` | `required_columns = ["returned"]`; a feature that is not a column → `ValueError` |
# | `.fit()` | `X = np.log1p(features)`; `train_test_split(..., test_size=0.25, random_state=0)`; `GridSearchCV(make_pipeline(StandardScaler(), SVC()), {"svc__C": ..., "svc__gamma": ...}, cv=5)` on the **training** part (keep it in `self.search_`); `self.results_` = **DataFrame** of the mean CV accuracies, index `C`, columns `gamma` (3 decimals); returns `self` |
# | `.best()` | **dict** `{"C", "gamma", "cv_accuracy", "test_accuracy", "logistic_accuracy", "baseline_accuracy"}` - the winner's test accuracy (the test part used **once**), next to a scaled `LogisticRegression` and the baseline on the same test part |
# | `.accuracy(C, gamma)` | the CV accuracy of one setting; a setting that is not in the grid → `ValueError` |
#
# **Business question:** How much did tuning buy compared with the logistic regression - and is that more than the noise? Which settings overfit?
# **Your page must have:** the tuned SVM next to the logistic regression and the baseline · the grid table · two selectors (C, gamma) → CV accuracy.
# ⏱️ `fit()` takes ~10 s (80 SVMs) - fine in the notebook, **the cache on the page is a must**.
#
# *Useful:* `pd.DataFrame(search.cv_results_).pivot_table(index="param_svc__C", columns="param_svc__gamma", values="mean_test_score")`;
# `search.best_params_`, `search.best_score_`, `search.score(X_test, y_test)`; `st.select_slider(label, options, value)`

# ==============================================================================
# ## Card 3 - `early_stop` - how long should a neural network learn? ⏱️
# Works on `titanic`. A network learns epoch by epoch. Too short = it hasn't learned; too long = it **memorises** the training passengers.
#
# | Method | Does / returns |
# |---|---|
# | `TrainingCurve(titanic, hidden=(256, 256), epochs=300)` | `required_columns = ["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]`; `epochs` not an int ≥ 1 → `ValueError` |
# | `.fit()` | `titanic_split(self.data)` → rest + **test**; the rest split again `train_test_split(..., test_size=0.25, random_state=0)` → train + **validation**; `StandardScaler` fitted on train; `MLPClassifier(hidden_layer_sizes=hidden, random_state=0)`; for every epoch: `net.partial_fit(X_train, y_train, classes=[0, 1])` (= one more epoch), then record train and validation accuracy (and the test accuracy in a separate `self.test_scores_` - **not** used for choosing); `self.results_` = **DataFrame** index `epoch` (1, 2, …), columns `train_accuracy`, `val_accuracy` (3 decimals); returns `self` |
# | `.best_epoch()` | the (first) epoch with the highest validation accuracy (int) |
# | `.report()` | **dict** `{"best_epoch", "val_accuracy", "test_at_best", "test_at_end", "train_at_end"}` |
# | `.plot()` | train + validation accuracy per epoch, dashed line at the best epoch; returns the `Axes` |
#
# **Business question:** After how many epochs should we stop? What happens to train and validation accuracy after that? Does the **test** part
# agree with the validation part - and why might it not (how many passengers are in the validation part)? Try a small network `hidden=(16,)`.
# **Your page must have:** the learning curve · best epoch + test accuracy there · a slider "stop after N epochs" → train / validation accuracy and the gap.
#
# *Useful:* `net.partial_fit(...)` continues training where it stopped (`fit` would start again); `self.results_.plot(ax=ax)`;
# `ax.axvline(x, linestyle="--")`; `idxmax()`; scikit-learn can stop by itself: `MLPClassifier(early_stopping=True)`

# ==============================================================================
# ## Card 4 - `nn_forecast` - does a neural network forecast sales better? 📈
# Works on `daily`: `train, test = time_split(daily)` (train = Dec 2010 - Sep 2011, test = Oct - Dec 2011). Last week's best linear model: MAE £12,554.
#
# | Method | Does / returns |
# |---|---|
# | `NetForecaster(train, extra=("day_number",), hidden=(32,), scale_target=True, seed=0)` | `required_columns = ["revenue", "weekday"]`; an `extra` column that is not in the table → `ValueError` |
# | `.fit()` | `X` = `weekday_dummies(self.data)` + the `extra` columns; the network = `make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=hidden, max_iter=5000, random_state=seed))`; if `scale_target`: wrap it in `TransformedTargetRegressor(regressor=..., transformer=StandardScaler())` (revenue ~30,000 → mean 0, std 1); also fit a `LinearRegression` on the same `X`; `self.results_` = **dict** `{"train_mae_net", "train_mae_linear"}` (whole GBP); returns `self` |
# | `.predict(days)` | **NumPy array**: the network's forecast for a table of days (`weekday` + the `extra` columns) - also for **one** day |
# | `.score(test)` | **dict** `{"net", "linear", "baseline"}`: test MAE in whole GBP (baseline = the training mean) |
# | `.seed_spread(test, seeds=range(5))` | **Series** index seed: the network's test MAE for each random seed (same data, same settings) |
#
# **Business question:** Is the network better than the linear regression - with `extra=()`, `("day_number",)`, `("day_number", "temp_mean", "rain_mm")`?
# What happens with `scale_target=False` - and why? How much does the result move with the **seed** alone?
# **Your page must have:** the three MAEs · feature selector + "scale" checkbox · the seed spread · a one-day input → forecast.
#
# *Useful:* `from sklearn.neural_network import MLPRegressor`; `from sklearn.compose import TransformedTargetRegressor`;
# `pd.concat([weekday_dummies(df), df[self.extra]], axis=1)`; MAE = `np.mean(np.abs(actual - predicted))`

# ==============================================================================
# ## Card 5 - `model_arena` - which model prices cars best - fairly compared? 🏁
# Works on `cars`. Four models, the **same** folds, one honest table.
#
# | Method | Does / returns |
# |---|---|
# | `ModelArena(cars, features=("horsepower", "engine-size", "curb-weight", "city-mpg", "width"), folds=5)` | `required_columns = ["price"]`; an unknown feature → `ValueError`; `folds` not an int ≥ 2 → `ValueError` |
# | `.fit()` | drop cars with missing features/price; `KFold(folds, shuffle=True, random_state=0)`; `cross_val_score(model, X, y, cv=folds, scoring="neg_mean_absolute_error")` (minus → MAE) for: `"baseline"` `DummyRegressor()`, `"linear"` `LinearRegression()`, `"knn"` `make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5))`, `"neural_net"` `TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32,), max_iter=5000, random_state=0)), transformer=StandardScaler())`; `self.results_` = **DataFrame** index model, columns `mean_mae`, `std_mae` (whole USD), **best first**; returns `self` |
# | `.winner()` | the name of the model with the lowest mean MAE |
# | `.clear_winner()` | `True` if the second model's mean MAE is higher than the winner's by **more than the winner's std** |
# | `.predict(model_name, **car)` | the price (whole USD) of ONE car from that model, trained on all cars; unknown model or a missing feature → `ValueError` |
# | `.plot()` | bars of `mean_mae` with `std_mae` as error bars; returns the `Axes` |
#
# **Business question:** Which model should the board use? Is the win **clear**, or within the noise of the folds? Try 3 and 10 folds.
# What happens to the neural network **without** `TransformedTargetRegressor` (prices in the thousands)?
# **Your page must have:** the results table + plot · winner + "clear?" · car sliders + model selector → price.
#
# *Useful:* `from sklearn.model_selection import KFold, cross_val_score`; `from sklearn.neighbors import KNeighborsRegressor`;
# `from sklearn.dummy import DummyRegressor`; `pd.DataFrame([car])[self.features]` = one car as a one-row table; `ax.bar(x, y, yerr=std, capsize=6)`

# ==============================================================================
# ## Card 6 - `data_hunger` - more data or a bigger network? 📚
# Works on `digits`. Collecting handwriting samples costs money. Would a **bigger network** do the same job?
#
# | Method | Does / returns |
# |---|---|
# | `DataHunger(digits, sizes=(25, 50, 100, 200, 400, 800, 1347), hidden=(64,))` | `required_columns = ["digit"]`; a size < 10 or > 1347 (the training part) → `ValueError` |
# | `.fit()` | pixels **/ 16**; `train_test_split(..., test_size=0.25, random_state=0, stratify=y)`; for every size `n`: `MLPClassifier(hidden_layer_sizes=hidden, max_iter=1000, random_state=0)` trained on the **first n** training images, tested on **all** test images; `self.results_` = **DataFrame** index `n_train`, columns `train_accuracy`, `test_accuracy` (3 decimals); returns `self` |
# | `.images_needed(target=0.95)` | the smallest `n_train` with test accuracy ≥ target, or `None` |
# | `.bigger_network(n_train, hidden=(256, 256))` | the test accuracy of a **bigger** network trained on the first `n_train` images; `n_train` outside 10 … 1347 → `ValueError` |
# | `.plot()` | the learning curve: train and test accuracy over `n_train` (log x axis); returns the `Axes` |
#
# **Business question:** How many handwriting samples do we need for 90% / 95%? With 100 images: does a 4× bigger network help as much as more data?
# Why is the **train** accuracy useless here?
# **Your page must have:** the learning curve · images needed · a size selector → our network vs the bigger network.
#
# *Useful:* `self.X_train_[:n]` = the first n rows; `self.results_.plot(ax=ax, marker="o", logx=True)`; on the page cache `bigger_network`
# with `@st.cache_data` (it trains a network on every call)

# ==============================================================================
# ---
# # 🛠️ Work area
#
# ## Step 1 - Spec: your module (class, signatures, docstrings)
# Change the file name in the first line (`groups_9_10/w01_groupN_<module>.py`), write the class line, `required_columns`, `__init__` and all
# method signatures + docstrings, bodies `...`. Run the cell to save the file. Then (Step 3) your tests. **Only then** the bodies - with
# Copilot - and re-run this cell after every change.

# ==============================================================================
# (in the notebook this cell writes groups_9_10/w01_group2_svm_tuner.py - that file is uploaded separately)

# ==============================================================================
# ## Step 2 - Import and try it

# ==============================================================================
import w01_group2_svm_tuner as gm

help(gm.ReturnTuner)

# ==============================================================================
tuner = gm.ReturnTuner(customers).fit()       # 16 settings x 5 folds = 80 SVMs (~10 s)
print(tuner)
display(tuner.results_)                          # rows C, columns gamma: mean CV accuracy
print(tuner.best())
print("noise (std of the 5 CV scores of the winner):", tuner.noise())
print("C=1, gamma=0.1 ->", tuner.accuracy(1, 0.1))

# ==============================================================================
# ## Step 3 - Tests
# At least **2 asserts per method** + checks that bad input / a missing `fit()` raise errors. Some ideas:
# ```python
# model = gm.MyAnalysis(digits)
# assert expect_error(model.my_method, error=RuntimeError)     # not fitted yet
# assert expect_error(gm.MyAnalysis, digits, setting=0)        # bad argument -> ValueError
# assert model.fit() is model                                  # fit() returns self
# assert isinstance(model.results_, dict)                      # the right type
# assert expect_error(gm.MyAnalysis, "not a table", error=TypeError)   # comes from Analysis
# ```
# **Check one number by hand** (e.g. the baseline, the number of test rows). **Train vs test:** is the number you report on data the model has
# **not** seen? For a page, also test the **one-row case**: one image, one day, one car.
# Networks are slow-ish: test with **small** settings (`epochs=20`, few `sizes`) - and run the full version once for Step 4.

# ==============================================================================
# ---------- __init__: bad input ----------
assert expect_error(gm.ReturnTuner, "not a table", error=TypeError)                   # from Analysis
assert expect_error(gm.ReturnTuner, customers.drop(columns="returned"))               # missing target
assert expect_error(gm.ReturnTuner, customers, features=("orders", "colour"))         # unknown feature
assert expect_error(gm.ReturnTuner, customers, features=())                           # no features
assert expect_error(gm.ReturnTuner, customers, C_values=(0, 1))                       # C must be > 0
assert expect_error(gm.ReturnTuner, customers, gamma_values=())                       # empty grid

# ---------- before fit(): RuntimeError ----------
small = gm.ReturnTuner(customers, C_values=(1, 10), gamma_values=(0.1, 1))         # small grid = fast tests
assert expect_error(small.best, error=RuntimeError)
assert expect_error(small.accuracy, 1, 0.1, error=RuntimeError)
assert expect_error(small.noise, error=RuntimeError)

# ---------- fit() ----------
assert small.fit() is small                                                          # returns self
assert isinstance(small.results_, pd.DataFrame)
assert list(small.results_.index) == [1, 10] and list(small.results_.columns) == [0.1, 1]   # index C, columns gamma
assert small.results_.round(3).equals(small.results_)                                # 3 decimals
assert len(small.X_test_) == 827 and len(small.X_train_) == 2479                    # 25% of 3306, rounded UP by sklearn
assert customers.shape == (3306, 10)                                                 # our table is not changed

# ---------- best() ----------
b = small.best()
assert set(b) == {"C", "gamma", "cv_accuracy", "test_accuracy", "logistic_accuracy", "baseline_accuracy"}
assert b["cv_accuracy"] == small.results_.max().max()                                # the winner = the max of the grid
assert (b["C"], b["gamma"]) in [(c, g) for c in [1, 10] for g in [0.1, 1]]
assert all(0 <= b[k] <= 1 for k in ["cv_accuracy", "test_accuracy", "logistic_accuracy", "baseline_accuracy"])

# hand check of the baseline: most customers DO come back, so the baseline guesses "returned" for everybody
assert small.y_train_.mean() > 0.5
assert b["baseline_accuracy"] == round(small.y_test_.mean(), 3)                      # 0.594

# ---------- accuracy() ----------
assert small.accuracy(10, 1) == small.results_.loc[10, 1]
assert 0 <= small.accuracy(1, 0.1) <= 1
assert expect_error(small.accuracy, 5, 0.1)                                          # C=5 not in the grid
assert expect_error(small.accuracy, 1, 99)                                           # gamma=99 not in the grid

print("All tests passed ✅")

# ==============================================================================
# ## Step 4 - Answer the business question (use YOUR class)

# ==============================================================================
best = tuner.best()
n_test = len(tuner.X_test_)
gain = best["test_accuracy"] - best["logistic_accuracy"]
print(pd.Series(best))
print(f"\ntuning bought {gain:+.1%} on {n_test} test customers = about {round(gain * n_test)} customers")
print(f"noise: the CV accuracy of the winner wobbles by ± {tuner.noise():.1%} between the 5 folds")
print(f"one test customer = {1 / n_test:.2%} of accuracy")

# Which settings overfit? Train accuracy vs CV accuracy for every setting
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

check = GridSearchCV(make_pipeline(StandardScaler(), SVC()),
                     {"svc__C": list(tuner.C_values), "svc__gamma": list(tuner.gamma_values)},
                     cv=5, return_train_score=True).fit(tuner.X_train_, tuner.y_train_)
fit_table = (pd.DataFrame(check.cv_results_)
               .rename(columns={"param_svc__C": "C", "param_svc__gamma": "gamma"})
               .assign(gap=lambda t: t["mean_train_score"] - t["mean_test_score"])
               [["C", "gamma", "mean_train_score", "mean_test_score", "gap"]]
               .round(3).sort_values("gap", ascending=False))
display(fit_table.head(5))

ax = tuner.results_.T.plot(marker="o", logx=True, figsize=(6, 3), title="CV accuracy per gamma (one line per C)")
ax.axhline(best["logistic_accuracy"], color="grey", linestyle="--", label="logistic (test)")
ax.axhline(best["baseline_accuracy"], color="red", linestyle=":", label="baseline (test)")
ax.set(xlabel="gamma", ylabel="accuracy"); ax.legend(title="C", fontsize=8)
plt.show()

# ==============================================================================
# **Our answer:**
# - **How much did tuning buy?** Almost nothing: the tuned SVM (C = 0.1, gamma = 0.01) reaches **68.6%** on the 827 test customers,
#   the logistic regression **68.0%**, the baseline **59.4%**. The gain is **0.6 points ≈ 5 customers**.
# - **More than the noise?** No. The CV accuracy of the winner wobbles by **± 1.9 points** between the folds - three times the gain.
#   Most of the grid (gamma ≤ 0.1) gives 68-69%: the SVM finds the same simple pattern as the logistic regression.
# - **Which settings overfit?** **Big gamma** (1 and especially 10) with big C: the train accuracy goes up to ~80-90%, the CV accuracy
#   falls to ~60% - almost the baseline. Each customer gets a tiny area of influence, so the SVM memorises the training customers.
# - **Recommendation:** keep the logistic regression - just as good, faster, and it can explain itself (coefficients).

# ==============================================================================
# ## Step 5 - Your page 🌐
# Fill in the template: change the **two import lines** and the `<...>` gaps, add your widget(s). Rules:
# - the **first line** of the docstring = the name of your page in the menu, e.g. `Group 2 - Can tuning make our return model better?`
# - the page **uses your class** - no copy-pasted model code on the page
# - **`@st.cache_resource`**: the function that creates + fits your model runs **once** (per argument value) - otherwise every click retrains
# - **first names only** (the site is public); one-row inputs with **the same columns** your class expects
#
# Test it: run the cell, then `preview()` - the whole site opens; your page is under *Classes 9+10 · w01*.
# After every change: re-run the cell → in the browser **Rerun** (or `R`). A red box on the page = read the last line of the error.

# ==============================================================================
# (in the notebook this cell writes groups_9_10/w01_group2_page.py - that file is uploaded separately)

# ==============================================================================
# preview()                 # the whole class website: open "Classes 9+10 · w01" in the menu -> your page    # notebook only

# ==============================================================================
# stop_preview()    # notebook only

# ==============================================================================
# ## Step 6 - Publish 🚀 (one person, ~5 min)
# Into the folder **`groups_9_10`**. You need a **GitHub account** (free: https://github.com/signup) - one per group is enough.
# The class repository address is on the board / on the Home page of the site.
#
# ⚠️ **Fork FIRST, then create the files in YOUR fork.** (The shortcut *Add file → Create new file* directly in the class repository →
# *Fork this repository* has a known GitHub bug - the fork fails every time. Don't use it.)
#
# **A. Your own copy (fork) - once:**
# - **No fork yet:** open the class repository → button **Fork** (top right) → **Create fork**.
# - **Fork from last week:** open *your* fork (`github.com/<your-name>/alk-intro-to-python`) → **Sync fork → Update branch** - otherwise
#   the folder `groups_9_10` is missing there.
#
# Check the address bar: from now on you are in **`github.com/<your-name>/...`**, not in `kciech/...`.
#
# **B. Your two files - in YOUR fork** (first the module, then the page):
# 1. Click the folder **`groups_9_10`** (not `groups`!) → **Add file → Create new file**.
# 2. File name: exactly `w01_groupN_<module>.py` for the module, `w01_groupN_page.py` for the page - with **today's** group number N
#    (you are already inside `groups_9_10/`; a wrong name = your page is not in the menu). Open your file in VS Code → `Ctrl+A`, `Ctrl+C` →
#    paste it into GitHub.
# 3. **Commit changes…** → *Commit directly to the `main` branch* → **Commit changes**. Then the second file the same way.
#
# **C. ONE pull request with both files:**
# 1. On the main page of your fork: **Contribute → Open pull request**. Check: *base repository* = `kciech/alk-intro-to-python`, and
#    **Files changed** shows your 2 files in `groups_9_10/`.
# 2. Title: `w01 group N (9+10)` → **Create pull request**.
# 3. Tell the instructor "pull request sent". After the **merge** the page appears on the live site within ~1-2 minutes, in the menu
#    *Classes 9+10 · w01*. The first visit trains your model (cache!) - wait a few seconds.
#
# **Something wrong?** Edit the file in *your fork* (✏️) → paste the new version → *Commit changes*. Not merged yet → the open pull request
# updates by itself. Already merged → **Contribute → Open pull request** again. ***No GitHub at all?*** Send the two files to the
# instructor (Blackboard) - Plan B.

# ==============================================================================
# ## Step 7 - Peer check (if you have 3 minutes) 🔄
# Open the page of the next group (group 1 → 2, …, last → 1). Use **only the page**. Then write below and tell them:
# - Did I understand the question and the answer without asking? ____
# - Did the widget work? Was it fast after the first click? ____
# - One suggestion: ____

# ==============================================================================
# ---
# ## 🤖 AI log (required - this is your disclosure)
# | # | Tool | Prompt (what we asked) | What was wrong / what we changed |
# |---|---|---|---|
# | 1 | | | |
# | 2 | | | |
# | 3 | | | |
#
# ## 👥 Who did what
# | Name (full name - this notebook is NOT public) | Contribution (module / tests / page / publishing / presentation) |
# |---|---|
# | | |
# | | |
# | | |
# | | |
