"""LightGBM forecast of daily plates per dish.

Run from the project root, after src.simulate:
    python -m src.model

Trains on data before the test period, then compares with the baseline.
"""

import lightgbm as lgb
import pandas as pd

from src.baseline import same_day_last_week
from src.evaluate import score_by_dish, time_split
from src.simulate import OUTPUT as SALES_CSV

# The last 3 months of the training data choose the number of trees. The test
# period is never used for that, or its score would look better than it is.
VALID_MONTHS = 3
MAX_TREES = 2000

# `expected` must never be listed here: it is the simulator's hidden answer.
FEATURES = [
    "dish",
    "day_of_week",
    "is_public_holiday",
    "is_school_holiday",
    "is_payday",
    "is_rain",
    "same_day_last_week",
    "recent_average",
]

PARAMS = {
    "objective": "poisson",  # whole-number counts; effects multiply
    "learning_rate": 0.03,
    "num_leaves": 8,         # small trees: there are only ~2,000 rows
    "min_child_samples": 20,
    "seed": 42,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}


def add_features(sales: pd.DataFrame) -> pd.DataFrame:
    """Add past-sales features.

    They only use sales from 7 or more days ago, so the same model can
    forecast any of the next 7 days. Days with 0 sales (closed) count as
    missing, so a closure does not drag down later forecasts.
    """
    out = sales.sort_values(["dish", "date"]).copy()
    open_sales = out.assign(qty_sold=out["qty_sold"].where(out["qty_sold"] > 0))
    out["same_day_last_week"] = same_day_last_week(open_sales)
    # Mean of the 28 days ending 7 days ago. Assumes one row per dish per day.
    out["recent_average"] = open_sales.groupby("dish")["qty_sold"].transform(
        lambda s: s.shift(7).rolling(28, min_periods=7).mean()
    )
    out["dish"] = out["dish"].astype("category")
    return out


def train(history: pd.DataFrame) -> lgb.Booster:
    """Pick the number of trees on recent data, then refit on all of it."""
    # Closed days are the owner's decision, not demand, so don't learn them.
    history = history[history["qty_sold"] > 0]
    last_day = history["date"].max()
    recent = history["date"] > last_day - pd.DateOffset(months=VALID_MONTHS)

    fit = lgb.Dataset(history.loc[~recent, FEATURES], history.loc[~recent, "qty_sold"])
    valid = lgb.Dataset(
        history.loc[recent, FEATURES], history.loc[recent, "qty_sold"], reference=fit
    )
    trial = lgb.train(
        PARAMS, fit, MAX_TREES, valid_sets=[valid],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    everything = lgb.Dataset(history[FEATURES], history["qty_sold"])
    return lgb.train(PARAMS, everything, trial.best_iteration)


def main() -> None:
    sales = add_features(pd.read_csv(SALES_CSV, parse_dates=["date"]))
    sales["baseline"] = same_day_last_week(sales)
    history, test = time_split(sales)

    model = train(history)
    test["model"] = model.predict(test[FEATURES])

    print(f"Trees: {model.num_trees()}")
    columns = {"baseline": "baseline", "model": "LightGBM", "expected": "best possible"}
    scores = pd.concat(
        {label: score_by_dish(test, col) for col, label in columns.items()}, axis=1
    )
    for metric in ["MAE", "MAPE"]:
        print(f"\n{metric}:")
        print(scores.xs(metric, axis=1, level=1).round(1))

    importance = pd.Series(model.feature_importance("gain"), index=FEATURES)
    print("\nShare of what the model learned from each feature (%):")
    print((importance / importance.sum() * 100).sort_values(ascending=False).round(1))


if __name__ == "__main__":
    main()
