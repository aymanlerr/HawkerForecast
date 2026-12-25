"""Shared train/test split and error metrics, so every model is scored alike."""

import pandas as pd

# Train on everything before this date, test on everything from it onwards.
# Never split randomly: that would let a model learn from the future.
TEST_START = pd.Timestamp("2026-07-01")


def time_split(sales: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    is_test = sales["date"] >= TEST_START
    return sales[~is_test].copy(), sales[is_test].copy()


def score(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """MAE in plates, MAPE in percent.

    MAPE divides by actual sales, so rows with 0 sales (closed days) are left
    out of it. MAE uses every row.
    """
    if predicted.isna().any():
        raise ValueError("predictions contain missing values")
    error = (actual - predicted).abs()
    sold = actual > 0
    return {
        "MAE": error.mean(),
        "MAPE": (error[sold] / actual[sold]).mean() * 100,
    }


def score_by_dish(test: pd.DataFrame, column: str) -> pd.DataFrame:
    """Score the predictions in `column` per dish, plus an "ALL" row."""
    rows = {
        dish: score(group["qty_sold"], group[column])
        for dish, group in test.groupby("dish")
    }
    rows["ALL"] = score(test["qty_sold"], test[column])
    return pd.DataFrame(rows).T
