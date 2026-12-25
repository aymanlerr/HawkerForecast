"""Baseline forecast: tomorrow sells the same as the same day last week.

Run from the project root, after src.simulate:
    python -m src.baseline

Any real model has to beat this to be worth using.
"""

import pandas as pd

from src.evaluate import score_by_dish, time_split
from src.simulate import OUTPUT as SALES_CSV


def same_day_last_week(sales: pd.DataFrame) -> pd.Series:
    """Sales of the same dish 7 days earlier, aligned to the index of `sales`.

    Looks up by date rather than shifting rows, so gaps in the data give a
    missing value instead of silently using the wrong day.
    """
    past = sales.set_index(["date", "dish"])["qty_sold"]
    keys = pd.MultiIndex.from_arrays(
        [sales["date"] - pd.Timedelta(days=7), sales["dish"]]
    )
    return pd.Series(past.reindex(keys).to_numpy(), index=sales.index)


def main() -> None:
    sales = pd.read_csv(SALES_CSV, parse_dates=["date"])
    sales["baseline"] = same_day_last_week(sales)
    _, test = time_split(sales)

    print(f"Test period: {test['date'].min():%Y-%m-%d} to {test['date'].max():%Y-%m-%d}")
    print("\nSame day last week:")
    print(score_by_dish(test, "baseline").round(1))

    # `expected` is the simulator's true average before random noise. No model
    # can be expected to beat it, so it shows how much room is left.
    print("\nBest possible (simulator's noise-free value):")
    print(score_by_dish(test, "expected").round(1))


if __name__ == "__main__":
    main()
