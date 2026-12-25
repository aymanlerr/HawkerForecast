"""Simulate daily dish sales for one hawker stall.

Run from the project root:
    python -m src.simulate

Writes data/sales.csv with one row per (date, dish).

How it works:
    qty_sold = noise( base_demand
                      * weekday_effect
                      * rain_effect
                      * holiday_effect
                      * payday_effect )

Each effect is a multiplier: 1.0 = no change, 1.2 = 20% more, 0.8 = 20% less.
The multipliers are assumptions for a stall near offices, not measured values.
Check their effect in notebooks/01_explore.ipynb after changing any of them.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.calendar_sg import (
    check_covered,
    closed_dates,
    public_holiday_dates,
    school_holiday_dates,
)

START = "2025-01-01"
END = "2026-12-31"
SEED = 42
OUTPUT = Path(__file__).resolve().parent.parent / "data" / "sales.csv"


# ---------------------------------------------------------------------------
# Your stall
# ---------------------------------------------------------------------------

# Plates of each dish sold on a "normal" weekday (no rain, no holiday, not
# payday). Assumes a stall near offices, so weekday lunch is the main crowd.
# These are made-up but plausible numbers, not real sales data.
DISHES = {
    "chicken_rice": 100,    # signature dish
    "char_siew_rice": 50,
    "laksa": 40,            # soupy: may hold up better in the rain
    "wonton_noodle_soup": 30,  # soupy
}
CLOSED_DATES = closed_dates()
SOUPY_DISHES = {"laksa", "wonton_noodle_soup"}

# Chance of rain at lunch, by month. Rough guesses: wettest around the
# Northeast Monsoon (Nov-Jan), driest in February.
RAIN_PROBABILITY = {
    1: 0.35, 2: 0.20, 3: 0.25, 4: 0.30, 5: 0.30, 6: 0.25,
    7: 0.25, 8: 0.25, 9: 0.25, 10: 0.30, 11: 0.40, 12: 0.40,
}

# Monday to Sunday. Office crowd: busier Friday, quiet weekend.
WEEKDAY_MULTIPLIERS = [0.95, 1.0, 1.0, 1.0, 1.1, 0.55, 0.45]


# ---------------------------------------------------------------------------
# Calendar flags
# ---------------------------------------------------------------------------

def is_payday(date: pd.Timestamp) -> bool:
    """True on the last day of the month and the first 3 days of the next."""
    return date.day == date.days_in_month or date.day <= 3


def simulate_rain(dates: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    """Return a True/False array, one per date: did it rain at lunch?

    Each day is drawn independently. Step 1 of the plan later swaps this for
    real data.gov.sg weather.
    """
    probability = dates.month.map(RAIN_PROBABILITY).to_numpy()
    return rng.random(len(dates)) < probability


def calendar_flags(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per day with every flag known in advance (so not the rain)."""
    check_covered(dates)
    public = public_holiday_dates()
    school = school_holiday_dates()

    return pd.DataFrame({
        "date": dates,
        "day_of_week": dates.day_of_week,          # 0 = Monday, 6 = Sunday
        "is_weekend": dates.day_of_week >= 5,
        "is_public_holiday": dates.isin(public),
        "is_school_holiday": dates.isin(school),
        "is_payday": [is_payday(d) for d in dates],
    })


def build_calendar(start: str, end: str, rng: np.random.Generator) -> pd.DataFrame:
    """One row per day with all the flags the effects need."""
    dates = pd.date_range(start, end, freq="D")
    return calendar_flags(dates).assign(is_rain=simulate_rain(dates, rng))


# ---------------------------------------------------------------------------
# Demand effects (multipliers). `day` is one row of the calendar.
# ---------------------------------------------------------------------------

def weekday_effect(day: pd.Series, dish: str) -> float:
    """Office crowd: steady Mon-Thu, busier Friday, quiet weekend."""
    return WEEKDAY_MULTIPLIERS[day["day_of_week"]]


def rain_effect(day: pd.Series, dish: str) -> float:
    """Rain keeps people away, but soupy dishes lose much less."""
    if not day["is_rain"]:
        return 1.0
    return 0.95 if dish in SOUPY_DISHES else 0.80


def holiday_effect(day: pd.Series, dish: str) -> float:
    """Closed for Chinese New Year; quiet on other public holidays.

    Weekends are already quiet, so a public holiday there changes nothing
    more. School holidays cost a little, as some parents take leave.
    """
    if day["date"] in CLOSED_DATES:
        return 0.0
    if day["is_public_holiday"]:
        return 1.0 if day["is_weekend"] else 0.5
    if day["is_school_holiday"]:
        return 0.95
    return 1.0


def payday_effect(day: pd.Series, dish: str) -> float:
    """People spend a bit more around payday."""
    return 1.08 if day["is_payday"] else 1.0


def add_noise(expected: float, rng: np.random.Generator) -> int:
    """Draw a whole number of plates centred on expected (0 stays 0)."""
    return int(rng.poisson(expected))


# ---------------------------------------------------------------------------
# Put it together
# ---------------------------------------------------------------------------

def simulate(start: str = START, end: str = END, seed: int = SEED) -> pd.DataFrame:
    # Separate random streams for rain and sales, so a later `end` only adds
    # days and never changes the earlier ones.
    rain_rng = np.random.default_rng([seed, 0])
    sales_rng = np.random.default_rng([seed, 1])
    calendar = build_calendar(start, end, rain_rng)

    rows = []
    for _, day in calendar.iterrows():
        for dish, base in DISHES.items():
            expected = (
                base
                * weekday_effect(day, dish)
                * rain_effect(day, dish)
                * holiday_effect(day, dish)
                * payday_effect(day, dish)
            )
            rows.append({
                **day.to_dict(),
                "dish": dish,
                "expected": expected,
                "qty_sold": add_noise(expected, sales_rng),
            })

    return pd.DataFrame(rows)


def main() -> None:
    sales = simulate()
    OUTPUT.parent.mkdir(exist_ok=True)
    sales.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(sales):,} rows to {OUTPUT}")
    print(sales.groupby("dish")["qty_sold"].describe().round(1))


if __name__ == "__main__":
    main()
