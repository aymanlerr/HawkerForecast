"""Forecast plates per dish for the next 7 days, for the dashboard.

Run from the project root:
    python -m src.forecast                     # as of today, Singapore time
    python -m src.forecast --as-of 2026-12-20  # as of another day

Meant to run after closing time: today's sales count as known and the first
forecast is for tomorrow. Writes site/forecasts.json.

There is no real stall yet, so the sales history is simulated up to the
as-of date. Swap `load_history` for real sales when they exist.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import requests

from src.calendar_sg import PUBLIC_HOLIDAYS, closed_dates
from src.model import FEATURES, add_features, train
from src.simulate import DISHES, calendar_flags, simulate

HORIZON_DAYS = 7
OUTPUT = Path(__file__).resolve().parent.parent / "site" / "forecasts.json"
WEATHER_URL = "https://api-open.data.gov.sg/v2/real-time/api/four-day-outlook"

# The outlook covers the whole day and the whole island, and mentions showers
# on most days, so "showers" does not mean rain at this stall at lunch. These
# chances are assumptions, to be replaced once there is rain data to check.
RAIN_CHANCE_IF_WET = 0.6
RAIN_CHANCE_IF_DRY = 0.1
WET_WORDS = ("rain", "shower", "drizzle")


def load_history(as_of: pd.Timestamp) -> pd.DataFrame:
    """Daily sales up to and including `as_of`."""
    return simulate(end=as_of.strftime("%Y-%m-%d"))


def parse_outlook(payload: dict) -> dict[pd.Timestamp, str]:
    """Map each date in a data.gov.sg 4-day outlook to its forecast text."""
    record = max(payload["data"]["records"], key=lambda r: r["updatedTimestamp"])
    return {
        pd.Timestamp(day["timestamp"][:10]):
            day["forecast"].get("summary") or day["forecast"]["text"]
        for day in record["forecasts"]
    }


def fetch_outlook() -> dict[pd.Timestamp, str]:
    """The 4-day outlook, or nothing if the service is down or has changed.

    A forecast with typical rain is more useful than no forecast at all.
    """
    try:
        response = requests.get(WEATHER_URL, timeout=20)
        response.raise_for_status()
        return parse_outlook(response.json())
    except (requests.RequestException, KeyError, ValueError, TypeError,
            AttributeError) as error:
        print(f"Warning: no weather forecast, using typical rain ({error!r})",
              file=sys.stderr)
        return {}


def rain_chances(
    dates: pd.DatetimeIndex, outlook: dict[pd.Timestamp, str], history: pd.DataFrame
) -> pd.DataFrame:
    """Chance of rain at lunch per date, and where that number came from."""
    past = history.drop_duplicates("date")
    typical = past.groupby(past["date"].dt.month)["is_rain"].mean()
    rows = []
    for date in dates:
        text = outlook.get(date)
        if text is None:
            chance = typical.get(date.month, past["is_rain"].mean())
            source = "typical for the month"
        else:
            wet = any(word in text.lower() for word in WET_WORDS)
            chance = RAIN_CHANCE_IF_WET if wet else RAIN_CHANCE_IF_DRY
            source = "data.gov.sg"
        rows.append({"date": date, "rain_chance": float(chance),
                     "weather": text, "rain_source": source})
    return pd.DataFrame(rows)


def predict(history: pd.DataFrame, rain: pd.DataFrame) -> pd.DataFrame:
    """Expected plates per dish for every date in `rain`."""
    dates = pd.DatetimeIndex(rain["date"])
    future = calendar_flags(dates).merge(pd.DataFrame({"dish": list(DISHES)}), how="cross")
    future["is_rain"] = False
    data = add_features(pd.concat([history, future], ignore_index=True))
    is_future = data["date"] > history["date"].max()

    model = train(data[~is_future])
    out = data[is_future].copy()
    # Weigh the rainy and dry forecasts by how likely each one is.
    chance = out["date"].map(rain.set_index("date")["rain_chance"])
    dry = model.predict(out[FEATURES].assign(is_rain=False))
    wet = model.predict(out[FEATURES].assign(is_rain=True))
    out["plates"] = chance * wet + (1 - chance) * dry
    out.loc[out["date"].isin(closed_dates()), "plates"] = 0.0
    return out


def to_json(as_of: pd.Timestamp, rain: pd.DataFrame, predicted: pd.DataFrame) -> dict:
    plates = predicted.assign(dish=predicted["dish"].astype(str)).set_index(
        ["date", "dish"])["plates"]
    school = predicted.groupby("date")["is_school_holiday"].first()
    days = []
    for row in rain.itertuples():
        key = row.date.strftime("%Y-%m-%d")
        days.append({
            "date": key,
            "weekday": row.date.day_name(),
            "closed": row.date in closed_dates(),
            "public_holiday": PUBLIC_HOLIDAYS.get(key),
            "school_holiday": bool(school[row.date]),
            "weather": None if pd.isna(row.weather) else row.weather,
            "rain_chance": round(row.rain_chance, 2),
            "rain_source": row.rain_source,
            "plates": {dish: round(plates[row.date, dish]) for dish in DISHES},
        })
    return {
        "generated_at": pd.Timestamp.now(tz="Asia/Singapore").isoformat(timespec="seconds"),
        "sales_known_to": as_of.strftime("%Y-%m-%d"),
        "simulated_sales": True,
        "days": days,
    }


def main() -> None:
    today = pd.Timestamp.now(tz="Asia/Singapore").tz_localize(None).normalize()
    parser = argparse.ArgumentParser(description="Forecast the next 7 days.")
    parser.add_argument("--as-of", type=pd.Timestamp, default=today,
                        help="last day with known sales (default: today)")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    dates = pd.date_range(args.as_of + pd.Timedelta(days=1), periods=HORIZON_DAYS)
    history = load_history(args.as_of)
    rain = rain_chances(dates, fetch_outlook(), history)
    result = to_json(args.as_of, rain, predict(history, rain))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8")
    print(f"Wrote {len(dates)} days to {args.output}")
    print(pd.DataFrame({d["date"]: d["plates"] for d in result["days"]}).T)


if __name__ == "__main__":
    main()
