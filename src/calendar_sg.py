"""Singapore public holidays and MOE school holidays, 2025-2027.

Sources:
- Public holidays: MOM, https://www.mom.gov.sg/employment-practices/public-holidays
- School holidays: MOE, https://www.moe.gov.sg/calendar

When a public holiday falls on a Sunday, the following Monday is also a
holiday ("observed"). Both dates are listed, since stalls feel both.
Add a new year here before simulating it.
"""

import pandas as pd

PUBLIC_HOLIDAYS = {
    # 2025
    "2025-01-01": "New Year's Day",
    "2025-01-29": "Chinese New Year",
    "2025-01-30": "Chinese New Year",
    "2025-03-31": "Hari Raya Puasa",
    "2025-04-18": "Good Friday",
    "2025-05-01": "Labour Day",
    "2025-05-03": "Polling Day",
    "2025-05-12": "Vesak Day",
    "2025-06-07": "Hari Raya Haji",
    "2025-08-09": "National Day",
    "2025-10-20": "Deepavali",
    "2025-12-25": "Christmas Day",
    # 2026
    "2026-01-01": "New Year's Day",
    "2026-02-17": "Chinese New Year",
    "2026-02-18": "Chinese New Year",
    "2026-03-21": "Hari Raya Puasa",
    "2026-04-03": "Good Friday",
    "2026-05-01": "Labour Day",
    "2026-05-27": "Hari Raya Haji",
    "2026-05-31": "Vesak Day",
    "2026-06-01": "Vesak Day (observed)",
    "2026-08-09": "National Day",
    "2026-08-10": "National Day (observed)",
    "2026-11-08": "Deepavali",
    "2026-11-09": "Deepavali (observed)",
    "2026-12-25": "Christmas Day",
    # 2027
    "2027-01-01": "New Year's Day",
    "2027-02-06": "Chinese New Year",
    "2027-02-07": "Chinese New Year",
    "2027-02-08": "Chinese New Year (observed)",
    "2027-03-10": "Hari Raya Puasa",
    "2027-03-26": "Good Friday",
    "2027-05-01": "Labour Day",
    "2027-05-17": "Hari Raya Haji",
    "2027-05-20": "Vesak Day",
    "2027-08-09": "National Day",
    "2027-10-28": "Deepavali",
    "2027-12-25": "Christmas Day",
}

# (first day, last day) of each MOE vacation, inclusive.
SCHOOL_HOLIDAYS = [
    # 2025
    ("2025-01-01", "2025-01-01"),  # school starts 2 Jan
    ("2025-03-15", "2025-03-23"),
    ("2025-05-31", "2025-06-29"),
    ("2025-09-06", "2025-09-14"),
    ("2025-11-22", "2025-12-31"),
    # 2026
    ("2026-01-01", "2026-01-01"),  # school starts 2 Jan
    ("2026-03-14", "2026-03-22"),
    ("2026-05-30", "2026-06-28"),
    ("2026-09-05", "2026-09-13"),
    ("2026-11-21", "2026-12-31"),
    # 2027
    ("2027-01-01", "2027-01-03"),  # school starts 4 Jan
    ("2027-03-13", "2027-03-21"),
    ("2027-05-29", "2027-06-27"),
    ("2027-09-04", "2027-09-12"),
    ("2027-11-20", "2027-12-31"),
]

FIRST_DATE = pd.Timestamp("2025-01-01")
LAST_DATE = pd.Timestamp("2027-12-31")


def check_covered(dates: pd.DatetimeIndex) -> None:
    """Fail loudly rather than treat an unlisted year as having no holidays."""
    if dates.min() < FIRST_DATE or dates.max() > LAST_DATE:
        raise ValueError(
            f"Holidays are only listed from {FIRST_DATE:%Y-%m-%d} to "
            f"{LAST_DATE:%Y-%m-%d}. Add the missing year to src/calendar_sg.py."
        )


def closed_dates() -> set[pd.Timestamp]:
    """Days the stall does not open: Chinese New Year, observed day included."""
    return {
        pd.Timestamp(d) for d, name in PUBLIC_HOLIDAYS.items()
        if name.startswith("Chinese New Year")
    }


def public_holiday_dates() -> set[pd.Timestamp]:
    return {pd.Timestamp(d) for d in PUBLIC_HOLIDAYS}


def school_holiday_dates() -> set[pd.Timestamp]:
    dates = set()
    for start, end in SCHOOL_HOLIDAYS:
        dates.update(pd.date_range(start, end))
    return dates
