"""Calendar-month seasonal indexes for a hotel and its competitive set.

The index for a month is that month's average divided by the average
of every monthly observation, expressed as a percent. A January
occupancy of 35 and a baseline of 50 produce an index of 70.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

MONTH_NAMES = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
BASELINE_LABEL = "Historical baseline"
TABLE_COLUMNS = (
    "Month",
    "Avg. Occ.",
    "Avg. ADR",
    "Avg. RevPAR",
    "Occ. Index",
    "ADR Index",
    "RevPAR Index",
)
_METRICS = (
    ("occupancy", "Avg. Occ.", "Occ. Index"),
    ("adr", "Avg. ADR", "ADR Index"),
    ("revpar", "Avg. RevPAR", "RevPAR Index"),
)
_SUBJECT = {"subject", "subject_property", "my property", "my prop"}
_COMP = {
    "comp",
    "comp set",
    "competitive set",
    "competitor",
    "competitive_set",
}


def compute_seasonal_tables(
    monthly: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the subject table and the competitive-set table.

    Each table uses only its own observations. The baseline of a series
    is the average of every monthly observation, not the average of the
    twelve month averages. A blank cell stays blank.

    Args:
        monthly: One row per property-month observation. Required
            columns are ``property``, ``month``, ``occupancy``, and
            ``adr``. ``revpar`` is optional. ``property`` is
            ``subject`` or ``comp``. ``month`` is 1 through 12 or a
            month name.

    Returns:
        The subject frame, then the competitive-set frame. Each has
        January through December and a historical-baseline row.
    """
    prepared = _prepare(monthly)
    subject = _one_table(prepared[prepared["series"] == "subject"])
    comp = _one_table(prepared[prepared["series"] == "comp"])
    return subject, comp


def _prepare(monthly: pd.DataFrame) -> pd.DataFrame:
    """Normalize property and month, and fill a missing RevPAR."""
    required = {"property", "month", "occupancy", "adr"}
    missing = required.difference(monthly.columns)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"Monthly table is missing {names}.")
    frame = monthly.copy()
    if "revpar" not in frame.columns:
        frame["revpar"] = np.nan
    frame["series"] = frame["property"].map(_series)
    frame["month_num"] = frame["month"].map(_month_number)
    frame = frame.dropna(subset=["series", "month_num"])
    frame["month_num"] = frame["month_num"].astype(int)
    missing_revpar = (
        frame["revpar"].isna()
        & frame["occupancy"].notna()
        & frame["adr"].notna()
    )
    frame.loc[missing_revpar, "revpar"] = frame.loc[
        missing_revpar, "occupancy"
    ].map(_occupancy_fraction) * frame.loc[missing_revpar, "adr"]
    return frame


def _series(value: object) -> str | None:
    """Map a property label to subject or comp."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip().lower()
    if text in _SUBJECT:
        return "subject"
    if text in _COMP:
        return "comp"
    return None


def _month_number(value: object) -> int | None:
    """Return 1 through 12, or None when the month is not usable."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (int, np.integer)) and 1 <= int(value) <= 12:
        return int(value)
    if isinstance(value, float) and value.is_integer():
        number = int(value)
        if 1 <= number <= 12:
            return number
    text = str(value).strip().lower()
    if text.isdigit():
        number = int(text)
        if 1 <= number <= 12:
            return number
    for number, name in enumerate(MONTH_NAMES, start=1):
        if text == name.lower() or text[:3] == name[:3].lower():
            return number
    return None


def _occupancy_fraction(occupancy: float) -> float:
    """Return occupancy as a ratio from 0 to 1.

    A value above 1 is a percent. A value of 1 or below is already a
    ratio.
    """
    if occupancy > 1:
        return occupancy / 100
    return float(occupancy)


def _one_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Build one seasonal table from a single series of observations."""
    baselines = {
        column: _mean(frame[column]) if column in frame.columns else np.nan
        for column, _average, _index in _METRICS
    }
    grouped = {}
    if not frame.empty:
        grouped = {
            column: frame.groupby("month_num")[column].mean()
            for column, _average, _index in _METRICS
        }
    rows = []
    for number, name in enumerate(MONTH_NAMES, start=1):
        row = {"Month": name}
        for column, average_name, index_name in _METRICS:
            average = _month_average(grouped.get(column), number)
            row[average_name] = average
            row[index_name] = _index(average, baselines[column])
        rows.append(row)
    baseline = {"Month": BASELINE_LABEL}
    for column, average_name, index_name in _METRICS:
        base = baselines[column]
        baseline[average_name] = base
        if pd.isna(base) or base == 0:
            baseline[index_name] = np.nan
        else:
            baseline[index_name] = 100.0
    rows.append(baseline)
    return pd.DataFrame(rows, columns=list(TABLE_COLUMNS))


def _mean(series: pd.Series) -> float:
    """Average the observations, ignoring blanks."""
    if series.dropna().empty:
        return np.nan
    return float(series.mean(skipna=True))


def _month_average(grouped: pd.Series | None, month: int) -> float:
    """Return one calendar month's average, or blank when it is absent."""
    if grouped is None or month not in grouped.index:
        return np.nan
    value = grouped.loc[month]
    if pd.isna(value):
        return np.nan
    return float(value)


def _index(average: float, baseline: float) -> float:
    """Return the month average as a percent of the baseline."""
    if pd.isna(average) or pd.isna(baseline) or baseline == 0:
        return np.nan
    return float(average) / float(baseline) * 100
