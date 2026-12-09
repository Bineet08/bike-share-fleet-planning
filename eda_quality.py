"""Audit the supplied bike-share files without modifying either source."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PERIOD = ("2011-01-01", "2012-12-31")
COUNTS = ["casual", "registered", "cnt"]
WEATHER_SCALES = {"temp": 41, "atemp": 50, "hum": 100, "windspeed": 67}
CODES = {
    "season": (1, 4), "yr": (0, 1), "mnth": (1, 12), "holiday": (0, 1),
    "weekday": (0, 6), "workingday": (0, 1), "weathersit": (1, 4),
}


def audit_file(raw, name, hourly):
    print(f"\n## {name} | {len(raw):,} rows")
    print("Source dtypes:", raw.dtypes.astype(str).to_dict())
    missing = raw.isna().sum()
    print("Missing cells by column:", missing[missing.gt(0)].to_dict() or "none")
    print("Exact duplicate rows beyond the first:", int(raw.duplicated().sum()))
    codes = {**CODES, **({"hr": (0, 23)} if hourly else {})}
    numeric = ["instant", *codes, *WEATHER_SCALES, *COUNTS]
    required = {"dteday", *numeric}
    if absent := required.difference(raw.columns):
        raise ValueError(f"{name} is missing required columns: {sorted(absent)}")

    frame = raw.copy()
    frame["dteday"] = pd.to_datetime(raw["dteday"], format="%Y-%m-%d", errors="coerce")
    frame[numeric] = raw[numeric].apply(pd.to_numeric, errors="coerce")
    introduced = (raw[list(required)].notna() & frame[list(required)].isna()).sum()
    print("Values lost during parsing:", introduced[introduced.gt(0)].to_dict() or "none")
    date = frame["dteday"]
    valid_date = date.between(*map(pd.Timestamp, PERIOD)) & date.eq(date.dt.normalize())
    print("Missing, invalid or out-of-period dates:", int((~valid_date).sum()))
    invalid = {}
    for column, (lower, upper) in codes.items():
        values = frame[column]
        invalid[column] = int((~(values.between(lower, upper) & values.mod(1).eq(0))).sum())
    print("Missing or invalid category codes:", {k: v for k, v in invalid.items() if v} or "none")
    expected_weekday = (date.dt.day_of_week + 1) % 7
    expected_working = (~expected_weekday.isin([0, 6]) & frame["holiday"].eq(0)).astype(int)
    calendar_ok = (
        frame["yr"].eq(date.dt.year - 2011)
        & frame["mnth"].eq(date.dt.month)
        & frame["weekday"].eq(expected_weekday)
        & frame["workingday"].eq(expected_working)
    )
    print("Calendar inconsistencies on valid dates:", int((valid_date & ~calendar_ok).sum()))
    instant = frame["instant"]
    print("Duplicate record IDs beyond the first:", int(instant.dropna().duplicated().sum()))

    counts = frame[COUNTS]
    valid_counts = (np.isfinite(counts) & counts.ge(0) & counts.mod(1).eq(0)).all(axis=1)
    mismatch = valid_counts & counts["casual"].add(counts["registered"]).ne(counts["cnt"])
    print(f"Invalid count rows: {(~valid_counts).sum()} | casual + registered mismatches: {mismatch.sum()}")
    print("Action: preserve source values; investigate failed checks before using affected rows.")

    for column, scale in WEATHER_SCALES.items():
        values = frame[column]
        outside = int((~values.between(0, 1) & values.notna()).sum())
        print(f"{column}: normalized range [{values.min():.6g}, {values.max():.6g}], "
              f"outside [0, 1]={outside}, zeros={values.eq(0).sum()}; "
              f"Readme-scaled range [{values.min() * scale:.3g}, {values.max() * scale:.3g}]")
    print("Action: retain normalized values. Range checks cannot verify the divisors without raw weather.")

    demand = frame.loc[valid_counts & ~mismatch, "cnt"]
    q1, q3 = demand.quantile([0.25, 0.75])
    lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    print(f"Rental outliers by 1.5×IQR: below {lower:g} = {demand.lt(lower).sum()}, "
          f"above {upper:g} = {demand.gt(upper).sum()}, max = {demand.max():g}")
    print("Action: retain statistical extremes because real peaks matter for capacity planning.")

    valid_key = valid_date.copy()
    timestamp = date
    if hourly:
        hour = frame["hr"]
        valid_hour = hour.between(0, 23) & hour.mod(1).eq(0)
        valid_key &= valid_hour
        timestamp = date + pd.to_timedelta(hour.where(valid_hour), unit="h")
    valid_timestamps = pd.DatetimeIndex(timestamp[valid_key])
    repeated = timestamp.duplicated(keep=False) & valid_key
    print(f"Invalid timestamp keys: {(~valid_key).sum()} | rows sharing a key: {repeated.sum()}")
    print("Chronological source order:", valid_timestamps.is_monotonic_increasing)
    end = pd.Timestamp(PERIOD[1]) + pd.Timedelta(hours=23 if hourly else 0)
    grid = pd.date_range(PERIOD[0], end, freq="h" if hourly else "D")
    gaps = grid.difference(valid_timestamps)
    print(f"Missing {'hours' if hourly else 'days'}: {len(gaps)} of {len(grid)}")
    if len(gaps):
        print("First missing timestamps:", list(gaps[:10].astype(str)))
        if hourly:
            print("Missing hours by clock hour:", pd.Series(gaps.hour).value_counts().sort_index().to_dict())
    print("Action: leave gaps unknown; build future lag features by timestamp.")
    if hourly:
        frame.attrs["missing_by_hour"] = pd.Series(gaps.hour).value_counts().reindex(range(24), fill_value=0).sort_index().to_dict()
    frame.attrs["missing_slots"] = len(gaps)
    frame.attrs["source_rows"] = len(raw)
    frame["usable"] = valid_key & ~repeated & valid_counts & ~mismatch
    return frame.loc[valid_date]


def reconcile(day, hour):
    print("\n## Daily rental reconciliation")
    usable = hour.loc[hour["usable"]]
    hourly_sums = usable.groupby("dteday")[COUNTS].sum()
    hourly_rows = usable.groupby("dteday").size()
    daily = day.loc[day["usable"]].set_index("dteday")[COUNTS]
    aligned = daily.join(hourly_sums.add_suffix("_hour"), how="outer").join(hourly_rows.rename("hours"))
    comparable = aligned["cnt"].notna() & aligned["hours"].notna()
    complete = aligned["hours"].eq(24)
    delta = aligned[COUNTS] - aligned[[f"{c}_hour" for c in COUNTS]].set_axis(COUNTS, axis=1)
    for label, group in (("24 usable hours", comparable & complete),
                         ("1–23 usable hours", comparable & ~complete)):
        differences = delta.loc[group]
        match = differences.eq(0).all(axis=1)
        print(f"{label}: {len(match)} days, {match.sum()} exact matches, {(~match).sum()} mismatches")
        print("Nonzero differences by field:", differences.ne(0).sum().to_dict())
        if (~match).any():
            print("First mismatches (daily minus hourly):")
            print(differences.loc[~match].head().to_string())
    print("Dates present in only one usable source:",
          int(aligned["cnt"].isna().sum()), "hourly-only,",
          int(aligned["hours"].isna().sum()), "daily-only")
    print("Action: leave missing hourly counts unknown even when daily totals agree. "
          "Reconcile additive rental counts only; weather and calendar codes are not additive.")

    return int(delta.loc[comparable].eq(0).all(axis=1).sum()), int((comparable & ~complete).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    directory = parser.parse_args().data_dir
    daily = audit_file(pd.read_csv(directory / "day.csv"), "day.csv", hourly=False)
    hourly = audit_file(pd.read_excel(directory / "hour.xlsx"), "hour.xlsx", hourly=True)
    matches, incomplete = reconcile(daily, hourly)
    output = directory / "outputs"
    output.mkdir(exist_ok=True)
    pd.Series(hourly.attrs["missing_by_hour"], name="missing").rename_axis("hour").to_csv(output / "missing_by_hour.csv")
    pd.DataFrame([dict(days=daily.attrs["source_rows"], hours=hourly.attrs["source_rows"],
                       missing_hours=hourly.attrs["missing_slots"], matching_days=matches,
                       incomplete_days=incomplete)]).to_csv(output / "quality.csv", index=False)


if __name__ == "__main__":
    main()
