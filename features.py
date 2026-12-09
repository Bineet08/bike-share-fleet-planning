"""Features for predictions issued at the 24 hours before the target."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WEATHER = ["temp", "atemp", "hum", "windspeed"]
RUSH_HOURS = [7, 8, 9, 16, 17, 18]
FEATURES = [
    "hour", "weekday", "hour_sin", "hour_cos", "month_sin", "month_cos",
    "holiday", "workingday", "rush", "working_rush", "holiday_rush",
    "lag_24", "lag_168", "mean_168",
    "weathersit_fc", *[f"{name}_fc" for name in WEATHER],
    "temp_humidity", "bad_weather_rush",
]


def build_features(path=ROOT / "hour.xlsx"):
    source = pd.read_excel(path)
    dates = pd.to_datetime(source.pop("dteday"), format="%Y-%m-%d")
    hours = source.pop("hr")
    if not (dates.notna() & dates.eq(dates.dt.normalize())
            & hours.between(0, 23) & hours.mod(1).eq(0)).all():
        raise ValueError("Invalid date or hour in source")
    source.index = pd.DatetimeIndex(dates + pd.to_timedelta(hours, unit="h"), name="timestamp")
    if source.index.has_duplicates:
        raise ValueError("Duplicate hourly timestamps")
    source = source.sort_index()
    grid = pd.date_range(source.index.min(), source.index.max(), freq="h", name="timestamp")
    frame = source.reindex(grid)
    frame["hour"] = grid.hour
    frame["weekday"] = grid.day_of_week
    for name, values, period in (("hour", grid.hour, 24), ("month", grid.month - 1, 12)):
        angle = 2 * np.pi * values / period
        frame[f"{name}_sin"] = np.sin(angle)
        frame[f"{name}_cos"] = np.cos(angle)

    frame["rush"] = grid.hour.isin(RUSH_HOURS).astype(int)
    frame["working_rush"] = frame["workingday"] * frame["rush"]
    frame["holiday_rush"] = frame["holiday"] * frame["rush"]

    for lag in (24, 168):
        frame[f"lag_{lag}"] = frame["cnt"].shift(lag)
    frame["mean_168"] = frame["cnt"].shift(24).rolling(168, min_periods=84).mean()
    for name in WEATHER + ["weathersit"]:
        frame[f"{name}_fc"] = frame[name]
    frame["temp_humidity"] = frame["temp_fc"] * frame["hum_fc"]
    frame["bad_weather_rush"] = frame["weathersit_fc"].ge(3) * frame["rush"]

    metadata = ["cnt", "season", "weathersit"]
    return frame[[*FEATURES, *metadata]].astype(float)


if __name__ == "__main__":
    data = build_features()
    print(data[FEATURES].isna().sum().to_string())
    print(f"Grid hours: {len(data):,} | observed targets: {data['cnt'].count():,}")
