"""Train and evaluate day-ahead LightGBM forecasts."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import FEATURES, ROOT, build_features

QUANTILES = {"p50": 0.50, "p90": 0.90, "p95": 0.95}


def point_metrics(actual, predicted):
    error = predicted - actual
    volume = actual.abs().sum()
    return {
        "mae": error.abs().mean(),
        "rmse": np.sqrt(error.pow(2).mean()),
        "wape_pct": 100 * error.abs().sum() / volume if volume else np.nan,
    }


def evaluate(predictions):
    groups = [("overall", "all", predictions)]
    for name in ("hour", "workingday"):
        groups.extend((name, int(value), group) for value, group in predictions.groupby(name))

    rows = []
    for segment, value, group in groups:
        common = group.dropna(subset=["seasonal_naive"])
        for model, sample in (("seasonal_naive", common), ("p50_matched", common), ("p50", group)):
            column = "seasonal_naive" if model == "seasonal_naive" else "p50"
            rows.append({
                "segment": segment, "value": value, "model": model, "n": len(sample),
                **point_metrics(sample["cnt"], sample[column]),
            })
    return pd.DataFrame(rows)


def quantile_metrics(predictions):
    rows = []
    for column, alpha in QUANTILES.items():
        residual = predictions["cnt"] - predictions[column]
        rows.append({
            "quantile": column,
            "coverage_pct": 100 * residual.le(0).mean(),
            "pinball_loss": np.maximum(alpha * residual, (alpha - 1) * residual).mean(),
        })
    return pd.DataFrame(rows)


def write_fleet_tables(predictions, output):
    commute = predictions.workingday.eq(1) & predictions.rush.eq(1)
    labels = np.where(commute, "Working-day commute", "All other hours")
    segments = predictions.cnt.groupby(labels).agg(hours="size", mean="mean", p95=lambda x: x.quantile(.95))
    segments["relative_to_average"] = segments["mean"] / predictions.cnt.mean()
    segments.to_csv(output / "segments.csv", index_label="segment")
    scenarios = []
    for duration in (10, 20, 30):
        for utilization in (.3, .5, .7):
            row = {"minutes": duration, "utilization": utilization}
            for segment, values in segments.iterrows():
                for metric in ("mean", "p95"):
                    row[f"{segment} {metric}"] = int(np.ceil(values[metric] * duration / 60 / utilization))
            scenarios.append(row)
    pd.DataFrame(scenarios).to_csv(output / "fleet_sensitivity.csv", index=False)
    profile = predictions.groupby("hour").cnt.mean().rename("mean_rentals").to_frame()
    profile["percent_of_peak"] = 100 * profile.mean_rentals / profile.mean_rentals.max()
    profile.to_csv(output / "hour_profile.csv")


def fit_quantile(train, validation, alpha, features=FEATURES):
    training = lgb.Dataset(train[features], label=train["cnt"] / (train["mean_168"] + 1))
    tuning = lgb.Dataset(validation[features], label=validation["cnt"] / (validation["mean_168"] + 1), reference=training)
    settings = {
        "objective": "quantile",
        "alpha": alpha,
        "learning_rate": 0.045,
        "num_leaves": 24,
        "min_data_in_leaf": 50,
        "seed": 42,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": 2,
        "verbosity": -1,
    }
    return lgb.train(settings, training, num_boost_round=600, valid_sets=[tuning],
                     callbacks=[lgb.early_stopping(40, verbose=False)])


def run(output):
    observed = build_features().dropna(subset=["cnt", "mean_168"])
    train = observed.loc[:"2011-10-31"]
    validation = observed.loc["2011-11-01":"2011-12-31"]
    test = observed.loc["2012-01-01":]
    print(f"Observed rows | train {len(train):,}, validation {len(validation):,}, test {len(test):,}")

    predictions = pd.DataFrame(index=test.index)
    for column in [*FEATURES, "cnt", "season", "weathersit"]:
        predictions[column] = test[column]
    predictions["weekday"] = test.index.day_of_week
    predictions["seasonal_naive"] = test["lag_168"]
    pair = predictions.dropna(subset=["seasonal_naive"])
    print("Weekly baseline:", point_metrics(pair["cnt"], pair["seasonal_naive"]))

    output.mkdir(parents=True, exist_ok=True)
    for column, alpha in QUANTILES.items():
        model = fit_quantile(train, validation, alpha)
        predictions[column] = np.maximum(0, model.predict(test[FEATURES], num_threads=2) * (test["mean_168"] + 1))
        model.save_model(str(output / f"{column}.txt"))
        if column == "p50":
            gain = pd.DataFrame({"feature": FEATURES, "gain": model.feature_importance("gain")})
            gain = gain.sort_values("gain", ascending=False)
            gain.to_csv(output / "feature_importance.csv", index=False)
            print("Top P50 features by split gain:", ", ".join(gain["feature"].head(5)))

    # Anchor the median and fix crossing by raising upper estimates.
    crossings = predictions["p50"].gt(predictions["p90"]) | predictions["p90"].gt(predictions["p95"])
    print(f"Crossing quantiles adjusted: {crossings.sum()} rows")
    predictions["p90"] = predictions[["p50", "p90"]].max(axis=1)
    predictions["p95"] = predictions[["p90", "p95"]].max(axis=1)
    dry_features = [name for name in FEATURES if not name.endswith("_fc")
                    and name not in ("bad_weather_rush", "temp_humidity")]
    ablation = fit_quantile(train, validation, .5, dry_features)
    predictions["p50_no_weather"] = np.maximum(0, ablation.predict(test[dry_features], num_threads=2)
                                                * (test.mean_168 + 1))
    matched = predictions.dropna(subset=["seasonal_naive"])
    comparison = [{"model": name, "n": len(matched), **point_metrics(matched.cnt, matched[name])}
                  for name in ("seasonal_naive", "p50", "p50_no_weather")]
    pd.DataFrame(comparison).to_csv(output / "ablation.csv", index=False)
    metrics = evaluate(predictions)
    quantiles = quantile_metrics(predictions)
    write_fleet_tables(predictions, output)
    predictions.to_csv(output / "predictions.csv")
    metrics.to_csv(output / "metrics.csv", index=False)
    quantiles.to_csv(output / "quantile_metrics.csv", index=False)
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(quantiles.to_string(index=False))
    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    run(parser.parse_args().output)
