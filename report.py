"""Generate the submission README from the latest analysis outputs."""

from matplotlib.figure import Figure
import pandas as pd
from features import ROOT


def generate():
    directory = ROOT / "outputs"
    matched = pd.read_csv(directory / "ablation.csv")
    quality = pd.read_csv(directory / "quality.csv").iloc[0]
    segments = pd.read_csv(directory / "segments.csv").set_index("segment")
    commute = segments.loc["Working-day commute"]
    offpeak = segments.loc["All other hours"]
    profile = pd.read_csv(directory / "hour_profile.csv")
    figure = Figure(figsize=(8, 3.4), layout="constrained")
    axes = figure.subplots()
    axes.bar(profile.hour, profile.percent_of_peak, color="#227381")
    axes.set(xlabel="Clock hour", ylabel="Percent of busiest hour", xticks=range(0, 24, 2))
    figure.savefig(directory / "hour_profile.png", dpi=160)
    missing = pd.read_csv(directory / "missing_by_hour.csv")
    hourly_counts = ", ".join(f"{r.hour:02d}h ({r.missing})" for r in missing.itertuples())
    mae = matched.set_index("model").mae
    coverage = pd.read_csv(directory / "quantile_metrics.csv")
    hypothesis = pd.read_csv(directory / "hypothesis.csv", index_col=0)
    fleet = pd.read_csv(directory / "fleet_sensitivity.csv")
    p95_coverage = coverage.loc[coverage["quantile"].eq("p95"), "coverage_pct"].item()
    central = fleet.loc[fleet.minutes.eq(20) & fleet.utilization.eq(.5)].iloc[0]
    primary = hypothesis.loc["complete"]
    sensitivity = hypothesis.loc["available"]
    rows = [f"| {r.model} | {r.n:,} | {r.mae:.2f} | {r.rmse:.2f} | {r.wape_pct:.2f}% |" for r in matched.itertuples()]
    fleet_rows = [f"| {r.minutes:.0f} | {r.utilization:.0%} | " +
                 " | ".join(f"{int(r[name]):,}" for name in fleet.columns[2:]) + " |"
                 for _, r in fleet.iterrows()]
    bounds = ", ".join(f"{r.quantile.upper()} {r.coverage_pct:.2f}%" for r in coverage.itertuples())
    document = f"""# Bike-share fleet planning

## Recommendation

Pilot commute-hour rebalancing. Working-day commute hours averaged **{commute.relative_to_average:.2f}×** the mean across all hours, including weekends.  
At comparable trip durations, a fleet sized for the commute peak would have more idle capacity at midday, consistent with the CEO’s observation.  
Buy only if the serviceable fleet falls below the commute-P95 requirement at realistic duration and utilization and stockouts persist after the pilot.

- **{commute.relative_to_average:.2f}×** = commute mean / all-hours mean, including weekends.
- **{primary.ratio:.2f}×** = mean of the working-day commute-to-midday ratios.
- **{commute.p95 / offpeak["mean"]:.2f}×** = commute P95 / all-other-hours mean (planning ratio).

## Working-day commute versus midday

Across {int(primary.days)} days with complete comparison windows, the mean daily ratio was {primary.ratio:.2f} (one-sided lower bound {primary.lower95:.2f}). Including partial windows gave {sensitivity.ratio:.2f} across {int(sensitivity.days)} days. [Hypothesis and test design](hypothesis.md)

## Data quality

The audit found {quality.days:,} daily rows, {quality.hours:,} hourly rows and {quality.missing_hours:,} missing clock hours. Recorded hourly rental counts reconcile with daily totals on {quality.matching_days:,} dates, including {quality.incomplete_days:,} with incomplete hourly records. Missing hours stay unknown, and the model excludes missing targets from scoring.

Reconciliation cannot distinguish zero-rental hours from unrecorded hours because day.csv may aggregate the same rows. Missing timestamps by clock hour (count): {hourly_counts}.

## Day-ahead forecasting

We fit each LightGBM quantile to rentals divided by one plus a weekly rolling mean known at forecast issue, then restore the rental scale. This allows forecasts to grow with recent demand while keeping the fitted model fixed throughout the chronological test.

Train on January–October 2011, select boosting rounds on November–December 2011, and test on 2012. Forecast each hour 24 hours in advance, assuming the count at that cutoff has arrived. Rental lags are 24 and 168 hours. The weekly level averages the preceding 168 hourly slots ending at the cutoff, requiring at least 84 observations. Missing hours stay unknown and rows with missing levels or targets are excluded. Test metrics use actual target-hour weather as a perfect forecast, so they are optimistic.

| Forecast | Matched hours | MAE | RMSE | WAPE |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

The baseline uses the same hour last week. The P50 ablation removes all forecast weather inputs and their derived interactions, using identical splits and evaluation hours. Without weather inputs MAE was {mae["p50_no_weather"]:.2f} versus {mae["p50"]:.2f} with observed weather. We expect MAE with real forecasts to fall between these values, although the ablation provides no guaranteed bound. Coverage across all scored test hours was {bounds}. Undercoverage limits the service-level interpretation. [Results by hour and working-day status](outputs/metrics.csv)

## Fleet sizing

The following test-year figures summarize observed rental starts per hour. All other hours includes every hour outside the two working-day commute windows (07–09 and 16–18 inclusive). P95 is the empirical percentile within each segment. **Commute P95 was {commute.p95 / offpeak["mean"]:.2f}× the all-other-hours mean**, independent of duration and utilization.

| Segment | Mean | P95 |
|---|---:|---:|
| Working-day commute | {commute["mean"]:.2f} | {commute.p95:.2f} |
| All other hours | {offpeak["mean"]:.2f} | {offpeak.p95:.2f} |

![Mean observed rentals by clock hour as a percentage of the busiest clock hour](outputs/hour_profile.png)

### Little’s law scenarios

Multiply hourly rental starts by assumed mean trip duration in hours to estimate bikes in use under steady flow. Divide by assumed target utilization and round up to estimate available fleet. The tables estimate historical requirements from observed rentals. The app applies the same formula to scenario-specific model P95 demand, averaged over matching historical dates.

| Minutes | Utilization | All other hours mean | All other hours P95 | Commute mean | Commute P95 |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(fleet_rows)}

At {central.minutes:.0f} minutes per trip and {central.utilization:.0%} utilization, compare the current serviceable fleet with about **{central["Working-day commute mean"]:.0f} bikes on average** and **{central["Working-day commute p95"]:.0f} bikes at P95** during commute hours.

## Limitations

Empty stations can censor observed rentals. Completed rentals are a lower bound on requests, and fleet scenarios based on those rentals are lower-bound planning estimates **conditional on the assumed durations and utilization**. Citywide aggregates conceal station-level imbalances. The dataset provides no fleet size, inventory, trip durations or failed requests. Only two years of history are available. Treating actual weather as a perfect forecast makes test results optimistic. P95 covered {p95_coverage:.1f}% of test hours, below its 95% target.

## Run

Use Python 3.12 from the project directory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python eda_quality.py
python hypothesis.py
python model.py
python report.py
python -m unittest test_friday test_cutoff
streamlit run app.py
```

Ask “How many bikes do I need Friday 8am if it rains?” The app sets forecast weather code 3 and reruns all three models for matching Friday mornings, preserving their historical demand levels and other weather inputs. This estimates a typical Friday scenario across dates. The local parser works offline. Setting OPENAI_API_KEY enables optional structured routing. The chart, bike counts and audit table are computed locally. [Dataset dictionary](Readme.txt)
"""
    (ROOT / "README.md").write_text(document)


if __name__ == "__main__":
    generate()
