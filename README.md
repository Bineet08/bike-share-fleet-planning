# Bike-share fleet planning

## Recommendation

Pilot commute-hour rebalancing. Working-day commute hours averaged **2.07×** the mean across all hours, including weekends.  
At comparable trip durations, a fleet sized for the commute peak would have more idle capacity at midday, consistent with the CEO’s observation.  
Buy only if the serviceable fleet falls below the commute-P95 requirement at realistic duration and utilization and stockouts persist after the pilot.

- **2.07×** = commute mean / all-hours mean, including weekends.
- **2.27×** = mean of the working-day commute-to-midday ratios.
- **4.62×** = commute P95 / all-other-hours mean (planning ratio).

## Working-day commute versus midday

Across 495 days with complete comparison windows, the mean daily ratio was 2.27 (one-sided lower bound 2.22). Including partial windows gave 2.27 across 498 days. [Hypothesis and test design](hypothesis.md)

## Data quality

The audit found 731 daily rows, 17,379 hourly rows and 165 missing clock hours. Recorded hourly rental counts reconcile with daily totals on 731 dates, including 76 with incomplete hourly records. Missing hours stay unknown, and the model excludes missing targets from scoring.

Reconciliation cannot distinguish zero-rental hours from unrecorded hours because day.csv may aggregate the same rows. Missing timestamps by clock hour (count): 00h (5), 01h (7), 02h (16), 03h (34), 04h (34), 05h (14), 06h (6), 07h (4), 08h (4), 09h (4), 10h (4), 11h (4), 12h (3), 13h (2), 14h (2), 15h (2), 16h (1), 17h (1), 18h (3), 19h (3), 20h (3), 21h (3), 22h (3), 23h (3).

## Day-ahead forecasting

We fit each LightGBM quantile to rentals divided by one plus a weekly rolling mean known at forecast issue, then restore the rental scale. This allows forecasts to grow with recent demand while keeping the fitted model fixed throughout the chronological test.

Train on January–October 2011, select boosting rounds on November–December 2011, and test on 2012. Forecast each hour 24 hours in advance, assuming the count at that cutoff has arrived. Rental lags are 24 and 168 hours. The weekly level averages the preceding 168 hourly slots ending at the cutoff, requiring at least 84 observations. Missing hours stay unknown and rows with missing levels or targets are excluded. Test metrics use actual target-hour weather as a perfect forecast, so they are optimistic.

| Forecast | Matched hours | MAE | RMSE | WAPE |
|---|---:|---:|---:|---:|
| seasonal_naive | 8,684 | 60.61 | 103.99 | 25.78% |
| p50 | 8,684 | 43.34 | 66.73 | 18.43% |
| p50_no_weather | 8,684 | 55.36 | 87.49 | 23.54% |

The baseline uses the same hour last week. The P50 ablation removes all forecast weather inputs and their derived interactions, using identical splits and evaluation hours. Without weather inputs MAE was 55.36 versus 43.34 with observed weather. We expect MAE with real forecasts to fall between these values, although the ablation provides no guaranteed bound. Coverage across all scored test hours was P50 42.51%, P90 82.08%, P95 90.55%. Undercoverage limits the service-level interpretation. [Results by hour and working-day status](outputs/metrics.csv)

## Fleet sizing

The following test-year figures summarize observed rental starts per hour. All other hours includes every hour outside the two working-day commute windows (07–09 and 16–18 inclusive). P95 is the empirical percentile within each segment. **Commute P95 was 4.62× the all-other-hours mean**, independent of duration and utilization.

| Segment | Mean | P95 |
|---|---:|---:|
| Working-day commute | 486.49 | 844.00 |
| All other hours | 182.83 | 533.90 |

![Mean observed rentals by clock hour as a percentage of the busiest clock hour](outputs/hour_profile.png)

### Little’s law scenarios

Multiply hourly rental starts by assumed mean trip duration in hours to estimate bikes in use under steady flow. Divide by assumed target utilization and round up to estimate available fleet. The tables estimate historical requirements from observed rentals. The app applies the same formula to scenario-specific model P95 demand, averaged over matching historical dates.

| Minutes | Utilization | All other hours mean | All other hours P95 | Commute mean | Commute P95 |
|---:|---:|---:|---:|---:|---:|
| 10 | 30% | 102 | 297 | 271 | 469 |
| 10 | 50% | 61 | 178 | 163 | 282 |
| 10 | 70% | 44 | 128 | 116 | 201 |
| 20 | 30% | 204 | 594 | 541 | 938 |
| 20 | 50% | 122 | 356 | 325 | 563 |
| 20 | 70% | 88 | 255 | 232 | 402 |
| 30 | 30% | 305 | 890 | 811 | 1,407 |
| 30 | 50% | 183 | 534 | 487 | 844 |
| 30 | 70% | 131 | 382 | 348 | 603 |

At 20 minutes per trip and 50% utilization, compare the current serviceable fleet with about **325 bikes on average** and **563 bikes at P95** during commute hours.

## Limitations

Empty stations can censor observed rentals. Completed rentals are a lower bound on requests, and fleet scenarios based on those rentals are lower-bound planning estimates **conditional on the assumed durations and utilization**. Citywide aggregates conceal station-level imbalances. The dataset provides no fleet size, inventory, trip durations or failed requests. Only two years of history are available. Treating actual weather as a perfect forecast makes test results optimistic. P95 covered 90.6% of test hours, below its 95% target.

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
