# Do working-day commute hours warrant targeted rebalancing?

For each working day, divide mean hourly completed rentals during 07:00–09:59 and 16:00–18:59 by mean hourly completed rentals during 10:00–15:59. Give each eligible day equal weight. Require six observed hours per window and a positive midday mean. A sensitivity check accepts partial windows.

The null is that the population mean daily ratio is at most 1.5. The alternative exceeds 1.5. This operational threshold represents a 50% increase over midday. It was specified for this revised analysis after earlier exploration of the dataset.

Resample contiguous four-week blocks 10,000 times and use the fifth percentile as the one-sided 95% lower confidence bound. A bound above the threshold supports a commute-hour rebalancing pilot. A ratio near or below the threshold weakens the case for targeting commutes and makes a broader fleet constraint more plausible. Distinguishing these explanations requires station inventory and missed pickup data. See the generated results in [README.md](README.md).

A 50% uplift over midday is a practical screening threshold for testing targeted bike moves. Demand concentration alone cannot establish shortages without stockout data.
