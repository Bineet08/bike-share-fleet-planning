"""Run the paired working-day analysis described in hypothesis.md."""

import numpy as np

import pandas as pd
from features import ROOT, build_features


def estimate(frame, complete_only):
    observed = frame.loc[frame["workingday"].eq(1) & frame["cnt"].notna()].copy()
    observed = observed.loc[observed["hour"].between(7, 18)]
    observed["day"] = observed.index.normalize()
    groups = observed.groupby(["day", "rush"])["cnt"]
    means = groups.mean().unstack()
    counts = groups.size().unstack(fill_value=0)
    eligible = counts[0].eq(6) & counts[1].eq(6) if complete_only else counts.gt(0).all(axis=1)
    difference = (means[1] / means[0]).loc[eligible & means[0].gt(0)]
    weekly = difference.resample("W-SUN").agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(42)
    block_size = 4
    blocks = rng.integers(0, len(weekly) - block_size + 1,
                         size=(10_000, int(np.ceil(len(weekly) / block_size))))
    indices = (blocks[..., None] + np.arange(block_size)).reshape(len(blocks), -1)
    samples = weekly[indices[:, :len(weekly)]].sum(axis=1)
    lower = np.quantile(samples[:, 0] / samples[:, 1], 0.05)
    return len(difference), difference.mean(), lower


if __name__ == "__main__":
    data = build_features()
    rows = [estimate(data, complete) for complete in (True, False)]
    results = pd.DataFrame(rows, columns=["days", "ratio", "lower95"], index=["complete", "available"])
    (ROOT / "outputs").mkdir(exist_ok=True)
    results.to_csv(ROOT / "outputs/hypothesis.csv")
    print(results)
