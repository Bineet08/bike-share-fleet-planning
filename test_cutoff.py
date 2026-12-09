import unittest
import pandas as pd
from features import build_features


class ForecastCutoffTest(unittest.TestCase):
    def test_weekly_level_ends_at_cutoff(self):
        frame = build_features()
        # Compute means on the original timestamps, then look them up at issue time.
        at_issue = frame.cnt.rolling("168h", min_periods=84, closed="right").mean()
        expected = at_issue.reindex(frame.index - pd.Timedelta(hours=24))
        pd.testing.assert_series_equal(frame.mean_168.reset_index(drop=True),
                                       expected.reset_index(drop=True), check_names=False)
