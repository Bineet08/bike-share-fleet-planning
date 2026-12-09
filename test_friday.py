import unittest

import numpy as np
import pandas as pd

from app import fallback_query, query_forecasts
from features import ROOT


class FridayScenarioTest(unittest.TestCase):
    def test_friday_rain(self):
        source = pd.read_excel(ROOT / "hour.xlsx")
        friday = pd.to_datetime(source.dteday).dt.day_of_week.eq(4)
        self.assertTrue(source.loc[friday, "weekday"].eq(5).all())
        predictions = pd.read_csv(ROOT / "outputs/predictions.csv", parse_dates=["timestamp"])
        query = fallback_query("How many bikes do I need Friday 8am if it rains?")
        table, cohort = query_forecasts(predictions, query, 20, 0.5)
        expected = predictions.loc[predictions.timestamp.dt.day_of_week.eq(4) & predictions.hour.eq(8)]
        self.assertEqual(list(cohort.timestamp), list(expected.timestamp))
        self.assertTrue(cohort.weathersit_fc.eq(3).all())
        self.assertFalse(np.allclose(cohort.p95, expected.p95))
        self.assertEqual(table.iloc[0].bikes_at_mean_p95, np.ceil(cohort.p95.mean() * 20 / 60 / 0.5))


if __name__ == "__main__":
    unittest.main()
