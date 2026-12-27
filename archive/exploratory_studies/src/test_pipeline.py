"""Focused tests for feature extraction and descriptive statistics."""

import unittest

import numpy as np
import pandas as pd

from build_features import rep_features
from common import bh, correlation


class PipelineTests(unittest.TestCase):
    def test_rep_landmarks_and_mirroring(self):
        # WHAT: Construct mirrored bends with known frame times; WHY: verify geometry and missing landmarks.
        times = pd.date_range("2025-01-01", periods=8, freq="100ms")
        base = pd.DataFrame({
            "event_id": ["rep"] * 8, "nfl_id": [1] * 8,
            "drill_name": ["PASS_RUSH_DRILL"] * 8, "time": times,
            "x": [0, 0, 0, 0, 0, .5, 1, 1.5],
            "y": [0, 0, .5, 1.3, 2.1, 2.6, 3.1, 3.6],
            "s": [0, 0, 2, 4, 5, 4, 3, 2], "a": [0] * 8,
            "dir": [0, 0, 0, 0, 0, 45, 45, 45],
        })
        first = rep_features(base.sample(frac=1, random_state=27))
        mirrored = base.copy()
        mirrored["x"] *= -1
        mirrored["dir"] = -mirrored["dir"]
        second = rep_features(mirrored)
        self.assertAlmostEqual(first["t_2yd"], .3875)
        self.assertTrue(np.isnan(first["t_5yd"]))
        self.assertTrue(np.isnan(first["v_1s"]))
        self.assertAlmostEqual(first["turn_time"], .5)
        self.assertAlmostEqual(first["turn_depth"], 2.6)
        self.assertAlmostEqual(first["turn_min_speed"], 2)
        for key in ("t_2yd", "turn_time", "turn_depth", "turn_speed", "turn_min_speed"):
            self.assertAlmostEqual(first[key], second[key])

    def test_fdr_and_partial_correlation_edge_cases(self):
        # WHAT: Check finite-family adjustment and constant controls; WHY: avoid spurious significance.
        np.testing.assert_allclose(bh([.01, np.nan, .04, .03])[[0, 2, 3]], [.03, .04, .04])
        self.assertTrue(np.isnan(bh([.01, np.nan])[1]))
        n, rho, p = correlation([1, 2, 3, 4], [4, 3, 2, 1], [1, 1, 1, 1])
        self.assertEqual(n, 4)
        self.assertTrue(np.isnan(rho) and np.isnan(p))


if __name__ == "__main__":
    unittest.main()
