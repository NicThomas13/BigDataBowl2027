"""Focused tests for fold-local preprocessing."""

import unittest

import numpy as np
import pandas as pd

try:
    from model_utils import FoldFeatures
except ImportError as exc:
    FoldFeatures = None
    IMPORT_ERROR = str(exc)
else:
    IMPORT_ERROR = ""


@unittest.skipIf(FoldFeatures is None, f"scikit-learn unavailable: {IMPORT_ERROR}")
class FoldFeaturesTests(unittest.TestCase):
    def test_only_training_cohort_statistics_are_used(self):
        # WHAT: Hold out an extreme player and unseen cohort; WHY: test scores must not affect normalization.
        train = pd.DataFrame({"draft_year": [2023, 2023, 2024], "drill_group": ["DL", "DL", "LB"],
                              "trait": [0.0, 2.0, 10.0], "draft_pick_filled": [1, 2, 3]})
        test = pd.DataFrame({"draft_year": [2023, 2024, 2025], "drill_group": ["DL", "LB", "DL"],
                             "trait": [100.0, 8.0, 3.0], "draft_pick_filled": [4, 5, 6]})
        transformer = FoldFeatures(["trait_z", "draft_pick_filled"]).fit(train)
        actual = transformer.transform(test)
        self.assertAlmostEqual(actual["trait_z"].iloc[0], 99 / np.sqrt(2))
        self.assertTrue(actual["trait_z"].iloc[1:].isna().all())
        np.testing.assert_array_equal(actual["draft_pick_filled"], [4, 5, 6])


if __name__ == "__main__":
    unittest.main()
