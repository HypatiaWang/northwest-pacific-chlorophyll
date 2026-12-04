"""Unit tests for environmental classification and pre-registered recipes."""
import unittest

from run_regional_router import RULES, classify


class RegionalRouterTests(unittest.TestCase):
    def test_four_regions_and_rule_order(self):
        cases = [
            ({"longitude": 160., "winter_no3": .01}, "subtropical", 0),
            ({"longitude": 175., "winter_no3": 18.}, "north", 1),
            ({"longitude": 132., "winter_no3": 1.}, "west", 2),
            ({"longitude": 144., "winter_no3": 1.}, "temperate", 3),
        ]
        for features, expected, index in cases:
            with self.subTest(features=features):
                key, rule = classify(features)
                self.assertEqual(key, expected)
                self.assertIs(rule, RULES[index])

    def test_thresholds(self):
        self.assertEqual(classify({"longitude": 160., "winter_no3": .1})[0], "temperate")
        self.assertEqual(classify({"longitude": 160., "winter_no3": 5.})[0], "north")
        self.assertEqual(classify({"longitude": 137., "winter_no3": 1.})[0], "temperate")

    def test_satellite_and_error_fields_cannot_affect_classification(self):
        clean = {"longitude": 144., "winter_no3": 1.}
        contaminated = {**clean, "satellite_chla": 999., "rmse": -1., "bias": 100.}
        self.assertEqual(classify(clean), classify(contaminated))

    def test_invalid_features_fail_instead_of_silent_fallback(self):
        for value in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                classify({"longitude": value, "winter_no3": 1.})
            with self.assertRaises(ValueError):
                classify({"longitude": 144., "winter_no3": value})

    def test_fallbacks_are_exact_n0_recipes(self):
        n0 = {"exchange_days": 60., "c_chl": 50., "kd_scale": 1.}
        self.assertEqual(RULES[0]["recipe"], n0)
        self.assertEqual(RULES[2]["recipe"], n0)


if __name__ == "__main__":
    unittest.main()
