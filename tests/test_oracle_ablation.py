#!/usr/bin/env python3
"""Regression tests for the diagnostic C* information ablations."""

import unittest

from build_cache_from_coco import build_payload
from ceiling_analysis import idealise
from oracle_ablation import ablation_dataset
from supportscope_cert import certify_dataset, merge_oracle, split_oracle
import test_official_oracle as _official_fixtures
import test_supportscope_cert as _fixtures


def _available(result):
    return [x for x in result["slices"] if x.get("available")]


class OracleAblationTests(unittest.TestCase):
    def setUp(self):
        self.payload = _fixtures.CocoSemanticsTests()._payload()
        self.cert_input, self.oracle = split_oracle(self.payload)

    def test_b1_reimplementation_is_bitwise_identical(self):
        expected = certify_dataset(self.cert_input, strict=False)
        actual = ablation_dataset(self.payload, "b1", strict=False)
        for left, right in zip(_available(expected), _available(actual)):
            self.assertEqual(left["precision_lower"], right["precision_lower"])
            self.assertEqual(left["precision_upper"], right["precision_upper"])
            self.assertEqual(left["ap_lower"], right["ap_lower"])
            self.assertEqual(left["ap_upper"], right["ap_upper"])

    def test_all_required_nesting_and_combined_equals_cstar(self):
        b1 = certify_dataset(self.cert_input, strict=False)
        threshold = ablation_dataset(self.payload, "threshold", strict=False)
        preference = ablation_dataset(self.payload, "preference", strict=False)
        both = ablation_dataset(self.payload, "threshold_preference", strict=False)
        ideal, _, _ = idealise(self.cert_input, self.oracle)
        cstar = certify_dataset(ideal, strict=False)

        lookups = [
            {(x["area"], x["threshold"]): x for x in _available(result)}
            for result in (b1, threshold, preference, both, cstar)
        ]
        for key in lookups[0]:
            x_b1, x_thr, x_pref, x_both, x_cs = [x[key] for x in lookups]
            self.assertLessEqual(x_b1["ap_lower"], x_thr["ap_lower"])
            self.assertLessEqual(x_b1["ap_lower"], x_pref["ap_lower"])
            self.assertLessEqual(x_thr["ap_lower"], x_cs["ap_lower"])
            self.assertLessEqual(x_pref["ap_lower"], x_cs["ap_lower"])
            self.assertLessEqual(x_cs["ap_upper"], x_thr["ap_upper"])
            self.assertLessEqual(x_cs["ap_upper"], x_pref["ap_upper"])
            self.assertLessEqual(x_thr["ap_upper"], x_b1["ap_upper"])
            self.assertLessEqual(x_pref["ap_upper"], x_b1["ap_upper"])
            self.assertEqual(x_both["precision_lower"], x_cs["precision_lower"])
            self.assertEqual(x_both["precision_upper"], x_cs["precision_upper"])
            self.assertEqual(x_both["ap_lower"], x_cs["ap_lower"])
            self.assertEqual(x_both["ap_upper"], x_cs["ap_upper"])

        for area in b1["aggregates"]:
            x_b1 = b1["aggregates"][area]
            x_thr = threshold["aggregates"][area]
            x_pref = preference["aggregates"][area]
            x_both = both["aggregates"][area]
            x_cs = cstar["aggregates"][area]
            self.assertLessEqual(x_b1["ap_lower"], x_thr["ap_lower"])
            self.assertLessEqual(x_b1["ap_lower"], x_pref["ap_lower"])
            self.assertLessEqual(x_thr["ap_lower"], x_cs["ap_lower"])
            self.assertLessEqual(x_pref["ap_lower"], x_cs["ap_lower"])
            self.assertLessEqual(x_cs["ap_upper"], x_thr["ap_upper"])
            self.assertLessEqual(x_cs["ap_upper"], x_pref["ap_upper"])
            self.assertLessEqual(x_thr["ap_upper"], x_b1["ap_upper"])
            self.assertLessEqual(x_pref["ap_upper"], x_b1["ap_upper"])
            self.assertEqual(x_both["ap_lower"], x_cs["ap_lower"])
            self.assertEqual(x_both["ap_upper"], x_cs["ap_upper"])

    def test_oracle_modes_require_separate_oracle(self):
        with self.assertRaises(ValueError):
            ablation_dataset(self.cert_input, "threshold", strict=False)

    def test_diagnostic_flag_is_explicit(self):
        result = ablation_dataset(merge_oracle(self.cert_input, self.oracle), "preference", strict=False)
        self.assertTrue(result["diagnostic_only"])

    def test_interval_override_is_intersected_with_b1(self):
        base = ablation_dataset(self.payload, "b1", strict=False)
        exact = self.payload["categories"][0]["images"][0]["target_oks_exact"][0][0]
        override = {(1, 0, 0): (exact, exact)}
        tightened = ablation_dataset(
            self.payload, "b1", strict=False, interval_overrides=override
        )
        self.assertEqual(tightened["interval_override_count"], 1)
        for left, right in zip(_available(base), _available(tightened)):
            self.assertLessEqual(left["ap_lower"], right["ap_lower"])
            self.assertLessEqual(right["ap_upper"], left["ap_upper"])

    def test_official_cache_random_case_nesting_and_bitwise_identity(self):
        gd, predictions = _official_fixtures.random_case(1701)
        payload = build_payload(
            gd,
            predictions,
            1,
            "area",
            "bbox053",
            "scored",
            "target-support",
        )
        # Keep this regression focused while retaining two thresholds and every official
        # matching detail in the generated random image collection.
        payload["iou_thresholds"] = payload["iou_thresholds"][:2]
        payload["area_ranges"] = {"all": payload["area_ranges"]["all"]}
        cert_input, oracle = split_oracle(payload)
        full = merge_oracle(cert_input, oracle)
        b1 = certify_dataset(cert_input)
        threshold = ablation_dataset(full, "threshold")
        preference = ablation_dataset(full, "preference")
        both = ablation_dataset(full, "threshold_preference")
        ideal, _, _ = idealise(cert_input, oracle)
        cstar = certify_dataset(ideal)
        for x_b1, x_thr, x_pref, x_both, x_cs in zip(
            _available(b1),
            _available(threshold),
            _available(preference),
            _available(both),
            _available(cstar),
        ):
            self.assertLessEqual(x_b1["ap_lower"], x_thr["ap_lower"])
            self.assertLessEqual(x_b1["ap_lower"], x_pref["ap_lower"])
            self.assertLessEqual(x_thr["ap_lower"], x_cs["ap_lower"])
            self.assertLessEqual(x_pref["ap_lower"], x_cs["ap_lower"])
            self.assertLessEqual(x_cs["ap_upper"], x_thr["ap_upper"])
            self.assertLessEqual(x_cs["ap_upper"], x_pref["ap_upper"])
            self.assertLessEqual(x_thr["ap_upper"], x_b1["ap_upper"])
            self.assertLessEqual(x_pref["ap_upper"], x_b1["ap_upper"])
            self.assertEqual(x_both["precision_lower"], x_cs["precision_lower"])
            self.assertEqual(x_both["precision_upper"], x_cs["precision_upper"])


if __name__ == "__main__":
    unittest.main()
