#!/usr/bin/env python3

from __future__ import annotations

import math
import unittest

from supportscope_cert import certify_dataset, exact_dataset_ap, moment_interval, split_oracle


class MomentBoundsTests(unittest.TestCase):
    def test_concave_extremes_are_tight(self) -> None:
        alpha = 2 / 3
        q = (1.0 + math.exp(-2.5)) / 2
        lo, hi = moment_interval(q, 2, alpha, 0.0)
        exact_extreme = (1.0 + math.exp(-2.5 * alpha)) / 2
        self.assertLessEqual(lo, exact_extreme)
        self.assertAlmostEqual(lo, exact_extreme, places=14)
        uniform = q**alpha
        self.assertAlmostEqual(hi, uniform, places=14)

    def test_convex_reverse_jensen(self) -> None:
        q = 0.6
        alpha = 1.7
        lo, hi = moment_interval(q, 5, alpha, 0.0)
        self.assertAlmostEqual(lo, q**alpha, places=14)
        extreme = (3 + 0.0**alpha) / 5
        self.assertAlmostEqual(hi, extreme, places=14)

    def test_single_term_is_exact(self) -> None:
        for alpha in [0.4, 1.0, 2.5]:
            lo, hi = moment_interval(0.37, 1, alpha, 0.0)
            self.assertAlmostEqual(lo, 0.37**alpha, places=14)
            self.assertAlmostEqual(hi, 0.37**alpha, places=14)


class CocoSemanticsTests(unittest.TestCase):
    def _payload(self) -> dict:
        # One ordinary GT, one area-ignored GT, and one reusable crowd GT.
        image = {
            "image_id": 1,
            "gts": [
                {
                    "id": 1,
                    "iscrowd": False,
                    "num_keypoints": 2,
                    "term_count": 2,
                    "source_support": 100.0,
                    "target_support": 150.0,
                    "target_eval_area": 150.0,
                },
                {
                    "id": 2,
                    "iscrowd": False,
                    "num_keypoints": 2,
                    "term_count": 2,
                    "source_support": 100.0,
                    "target_support": 80.0,
                    "target_eval_area": 800.0,
                },
                {
                    "id": 3,
                    "iscrowd": True,
                    "num_keypoints": 2,
                    "term_count": 2,
                    "source_support": 100.0,
                    "target_support": 100.0,
                    "target_eval_area": 200.0,
                },
            ],
            "dts": [
                {"id": 1, "score": 0.9, "area": 200.0},
                {"id": 2, "score": 0.8, "area": 200.0},
                {"id": 3, "score": 0.7, "area": 2000.0},
            ],
            "cached_oks": [[0.7, 0.8, 0.1], [0.1, 0.8, 0.9], [0.1, 0.1, 0.9]],
            # Uniform per-term kernels, so each exact target value is q**alpha.
            "target_oks_exact": [
                [0.7 ** (2 / 3), 0.8**1.25, 0.1],
                [0.1 ** (2 / 3), 0.8**1.25, 0.9],
                [0.1 ** (2 / 3), 0.1**1.25, 0.9],
            ],
        }
        return {
            "iou_thresholds": [0.5, 0.75],
            "area_ranges": {"all": [0.0, 1e10], "small": [0.0, 500.0]},
            "max_dets": 2,
            "cached_oks_abs_error": 1e-9,
            "categories": [{"category_id": 1, "images": [image]}],
        }

    def test_certificate_contains_exact_with_ignore_crowd_area_and_maxdet(self) -> None:
        payload = self._payload()
        cert = certify_dataset(split_oracle(payload)[0], strict=False)
        exact = exact_dataset_ap(payload)
        lookup = {(x["area"], x["threshold"]): x for x in cert["slices"]}
        for x in exact["slices"]:
            if x.get("available"):
                c = lookup[(x["area"], x["threshold"])]
                self.assertTrue(c["available"])
                self.assertLessEqual(c["ap_lower"], x["ap"] + 1e-12)
                self.assertGreaterEqual(c["ap_upper"], x["ap"] - 1e-12)

    def test_state_cap_failure_is_reported_not_silently_approximated(self) -> None:
        payload = self._payload()
        payload["state_cap"] = 0
        cert = certify_dataset(split_oracle(payload)[0], strict=False)
        self.assertTrue(any(not x["available"] for x in cert["slices"]))
        self.assertTrue(
            any("state cap exceeded" in x.get("reason", "") for x in cert["slices"])
        )


class InterfaceIsolationTests(unittest.TestCase):
    def test_certifier_rejects_oracle_fields(self) -> None:
        payload = CocoSemanticsTests()._payload()
        with self.assertRaises(ValueError):
            certify_dataset(payload, strict=False)

    def test_strict_mode_fails_closed_without_official_provenance(self) -> None:
        payload = split_oracle(CocoSemanticsTests()._payload())[0]
        with self.assertRaises(ValueError):
            certify_dataset(payload)  # strict by default

    def test_invalid_support_rejected(self) -> None:
        payload = split_oracle(CocoSemanticsTests()._payload())[0]
        payload["categories"][0]["images"][0]["gts"][0]["target_support"] = -1.0
        with self.assertRaises(ValueError):
            certify_dataset(payload, strict=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
