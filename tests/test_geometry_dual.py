#!/usr/bin/env python3
"""Numerical sanity tests for the explicitly non-certified G-tilde prototype."""

import unittest

from geometry_dual import (
    GeometryDualProblem,
    ObjectiveTerm,
    SourceConstraint,
    estimate_preference_difference,
    estimate_target_interval,
    maximize_mixture_2d,
    gt_kernels,
)


def annotation(ann_id, x, y, area=1000.0):
    keypoints = []
    for j in range(17):
        keypoints.extend([x + j, y, 2])
    return {
        "id": ann_id,
        "keypoints": keypoints,
        "num_keypoints": 17,
        "area": area,
        "bbox": [x - 10, y - 20, 40, 60],
        "iscrowd": 0,
    }


FAST = {
    "multiplier_bounds": (1.0,),
    "outer_starts": 1,
    "outer_maxiter": 2,
    "search_grid_n": 4,
    "final_grid_n": 7,
    "multistarts": 2,
    "inner_maxiter": 15,
    "margin_scales": 4.0,
    "seed": 4,
}


class GeometryDualTests(unittest.TestCase):
    def test_subproblem_records_local_and_finite_grid_gap(self):
        ann = annotation(1, 10, 20)
        kernels, _ = gt_kernels(ann, ann["area"])
        result = maximize_mixture_2d([(1.0, kernels[0])], grid_n=9, multistarts=3)
        self.assertGreaterEqual(result["finite_region_lipschitz_upper_estimate"], result["local_best"])
        self.assertGreaterEqual(result["local_to_finite_upper_gap"], 0.0)
        self.assertFalse(result["tail_bound_proved"])

    def test_tolerance_penalty_is_abs_mu_epsilon(self):
        ann = annotation(1, 10, 20)
        constraint = SourceConstraint(ann, ann["area"], 0.7, 0.01)
        problem = GeometryDualProblem([ObjectiveTerm(ann, ann["area"], 1.0)], [constraint])
        result = problem.evaluate(
            [-2.5], grid_n=5, multistarts=1, maxiter=5, margin_scales=3.0,
            retain_subproblems=False,
        )
        self.assertAlmostEqual(result["tolerance_penalty_abs_mu_epsilon"], 0.025)

    def test_target_and_pairwise_outputs_are_explicitly_noncertified(self):
        left = annotation(1, 10, 20)
        right = annotation(2, 30, 20)
        constraints = [
            SourceConstraint(left, left["area"], 0.7, 1e-9),
            SourceConstraint(right, right["area"], 0.4, 1e-9),
        ]
        target = estimate_target_interval(left, 1200.0, constraints, **FAST)
        pair = estimate_preference_difference(left, 1200.0, right, 900.0, constraints, **FAST)
        self.assertIn("non-certified", target["label"])
        self.assertIn("non-certified", pair["label"])
        self.assertFalse(target["tail_bound_proved"])
        self.assertFalse(pair["tail_bound_proved"])
        self.assertLessEqual(target["lower_estimate"], target["upper_estimate"])


if __name__ == "__main__":
    unittest.main()
