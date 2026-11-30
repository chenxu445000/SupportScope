from __future__ import annotations

import math
import random
import tempfile
import unittest
from fractions import Fraction

import numpy as np

from sketch_enclosure import s1_interval_exact, source_statistics


class S1AnalyticBoundTests(unittest.TestCase):
    def check_case(self, exponents: list[Fraction], alpha: Fraction) -> None:
        stats = source_statistics(exponents)
        q = sum(math.exp(-float(e)) for e in exponents) / len(exponents)
        q_exact_lo, q_exact_hi = stats["q_exact_bounds"]
        q_error = max(
            abs(Fraction(q) - q_exact_lo),
            abs(q_exact_hi - Fraction(q)),
        )
        q_error_float = float(q_error)
        if Fraction(q_error_float) < q_error:
            q_error_float = math.nextafter(q_error_float, math.inf)
        lo, hi = s1_interval_exact(
            q, q_error_float, stats["d"][0], stats["d"][1], alpha, 0.0
        )
        target = sum(math.exp(-float(alpha * e)) for e in exponents) / len(exponents)
        self.assertLessEqual(lo, target)
        self.assertGreaterEqual(hi, target)

    def test_contains_positive_and_negative_support_changes(self):
        exponents = [Fraction(0), Fraction(1, 7), Fraction(2), Fraction(19, 3)]
        for alpha in (Fraction(1, 17), Fraction(3, 5), Fraction(1), Fraction(7, 5), Fraction(9)):
            with self.subTest(alpha=alpha):
                self.check_case(exponents, alpha)

    def test_random_finite_equal_weight_cases(self):
        rng = random.Random(20261106)
        for _ in range(100):
            exponents = [Fraction(rng.randrange(0, 10_000), rng.randrange(1, 1000)) for _ in range(rng.randrange(1, 18))]
            alpha = Fraction(rng.randrange(1, 500), rng.randrange(1, 500))
            self.check_case(exponents, alpha)

    def test_remainder_is_nonnegative_and_zero_at_identity(self):
        stats = source_statistics([Fraction(1, 3), Fraction(7, 4)])
        q = sum(math.exp(-float(e)) for e in (Fraction(1, 3), Fraction(7, 4))) / 2
        lo, hi = s1_interval_exact(q, 1e-15, stats["d"][0], stats["d"][1], Fraction(1), 0.0)
        self.assertLessEqual(lo, q)
        self.assertGreaterEqual(hi, q)
        self.assertLess(hi - lo, 3e-15)

    def test_invalid_d_enclosure_fails_closed(self):
        with self.assertRaises(ValueError):
            s1_interval_exact(0.5, 0.0, 0.2, 0.1, Fraction(2), 0.0)

    def test_underflow_and_npz_serialization_remain_enclosures(self):
        stats = source_statistics([Fraction(10_000)])
        self.assertEqual(stats["terms"][0][0], 0.0)
        self.assertGreater(stats["terms"][0][1], 0.0)
        with tempfile.NamedTemporaryFile(suffix=".npz") as stream:
            np.savez_compressed(stream.name, d=np.asarray(stats["d"], dtype=np.float64))
            restored = np.load(stream.name)["d"]
        self.assertEqual(float(restored[0]), stats["d"][0])
        self.assertEqual(float(restored[1]), stats["d"][1])
        self.check_case([Fraction(10_000)], Fraction(1, 2))


if __name__ == "__main__":
    unittest.main()
