#!/usr/bin/env python3
"""Adversarial soundness tests for moment_interval (no tolerance).

Reference values use exact rationals + 400-bit arithmetic.  Cases concentrate on
m*mean within a few ulp of an integer and tiny alpha, where d(r**alpha)/dr is unbounded
and plain float arithmetic fails (Work counterexample: computed 0.6500047 > 0.6498163).
"""
import math, random, unittest
from fractions import Fraction as F
from mpmath import mp
from supportscope_cert import moment_interval, SPACING_ONE

mp.prec = 400


def ref_bounds(q, m, a_s, a_t, ec, et):
    eps = F(SPACING_ONE)
    alpha = (F(a_s) + eps) / (F(a_t) + eps)
    al = mp.mpf(alpha.numerator) / alpha.denominator
    q_lo = min(F(1), max(F(0), F(q) - F(ec)))
    q_hi = min(F(1), max(F(0), F(q) + F(ec)))
    def power(r):
        return mp.mpf(0) if r == 0 else (mp.mpf(r.numerator) / r.denominator) ** al
    def extreme(mean):
        tot = m * mean
        k = tot.numerator // tot.denominator
        return mp.mpf(1) if k >= m else (k + power(tot - k)) / m
    if alpha == 1:
        lo, hi = mp.mpf(q_lo.numerator) / q_lo.denominator, mp.mpf(q_hi.numerator) / q_hi.denominator
    elif alpha < 1:
        lo, hi = extreme(q_lo), power(q_hi)
    else:
        lo, hi = power(q_lo), extreme(q_hi)
    return max(mp.mpf(0), lo - mp.mpf(F(et).numerator) / F(et).denominator), \
           min(mp.mpf(1), hi + mp.mpf(F(et).numerator) / F(et).denominator)


class MomentRigorTest(unittest.TestCase):
    def test_work_counterexample(self):
        lo, _ = moment_interval(0.5714285714286715, 7, 0.0172482045320488, 1e-13, 4, 1e-13)
        self.assertLess(lo, 0.65)
        self.assertLessEqual(lo, 0.6498162837929069)

    def test_adversarial_near_integer(self):
        rng = random.Random(7)
        for _ in range(3000):
            m = rng.randint(1, 17)
            k = rng.randint(0, m)
            q = k / m
            for _ in range(rng.randint(0, 6)):
                q = math.nextafter(q, math.inf if rng.random() < .5 else -math.inf)
            q = min(1.0, max(0.0, q + rng.choice([0.0, 1e-13, -1e-13, 3e-16, -3e-16])))
            a_s = rng.uniform(1.0, 50000.0)
            a_t = a_s * rng.choice([1e-3, 0.0172, 0.53, 0.97, 1.0, 1.03, 1.9, 60.0, 900.0])
            ec = et = rng.choice([0.0, 1e-13])
            lo, hi = moment_interval(q, m, 1.0, ec, 0, et, source_support=a_s, target_support=a_t)
            rlo, rhi = ref_bounds(q, m, a_s, a_t, ec, et)
            self.assertLessEqual(mp.mpf(lo), rlo, (q, m, a_s, a_t))
            self.assertGreaterEqual(mp.mpf(hi), rhi, (q, m, a_s, a_t))


if __name__ == "__main__":
    unittest.main(verbosity=2)
