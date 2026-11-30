"""Rigorous source-side enclosures for the B2-Sketch statistics.

The real-arithmetic inputs are the exact binary64 values consumed by
pycocotools.  Exponents are exact ``Fraction`` objects; every exponential is
evaluated with outward-rounded mpmath interval arithmetic.  Serialized bounds
are outward-rounded binary64 numbers, so loading a cache cannot narrow them.
"""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache
from typing import Any, Mapping, Sequence, Tuple

import numpy as np
from mpmath import iv
from safe_numeric import fraction_bounds, check_fraction
from fixed_constants import VARS_HEX

iv.prec = 192
EPS = Fraction(math.ulp(1.0))
_SIG = np.array(
    [.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89]
) / 10.0
VARS = [Fraction(float.fromhex(v)) for v in VARS_HEX]


def _iv(fr: Fraction):
    fr = check_fraction(fr)
    return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)


def _fraction_bounds(value) -> Tuple[Fraction, Fraction]:
    return fraction_bounds(value)


def float_down(value: Fraction) -> float:
    result = float(value)
    return math.nextafter(result, -math.inf) if Fraction(result) > value else result


def float_up(value: Fraction) -> float:
    result = float(value)
    return math.nextafter(result, math.inf) if Fraction(result) < value else result


def float_bounds(value) -> Tuple[float, float]:
    lo, hi = _fraction_bounds(value)
    return float_down(lo), float_up(hi)


def exact_exponents(
    pred_keypoints: Sequence[float], gt: Mapping[str, Any], support: float
) -> list[Fraction]:
    """Return every source kernel exponent as an exact rational."""
    g = np.asarray(gt["keypoints"])
    d = np.asarray(pred_keypoints)
    xg, yg, vg = g[0::3], g[1::3], g[2::3]
    xd, yd = d[0::3], d[1::3]
    area = Fraction(float(support)) + EPS
    visible = [i for i in range(17) if vg[i] > 0]
    out: list[Fraction] = []
    if visible:
        for i in visible:
            dx = Fraction(float(xd[i])) - Fraction(float(xg[i]))
            dy = Fraction(float(yd[i])) - Fraction(float(yg[i]))
            out.append((dx * dx + dy * dy) / VARS[i] / area / 2)
    else:
        bbox = [Fraction(float(v)) for v in gt["bbox"]]
        x0, x1 = bbox[0] - bbox[2], bbox[0] + bbox[2] * 2
        y0, y1 = bbox[1] - bbox[3], bbox[1] + bbox[3] * 2
        for i in range(17):
            px, py = Fraction(float(xd[i])), Fraction(float(yd[i]))
            dx = max(Fraction(0), x0 - px) + max(Fraction(0), px - x1)
            dy = max(Fraction(0), y0 - py) + max(Fraction(0), py - y1)
            out.append((dx * dx + dy * dy) / VARS[i] / area / 2)
    return out


def source_statistics(exponents: Sequence[Fraction]) -> dict[str, Any]:
    """Enclose Q(1), D, M2, M3, and each labeled source kernel term."""
    if not exponents:
        raise ValueError("at least one exponent is required")
    exponents = [check_fraction(e) for e in exponents]
    if any(e < 0 for e in exponents):
        raise ValueError("exponents must be nonnegative")
    terms = [iv.exp(-_iv(e)) for e in exponents]
    n = iv.mpf(len(terms))
    q = sum(terms, iv.mpf(0)) / n
    derivative = sum((_iv(e) * x for e, x in zip(exponents, terms)), iv.mpf(0)) / n
    m2 = sum((x * x for x in terms), iv.mpf(0)) / n
    m3 = sum((x * x * x for x in terms), iv.mpf(0)) / n
    return {
        "q": float_bounds(q),
        "q_exact_bounds": _fraction_bounds(q),
        "d": float_bounds(derivative),
        "m2": float_bounds(m2),
        "m3": float_bounds(m3),
        "terms": [float_bounds(x) for x in terms],
    }


def real_q_enclosure(exponents: Sequence[Fraction]) -> Tuple[Fraction, Fraction]:
    value = sum((iv.exp(-_iv(e)) for e in exponents), iv.mpf(0)) / iv.mpf(len(exponents))
    return _fraction_bounds(value)


def official_float_error(official: float, exponents: Sequence[Fraction]) -> Fraction:
    lo, hi = real_q_enclosure(exponents)
    value = Fraction(float(official))
    return max(value - lo, hi - value, Fraction(0))


@lru_cache(maxsize=1_000_000)
def s1_interval_exact(
    cached_q: float,
    cached_abs_error: float,
    d_lo: float,
    d_hi: float,
    alpha: Fraction,
    target_abs_error: float,
) -> Tuple[float, float]:
    """Strict continuous-distribution S1 interval before the B1 intersection.

    Q is convex and Q'(1)=-D.  The upper Taylor remainder follows from
    ``sup_e e**2 exp(-beta*e) = 4/(exp(2)*beta**2)`` and the factor 1/2 in
    Taylor's theorem, with beta=min(1, alpha).
    """
    alpha = check_fraction(alpha)
    if not all(math.isfinite(float(x)) for x in (cached_q, cached_abs_error, d_lo, d_hi, target_abs_error)):
        raise ValueError("nonfinite S1 input")
    if not 0 <= cached_q <= 1 or cached_abs_error < 0 or target_abs_error < 0:
        raise ValueError("invalid Q/error")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    q = Fraction(float(cached_q))
    qerr = Fraction(float(cached_abs_error))
    qlo, qhi = max(Fraction(0), q - qerr), min(Fraction(1), q + qerr)
    dlo, dhi = Fraction(float(d_lo)), Fraction(float(d_hi))
    if not (Fraction(0) <= dlo <= dhi):
        raise ValueError(f"invalid D enclosure [{d_lo!r}, {d_hi!r}]")
    h = alpha - 1
    if h >= 0:
        linear_lo, linear_hi = qlo - h * dhi, qhi - h * dlo
    else:
        linear_lo, linear_hi = qlo - h * dlo, qhi - h * dhi
    beta = min(Fraction(1), alpha)
    remainder_iv = _iv(2 * h * h / (beta * beta)) * iv.exp(-iv.mpf(2))
    remainder_hi = _fraction_bounds(remainder_iv)[1]
    target_error = Fraction(float(target_abs_error))
    lo = max(Fraction(0), linear_lo - target_error)
    hi = min(Fraction(1), linear_hi + remainder_hi + target_error)
    return float_down(lo), float_up(hi)
