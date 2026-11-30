"""Rigorous enclosure of the real-arithmetic COCO OKS for given binary64 inputs.

OKS_real is defined with exact arithmetic on exactly the inputs pycocotools uses:
keypoint coordinates, bbox, vars = (sigmas*2)**2 as computed in float64 by
Params.setKpParams(), and area + spacing(1).  Both kernels (visible keypoints, and the
expanded-box distance used when a GT has no visible keypoint) are reproduced.  e_i is an
exact rational; exp is enclosed with outward-rounded mpmath interval arithmetic.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Mapping, Sequence, Tuple

import numpy as np
from mpmath import iv
from mpmath.libmp import to_rational

iv.prec = 128
EPS = Fraction(math.ulp(1.0))
_SIG = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89]) / 10.0
VARS = [Fraction(float(v)) for v in (_SIG * 2) ** 2]


def _bounds(x) -> Tuple[Fraction, Fraction]:
    a, b = x._mpi_
    return Fraction(*to_rational(a)), Fraction(*to_rational(b))


def real_oks_enclosure(pred_kp: Sequence[float], gt: Mapping[str, Any], area: float) -> Tuple[Fraction, Fraction]:
    g = np.array(gt["keypoints"]); d = np.array(pred_kp)
    xg, yg, vg = g[0::3], g[1::3], g[2::3]
    xd, yd = d[0::3], d[1::3]
    A = Fraction(float(area)) + EPS
    visible = [i for i in range(17) if vg[i] > 0]
    terms = []
    if visible:
        for i in visible:
            dx = Fraction(float(xd[i])) - Fraction(float(xg[i]))
            dy = Fraction(float(yd[i])) - Fraction(float(yg[i]))
            terms.append((dx * dx + dy * dy) / VARS[i] / A / 2)
    else:
        bb = [Fraction(float(v)) for v in gt["bbox"]]
        x0, x1 = bb[0] - bb[2], bb[0] + bb[2] * 2
        y0, y1 = bb[1] - bb[3], bb[1] + bb[3] * 2
        for i in range(17):
            px, py = Fraction(float(xd[i])), Fraction(float(yd[i]))
            dx = max(Fraction(0), x0 - px) + max(Fraction(0), px - x1)
            dy = max(Fraction(0), y0 - py) + max(Fraction(0), py - y1)
            terms.append((dx * dx + dy * dy) / VARS[i] / A / 2)
    s = iv.mpf(0)
    for e in terms:
        s += iv.exp(-(iv.mpf(e.numerator) / iv.mpf(e.denominator)))
    return _bounds(s / len(terms))


def certified_float_error(official: float, pred_kp, gt, area: float) -> Fraction:
    """Rigorous upper bound on |official float OKS - OKS_real| for one edge."""
    lo, hi = real_oks_enclosure(pred_kp, gt, area)
    o = Fraction(float(official))
    return max(o - lo, hi - o, Fraction(0))
