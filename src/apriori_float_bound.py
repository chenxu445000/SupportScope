"""Prediction-independent bound; see MODE_B_SOUNDNESS_THEOREM.md.

This is a NEW implementation: the named historical file was not recovered.
The theorem is conditional on the declared numpy.float64 exp contract.
"""
from fractions import Fraction
from functools import lru_cache
import math
import numpy as np
from fixed_constants import VARS_HEX
from semantic_contract import binary64_support
from numerical_domain import check_declared_limit

U = Fraction(1, 2**53)
ETA = Fraction(1, 2**1074)
COORD_LIMIT = 2048.0
SUPPORT_MIN, SUPPORT_MAX = 1.0, float(2**40)
SIGMAS = np.array([.26,.25,.25,.35,.35,.79,.79,.72,.72,.62,.62,1.07,1.07,.87,.87,.89,.89])/10
VARS = np.array([float.fromhex(x) for x in VARS_HEX])
# F ndarray dx**2 dispatches to square: one correctly rounded binary64
# multiplication, including gradual underflow. Different semantics need review.

def gamma(n):
    return n*U/(1-n*U)

@lru_cache(None, typed=True)
def visible_kernel_bound_exact(n, K):
    if type(n) is not int or not 1 <= n <= 17:
        raise ValueError('visible term count must be an integer in [1,17]')
    if type(K) is not int or not 1 <= K <= 2**20:
        raise ValueError('K must be an integer in [1,2**20]')
    r = gamma(8)
    # The 2**17*eta term bounds additive underflow, not a fitted margin.
    return r/(1-r) + 2**17*ETA + K*(2*U+ETA) + gamma(n) + 2*n*ETA

def visible_kernel_bound(n, K):
    q = visible_kernel_bound_exact(n, K)
    f = float(q)
    return math.nextafter(f, math.inf) if Fraction(f) < q else f

def validate_visible_gt(gt, target_support, *, coordinate_limit=COORD_LIMIT):
    coordinate_limit = check_declared_limit(coordinate_limit)
    a = binary64_support(target_support, "target support")
    if not math.isfinite(a) or not SUPPORT_MIN <= a <= SUPPORT_MAX:
        raise ValueError(f"GT {gt.get('id')}: target support outside proved domain")
    kp = gt['keypoints']
    if len(kp) != 51:
        raise ValueError('expected 17 COCO keypoints')
    if any(not math.isfinite(float(kp[j])) or abs(float(kp[j])) > coordinate_limit
           for j in range(51) if j % 3 != 2):
        raise ValueError('GT coordinates outside proved domain')
    if any(not math.isfinite(float(kp[j])) for j in range(2,51,3)):
        raise ValueError('nonfinite visibility')
    n = sum(float(v)>0 for v in kp[2::3])
    if not n:
        raise ValueError(f"GT {gt.get('id')}: changed zero-visible kernel unavailable")
    if not all(2**-12 <= float(v) <= 1 for v in VARS):
        raise ValueError('vars outside proved domain')
    return n
