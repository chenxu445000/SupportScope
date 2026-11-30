#!/usr/bin/env python3
"""Certified OKS support-change intervals and COCO-style AP envelopes.

The certificate uses only a cached pairwise OKS mean, the number of terms in
that mean, exact source/target support metadata, and COCO matching metadata.
It never assumes that AP is monotone in OKS or in support.

The per-edge OKS interval is tight for the information supplied.  The AP
interval is sound but generally conservative: an abstract evaluator explores
all COCO-greedy outcomes compatible with the per-edge intervals, then converts
prefix TP/FP bounds into a 101-point interpolated-AP envelope.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from fractions import Fraction
from functools import lru_cache

import numpy as np
from mpmath import iv
from safe_numeric import fraction_bounds, check_fraction
from semantic_contract import same_support_bits, binary64_support, id_inventory
from fixed_evaluator_arithmetic import evaluator_mean, precision_points
from fixed_constants import IOU_HEX, RECALL_HEX

iv.prec = 192  # rigorous interval arithmetic (outward-rounded) for the moment bounds
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

from sketch_enclosure import s1_interval_exact


SPACING_ONE = math.ulp(1.0)
# pycocotools Params.setKpParams() grids (np.linspace values, reproduced exactly).
_N_IOU = 10
COCO_IOU_THRS = [float.fromhex(x) for x in IOU_HEX]
COCO_REC_THRS = [float.fromhex(x) for x in RECALL_HEX]
# Floating-point soundness of the accumulation stage (no ad-hoc AP margin is used):
# for integers a,b < 2**53, F(a,b) = fl(a / fl(fl(a+b) + spacing(1))) is exactly the
# pycocotools precision and is monotone (up in a, down in b); fl(a/npig) is monotone in a;
# the envelope is a max; np.mean over a fixed-shape float64 array is monotone in every
# element.  Evaluating the bounds with the *same* float operations as COCOeval therefore
# brackets the official value bit-for-bit.


class CertificateUnavailable(RuntimeError):
    """Raised when a configured resource cap prevents a sound result."""


def _clip01(x: float) -> float:
    return min(1.0, max(0.0, float(x)))


def _outward(x: float, toward: float, steps: int) -> float:
    x = float(x)
    for _ in range(max(1, int(steps))):
        x = math.nextafter(x, toward)
    return x


def _iv(fr: Fraction):
    """Exact rational -> rigorous enclosing interval."""
    fr = check_fraction(fr)
    return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)


def _iv_bounds(x) -> Tuple[Fraction, Fraction]:
    return fraction_bounds(x)


def _float_down(x: Fraction) -> float:
    f = float(x)  # correctly rounded to nearest
    return math.nextafter(f, -math.inf) if Fraction(f) > x else f


def _float_up(x: Fraction) -> float:
    f = float(x)
    return math.nextafter(f, math.inf) if Fraction(f) < x else f


def _pow_iv(r: Fraction, alpha_iv):
    """Enclosure of r**alpha for exact r in [0, 1] and an enclosure of alpha > 0."""
    if r <= 0:
        return iv.mpf(0)
    if r >= 1:
        return iv.mpf(1)
    return iv.exp(alpha_iv * iv.log(_iv(r)))


def _extreme_iv(mean: Fraction, m: int, alpha_iv):
    """Enclosure of E_m(mean, alpha) = (k + r**alpha)/m with k = floor(m*mean), r = m*mean - k.

    k and r are computed EXACTLY (rational arithmetic).  Rounding r in floating point is
    unsafe: d(r**alpha)/dr is unbounded near 0 for alpha < 1, so one ulp of error in r can
    move the bound by ~1e-4 (counterexample: m=7, mean~4/7, alpha~0.017).
    """
    total = m * mean
    k = total.numerator // total.denominator
    if k >= m:
        return iv.mpf(1)
    return (iv.mpf(k) + _pow_iv(total - k, alpha_iv)) / iv.mpf(m)


def _exact_alpha(source_support: float, target_support: float) -> Fraction:
    _check_support(source_support, "source_support")
    _check_support(target_support, "target_support")
    eps = Fraction(SPACING_ONE)
    return (Fraction(float(source_support)) + eps) / (Fraction(float(target_support)) + eps)


@lru_cache(maxsize=1_000_000)
def _moment_interval_exact(
    cached_oks: float,
    term_count: int,
    alpha: Fraction,
    cached_abs_error: float,
    target_abs_error: float,
    outward_steps: int,
) -> Tuple[float, float]:
    q = Fraction(float(cached_oks))
    e_c = Fraction(float(cached_abs_error))
    q_lo = min(Fraction(1), max(Fraction(0), q - e_c))
    q_hi = min(Fraction(1), max(Fraction(0), q + e_c))
    a_iv = _iv(alpha)
    if alpha == 1:
        lo_iv, hi_iv = _iv(q_lo), _iv(q_hi)
    elif alpha < 1:
        # Concave power: extreme-point minimum, Jensen maximum (both monotone in the mean).
        lo_iv, hi_iv = _extreme_iv(q_lo, term_count, a_iv), _pow_iv(q_hi, a_iv)
    else:
        # Convex power: Jensen minimum, extreme-point maximum.
        lo_iv, hi_iv = _pow_iv(q_lo, a_iv), _extreme_iv(q_hi, term_count, a_iv)
    e_t = Fraction(float(target_abs_error))
    lo = max(Fraction(0), _iv_bounds(lo_iv)[0] - e_t)
    hi = min(Fraction(1), _iv_bounds(hi_iv)[1] + e_t)
    lo_f, hi_f = _float_down(lo), _float_up(hi)
    for _ in range(max(0, int(outward_steps))):  # optional extra conservatism
        lo_f, hi_f = math.nextafter(lo_f, -math.inf), math.nextafter(hi_f, math.inf)
    lo_f, hi_f = max(0.0, lo_f), min(1.0, hi_f)
    if lo_f > hi_f:
        raise ArithmeticError(f"invalid moment interval [{lo_f}, {hi_f}]")
    return lo_f, hi_f


def moment_interval(
    cached_oks: float,
    term_count: int,
    alpha: float,
    cached_abs_error: float = 0.0,
    outward_steps: int = 4,
    target_abs_error: float = 0.0,
    source_support: float | None = None,
    target_support: float | None = None,
) -> Tuple[float, float]:
    """Rigorous new-OKS interval from a cached mean and term count.

    Real arithmetic: target OKS = mean(x_i**alpha) with x_i in [0, 1] and mean(x_i) within
    cached_abs_error of the cached float.  alpha is taken EXACTLY as
    (A_source + eps)/(A_target + eps) when the supports are given (otherwise the float
    argument is treated as the exact value).  All bound arithmetic is done with exact
    rationals and outward-rounded interval arithmetic; target_abs_error then covers the
    official float evaluation of the target OKS.
    """
    if type(term_count) is not int or term_count <= 0:
        raise ValueError("term_count must be positive")
    if not all(math.isfinite(float(x)) for x in (cached_abs_error, target_abs_error)) or cached_abs_error < 0.0 or target_abs_error < 0.0:
        raise ValueError("error bounds must be nonnegative")
    if not math.isfinite(float(cached_oks)) or not 0.0 <= float(cached_oks) <= 1.0:
        raise ValueError(f"cached OKS must lie in [0, 1], got {cached_oks!r}")
    if source_support is not None and target_support is not None:
        a = _exact_alpha(source_support, target_support)
    elif isinstance(alpha, (Fraction, int)):
        alpha = check_fraction(alpha)
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        a = alpha
    else:
        # A float alpha is taken as its exact binary64 value.  Certification code paths
        # always pass the supports (or an exact Fraction from support_alpha) instead.
        if not isinstance(alpha, (float, np.floating)) or not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError("alpha must be finite and positive")
        a = Fraction(float(alpha))
    return _moment_interval_exact(
        float(cached_oks), int(term_count), a, float(cached_abs_error), float(target_abs_error), int(outward_steps)
    )


def _check_support(x: float, name: str) -> float:
    x = binary64_support(x, name)
    if not math.isfinite(x) or x < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative, got {x!r}")
    return x


def support_alpha(source_support: float, target_support: float) -> Fraction:
    """EXACT alpha = (A_source + eps) / (A_target + eps) for the stored binary64 supports."""
    return _exact_alpha(
        _check_support(source_support, "source_support"), _check_support(target_support, "target_support")
    )


def _base_ignore(gt: Mapping[str, Any]) -> bool:
    # This mirrors the official keypoint _prepare path.  An explicit
    # force_ignore is supported for non-canonical adapters and is never inferred.
    return bool(gt.get("iscrowd", False)) or int(gt.get("num_keypoints", 0)) == 0 or bool(
        gt.get("force_ignore", False)
    )


def _in_area(area: float, area_rng: Sequence[float]) -> bool:
    return float(area_rng[0]) <= float(area) <= float(area_rng[1])


def _gt_ignore(gt: Mapping[str, Any], area_rng: Sequence[float]) -> bool:
    eval_area = float(gt.get("target_eval_area", gt["target_support"]))
    return _base_ignore(gt) or not _in_area(eval_area, area_rng)


def _term_count(gt: Mapping[str, Any]) -> int:
    if "term_count" in gt:
        return int(gt["term_count"])
    n = int(gt.get("num_keypoints", 0))
    return n if n > 0 else 17


def _stable_detection_order(image: Mapping[str, Any], max_det: int) -> List[int]:
    # Python's sort is stable, matching mergesort tie preservation.
    return sorted(range(len(image["dts"])), key=lambda i: -float(image["dts"][i]["score"]))[:max_det]


def _prepared_image(
    image: Mapping[str, Any],
    area_rng: Sequence[float],
    max_det: int,
    cached_abs_error: float,
    outward_steps: int,
    target_abs_error: float = 0.0,
    exact_identity: bool = False,
    compute_intervals: bool = True,
) -> Dict[str, Any]:
    d_order = _stable_detection_order(image, max_det)
    gt_ignores_original = [_gt_ignore(gt, area_rng) for gt in image["gts"]]
    # Stable non-ignore-before-ignore ordering, exactly as COCO evaluateImg.
    g_order = sorted(range(len(image["gts"])), key=lambda g: gt_ignores_original[g])

    dts = [dict(image["dts"][d]) for d in d_order]
    gts = [dict(image["gts"][g]) for g in g_order]
    gt_ignore = [gt_ignores_original[g] for g in g_order]
    cached = image["cached_oks"]
    intervals: List[List[Tuple[float, float]]] = []
    for d in (d_order if compute_intervals else []):
        row: List[Tuple[float, float]] = []
        for g in g_order:
            gt = image["gts"][g]
            if exact_identity and same_support_bits(gt["source_support"], gt["target_support"]):
                # Official cache and unchanged support: the target evaluator performs the
                # identical float computation, so the cached value IS the target value.
                q = float(cached[d][g])
                row.append((q, q))
                continue
            edge_target_error = float(gt.get("_mode_b_target_error", target_abs_error))
            b1 = moment_interval(
                float(cached[d][g]),
                _term_count(gt),
                1.0,
                cached_abs_error=cached_abs_error,
                outward_steps=outward_steps,
                target_abs_error=edge_target_error,
                source_support=float(gt["source_support"]),
                target_support=float(gt["target_support"]),
            )
            sketch_rows = image.get("sketch_s1_d")
            if sketch_rows is None:
                row.append(b1)
                continue
            d_bounds = sketch_rows[str(d)][g]
            s1 = s1_interval_exact(
                float(cached[d][g]),
                cached_abs_error,
                float(d_bounds[0]),
                float(d_bounds[1]),
                support_alpha(float(gt["source_support"]), float(gt["target_support"])),
                edge_target_error,
            )
            intersection = (max(b1[0], s1[0]), min(b1[1], s1[1]))
            if intersection[0] > intersection[1]:
                raise ArithmeticError(
                    f"empty B1/S1 intersection for image={image.get('image_id')} d={d} g={g}: "
                    f"B1={b1!r}, S1={s1!r}"
                )
            row.append(intersection)
        intervals.append(row)
    return {
        "dts": dts,
        "gts": gts,
        "gt_ignore": gt_ignore,
        "intervals": intervals,
        "d_order": d_order,
        "g_order": g_order,
    }


def _candidate_indices(
    tier: Sequence[int], row: Sequence[Tuple[float, float]], threshold: float
) -> List[int]:
    """GTs that can be COCO's final greedy choice within one tier.

    COCOeval scans GTs in order and replaces the current best when ``iou >= best``,
    so on an exact tie the LATER GT wins.  Target t can be chosen iff some values in
    the intervals give OKS_t >= threshold, OKS_t >= OKS_h for every earlier h, and
    OKS_t > OKS_h for every later h.  With independent intervals that is:
    hi_t >= threshold, lo_h <= hi_t (earlier h), lo_h < hi_t (later h).
    """
    out: List[int] = []
    for pos, target in enumerate(tier):
        hi = row[target][1]
        if hi < threshold:
            continue
        ok = True
        for pos2, h in enumerate(tier):
            if pos2 == pos:
                continue
            lo_h = row[h][0]
            if (pos2 < pos and lo_h > hi) or (pos2 > pos and lo_h >= hi):
                ok = False
                break
        if ok:
            out.append(target)
    return out


def abstract_image_prefix_bounds(
    image: Mapping[str, Any],
    area_rng: Sequence[float],
    threshold: float,
    max_det: int = 20,
    cached_abs_error: float = 5e-15,
    outward_steps: int = 4,
    state_cap: int = 1_000_000,
    target_abs_error: float = 0.0,
    exact_identity: bool = False,
) -> Dict[str, Any]:
    """Explore all abstract COCO-greedy outcomes for one image and threshold."""
    prep = _prepared_image(
        image, area_rng, max_det, cached_abs_error, outward_steps, target_abs_error, exact_identity
    )
    dts = prep["dts"]
    gts = prep["gts"]
    ignores = prep["gt_ignore"]
    intervals = prep["intervals"]
    threshold = min(float(threshold), 1.0 - 1e-10)

    bit_for_gt: Dict[int, int] = {}
    positive_mask = 0
    next_bit = 0
    for g, gt in enumerate(gts):
        if not bool(gt.get("iscrowd", False)):
            bit_for_gt[g] = 1 << next_bit
            if not ignores[g]:
                positive_mask |= 1 << next_bit
            next_bit += 1

    # matched-mask -> (minimum FP count, maximum FP count).  TP count is fully
    # determined by matched non-ignored GT bits, so no TP dimension is needed.
    states: Dict[int, Tuple[int, int]] = {0: (0, 0)}
    prefixes: List[Dict[str, int]] = [
        {"min_tp": 0, "max_tp": 0, "min_fp": 0, "max_fp": 0, "state_count": 1}
    ]

    for d, dt in enumerate(dts):
        row = intervals[d]
        new_states: Dict[int, Tuple[int, int]] = {}

        def add(mask: int, min_fp: int, max_fp: int) -> None:
            old = new_states.get(mask)
            if old is None:
                new_states[mask] = (min_fp, max_fp)
            else:
                new_states[mask] = (min(old[0], min_fp), max(old[1], max_fp))

        for mask, (min_fp, max_fp) in states.items():
            available = [
                g
                for g, gt in enumerate(gts)
                if bool(gt.get("iscrowd", False)) or not (mask & bit_for_gt[g])
            ]
            normal = [g for g in available if not ignores[g]]
            ignored = [g for g in available if ignores[g]]

            # A normal GT, if selected, always blocks the later ignored tier.
            for g in _candidate_indices(normal, row, threshold):
                add(mask | bit_for_gt[g], min_fp, max_fp)

            normal_can_all_fail = all(row[g][0] < threshold for g in normal)
            if normal_can_all_fail:
                for g in _candidate_indices(ignored, row, threshold):
                    bit = 0 if bool(gts[g].get("iscrowd", False)) else bit_for_gt[g]
                    add(mask | bit, min_fp, max_fp)

            if all(row[g][0] < threshold for g in available):
                fp_inc = 0 if not _in_area(float(dt["area"]), area_rng) else 1
                add(mask, min_fp + fp_inc, max_fp + fp_inc)

        if not new_states:
            raise ArithmeticError("abstract evaluator lost every feasible state")
        if len(new_states) > state_cap:
            raise CertificateUnavailable(
                f"state cap exceeded in image {image.get('image_id')}: "
                f"{len(new_states)} > {state_cap}"
            )
        states = new_states
        tps = [(mask & positive_mask).bit_count() for mask in states]
        prefixes.append(
            {
                "min_tp": min(tps),
                "max_tp": max(tps),
                "min_fp": min(v[0] for v in states.values()),
                "max_fp": max(v[1] for v in states.values()),
                "state_count": len(states),
            }
        )

    return {
        "image_id": image.get("image_id"),
        "prefixes": prefixes,
        "ordered_scores": [float(dt["score"]) for dt in dts],
        "ordered_detection_ids": [dt.get("id") for dt in dts],
        "positive_gt": sum(not x for x in ignores),
        "max_state_count": max(p["state_count"] for p in prefixes),
        "intervals": intervals,
        "d_order": prep["d_order"],
        "g_order": prep["g_order"],
    }


def _official_q(tp: Sequence[int], fp: Sequence[int], npig: int, recall_thresholds: Sequence[float]) -> List[float]:
    """COCOeval.accumulate() for one slice, with the official float operations."""
    return precision_points(tp, fp, npig, recall_thresholds)


def _interpolated_ap_bounds(
    min_tp: Sequence[int],
    max_tp: Sequence[int],
    min_fp: Sequence[int],
    max_fp: Sequence[int],
    positive_gt: int,
    recall_thresholds: Sequence[float],
) -> Tuple[float, float, List[float], List[float]]:
    if positive_gt <= 0:
        raise ValueError("AP slice has no non-ignored GT")
    # Lower bound: guaranteed TP with worst-case FP; upper: the reverse.  Because every
    # float operation below is monotone, each recall point brackets the official value.
    q_lo = _official_q(min_tp, max_fp, positive_gt, recall_thresholds)
    q_hi = _official_q(max_tp, min_fp, positive_gt, recall_thresholds)
    return evaluator_mean(q_lo), evaluator_mean(q_hi), q_lo, q_hi


def certify_slice(
    images: Sequence[Mapping[str, Any]],
    area_rng: Sequence[float],
    threshold: float,
    recall_thresholds: Sequence[float],
    max_det: int,
    cached_abs_error: float,
    outward_steps: int,
    state_cap: int,
    target_abs_error: float = 0.0,
    exact_identity: bool = False,
) -> Dict[str, Any]:
    # Defensive: COCOeval accumulates images in ascending image-id order.
    images = sorted(images, key=lambda x: int(x.get("image_id", 0)))
    per_image = [
        abstract_image_prefix_bounds(
            image,
            area_rng,
            threshold,
            max_det=max_det,
            cached_abs_error=cached_abs_error,
            outward_steps=outward_steps,
            state_cap=state_cap,
            target_abs_error=target_abs_error,
            exact_identity=exact_identity,
        )
        for image in images
    ]
    positive_gt = sum(x["positive_gt"] for x in per_image)
    if positive_gt == 0:
        return {"available": False, "reason": "no_positive_gt", "positive_gt": 0}

    events: List[Tuple[float, int, int]] = []
    for image_index, info in enumerate(per_image):
        for local_index, score in enumerate(info["ordered_scores"], start=1):
            events.append((score, image_index, local_index))
    # Stable input-image/local order is preserved on score ties.
    events.sort(key=lambda x: -x[0])

    # Incremental global prefix sums: O(#detections) instead of O(#detections x #images).
    seen = [0] * len(per_image)
    acc = {"min_tp": 0, "max_tp": 0, "min_fp": 0, "max_fp": 0}
    min_tp: List[int] = []
    max_tp: List[int] = []
    min_fp: List[int] = []
    max_fp: List[int] = []
    for _, image_index, _ in events:
        old = per_image[image_index]["prefixes"][seen[image_index]]
        seen[image_index] += 1
        new = per_image[image_index]["prefixes"][seen[image_index]]
        for key in acc:
            acc[key] += new[key] - old[key]
        min_tp.append(acc["min_tp"])
        max_tp.append(acc["max_tp"])
        min_fp.append(acc["min_fp"])
        max_fp.append(acc["max_fp"])

    if not events:
        lower = upper = 0.0
        q_lo = q_hi = [0.0] * len(recall_thresholds)
    else:
        lower, upper, q_lo, q_hi = _interpolated_ap_bounds(
            min_tp, max_tp, min_fp, max_fp, positive_gt, recall_thresholds
        )
    return {
        "available": True,
        "threshold": float(threshold),
        "positive_gt": positive_gt,
        "detections": len(events),
        "ap_lower": lower,
        "ap_upper": upper,
        "width": upper - lower,
        "precision_lower": q_lo,
        "precision_upper": q_hi,
        "max_abstract_states": max((x["max_state_count"] for x in per_image), default=1),
    }


ORACLE_KEY = "target_oks_exact"
REQUIRED_PYCOCOTOOLS = "2.0.10"


def split_oracle(payload: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Separate the certificate input from validation-only exact target matrices."""
    cert_input = json.loads(json.dumps(payload))
    oracle: Dict[str, Any] = {"schema": "supportscope-target-oracle-v1", "images": {}}
    for category in cert_input["categories"]:
        for image in category["images"]:
            if ORACLE_KEY in image:
                oracle["images"][f'{category["category_id"]}:{image["image_id"]}'] = image.pop(ORACLE_KEY)
    return cert_input, oracle


def merge_oracle(payload: Mapping[str, Any], oracle: Mapping[str, Any]) -> Dict[str, Any]:
    merged = json.loads(json.dumps(payload))
    for category in merged["categories"]:
        for image in category["images"]:
            image[ORACLE_KEY] = oracle["images"][f'{category["category_id"]}:{image["image_id"]}']
    return merged


def _validate_certificate_input(payload: Mapping[str, Any]) -> None:
    sketch_mode = payload.get("sketch_mode")
    if sketch_mode not in (None, "s1"):
        raise ValueError(f"unknown sketch_mode {sketch_mode!r}")
    max_det = int(payload.get("max_dets", 20))
    for category in payload["categories"]:
        for image in category["images"]:
            if ORACLE_KEY in image:
                raise ValueError("certificate input must not contain target-side OKS; use split_oracle()")
            for gt in image["gts"]:
                _check_support(gt["source_support"], "source_support")
                _check_support(gt["target_support"], "target_support")
                _check_support(gt.get("target_eval_area", gt["target_support"]), "target_eval_area")
                if _term_count(gt) <= 0:
                    raise ValueError("term_count must be positive")
            for row in image["cached_oks"]:
                for v in row:
                    if not (math.isfinite(float(v)) and 0.0 <= float(v) <= 1.0):
                        raise ValueError(f"cached OKS outside [0, 1]: {v!r}")
            if sketch_mode == "s1":
                rows = image.get("sketch_s1_d")
                if rows is None:
                    raise ValueError(f"image {image.get('image_id')}: missing strict S1 D cache")
                for d in _stable_detection_order(image, max_det):
                    if str(d) not in rows or len(rows[str(d)]) != len(image["gts"]):
                        raise ValueError(
                            f"image {image.get('image_id')}: incomplete strict S1 row for detection {d}"
                        )
                    for bounds in rows[str(d)]:
                        if not (
                            len(bounds) == 2
                            and math.isfinite(float(bounds[0]))
                            and math.isfinite(float(bounds[1]))
                            and 0.0 <= float(bounds[0]) <= float(bounds[1])
                        ):
                            raise ValueError(f"invalid strict S1 D enclosure {bounds!r}")


def _summarize_mean(slices: Sequence[Mapping[str, Any]], thresholds: Sequence[float], key: str) -> float:
    """np.mean(precision[T, R, K][valid]) in COCOeval.summarize() order (t, r, category)."""
    cats: List[Any] = []
    for s in slices:
        if s.get("category_id") not in cats:
            cats.append(s.get("category_id"))
    lookup = {(float(s["threshold"]), s.get("category_id")): s[key] for s in slices}
    values: List[float] = []
    for t in thresholds:
        rows = [lookup.get((float(t), k)) for k in cats]
        n_r = max(len(r) for r in rows if r is not None)
        for ri in range(n_r):
            for r in rows:
                if r is not None:
                    values.append(r[ri])
    return evaluator_mean(values)


def certify_dataset(payload: Mapping[str, Any], strict: bool = True) -> Dict[str, Any]:
    """Certify AP bounds from a SPLIT cache (no target-side OKS).

    strict=True (default, required for reported results): the cache provenance must say it
    was produced by pycocotools==2.0.10's computeOks; otherwise the call fails closed.
    strict=False is for synthetic/unit-test payloads and disables exact identity replay.
    Provenance is trusted metadata written by build_cache_from_coco; binding it to input
    hashes and the software environment is recorded there, not cryptographically enforced.
    """
    _validate_certificate_input(payload)
    if strict: id_inventory(payload)
    thresholds = payload.get("iou_thresholds", COCO_IOU_THRS)
    recall_thresholds = payload.get("recall_thresholds", COCO_REC_THRS)
    area_ranges = payload.get("area_ranges", {"all": [0.0, 1e10]})
    max_det = int(payload.get("max_dets", 20))
    cached_abs_error = float(payload.get("cached_oks_abs_error", 5e-15))
    outward_steps = int(payload.get("outward_steps", 4))
    state_cap = int(payload.get("state_cap", 1_000_000))
    target_abs_error = float(payload.get("target_oks_abs_error", cached_abs_error))
    provenance = payload.get("cache_provenance", {})
    official = (
        provenance.get("oks_source") == "official"
        and provenance.get("pycocotools_version") == REQUIRED_PYCOCOTOOLS
    )
    if strict and not official:
        raise ValueError(
            "strict certification requires a cache built by pycocotools=="
            f"{REQUIRED_PYCOCOTOOLS} computeOks (cache_provenance); use strict=False for synthetic data"
        )
    if strict and provenance.get("float_error_bound_method") != "certified-per-edge":
        raise ValueError("strict certification requires per-edge certified float-error bounds")
    # Exact identity replay is only sound when the cache IS pycocotools' own output.
    exact_identity = bool(payload.get("exact_identity_edges", False)) and official
    sketch_mode = payload.get("sketch_mode")

    all_slices: List[Dict[str, Any]] = []
    aggregates: Dict[str, Dict[str, Any]] = {}
    for area_name, area_rng in area_ranges.items():
        area_slices: List[Dict[str, Any]] = []
        for category in payload["categories"]:
            for threshold in thresholds:
                try:
                    result = certify_slice(
                        category["images"],
                        area_rng,
                        float(threshold),
                        recall_thresholds,
                        max_det,
                        cached_abs_error,
                        outward_steps,
                        state_cap,
                        target_abs_error,
                        exact_identity,
                    )
                except CertificateUnavailable as exc:
                    result = {"available": False, "reason": str(exc)}
                result.update(
                    {
                        "category_id": category.get("category_id"),
                        "area": area_name,
                        "area_range": list(area_rng),
                        "threshold": float(threshold),
                    }
                )
                all_slices.append(result)
                if result.get("reason") != "no_positive_gt":
                    area_slices.append(result)
        if area_slices and all(x.get("available") for x in area_slices):
            # COCOeval.summarize(): np.mean over precision[T, R, K] flattened in C order.
            lower = _summarize_mean(area_slices, thresholds, "precision_lower")
            upper = _summarize_mean(area_slices, thresholds, "precision_upper")
            aggregates[area_name] = {
                "available": True,
                "ap_lower": lower,
                "ap_upper": upper,
                "width": upper - lower,
                "slice_count": len(area_slices),
            }
        else:
            aggregates[area_name] = {
                "available": False,
                "reason": "one_or_more_slices_unavailable",
                "slice_count": len(area_slices),
            }

    return {
        "schema": (
            "supportscope-b2-sketch-s1-certificate-v1"
            if sketch_mode == "s1"
            else "supportscope-cached-oks-certificate-v1"
        ),
        "soundness_scope": (
            "COCO keypoint greedy matching with exact metadata and pairwise OKS intervals "
            + (
                "from cached source means, certified source D enclosures, the proved S1 "
                "Taylor remainder, and the finite-m B1 intersection"
                if sketch_mode == "s1"
                else "derived only from cached means and term counts"
            )
        ),
        "assumes_ap_monotonicity": False,
        "settings": {
            "iou_thresholds": list(map(float, thresholds)),
            "recall_threshold_count": len(recall_thresholds),
            "max_dets": max_det,
            "cached_oks_abs_error": cached_abs_error,
            "target_oks_abs_error": target_abs_error,
            "exact_identity_edges": exact_identity,
            "outward_steps": outward_steps,
            "state_cap": state_cap,
            "sketch_mode": sketch_mode,
        },
        "aggregates": aggregates,
        "slices": all_slices,
    }


def _exact_prepared_matrix(image: Mapping[str, Any], prep: Mapping[str, Any]) -> List[List[float]]:
    exact = image["target_oks_exact"]
    return [[float(exact[d][g]) for g in prep["g_order"]] for d in prep["d_order"]]


def exact_image_prefix(
    image: Mapping[str, Any], area_rng: Sequence[float], threshold: float, max_det: int = 20
) -> Dict[str, Any]:
    prep = _prepared_image(
        image, area_rng, max_det, cached_abs_error=0.0, outward_steps=1, compute_intervals=False
    )
    matrix = _exact_prepared_matrix(image, prep)
    gts = prep["gts"]
    ignores = prep["gt_ignore"]
    matched = [False] * len(gts)
    tp = fp = 0
    prefixes = [{"tp": 0, "fp": 0}]
    threshold = min(float(threshold), 1.0 - 1e-10)
    for d, dt in enumerate(prep["dts"]):
        best = threshold
        match = -1
        for g, gt in enumerate(gts):
            if match > -1 and not ignores[match] and ignores[g]:
                break
            if matched[g] and not bool(gt.get("iscrowd", False)):
                continue
            if matrix[d][g] < best:
                continue
            best = matrix[d][g]
            match = g
        if match >= 0:
            if not bool(gts[match].get("iscrowd", False)):
                matched[match] = True
            if not ignores[match]:
                tp += 1
        elif _in_area(float(dt["area"]), area_rng):
            fp += 1
        prefixes.append({"tp": tp, "fp": fp})
    return {
        "prefixes": prefixes,
        "ordered_scores": [float(x["score"]) for x in prep["dts"]],
        "positive_gt": sum(not x for x in ignores),
    }


def exact_slice_ap(
    images: Sequence[Mapping[str, Any]],
    area_rng: Sequence[float],
    threshold: float,
    recall_thresholds: Sequence[float],
    max_det: int,
) -> Dict[str, Any]:
    images = sorted(images, key=lambda x: int(x.get("image_id", 0)))
    per_image = [exact_image_prefix(x, area_rng, threshold, max_det) for x in images]
    positive_gt = sum(x["positive_gt"] for x in per_image)
    if positive_gt == 0:
        return {"available": False, "reason": "no_positive_gt"}
    events: List[Tuple[float, int]] = []
    for i, info in enumerate(per_image):
        events.extend((score, i) for score in info["ordered_scores"])
    events.sort(key=lambda x: -x[0])
    seen = [0] * len(per_image)
    tp_acc = fp_acc = 0
    tps: List[int] = []
    fps: List[int] = []
    for _, image_index in events:
        old = per_image[image_index]["prefixes"][seen[image_index]]
        seen[image_index] += 1
        new = per_image[image_index]["prefixes"][seen[image_index]]
        tp_acc += new["tp"] - old["tp"]
        fp_acc += new["fp"] - old["fp"]
        tps.append(tp_acc)
        fps.append(fp_acc)
    q = _official_q(tps, fps, positive_gt, recall_thresholds)
    return {"available": True, "ap": evaluator_mean(q), "precision": q}


def exact_dataset_ap(payload: Mapping[str, Any]) -> Dict[str, Any]:
    thresholds = payload.get("iou_thresholds", COCO_IOU_THRS)
    recall_thresholds = payload.get("recall_thresholds", COCO_REC_THRS)
    area_ranges = payload.get("area_ranges", {"all": [0.0, 1e10]})
    max_det = int(payload.get("max_dets", 20))
    slices: List[Dict[str, Any]] = []
    aggregates: Dict[str, Any] = {}
    for area_name, area_rng in area_ranges.items():
        valid: List[float] = []
        for category in payload["categories"]:
            for threshold in thresholds:
                x = exact_slice_ap(
                    category["images"], area_rng, float(threshold), recall_thresholds, max_det
                )
                x.update(
                    {
                        "area": area_name,
                        "threshold": float(threshold),
                        "category_id": category.get("category_id"),
                    }
                )
                slices.append(x)
                if x.get("available"):
                    valid.append(x["ap"])
        valid_slices = [s for s in slices if s.get("available") and s["area"] == area_name]
        aggregates[area_name] = (
            _summarize_mean(valid_slices, thresholds, "precision") if valid_slices else None
        )
    return {"aggregates": aggregates, "slices": slices}




def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["certify", "exact"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--oracle", type=Path, help="exact mode: separately stored target OKS oracle")
    parser.add_argument("--non-strict", action="store_true", help="synthetic/dev caches only")
    args = parser.parse_args(argv)
    payload = json.loads(args.input.read_text())
    if args.mode == "certify":
        result = certify_dataset(payload, strict=not args.non_strict)
    else:
        if args.oracle:
            payload = merge_oracle(payload, json.loads(args.oracle.read_text()))
        result = exact_dataset_ap(payload)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
