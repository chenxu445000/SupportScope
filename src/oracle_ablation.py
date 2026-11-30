#!/usr/bin/env python3
"""Diagnostic oracle-information ablations for SupportScope C*.

This module is deliberately separate from the deployable certificate interface.  It
consumes the validation-only target OKS oracle and must never be used by B2.  In images
with at least two GTs (the scope of the existing C* ceiling), it can reveal only:

``threshold``
    Whether each edge passes the current COCO OKS threshold.  GT preference remains
    abstract and is determined only by the B1 intervals.
``preference``
    The complete oracle GT preference order, including COCO's later-GT-wins exact-tie
    rule.  Threshold passage remains uncertain under the B1 intervals.
``threshold_preference``
    Both pieces of information.  This determines exactly the same matching transitions
    as replacing the multi-GT OKS matrix by its oracle value (C*).

Single-GT images remain on B1 in every mode, exactly as in ``ceiling_analysis.idealise``.
The outputs are analysis diagnostics, not certificates.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from supportscope_cert import (
    COCO_IOU_THRS,
    COCO_REC_THRS,
    CertificateUnavailable,
    REQUIRED_PYCOCOTOOLS,
    _candidate_indices,
    _check_support,
    _exact_prepared_matrix,
    _in_area,
    _interpolated_ap_bounds,
    _prepared_image,
    _summarize_mean,
    _term_count,
)


MODES = ("b1", "threshold", "preference", "threshold_preference")


def _preferred(tier: Sequence[int], exact_row: Sequence[float]) -> int:
    """COCO's preferred GT within one already-prepared ignore tier."""
    if not tier:
        raise ValueError("cannot select a preferred GT from an empty tier")
    best = -math.inf
    match = -1
    for g in tier:
        value = float(exact_row[g])
        # Official evaluateImg uses ``if iou < best: continue``.  Equality therefore
        # replaces the current match, so the later GT wins an exact tie.
        if value < best:
            continue
        best = value
        match = g
    return match


def _add_competition(
    stats: Dict[str, Any],
    tier_name: str,
    tier: Sequence[int],
    possible: Sequence[int],
) -> None:
    if not tier:
        return
    count = len(possible)
    stats["reachable_tier_states"] += 1
    stats[f"{tier_name}_tier_states"] += 1
    stats["possibly_passing_gt_total"] += count
    stats["max_possibly_passing_gts"] = max(stats["max_possibly_passing_gts"], count)
    key = str(count)
    stats["possibly_passing_gt_histogram"][key] = (
        stats["possibly_passing_gt_histogram"].get(key, 0) + 1
    )
    if count >= 2:
        stats["competitive_tier_states"] += 1
        stats["competing_gt_pairs"] += count * (count - 1) // 2


def _new_competition() -> Dict[str, Any]:
    return {
        "reachable_tier_states": 0,
        "normal_tier_states": 0,
        "ignored_tier_states": 0,
        "competitive_tier_states": 0,
        "competing_gt_pairs": 0,
        "possibly_passing_gt_total": 0,
        "max_possibly_passing_gts": 0,
        "possibly_passing_gt_histogram": {},
    }


def _merge_competition(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    out = _new_competition()
    for item in items:
        for key in (
            "reachable_tier_states",
            "normal_tier_states",
            "ignored_tier_states",
            "competitive_tier_states",
            "competing_gt_pairs",
            "possibly_passing_gt_total",
        ):
            out[key] += int(item[key])
        out["max_possibly_passing_gts"] = max(
            out["max_possibly_passing_gts"], int(item["max_possibly_passing_gts"])
        )
        for count, n in item["possibly_passing_gt_histogram"].items():
            out["possibly_passing_gt_histogram"][count] = (
                out["possibly_passing_gt_histogram"].get(count, 0) + int(n)
            )
    out["possibly_passing_gt_histogram"] = dict(
        sorted(out["possibly_passing_gt_histogram"].items(), key=lambda x: int(x[0]))
    )
    return out


def _validate_payload(payload: Mapping[str, Any]) -> None:
    """Core input validation while explicitly permitting the diagnostic oracle field."""
    for category in payload["categories"]:
        for image in category["images"]:
            for gt in image["gts"]:
                _check_support(gt["source_support"], "source_support")
                _check_support(gt["target_support"], "target_support")
                _check_support(gt.get("target_eval_area", gt["target_support"]), "target_eval_area")
                if _term_count(gt) <= 0:
                    raise ValueError("term_count must be positive")
            for row in image["cached_oks"]:
                for value in row:
                    if not (math.isfinite(float(value)) and 0.0 <= float(value) <= 1.0):
                        raise ValueError(f"cached OKS outside [0, 1]: {value!r}")


def ablation_image_prefix_bounds(
    image: Mapping[str, Any],
    area_rng: Sequence[float],
    threshold: float,
    mode: str,
    max_det: int = 20,
    cached_abs_error: float = 5e-15,
    outward_steps: int = 4,
    state_cap: int = 1_000_000,
    target_abs_error: float = 0.0,
    exact_identity: bool = False,
    interval_overrides: Mapping[Tuple[int, int, int], Tuple[float, float]] | None = None,
) -> Dict[str, Any]:
    """Explore image-prefix outcomes under one diagnostic information ablation."""
    if mode not in MODES:
        raise ValueError(f"unknown oracle-ablation mode {mode!r}")
    oracle_active = mode != "b1" and len(image["gts"]) >= 2 and bool(image["dts"])
    if oracle_active and "target_oks_exact" not in image:
        raise ValueError("oracle ablation requires target_oks_exact for every active image")

    prep = _prepared_image(
        image,
        area_rng,
        max_det,
        cached_abs_error,
        outward_steps,
        target_abs_error,
        exact_identity,
    )
    dts = prep["dts"]
    gts = prep["gts"]
    ignores = prep["gt_ignore"]
    intervals = prep["intervals"]
    if interval_overrides:
        image_id = int(image.get("image_id", 0))
        for local_d, original_d in enumerate(prep["d_order"]):
            for local_g, original_g in enumerate(prep["g_order"]):
                override = interval_overrides.get((image_id, original_d, original_g))
                if override is None:
                    continue
                old_lower, old_upper = intervals[local_d][local_g]
                lower = max(old_lower, float(override[0]))
                upper = min(old_upper, float(override[1]))
                if lower > upper:
                    raise ValueError(
                        f"empty interval override intersection for {(image_id, original_d, original_g)}"
                    )
                intervals[local_d][local_g] = (lower, upper)
    exact = _exact_prepared_matrix(image, prep) if oracle_active else None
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

    states: Dict[int, Tuple[int, int]] = {0: (0, 0)}
    prefixes: List[Dict[str, int]] = [
        {"min_tp": 0, "max_tp": 0, "min_fp": 0, "max_fp": 0, "state_count": 1}
    ]
    competition = _new_competition()

    for d, dt in enumerate(dts):
        row = intervals[d]
        exact_row = exact[d] if exact is not None else None
        new_states: Dict[int, Tuple[int, int]] = {}

        def add(mask: int, min_fp: int, max_fp: int) -> None:
            old = new_states.get(mask)
            if old is None:
                new_states[mask] = (min_fp, max_fp)
            else:
                new_states[mask] = (min(old[0], min_fp), max(old[1], max_fp))

        def match(mask: int, fp_lo: int, fp_hi: int, g: int) -> None:
            bit = 0 if bool(gts[g].get("iscrowd", False)) else bit_for_gt[g]
            add(mask | bit, fp_lo, fp_hi)

        for mask, (min_fp, max_fp) in states.items():
            available = [
                g
                for g, gt in enumerate(gts)
                if bool(gt.get("iscrowd", False)) or not (mask & bit_for_gt[g])
            ]
            normal = [g for g in available if not ignores[g]]
            ignored = [g for g in available if ignores[g]]

            if mode == "b1" or not oracle_active:
                normal_possible = [g for g in normal if row[g][1] >= threshold]
                _add_competition(competition, "normal", normal, normal_possible)
                for g in _candidate_indices(normal, row, threshold):
                    match(mask, min_fp, max_fp, g)
                normal_can_fail = all(row[g][0] < threshold for g in normal)
                if normal_can_fail:
                    ignored_possible = [g for g in ignored if row[g][1] >= threshold]
                    _add_competition(competition, "ignored", ignored, ignored_possible)
                    for g in _candidate_indices(ignored, row, threshold):
                        match(mask, min_fp, max_fp, g)
                if all(row[g][0] < threshold for g in available):
                    fp_inc = 0 if not _in_area(float(dt["area"]), area_rng) else 1
                    add(mask, min_fp + fp_inc, max_fp + fp_inc)
                continue

            assert exact_row is not None
            exact_pass = [float(x) >= threshold for x in exact_row]

            if mode == "threshold":
                normal_pass = [g for g in normal if exact_pass[g]]
                _add_competition(competition, "normal", normal, normal_pass)
                if normal_pass:
                    # Passage information also truncates every passing edge's lower
                    # endpoint to the threshold.  Omitting that conditioning is sound but
                    # would fail to use all and only the advertised threshold bit.
                    conditioned = [
                        (max(lo, threshold), hi) if exact_pass[g] else (lo, hi)
                        for g, (lo, hi) in enumerate(row)
                    ]
                    for g in _candidate_indices(normal_pass, conditioned, threshold):
                        match(mask, min_fp, max_fp, g)
                    continue
                ignored_pass = [g for g in ignored if exact_pass[g]]
                _add_competition(competition, "ignored", ignored, ignored_pass)
                if ignored_pass:
                    conditioned = [
                        (max(lo, threshold), hi) if exact_pass[g] else (lo, hi)
                        for g, (lo, hi) in enumerate(row)
                    ]
                    for g in _candidate_indices(ignored_pass, conditioned, threshold):
                        match(mask, min_fp, max_fp, g)
                    continue
                fp_inc = 0 if not _in_area(float(dt["area"]), area_rng) else 1
                add(mask, min_fp + fp_inc, max_fp + fp_inc)
                continue

            if mode == "preference":
                normal_possible = [g for g in normal if row[g][1] >= threshold]
                _add_competition(competition, "normal", normal, normal_possible)
                normal_can_fail = True
                if normal:
                    g = _preferred(normal, exact_row)
                    if row[g][1] >= threshold:
                        match(mask, min_fp, max_fp, g)
                    # If any lower-ranked GT is guaranteed to pass, the oracle-preferred
                    # (maximum) GT is guaranteed to pass too.  Thus all tier lower bounds,
                    # not only the winner's, constrain the remaining threshold uncertainty.
                    normal_can_fail = all(row[h][0] < threshold for h in normal)
                if not normal_can_fail:
                    continue
                ignored_possible = [g for g in ignored if row[g][1] >= threshold]
                _add_competition(competition, "ignored", ignored, ignored_possible)
                ignored_can_fail = True
                if ignored:
                    g = _preferred(ignored, exact_row)
                    if row[g][1] >= threshold:
                        match(mask, min_fp, max_fp, g)
                    ignored_can_fail = all(row[h][0] < threshold for h in ignored)
                if ignored_can_fail:
                    fp_inc = 0 if not _in_area(float(dt["area"]), area_rng) else 1
                    add(mask, min_fp + fp_inc, max_fp + fp_inc)
                continue

            # threshold_preference: oracle passage plus oracle preference determines one
            # transition, while single-GT images (handled above) remain on B1.
            normal_pass = [g for g in normal if exact_pass[g]]
            _add_competition(competition, "normal", normal, normal_pass)
            if normal_pass:
                match(mask, min_fp, max_fp, _preferred(normal_pass, exact_row))
                continue
            ignored_pass = [g for g in ignored if exact_pass[g]]
            _add_competition(competition, "ignored", ignored, ignored_pass)
            if ignored_pass:
                match(mask, min_fp, max_fp, _preferred(ignored_pass, exact_row))
                continue
            fp_inc = 0 if not _in_area(float(dt["area"]), area_rng) else 1
            add(mask, min_fp + fp_inc, max_fp + fp_inc)

        if not new_states:
            raise ArithmeticError("oracle-ablation evaluator lost every feasible state")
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
        "positive_gt": sum(not x for x in ignores),
        "max_state_count": max(p["state_count"] for p in prefixes),
        "competition": competition,
    }


def ablation_slice(
    images: Sequence[Mapping[str, Any]],
    area_rng: Sequence[float],
    threshold: float,
    recall_thresholds: Sequence[float],
    max_det: int,
    cached_abs_error: float,
    outward_steps: int,
    state_cap: int,
    mode: str,
    target_abs_error: float = 0.0,
    exact_identity: bool = False,
    interval_overrides: Mapping[Tuple[int, int, int], Tuple[float, float]] | None = None,
) -> Dict[str, Any]:
    images = sorted(images, key=lambda x: int(x.get("image_id", 0)))
    per_image = [
        ablation_image_prefix_bounds(
            image,
            area_rng,
            threshold,
            mode,
            max_det,
            cached_abs_error,
            outward_steps,
            state_cap,
            target_abs_error,
            exact_identity,
            interval_overrides,
        )
        for image in images
    ]
    positive_gt = sum(x["positive_gt"] for x in per_image)
    if positive_gt == 0:
        return {"available": False, "reason": "no_positive_gt", "positive_gt": 0}

    events: List[Tuple[float, int]] = []
    for image_index, info in enumerate(per_image):
        events.extend((score, image_index) for score in info["ordered_scores"])
    events.sort(key=lambda x: -x[0])
    seen = [0] * len(per_image)
    acc = {"min_tp": 0, "max_tp": 0, "min_fp": 0, "max_fp": 0}
    series = {key: [] for key in acc}
    for _, image_index in events:
        old = per_image[image_index]["prefixes"][seen[image_index]]
        seen[image_index] += 1
        new = per_image[image_index]["prefixes"][seen[image_index]]
        for key in acc:
            acc[key] += new[key] - old[key]
            series[key].append(acc[key])

    if events:
        lower, upper, q_lo, q_hi = _interpolated_ap_bounds(
            series["min_tp"],
            series["max_tp"],
            series["min_fp"],
            series["max_fp"],
            positive_gt,
            recall_thresholds,
        )
    else:
        lower = upper = 0.0
        q_lo = q_hi = [0.0] * len(recall_thresholds)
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
        "competition": _merge_competition([x["competition"] for x in per_image]),
    }


def ablation_dataset(
    payload: Mapping[str, Any],
    mode: str,
    strict: bool = True,
    interval_overrides: Mapping[Tuple[int, int, int], Tuple[float, float]] | None = None,
) -> Dict[str, Any]:
    """Run a C* information ablation on a payload that still contains its oracle."""
    if mode not in MODES:
        raise ValueError(f"unknown oracle-ablation mode {mode!r}")
    _validate_payload(payload)
    provenance = payload.get("cache_provenance", {})
    official = (
        provenance.get("oks_source") == "official"
        and provenance.get("pycocotools_version") == REQUIRED_PYCOCOTOOLS
    )
    if strict and not official:
        raise ValueError(
            "strict oracle ablation requires a pycocotools=="
            f"{REQUIRED_PYCOCOTOOLS} official cache"
        )
    if strict and provenance.get("float_error_bound_method") != "certified-per-edge":
        raise ValueError("strict oracle ablation requires certified per-edge float errors")
    if mode != "b1":
        for category in payload["categories"]:
            for image in category["images"]:
                if len(image["gts"]) >= 2 and image["dts"] and "target_oks_exact" not in image:
                    raise ValueError("active multi-GT image is missing target_oks_exact")

    thresholds = payload.get("iou_thresholds", COCO_IOU_THRS)
    recall_thresholds = payload.get("recall_thresholds", COCO_REC_THRS)
    area_ranges = payload.get("area_ranges", {"all": [0.0, 1e10]})
    max_det = int(payload.get("max_dets", 20))
    cached_abs_error = float(payload.get("cached_oks_abs_error", 5e-15))
    target_abs_error = float(payload.get("target_oks_abs_error", cached_abs_error))
    outward_steps = int(payload.get("outward_steps", 4))
    state_cap = int(payload.get("state_cap", 1_000_000))
    exact_identity = bool(payload.get("exact_identity_edges", False)) and official

    all_slices: List[Dict[str, Any]] = []
    aggregates: Dict[str, Dict[str, Any]] = {}
    for area_name, area_rng in area_ranges.items():
        area_slices: List[Dict[str, Any]] = []
        for category in payload["categories"]:
            for threshold in thresholds:
                try:
                    result = ablation_slice(
                        category["images"],
                        area_rng,
                        float(threshold),
                        recall_thresholds,
                        max_det,
                        cached_abs_error,
                        outward_steps,
                        state_cap,
                        mode,
                        target_abs_error,
                        exact_identity,
                        interval_overrides,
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
            lower = _summarize_mean(area_slices, thresholds, "precision_lower")
            upper = _summarize_mean(area_slices, thresholds, "precision_upper")
            aggregates[area_name] = {
                "available": True,
                "ap_lower": lower,
                "ap_upper": upper,
                "width": upper - lower,
                "slice_count": len(area_slices),
                "competition": _merge_competition([x["competition"] for x in area_slices]),
            }
        else:
            aggregates[area_name] = {
                "available": False,
                "reason": "one_or_more_slices_unavailable",
                "slice_count": len(area_slices),
            }
    return {
        "schema": "supportscope-oracle-information-ablation-v1",
        "diagnostic_only": True,
        "mode": mode,
        "interval_override_count": len(interval_overrides or {}),
        "scope": "oracle information is exposed only in multi-GT images; single-GT images remain B1",
        "aggregates": aggregates,
        "slices": all_slices,
    }

    _check_support,
