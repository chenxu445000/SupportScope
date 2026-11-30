#!/usr/bin/env python3
"""Build a certificate input (and hidden exact matrix) from COCO JSON files.

This adapter is the runnable V4-validation path when frozen prediction JSON is
available.  The certificate itself does not read keypoint coordinates; only
this one-time cache builder does.
"""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np

# Exactly the grids built by pycocotools Params.setKpParams().  The float values
# matter: e.g. linspace(0,1,101)[70] == 0.7000000000000001 > 7/10, which changes
# a searchsorted() recall decision and hence AP.
COCO_IOU_THRS = [float(x) for x in np.linspace(.5, 0.95, int(np.round((0.95 - .5) / .05)) + 1, endpoint=True)]
COCO_REC_THRS = [float(x) for x in np.linspace(.0, 1.00, int(np.round((1.00 - .0) / .01)) + 1, endpoint=True)]


SIGMAS = [
    0.26,
    0.25,
    0.25,
    0.35,
    0.35,
    0.79,
    0.79,
    0.72,
    0.72,
    0.62,
    0.62,
    1.07,
    1.07,
    0.87,
    0.87,
    0.89,
    0.89,
]
SIGMAS = [x / 10.0 for x in SIGMAS]
VARS = [(2.0 * x) ** 2 for x in SIGMAS]
EPS = math.ulp(1.0)


def support_value(annotation: Mapping[str, Any], mode: str) -> float:
    if mode == "area":
        return float(annotation["area"])
    bbox_area = float(annotation["bbox"][2]) * float(annotation["bbox"][3])
    if mode == "bbox":
        return bbox_area
    if mode in ("bbox053",):
        return 0.53 * bbox_area
    raise ValueError(mode)


def detection_area(prediction: Mapping[str, Any]) -> float:
    # This mirrors COCO.loadRes for keypoint detections.
    kp = prediction["keypoints"]
    xs = [float(x) for x in kp[0::3]]
    ys = [float(y) for y in kp[1::3]]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def compute_oks(prediction: Mapping[str, Any], gt: Mapping[str, Any], support: float) -> float:
    gkp = gt["keypoints"]
    dkp = prediction["keypoints"]
    xg, yg, vg = gkp[0::3], gkp[1::3], gkp[2::3]
    xd, yd = dkp[0::3], dkp[1::3]
    visible = [i for i, v in enumerate(vg) if float(v) > 0.0]
    if visible:
        indices = visible
        dx = [float(xd[i]) - float(xg[i]) for i in indices]
        dy = [float(yd[i]) - float(yg[i]) for i in indices]
    else:
        indices = list(range(len(VARS)))
        x0 = float(gt["bbox"][0]) - float(gt["bbox"][2])
        x1 = float(gt["bbox"][0]) + float(gt["bbox"][2]) * 2.0
        y0 = float(gt["bbox"][1]) - float(gt["bbox"][3])
        y1 = float(gt["bbox"][1]) + float(gt["bbox"][3]) * 2.0
        dx = [max(0.0, x0 - float(xd[i])) + max(0.0, float(xd[i]) - x1) for i in indices]
        dy = [max(0.0, y0 - float(yd[i])) + max(0.0, float(yd[i]) - y1) for i in indices]
    terms = [
        math.exp(-((x * x + y * y) / VARS[i] / (float(support) + EPS) / 2.0))
        for x, y, i in zip(dx, dy, indices)
    ]
    return sum(terms) / len(terms)


# Float error of pycocotools' OKS.  By default the builder CERTIFIES, for every cached and
# target edge, a rigorous bound on |computeOks_float - OKS_real| (oks_enclosure: exact
# rationals + interval exp) and stores the dataset-wide maximum.  No assumption about
# NumPy's exp is needed.  A fixed bound would be unsafe: for GTs without visible keypoints,
# tiny areas and large coordinates the error exceeds 1e-13 (see test_official_oracle).
# OFFICIAL_OKS_FLOAT_ERROR is used only when certification is explicitly skipped (dev).
OFFICIAL_OKS_FLOAT_ERROR = 1e-13


def _official_oks_tables(
    gt_data: Mapping[str, Any],
    predictions: Sequence[Mapping[str, Any]],
    category_id: int,
    support_by_ann: Mapping[int, float],
):
    """Run pycocotools' own computeOks (default Params) with GT 'area' := support.

    Returns {(prediction_index, gt_ann_id): oks} for the official score-sorted,
    maxDets-truncated detections, and {prediction_index: official detection area}.
    COCOeval returns rows in mergesort(-score)[:maxDets] order and columns in
    annotation-file order; both are mapped back explicitly here.
    """
    import contextlib
    import copy
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    data = copy.deepcopy(dict(gt_data))
    for ann in data["annotations"]:
        aid = int(ann["id"])
        if aid in support_by_ann:
            ann["area"] = support_by_ann[aid]
    preds = copy.deepcopy(list(predictions))
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = data
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(preds)  # assigns id = list index + 1
        ev = COCOeval(coco_gt, coco_dt, "keypoints")
        ev._prepare()
    table: Dict[tuple, float] = {}
    det_area: Dict[int, float] = {}
    for img in ev.params.imgIds:
        dts = ev._dts[img, category_id]
        gts = ev._gts[img, category_id]
        for x in dts:
            det_area[int(x["id"]) - 1] = float(x["area"])
        if not dts or not gts:
            continue
        mat = ev.computeOks(img, category_id)
        inds = np.argsort([-x["score"] for x in dts], kind="mergesort")[: ev.params.maxDets[-1]]
        for r, di in enumerate(inds):
            pid = int(dts[di]["id"]) - 1
            for c, g in enumerate(gts):
                table[(pid, int(g["id"]))] = float(mat[r, c])
    return table, det_area


from supportscope_cert import REQUIRED_PYCOCOTOOLS, split_oracle  # noqa: E402


def _canonical_sha256(obj: Any) -> str:
    import hashlib

    blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def environment_record() -> Dict[str, str]:
    import platform
    import sys
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine()}
    for pkg in ("pycocotools", "numpy", "mpmath"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = "missing"
    return out


ELIGIBILITY_ALIASES = {"source": "annotation", "target": "target-support"}
ELIGIBILITY_MODES = ("annotation", "target-support", "bbox", "bbox053")


def build_payload(
    gt_data: Mapping[str, Any],
    predictions: Sequence[Mapping[str, Any]],
    category_id: int,
    source_mode: str,
    target_mode: str,
    support_population: str,
    target_eval_area_mode: str,
    oks_source: str = "official",
    allow_any_pycocotools: bool = False,
    certify_float_error: bool = True,
) -> Dict[str, Any]:
    """target_eval_area_mode = the area the TARGET evaluator uses for area-range eligibility:
    'annotation' (released 'area'), 'target-support' (same as the target OKS support, as in
    xtcocotools/MMPose use_area=False), 'bbox' or 'bbox053'.  Legacy aliases: source, target.
    """
    target_eval_area_mode = ELIGIBILITY_ALIASES.get(target_eval_area_mode, target_eval_area_mode)
    if target_eval_area_mode not in ELIGIBILITY_MODES:
        raise ValueError(f"unknown eligibility area mode {target_eval_area_mode!r}")
    env = environment_record()
    if oks_source == "official":
        if env["pycocotools"] != REQUIRED_PYCOCOTOOLS and not allow_any_pycocotools:
            raise RuntimeError(f"pycocotools=={REQUIRED_PYCOCOTOOLS} required, found {env['pycocotools']}")
    elif oks_source != "reimplementation":
        raise ValueError("oks_source must be 'official' or 'reimplementation' (development only)")
    gt_by_image: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    dt_by_image: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    for ann in gt_data["annotations"]:
        if int(ann["category_id"]) == category_id:
            gt_by_image[int(ann["image_id"])].append(ann)
    pred_index: Dict[int, int] = {}
    for index, prediction in enumerate(predictions):
        if int(prediction["category_id"]) == category_id:
            dt_by_image[int(prediction["image_id"])].append(prediction)
            pred_index[id(prediction)] = index

    def _supports(mode_for: str) -> Dict[int, float]:
        out: Dict[int, float] = {}
        for ann in gt_data["annotations"]:
            if int(ann["category_id"]) != category_id:
                continue
            source = support_value(ann, source_mode)
            if mode_for == "source":
                out[int(ann["id"])] = source
            else:
                base_ignore = bool(ann.get("iscrowd", 0)) or int(ann.get("num_keypoints", 0)) == 0
                change = support_population == "all" or not base_ignore
                out[int(ann["id"])] = support_value(ann, target_mode) if change else source
        return out

    official_src = official_tgt = None
    official_area: Dict[int, float] = {}
    if oks_source == "official":
        official_src, official_area = _official_oks_tables(
            gt_data, predictions, category_id, _supports("source")
        )
        official_tgt, _ = _official_oks_tables(gt_data, predictions, category_id, _supports("target"))
    float_error = {"method": "assumed", "source": OFFICIAL_OKS_FLOAT_ERROR, "target": OFFICIAL_OKS_FLOAT_ERROR,
                   "edges": 0}
    if oks_source == "official" and certify_float_error:
        from oks_enclosure import certified_float_error

        anns_by_id = {int(a["id"]): a for a in gt_data["annotations"]}
        worst = {}
        for side, table, sup in (("source", official_src, _supports("source")),
                                 ("target", official_tgt, _supports("target"))):
            w = Fraction(0)
            for (pid, gid), value in table.items():
                w = max(w, certified_float_error(value, predictions[pid]["keypoints"], anns_by_id[gid], sup[gid]))
            f = float(w)
            worst[side] = math.nextafter(f, math.inf) if Fraction(f) < w else f
        float_error = {"method": "certified-per-edge", "source": worst["source"], "target": worst["target"],
                       "edges": len(official_src) + len(official_tgt)}

    images = []
    # COCO evaluates every dataset image, including images with no GT for this category.
    # COCOeval sorts image ids (np.unique) before accumulating, so cross-image
    # score ties are broken in ascending image-id order.  Mirror that here.
    for image_record in sorted(gt_data["images"], key=lambda r: int(r["id"])):
        image_id = int(image_record["id"])
        source_gts = gt_by_image.get(image_id, [])
        source_dts = dt_by_image.get(image_id, [])
        gts: List[Dict[str, Any]] = []
        for ann in source_gts:
            source_support = support_value(ann, source_mode)
            base_ignore = bool(ann.get("iscrowd", 0)) or int(ann.get("num_keypoints", 0)) == 0
            change = support_population == "all" or not base_ignore
            target_support = support_value(ann, target_mode) if change else source_support
            if target_eval_area_mode == "target-support":
                target_eval_area = target_support
            elif target_eval_area_mode == "annotation":
                target_eval_area = float(ann["area"])
            else:
                target_eval_area = support_value(ann, target_eval_area_mode)
            for value, name in ((source_support, "source support"), (target_support, "target support"),
                                (target_eval_area, "eligibility area")):
                if not math.isfinite(value) or value < 0.0:
                    raise ValueError(f"annotation {ann['id']}: {name} must be finite and >= 0, got {value!r}")
            visible_count = sum(float(v) > 0 for v in ann["keypoints"][2::3])
            gts.append(
                {
                    "id": int(ann["id"]),
                    "iscrowd": bool(ann.get("iscrowd", 0)),
                    "num_keypoints": int(ann.get("num_keypoints", visible_count)),
                    "term_count": visible_count if visible_count else len(VARS),
                    "source_support": source_support,
                    "target_support": target_support,
                    "target_eval_area": target_eval_area,
                }
            )
        pids = [pred_index[id(p)] for p in source_dts]
        dts = [
            {
                "id": int(prediction.get("id", image_id * 10_000_000 + i)),
                "score": float(prediction["score"]),
                "area": official_area.get(pids[i], detection_area(prediction)),
            }
            for i, prediction in enumerate(source_dts)
        ]

        def _cell(table, i, dt, g, gt, support):
            if table is not None and (pids[i], int(gt["id"])) in table:
                return table[(pids[i], int(gt["id"]))]
            # Rows beyond maxDets are never read by the certificate.
            return compute_oks(dt, gt, support)

        cached = [
            [_cell(official_src, i, dt, g, gt, gts[g]["source_support"]) for g, gt in enumerate(source_gts)]
            for i, dt in enumerate(source_dts)
        ]
        target = [
            [_cell(official_tgt, i, dt, g, gt, gts[g]["target_support"]) for g, gt in enumerate(source_gts)]
            for i, dt in enumerate(source_dts)
        ]
        images.append(
            {
                "image_id": image_id,
                "gts": gts,
                "dts": dts,
                "cached_oks": cached,
                "target_oks_exact": target,
            }
        )

    return {
        "iou_thresholds": COCO_IOU_THRS,
        "recall_thresholds": COCO_REC_THRS,
        "area_ranges": {
            "all": [0.0, 1e10],
            "medium": [32.0**2, 96.0**2],
            "large": [96.0**2, 1e10],
        },
        "max_dets": 20,
        "cached_oks_abs_error": float_error["source"] if oks_source == "official" else 5e-15,
        "target_oks_abs_error": float_error["target"] if oks_source == "official" else 5e-15,
        # Identity edges may be replayed exactly only when the cache is pycocotools' own output.
        "exact_identity_edges": oks_source == "official",
        "outward_steps": 4,
        "state_cap": 1_000_000,
        "cache_provenance": {
            "oks_source": oks_source,
            "pycocotools_version": env["pycocotools"] if oks_source == "official" else None,
            "environment": env,
            "gt_canonical_sha256": _canonical_sha256(gt_data),
            "predictions_canonical_sha256": _canonical_sha256(list(predictions)),
            "float_error_bound_method": float_error["method"] if oks_source == "official" else "assumed",
            "float_error_edges_checked": float_error["edges"],
            "target_oks_support": target_mode,
            "target_eligibility_area": target_eval_area_mode,
            "source_support": source_mode,
            "target_support": target_mode,
            "support_population": support_population,
            "target_eval_area": target_eval_area_mode,
        },
        "categories": [{"category_id": category_id, "images": images}],
    }


def load_predictions(path: Path) -> List[Mapping[str, Any]]:
    """COCO results file: a JSON array, or JSON Lines (one prediction object per line)."""
    text = path.read_text()
    stripped = text.lstrip()
    if stripped.startswith("["):
        return json.loads(text)
    out = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{lineno}: expected one JSON object per line")
        out.append(obj)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gt", type=Path, help="COCO ground-truth annotation JSON")
    parser.add_argument("predictions", type=Path, help="frozen COCO keypoint predictions (JSON array or JSONL)")
    parser.add_argument("output", type=Path, help="certificate input (contains NO target-side OKS)")
    parser.add_argument("--oracle-output", type=Path, help="validation-only exact target OKS, written separately")
    parser.add_argument("--category-id", type=int, default=1)
    parser.add_argument("--source", choices=["area", "bbox", "bbox053"], default="area")
    parser.add_argument("--target", choices=["area", "bbox", "bbox053"], required=True)
    parser.add_argument("--support-population", choices=["scored", "all"], default="scored")
    parser.add_argument("--target-eval-area", choices=list(ELIGIBILITY_MODES) + list(ELIGIBILITY_ALIASES),
                        default="annotation",
                        help="area the TARGET evaluator uses for area-range eligibility")
    parser.add_argument("--oks-source", choices=["official", "reimplementation"], default="official",
                        help="official = cache pycocotools computeOks output (required for strict certification)")
    parser.add_argument("--skip-float-certification", action="store_true",
                        help="development only: assume |float OKS - real OKS| <= 1e-13 instead of certifying it")
    parser.add_argument("--allow-any-pycocotools", action="store_true",
                        help="development only: do not require pycocotools==" + REQUIRED_PYCOCOTOOLS)
    args = parser.parse_args()
    import hashlib

    payload = build_payload(
        json.loads(args.gt.read_text()),
        load_predictions(args.predictions),
        args.category_id,
        args.source,
        args.target,
        args.support_population,
        args.target_eval_area,
        args.oks_source,
        args.allow_any_pycocotools,
        not args.skip_float_certification,
    )
    payload["cache_provenance"]["gt_file_sha256"] = hashlib.sha256(args.gt.read_bytes()).hexdigest()
    payload["cache_provenance"]["predictions_file_sha256"] = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
    cert_input, oracle = split_oracle(payload)
    args.output.write_text(json.dumps(cert_input, indent=2, sort_keys=True) + "\n")
    if args.oracle_output:
        args.oracle_output.write_text(json.dumps(oracle, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
