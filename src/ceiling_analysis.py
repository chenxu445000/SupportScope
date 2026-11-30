#!/usr/bin/env python3
"""Go/no-go ceiling C* for geometry-constrained tightening (analysis only, NOT a certificate).

Shared-detection geometric coupling can only act on detections in images with >= 2 GTs;
for a single GT the cached OKS (plus m) is essentially all the information, and the moment
bound is tight for it.  This script gives every edge in multi-GT images its EXACT target OKS
from the oracle and leaves single-GT images on the current moment bounds.

Scope (important): C* is an upper reference for methods that tighten per-edge OKS
information in multi-GT images WITHIN the current certification architecture.  It is not an
information-theoretic bound for all possible certifiers: the per-prefix TP/FP combination
and the AP envelope remain as conservative as in B1.  Sign certification uses strict
inequalities against the canonical (source) AP.

Usage: python ceiling_analysis.py CERT_INPUT.json ORACLE.json [--source-ap 0.5413]
"""
import argparse, json
from supportscope_cert import certify_dataset, merge_oracle


def idealise(cert_input, oracle, min_gts=2, return_cells=False):
    """Returns (payload, n_images, n_evaluated_edges[, n_oracle_cells]).

    n_evaluated_edges counts only edges COCOeval actually reads (top max_dets detections per
    image x GTs); n_oracle_cells counts every replaced matrix cell (can be larger).
    """
    full = merge_oracle(cert_input, oracle)
    max_dets = int(full.get("max_dets", 20))
    n_img = n_edges = n_cells = 0
    for cat in full["categories"]:
        for im in cat["images"]:
            if len(im["gts"]) >= min_gts and im["dts"]:
                n_img += 1
                for gt in im["gts"]:
                    gt["source_support"] = gt["target_support"]        # identity edge -> exact replay
                im["cached_oks"] = im.pop("target_oks_exact")
                n_cells += sum(len(r) for r in im["cached_oks"])
                n_edges += min(len(im["dts"]), max_dets) * len(im["gts"])
            else:
                im.pop("target_oks_exact", None)
    return (full, n_img, n_edges, n_cells) if return_cells else (full, n_img, n_edges)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cert_input"); ap.add_argument("oracle")
    ap.add_argument("--source-ap", type=float, help="canonical (source) AP, to test sign certification")
    a = ap.parse_args()
    cert_input = json.load(open(a.cert_input)); oracle = json.load(open(a.oracle))
    base = certify_dataset(cert_input)["aggregates"]["all"]
    ideal, n_img, n_edges = idealise(cert_input, oracle)
    ceil = certify_dataset(ideal)["aggregates"]["all"]
    print(f"current      : [{base['ap_lower']:.6f}, {base['ap_upper']:.6f}] width {base['width']:.6f}")
    print(f"ceiling      : [{ceil['ap_lower']:.6f}, {ceil['ap_upper']:.6f}] width {ceil['width']:.6f}"
          f"   ({n_img} multi-GT images, {n_edges} edges made exact)")
    print(f"width removable by geometry at most: {1 - ceil['width'] / base['width']:.1%}")
    if a.source_ap is not None:
        for name, r in (("current", base), ("ceiling", ceil)):
            sign = "positive" if r["ap_lower"] > a.source_ap else "negative" if r["ap_upper"] < a.source_ap else "NOT certified"
            print(f"sign of delta AP vs source {a.source_ap:.6f} ({name}): {sign}")


if __name__ == "__main__":
    main()
