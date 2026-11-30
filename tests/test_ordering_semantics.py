#!/usr/bin/env python3
"""Regression tests for COCOeval ordering semantics (expected values confirmed with pycocotools==2.0.10).

1. Cross-image score ties: accumulate() breaks ties in ascending image-id order
   (evaluate() sorts imgIds via np.unique), regardless of the GT JSON "images" order.
2. Within-image score ties: evaluateImg() uses a stable mergesort, so the order of
   detections in the prediction file decides tied detections.
3. GT OKS ties: matching uses `if iou < best: continue`, so on an exact tie the LATER
   GT (in annotation-file order, after the stable ignore sort) wins.
4. Recall grid: Params uses np.linspace(0, 1, 101); linspace[70] == 0.7000000000000001,
   so recall 7/10 does NOT reach that grid point in searchsorted().  Default-parameter
   COCOeval gives 70/101, not the exact-rational 71/101.
Exact-path AP must equal pycocotools; certificate intervals must contain it.
NOTE: this is an internal regression suite (expected values were taken from pycocotools);
the independent evidence is test_official_oracle.py.
"""
import unittest
from build_cache_from_coco import build_payload
from supportscope_cert import certify_dataset, exact_dataset_ap, split_oracle

CATS = [{"id": 1, "name": "person", "supercategory": "person",
         "keypoints": [f"k{i}" for i in range(17)], "skeleton": []}]

def kp(x0, y0, v):
    out = []
    for k in range(17):
        out += [x0 + 3 * k, y0 + 2 * k, v]
    return out

def gt(ann_id, img, x0, y0=100):
    return {"id": ann_id, "image_id": img, "category_id": 1, "keypoints": kp(x0, y0, 2),
            "num_keypoints": 17, "area": 5000.0, "bbox": [x0 - 5, y0 - 5, 60, 45], "iscrowd": 0}

def det(img, x0, y0, score):
    return {"image_id": img, "category_id": 1, "keypoints": kp(x0, y0, 1), "score": score}

def dataset(images, anns):
    return {"info": {}, "licenses": [], "categories": CATS,
            "images": [{"id": i, "width": 640, "height": 480} for i in images], "annotations": anns}

class OrderingSemanticsTest(unittest.TestCase):
    def check(self, gd, preds, expected):
        payload = build_payload(gd, [dict(p) for p in preds], 1, "area", "area", "scored", "source")
        exact = exact_dataset_ap(payload)["aggregates"]["all"]
        cert = certify_dataset(split_oracle(payload)[0])["aggregates"]["all"]
        self.assertAlmostEqual(exact, expected, places=12)
        self.assertLessEqual(cert["ap_lower"], expected + 1e-12)
        self.assertGreaterEqual(cert["ap_upper"], expected - 1e-12)

    def test_cross_image_score_tie(self):
        anns = [gt(11, 1, 100), gt(21, 2, 100)]
        preds = [det(2, 400, 300, 0.5), det(1, 100, 100, 0.5)]   # FP in image 2, TP in image 1
        for order in ([1, 2], [2, 1]):
            self.check(dataset(order, anns), preds, 51 / 101)

    def test_within_image_score_tie(self):
        tp, fp = det(1, 100, 100, 0.5), det(1, 400, 300, 0.5)
        self.check(dataset([1], [gt(1, 1, 100)]), [tp, fp], 1.0)
        self.check(dataset([1], [gt(1, 1, 100)]), [fp, tp], 0.5)

    def test_gt_oks_tie_later_gt_wins(self):
        # det1 is exactly 3 px from both GTs (integer geometry -> bitwise-equal OKS);
        # det2 sits 3 px from G1 only.  Which GT det1 takes depends on GT file order.
        d1, d2 = det(1, 100, 100, 0.9), det(1, 106, 100, 0.8)
        g1, g2 = gt(1, 1, 103, 100), gt(2, 1, 100, 103)
        self.check(dataset([1], [g1, g2]), [d1, d2], 0.9)
        self.check(dataset([1], [g2, g1]), [d1, d2], 0.6524752475247525)

    def test_recall_grid_uses_official_linspace(self):
        anns = [gt(g + 1, 1, 60 * g) for g in range(10)]
        preds = [det(1, 60 * g, 100, 0.9 - 0.01 * g) for g in range(7)]  # 7 exact TPs, no FP
        self.check(dataset([1], anns), preds, 70 / 101)

if __name__ == "__main__":
    unittest.main(verbosity=2)
