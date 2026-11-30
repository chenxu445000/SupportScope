#!/usr/bin/env python3
"""Independent oracle tests: unmodified pycocotools 2.0.10 COCOeval with DEFAULT Params.

No payload value is ever written into the official evaluator's params.  Every slice is
checked with no tolerance:
  * identity transform (support unchanged): ap_lower == ap_upper == official, bit for bit;
  * real support change (0.53 x bbox for all GT, also used for area ranges, i.e. the
    xtcocotools/MMPose use_area=False semantics): ap_lower <= official <= ap_upper;
  * the exact replay path equals the official value bit for bit.
"""
import contextlib, copy, io, random, unittest
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from build_cache_from_coco import build_payload
from supportscope_cert import certify_dataset, exact_dataset_ap, merge_oracle, split_oracle

CATS = [{"id": 1, "name": "person", "supercategory": "person",
         "keypoints": [f"k{i}" for i in range(17)], "skeleton": []}]
AREAS = ["all", "medium", "large"]          # default keypoint areaRngLbl order


def official(gd, preds, area_override=None):
    data = copy.deepcopy(gd)
    if area_override:
        for a in data["annotations"]:
            a["area"] = area_override(a)
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO(); g.dataset = data; g.createIndex(); d = g.loadRes(copy.deepcopy(preds))
        e = COCOeval(g, d, "keypoints"); e.evaluate(); e.accumulate(); e.summarize()
    prec = e.eval["precision"]                       # [T, R, K, A, M]
    slices = {}
    for a, name in enumerate(AREAS):
        for t in range(prec.shape[0]):
            v = prec[t, :, 0, a, 0]
            if np.all(v > -1):
                slices[(name, t)] = float(v.mean())
    return slices, {"all": e.stats[0], "medium": e.stats[3], "large": e.stats[4]}


def kp(x0, y0, v):
    out = []
    for k in range(17):
        out += [x0 + 3 * k, y0 + 2 * k, v]
    return out


def ordering_cases():
    def gt(i, img, x0, y0=100):
        return {"id": i, "image_id": img, "category_id": 1, "keypoints": kp(x0, y0, 2), "num_keypoints": 17,
                "area": 5000.0, "bbox": [x0 - 5, y0 - 5, 60, 45], "iscrowd": 0}
    def det(img, x0, y0, s):
        return {"image_id": img, "category_id": 1, "keypoints": kp(x0, y0, 1), "score": s}
    def ds(imgs, anns):
        return {"info": {}, "licenses": [], "categories": CATS,
                "images": [{"id": i, "width": 640, "height": 480} for i in imgs], "annotations": anns}
    yield ds([2, 1], [gt(11, 1, 100), gt(21, 2, 100)]), [det(2, 400, 300, .5), det(1, 100, 100, .5)]
    yield ds([1], [gt(1, 1, 100)]), [det(1, 400, 300, .5), det(1, 100, 100, .5)]
    yield ds([1], [gt(1, 1, 103, 100), gt(2, 1, 100, 103)]), [det(1, 100, 100, .9), det(1, 106, 100, .8)]
    yield ds([1], [gt(2, 1, 100, 103), gt(1, 1, 103, 100)]), [det(1, 100, 100, .9), det(1, 106, 100, .8)]
    yield ds([1], [gt(g + 1, 1, 60 * g) for g in range(10)]), [det(1, 60 * g, 100, .9 - .01 * g) for g in range(7)]


def random_case(seed):
    rng = random.Random(seed)
    anns, preds, imgs = [], [], []
    for iid in rng.sample(range(1, 100000), 25):                      # unsorted image ids
        imgs.append({"id": iid, "width": 900, "height": 900})
        people = []
        for _ in range(rng.choice([1, 1, 2, 3, 5, 8])):
            cx, cy, s = 300 + rng.uniform(-90, 90), 300 + rng.uniform(-90, 90), rng.uniform(40, 160)
            k = []
            for _ in range(17):
                k += [cx + s * rng.uniform(-.4, .4), cy + s * rng.uniform(-.8, .8), 2 if rng.random() < .8 else 0]
            nv = sum(1 for v in k[2::3] if v > 0)
            crowd = rng.random() < 0.08
            if rng.random() < 0.08:
                k = [c if j % 3 != 2 else 0 for j, c in enumerate(k)]; nv = 0
            bw, bh = .8 * s, 1.6 * s
            anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": 1, "keypoints": k, "num_keypoints": nv,
                         "area": bw * bh * rng.uniform(.3, .8), "bbox": [cx - bw / 2, cy - bh / 2, bw, bh],
                         "iscrowd": int(crowd)})
            people.append((k, s))
        for _ in range(rng.randint(len(people), 22)):                  # > maxDets sometimes
            k, s = rng.choice(people); noise = rng.choice([.03, .08, .2])
            dk = []
            for j in range(17):
                dk += [k[3 * j] + rng.gauss(0, noise * s), k[3 * j + 1] + rng.gauss(0, noise * s), 1]
            preds.append({"image_id": iid, "category_id": 1, "keypoints": dk,
                          "score": round(rng.uniform(.05, .99), 2)})     # rounded -> ties
    return {"info": {}, "licenses": [], "categories": CATS, "images": imgs, "annotations": anns}, preds


def cases():
    yield from ordering_cases()
    for seed in range(6):
        yield random_case(seed)


def zero_visible_adversarial(seed=3):
    """GTs without visible keypoints, tiny areas, coordinates ~1e3, predictions hugging the
    expanded box: pycocotools' float OKS differs from the real OKS by MORE than 1e-13 here."""
    rng = random.Random(seed)
    anns, preds, imgs = [], [], []
    for i in range(120):
        iid = 1000 + 7 * i
        imgs.append({"id": iid, "width": 4000, "height": 4000})
        bx, by, bw, bh = rng.uniform(500, 3900), rng.uniform(500, 3900), rng.uniform(1, 6), rng.uniform(1, 6)
        anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": 1, "keypoints": [0] * 51,
                     "num_keypoints": 0, "area": rng.uniform(.5, 8), "bbox": [bx, by, bw, bh], "iscrowd": 0})
        cx, cy = rng.uniform(100, 400), rng.uniform(100, 400)
        anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": 1, "keypoints": kp(cx, cy, 2),
                     "num_keypoints": 17, "area": 3000.0, "bbox": [cx - 5, cy - 5, 60, 45], "iscrowd": 0})
        x0, y0 = bx - bw, by - bh
        for _ in range(2):
            k = []
            for _ in range(17):
                k += [x0 - .3 * rng.random() * 10 ** rng.uniform(-6, 0), y0 - .3 * rng.random() * 10 ** rng.uniform(-6, 0), 1]
            preds.append({"image_id": iid, "category_id": 1, "keypoints": k, "score": round(rng.random(), 2)})
        preds.append({"image_id": iid, "category_id": 1, "score": round(rng.random(), 2),
                      "keypoints": [v + (rng.gauss(0, 2) if j % 3 != 2 else 0) for j, v in enumerate(kp(cx, cy, 1))]})
    return {"info": {}, "licenses": [], "categories": CATS, "images": imgs, "annotations": anns}, preds


class OfficialOracleTest(unittest.TestCase):
    def test_fixed_float_assumption_would_fail_but_certified_bound_holds(self):
        gd, preds = zero_visible_adversarial()
        pl = build_payload(gd, copy.deepcopy(preds), 1, "area", "bbox053", "all", "target-support")
        self.assertEqual(pl["cache_provenance"]["float_error_bound_method"], "certified-per-edge")
        self.assertGreater(max(pl["cached_oks_abs_error"], pl["target_oks_abs_error"]), 1e-13)
        off, _ = official(gd, preds, lambda a: 0.53 * a["bbox"][2] * a["bbox"][3])
        cert_input, _ = split_oracle(pl)
        cert = certify_dataset(cert_input)
        got = {(s["area"], i % 10): s for i, s in enumerate(cert["slices"])}
        self.assertTrue(off)
        for key, value in off.items():
            self.assertLessEqual(got[key]["ap_lower"], value, key)
            self.assertGreaterEqual(got[key]["ap_upper"], value, key)

    def test_pinned_pycocotools(self):
        from importlib.metadata import version
        self.assertEqual(version("pycocotools"), "2.0.10")

    def test_identity_is_exact_singleton(self):
        for n, (gd, preds) in enumerate(cases()):
            off, stats = official(gd, preds)
            pl = build_payload(gd, copy.deepcopy(preds), 1, "area", "area", "scored", "annotation")
            cert_input, _ = split_oracle(pl)
            cert = certify_dataset(cert_input)
            got = {(s["area"], i % 10): s for i, s in enumerate(x for x in cert["slices"])}
            for key, value in off.items():
                s = got[key]
                self.assertTrue(s["available"], (n, key))
                self.assertEqual(s["ap_lower"], value, (n, key))
                self.assertEqual(s["ap_upper"], value, (n, key))
            for name, value in stats.items():
                if value >= 0:
                    agg = cert["aggregates"][name]
                    self.assertEqual(agg["ap_lower"], value, (n, name))
                    self.assertEqual(agg["ap_upper"], value, (n, name))

    def test_support_change_is_sound_and_exact_path_matches(self):
        override = lambda a: 0.53 * a["bbox"][2] * a["bbox"][3]
        for n, (gd, preds) in enumerate(cases()):
            off, stats = official(gd, preds, override)
            pl = build_payload(gd, copy.deepcopy(preds), 1, "area", "bbox053", "all", "target-support")
            cert_input, oracle = split_oracle(pl)
            cert = certify_dataset(cert_input)                      # never sees target OKS
            exact = exact_dataset_ap(merge_oracle(cert_input, oracle))
            got = {(s["area"], i % 10): s for i, s in enumerate(cert["slices"])}
            ex = {(s["area"], i % 10): s for i, s in enumerate(exact["slices"])}
            for key, value in off.items():
                s = got[key]
                self.assertTrue(s["available"], (n, key))
                self.assertLessEqual(s["ap_lower"], value, (n, key))
                self.assertGreaterEqual(s["ap_upper"], value, (n, key))
                self.assertEqual(ex[key]["ap"], value, (n, key))
            for name, value in stats.items():
                if value >= 0:
                    self.assertEqual(exact["aggregates"][name], value, (n, name))
                    agg = cert["aggregates"][name]
                    self.assertLessEqual(agg["ap_lower"], value)
                    self.assertGreaterEqual(agg["ap_upper"], value)


if __name__ == "__main__":
    unittest.main(verbosity=2)
