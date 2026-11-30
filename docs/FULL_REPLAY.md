# Data access and full replay

## Obtain and verify ground truth

- **COCO.** Use [COCO val2017](https://cocodataset.org/#download). Download the
  2017 train/validation annotations and extract
  `annotations/person_keypoints_val2017.json`. The locked ground truth contains
  5,000 images, 11,004 person annotations, and 6,352 scored ground truths.
  Download the official val2017 images only if you need to rerun model inference.
- **OCHuman.** Follow the [official project's download instructions](https://github.com/liruilong940607/OCHumanApi#download-links)
  and applicable access terms. Use the corrected June 2019 COCO-format
  validation and test files for the keypoint-and-mask subset:
  `ochuman_coco_format_val_range_0.00_1.00.json` (2,500 images, 4,291
  annotations) and `ochuman_coco_format_test_range_0.00_1.00.json` (2,231
  images, 3,819 annotations). This merge reproduces the study's exact
  annotation file. It uses numeric image filenames as dataset IDs and assigns
  global annotation IDs in validation-then-test order.

```sh
mkdir -p local_inputs local_runs
python tools/prepare_ochuman.py \
  --val local_inputs/ochuman_coco_format_val_range_0.00_1.00.json \
  --test local_inputs/ochuman_coco_format_test_range_0.00_1.00.json \
  --output local_inputs/combined_native_gt.json
```

The script validates both upstream hashes and requires an exact output hash.
It writes 4,731 images and 8,110 annotations. The
[original input checksum list](../provenance/EXPERIMENT_INPUT_HASHES.json)
gives the expected ground-truth and prediction SHA-256 values. For example,
run `shasum -a 256 local_inputs/person_keypoints_val2017.json` on macOS or
`sha256sum local_inputs/person_keypoints_val2017.json` on Linux.

## Obtain the exact original predictions and evaluator

Request authorized access from the corresponding author to the original
COCO-format JSONL predictions, source records, evaluation drivers, and
runtime descriptions. Access is subject to the original dataset and model
terms and the authors' ability to share the material. The repository contains
no original predictions, model weights, dataset images, or OCHuman annotations.
Public weights, fresh predictions, a reduced fixture, or an identical package
version do not establish that a historical input or evaluator is the same.
Fresh predictions may support a new evaluation on the same protocol.

The four models are DETRPose-S, Keypoint R-CNN, ViTPose+ Small, and
YOLO11n-Pose. Keep the exact prediction list ordering and scores. The ViTPose+
Small experiment uses the Keypoint R-CNN detector boxes, order, and scores with
its own predicted keypoints. Confirm the eight prediction digests in the
input list before comparing published numbers. For exact replay, validate that
the complete observed evaluator descriptor for the relevant run matches the
source binding. The historical macOS 27.2 and 27.2.1 environments used distinct
descriptions. The latter is used for the successful OCHuman run. The dependency
lock supports recreation of the software environment and only one component
of the evaluator identity.

## Apply the experiment protocol

1. Use `pycocotools==2.0.10` and the recorded settings. Evaluate the person
   category at the ten OKS thresholds from 0.50 to 0.95, with the 101-point
   recall grid, maxDets 20, and the all, medium, and large area slices. Preserve
   evaluator order, matching ties, ignore/crowd treatment and the official
   detection-ID mapping from prediction-list order. For OCHuman, set an empty
   `info` object in the in-memory GT dict if the field is absent before calling
   `COCO.loadRes`. Keep the on-disk input intact.
2. Keep the native source areas. For the main COCO rule and the OCHuman rule,
   use `0.53 * (width * height)` for scored GT. For the COCO full-box stress test,
   use `width * height` for scored GT. Keep source areas for other GT. A scored
   GT is non-crowd and has a positive declared keypoint count. Under each rule,
   use the changed target areas for GT area eligibility as well as OKS.
3. Generate trustworthy source records in an isolated source phase, using
   official source OKS, the per-edge numerical bounds and recorded evaluator
   binding described in Online Resource 1. Archive their hashes. The historical
   OCHuman run uses the extended coordinate domain in Appendix B and checks
   for changed-area zero-visible records and invalid domain inputs before
   certification. The packaged `src/build_cache_from_coco.py` is the lower-level
   COCO cache utility. It does not replace the historical source-record
   producer or attest a new evaluator. Use the original authorized producer
   when rebuilding the source records from scratch.
4. With matching source records and descriptors accessible locally, run the
   SupportScope CLI for each dataset/model/rule and for `K = 1, 4, 16, 1048576`.
   Example for one model and the 0.53 rule:

   ```sh
   supportscope --source local_inputs/model.source.json.gz \
     --evaluator local_inputs/model.evaluator.json --rule bbox053 --K 4 \
     --output local_runs/model.bbox053.K4.json
   ```

   Use `--rule bbox` for the COCO full-box stress test. For an OKS-only
   baseline, use the same `prepare_mode_b` returned payload and error margin,
   remove `sketch_s1_d` from each image and `sketch_mode` from the payload,
   and run `certify_dataset(payload, strict=True)`. Finish writing and hashing
   certificates before the official target evaluation.
5. Run the official evaluator separately with the same predictions for the
   original and target annotation areas. Compare target AP and every applicable
   precision cell to the certificate without a tolerance. The sensitivity
   bounds must be contained in the OKS-only bounds in the reported comparisons.
   The reported status and exact OCHuman checks are recorded in
   [the successful-run numerical extract](../results/OCHuman_successful_run.json).
6. For the record-design and geometry stages, use the pair order, GT, original
   prediction coordinates and approved private record identifiers. The
   `analysis/` modules contain the original record and geometry routines. The
   conditional moment-sampling script documents the original solver and its
   input requirements. Reconstruct the released table from the included saved
   reference records with `python reproduce_main_table.py`. The checked-in
   geometry outputs summarize the reported attacks and cannot reconstruct an
   original coordinate-level verification without those inputs.
