# License and attribution

- SupportScope code is provided under the author-supplied [MIT license](../LICENSE).
  The versioned numerical projections, interval summaries and study figures
  accompany the article. No broader data license is asserted for the
  underlying datasets or original predictions.
- The regression fixture
  `source_bundle/torchvision_keypointrcnn.source.json.gz` contains selected
  modified COCO 2017 **annotations** and derived evaluation statistics. Credit:
  COCO Consortium, [Microsoft COCO: Common Objects in Context](https://arxiv.org/abs/1405.0312).
  Its COCO annotation portion is provided under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) per the
  [COCO terms](https://cocodataset.org/dataset/termsofuse.htm).
  [Fixture provenance](../FIXTURE_PROVENANCE.json) records the subset, descriptor
  redaction and integrity changes. The fixture contains no COCO images or
  original prediction coordinates. COCO image rights are governed separately.
- We link to [OCHuman](https://github.com/liruilong940607/OCHumanApi) for official
  access to source data. The upstream repository's MIT notice covers its API
  code. This delivery includes no OCHuman images, annotations, or redistributed
  OCHuman API code. Its OCHuman result files contain numerical summaries derived
  from the evaluation.
- Dependencies are obtained upstream using the provided installation files.
  No wheels, third-party packages, or model weights are vendored.
  [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt),
  [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt),
  [mpmath](https://github.com/mpmath/mpmath/blob/master/LICENSE),
  [pycocotools](https://github.com/ppwwyyxx/cocoapi/blob/master/license.txt), and
  [Matplotlib](https://matplotlib.org/stable/project/license.html) retain their
  respective licenses and bundled notices. The figure environment uses
  Matplotlib's fonts and preserves the original figure assets.
