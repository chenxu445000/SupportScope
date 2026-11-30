# SupportScope

Research code and numerical records for *Re-scoring Keypoint AP Without
Predictions: Certified Bounds Under a Change of OKS Area*, based on the
2026-11-13 research version. This repository contains SupportScope **0.2.0**.

SupportScope computes conditional bounds on keypoint average precision under
changes to the area used to normalize Object Keypoint Similarity (OKS). It takes
a trusted source evaluation record and a specified evaluator and does not need
target predictions. The proof conditions and numerical domains are described
in the paper's Online Resource 1 and in the technical notes here.

## Start here

Use CPython 3.12.3. To recreate the checked Apple Silicon macOS environment:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes -r requirements-macos-arm64-py312.lock
python -m pip install --no-build-isolation --no-deps -e .
python -m unittest discover -s tests -v
```

On other platforms, install with `python -m pip install '.[test]'` and run the
tests. An install that passes tests can still have a different evaluator
identity. Do not reuse a certificate as evidence for a different evaluator.

## Reproduce the released numbers

From the repository root, in a clean working copy:

```sh
python reproduce_main_table.py
python verify_reconstruction.py results/C3
```

The first command checks the released certificates against the saved reference
AP and precision values and rebuilds `REBUILT_MAIN_TABLE.csv`. The second
checks the released location-exposure summaries and recorded counts. The
successful OCHuman run's exact primary AP entries and validation counts are in
[`results/OCHuman_successful_run.json`](results/OCHuman_successful_run.json).

See [data and full replay](docs/FULL_REPLAY.md) for exact dataset acquisition,
paper protocols, input hashes, and the additional inputs and runtime evidence
required for an end-to-end replay. See [figure regeneration](docs/FIGURES.md)
to regenerate the panels from the numerical tables. Software tests, numerical
reconstruction, and end-to-end replay validate different parts of the work.

## Repository map

| Path | Contents |
| --- | --- |
| `src/`, `tests/` | Reviewed Python implementation and all 102 tests |
| `examples/`, `source_bundle/` | Constructed example and reduced COCO regression fixture |
| `analysis/`, `conditional_execution_sources/` | Record-format, geometry and conditional experiment code |
| `results/`, `figures/data/` | Numerical evidence used by the paper |
| `figures/source/` | Original figure scripts |
| `provenance/`, `SHA256SUMS.txt` | Original archive digests and delivered-file digests |

The implementation is [MIT licensed](LICENSE). For the COCO-derived fixture,
dataset access, and dependency licensing, see [licenses and attribution](docs/LICENSES.md).
The historical author-only records remain with the original study materials.
