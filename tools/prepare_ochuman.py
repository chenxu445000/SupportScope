"""Build the exact evaluation annotation file from licensed OCHuman splits."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

SPLITS = {
    "val": ("2a3ce343299569ab0dfbc28d45549277ca4774ab8186588f0d72496ad9462d8c", 2500, 4291),
    "test": ("22eef454ac7046eedffc9864948b713a0f40c5da10744b8bce4933d17169e28e", 2231, 3819),
}
COMBINED = "e081eddf19c375cdc397815be0bfbdd1b63379e092adbacbbc5a691ed7371d25"


def read_split(path, name):
    expected, images, annotations = SPLITS[name]
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"{name} input differs from the recorded corrected-2019 release")
    split = json.loads(data)
    if (len(split["images"]), len(split["annotations"])) != (images, annotations):
        raise ValueError(f"{name} image/annotation counts differ from the recorded release")
    return split


def combine(val, test):
    images, annotations = [], []
    for name, split in (("val", val), ("test", test)):
        image_ids = {int(row["id"]): int(Path(row["file_name"]).stem) for row in split["images"]}
        images.extend(dict(row, id=image_ids[int(row["id"])], official_split=name)
                      for row in split["images"])
        for row in split["annotations"]:
            annotations.append(dict(row, id=len(annotations) + 1,
                                    image_id=image_ids[int(row["image_id"])], official_split=name))
    if len({x["id"] for x in images}) != 4731 or len(annotations) != 8110:
        raise ValueError("combined annotation counts or unique image IDs differ")
    combined = {"images": images, "annotations": annotations, "categories": val["categories"]}
    return json.dumps(combined, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = combine(read_split(args.val, "val"), read_split(args.test, "test"))
    if sha256(data).hexdigest() != COMBINED:
        raise ValueError("combined output SHA-256 differs from the original experiment")
    with args.output.open("xb") as out:
        out.write(data)
    print(f"4731 images, 8110 annotations, SHA-256 {COMBINED}")


if __name__ == "__main__":
    main()
