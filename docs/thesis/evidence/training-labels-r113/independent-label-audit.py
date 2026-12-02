#!/usr/bin/env python3
"""Independently audit the frozen two-file TRAIN overlay and its native loader."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

FROZEN_MANIFEST = "ddfce8ed6c9d0cae43648739cbc5f19a25ff2280bbc0a58fed7bc513f16dfa97"
NATIVE_COMMIT = "ee00414e1d86e111ab17fe2aa12a29452eb4b55d"


def require(value, message):
    if not value:
        raise AssertionError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def fields(line):
    values = line.split()
    require(len(values) == 11, "Expected one class, four box fields and two corner triples")
    return values


def box(line):
    values = [Decimal(value.decode()) for value in fields(line)[1:5]]
    cx, cy, width, height = values
    return [(cx - width / 2) * 1280, (cy - height / 2) * 720,
            (cx + width / 2) * 1280, (cy + height / 2) * 720]


def tally(files):
    counts = Counter(images=len(files))
    for data in files.values():
        lines = data.splitlines()
        counts["empty_images"] += not lines
        for line in lines:
            values = fields(line)
            numbers = [Decimal(value.decode()) for value in values]
            require(all(n.is_finite() for n in numbers), "Nonfinite annotation")
            require(numbers[0] == 0 and numbers[3] > 0 and numbers[4] > 0, "Class or positive box dimensions")
            visible = [int(numbers[i]) for i in (7, 10)]
            require(all(v in (0, 2) for v in visible), "Unexpected corner visibility encoding")
            known = sum(v > 0 for v in visible)
            counts["fronts"] += 1
            counts["known_corners"] += known
            counts["unknown_corners"] += 2 - known
            counts[{0: "zero_known", 1: "one_known", 2: "complete"}[known]] += 1
            counts["partial"] += known < 2
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--recovery", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    release = args.repo / "data/reviews/training-fronts-2026-12-03-r113"
    manifest_path = release / "manifest.json"
    require(sha(manifest_path) == FROZEN_MANIFEST, "Frozen annotation manifest identity")
    manifest = read(manifest_path)
    stage_path = args.recovery / "staging.json"
    require(sha(stage_path) == manifest["source"]["r104_staging_sha256"], "Actual R104 staging identity")
    stage = read(stage_path)
    train = [row for row in stage["roles"]["reference"] if row["split"] == "train"]
    require(len(train) == len({row["id"] for row in train}) == 142, "Actual TRAIN inventory")
    inventory = args.repo / manifest["source"]["train_inventory_path"]
    require(sha(inventory) == manifest["source"]["train_inventory_sha256"], "Inventory receipt")
    baseline = {}
    for row in train:
        path = args.recovery / "train-labels" / (row["id"] + ".txt")
        require(sha(path) == row["label_sha256"], "Actual consumed baseline label: " + row["id"])
        baseline[row["id"]] = path.read_bytes()
    candidate = baseline.copy()
    require(sorted(p.name for p in (release / "labels").glob("*.txt"))
            == ["new_000041.txt", "new_000114.txt"], "Exactly two overlay files")
    amendments, preserved_rows, removed_rows = [], 0, 0
    for image in manifest["images"]:
        identity = image["image_id"]
        source = next(row for row in train if row["id"] == identity)
        original = baseline[identity]
        require(hashlib.sha256(original).hexdigest() == image["base_label_sha256"], "Baseline overlay binding")
        path = args.repo / image["candidate_label_path"]
        require(sha(path) == image["candidate_label_sha256"], "Candidate overlay binding")
        raster = args.images / image["image_file"]
        require(sha(raster) == image["image_sha256"] == source["image_sha256"], "Original image binding")
        updated = path.read_bytes()
        candidate[identity] = updated
        before, after = original.splitlines(keepends=True), updated.splitlines(keepends=True)
        require(len(before) == image["base_row_count"] and len(after) == image["candidate_row_count"], "Changed-file row counts")
        require(original.endswith(b"\n") and updated.endswith(b"\n"), "Terminal newline preserved")
        expected_map = []
        for old_row, old_line in enumerate(before, 1):
            removed = identity == "new_000114" and old_row == 7
            new_row = None if removed else old_row - (identity == "new_000114" and old_row > 7)
            expected_map.append({"original_id": f"R{old_row:03d}", "new_row": new_row,
                                 "status": "merged_into_R008" if removed else "retained"})
            if removed:
                require(all(Decimal(v.decode()) == 0 for v in fields(old_line)[5:]), "Removed row has no known corner")
                removed_rows += 1
                continue
            new_line = after[new_row - 1]
            prior_tokens, new_tokens = fields(old_line), fields(new_line)
            require(prior_tokens[5:] == new_tokens[5:], "Retained known and unknown corner tokens are byte-identical")
            edited = (identity, old_row) in (("new_000041", 9), ("new_000114", 8))
            if not edited:
                require(old_line == new_line, "Unaffected row byte identity")
                preserved_rows += 1
                continue
            require([i for i, pair in enumerate(zip(prior_tokens, new_tokens)) if pair[0] != pair[1]] == [1, 3],
                    "Only normalized centre-x and width fields may change")
            old_box, new_box = box(old_line), box(new_line)
            expected = old_box.copy()
            expected[2 if identity == "new_000041" else 0] = Decimal(720 if identity == "new_000041" else 595)
            require(new_box == expected, "Independent exact decimal boundary conservation")
            amendments.append({"image": identity, "original_id": f"R{old_row:03d}", "new_row": new_row,
                               "old_box_xyxy_px": [str(v) for v in old_box],
                               "new_box_xyxy_px": [str(v) for v in new_box]})
        require(expected_map == image["identity_map"], "Historical identity to row-position mapping")
        actual_edits = {change["original_id"]: change for change in image["changes"]}
        for old_id, change in actual_edits.items():
            old_index = int(old_id[1:]) - 1
            require(before[old_index].decode().rstrip("\r\n") == change["old_line"], "Manifest old row text")
            mapping = expected_map[old_index]
            if mapping["new_row"] is None:
                require(change["new_line"] is None, "Manifest removed row text")
            else:
                require(after[mapping["new_row"] - 1].decode().rstrip("\r\n") == change["new_line"], "Manifest new row text")
    changed = sorted(name for name in baseline if baseline[name] != candidate[name])
    require(changed == ["new_000041", "new_000114"] and removed_rows == 1 and len(amendments) == 2,
            "Complete overlay difference")
    counts = {"control": tally(baseline), "candidate": tally(candidate)}
    require(counts == manifest["counts"], "Independent full TRAIN counts")
    require(counts["control"]["known_corners"] == counts["candidate"]["known_corners"] == 7259,
            "Known corners conserved")
    require(counts["candidate"]["unknown_corners"] == counts["control"]["unknown_corners"] - 2,
            "Only two unknown slots on removed part disappear")

    # Parse and consume only the two physical images in each arm. No checkpoint is opened.
    native_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.native_root, text=True).strip()
    require(native_revision == NATIVE_COMMIT, "Native implementation commit")
    sys.path.insert(0, str(args.native_root))
    import torch
    import ultralytics
    from ultralytics.data.dataset import YOLODataset
    require(ultralytics.__version__ == "8.4.182" and
            Path(ultralytics.__file__).resolve().parent == (args.native_root / "ultralytics").resolve(), "Pinned native package")
    native_records = []
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="native-label-audit-", dir=args.output) as temporary:
        temporary = Path(temporary)
        for arm, files in (("control", baseline), ("candidate", candidate)):
            image_dir, label_dir = temporary / arm / "images", temporary / arm / "labels"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            for name in changed:
                shutil.copyfile(args.images / (name + ".png"), image_dir / (name + ".png"))
                (label_dir / (name + ".txt")).write_bytes(files[name])
            dataset = YOLODataset(img_path=str(image_dir), imgsz=1280, augment=False, cache=False,
                                  rect=False, batch_size=2, task="pose",
                                  data={"names": {0: "cassette"}, "nc": 1, "kpt_shape": [2, 3], "flip_idx": [1, 0]})
            require(len(dataset) == 2, "Native two-image dataset")
            for index, label in enumerate(dataset.labels):
                name = Path(label["im_file"]).stem
                expected = np.asarray([[float(value) for value in line.split()] for line in files[name].splitlines()], dtype=np.float32)
                require(np.array_equal(label["cls"], expected[:, :1]) and np.array_equal(label["bboxes"], expected[:, 1:5]),
                        "Native normalized boxes preserve every source row")
                require(np.array_equal(label["keypoints"], expected[:, 5:].reshape(-1, 2, 3)),
                        "Native known and unknown keypoint triples preserve every source row")
                sample = dataset[index]
                require(len(sample["cls"]) == len(expected) and tuple(sample["img"].shape) == (3, 1280, 1280),
                        "Native sample consumes image and preserves row count")
                require(np.array_equal(sample["keypoints"][..., 2].numpy(), expected[:, [7, 10]]), "Native transformed visibility flags")
                transformed = sample["bboxes"].numpy()
                # Both originals are 1280x720; the no-scale 1280 square adds 280 pixels above and below.
                expected_boxes = expected[:, 1:5].astype(np.float64)
                expected_boxes[:, 1] = (expected_boxes[:, 1] * 720 + 280) / 1280
                expected_boxes[:, 3] *= 720 / 1280
                require(np.allclose(transformed, expected_boxes, rtol=0, atol=2e-7), "Native letterbox box geometry")
                visible = expected[:, [7, 10]] > 0
                expected_points = expected[:, 5:].reshape(-1, 2, 3).astype(np.float64)
                expected_points[..., 1] = (expected_points[..., 1] * 720 + 280) / 1280
                require(np.allclose(sample["keypoints"].numpy()[..., :2][visible], expected_points[..., :2][visible],
                                    rtol=0, atol=2e-7), "Native known-corner letterbox geometry")
                native_records.append({"arm": arm, "image": name, "rows": len(expected),
                                       "known_corners": int(visible.sum()), "parser_arrays_exact": True,
                                       "sample_shape": list(sample["img"].shape), "sample_geometry_checked": True})
    require(sha(manifest_path) == FROZEN_MANIFEST, "Manifest unchanged by audit")
    for image in manifest["images"]:
        require(sha(args.repo / image["candidate_label_path"]) == image["candidate_label_sha256"]
                and sha(args.images / image["image_file"]) == image["image_sha256"], "Source bytes unchanged by native loader")
    source_hashes = {name: sha(args.native_root / "ultralytics/data" / name)
                     for name in ("dataset.py", "base.py", "utils.py")}
    report = {"schema": "r113-independent-training-overlay-audit-v1", "status": "passed",
              "reviewer_sha256": sha(Path(__file__)), "manifest_sha256": FROZEN_MANIFEST,
              "staging_sha256": sha(stage_path), "counts": counts, "changed_files": changed,
              "unchanged_train_files": 140, "unchanged_rows_in_changed_files": preserved_rows,
              "retained_box_edits": amendments, "removed_zero_corner_part_rows": removed_rows,
              "all_retained_corner_tokens_byte_identical": True, "identity_maps_independently_reconstructed": True,
              "native": {"commit": native_revision, "version": ultralytics.__version__, "torch": torch.__version__,
                         "source_hashes": source_hashes, "physical_images": 2, "arm_image_reads": 4,
                         "augmentation": False, "samples": native_records},
              "model_loads": 0, "model_forwards": 0, "optimizer_updates": 0,
              "limits": ["Physical ownership is the user's adjudication, supported by separate native-pixel inspection; this audit checks its exported representation.",
                         "The native sample check uses deterministic letterboxing, not a training augmentation trajectory.",
                         "No updated detector or recognition improvement is claimed."]}
    (args.output / "label-audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    text = """# Independent annotation-release audit

**Passed. No model was loaded or executed, and no optimizer was created.**

All 142 baseline TRAIN label files were checked against the actual R104 staging hashes. Exactly two overlay files differ. Every unchanged row in those files remains byte-identical, and the two retained edits change only normalized centre-x and width. Independent decimal arithmetic confirms xmax 720 px for new_000041/R009 and xmin 595 px for the retained old new_000114/R008, preserving their other boundaries exactly. The removed old R007 has no known corners. Historical row identities were reconstructed independently, including the subsequent row shift.

| Quantity | Control | Candidate |
|---|---:|---:|
| TRAIN images | 142 | 142 |
| Front rows | 3999 | 3998 |
| Known corners | 7259 | 7259 |
| Unknown corner slots | 739 | 737 |
| Complete-corner fronts | 3397 | 3397 |
| One-known-corner fronts | 465 | 465 |
| Zero-known-corner fronts | 137 | 136 |
| Empty images | 13 | 13 |

All retained known and unavailable corner tokens remain byte-identical. The two absent unknown slots belong solely to the removed cap-as-instance row; no retained corner was inferred or removed.

The pinned native YOLODataset independently parsed and consumed both source photographs for control and candidate labels. It preserved all rows and exact float32 class, box and keypoint arrays; deterministic 1280-square letterboxing preserved known-corner coordinates and visibility flags within normal float32 arithmetic. The source images, manifest and candidate files remained unchanged. This loader check does not reproduce stochastic training augmentation and supplies no recognition result.
"""
    (args.output / "label-audit.md").write_text(text)
    print(json.dumps({"status": "passed", "counts": counts, "native_samples": native_records,
                      "model_loads": 0, "model_forwards": 0, "optimizer_updates": 0}))


if __name__ == "__main__":
    main()
