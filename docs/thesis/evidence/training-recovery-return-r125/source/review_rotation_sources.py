#!/usr/bin/env python3
"""Verify rotation-proposal source identities and scalar geometry only.

No images, native augmentation methods, model code or training are executed.
Example: python <this-file> --native-augment /path/to/ultralytics/data/augment.py --check
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[5]
OUTPUT = Path(__file__).resolve().parents[1] / "rotation-source-review.json"
INPUTS = {
    "docs/thesis/evidence/current-augmentation-r80/summary.json": "470b11e2e606a988fb37635a73342811d366ba1bfef7e2a7a1913e26f8dc5e63",
    "docs/thesis/evidence/thin-training-r120/input/input-validation.json": "cfabdaaf95250d5cb637e39ebaa1ff0dc061cc04ad6aaa1fc6db4689b11f4f36",
    "docs/thesis/evidence/training-seed-r121/protocol.json": "74281923e8f8f8ef2e64fa62c2c15594e7dcbdaf94fd9e30015d181833cd08eb",
}
NATIVE_SHA = "802333ea359def55e88f61d6726e35c29d28a6491110840a5e912ec1fafd1de3"
NATIVE_URL = "https://github.com/ultralytics/ultralytics/blob/ee00414e1d86e111ab17fe2aa12a29452eb4b55d/ultralytics/data/augment.py"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_inputs(root):
    result = {}
    for relative, expected in INPUTS.items():
        path = root / relative
        raw = path.read_bytes() if path.exists() else subprocess.check_output(
            ["git", "show", "HEAD:" + relative], cwd=root)
        require(sha(raw) == expected, "Input SHA256 differs: " + relative)
        result[relative] = json.loads(raw)
    return list(result.values())


def native_angle_fact(path):
    raw = path.read_bytes()
    require(sha(raw) == NATIVE_SHA, "Native augmentation SHA256 differs")
    tree = ast.parse(raw)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RandomPerspective")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_compute_affine_matrix")
    expected = ast.parse("a = random.uniform(-self.degrees, self.degrees)").body[0]
    matches = [n for n in method.body if ast.dump(n, include_attributes=False) == ast.dump(expected, include_attributes=False)]
    require(len(matches) == 1, "Unconditional native angle assignment differs")
    angle = matches[0]
    before = method.body[:method.body.index(angle)]
    require(all(isinstance(n, (ast.Expr, ast.Assign)) for n in before), "Control flow before angle draw changed")
    return {"path": "ultralytics/data/augment.py", "source_url": NATIVE_URL, "sha256": NATIVE_SHA,
            "method": "RandomPerspective._compute_affine_matrix", "line_1based": angle.lineno,
            "assignment": ast.unparse(angle), "assignment_ast_sha256": sha(ast.dump(angle, include_attributes=False).encode()),
            "assignment_is_direct_unconditional_method_statement": True,
            "bounds_if_degrees_is_zero": [0.0, 0.0],
            "uniform_call_skipped_when_degrees_is_zero": False,
            "interpretation": "Whenever this pinned affine method is invoked, zero degrees still calls random.uniform(0, 0). The angle call is not removed. This source inspection does not execute the method or prove pairing of a complete augmentation pipeline."}


def build(root, native_path):
    old, current, protocol = read_inputs(root)
    previous = {r["id"]: r for r in old["current_training_entries"]}
    present = {r["id"]: r for r in current["source_images_and_labels"]}
    require(len(previous) == len(old["current_training_entries"]) and
            len(present) == len(current["source_images_and_labels"]), "Duplicate image identity")
    shared = sorted(previous.keys() & present.keys())
    changed = [i for i in shared if previous[i]["label_sha256"] != present[i]["label_sha256"]]
    added = sorted(present.keys() - previous.keys())
    census = {"r80_images": len(previous), "current_r120_train_images": len(present), "shared_images": len(shared),
              "shared_image_hashes_equal": sum(previous[i]["image_sha256"] == present[i]["image_sha256"] for i in shared),
              "shared_label_hashes_equal": len(shared) - len(changed), "changed_label_images": changed,
              "added_training_images": added, "r80_images_absent_from_current": sorted(previous.keys() - present.keys())}
    require((census["r80_images"], census["current_r120_train_images"], census["shared_images"],
             census["shared_image_hashes_equal"], census["shared_label_hashes_equal"]) == (137, 142, 137, 137, 135),
            "Expected cohort identity differs")
    require(changed == ["new_000041", "new_000114"] and
            added == ["frame_0146", "frame_0160", "frame_0178", "frame_0371", "frame_0383"],
            "Amended/added image identities differ")
    examples = []
    for row in old["counts"]["review_cases"]:
        identity = row["image_id"]
        require(row["label_sha256"] == previous[identity]["label_sha256"], "R80 review-label binding differs")
        geometry = row["geometry"]
        examples.append({"image_id": identity, "historical_sample_id": row["sample_id"],
            "historical_source_row_1based": row["source_row"], "historical_known_corners": row["source_known_corners"],
            "historical_image_sha256": previous[identity]["image_sha256"],
            "current_image_sha256": present[identity]["image_sha256"],
            "historical_label_sha256": row["label_sha256"], "current_label_sha256": present[identity]["label_sha256"],
            "image_bytes_match": previous[identity]["image_sha256"] == present[identity]["image_sha256"],
            "label_bytes_match": row["label_sha256"] == present[identity]["label_sha256"],
            "historical_source_width_height_px": [geometry["source"]["width_px"], geometry["source"]["height_px"]],
            "historical_rotation_degrees": geometry["rotation_degrees"],
            "historical_enclosure_area_ratio": geometry["envelope_area_ratio"],
            "geometry_scope": "Previously recorded R80 transformation; not a new augmentation or current training exposure measurement."})
    examples.sort(key=lambda r: r["image_id"])
    require([r["image_id"] for r in examples if r["label_bytes_match"]] == ["new_000001", "new_000027"],
            "Current unchanged example identities differ")
    require([r["image_id"] for r in examples if not r["label_bytes_match"]] == ["new_000114"],
            "Amended historical cap identity differs")
    require(protocol["profile"] == "r121-seed47" and protocol["recipe"]["degrees"] == 5.0 and
            current["resolved_cfg"]["degrees"] == 5.0, "Prepared/current rotation range differs")
    theta, width, height = math.radians(5.0), 10.0, 1.0
    ratio = 1 + (width / height + height / width) * abs(math.sin(theta) * math.cos(theta))
    enclosing_w = width * abs(math.cos(theta)) + height * abs(math.sin(theta))
    enclosing_h = height * abs(math.cos(theta)) + width * abs(math.sin(theta))
    require(math.isclose(ratio, enclosing_w * enclosing_h / (width * height), rel_tol=1e-15),
            "Equivalent enclosure formulas disagree")
    return {"schema": "rotation-source-review-r125-v1", "status": "metadata_source_and_scalar_math_verified",
        "input_sha256": INPUTS, "script_sha256": sha(Path(__file__).read_bytes()), "cohort_identity": census,
        "historical_examples": examples, "prepared_rotation_degrees": protocol["recipe"]["degrees"],
        "native_angle_call": native_angle_fact(native_path),
        "illustrative_rectangle_math": {"width": width, "height": height, "angle_degrees": 5.0,
            "formula": "rho = 1 + (w/h + h/w) * abs(sin(theta) * cos(theta))",
            "unclipped_axis_aligned_enclosure_area_ratio": ratio, "second_formula_agrees": True,
            "scope": "Illustrative rectangle geometry only; scale cancels. Not measured physical-material occupancy, label error or a learned detector effect."},
        "execution": {"native_augmentation_calls": 0, "image_operations": 0, "model_calls": 0,
                      "optimizer_updates": 0, "new_recognition_evaluations": 0},
        "limits": ["The unchanged examples retain their source-label identities; R80 transformation draws are not replayed as current training history.",
                   "The old new_000114 cap example's label file changed. Do not treat it or R80 whole-cohort aggregates as measurements of the current corrected cohort.",
                   "Retaining one angle RNG call does not prove equal non-angle transformations or full training continuity.",
                   "This review does not select zero rotation, establish required camera-roll coverage, or demonstrate improved misses/extras."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--native-augment", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(build(args.repo, args.native_augment), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if args.check:
        require(args.output.read_bytes() == data, "Recorded review differs from deterministic regeneration")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(data)
    print(json.dumps({"status": "verified" if args.check else "written", "native_augmentation_calls": 0,
                      "model_calls": 0, "output": str(args.output)}))


if __name__ == "__main__":
    main()
