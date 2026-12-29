#!/usr/bin/env python3
"""Authenticate TRAIN sources and assign prospective whole-photo R144 roles.

This utility reads only the pinned TRAIN manifest, its image/label files and the
previous helper split. It does not load predictions, DEV data or model weights.
Paths in the returned records are relative to the source manifest's directory;
no input bytes or accepted global TRAIN memberships are changed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

from PIL import Image


SCHEMA = "r144-detector-holdout-data-v1"
SOURCE_MANIFEST_SHA256 = "a9a7785b193381e0a1809bdb6d66b7ace7d810a96a993fd7b7ecab3a8ce90cd3"
PREVIOUS_SPLIT_SHA256 = "0dc5f5d2b59e2ede5ee9bc8fc1084efaa0285b1e1d6d2e7b6fd1e2d563837f80"
RANK_PREFIX = "r144-detector-holdout-v1\0"
STRATUM_TOTALS = {"empty_new": 13, "nonempty_new": 93, "old": 31, "frame": 6}
HELDOUT_QUOTAS = {"empty_new": 3, "nonempty_new": 20, "old": 6, "frame": 1}
BOUND_TOLERANCE = 1e-7  # Normalized TXT rounding; coordinates are never clipped.
RGB_HASH_PREFIX = b"r144-decoded-rgb-v1\0"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    """Ordinary artifact-integrity digest, also used for fixed role ranking."""
    return hashlib.sha256(data).hexdigest()


def authenticated_json(path, expected_sha256):
    raw = Path(path).read_bytes()
    need(sha256(raw) == expected_sha256, "Checksum mismatch: " + Path(path).name)
    return json.loads(raw)


def rank_digest(photo_id):
    return sha256((RANK_PREFIX + photo_id).encode("utf-8"))


def label_statistics(raw, photo_id="label"):
    """Validate the existing 0/cx/cy/w/h/left/right pose rows, without repair."""
    groups = {"0": 0, "1": 0, "2": 0}
    maximum_overflow = 0.0
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        context = f"{photo_id} row {line_number}"
        try:
            values = [float(token) for token in line.split()]
        except ValueError as error:
            raise ValueError(context + ": nonnumeric label") from error
        need(len(values) == 11 and all(math.isfinite(v) for v in values),
             context + ": expected eleven finite values")
        class_id, cx, cy, width, height = values[:5]
        need(class_id == 0, context + ": unsupported class")
        need(0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1,
             context + ": invalid normalized box")
        xmin, ymin = cx - width / 2, cy - height / 2
        xmax, ymax = cx + width / 2, cy + height / 2
        overflow = max(0.0, -xmin, -ymin, xmax - 1, ymax - 1)
        maximum_overflow = max(maximum_overflow, overflow)
        need(overflow <= BOUND_TOLERANCE, context + ": box outside image")
        known = 0
        for offset in (5, 8):
            x, y, visible = values[offset:offset + 3]
            need(visible in (0, 2), context + ": unsupported corner flag")
            if visible == 0:
                need(x == 0 and y == 0, context + ": noncanonical unknown corner")
            else:
                known += 1
                need(0 <= x <= 1 and 0 <= y <= 1, context + ": corner outside image")
                need(xmin - BOUND_TOLERANCE <= x <= xmax + BOUND_TOLERANCE
                     and ymin - BOUND_TOLERANCE <= y <= ymax + BOUND_TOLERANCE,
                     context + ": known corner outside box")
        groups[str(known)] += 1
    fronts = sum(groups.values())
    return {"front_count": fronts, "empty": fronts == 0, "corner_counts": groups,
            "known_corners": groups["1"] + 2 * groups["2"],
            "maximum_box_rounding_overflow": maximum_overflow}


def source_file(base, directory, name, photo_id, suffixes):
    need(isinstance(name, str) and Path(name).name == name,
         "Source filename must be a basename: " + photo_id)
    need(Path(name).stem == photo_id and Path(name).suffix.lower() in suffixes,
         "Source filename does not match photo: " + photo_id)
    parent = (Path(base) / directory).resolve()
    path = (parent / name).resolve()
    need(path.parent == parent, "Source path escapes its directory: " + photo_id)
    return path


def audit_photo(base, entry):
    """Return portable hashes/label counts for one authenticated manifest row."""
    photo_id = entry["id"]
    need(isinstance(photo_id, str) and photo_id and entry["split"] == "train",
         "Only named TRAIN photographs are permitted")
    image_path = source_file(base, "images", entry["image_file"], photo_id,
                             {".jpg", ".jpeg", ".png"})
    label_path = source_file(base, "labels", entry["label_file"], photo_id, {".txt"})
    encoded, label = image_path.read_bytes(), label_path.read_bytes()
    need(sha256(encoded) == entry["image_sha256"], "Image checksum mismatch: " + photo_id)
    need(len(encoded) == entry["image_bytes"], "Image byte count mismatch: " + photo_id)
    need(sha256(label) == entry["label_sha256"], "Label checksum mismatch: " + photo_id)
    with Image.open(BytesIO(encoded)) as image:
        need(getattr(image, "n_frames", 1) == 1, "Animated image is not a photograph: " + photo_id)
        width, height = image.size
        mode = image.mode
        rgb = image.convert("RGB").tobytes()
    rgb_digest = sha256(RGB_HASH_PREFIX + width.to_bytes(4, "big")
                        + height.to_bytes(4, "big") + rgb)
    return {"id": photo_id, "global_split": "train",
            "image_file": entry["image_file"], "label_file": entry["label_file"],
            "image_relative_path": "images/" + entry["image_file"],
            "label_relative_path": "labels/" + entry["label_file"],
            "image_sha256": entry["image_sha256"], "label_sha256": entry["label_sha256"],
            "decoded_rgb_sha256": rgb_digest, "image_bytes": len(encoded),
            "label_bytes": len(label), "width": width, "height": height,
            "encoded_image_mode": mode, "source_kind": entry["source_kind"],
            "source": deepcopy(entry["source"]), **label_statistics(label, photo_id)}


def photo_stratum(record):
    prefix = record["id"].split("_", 1)[0]
    if prefix == "new":
        return "empty_new" if record["empty"] else "nonempty_new"
    need(prefix in ("old", "frame") and not record["empty"],
         "Unexpected source/empty stratum: " + record["id"])
    return prefix


def assign_roles(records):
    """Copy records and assign fixed quotas by source/label-only digest rank."""
    ids = [r["id"] for r in records]
    need(len(ids) == len(set(ids)), "Duplicate image IDs in TRAIN")
    groups = defaultdict(list)
    for original in records:
        record = deepcopy(original)
        record["stratum"] = photo_stratum(record)
        record["rank_sha256"] = rank_digest(record["id"])
        groups[record["stratum"]].append(record)
    need({k: len(v) for k, v in groups.items()} == STRATUM_TOTALS,
         "TRAIN source/empty composition differs from the fixed R144 contract")
    result = []
    for stratum in STRATUM_TOTALS:
        ranked = sorted(groups[stratum], key=lambda r: (r["rank_sha256"], r["id"]))
        for index, record in enumerate(ranked):
            record["rank_within_stratum"] = index + 1
            record["role"] = "heldout" if index < HELDOUT_QUOTAS[stratum] else "detector_fit"
            result.append(record)
    return sorted(result, key=lambda r: r["id"])


def duplicate_audit(records):
    result = {}
    for name, key in (("image_ids", "id"), ("encoded_images", "image_sha256"),
                      ("decoded_rgb", "decoded_rgb_sha256")):
        groups = defaultdict(list)
        for record in records:
            groups[record[key]].append(record)
        duplicates = []
        for value, group in sorted(groups.items()):
            if len(group) > 1:
                roles = sorted({r["role"] for r in group if "role" in r})
                duplicates.append({"value": value, "ids": sorted(r["id"] for r in group),
                                   "roles": roles, "cross_role": len(roles) > 1})
        result[name] = duplicates
    return result


def summarize(records):
    corners = {key: sum(r["corner_counts"][key] for r in records) for key in ("0", "1", "2")}
    return {"photographs": len(records), "empty_photographs": sum(r["empty"] for r in records),
            "nonempty_photographs": sum(not r["empty"] for r in records),
            "fronts": sum(r["front_count"] for r in records),
            "known_corners": sum(r["known_corners"] for r in records),
            "fronts_by_known_corners": corners,
            "strata": dict(sorted(Counter(r["stratum"] for r in records).items())),
            "source_kinds": dict(sorted(Counter(r["source_kind"] for r in records).items()))}


def compare_previous_split(records, previous):
    previous_roles = {}
    for old_role in ("fit", "calibration"):
        for photo_id in previous[old_role]:
            need(photo_id not in previous_roles, "Repeated photo in previous helper split")
            previous_roles[photo_id] = old_role
    need(set(previous_roles) == {r["id"] for r in records},
         "Previous helper split does not cover this TRAIN union")
    transitions = {old: {new: [] for new in ("detector_fit", "heldout")}
                   for old in ("fit", "calibration")}
    for record in records:
        transitions[previous_roles[record["id"]]][record["role"]].append(record["id"])
    return {"previous_roles_described_helper_exposure_only": True,
            "previous_calibration_was_in_detector_TRAIN": previous["calibration_was_in_detector_TRAIN"],
            "previous_role_counts": {role: summarize([r for r in records if previous_roles[r["id"]] == role])
                                     for role in ("fit", "calibration")},
            "transition_ids": transitions,
            "transition_counts": {old: {new: len(ids) for new, ids in rows.items()}
                                  for old, rows in transitions.items()},
            "previous_calibration_empty_ids": [r["id"] for r in records
                if previous_roles[r["id"]] == "calibration" and r["empty"]],
            "new_heldout_empty_ids": [r["id"] for r in records if r["role"] == "heldout" and r["empty"]]}


def audit_and_split(manifest_path, previous_split_path):
    """Return the fixed, authenticated R144 data audit without writing files."""
    manifest_path = Path(manifest_path).resolve()
    manifest = authenticated_json(manifest_path, SOURCE_MANIFEST_SHA256)
    previous = authenticated_json(previous_split_path, PREVIOUS_SPLIT_SHA256)
    need(manifest["schema"] == "r142-source-inputs-v1" and manifest["image_count"] == 143
         and len(manifest["images"]) == 143, "Unexpected TRAIN manifest schema/inventory")
    ids = [entry["id"] for entry in manifest["images"]]
    need(len(ids) == len(set(ids)), "Duplicate image IDs in TRAIN manifest")
    records = assign_roles([audit_photo(manifest_path.parent, entry) for entry in manifest["images"]])
    need(all((r["width"], r["height"]) == (1280, 720) for r in records),
         "Authenticated original image geometry differs")
    duplicates = duplicate_audit(records)
    need(not any(duplicates.values()), "Duplicate photographs require a grouping decision: "
         + json.dumps(duplicates, sort_keys=True))
    role_counts = {role: summarize([r for r in records if r["role"] == role])
                   for role in ("detector_fit", "heldout")}
    need(role_counts["detector_fit"]["photographs"] == 113
         and role_counts["heldout"]["photographs"] == 30
         and role_counts["detector_fit"]["empty_photographs"] == 10
         and role_counts["heldout"]["empty_photographs"] == 3, "Role counts differ")
    split = {"schema": "r144-detector-holdout-split-v1", "unit": "whole photograph",
             "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
             "previous_split_sha256": PREVIOUS_SPLIT_SHA256,
             "ranking": {"algorithm": "SHA256", "utf8_prefix": RANK_PREFIX,
                         "order": "ascending digest, then ascending photo ID"},
             "heldout_quotas": HELDOUT_QUOTAS.copy(), "role_counts": role_counts,
             **{role: [r["id"] for r in records if r["role"] == role]
                for role in ("detector_fit", "heldout")}}
    return {"schema": SCHEMA, "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
            "previous_split_sha256": PREVIOUS_SPLIT_SHA256, "split": split,
            "records": records, "role_counts": role_counts, "all_counts": summarize(records),
            "duplicate_audit": duplicates,
            "decoded_rgb_hash_format": "r144-decoded-rgb-v1 NUL; width/height uint32 big-endian; RGB bytes",
            "label_bounds_tolerance_normalized": BOUND_TOLERANCE,
            "maximum_box_rounding_overflow": max(r["maximum_box_rounding_overflow"] for r in records),
            "previous_split_comparison": compare_previous_split(records, previous),
            "recording_independence_established": False,
            "clean_detector_training_established": False,
            "scope": {"source_images_read": 143, "source_labels_read": 143,
                      "predictions_read": 0, "DEV_data_read": 0, "weights_loaded": 0,
                      "detector_forwards": 0, "optimizer_updates": 0,
                      "source_bytes_modified": False, "global_TRAIN_membership_modified": False}}


def write_audit(result, output_dir):
    """Write portable split, photo records and complete audit; preserve conflicts."""
    output = Path(output_dir)
    values = {"split.json": result["split"],
              "records.json": {"schema": "r144-detector-holdout-records-v1",
                               "source_manifest_sha256": result["source_manifest_sha256"],
                               "records": result["records"]},
              "audit.json": result}
    encoded = {name: (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
               for name, value in values.items()}
    for name, raw in encoded.items():
        path = output / name
        need(not path.exists() or path.read_bytes() == raw, "Existing output differs and is preserved: " + name)
    output.mkdir(parents=True, exist_ok=True)
    for name, raw in encoded.items():
        path = output / name
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(raw)
    return {name: sha256(raw) for name, raw in encoded.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--previous-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.manifest.resolve().parent, args.output.resolve()
    need(source != output and source not in output.parents,
         "Keep audit outputs outside the authenticated source directory")
    result = audit_and_split(args.manifest, args.previous_split)
    hashes = write_audit(result, output)
    print(json.dumps({"output_sha256": hashes, "role_counts": result["role_counts"],
                      "previous_split_transition_counts": result["previous_split_comparison"]["transition_counts"],
                      "scope": result["scope"]}, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
