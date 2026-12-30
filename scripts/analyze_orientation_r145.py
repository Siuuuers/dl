#!/usr/bin/env python3
"""Post-hoc source-label orientation description; no inference or policy fitting.

The dominant scene is selected from the already observed R144 useful-proposal
counts. This is explicitly not a preregistered causal test of orientation.
All F113/C30 source labels are read from the authenticated capsule, and angles
use original pixel coordinates for the two known lower-corner slots only.
Optional private output contains source identities and must be outside the
repository. Public output contains role-level distributions and the anonymous
dominant/nearest-fit comparison, never the complete per-photograph records.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
CAPSULE_SHA256 = "2eaa60c5cab5b1718381fc95e7fd59eaac08545c55fc73a9a0ddb3c6f3ef3693"
ROLES_SHA256 = "6a9d6589c33fbd5b1ef03655758f6e0f797b815a84deffe16d92c03c055a5385"
CENSUS_SHA256 = "23a9860eaa5dcadad1967a95a0fac8e59a570b5e0aef613b6b6fdc9414cc8a69"
PARSER_SHA256 = "3f80bd09efbe97327b705ffe6ad3e662111f3e2bc71b69b51a9d38d7baa90ce0"


def need(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def quantile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    return values[lower] + (index - lower) * (values[upper] - values[lower])


def describe(values: list[float]) -> dict:
    first, third = quantile(values, .25), quantile(values, .75)
    return {"count": len(values), "minimum_deg": min(values) if values else None,
            "q1_deg": first, "median_deg": quantile(values, .5),
            "q3_deg": third, "iqr_deg": third - first if values else None,
            "maximum_deg": max(values) if values else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--capsule", type=Path, required=True)
    parser.add_argument("--capsule-manifest", type=Path, required=True)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--aggregate-output", type=Path, required=True)
    parser.add_argument("--private-output", type=Path,
                        help="Optional full per-photo record, strictly outside the repository")
    args = parser.parse_args()
    need(not args.aggregate_output.exists(), "Existing aggregate output preserved; choose a fresh path")
    if args.private_output is not None:
        need(not args.private_output.resolve().is_relative_to(args.repo.resolve()),
             "Private source identities must remain outside the repository")
        need(not args.private_output.exists(), "Existing private output preserved; choose a fresh path")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.repo / "scripts"))
    parser_source = args.repo / "scripts/evaluate_pose.py"
    need(sha(parser_source.read_bytes()) == PARSER_SHA256, "Original pose-label parser differs")
    from evaluate_pose import parse_pose_labels

    capsule_bytes = args.capsule.read_bytes()
    capsule_manifest = json.loads(args.capsule_manifest.read_text())
    need(sha(capsule_bytes) == capsule_manifest["sha256"] == CAPSULE_SHA256,
         "Original source-label capsule differs")
    need(len(capsule_bytes) == capsule_manifest["bytes"], "Capsule length differs")
    need(sha(args.roles.read_bytes()) == ROLES_SHA256, "Original F113/C30 roles differ")
    need(sha(args.census.read_bytes()) == CENSUS_SHA256, "Original returned census differs")
    roles = json.loads(args.roles.read_text())
    census = json.loads(gzip.decompress(args.census.read_bytes()))
    need(census["input_sha256"]["role_manifest"] == ROLES_SHA256, "Census/roles binding differs")
    need(len(roles["split"]["detector_fit"]) == 113 and len(roles["split"]["heldout"]) == 30,
         "Source role sizes differ")
    need(not set(roles["split"]["detector_fit"]) & set(roles["split"]["heldout"]),
         "Source roles overlap")
    counts = Counter(r["image"] for r in census["proposals"] if r["usefulness_label"] == 1)
    need(bool(counts), "No observed positive-support photograph")
    dominant = min(counts, key=lambda identity: (-counts[identity], identity))
    records = roles["records"]
    need(len(records) == len({r["id"] for r in records}) == 143, "Source inventory differs")
    rows, angle_values, bad_dx = [], {"detector_fit": [], "heldout": []}, 0
    with zipfile.ZipFile(args.capsule) as archive:
        for record in sorted(records, key=lambda row: row["id"]):
            identity, role = record["id"], record["role"]
            need(identity in roles["split"][role], "Source role assignment differs")
            raw = archive.read(record["label_relative_path"])
            need(sha(raw) == record["label_sha256"]
                 == capsule_manifest["members"][record["label_relative_path"]]["sha256"],
                 "Source label checksum differs")
            gold = parse_pose_labels(raw.decode(), record["width"], record["height"], identity)
            known = Counter(sum(point[2] == 2 for point in item["keypoints"]) for item in gold)
            need(len(gold) == record["front_count"]
                 and all(known[n] == record["corner_counts"][str(n)] for n in (0, 1, 2)),
                 "Source front/corner inventory differs")
            angles = []
            local_bad_dx = 0
            for item in gold:
                left, right = item["keypoints"]
                if left[2] != 2 or right[2] != 2:
                    continue
                dx, dy = right[0] - left[0], right[1] - left[1]
                local_bad_dx += int(dx <= 0)
                need(dx != 0 or dy != 0, "Coincident known corner coordinates")
                angles.append(math.degrees(math.atan2(dy, dx)))
            bad_dx += local_bad_dx
            angle_values[role].extend(angles)
            rows.append({"id": identity, "role": role, "source_kind": record["source_kind"],
                         "source_family": identity.split("_")[0], "fronts": len(gold),
                         "unmeasurable_fronts": known[0] + known[1], "empty": not gold,
                         "nonpositive_dx": local_bad_dx, "orientation": describe(angles)})

    selected = next(row for row in rows if row["id"] == dominant)
    need(selected["orientation"]["median_deg"] is not None,
         "Dominant scene has no measurable lower-edge orientation")
    median = selected["orientation"]["median_deg"]
    fit = [r for r in rows if r["role"] == "detector_fit" and r["orientation"]["median_deg"] is not None]
    heldout = [r for r in rows if r["role"] == "heldout" and r["orientation"]["median_deg"] is not None]
    nearest = sorted(fit, key=lambda row: (abs(row["orientation"]["median_deg"] - median), row["id"]))[0]
    summaries = {}
    for role in ("detector_fit", "heldout"):
        subset = [r for r in rows if r["role"] == role]
        measurable = [r for r in subset if r["orientation"]["median_deg"] is not None]
        summaries[role] = {
            "photographs": len(subset), "empty_photographs": sum(r["empty"] for r in subset),
            "photographs_with_measurable_angles": len(measurable),
            "fronts": sum(r["fronts"] for r in subset),
            "unmeasurable_fronts": sum(r["unmeasurable_fronts"] for r in subset),
            "pooled_front_angle_description": describe(angle_values[role]),
            "photograph_median_description": describe([r["orientation"]["median_deg"] for r in measurable])}
    nearest_summary = {k: nearest[k] for k in ("fronts", "unmeasurable_fronts", "orientation")}
    nearest_summary["absolute_median_gap_deg"] = abs(nearest["orientation"]["median_deg"] - median)
    aggregate = {
        "schema": "r145-posthoc-source-orientation-v1",
        "timing": "POST HOC after positive-support concentration, score diagnostics and original-image review",
        "selection": "Dominant photograph by observed positive-proposal count; all source labels included in angle census",
        "angle_definition": "degrees(atan2(right_y-left_y,right_x-left_x)) in original image pixels; clockwise-positive image y",
        "quantile_method": "Linear interpolation at index (n-1)*p (Hyndman-Fan type 7); no circular unwrapping",
        "unit": "Visible projected lower-edge orientation, not camera roll or measured occlusion severity",
        "inputs_sha256": {"capsule": sha(capsule_bytes), "roles": sha(args.roles.read_bytes()),
                          "census": sha(args.census.read_bytes()), "script": sha(Path(__file__).read_bytes())},
        "label_parser_sha256": PARSER_SHA256,
        "work": {"source_labels_read": 143, "detector_fit_labels_read": 113, "heldout_labels_read": 30,
                 "development_labels_read": 0, "detector_forwards": 0, "helper_fits": 0,
                 "threshold_search": False, "training_setting_selected": False},
        "nonpositive_dx_count": bad_dx,
        "roles": summaries,
        "dominant_scene": {
            **{k: selected[k] for k in ("fronts", "unmeasurable_fronts", "orientation")},
            "signed_median_ascending_rank_within_measurable_C": 1 + sum(r["orientation"]["median_deg"] < median for r in heldout),
            "measurable_C_photographs": len(heldout),
            "signed_median_ascending_rank_among_all_measurable_source": 1 + sum(r["orientation"]["median_deg"] < median for r in fit + heldout),
            "measurable_source_photographs": len(fit + heldout),
            "F_photo_medians_strictly_above": sum(r["orientation"]["median_deg"] > median for r in fit),
            "F_photo_medians_equal": sum(r["orientation"]["median_deg"] == median for r in fit),
            "nearest_F_photo": nearest_summary},
        "limits": [
            "Observed labels and correlated source photographs do not establish independent-recording support.",
            "Only two-known-corner fronts have measured angles; unknown angles are omitted, never set to zero.",
            "This post-hoc descriptor cannot establish that orientation caused the observed confidence failure.",
            "Nearest annotated orientation is not equivalent visual appearance, pose, scale, lighting or training exposure.",
            "No augmentation amplitude, runtime deskew, per-scene rule or recognition-improvement claim follows from this analysis."]}
    private = {"dominant_source_id": dominant, "nearest_F_source_id": nearest["id"],
               "per_photo": rows, "dominant_role_record": next(r for r in records if r["id"] == dominant),
               "nearest_F_role_record": next(r for r in records if r["id"] == nearest["id"])}
    outputs = [(args.aggregate_output, aggregate)]
    if args.private_output is not None:
        outputs.append((args.private_output, private))
    for path, output in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            json.dump(output, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    print(json.dumps({"status": "completed", "dominant_scene": aggregate["dominant_scene"],
                      "role_summary": {k: {a: v[a] for a in (
                          "photographs", "photographs_with_measurable_angles", "fronts",
                          "unmeasurable_fronts", "pooled_front_angle_description", "photograph_median_description")}
                                       for k, v in summaries.items()},
                      "nonpositive_dx_count": bad_dx}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
