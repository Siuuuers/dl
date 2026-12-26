#!/usr/bin/env python3
"""Join frozen cassette evidence and replay R133 matching without model execution.

All source locations are CLI inputs. Results describe the existing R127/R133
development outputs, not a newly measured recognition policy. Python stdlib and
the repository's existing label parser and deterministic scorer are sufficient.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys


FILES = {
    "case_index": "docs/thesis/evidence/rotation-return-r128/case-index.json",
    "helper_details": "docs/thesis/evidence/proposal-verifier-r133/dev/details.json.gz",
    "helper_results": "docs/thesis/evidence/proposal-verifier-r133/dev/results.json",
    "input_manifest": "docs/thesis/evidence/proposal-verifier-r133/input-manifest.json",
    "train_geometry": "docs/thesis/evidence/local-size-r129/train-instances.json.gz",
    "lower_details": "docs/thesis/evidence/local-size-r129/dev-details.json.gz",
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def audit(args):
    repo = args.repo_root.resolve()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo / "scripts"))
    from evaluate_pose import parse_pose_labels
    from pose_scoring import _box_iou, aggregate_scores, score_image

    data = {name: read(repo / relative) for name, relative in FILES.items()}
    sources = {name: {"path": relative, "sha256": digest(repo / relative)}
               for name, relative in FILES.items()}
    for filename in ("evaluate_pose.py", "pose_scoring.py", "pose_checkpoint.py"):
        relative = "scripts/" + filename
        sources[filename] = {"path": relative, "sha256": digest(repo / relative)}
    sources["audit_script"] = {"filename": Path(__file__).name,
                               "sha256": digest(Path(__file__))}

    reference_root = args.reference_root.resolve()
    manifest_path = reference_root / "manifest.json"
    need(digest(manifest_path) == data["input_manifest"]["r116_manifest_sha256"],
         "R116 reference manifest differs from the recorded R133 input")
    manifest = read(manifest_path)
    sources["reference_manifest"] = {
        "path": "references/r116/manifest.json", "sha256": digest(manifest_path)}
    gold, label_sources = {}, {}
    for image, info in sorted(manifest["files"].items()):
        path = (reference_root / info["path"]).resolve()
        need(path.is_relative_to(reference_root), "Reference path escapes input root")
        need(digest(path) == info["sha256"], "Changed reference label: " + image)
        gold[image] = parse_pose_labels(path.read_text(), 1280, 720, image)
        label_sources[image] = {"path": "references/r116/" + info["path"],
                                "sha256": digest(path)}
    need(len(gold) == 20 and sum(map(len, gold.values())) == 666,
         "Expected the frozen twenty-image, 666-front reference")

    current = data["helper_details"]["rejection"]
    need(set(current["images"]) == set(gold), "Current output image inventory differs")
    replay = {}
    for image, target in gold.items():
        saved = current["images"][image]
        need(len(saved["predictions"]) == len(saved["final_anchor_ids"]),
             "Output and anchor counts differ")
        replay[image] = score_image(target, saved["predictions"], 1280, 720, 0.50, 0.50)
        need(replay[image] == current["evaluation"]["per_image"][image],
             "Original R133 per-image matching replay differs: " + image)
    aggregate = aggregate_scores(list(replay.values()))
    aggregate.pop("endpoint_errors_px")
    need(aggregate == current["measurement"]["detection"],
         "Aggregate R133 recognition replay differs")
    need(current["measurement"] == data["helper_results"]["measurements"]["rejection"],
         "Published R133 aggregate and detail records disagree")

    cases = {case["reference_id"]: case for case in current["evaluation"]["cases"]}
    need(len(cases) == 666, "Reference-case IDs are missing or repeated")
    detected = {identity for identity, case in cases.items() if case["detected"]}
    lower_cases = data["lower_details"]["lower"]["evaluation"]["cases"]
    recovered = {c["reference_id"] for c in lower_cases if c["detected"]} - detected
    indexed_misses = {c["reference_id"]: c for c in data["case_index"]["cases"]
                      if c["kind"] == "miss"}
    need(set(indexed_misses) == set(cases) - detected, "Miss identities differ")
    groups = {str(n): {"references": 0, "detected": 0, "missed": 0} for n in (0, 1, 2)}
    for image, targets in gold.items():
        for index, target in enumerate(targets):
            identity = f"{image}/R{index + 1:03}"
            count = sum(p[2] == 2 for p in target["keypoints"])
            group = groups[str(count)]
            group["references"] += 1
            group["detected"] += int(identity in detected)
            group["missed"] += int(identity not in detected)
    need(groups == {"0": {"references": 23, "detected": 19, "missed": 4},
                    "1": {"references": 60, "detected": 57, "missed": 3},
                    "2": {"references": 583, "detected": 583, "missed": 0}},
         "Frozen corner-availability strata differ")

    misses = []
    for identity, case in sorted(indexed_misses.items()):
        image = case["image"]
        target = gold[image][case["reference_index"]]
        need(target == case["reference"], "Miss reference geometry differs: " + identity)
        metrics = case["metrics"]
        box = target["bbox_xyxy"]
        known = sum(p[2] == 2 for p in target["keypoints"])
        width, height = box[2] - box[0], box[3] - box[1]
        need(known == metrics["known_corners"] and known < 2,
             "Miss corner availability differs")
        proposal = case["dense_proposal"]
        need(abs(_box_iou(box, proposal["prediction"]["bbox_xyxy"]) -
                 proposal["bbox_iou"]) < 1e-12, "Stored diagnostic proposal IoU differs")
        need(metrics["eligible_dense_count"] > 0 and metrics["stage"] == "score"
             and metrics["best_eligible_score"] <= 0.25, "Recorded miss-stage facts differ")
        misses.append({"id": identity, "known_corners": known,
                       "width_px": width, "height_px": height,
                       "shorter_side_at_most_12px": min(width, height) <= 12,
                       "best_eligible_dense_score": metrics["best_eligible_score"],
                       "best_score_dense_anchor": proposal["anchor"],
                       "best_score_dense_iou": proposal["bbox_iou"],
                       "maximum_dense_iou": metrics["max_dense_iou"],
                       "eligible_dense_count": metrics["eligible_dense_count"],
                       "recovered_by_fixed_0p10_control": identity in recovered})

    extra_index = {(c["image"], c["highlight_candidate_anchor"]): c
                   for c in data["case_index"]["cases"]
                   if c["kind"] in ("other_extra", "duplicate_extra")}
    extras = []
    for extra in current["evaluation"]["unmatched"]:
        image, anchor = extra["image"], extra["anchor"]
        case = extra_index[(image, anchor)]
        values = [_box_iou(extra["prediction"]["bbox_xyxy"], ref["bbox_xyxy"])
                  for ref in gold[image]]
        maximum = max(values, default=0.0)
        need(abs(maximum - case["metrics"]["max_reference_iou"]) < 1e-12,
             "Maximum reference overlap differs")
        nearest = f"{image}/R{values.index(maximum) + 1:03}" if maximum > 0 else None
        need(nearest == case["reference_id"], "Maximum-overlap reference identity differs")
        eligible_detected = [f"{image}/R{i + 1:03}" for i, value in enumerate(values)
                             if value >= 0.5 and f"{image}/R{i + 1:03}" in detected]
        need(bool(eligible_detected) == (extra["category"] == "duplicate"),
             "Duplicate ownership differs")
        category = ("formal_duplicate" if eligible_detected else "no_reference_overlap"
                    if maximum == 0 else "positive_reference_overlap_below_matching_iou")
        extras.append({"id": f"{image}/A{anchor}", "category": category,
                       "maximum_reference_iou": maximum,
                       "maximum_overlap_reference_id": nearest,
                       "maximum_overlap_reference_detected": nearest in detected if nearest else None,
                       "matched_reference_owners": eligible_detected})
    extra_groups = dict(Counter(extra["category"] for extra in extras))
    need(extra_groups == {"formal_duplicate": 1, "no_reference_overlap": 5,
                         "positive_reference_overlap_below_matching_iou": 12},
         "Extra geometry-group totals differ")

    train = data["train_geometry"]["rows"]
    need(len(train) == len({row["id"] for row in train}) == 3998,
         "TRAIN geometry inventory differs")
    train_records = {r["id"]: r for r in data["input_manifest"]["records"]
                     if r["label_reference"] == "r127-candidate-train"}
    need(len(train_records) == 142, "TRAIN photograph inventory differs")
    for image, record in train_records.items():
        rows = [r for r in train if r["image"] == image]
        need(len(rows) == record["fronts"], "TRAIN per-image census differs")
        need({str(k): sum(r["known_corners"] == k for r in rows) for k in (0, 1, 2)}
             == record["known_corner_groups"], "TRAIN corner census differs")
    train_groups = {str(k): {
        "fronts": sum(r["known_corners"] == k for r in train),
        "photographs": len({r["image"] for r in train if r["known_corners"] == k}),
        "shorter_side_at_most_12px_fronts": sum(r["known_corners"] == k and
                                               min(r["width"], r["height"]) <= 12 for r in train),
        "shorter_side_at_most_12px_photographs": len({r["image"] for r in train
            if r["known_corners"] == k and min(r["width"], r["height"]) <= 12})
    } for k in (0, 1, 2)}

    return {
        "schema": "cassette-failure-cohort-r137-v1",
        "scope": "Descriptive join and exact replay of existing outputs. No new recognition policy.",
        "work": {"model_loads": 0, "model_forwards": 0, "optimizer_updates": 0,
                 "r133_per_image_matching_replays": 20, "reference_label_files_verified": 20},
        "sources": sources, "reference_labels": label_sources,
        "replayed_detection": aggregate, "dev_by_known_corner_count": groups,
        "misses": misses, "extras": extras, "extra_groups": extra_groups,
        "train_by_known_corner_count": train_groups,
        "train_photographs": len(train_records),
        "train_empty_photographs": sum(r["fronts"] == 0 for r in train_records.values()),
        "all_seven_misses_have_recorded_eligible_dense_geometry": True,
        "thin_descriptor": "Shorter side at most 12 original pixels, inherited from R120. Descriptive only.",
        "limits": [
            "Reused development photographs share a source video with TRAIN. These are not independent scenes.",
            "Dense maxima and eligible counts are joined from R128, not recomputed from all dense arrays here.",
            "The retained diagnostic proposal IoU and every extra's maximum over all references in its photograph are recomputed.",
            "The lower-floor recovery identities are joined from the completed R129 control without a new threshold sweep.",
            "TRAIN geometry is a source-bound census. It does not measure transformed training exposure or establish data shortage as cause.",
            "Corner availability is an annotation state, not an occlusion percentage.",
            "No reference overlap does not prove physical background. Maximum overlap does not establish material ownership.",
            "No labels, boxes, scores, corners, thresholds or model weights are changed.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True,
                        help="Authenticated R116 directory containing manifest.json and labels/")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args)
    raw = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    need(not args.output.exists() or args.output.read_bytes() == raw,
         "Existing differing result preserved. Select a fresh output path.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(raw)
    print(json.dumps({"replayed_detection": result["replayed_detection"],
                      "extra_groups": result["extra_groups"],
                      "dev_by_known_corner_count": result["dev_by_known_corner_count"]}, indent=2))


if __name__ == "__main__":
    main()
