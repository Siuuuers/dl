#!/usr/bin/env python3
"""Join confirmed source-video membership to frozen images, labels and outcomes."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_VIDEO = "user-confirmed-new-source-video-1"
INPUTS = {
    "membership": ("docs/thesis/evidence/recording-validation-r117/recording-membership-template-r117.json", "4395093a897614e3112b4deb3277d07270a3e7b291797c4f3bc4f8ad252fe2db"),
    "train": ("docs/thesis/evidence/thin-training-r120/input/input-validation.json", "cfabdaaf95250d5cb637e39ebaa1ff0dc061cc04ad6aaa1fc6db4689b11f4f36"),
    "development": ("data/reviews/fronts-2026-12-03-r116/manifest.json", "db723424819dbf91f7cd19bc3d3eaefbc391e05f2defe1e1734b63328515126d"),
    "measurements": ("docs/thesis/evidence/annotation-assignment-r116/reference/replay/amended-measurements.json", "0a840dd071b7eea4cabc7b3ca02f13d42a08f026869e48dd322b43ce074f6541"),
    "misses": ("docs/thesis/evidence/annotation-assignment-r116/reference/replay/unchanged-missed-stages.json", "72a7d3d5043a680d8fb10c19f27f0619af2c8d8151ae46e9fd1cb8310e1fcd8a"),
    "extras": ("docs/thesis/evidence/training-label-return-r114/actual-extras.json", "293139edd74d56ead2f1b46f7ea84829e95fe898f6d2b66dee02bf6a3a69bf1b"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError("Source hash differs: " + str(path))
    return data


def count_labels(data):
    counts = [0, 0, 0]
    for line in data.decode("utf-8").splitlines():
        if not line.strip():
            continue
        values = [float(x) for x in line.split()]
        if len(values) != 11 or any(values[i] not in (0, 2) for i in (7, 10)):
            raise ValueError("Unexpected frozen two-corner label schema")
        counts[sum(values[i] > 0 for i in (7, 10))] += 1
    return counts


def total(rows):
    groups = [sum(row["known_corner_counts"][i] for row in rows) for i in range(3)]
    return {"images": len(rows), "fronts": sum(groups), "known_corner_counts": groups,
            "known_corners": groups[1] + 2 * groups[2],
            "empty_images": sum(row["fronts"] == 0 for row in rows)}


def build(root, train_root, original_root):
    inputs = {name: json.loads(checked(root / path, sha)) for name, (path, sha) in INPUTS.items()}
    old = inputs["membership"]
    train = {row["id"]: row for row in inputs["train"]["source_images_and_labels"]}
    development = inputs["development"]["files"]
    confirmation = {
        "date": "2026-12-04", "timezone": "Asia/Hong_Kong", "source": "Direct user reply in the project conversation.",
        "recording_answer": "new_* is the same video, tho sometime it is being trimmed some fragment, and jump to other timeing, so it look inconsistent, but still in sequence!",
        "operating_preference_answer": "current is great! The best would be both reduce! Tho we can still check the trade off too!",
        "interpretation": "All new_* photographs share one source video and preserve exported order; removed intervals and timing jumps exist. Original frame numbers, durations and exact cut locations are not supplied.",
        "operating_preference": "Retain the current setting; seek reductions in both misses and total extras, while retaining tradeoffs for review. No numerical exchange rate or automatic model promotion is introduced.",
    }
    rows = []
    for before in old["records"]:
        row = copy.deepcopy(before)
        identity = row["image_id"]
        if row["current_split"] == "train":
            source = train[identity]
            if source["image_sha256"] != row["encoded_sha256"]:
                raise ValueError("TRAIN image identity mismatch: " + identity)
            checked(train_root / source["image"], source["image_sha256"])
            labels = checked(train_root / source["label"], source["label_sha256"])
            known = count_labels(labels)
            if known != source["source_known_counts"]:
                raise ValueError("TRAIN label census mismatch: " + identity)
            row["current_label_sha256"] = source["label_sha256"]
        else:
            source = development[identity]
            if source["image_sha256"] != row["encoded_sha256"]:
                raise ValueError("Development image identity mismatch: " + identity)
            checked(original_root / row["source_path"], source["image_sha256"])
            labels = checked(root / "data/reviews/fronts-2026-12-03-r116" / source["path"], source["sha256"])
            known = count_labels(labels)
            if sum(known) != source["rows"]:
                raise ValueError("Development row count mismatch: " + identity)
            row["current_label_sha256"] = source["sha256"]
        row.update(known_corner_counts=known, fronts=sum(known), timestamp_seconds=None,
                   contiguous_segment_id=None, export_sequence_index=None)
        if identity.startswith("new_"):
            row["recording_id"] = SOURCE_VIDEO
            row["identity_evidence"] = "user-confirmation.json:recording_answer"
            row["export_sequence_index"] = int(identity.split("_")[1])
        if row["frame_index"] is not None or row["capture_session_id"] is not None:
            raise ValueError("Unexpected original timing/session claim")
        rows.append(row)
    if len(rows) != 162 or len({row["image_id"] for row in rows}) != 162:
        raise ValueError("Membership census changed")
    census = {}
    for split in ("train", "development"):
        selected = [row for row in rows if row["current_split"] == split]
        census[split] = {"all": total(selected)}
        for namespace in ("new", "old", "frame"):
            subgroup = [row for row in selected if row["image_id"].startswith(namespace + "_")]
            if subgroup:
                census[split][namespace] = total(subgroup)
    if census["train"]["all"]["fronts"] != 3998 or census["development"]["all"]["fronts"] != 666:
        raise ValueError("Current reference census changed")
    outcome_rows = []
    for identity in sorted(development):
        record = {"image_id": identity, "recording_id": SOURCE_VIDEO, "fronts": development[identity]["rows"]}
        for role in ("reference", "candidate"):
            missing = [row for row in inputs["misses"]["row_verification"][role]
                       if row["reference_id"].split("/")[0] == identity]
            extra = [row for row in inputs["extras"][role] if row["image"] == identity]
            record[role] = {"misses": len(missing), "duplicate_extras": sum(row["category"] == "duplicate" for row in extra),
                            "other_extras": sum(row["category"] == "other" for row in extra), "total_extras": len(extra),
                            "missed_reference_ids": [row["reference_id"] for row in missing]}
        outcome_rows.append(record)
    for role in ("reference", "candidate"):
        actual = inputs["measurements"]["references"]["r116"][role]["one2one"]["detection"]
        for name, key in (("misses", "fn"), ("duplicate_extras", "duplicate_fp"), ("other_extras", "other_fp"), ("total_extras", "fp")):
            if sum(row[role][name] for row in outcome_rows) != actual[key]:
                raise ValueError("Current outcome census mismatch: " + role + "/" + name)
    remaining = [row for row in rows if row["current_split"] == "train" and row["recording_id"] is None]
    membership = {
        "schema": "recording-membership-r121-v1",
        "status": "partial_recording_mapping_user_confirmed_new_video_with_unknown_cut_locations",
        "parent": {"path": INPUTS["membership"][0], "sha256": INPUTS["membership"][1]},
        "date": "2026-12-04", "timezone": "Asia/Hong_Kong",
        "source_video": {"recording_id": SOURCE_VIDEO, "id_is_bookkeeping_alias": True, "original_filename": None,
                         "export_order_preserved": True, "trimmed_intervals_present": True,
                         "cut_locations_known": False, "elapsed_times_known": False},
        "field_contract": {**old["field_contract"],
            "namespace_warning": "new_* shares one user-confirmed source video. old_* and frame_* remain filename namespaces with unresolved recording identities.",
            "export_sequence_index": "Numeric filename suffix giving retained export order; not an original frame number, elapsed time, or continuity certificate.",
            "contiguous_segment_id": "Null until a retained continuous segment is supported by acquisition evidence; no segment grouping is inferred here."},
        "source_namespaces": old["source_namespaces"], "records": rows,
    }
    report = {
        "schema": "recording-coverage-r121-v1", "status": "passed",
        "input_hashes": {path: sha for path, sha in INPUTS.values()},
        "script_sha256": digest(Path(__file__).read_bytes()), "census": census,
        "confirmed_recordings": 1, "known_recording_membership_images": 126, "unknown_recording_membership_images": 36,
        "confirmed_shared_video_train_images": census["train"]["new"]["images"],
        "confirmed_shared_video_development_images": census["development"]["new"]["images"],
        "hypothetical_exclusion_of_new_video": {**total(remaining), "remaining_images_have_unverified_recording_identity": True,
            "is_an_executed_split": False, "is_a_verified_independent_training_set": False},
        "per_image_current_outcomes": outcome_rows,
        "verification": {"image_hashes_checked": 162, "label_hashes_checked": 162,
                         "original_image_and_split_identities_preserved": True,
                         "all_development_outputs_belong_to_confirmed_shared_video": True,
                         "split_mutations": 0, "model_calls": 0, "new_recognition_evaluations": 0},
        "interpretation": [
            "All twenty development photographs are from the one video also supplying 106 TRAIN photographs.",
            "The other 36 TRAIN photographs have unknown recording identities, not independent group identities.",
            "Removing the shared video would change the training population and still requires provenance and initialization decisions.",
            "Ordinal adjacency supplies neither elapsed time nor continuous motion across trimmed intervals.",
            "Counts are source accounting of existing outcomes, not a new detector result or a causal data-scarcity experiment.",
        ],
    }
    return {"user-confirmation.json": confirmation, "recording-membership.json": membership, "coverage-audit.json": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.root.resolve(), args.train_root.resolve(), args.original_root.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in result.items():
        (args.output / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": "passed", "census": result["coverage-audit.json"]["census"], "model_calls": 0}))


if __name__ == "__main__":
    main()
