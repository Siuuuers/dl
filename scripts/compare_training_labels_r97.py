#!/usr/bin/env python3
"""Rescore unchanged PR158 label-pair predictions on R73; no model calls.

The original twelve measurement rows and every saved detailed output must first
replay exactly through the archived evaluator. Archive members and their Git
source identities are verified before any archived Python module is imported.
"""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
RETURN_COMMIT = "6bde3b7a759604d605965d468e6102bf99bf7946"
SOURCE_COMMIT = "acaf5d4b4043583fdd81f5ea848b3a6a68ada728"
RETURN_PATH = "results/l4/baomai-training-label-comparison-r61-l4-001/"
ARCHIVE_NAME = "baomai-training-label-comparison-r61-results.zip"
ARCHIVE_SHA = "33dbf73b0d8e145fb0aa74184b16a306d148f0b177787349b13465e7b77c3974"
RETURN_MANIFEST_SHA = "fdba6b57af71eac70484a08dfb7654dd3823261e2165cbd1c8b54a1f7fc59204"
R73_PATH = "data/reviews/fronts-2026-11-29-r73/manifest.json"
R73_SHA = "34eac516fb6a989f143eca55db7bce9521d64cffe83d5d5da045f801dadede4c"
ARMS = ("original_labels", "reviewed_labels")
VIEWS = ("original", "two_view")
MODELS = {
    "original_labels": "493f34d4af03e6f0e96b21b026da52437837e631bafe893a5df3cec0c92cd232",
    "reviewed_labels": "c749fcff2126467cbc770f75a71fd79da51ebd08308ba909a448c3dd8cb5b372",
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def git_bytes(repo, revision, path):
    return subprocess.check_output(["git", "show", revision + ":" + path], cwd=repo)


def git_tree(repo, revision):
    data = subprocess.check_output(["git", "ls-tree", "-rz", "--full-tree", revision], cwd=repo)
    return {record.split(b"\t", 1)[1].decode(): record.split(b"\t", 1)[0].split()[2].decode()
            for record in data.split(b"\0") if record}


def blob_id(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def independent_image(targets, predictions):
    """Independently match boxes, retaining nonpositive-area boxes as extras."""
    def overlap(a, b):
        if a[2] <= a[0] or a[3] <= a[1] or b[2] <= b[0] or b[3] <= b[1]:
            return 0.0
        area = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
        return area / union if union > 0 else 0.0

    available, matches = set(range(len(targets))), []
    for pi in sorted(range(len(predictions)), key=lambda i: (-predictions[i]["confidence"], i)):
        prediction = predictions[pi]
        ranked = sorted(((overlap(prediction["bbox_xyxy"], targets[gi]["bbox_xyxy"]), gi)
                         for gi in available if prediction["class_id"] == targets[gi]["class_id"]),
                        key=lambda item: (-item[0], item[1]))
        if ranked and ranked[0][0] >= .5:
            value, gi = ranked[0]
            available.remove(gi)
            matches.append({"gold_index": gi, "prediction_index": pi, "iou": value})
    by_gold = {m["gold_index"]: m["prediction_index"] for m in matches}
    extras = sorted(set(range(len(predictions))) - set(by_gold.values()))
    duplicates = [pi for pi in extras if any(
        predictions[pi]["class_id"] == targets[gi]["class_id"] and
        overlap(predictions[pi]["bbox_xyxy"], targets[gi]["bbox_xyxy"]) >= .5 for gi in by_gold)]
    cases = []
    for gi, target in enumerate(targets):
        pi = by_gold.get(gi)
        complete = all(k[2] == 2 for k in target["keypoints"])
        error = None
        if complete and pi is not None:
            points = predictions[pi]["keypoints"]
            if all(all(isinstance(x, (int, float)) and math.isfinite(x) for x in k) and
                   0 <= k[0] < 1280 and 0 <= k[1] < 720 and k[2] >= .5 for k in points):
                error = max(math.hypot(p[0] - g[0], p[1] - g[1]) for p, g in zip(points, target["keypoints"]))
        cases.append({"reference_index": gi, "prediction_index": pi, "complete_reference": complete,
                      "detected": pi is not None, "maximum_corner_error_px": error,
                      "within5": error is not None and error <= 5, "within10": error is not None and error <= 10})
    return {"matches": matches, "unmatched_gold_indices": sorted(available),
            "unmatched_prediction_indices": extras, "duplicate_prediction_indices": duplicates,
            "tp": len(matches), "fn": len(available), "fp": len(extras),
            "duplicate_fp": len(duplicates), "other_fp": len(extras) - len(duplicates)}, cases


def frozen_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    need(not path.exists() or path.read_bytes() == data, "Different existing output preserved: " + str(path))
    path.write_bytes(data)


def run(repo, archive_path, output):
    source_before = sha(Path(__file__).read_bytes())
    archive_data = archive_path.read_bytes() if archive_path else git_bytes(repo, RETURN_COMMIT, RETURN_PATH + ARCHIVE_NAME)
    manifest_data = git_bytes(repo, RETURN_COMMIT, RETURN_PATH + "return-manifest.json")
    manifest = json.loads(manifest_data)
    need(sha(archive_data) == ARCHIVE_SHA and sha(manifest_data) == RETURN_MANIFEST_SHA, "Return identity differs")
    need(manifest["status"] == "completed" and manifest["evidence_sha256"] == ARCHIVE_SHA and
         manifest["evidence_bytes"] == len(archive_data), "Return manifest binding differs")
    with ZipFile(io.BytesIO(archive_data)) as archive:
        names = archive.namelist()
        need(len(set(names)) == len(names) and archive.testzip() is None, "Archive membership or CRC differs")
        members = {name: archive.read(name) for name in names}
    inventory = json.loads(members["inventory.json"])
    need(set(members) == set(inventory) | {"inventory.json"}, "Uninventoried archive member")
    for name, entry in inventory.items():
        need(entry == {"bytes": len(members[name]), "sha256": sha(members[name])}, "Member differs: " + name)
    tree = git_tree(repo, SOURCE_COMMIT)
    source_names = [name for name in members if name.startswith("source/")]
    for name in source_names:
        need(blob_id(members[name]) == tree.get(name[7:]), "Archived source differs from Git: " + name)
    source, plan, original_summary = (json.loads(members[name]) for name in ("source.json", "plan.json", "summary.json"))
    need(source["commit"] == SOURCE_COMMIT, "Execution source commit differs")
    for closure in (source["files_sha256"], plan["source_files"]):
        for name, expected in closure.items():
            need(sha(members["source/" + name]) == expected, "Source/input binding differs: " + name)
    need(original_summary["model_sha256"] == MODELS and
         {arm: manifest["models"][arm]["model_sha256"] for arm in ARMS} == MODELS, "Recorded checkpoint identity differs")
    need(original_summary["plan_sha256"] == sha(members["plan.json"]) and
         original_summary["source_sha256"] == sha(members["source.json"]), "Summary source/plan differs")
    receipts = {arm: json.loads(members[f"training/{arm}/receipt.json"]) for arm in ARMS}
    a, b = (receipts[arm] for arm in ARMS)
    paired = ("runtime", "initial_state_sha256", "epoch_sample_order_sha256", "epochs", "batches", "images", "steps", "optimizer_batch_indices")
    need(all(a[k] == b[k] for k in paired), "Paired training receipt differs")
    need(all(r["status"] == "complete" and r["steps"] == 78 and r["batches"] == 1050 and
             r["images"] == 4110 and r["settings"]["seed"] == 46 for r in receipts.values()), "Training budget differs")
    saved = {key: json.loads(gzip.decompress(members[key + ".json.gz"]))
             for key in ("native-predictions", "predictions", "suppression", "associations", "per-image", "cases")}
    r73_data = (repo / R73_PATH).read_bytes()
    need(sha(r73_data) == R73_SHA, "R73 manifest identity differs")
    r73_manifest = json.loads(r73_data)
    r73_bindings = {}
    with tempfile.TemporaryDirectory(prefix="label-reference-r97-") as temporary:
        root = Path(temporary)
        for name in source_names:
            destination = root / name[7:]
            need(destination.resolve().is_relative_to(root), "Unsafe source path")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(members[name])
        sys.path.insert(0, str(root / "scripts"))
        import run_training_label_comparison_r61 as driver
        need(Path(driver.__file__).resolve().is_relative_to(root), "Wrong evaluator imported")
        need(driver.label_plan(root) == plan, "Frozen label plan does not rebuild exactly")
        records = json.loads(members["source/data/manifest.json"])["records"]
        references, provenance = driver.read_references(root, records)
        old, details = driver.score_native(references, saved["native-predictions"], "original_labels")
        need(old == original_summary["measurement"], "Original twelve-row measurement replay differs")
        need(all(details[key] == saved[key] for key in saved), "Original detailed replay differs")
        photos = {r["id"]: r for r in records if r["split"] == "val"}
        need(set(r73_manifest["files"]) == set(photos), "R73 photograph membership differs")
        r73 = {}
        for image, row in r73_manifest["files"].items():
            path = (repo / R73_PATH).parent / row["path"]
            data = path.read_bytes()
            need(sha(data) == row["sha256"] and len(data) == row["bytes"] and
                 row["image_sha256"] == photos[image]["image_sha256"], "R73 label/photo binding differs: " + image)
            r73[image] = driver.parse_pose_labels(data.decode(), 1280, 720, image)
            need(len(r73[image]) == row["rows"], "R73 row count differs")
            r73_bindings[image] = {"path": path.relative_to(repo).as_posix(), "sha256": sha(data),
                                  "image_sha256": row["image_sha256"]}
        groups = Counter(str(sum(p[2] == 2 for p in target["keypoints"])) for targets in r73.values() for target in targets)
        need(dict(groups) == {"0": 18, "1": 57, "2": 583} and sum(groups.values()) == 658, "R73 target counts differ")
        new, added = driver.score_native({"r73": r73}, saved["native-predictions"], "original_labels")
        need(all(added[k] == saved[k] for k in ("native-predictions", "predictions", "suppression", "associations")),
             "Reference affected prediction generation")
        references["r73"] = r73
        details["cases"].update(added["cases"])
        details["per-image"].update(added["per-image"])

    measurement = {**old, "references": {**old["references"], **new["references"]},
                   "paired_changes": {**old["paired_changes"], **new["paired_changes"]},
                   "protocol": {**old["protocol"], "primary_reference": "r73",
                                "sensitivity_references": ["r50", "supplied664", "frozen666"],
                                "saved_predictions_unchanged": True}}
    matrix, availability, paired_detection, checked_images = [], {}, {}, 0
    for reference, gold in references.items():
        availability[reference] = {}
        for arm in ARMS:
            availability[reference][arm] = {}
            for view in VIEWS:
                states = {(r["image"], r["reference_index"]): r for r in details["cases"][reference][arm][view]}
                strata = {str(n): {"total": 0, "detected": 0, "missed": 0} for n in range(3)}
                for image, targets in gold.items():
                    independent, cases = independent_image(targets, saved["predictions"][arm][view][image])
                    official = details["per-image"][reference][arm][view][image]
                    for key in ("tp", "fn", "fp", "duplicate_fp", "other_fp", "unmatched_gold_indices",
                                "unmatched_prediction_indices", "duplicate_prediction_indices"):
                        need(independent[key] == official[key], "Independent matching differs: " + str((reference, arm, view, image, key)))
                    need([(r["gold_index"], r["prediction_index"]) for r in independent["matches"]] ==
                         [(r["gold_index"], r["prediction_index"]) for r in official["matches"]], "Match identities differ")
                    need(all(abs(x["iou"] - y["iou"]) < 1e-12 for x, y in zip(independent["matches"], official["matches"])),
                         "Independent match overlaps differ")
                    for case in cases:
                        need({"image": image, **case} == states[image, case["reference_index"]], "Independent corner state differs")
                        n = str(sum(k[2] == 2 for k in targets[case["reference_index"]]["keypoints"]))
                        strata[n]["total"] += 1
                        strata[n]["detected" if case["detected"] else "missed"] += 1
                    checked_images += 1
                result = measurement["references"][reference][arm][view]
                matrix.append({"reference": reference, "arm": arm, "view": view,
                    **{k: result["detection"][k] for k in ("gold_count", "prediction_count", "tp", "fn", "fp", "duplicate_fp", "other_fp")},
                    **result["pairs"]})
                availability[reference][arm][view] = strata
        before, after = (details["cases"][reference][arm]["two_view"] for arm in ARMS)
        gains, losses = [], []
        for x, y in zip(before, after):
            need((x["image"], x["reference_index"]) == (y["image"], y["reference_index"]), "Paired target identities differ")
            if x["detected"] == y["detected"]:
                continue
            target = gold[x["image"]][x["reference_index"]]
            record = {"id": f"{x['image']}/R{x['reference_index'] + 1:03d}", "reference": reference,
                      "image": x["image"], "reference_index": x["reference_index"],
                      "known_corners": sum(k[2] == 2 for k in target["keypoints"]), "target": target,
                      "original_labels": x, "reviewed_labels": y}
            (gains if y["detected"] else losses).append(record)
        paired_detection[reference] = {"gained": len(gains), "lost": len(losses),
            "gained_ids": [r["id"] for r in gains], "lost_ids": [r["id"] for r in losses],
            "gains": gains, "losses": losses}
    need(checked_images == 320 and len(matrix) == 16, "Incomplete rescore")
    reference_changes = []
    for image, targets in references["r73"].items():
        old_targets = references["r50"][image]
        need(len(targets) >= len(old_targets), "Unexpected reference row removal")
        for gi, target in enumerate(targets):
            before = old_targets[gi] if gi < len(old_targets) else None
            if before != target:
                reference_changes.append({"id": f"{image}/R{gi + 1:03d}", "kind": "added" if before is None else "changed",
                                          "r50_target": before, "r73_target": target})
    need(Counter(r["kind"] for r in reference_changes) == {"added": 4, "changed": 1}, "Reference amendment scope differs")
    for arm in ARMS:
        need(measurement["references"]["r50"][arm]["two_view"]["pairs"] ==
             measurement["references"]["r73"][arm]["two_view"]["pairs"], "Complete-pair outcome changed unexpectedly")
    products = {"measurement.json": encoded(measurement), "paired-detection-cases.json": encoded(paired_detection),
                "reference-changes.json": encoded(reference_changes),
                "predictions.json.gz": members["predictions.json.gz"],
                "cases.json.gz": gzip.compress(encoded(details["cases"]), mtime=0),
                "per-image.json.gz": gzip.compress(encoded(details["per-image"]), mtime=0)}
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(matrix[0]))
    writer.writeheader()
    writer.writerows(matrix)
    products["metrics.csv"] = buffer.getvalue().encode()
    summary = {"schema": "controlled-label-reference-r97-v1", "status": "passed",
        "scope": "Fresh R73 matching of unchanged PR158 saved predictions, after exact old-reference replay; no model calls.",
        "return_commit": RETURN_COMMIT, "return_path": RETURN_PATH, "source_commit": SOURCE_COMMIT,
        "archive": {"name": ARCHIVE_NAME, "sha256": ARCHIVE_SHA, "bytes": len(archive_data), "verified_members": len(members)},
        "return_manifest_sha256": RETURN_MANIFEST_SHA,
        "verified_source_files_against_git_tree": len(source_names), "verified_execution_source_files": len(source["files_sha256"]),
        "verified_frozen_input_files": len(plan["source_files"]), "plan_sha256": sha(members["plan.json"]),
        "recorded_checkpoint_sha256": MODELS, "checkpoint_bytes_rehashed_in_this_rescore": False,
        "source_files_sha256": source["files_sha256"], "rescore_script_sha256": source_before,
        "reference_manifest": {"path": R73_PATH, "sha256": R73_SHA}, "reference_labels": r73_bindings,
        "original_reference_provenance": provenance, "original_protocol": old["protocol"],
        "original_12_rows_and_all_detailed_outputs_replayed_exactly": True,
        "predictions_suppression_and_associations_unchanged": True, "independently_verified_image_scores": checked_images,
        "native_inference_forwards": 0, "optimizer_updates": 0, "training_updates": 0,
        "paired_training": {"photographs_per_arm": 137, "training_fronts": {arm: plan["counts"][arm]["train"]["objects"] for arm in ARMS},
            "initial_state_sha256": a["initial_state_sha256"], "seed": 46, "epochs": 30, "batches": 1050,
            "image_presentations": 4110, "optimizer_updates": 78, "epoch_sample_order_hashes_equal": True,
            "individual_augmentation_draws_archived": False},
        "matrix": matrix, "availability_groups": availability,
        "paired_detection": {r: {k: v for k, v in changes.items() if k not in ("gains", "losses")} for r, changes in paired_detection.items()},
        "paired_corner_changes": measurement["paired_changes"],
        "files_sha256": {name: sha(data) for name, data in products.items()},
        "limits": ["All references describe the same twenty development photographs, not independent datasets.",
                   "This is the controlled 137-photograph training-label pair, not the 142-photograph native/QFL pair.",
                   "Training images and checkpoint bytes are not loaded or rehashed here; their recorded hashes and original audit remain the provenance.",
                   "Single-seed conditional fine-tuning does not establish physical annotation truth or unseen-session generalization."]}
    need(sha(Path(__file__).read_bytes()) == source_before, "Rescore source changed during execution")
    products["summary.json"] = encoded(summary)
    for name, data in products.items():
        frozen_write(output / name, data)
    print(json.dumps({"status": "passed", "old_rows_replayed": 12, "new_rows": 4,
                      "independent_image_scores": checked_images, "r73": [r for r in matrix if r["reference"] == "r73"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--archive", type=Path, help="Optional local copy of the hash-bound PR158 compact ZIP")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.repo.resolve(), args.archive, args.output.resolve())
