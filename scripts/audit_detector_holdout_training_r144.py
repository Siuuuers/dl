#!/usr/bin/env python3
"""Read-only independent R144 staging and training-receipt audit.

Authenticates the source-only role audit, binds every staged record and path to
it, and recomputes ordinary F-only exposure and native update counts. Does not
import training code, deserialize weights, decode images or run any model.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

AUDIT_SHA = "6a9d6589c33fbd5b1ef03655758f6e0f797b815a84deffe16d92c03c055a5385"
MANIFEST_SHA = "a9a7785b193381e0a1809bdb6d66b7ace7d810a96a993fd7b7ecab3a8ce90cd3"
GENERIC_SHA = "a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646"
NATIVE_STAGING_SHA = "501bfff9171b4a4fcce34fdc274b8a0388e82841034a2bdf2650cb0cf753da19"
ARCHITECTURE_SHA = "f913eff210db1571926fdb3c3fc6a401a8125023005d51ecddfb0bdf330e54af"
ROOT = Path(__file__).resolve().parents[1]


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path, expected=None):
    if expected is not None:
        need(sha(path) == expected, "Artifact hash differs: " + str(path))
    return json.loads(Path(path).read_bytes())


def update_indices(epochs):
    last, result = -1, []
    for index in range(epochs * 29):
        accumulate = max(1, round(1 + 15 * index / 87)) if index < 87 else 16
        if index - last >= accumulate:
            result.append(index)
            last = index
    return result


def audit(root, work, run_name=None):
    root, work = Path(root).resolve(), Path(work).resolve()
    role_audit = read(work / "inputs/audit.json", AUDIT_SHA)
    manifest = read(work / "inputs/train-manifest.json", MANIFEST_SHA)
    native = read(work / "inputs/native-staging.json", NATIVE_STAGING_SHA)
    plan = read(work / "staging.json")
    checks = []

    def check(ok, message):
        need(ok, message)
        checks.append(message)

    check(plan["schema"] == "detector-holdout-r144-staging-v1", "staging schema")
    check(plan["split"] == role_audit["split"] == read(work / "inputs/split.json"), "immutable role split")
    check(plan["role_counts"] == role_audit["role_counts"], "immutable role counts")
    expected_records = []
    for row in role_audit["records"]:
        base, middle = ("dataset", "train/") if row["role"] == "detector_fit" else ("heldout", "")
        expected_records.append({**row, "staged_image": f"{base}/images/{middle}" + row["image_file"],
                                 "staged_label": f"{base}/labels/{middle}" + row["label_file"]})
    check(plan["records"] == expected_records, "every plan record and staged path equals immutable role audit")
    original = {row["id"]: row for row in manifest["images"]}
    check(len(original) == len(plan["records"]) == 143, "authenticated original TRAIN count")
    for row in plan["records"]:
        source = original[row["id"]]
        check(all(source[key] == row[key] for key in ("image_file", "image_sha256", "label_file", "label_sha256", "source")),
              "original source binding: " + row["id"])
        for field, expected in (("staged_image", row["image_sha256"]), ("staged_label", row["label_sha256"])):
            path = work / row[field]
            check(path.is_file() and not path.is_symlink() and sha(path) == expected,
                  "staged bytes: " + row[field])
    dev = sorted([{"id": row["id"], "image_sha256": row["image_sha256"]}
                  for row in native["roles"]["candidate"] if row["split"] == "val"], key=lambda row: row["id"])
    check(plan["dev_metadata_only"] == dev and len(dev) == 20, "DEV exclusion metadata binding")
    fit = [row for row in plan["records"] if row["role"] == "detector_fit"]
    held = [row for row in plan["records"] if row["role"] == "heldout"]
    for field in ("id", "image_sha256", "decoded_rgb_sha256"):
        check(not {row[field] for row in fit}.intersection(row[field] for row in held), "F/C disjoint " + field)
    for field in ("id", "image_sha256"):
        check(not {row[field] for row in plan["records"]}.intersection(row[field] for row in dev), "TRAIN/DEV disjoint " + field)
    check((len(fit), sum(row["empty"] for row in fit), sum(row["front_count"] for row in fit)) == (113, 10, 3131),
          "F113 supervision and empty images")
    check((len(held), sum(row["empty"] for row in held), sum(row["front_count"] for row in held)) == (30, 3, 910),
          "C30 supervision and empty images")
    check(read(work / "dataset/data.yaml") == {"path": str(work / "dataset"), "train": "images/train", "val": "images/train",
          "names": ["cassette_front"], "kpt_shape": [2, 3], "flip_idx": [1, 0]}, "structural validation aliases F only")
    for sub, field, suffixes in (("images", "staged_image", (".png", ".jpg", ".jpeg")),
                                  ("labels", "staged_label", (".txt",))):
        actual = {path.relative_to(work).as_posix() for path in (work / "dataset" / sub).rglob("*")
                  if path.is_file() and path.suffix in suffixes}
        check(actual == {row[field] for row in fit}, "exact F-only dataset file inventory: " + sub)
    for relative, expected in plan["source_files_sha256"].items():
        check((root / relative).is_file() and sha(root / relative) == expected, "sealed implementation source: " + relative)
    for name, expected in plan["inputs_sha256"].items():
        check(sha(work / "inputs" / name) == expected, "sealed metadata input: " + name)
    check(sha(work / "initializer/yolo26s-pose.pt") == GENERIC_SHA, "generic initializer bytes")
    check(sha(work / "architecture/models/cassette_lower_yolo26s_pose.yaml") == ARCHITECTURE_SHA, "two-corner architecture bytes")
    check(plan["recipe"]["epochs"] == 200 and plan["recipe"]["seed"] == 47 and plan["recipe"]["val"] is False,
          "fixed horizon seed and disabled validation")
    result = {"schema": "r144-independent-training-audit-v1", "status": "passed", "stage_only": run_name is None,
              "audit_script_sha256": sha(Path(__file__)), "role_manifest_sha256": AUDIT_SHA,
              "source_manifest_sha256": MANIFEST_SHA, "staging_sha256": sha(work / "staging.json"),
              "source_files_sha256": plan["source_files_sha256"], "role_counts": plan["role_counts"]}
    if run_name is not None:
        need(Path(run_name).name == run_name and run_name not in (".", ".."), "Invalid run name")
        out = work / "runs" / run_name
        receipt = read(out / "receipt.json")
        check(receipt["schema"] == "detector-holdout-r144-training-v1", "training receipt schema")
        check(receipt["role_manifest_sha256"] == AUDIT_SHA and receipt["source_manifest_sha256"] == MANIFEST_SHA,
              "training receipt role and source bindings")
        check(receipt["source_sha256"] == plan["source_files_sha256"]
              and receipt["staging_sha256"] == sha(work / "staging.json"), "training receipt immutable source/staging")
        epoch = len(receipt["epochs"])
        mode = receipt["mode"]
        check(receipt["epochs"] == list(range(1, epoch + 1)) and
              ((mode == "train" and receipt["status"] == "complete" and epoch == 200) or
               (mode in ("cpu-pilot", "gpu-pilot") and receipt["status"] == "pilot-complete" and epoch == 1) or
               (mode == "proof" and receipt["status"] == "proof-complete" and epoch in (2, 4))), "mode-specific completion boundary")
        indices = update_indices(epoch)
        check((receipt["batches"], receipt["images"], receipt["steps"]) == (29 * epoch, 113 * epoch, len(indices))
              and receipt["optimizer_batch_indices"] == indices, "independently recomputed native budget")
        check(receipt["model_forward_calls"] == {"train_model": epoch * 29, "ema_validation_model": 0}
              and receipt["C_detector_exposure"] == receipt["DEV_detector_exposure"] == 0,
              "recorded training and zero validation/C/DEV forwards")
        check(receipt["source_empty_presentations"] == epoch * 10 and receipt["updated"] is True,
              "source-empty coverage and actual positive-learning-rate update")
        expected_images = {row["id"]: row["image_sha256"] for row in fit}
        for name, nb in (("train", 29), ("structural_F", 15)):
            loader = receipt["actual_loaders"][name]
            check(loader["images_sha256"] == expected_images and loader["batches"] == nb
                  and loader["C_photographs"] == loader["DEV_photographs"] == 0
                  and loader["exact_image_and_label_bytes"] is True, "actual loader bytes/membership: " + name)
        for name, expected in receipt["artifacts"].items():
            check(sha(out / name) == expected, "completed artifact: " + name)
        rows = [json.loads(line) for line in (out / "consumed-batches.jsonl").read_text().splitlines()]
        check(len(rows) == epoch * 29, "consumed batch trace length")
        for pass_index in range(epoch):
            block = rows[pass_index * 29:(pass_index + 1) * 29]
            check([row["batch_index"] for row in block] == list(range(pass_index * 29, (pass_index + 1) * 29))
                  and all(row["epoch"] == pass_index + 1 for row in block), f"trace cursor pass {pass_index + 1}")
            check(Counter(identity for row in block for identity in row["image_ids"]) == Counter(expected_images.keys()),
                  f"each F photo exactly once in pass {pass_index + 1}")
            check(all(set(row["labels_by_image"]) == set(row["image_ids"]) for row in block),
                  f"consumed image/label tensor association pass {pass_index + 1}")
        with (out / "fit/results.csv").open(newline="") as stream:
            csv_rows = list(csv.DictReader(stream))
        check([int(row["epoch"]) for row in csv_rows] == receipt["epochs"]
              and not any(key.strip().startswith(("val/", "metrics/")) for key in csv_rows[0]),
              "CSV epochs and absence of unmeasured validation metrics")
        import yaml
        args = yaml.safe_load((out / "fit/args.yaml").read_text())
        check(all(args[key] == value for key, value in receipt["recipe"].items()), "resolved native recipe arguments")
        check(args["data"] == str(work / "dataset/data.yaml") and args["workers"] == 0
              and args["resume"] is False and args["patience"] == 0, "native F-only data and no implicit resume/early stop")
        check(receipt["initializer_source"]["sha256"] == GENERIC_SHA
              and receipt["initialization"]["source_sha256"] == GENERIC_SHA
              and receipt["initial_state_sha256"] == receipt["construction_state_sha256"], "clean generic constructed state binding")
        result.update(training_receipt_sha256=sha(out / "receipt.json"), mode=mode, completed_passes=epoch,
                      train_forwards=29 * epoch, validation_forwards=0, optimizer_updates=len(indices),
                      source_empty_presentations=epoch * 10)
    result.update(check_count=len(checks), checks=checks,
                  scope={"weights_deserialized": 0, "model_forwards": 0, "optimizer_updates": 0,
                         "image_bytes_hashed": 143, "image_pixels_decoded": 0,
                         "training_measurements_recomputed_from_recorded_receipt_and_trace": run_name is not None})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--run-name", default="train")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.work, None if args.stage_only else args.run_name)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    print(json.dumps({key: result[key] for key in ("schema", "status", "stage_only", "check_count")}, sort_keys=True))


if __name__ == "__main__":
    main()
