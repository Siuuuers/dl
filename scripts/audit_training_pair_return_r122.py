#!/usr/bin/env python3
"""Audit PR200's small public diagnostic using only the Python standard library.

This checks the published archive and its aggregate arithmetic. It cannot replay
the unavailable consumed traces, authenticate training completion or diagnose a
transform. It never imports a training runner, loads a model or contacts GitHub.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import warnings
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_PATH = "docs/thesis/evidence/training-seed-r121/colab-diagnostic/r121-seed47-colab-diagnostic.zip"
OUTPUT_PATH = "docs/thesis/evidence/training-pair-return-r122/public-audit"
PR_HEAD = "44be320fb855734309e99e8f8c324b98366b62cd"
PLANNED_SOURCE = "f53abf01aa9e5576f658cd9d859f674e9fa54455"
ARCHIVE_BYTES = 2282
ARCHIVE_SHA256 = "598cf72a739e3cdd3fbe46638b82f0cb67d9d47ea4699a2cdb84b625f92e62eb"
MEMBERS = ("README.md", "audit.json", "epoch-mismatches.csv")
COLUMNS = ("epoch", "batches_compared", "image_tensor_hash_mismatches",
           "hash_mismatches_without_edited_images")
EDITED = ("new_000041", "new_000114")
INTEGER_FIELDS = (
    "augmented_image_tensor_hash_mismatches",
    "augmented_image_tensor_hash_mismatches_without_edited_images",
    "batch_image_order_mismatches", "batches_per_arm", "epochs_per_arm",
    "image_presentations_per_arm", "optimizer_updates_per_arm", "seed",
    "tensor_shape_or_dtype_mismatches",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def strict_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "Duplicate JSON key: " + key)
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError("Non-finite JSON constant: " + value)

    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid_constant)


def check_archive_bytes(data):
    require(len(data) == ARCHIVE_BYTES, "Published ZIP byte count differs")
    require(digest(data) == ARCHIVE_SHA256, "Published ZIP SHA256 differs")


def read_members(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        require(sorted(archive.namelist()) == sorted(MEMBERS),
                "ZIP membership differs, including possible duplicate names")
        require(all(not item.is_dir() and item.file_size <= 65536
                    for item in archive.infolist()), "Unexpected ZIP member type or size")
        require(archive.testzip() is None, "ZIP CRC check failed")
        return {name: archive.read(name) for name in MEMBERS}


def validate_payload(audit_bytes, csv_bytes):
    """Validate reported values and their consistency, not the underlying run."""
    audit = strict_json(audit_bytes)
    extra_keys = {
        "changed_label_tensor_counts_for_edited_train_images", "execution_source",
        "exposures_of_edited_train_images", "first_mismatch", "model_promoted",
        "recognition_evaluation_status", "schema",
        "source_trace_sha256_verified_against_backup_manifest", "status",
    }
    require(type(audit) is dict and set(audit) == set(INTEGER_FIELDS) | extra_keys,
            "Public audit JSON fields differ")
    for key in INTEGER_FIELDS:
        require(type(audit[key]) is int and audit[key] >= 0, "Invalid integer: " + key)
    fixed = {
        "schema": "r121-colab-diagnostic-v1",
        "status": "training_complete_pair_validation_failed",
        "recognition_evaluation_status": "not_run", "seed": 47,
        "epochs_per_arm": 200, "batches_per_arm": 7200,
        "image_presentations_per_arm": 28400, "optimizer_updates_per_arm": 463,
        "batch_image_order_mismatches": 0, "tensor_shape_or_dtype_mismatches": 0,
    }
    for key, expected in fixed.items():
        require(audit[key] == expected, "Reported JSON contract differs: " + key)
    require(audit["model_promoted"] is False, "Unexpected model promotion claim")
    require(isinstance(audit["execution_source"], str) and
            re.fullmatch(r"[0-9a-f]{40}", audit["execution_source"]) is not None,
            "Invalid reported execution source")
    for key in ("exposures_of_edited_train_images",
                "changed_label_tensor_counts_for_edited_train_images"):
        counts = audit[key]
        require(type(counts) is dict and set(counts) == set(EDITED),
                "Edited-image count fields differ")
        require(all(type(n) is int and 0 <= n <= 200 for n in counts.values()),
                "Edited-image count outside its integer range")
    exposures = audit["exposures_of_edited_train_images"]
    changed = audit["changed_label_tensor_counts_for_edited_train_images"]
    require(all(exposures[name] == 200 and 0 < changed[name] <= exposures[name]
                for name in EDITED), "Reported edited-image exposure contract differs")
    hashes = audit["source_trace_sha256_verified_against_backup_manifest"]
    require(type(hashes) is dict and set(hashes) == {"reference", "candidate"} and
            all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                for value in hashes.values()), "Invalid reported source trace hashes")
    first = audit["first_mismatch"]
    require(type(first) is dict and set(first) ==
            {"epoch_one_based", "global_batch_index_zero_based"} and
            all(type(n) is int for n in first.values()), "Invalid first-mismatch fields")
    require(0 <= first["global_batch_index_zero_based"] < 7200 and
            1 <= first["epoch_one_based"] <= 200 and
            first["global_batch_index_zero_based"] // 36 + 1 == first["epoch_one_based"],
            "First-mismatch epoch and global index disagree")

    reader = csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"), newline=""), strict=True)
    require(reader.fieldnames == list(COLUMNS), "CSV header differs")
    rows = []
    for raw in reader:
        require(set(raw) == set(COLUMNS) and
                all(isinstance(value, str) and re.fullmatch(r"0|[1-9][0-9]*", value)
                    for value in raw.values()), "CSV cell is not a nonnegative decimal integer")
        row = {key: int(value) for key, value in raw.items()}
        require(row["epoch"] == len(rows) + 1, "CSV epochs are not consecutive from one")
        require(row["batches_compared"] == 36, "CSV batches per epoch differ")
        require(0 <= row[COLUMNS[3]] <= row[COLUMNS[2]] <= 36,
                "CSV mismatch counts outside their ranges")
        rows.append(row)
    require(len(rows) == 200, "CSV must contain exactly 200 epochs")
    require(sum(row[COLUMNS[1]] for row in rows) == audit["batches_per_arm"],
            "CSV batch total differs from JSON")
    for column, key in ((COLUMNS[2], INTEGER_FIELDS[0]), (COLUMNS[3], INTEGER_FIELDS[1])):
        require(sum(row[column] for row in rows) == audit[key],
                "CSV mismatch total differs from JSON: " + key)
    positive = [row["epoch"] for row in rows if row[COLUMNS[2]] > 0]
    require(bool(positive) and positive[0] == first["epoch_one_based"],
            "Reported first-mismatch epoch differs from the CSV")
    return audit, rows


def summarize_range(rows):
    return {
        "first_epoch": rows[0]["epoch"], "last_epoch": rows[-1]["epoch"],
        "epochs": len(rows),
        **{key: sum(row[key] for row in rows) for key in COLUMNS[1:]},
    }


def contiguous_runs(rows):
    groups = []
    for row in rows:
        positive = row[COLUMNS[2]] > 0
        if not groups or (groups[-1][0][COLUMNS[2]] > 0) != positive:
            groups.append([])
        groups[-1].append(row)
    return [{"kind": "positive" if group[0][COLUMNS[2]] > 0 else "zero",
             **summarize_range(group)} for group in groups]


def report(data, members, audit, rows, observations):
    total = sum(row[COLUMNS[2]] for row in rows)
    without = sum(row[COLUMNS[3]] for row in rows)
    runs = contiguous_runs(rows)
    return {
        "schema": "training-pair-return-r122-public-audit-v1",
        "status": "public_archive_consistency_passed_raw_verification_pending",
        "public_handoff": {
            "pull_request": 200, "head_commit": PR_HEAD, "archive_path": ARCHIVE_PATH,
            "bytes": len(data), "sha256": digest(data),
            "git_blob_sha1": hashlib.sha1(
                ("blob " + str(len(data)) + "\0").encode() + data).hexdigest(),
            "crc_check_passed": True,
            "members": [{"path": name, "bytes": len(value), "sha256": digest(value)}
                        for name, value in members.items()],
        },
        "verified_public_arithmetic": {
            "epochs": len(rows), "batches_per_epoch": 36, "batches": 7200,
            "image_tensor_hash_mismatches": total,
            "hash_mismatches_without_edited_images": without,
            "hash_mismatches_with_at_least_one_edited_image": total - without,
            "mismatch_fraction": total / 7200,
            "fraction_of_mismatches_without_edited_images": without / total,
            "epochs_with_mismatches": sum(row[COLUMNS[2]] > 0 for row in rows),
            "zero_runs": [run for run in runs if run["kind"] == "zero"],
            "positive_runs": [run for run in runs if run["kind"] == "positive"],
        },
        "post_hoc_epoch_blocks": {
            "selection": "Descriptive blocks chosen after observing the zero run at epochs 111–160; not prespecified.",
            "blocks": [summarize_range(rows[first - 1:last])
                       for first, last in ((1, 110), (111, 160), (161, 200))],
            "causal_interpretation": "None. This pattern does not establish a transform, restart, runtime or label mechanism.",
        },
        "reported_first_mismatch": {
            **audit["first_mismatch"],
            "derived_epoch_local_batch_index_zero_based":
                audit["first_mismatch"]["global_batch_index_zero_based"] % 36,
            "epoch_agrees_with_first_positive_csv_row": True,
            "exact_batch_independently_verified": False,
            "before_first_resume": "Reported in README; no resume chronology supplied to verify it.",
        },
        "source_provenance": {
            "reported_execution_source": audit["execution_source"],
            "planned_notebook_execution_source": PLANNED_SOURCE,
            "planned_pin_reference":
                "bd36c0e05a9bb18aaa721519bb9a1db88583da52:notebooks/baomai_training_seed_r121.ipynb",
            "reported_source_matches_planned_pin": audit["execution_source"] == PLANNED_SOURCE,
            "execution_source_authenticated_by_this_audit": False,
            "github_queried_by_this_script": False,
            "external_lookup_observations": observations,
            "interpretation": "Reported and planned sources differ. Obtain the exact execution and recovery source before asserting recipe equivalence; the discrepancy alone does not explain pixel divergence.",
        },
        "reported_claims_not_independently_verified": {
            "training": {key: audit[key] for key in (
                "epochs_per_arm", "optimizer_updates_per_arm", "image_presentations_per_arm")},
            "batch_image_order_mismatches": audit["batch_image_order_mismatches"],
            "tensor_shape_or_dtype_mismatches": audit["tensor_shape_or_dtype_mismatches"],
            "exposures_of_edited_train_images": audit["exposures_of_edited_train_images"],
            "changed_label_tensor_counts_for_edited_train_images":
                audit["changed_label_tensor_counts_for_edited_train_images"],
            "supervision_differences_confined_to_edited_images": "Reported in README",
            "source_trace_sha256_verified_against_backup_manifest": audit[
                "source_trace_sha256_verified_against_backup_manifest"],
            "recognition_evaluation_status": audit["recognition_evaluation_status"],
            "model_promoted": audit["model_promoted"],
        },
        "evidence_boundary": {
            "original_consumed_traces_present": False, "backup_manifests_present": False,
            "raw_trace_checks_reproduced": False, "backup_hash_checks_reproduced": False,
            "training_completion_reproduced": False,
            "unavailable": [
                "Original consumed traces for both arms and their backup manifests",
                "Per-arm training, initialization and runtime receipts",
                "Execution and recovery source plus resume boundaries",
                "First differing records and augmented tensor values",
                "Checkpoints and saved recognition predictions",
            ],
            "interpretation": [
                "The ZIP and aggregate arithmetic are reproducible; the reported underlying trace checks are not.",
                "A tensor hash inequality does not quantify pixel difference magnitude.",
                "The public diagnostic cannot establish an effect of the label amendment on recognition.",
                "No R111 or R116 recognition counts are supplied.",
            ],
        },
        "execution_scope": {
            "model_loads": 0, "detector_forwards": 0, "optimizer_updates": 0,
            "network_calls": 0, "original_handoff_modified": False,
            "auditor_sha256": digest(Path(__file__).read_bytes()),
        },
    }, runs


def fixture_checks(data, members):
    """Small software fixtures exercise rejection paths; they are not experiments."""
    results = []

    def reject(name, operation):
        try:
            operation()
        except (ValueError, zipfile.BadZipFile, csv.Error):
            results.append({"case": name, "status": "rejected_as_expected"})
        else:
            raise AssertionError("Malformed fixture was accepted: " + name)

    def zip_bytes(items):
        buffer = io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(buffer, "w") as archive:
                for name, value in items:
                    archive.writestr(name, value)
        return buffer.getvalue()

    def altered_csv(row_index, column, value):
        rows = list(csv.DictReader(io.StringIO(members["epoch-mismatches.csv"].decode())))
        rows[row_index][column] = value
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
        return output.getvalue().encode()

    def check_csv(value):
        validate_payload(members["audit.json"], value)

    def altered_json(key, value):
        altered = copy.deepcopy(strict_json(members["audit.json"]))
        altered[key] = value
        return json.dumps(altered).encode()

    reject("ZIP truncated", lambda: check_archive_bytes(data[:-1]))
    reject("ZIP same-size byte change", lambda: check_archive_bytes(
        data[:-1] + bytes([data[-1] ^ 1])))
    reject("ZIP invalid structure", lambda: read_members(data[:100]))
    reject("ZIP extra member", lambda: read_members(zip_bytes(
        list(members.items()) + [("extra.txt", b"extra")])))
    reject("ZIP duplicate member", lambda: read_members(zip_bytes(
        list(members.items()) + [("audit.json", members["audit.json"])])))
    for name, row, column, value in (
        ("CSV non-integer", 1, COLUMNS[2], "5.0"),
        ("CSV negative count", 1, COLUMNS[2], "-1"),
        ("CSV duplicated epoch", 1, "epoch", "1"),
        ("CSV incorrect batch budget", 1, COLUMNS[1], "35"),
        ("CSV mismatch count exceeds batch count", 1, COLUMNS[2], "37"),
        ("CSV without-edited count exceeds mismatches", 1, COLUMNS[3], "6"),
    ):
        reject(name, lambda r=row, c=column, v=value: check_csv(altered_csv(r, c, v)))
    reject("CSV missing epoch", lambda: check_csv(
        b"\n".join(members["epoch-mismatches.csv"].splitlines()[:-1]) + b"\n"))
    reject("JSON aggregate disagrees with CSV", lambda: validate_payload(
        altered_json(INTEGER_FIELDS[0], 1051), members["epoch-mismatches.csv"]))
    reject("JSON boolean used as an integer", lambda: validate_payload(
        altered_json("seed", True), members["epoch-mismatches.csv"]))
    reject("JSON first mismatch disagrees with CSV", lambda: validate_payload(
        altered_json("first_mismatch", {"epoch_one_based": 3, "global_batch_index_zero_based": 88}),
        members["epoch-mismatches.csv"]))
    reject("JSON duplicate key", lambda: strict_json(b'{"seed":47,"seed":47}'))
    return {"schema": "training-pair-return-r122-fixture-checks-v1",
            "scope": "Synthetic malformed software inputs only; no model or training experiment.",
            "cases": results, "passed": len(results), "failed": 0}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / ARCHIVE_PATH)
    parser.add_argument("--output-dir", type=Path, default=ROOT / OUTPUT_PATH)
    parser.add_argument("--source-observations", type=Path,
                        help="Optional externally supplied GitHub lookup observations JSON; not queried here.")
    parser.add_argument("--self-test", action="store_true",
                        help="Also exercise malformed archive/JSON/CSV rejection paths.")
    args = parser.parse_args()
    data = args.archive.read_bytes()
    check_archive_bytes(data)
    members = read_members(data)
    audit, rows = validate_payload(members["audit.json"], members["epoch-mismatches.csv"])
    observations = None
    if args.source_observations:
        supplied = args.source_observations.read_bytes()
        require(len(supplied) <= 65536, "Source observations are unexpectedly large")
        value = strict_json(supplied)
        require(type(value) is dict, "Source observations must be a JSON object")
        observations = {
            "sha256": digest(supplied), "supplied_observations": value,
            "verified_by_this_offline_script": False,
        }
    result, runs = report(data, members, audit, rows, observations)
    checks = fixture_checks(data, members) if args.self_test else None
    require(result["verified_public_arithmetic"]["epochs_with_mismatches"] == 147,
            "Known public positive-epoch count differs")
    require([block[COLUMNS[2]] for block in result["post_hoc_epoch_blocks"]["blocks"]]
            == [765, 0, 285], "Known public post-hoc block totals differ")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "summary.json", result)
    with (args.output_dir / "epoch-runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(runs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(runs)
    if checks:
        write_json(args.output_dir / "fixture-checks.json", checks)
    readme = """# R122 public return audit

The exact 2,282-byte PR200 ZIP passes its pinned SHA-256, three-member inventory,
CRC and public JSON/CSV consistency checks. This is an audit of a diagnostic
summary. The underlying training and raw trace checks remain unverified here.

The 200 CSV rows contain 36 batches each: 7,200 batches, 1,050 reported image
tensor hash mismatches (14.5833%), and 1,001 mismatches with neither edited image.
There are 147 epochs with a mismatch. All contiguous zero and positive intervals
are retained in epoch-runs.csv.

The blocks 1–110, 111–160 and 161–200 contain 765, 0 and 285 mismatches. These
blocks were chosen after observing the data. They do not identify a transform,
restart, runtime or label mechanism. Hash inequality does not measure the size
of the pixel change.

The reported first difference is epoch 2, global batch 52 (zero-based), which
corresponds to epoch-local index 16. Only the epoch can be cross-checked against
the public CSV. The exact batch and the README's before-first-resume chronology
need the original trace records and resume boundaries.

The reported execution source is 5b321bace510f3602e038eaf0d0717edac125ded.
The planned notebook pins f53abf01aa9e5576f658cd9d859f674e9fa54455.
This offline script does not authenticate either execution or query GitHub.
Any supplied lookup observations are separately attributed in summary.json.
Do not assume the source was unchanged or assign the pixel divergence to this
provenance discrepancy.

The archive omits original consumed traces, backup manifests, per-arm receipts,
recovery source and chronology, weights and recognition predictions. The claims
of 200 completed epochs, 463 updates, identical order and tensor shape/dtype,
and backup-manifest hash agreement are recorded as reported claims. The script
does not independently reproduce them. No R111/R116 recognition counts are
supplied, and this return is not a verified label-only comparison.

Reproduce from the repository root with Python's standard library:

    python scripts/audit_training_pair_return_r122.py --self-test

Use --source-observations PATH to include externally supplied lookup metadata.
The optional fixture checks use malformed software inputs, not model experiments.
No model loads, forward calls, optimizer updates or network calls are performed.
The original PR200 handoff is read without modification.
"""
    (args.output_dir / "README.md").write_text(readme, encoding="utf-8")
    outputs = ["summary.json", "epoch-runs.csv", "README.md"]
    if checks:
        outputs.append("fixture-checks.json")
    write_json(args.output_dir / "manifest.json", {
        "schema": "training-pair-return-r122-public-audit-manifest-v1",
        "input_archive_sha256": digest(data),
        "auditor_sha256": digest(Path(__file__).read_bytes()),
        "outputs_sha256": {name: digest((args.output_dir / name).read_bytes()) for name in outputs},
    })
    print(json.dumps({"status": result["status"],
                      "output_directory": str(args.output_dir),
                      "malformed_fixtures_rejected": checks["passed"] if checks else None}))


if __name__ == "__main__":
    main()
