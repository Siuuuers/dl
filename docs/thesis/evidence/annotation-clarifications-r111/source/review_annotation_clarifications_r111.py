#!/usr/bin/env python3
"""Freeze R111 user clarifications, then replay the four unchanged R104 outputs.

The exact R110 packed evidence supplies every prediction and native anchor ID.
Its pinned source snapshots provide the existing parser, scorer, clipped-output
adapter, corner reporting and append-only reference serialization. No model,
original R104 archive or new prediction/suppression policy is required.

The R110 helper's parent-reference identifier is explicitly rebound for its
reference serializer; its scientific functions and source bytes are unchanged.
R111 adds its own input binding, freeze receipt, nominal gate and export record.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
PARENT_COMMIT = "7f5de034884588d1a64e3a407cc83bcf477fe02b"
PARENT = "data/reviews/fronts-2026-12-02-r110"
REFERENCE = "data/reviews/fronts-2026-12-03-r111"
EVIDENCE = "docs/thesis/evidence/annotation-amendments-r110"
ROLES = ("reference", "candidate")
HEADS = ("one2one", "one2many")
PINNED = {
    "replay-details.json.gz": "286fad1421307c9f47d65866b511c0674ca8ef5ff6eab173c24ee7d32738626a",
    "summary.json": "050afa8ac8505a81532caf099806cc17f63295d17099885706bd94cabd03d9c1",
    "source/review_annotation_amendments_r110.py": "f6101be671d129bafa96c803e9b03f13dbe862e8cbf1dcd5eea2b9913f6a181d",
    "source/pose_scoring.py": "04e5cdbef26df978707d0b6e4b82f05471b6012845f7986b9c05c71644ec0018",
    "source/evaluate_pose.py": "3f80bd09efbe97327b705ffe6ad3e662111f3e2bc71b69b51a9d38d7baa90ce0",
    "source/pose_checkpoint.py": "c1311307fd49b37e60f2939c9b084bc36690c1d13b6b31b9e4c51ea9353562d4",
    "source/run_corner_average_r58.py": "286232cf490f950b367068ea52b43078970ab27bb016169cb99159dab2fdbd88",
    "source/audit_reflection_return.py": "55f391535b040a27682e899aec74915b87864063023bc1ed818f8f82e67101de",
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def read(path):
    path = Path(path)
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = encoded(value)
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def blob_sha(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def load_inputs(repo):
    bound = {}
    old = repo / EVIDENCE
    for relative, expected in PINNED.items():
        path = old / relative
        need(sha(path) == expected, "Pinned R110 source/evidence differs: " + relative)
        bound[EVIDENCE + "/" + relative] = {"bytes": path.stat().st_size, "sha256": expected}
    # The source snapshots are checked before importing any project code. All
    # imports stay in this existing directory; none of its files is rewritten.
    source_dir = old / "source"
    sys.path.insert(0, str(source_dir))
    spec = importlib.util.spec_from_file_location("r110_replay_pinned", source_dir / "review_annotation_amendments_r110.py")
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    legacy.PARENT, legacy.REFERENCE = PARENT, REFERENCE
    summary = read(old / "summary.json")
    packed = read(old / "replay-details.json.gz")
    parent_path = repo / PARENT / "manifest.json"
    need(sha(parent_path) == summary["reference_manifest_sha256"], "R110 reference manifest differs")
    parent = read(parent_path)
    need(parent["reference"] == "r110" and parent["expected_counts"]["fronts"] == 663,
         "Unexpected parent-reference release")
    index = {}
    listing = subprocess.check_output(["git", "ls-files", "--stage", "-z", "--", PARENT], cwd=repo)
    for row in listing.decode().split("\0"):
        if row:
            info, path = row.split("\t", 1)
            mode, oid, stage = info.split()
            need(mode == "100644" and stage == "0", "Unexpected parent index entry")
            index[path] = oid
    originals = {}
    for image, item in sorted(parent["files"].items()):
        relative = PARENT + "/" + item["path"]
        path = repo / relative
        data = path.read_bytes()
        need(sha(path) == item["sha256"] and blob_sha(data) == index.get(relative),
             "Parent reference byte identity differs: " + image)
        originals[image] = data
        bound[relative] = {"bytes": len(data), "sha256": sha(path), "git_blob_sha": blob_sha(data)}
        parsed = legacy.parse_pose_labels(data.decode(), 1280, 720, image)
        need(parsed == packed["gold"]["r110"][image], "Packed parent targets differ: " + image)
    need(set(originals) == set(packed["gold"]["r110"]) and len(originals) == 20,
         "Unexpected parent image cohort")
    need(blob_sha(parent_path.read_bytes()) == index.get(PARENT + "/manifest.json"),
         "Parent manifest Git identity differs")
    bound[PARENT + "/manifest.json"] = {"bytes": parent_path.stat().st_size, "sha256": sha(parent_path)}
    prediction_count = 0
    for role in ROLES:
        for head in HEADS:
            predictions, anchors = packed["predictions"][role][head], packed["final_anchor_ids"][role][head]
            need(set(originals) == set(predictions) == set(anchors), "Prediction image membership differs")
            for image, rows in predictions.items():
                need(len(rows) == len(anchors[image]) and all(p["confidence"] > .25 for p in rows),
                     "Saved output membership or score gate differs")
                prediction_count += len(rows)
    need(prediction_count == 2737, "Unexpected saved prediction count")
    return legacy, parent, originals, packed, summary, bound


def prepare(args):
    legacy, parent, originals, packed, summary, bound = load_inputs(args.repo)
    mapping = read(args.mapping)
    need(mapping.get("parent_reference") == PARENT, "Mapping must name the R110 parent reference")
    attachment = read(args.attachment_manifest)
    attachment_sha = sha(args.attachment_manifest)
    need(mapping.get("attachment_manifest_sha256") == attachment_sha, "Upload-manifest binding differs")
    need(len(attachment["members"]) == 8, "Expected all eight user-marked screenshots")
    bound["mapping"] = {"bytes": args.mapping.stat().st_size, "sha256": sha(args.mapping)}
    bound["attachment_manifest"] = {"bytes": args.attachment_manifest.stat().st_size, "sha256": attachment_sha}
    before, after, labels, manifest = legacy.prepare_reference(parent, originals, mapping)
    manifest.update(schema="visible-front-reference-r111-v1", reference="r111", parent=PARENT,
                    clarification_source="Eight blue/green user-marked boxes from amend1.zip",
                    parent_commit=PARENT_COMMIT)
    return legacy, packed, summary, bound, mapping, before, after, labels, manifest


def freeze(args):
    legacy, packed, summary, bound, mapping, before, after, labels, manifest = prepare(args)
    args.output.mkdir(parents=True, exist_ok=True)
    need(not (args.output / "protocol.json").exists(), "An existing protocol is preserved; use execute")
    sources = args.output / "source"
    sources.mkdir(exist_ok=True)
    (sources / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    for relative in PINNED:
        if relative.startswith("source/"):
            (sources / Path(relative).name).write_bytes((args.repo / EVIDENCE / relative).read_bytes())
    protocol = {
        "schema": "r111-reviewed-reference-replay-protocol-v1",
        "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "status": "frozen_before_revised_outcome_scoring",
        "parent_commit": PARENT_COMMIT,
        "parent_reference": PARENT, "new_reference": REFERENCE,
        "mapping_sha256": sha(args.mapping), "runner_sha256": sha(__file__), "inputs": bound,
        "new_reference_counts": manifest["expected_counts"],
        "old_measurement": summary["measurement"]["references"]["r110"],
        "cohort": {"images": 20, "roles": list(ROLES), "heads": list(HEADS),
                   "role_meanings": {"reference": "supplied cassette initialization", "candidate": "generic pose initialization"}},
        "matching": {"matching_iou_inclusive": .5, "endpoint_confidence_inclusive": .5,
            "order": "Descending prediction confidence, then original prediction index",
            "assignment": "Highest IoU eligible unmatched same-class reference; ties by smallest reference index",
            "invalid_outputs": "Retain clipped nonpositive-area outputs as other extras using the established R58 adapter",
            "whole_image_replay": True, "no_new_score_filter_or_suppression": True,
            "nominal_gate": "Exact equality of all 80 R110 image scores, 2652 reference cases, duplicate-owner lists, extra records and four aggregate measurements before revised scoring"},
        "source_reuse": {"pinned_R110_snapshots": True,
            "adapter": "Rebind only the serializer parent/reference identifiers; relabel the returned manifest schema as R111. Parser, scoring, whole-image assignment, corner reporting and change accounting are unchanged."},
        "sensitivity": {"enabled": False,
            "reason": "Apply the clarified user-marked coordinates once; no new threshold, boundary or suppression sweep is selected."},
        "budget": {"old_image_scores": 80, "new_image_scores": 80, "sensitivity_image_scores": 0,
            "independent_assignment_checks": "Each of the 160 executed image scores, using the retained separate overlap/assignment check",
            "model_loads": 0, "model_forwards": 0, "backwards": 0, "optimizer_updates": 0,
            "training_label_changes": 0, "prediction_changes": 0},
        "limits": ["User marks clarify reference ownership and extent on reused development photographs.",
            "Reference changes alter measurement; no detector learned anything new.",
            "The marks were prompted by inspected errors and are not an independent test set.",
            "All favorable and adverse existing/new-reference outcomes and extra subtype changes are retained.",
            "Screenshot-to-source coordinate precision is not proof of physical boundary precision.",
            "Unknown lower corners and any unresolved identities remain explicit; there is no implicit ignore state."]}
    save(args.output / "protocol.json", protocol)
    save(args.output / "freeze.json", {"protocol_sha256": sha(args.output / "protocol.json"),
         "mapping_sha256": sha(args.mapping), "runner_sha256": sha(__file__),
         "frozen_utc": datetime.now(timezone.utc).isoformat(), "revised_scores_before_freeze": 0})
    print(json.dumps({"status": "frozen", "protocol_sha256": sha(args.output / "protocol.json"),
                      "new_reference_counts": manifest["expected_counts"]}), flush=True)


def execute(args):
    start = time.monotonic()
    protocol, frozen = read(args.output / "protocol.json"), read(args.output / "freeze.json")
    need(sha(args.output / "protocol.json") == frozen["protocol_sha256"], "Frozen protocol differs")
    need(sha(__file__) == protocol["runner_sha256"] == frozen["runner_sha256"], "Frozen runner differs")
    need(sha(args.mapping) == protocol["mapping_sha256"] == frozen["mapping_sha256"], "Frozen mapping differs")
    legacy, source, old_summary, bound, mapping, before, after, labels, manifest = prepare(args)
    need(bound == protocol["inputs"], "Frozen input identities differ")
    need(manifest["expected_counts"] == protocol["new_reference_counts"], "Reference generation changed")
    need(sha(args.output / "source" / Path(__file__).name) == sha(__file__), "Saved runner differs")
    for relative, expected in PINNED.items():
        if relative.startswith("source/"):
            need(sha(args.output / "source" / Path(relative).name) == expected, "Saved helper differs")
    need(not any((args.output / p).exists() for p in ("summary.json", "replay-details.json.gz", "nominal-verification.json")),
         "Existing results are preserved; do not repeat an executed scoring pass")
    reference_output = args.reference_output or args.repo / REFERENCE
    need(not reference_output.exists(), "Existing reference preserved; never overwrite reviewed labels")
    predictions, anchors = source["predictions"], source["final_anchor_ids"]
    prediction_identity = hashlib.sha256(encoded({"predictions": predictions, "final_anchor_ids": anchors})).hexdigest()
    measurement, details = {"r110": {}, "r111": {}}, {"r110": {}, "r111": {}}
    verification = {"old_image_records": 0, "old_reference_cases": 0, "old_extra_records": 0,
                    "old_duplicate_owner_sets": 0, "old_aggregate_records": 0,
                    "separate_assignment_check_image_calls": 0}
    # Complete the whole old-reference gate before calculating any new outcome.
    for role in ROLES:
        for ref in measurement:
            measurement[ref][role], details[ref][role] = {}, {}
        for head in HEADS:
            m, d = legacy.evaluate(before, predictions[role][head], anchors[role][head])
            need(d == source["references"]["r110"][role][head], "Exact saved R110 record replay differs: " + role + "/" + head)
            need(m == protocol["old_measurement"][role][head], "Exact saved R110 aggregate differs")
            measurement["r110"][role][head], details["r110"][role][head] = m, d
            verification["old_image_records"] += len(d["per_image"])
            verification["old_reference_cases"] += len(d["cases"])
            verification["old_extra_records"] += len(d["unmatched"])
            verification["old_duplicate_owner_sets"] += len(d["duplicate_owners"])
            verification["old_aggregate_records"] += 1
            verification["separate_assignment_check_image_calls"] += len(d["per_image"])
    need(verification["old_image_records"] == 80 and verification["old_reference_cases"] == 2652,
         "Nominal gate cohort differs")
    save(args.output / "nominal-verification.json", {"status": "passed_before_revised_scoring", **verification,
         "counts": {r: {h: legacy.compact_counts(measurement["r110"][r][h]) for h in HEADS} for r in ROLES}})
    print("Nominal gate passed: 80 R110 image records, 2652 reference cases, four aggregate records", flush=True)
    changes = {}
    for role in ROLES:
        changes[role] = {}
        for head in HEADS:
            m, d = legacy.evaluate(after, predictions[role][head], anchors[role][head])
            measurement["r111"][role][head], details["r111"][role][head] = m, d
            change = legacy.compare(details["r110"][role][head], d, predictions[role][head], anchors[role][head])
            old = measurement["r110"][role][head]["detection"]
            need(m["detection"]["fn"] == old["fn"] + change["new_reference_missed"]
                 + len(change["existing_detection_losses"]) - len(change["existing_detection_gains"]),
                 "Miss decomposition does not close")
            need(m["detection"]["prediction_count"] == old["prediction_count"], "Prediction count changed")
            changes[role][head] = change
            verification["separate_assignment_check_image_calls"] += len(d["per_image"])
    need(hashlib.sha256(encoded({"predictions": predictions, "final_anchor_ids": anchors})).hexdigest() == prediction_identity,
         "Saved prediction records or native anchor IDs changed")
    manifest.update(mapping_sha256=sha(args.mapping), protocol_sha256=sha(args.output / "protocol.json"))
    for image, data in labels.items():
        target = reference_output / "labels" / (image + ".txt")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    save(reference_output / "manifest.json", manifest)
    save(args.output / "replay-details.json.gz", {"schema": "r111-reference-replay-details-v1",
         "gold": {"r110": before, "r111": after}, "predictions": predictions,
         "final_anchor_ids": anchors, "references": details, "changes": changes})
    summary = {"schema": "r111-reference-replay-summary-v1", "status": "completed", "development_only": True,
        "protocol_sha256": sha(args.output / "protocol.json"), "mapping_sha256": sha(args.mapping),
        "reference_manifest_sha256": sha(reference_output / "manifest.json"),
        "measurement": {"references": measurement}, "changes": changes,
        "counts": {ref: {r: {h: legacy.compact_counts(measurement[ref][r][h]) for h in HEADS} for r in ROLES}
                   for ref in measurement},
        "verification": {**verification, "prediction_and_anchor_canonical_sha256": prediction_identity},
        "new_reference_counts": manifest["expected_counts"],
        "work": {"old_image_scores": 80, "new_image_scores": 80, "sensitivity_image_scores": 0,
            "model_loads": 0, "model_forwards": 0, "backwards": 0, "optimizer_updates": 0,
            "training_label_changes": 0, "prediction_changes": 0},
        "runtime": {"python": platform.python_version(), "seconds": time.monotonic() - start},
        "artifact_sha256": {name: sha(args.output / name) for name in
            ("protocol.json", "freeze.json", "nominal-verification.json", "replay-details.json.gz")},
        "limits": protocol["limits"]}
    save(args.output / "summary.json", summary)
    print(json.dumps({"status": "completed", "counts": summary["counts"], "work": summary["work"],
                      "seconds": summary["runtime"]["seconds"]}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "execute"))
    p.add_argument("--repo", type=Path, default=ROOT)
    p.add_argument("--mapping", type=Path, required=True)
    p.add_argument("--attachment-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference-output", type=Path)
    args = p.parse_args()
    (freeze if args.action == "freeze" else execute)(args)


if __name__ == "__main__":
    main()
