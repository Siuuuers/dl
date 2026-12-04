#!/usr/bin/env python3
"""Verify the R119 publication package without inference or optical-flow calls."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[5])
    parser.add_argument("--images", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    root = repo / "docs/thesis/evidence/local-support-r119"
    manifest = read(root / "checksums.json")
    counts = {key: 0 for key in (
        "publication_files", "json_files", "python_sources", "frozen_execution_files",
        "frozen_repo_inputs", "original_images", "independent_review_files", "diagnostic_files", "local_markdown_links")}

    def verify(path, sha, size=None):
        need(path.is_file(), "Missing file: " + str(path))
        need(digest(path) == sha, "SHA256 differs: " + str(path))
        if size is not None:
            need(path.stat().st_size == size, "Size differs: " + str(path))

    for name, record in manifest["files"].items():
        path = (repo / name).resolve()
        need(path.is_relative_to(repo), "Manifest path escapes repository: " + name)
        verify(path, record["sha256"], record["bytes"])
        counts["publication_files"] += 1
        if name.endswith((".json", ".json.gz")):
            read(path)
            counts["json_files"] += 1
        if path.suffix == ".py":
            ast.parse(path.read_text(), filename=name)
            counts["python_sources"] += 1

    receipt = read(root / "receipt.json")
    protocol = read(root / "protocol.json")
    start = read(root / "execution-start.json")
    seal = read(root / "support-seal.json")
    scoring = read(root / "reference-scoring.json")
    summary = read(root / "summary.json")
    for name, record in receipt["files"].items():
        verify(root / name, record["sha256"], record["bytes"])
        counts["frozen_execution_files"] += 1
    verify(root / "protocol.json", receipt["protocol_sha256"])
    verify(repo / "scripts/run_local_support_r119.py", receipt["source_sha256"])
    verify(root / "source/run_local_support_r119.py", receipt["source_sha256"])
    need(protocol["script_sha256"] == receipt["source_sha256"] == start["source_sha256"],
         "Execution source binding differs")
    need(start["protocol_sha256"] == receipt["protocol_sha256"], "Start protocol differs")
    verify(root / "inputs/candidates.json.gz", protocol["inputs"]["candidate_sha256"])
    need(start["candidate_sha256"] == protocol["inputs"]["candidate_sha256"],
         "Start candidate binding differs")
    for group in ("source_files", "provenance_files", "reference_files", "registrations"):
        for name, sha in protocol["inputs"][group].items():
            verify(repo / name, sha)
            counts["frozen_repo_inputs"] += 1
    if args.images:
        for name, sha in protocol["inputs"]["images"].items():
            verify(args.images / (name + ".png"), sha)
            counts["original_images"] += 1
    verify(root / "support-arrays.npz", seal["support_arrays_sha256"])
    verify(root / "support-records.json.gz", seal["support_records_sha256"])
    verify(root / "support-seal.json", scoring["support_seal_sha256"])
    verify(root / "same-image-check.json", seal["same_image_check_sha256"])
    same = read(root / "same-image-check.json")
    verify(root / "same-image-check.npz", same["npz_sha256"])
    need(same["passed"] is True, "Same-image execution check failed")
    need(seal["reference_labels_parsed"] is False and seal["scorer_imported"] is False,
         "Support seal does not preserve label-free phase")
    need(scoring["started_after_support_seal"] is True and
         receipt["support_sealed_before_reference_scoring"] is True,
         "Reference scoring did not follow support seal")
    times = [protocol["frozen_utc"], start["started_utc"], seal["sealed_utc"],
             receipt["completed_utc"]]
    parsed = [datetime.fromisoformat(t) for t in times]
    need(parsed == sorted(parsed), "Recorded execution phase times are inconsistent")
    need(not receipt["forbidden_model_modules"] and not seal["model_imports"],
         "Unexpected model imports")
    need(scoring["baseline_high_predictions_and_matched_anchors_unchanged"] is True,
         "Baseline records were not preserved")
    expected = {"baseline_025": (10, 0, 15), "positive_area_010": (4, 7, 125),
                "local_gate": (10, 2, 21)}
    for condition, vector in expected.items():
        result = summary["conditions"][condition]["detection"]
        need(tuple(result[k] for k in ("fn", "duplicate_fp", "other_fp")) == vector,
             "Recorded outcome differs: " + condition)
    need(summary["changes_from_baseline"]["gained"] == [] and
         summary["changes_from_baseline"]["lost"] == [], "Unexpected match transition")
    need(len(summary["changes_from_baseline"]["added_extra_anchors"]) == 8,
         "Unexpected additional extra inventory")
    need(summary["automatic_adoption"] is False, "Unexpected automatic adoption")

    review = root / "review"
    verification = read(review / "verification-receipt.json")
    need(verification["passed"] is True and verification["mismatch_count"] == 0,
         "Independent retained-array review did not pass")
    verify(root / "receipt.json", verification["main_receipt_sha256"])
    for name, sha in verification["outputs"].items():
        verify(review / name, sha)
        counts["independent_review_files"] += 1
    verify(repo / "scripts/review_local_support_r119.py", verification["review_source_sha256"])
    need(verification["new_LK_calls"] == 0 and verification["new_model_calls"] == 0 and
         verification["project_helper_imports"] == [], "Unexpected independent review execution")
    need(verification["candidate_records_reviewed"] == 1253 and
         verification["point_records_reviewed"] == 33589 and
         verification["condition_image_sets_reviewed"] == 60 and
         verification["reference_case_records_reviewed"] == 1998,
         "Independent review coverage differs")
    need(verification["all_native_final_geometry_scores_keypoints_and_anchor_identities_exact"] is True,
         "Independent output identities differ")

    diagnostics = root / "diagnostics"
    drawing = read(diagnostics / "receipt.json")
    verify(root / "receipt.json", drawing["original_receipt_sha256"])
    need(drawing["original_receipt_bound_files_verified_before_and_after"] is True,
         "Drawing altered original execution evidence")
    for name, record in drawing["files"].items():
        verify(diagnostics / name, record["sha256"], record["bytes"])
        counts["diagnostic_files"] += 1
    need(all(drawing[key] == 0 for key in (
        "new_evaluations", "new_feature_extractions", "new_model_calls",
        "new_optical_flow_calls", "new_policy_replays")), "Unexpected diagnostic execution")

    # Sparse checkouts may omit unchanged linked files. Their tracked paths still
    # establish repository link existence without fetching large historical blobs.
    tracked = set(subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "HEAD"], cwd=repo, text=True).splitlines())
    known = tracked | set(manifest["files"]) | {
        "docs/thesis/evidence/local-support-r119/checksums.json",
        "docs/thesis/evidence/local-support-r119/validation.json"}
    for name in manifest["files"]:
        if not name.endswith(".md"):
            continue
        path = repo / name
        for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", path.read_text()):
            if target.startswith(("http:", "https:", "mailto:", "#")):
                continue
            target = target.split("#", 1)[0]
            resolved = (path.parent / target).resolve()
            need(resolved.is_relative_to(repo), "Local link escapes repository: " + target)
            relative = resolved.relative_to(repo).as_posix()
            tracked_directory = any(name.startswith(relative.rstrip("/") + "/") for name in known)
            need(relative in known or tracked_directory or resolved.exists(),
                 "Missing local link: " + relative)
            counts["local_markdown_links"] += 1

    report = {
        "schema": "local-support-r119-package-validation-v1",
        "passed": True,
        "checksums_sha256": digest(root / "checksums.json"),
        "checks": counts,
        "frozen_execution_sources_inputs_and_outputs_unchanged": True,
        "independent_retained_array_review_passed": True,
        "scope": "Publication integrity and recorded-phase/result consistency. The separate independent reviewer checks numerical decisions and scoring. Neither proves physical identity or generalization.",
        "new_model_forwards": 0,
        "new_optical_flow_calls": 0,
        "new_training_updates": 0,
    }
    if args.report:
        need(not args.report.exists(), "Preserve existing validation report")
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
