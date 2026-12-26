#!/usr/bin/env python3
"""Authenticate source labels and select six whole photographs for review.

Reads no image pixels or detector outcomes. Source annotations remain untouched.
The single JSON output contains every source disposition and the fixed selection.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess

PROTOCOL = "docs/thesis/evidence/research-direction-r137/review-protocol.json"
INTAKE = "docs/additional-frame-intake-2026-11-07.json"
REVIEW = "data/reviews/additional-fronts-2026-11-27-r52/manifest.json"
SAMPLE = "docs/thesis/evidence/real-sample-r131/selection.json"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def repo_bytes(root, commit, relative):
    path = root / relative
    return path.read_bytes() if path.is_file() else subprocess.check_output(
        ["git", "show", commit + ":" + relative], cwd=root)


def source_counts(raw):
    """Preserve the source_counts contract of prepare_real_sample_r131.py."""
    counts, noncanonical_unknown = Counter(), []
    rows = raw.decode().splitlines()
    for index, line in enumerate(rows, 1):
        values = list(map(float, line.split()))
        need(len(values) == 11 and values[0] == 0 and all(map(math.isfinite, values)),
             "Invalid source row")
        need(all(0 <= v <= 1 for v in values[1:5]) and values[3] > 0 and values[4] > 0,
             "Invalid normalized source box")
        known = 0
        for offset in (5, 8):
            x, y, visibility = values[offset:offset + 3]
            need(visibility in (0, 2), "Unexpected source visibility")
            need(0 <= x <= 1 and 0 <= y <= 1, "Source corner coordinate outside normalized image")
            if visibility == 2:
                known += 1
            elif x != 0 or y != 0:
                noncanonical_unknown.append({"source_row": index, "slot": 0 if offset == 5 else 1})
        counts[str(known)] += 1
    return {"rows": len(rows), "known_corner_groups": {str(i): counts[str(i)] for i in range(3)},
            "noncanonical_unknown_slots": noncanonical_unknown,
            "semantic_review_performed": False, "accepted_training_rows": 0}


def number(identity):
    need(re.fullmatch(r"frame_\d{4}", identity), "Unexpected source identity: " + identity)
    return int(identity.split("_")[1])


def prepare(repo, source_root):
    protocol_raw = (repo / PROTOCOL).read_bytes()
    protocol = json.loads(protocol_raw)
    need(protocol["schema"] == "r137-review-priority-protocol-v1", "Unexpected protocol")
    need(protocol["selection"]["sample_size"] == 6, "Protocol sample size differs")
    need(set(protocol["source_sha256"]) == {INTAKE, REVIEW, SAMPLE}, "Protocol sources differ")
    commit = protocol["source_commit"]
    need(re.fullmatch(r"[0-9a-f]{40}", commit), "Invalid source commit")
    sources = {}
    for relative, expected in protocol["source_sha256"].items():
        raw = repo_bytes(repo, commit, relative)
        need(sha(raw) == expected, "Pinned source differs: " + relative)
        sources[relative] = json.loads(raw)
    intake, review, sample = (sources[p] for p in (INTAKE, REVIEW, SAMPLE))
    need(intake["source"]["commit"] == protocol["upstream_commit"], "Upstream commit differs")
    need(intake["source"]["repository"] == "an94-doll/embedding_vision", "Upstream repository differs")
    reviewed = {row["image_id"]: row for row in review["frames"]}
    sampled_ids = [row["image_id"] for row in sample["selected"]]
    need(len(review["frames"]) == len(reviewed) == 12, "Prior review inventory differs")
    need(len(sampled_ids) == len(set(sampled_ids)) == 6, "Prior sample inventory differs")
    need(set(sample["excluded_reviewed_ids"]) == set(reviewed), "Prior exclusion inventory differs")
    need(set(reviewed).isdisjoint(sampled_ids), "Prior review groups overlap")
    excluded = set(reviewed) | set(sampled_ids)
    originals = intake["reviewed320_records"]
    by_id = {PurePosixPath(row["image"]).stem: row for row in originals}
    need(len(originals) == len(by_id) == 320 and excluded <= set(by_id), "Source inventory differs")
    source_root = source_root.resolve()
    census, totals = [], Counter()
    for identity in sorted(by_id, key=number):
        original = by_id[identity]
        relative = PurePosixPath(original["source_label_path"])
        need(not relative.is_absolute() and ".." not in relative.parts and relative.stem == identity,
             "Unsafe or mismatched source label path")
        path = (source_root / relative).resolve()
        need(path.is_relative_to(source_root), "Source label resolves outside source root")
        raw = path.read_bytes()
        need(sha(raw) == original["label_sha256"], "Source label differs: " + identity)
        counts = source_counts(raw)
        need(counts["rows"] == original["object_count"], "Source row count differs: " + identity)
        totals.update(counts["known_corner_groups"])
        partial = counts["known_corner_groups"]["0"] + counts["known_corner_groups"]["1"]
        disposition = ("excluded_prior_r52_review" if identity in reviewed else
                       "excluded_prior_r131_sample" if identity in sampled_ids else "eligible_unreviewed_pool")
        census.append({"image_id": identity, "source_image_path": original["source_image_path"],
            "source_label_path": str(relative), "image_sha256": original["image_sha256"],
            "source_label_sha256": sha(raw), "source_label_bytes": len(raw),
            "upstream_random_split": original["upstream_random_split"],
            "unreviewed_source_counts": counts, "incomplete_corner_rows": partial,
            "incomplete_corner_fraction": partial / counts["rows"] if counts["rows"] else None,
            "review_disposition": disposition, "eligible_pool_zero_based_rank": None,
            "r52_source_disposition": {k: v for k, v in reviewed.get(identity, {}).items()
                                       if k not in {"rows", "source_image_sha256", "image_id"}} or None})
    aggregate = {"images": len(census), "labels": len(census), "objects": sum(totals.values()),
        "both_visible_objects": totals["2"], "one_missing_objects": totals["1"],
        "both_missing_objects": totals["0"], "visibility_2.0": totals["1"] + 2 * totals["2"],
        "visibility_0.0": totals["1"] + 2 * totals["0"]}
    expected = intake["payload_verification"]["counts"]
    need(all(aggregate[k] == expected[k] for k in aggregate), "Source cohort aggregate differs")
    eligible = [row for row in census if row["image_id"] not in excluded]
    need(len(eligible) == 302, "Eligible pool count differs")
    for rank, row in enumerate(eligible):
        row["eligible_pool_zero_based_rank"] = rank
    selected, strata = [], []
    for j in range(6):
        start, stop = j * len(eligible) // 6, (j + 1) * len(eligible) // 6
        members = eligible[start:stop]
        maximum = max(row["incomplete_corner_rows"] for row in members)
        tied = [row for row in members if row["incomplete_corner_rows"] == maximum]
        chosen = tied[0]
        stratum = {"stratum_zero_based": j, "start_rank_inclusive": start, "stop_rank_exclusive": stop,
            "eligible_images": len(members), "maximum_incomplete_corner_rows": maximum,
            "tied_image_ids_in_numeric_order": [row["image_id"] for row in tied],
            "selected_image_id": chosen["image_id"]}
        strata.append(stratum)
        selected.append({**chosen, "selection_stratum": stratum,
                         "training_split": "unassigned", "semantic_review_performed": False})
    return {"schema": "r137-source-review-priority-v1", "protocol_sha256": sha(protocol_raw),
        "protocol_frozen_at_utc": protocol["frozen_at_utc"], "source_commit": commit,
        "upstream_commit": protocol["upstream_commit"], "source_sha256": protocol["source_sha256"],
        "selector_sha256": sha(Path(__file__).read_bytes()), "source_counts_are_unreviewed": True,
        "source_aggregate": aggregate, "all_source_hashes_and_counts_verified": True,
        "excluded_r52_ids": sorted(reviewed, key=number),
        "excluded_r131_ids": sorted(sampled_ids, key=number), "eligible_images": len(eligible),
        "census": census, "strata": strata, "selected": selected,
        "interpretation_limits": protocol["interpretation_limits"],
        "work": {"source_labels_read": 320, "image_pixels_read": 0, "model_loads": 0,
                 "model_forwards": 0, "fits": 0, "optimizer_updates": 0,
                 "accepted_label_edits": 0, "training_admissions": 0},
        "status": "Whole-photograph review priority only; no semantic review or recognition result"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True, help="Root containing upstream source_label_path files")
    parser.add_argument("--output", type=Path, required=True, help="Immutable JSON census and selection file")
    args = parser.parse_args()
    result = prepare(args.repo_root.resolve(), args.source_root)
    raw = encoded(result)
    if args.output.exists():
        need(args.output.read_bytes() == raw, "Existing output differs; refusing replacement")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            stream.write(raw)
    print(json.dumps({"output": str(args.output.resolve()), "sha256": sha(raw),
                      "selected_ids": [row["image_id"] for row in result["selected"]]}))


if __name__ == "__main__":
    main()
