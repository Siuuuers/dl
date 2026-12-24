#!/usr/bin/env python3
"""Freeze six unreviewed whole photos, then optionally authenticate their bytes.

Selection reads source metadata only. Downloads remain outside the repository;
source annotations are retained verbatim and are not accepted TRAIN labels.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import urllib.request

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = "docs/thesis/evidence/real-sample-r131"
INTAKE = "docs/additional-frame-intake-2026-11-07.json"
R52 = "data/reviews/additional-fronts-2026-11-27-r52/manifest.json"
AUDIT = "docs/thesis/evidence/upstream-data-r130/audit.json"
TRAIN = "docs/thesis/evidence/training-labels-r113/training-inventory.json"
ORIGINAL = "data/manifest.json"
UPSTREAM = "9a6bf2432582af517d789c94eab2ac27e03a304b"
EXPECTED_IDS = ("frame_0035", "frame_0107", "frame_0166", "frame_0223", "frame_0287", "frame_0356")


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def repo_bytes(relative):
    path = ROOT / relative
    return path.read_bytes() if path.is_file() else subprocess.check_output(
        ["git", "show", "HEAD:" + relative], cwd=ROOT)


def fresh(path, value):
    raw = encoded(value)
    if path.exists():
        need(path.read_bytes() == raw, "Existing evidence differs: " + path.name)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
    return sha(raw)


def select():
    protocol_raw = repo_bytes(EVIDENCE + "/protocol.json")
    protocol = json.loads(protocol_raw)
    sources = {}
    for path, expected in protocol["source_sha256"].items():
        raw = repo_bytes(path)
        need(sha(raw) == expected, "Pinned source differs: " + path)
        sources[path] = json.loads(raw)
    intake, review, audit = sources[INTAKE], sources[R52], sources[AUDIT]
    need(intake["source"]["commit"] == UPSTREAM and intake["source"]["repository"] == "an94-doll/embedding_vision",
         "Upstream source differs")
    need(audit["observations"]["white_box_pose"]["all_320_image_and_label_sha256_pairs_identical_to_intake"],
         "R130 source equality check is absent")
    records = intake["reviewed320_records"]
    by_id = {Path(r["image"]).stem: r for r in records}
    excluded = sorted(f["image_id"] for f in review["frames"])
    need(len(records) == len(by_id) == 320 and len(excluded) == len(set(excluded)) == 12,
         "Source or reviewed inventory differs")
    need(set(excluded) <= set(by_id), "Reviewed IDs are absent from source")
    pool = sorted(set(by_id) - set(excluded), key=lambda identity: int(identity.split("_")[1]))
    need(len(pool) == 308 and all(re.fullmatch(r"frame_\d{4}", identity) for identity in pool),
         "Eligible pool differs")
    count = protocol["selection"]["sample_size"]
    positions = [(2 * j + 1) * len(pool) // (2 * count) for j in range(count)]
    selected = [pool[p] for p in positions]
    need(tuple(selected) == EXPECTED_IDS and selected == protocol["selection"]["selected_ids"],
         "Frozen rank selection differs")
    train = sources[TRAIN]
    dev = [r for r in sources[ORIGINAL]["records"] if r["split"] == "val"]
    need(len(train) == 142 and all(r["split"] == "train" for r in train) and len(dev) == 20,
         "Current image inventory differs")
    current = {split: {r["image_sha256"]: r["id"] for r in rows}
               for split, rows in (("train", train), ("dev", dev))}
    rows = []
    for position, identity in zip(positions, selected):
        record = by_id[identity]
        overlaps = {split: hashes.get(record["image_sha256"]) for split, hashes in current.items()}
        need(not any(overlaps.values()), "Selected original duplicates current TRAIN/DEV bytes")
        need((record["width"], record["height"]) == (1280, 720), "Source dimensions differ")
        rows.append({"image_id": identity, "eligible_pool_zero_based_rank": position,
            "image_sha256": record["image_sha256"], "source_label_sha256": record["label_sha256"],
            "source_image_path": record["source_image_path"], "source_label_path": record["source_label_path"],
            "image_url": "https://media.githubusercontent.com/media/an94-doll/embedding_vision/" + UPSTREAM + "/" + record["source_image_path"],
            "source_label_url": "https://raw.githubusercontent.com/an94-doll/embedding_vision/" + UPSTREAM + "/" + record["source_label_path"],
            "source_manifest_object_count_unreviewed": record["object_count"],
            "upstream_random_split": record["upstream_random_split"],
            "exact_current_image_sha256_matches": overlaps,
            "annotation_complete": False, "training_split": "unassigned"})
    selection = {"schema": "real-source-sample-r131-v1", "date": "2026-12-24",
        "protocol_sha256": sha(protocol_raw), "upstream_repository": intake["source"]["repository"],
        "upstream_commit": UPSTREAM, "source_sha256": protocol["source_sha256"],
        "selection_rule": protocol["selection"], "excluded_reviewed_ids": excluded,
        "eligible_pool_ids_in_rank_order": pool, "selected": rows,
        "verification": {"all_pinned_metadata_hashes_match": True,
            "all_12_reviewed_ids_excluded": True, "eligible_count": len(pool),
            "current_train_image_hashes_checked": 142, "current_dev_image_hashes_checked": 20,
            "selected_exact_train_image_duplicates": 0, "selected_exact_dev_image_duplicates": 0,
            "duplicate_check_scope": "Exact source bytes only. Shared scenes, sessions, crops, JPEG variants and independence remain unresolved."},
        "status": "Frozen source sample for whole-photo review; no accepted annotation or split assignment",
        "model_loads": 0, "model_forwards": 0, "optimizer_updates": 0}
    seal = fresh(ROOT / EVIDENCE / "selection.json", selection)
    print(json.dumps({"selection_sealed_sha256": seal, "selected_ids": selected}), flush=True)
    return selection, seal


def source_counts(raw):
    counts, noncanonical_unknown = Counter(), []
    rows = raw.decode().splitlines()
    for index, line in enumerate(rows, 1):
        values = list(map(float, line.split()))
        need(len(values) == 11 and values[0] == 0 and all(map(math.isfinite, values)), "Invalid source row")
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


def materialize(selection, seal, destination, download):
    need(not destination.resolve().is_relative_to(ROOT.resolve()), "Originals must remain outside the repository")
    rows = []
    for record in selection["selected"]:
        identity = record["image_id"]
        payloads = {}
        for kind, suffix, url_key, hash_key in (
            ("image", ".jpg", "image_url", "image_sha256"),
            ("source_label", ".txt", "source_label_url", "source_label_sha256")):
            path = destination / (identity + suffix)
            if not path.exists():
                need(download, "Missing authenticated input: " + path.name)
                with urllib.request.urlopen(record[url_key], timeout=45) as response:
                    raw = response.read()
                need(sha(raw) == record[hash_key], "Downloaded source differs: " + path.name)
                destination.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    stream.write(raw)
            raw = path.read_bytes()
            need(sha(raw) == record[hash_key], "Local source differs: " + path.name)
            payloads[kind] = raw
        with Image.open(io.BytesIO(payloads["image"])) as image:
            need(image.format == "JPEG" and image.size == (1280, 720), "Downloaded raster contract differs")
            image.load()
        counts = source_counts(payloads["source_label"])
        need(counts["rows"] == record["source_manifest_object_count_unreviewed"], "Source row count differs")
        rows.append({"image_id": identity, "image_filename": identity + ".jpg", "source_label_filename": identity + ".txt",
            "image_sha256": sha(payloads["image"]), "source_label_sha256": sha(payloads["source_label"]),
            "image_bytes": len(payloads["image"]), "source_label_bytes": len(payloads["source_label"]),
            "unreviewed_source_counts": counts})
        print(json.dumps({"authenticated_image": identity, "original_path": str(destination / (identity + ".jpg"))}), flush=True)
    result = {"schema": "real-source-materialization-r131-v1", "selection_sha256": seal,
        "builder_sha256": sha(Path(__file__).read_bytes()), "rows": rows,
        "original_and_label_hashes_match": True, "source_label_bytes_unchanged": True,
        "selection_before_source_payload_reads": True, "source_counts_are_unreviewed": True,
        "human_review_performed": False, "training_split_assigned": False,
        "model_loads": 0, "model_forwards": 0, "optimizer_updates": 0}
    fresh(ROOT / EVIDENCE / "materialization.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, help="Optional external directory for the exact six JPEG/TXT pairs")
    parser.add_argument("--download", action="store_true", help="Download only missing selected pinned files")
    args = parser.parse_args()
    need(not args.download or args.inputs is not None, "--download requires --inputs")
    selection, seal = select()
    if args.inputs is not None:
        materialize(selection, seal, args.inputs, args.download)


if __name__ == "__main__":
    main()
