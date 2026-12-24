#!/usr/bin/env python3
"""Zero-forward TRAIN oracle geometry audit; never changes labels or predictions."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from zipfile import ZipFile

sys.dont_write_bytecode = True
from evaluate_pose import parse_pose_labels

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "docs/thesis/evidence/local-size-r129/train-protocol.json"
PROTOCOL_SHA = "22637f801a26d18bdc6fe0c5c05a045fbb282420db9b772a518319e3887a2121"
DIMENSIONS = ("width", "height")
METHODS = ("whole_image", "local")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    value = path.read_bytes()
    need(digest(value) == expected, "Input hash differs: " + path.name)
    return value


def stats(values):
    values = sorted(values)
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None, "max": None}
    need(all(math.isfinite(v) for v in values), "Nonfinite measurement")
    return {"n": len(values), "mean": statistics.mean(values),
            "median": statistics.median(values),
            "p95": values[math.ceil(.95 * len(values)) - 1], "max": values[-1]}


def errors(estimate, reference):
    ratio = estimate / reference
    return {"signed_log_ratio": math.log(ratio), "absolute_log_ratio": abs(math.log(ratio)),
            "signed_relative_error": ratio - 1, "absolute_relative_error": abs(ratio - 1)}


def objects(image, labels):
    rows = []
    for index, label in enumerate(labels):
        x0, y0, x1, y1 = label["bbox_xyxy"]
        rows.append({"id": f"{image}/R{index + 1:03d}", "image": image, "row_index": index,
                     "known_corners": sum(p[2] == 2 for p in label["keypoints"]),
                     "box_xyxy": label["bbox_xyxy"], "center_xy": [(x0 + x1) / 2, (y0 + y1) / 2],
                     "width": x1 - x0, "height": y1 - y0})
    return rows


def estimate(query, donors):
    result = {"donor_ids": [d["id"] for d in donors], "donor_count": len(donors)}
    result["center_distances_px"] = [math.dist(query["center_xy"], d["center_xy"]) for d in donors]
    for dimension in DIMENSIONS:
        values = [d[dimension] for d in donors]
        median = statistics.median(values)
        mad = statistics.median(abs(v - median) for v in values)
        result[dimension] = {"estimate_px": median, "donor_mad_px": mad,
                             "donor_relative_mad": mad / median,
                             **errors(median, query[dimension])}
    return result


def image_audit(image, rows, spec):
    candidates = [row for row in rows if row["known_corners"] == 2]
    output = []
    for query in rows:
        donors = [row for row in candidates if row["id"] != query["id"]]
        result = {**query, "eligible_donor_count": len(donors),
                  "status": "available" if len(donors) >= spec["minimum_donors"] else "insufficient_donors"}
        if result["status"] == "available":
            nearest = sorted(donors, key=lambda d: (math.dist(query["center_xy"], d["center_xy"]), d["row_index"]))
            result["whole_image"] = estimate(query, donors)
            result["local"] = estimate(query, nearest[:spec["local_maximum_donors"]])
        else:
            result.update(whole_image=None, local=None)
        output.append(result)
    counts = Counter(row["known_corners"] for row in rows)
    return output, {"image": image, "fronts": len(rows), "empty": not rows,
                    "two_known_donor_candidates": len(candidates),
                    "fronts_by_known_corners": {str(k): counts[k] for k in range(3)},
                    "queries_available": sum(row["status"] == "available" for row in output),
                    "queries_abstained": sum(row["status"] == "insufficient_donors" for row in output)}


def summarize(rows):
    output = {}
    metric_names = ("signed_log_ratio", "absolute_log_ratio", "signed_relative_error", "absolute_relative_error")
    for cohort in ("all", "0", "1", "2"):
        group = [r for r in rows if cohort == "all" or str(r["known_corners"]) == cohort]
        available = [r for r in group if r["status"] == "available"]
        result = {"queries": len(group), "available": len(available), "abstained": len(group) - len(available)}
        for method in METHODS:
            result[method] = {dimension: {name: stats([r[method][dimension][name] for r in available])
                                          for name in (*metric_names, "donor_relative_mad")}
                              for dimension in DIMENSIONS}
        result["paired_local_minus_whole_image"] = {}
        for dimension in DIMENSIONS:
            result["paired_local_minus_whole_image"][dimension] = {}
            for metric in ("absolute_log_ratio", "absolute_relative_error"):
                deltas = [r["local"][dimension][metric] - r["whole_image"][dimension][metric] for r in available]
                result["paired_local_minus_whole_image"][dimension][metric] = {
                    **stats(deltas), "local_lower": sum(v < 0 for v in deltas),
                    "local_higher": sum(v > 0 for v in deltas), "exact_ties": sum(v == 0 for v in deltas)}
        output[cohort] = result
    return output


def self_check(spec):
    def fixture(index, x, width=10, known=2):
        return {"id": f"fixture/R{index:03d}", "image": "fixture", "row_index": index,
                "known_corners": known, "box_xyxy": [x - width / 2, 0, x + width / 2, 10],
                "center_xy": [x, 5], "width": width, "height": 10}
    rows = [fixture(i, i * 10) for i in range(3)]
    audit, _ = image_audit("fixture", rows, spec)
    need(all(r["eligible_donor_count"] == 2 and r["local"] is None and r["whole_image"] is None for r in audit),
         "Query exclusion or no-fallback check failed")
    rows = [fixture(0, 0, known=0), *[fixture(i, i * 10, width=i * 10) for i in range(1, 7)],
            fixture(7, 1, width=1000, known=1)]
    audit, _ = image_audit("fixture", rows, spec)
    query = audit[0]
    need(query["local"]["donor_ids"] == [f"fixture/R{i:03d}" for i in range(1, 6)]
         and query["whole_image"]["donor_count"] == 6 and query["local"]["width"]["estimate_px"] == 30,
         "Nearest-five, donor eligibility, or whole-image check failed")
    need(all(r["id"] not in r[m]["donor_ids"] for r in audit if r["status"] == "available" for m in METHODS),
         "Leave-one-out identity check failed")
    tied = [fixture(0, 0, known=0), fixture(2, -1), fixture(1, 1), fixture(3, 2)]
    tied_rows, _ = image_audit("fixture", tied, spec)
    need(tied_rows[0]["local"]["donor_ids"][:2] == ["fixture/R001", "fixture/R002"], "Distance tie-break changed")
    empty, empty_image = image_audit("empty", [], spec)
    need(empty == [] and empty_image["empty"] and empty_image["queries_available"] == 0, "Empty image lost")
    need(errors(20, 10)["signed_log_ratio"] == math.log(2) and errors(5, 10)["signed_relative_error"] == -.5,
         "Error direction or denominator changed")
    return {"leave_one_out_and_no_fallback": True, "nearest_five_and_donor_visibility": True,
            "distance_tie_break": True, "empty_image_retention": True, "error_direction_and_scale": True}


def load_train(repo, evidence, protocol):
    source = protocol["source"]
    public = checked(repo / source["public_archive"], source["public_archive_sha256"])
    import io
    with ZipFile(io.BytesIO(public)) as archive:
        staging_bytes = archive.read(source["staging_member"])
    need(digest(staging_bytes) == source["staging_sha256"], "Public staging identity differs")
    need(checked(evidence / "staging.json", source["staging_sha256"]) == staging_bytes, "Full and public staging differ")
    staging = json.loads(staging_bytes)
    need(staging["source"] == source["execution_source_commit"] and staging["experiment"] == "training-rotation-r127"
         and staging["treatment"]["training_overlay_sha256"] == source["label_overlay_sha256"], "Training provenance differs")
    need(staging["roles"]["candidate"] == staging["roles"]["reference"], "Rotation arms have different source labels")
    entries = [r for r in staging["roles"][source["role"]] if r["split"] == source["split"]]
    need(len(entries) == len({r["id"] for r in entries}) == source["expected_counts"]["images"], "TRAIN membership differs")
    images, inventory = {}, []
    for entry in entries:
        relative = Path(source["label_root"]) / entry["label"]
        need(not relative.is_absolute() and ".." not in relative.parts, "Unsafe staged label path")
        data = checked(evidence / relative, entry["label_sha256"])
        labels = parse_pose_labels(data.decode(), *source["image_size_wh"], entry["id"])
        images[entry["id"]] = objects(entry["id"], labels)
        inventory.append({"image": entry["id"], "split": entry["split"],
                          "staged_label": relative.as_posix(), "label_sha256": entry["label_sha256"],
                          "image_sha256_from_staging": entry["image_sha256"], "label_source": entry["label_source"],
                          "source_kind": entry["source_kind"], "fronts": len(labels)})
    flat = [r for rows in images.values() for r in rows]
    counts = Counter(r["known_corners"] for r in flat)
    census = {"images": len(images), "fronts": len(flat), "known_corners": sum(k * v for k, v in counts.items()),
              "unknown_corner_slots": sum((2 - k) * v for k, v in counts.items()),
              "empty_images": sum(not rows for rows in images.values()),
              "fronts_by_known_corners": {str(k): counts[k] for k in range(3)}}
    need(census == source["expected_counts"], "Authenticated TRAIN census differs")
    return images, inventory, census


def save(path, value):
    need(not path.exists(), "Existing output preserved: " + path.name)
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/thesis/evidence/local-size-r129")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(checked(ROOT / PROTOCOL, PROTOCOL_SHA))
    checks = self_check(protocol["donors"])
    if args.self_check:
        print(json.dumps({"protocol_sha256": PROTOCOL_SHA, "checks": checks}, sort_keys=True))
        return
    need(args.evidence is not None, "Supply the authenticated extracted R127 evidence directory")
    images, inventory, census = load_train(ROOT, args.evidence.resolve(), protocol)
    rows, per_image = [], []
    for image, targets in sorted(images.items()):
        result, image_result = image_audit(image, targets, protocol["donors"])
        rows.extend(result)
        per_image.append(image_result)
    need(len(rows) == len({r["id"] for r in rows}) == census["fronts"], "Query accounting differs")
    need(sum(r["queries_available"] + r["queries_abstained"] for r in per_image) == len(rows), "Image accounting differs")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    names = ("train-inputs.json", "train-instances.json.gz", "train-results.json", "train-validation.json")
    need(not any((output / n).exists() for n in names), "Existing measurement outputs preserved")
    save(output / names[0], {"schema": "local-size-r129-train-inputs-v1", "protocol_sha256": PROTOCOL_SHA,
                            "source": protocol["source"], "images": inventory})
    save(output / names[1], {"schema": "local-size-r129-train-instances-v1", "rows": rows})
    result = {"schema": "local-size-r129-train-results-v1", "protocol_sha256": PROTOCOL_SHA,
              "script_sha256": digest(Path(__file__).read_bytes()), "scope": protocol["scope"],
              "census": census, "cohorts": summarize(rows), "per_image": per_image,
              "empty_image_ids": [r["image"] for r in per_image if r["empty"]],
              "images_with_abstentions": [r["image"] for r in per_image if r["queries_abstained"]],
              "constraints": protocol["constraints"]}
    save(output / names[2], result)
    save(output / names[3], {"schema": "local-size-r129-train-validation-v1", "protocol_sha256": PROTOCOL_SHA,
                            "checks": checks, "all_train_label_hashes_verified": len(inventory),
                            "query_accounting_verified": len(rows), "image_accounting_verified": len(per_image),
                            "model_forwards": 0, "optimizer_updates": 0, "pixels_reread": False,
                            "outputs_sha256": {n: digest((output / n).read_bytes()) for n in names[:3]}})
    print(json.dumps({"census": census, "cohort_coverage": {k: {n: v[n] for n in ("queries", "available", "abstained")}
                      for k, v in result["cohorts"].items()}, "new_model_forwards": 0}, sort_keys=True))


if __name__ == "__main__":
    main()
