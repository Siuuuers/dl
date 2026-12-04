#!/usr/bin/env python3
"""Authenticate existing R115 assignments for unchanged R116 images 8 and 58.

Only byte checks and inspection of retained arrays run. Torch and Ultralytics
imports are blocked. No assignment, model, criterion or gradient is evaluated.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.abc
import io
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True


class BlockModelRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "ultralytics"}:
            raise RuntimeError("Model runtime import forbidden in byte-identity audit")
        return None


sys.meta_path.insert(0, BlockModelRuntime())
import numpy as np

COMMIT = "628e8958cac06aecdba9029a102fa96dfc43eb4e"
BASE = "docs/thesis/evidence/model-diagnostics-r115/assignment/"
LOCAL = "docs/thesis/evidence/local-support-r119/"
IMAGES = ("new_000008", "new_000058")
ROLES = ("candidate", "reference")
CONDITIONS = ("native_pose", "single_corner_ciou")


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def arrdesc(a):
    return {"shape": list(a.shape), "dtype": str(a.dtype), "sha256": digest(np.ascontiguousarray(a).tobytes())}


def overlap(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    intersection = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod()
    union = np.maximum(a[2:] - a[:2], 0).prod() + np.maximum(b[2:] - b[:2], 0).prod() - intersection
    return float(intersection / union) if union > 0 else 0.0


def mapped(decoded, anchor):
    box = decoded[:4, anchor].copy()
    box[[1, 3]] -= np.float32(8)
    box[[0, 2]] = box[[0, 2]].clip(0, 1280)
    box[[1, 3]] = box[[1, 3]].clip(0, 720)
    points = decoded[5:, anchor].reshape(2, 3).copy()
    points[:, 1] -= np.float32(8)
    points[:, 0] = points[:, 0].clip(0, 1280)
    points[:, 1] = points[:, 1].clip(0, 720)
    return box, points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "return-dir", "images", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    need(not args.output.exists(), "Existing audit output preserved")
    producer = repo / "docs/thesis/evidence/thin-training-r120/receipt.json"
    producer_record = json.loads(producer.read_bytes())
    need(producer_record["actual_calls"]["model_forwards_completed"] == 14,
         "Complete R120 producer receipt required before this separate postexecution audit")
    sources = {}

    def git_bytes(relative):
        spec = COMMIT + ":" + relative
        value = subprocess.check_output(["git", "show", spec], cwd=repo)
        oid = subprocess.check_output(["git", "rev-parse", spec], cwd=repo).decode().strip()
        sources[relative] = {"commit": COMMIT, "git_blob": oid, "bytes": len(value), "sha256": digest(value)}
        return value

    legacy_bytes = {name: git_bytes(BASE + name) for name in (
        "protocol.json", "freeze.json", "cohort.json", "results.json", "saved-array-review.json",
        "assignment-arrays.npz", "all-reference-assignments.json.gz", "highlighted-probes.json.gz")}
    legacy = {name: json.loads(gzip.decompress(value) if name.endswith(".gz") else value)
              for name, value in legacy_bytes.items() if not name.endswith(".npz")}
    protocol, freeze, result, review = (legacy[n] for n in ("protocol.json", "freeze.json", "results.json", "saved-array-review.json"))
    need(digest(legacy_bytes["protocol.json"]) == freeze["protocol_sha256"] == result["protocol_sha256"] == review["protocol_sha256"],
         "R115 protocol binding differs")
    need(digest(legacy_bytes["cohort.json"]) == freeze["cohort_sha256"] == result["cohort_sha256"], "R115 cohort binding differs")
    need(result["status"] == "completed" and review["passed"] and review["results_sha256"] == digest(legacy_bytes["results.json"]),
         "R115 completion/review binding differs")
    for name, expected in result["artifacts"].items():
        need(digest(legacy_bytes[name]) == expected == review["artifact_sha256"][name], "R115 retained artifact differs: " + name)
    current = json.loads(git_bytes(LOCAL + "protocol.json"))
    current_inputs = json.loads(git_bytes(LOCAL + "input-audit/input-freeze.json"))
    current_cases = json.loads(git_bytes(LOCAL + "diagnostics/case-report.json"))
    manifest_path = repo / "data/reviews/fronts-2026-12-03-r116/manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    need(sha(manifest_path) == current["inputs"]["reference_files"][str(manifest_path.relative_to(repo))], "Current manifest differs from R119")
    original_path = args.return_dir / "evaluation/native-stage-arrays.npz"
    original_sha = sha(original_path)
    need(original_sha == protocol["sources"]["arrays"]["sha256"] == current_inputs["input_sha256"]["evidence"]["evaluation/native-stage-arrays.npz"],
         "R115/R119 raw-prediction bytes differ")
    need(protocol["model_metadata"]["candidate"]["checkpoint_sha256"] == current_inputs["model_sha256"], "Candidate checkpoint identity differs")
    rows = legacy["all-reference-assignments.json.gz"]
    indexed = {(r["role"], r["condition"], r["reference_id"]): r for r in rows}
    need(len(indexed) == len(rows) == 2664, "R115 record inventory differs")
    cases = {r["reference_id"]: r for r in current_cases["named_competitor_groups"]}
    report, checked_rows, checked_named, max_iou_error = {}, 0, 0, 0.0
    with np.load(io.BytesIO(legacy_bytes["assignment-arrays.npz"]), allow_pickle=False) as assigned, np.load(original_path, allow_pickle=False) as raw:
        for image in IMAGES:
            entry = manifest["files"][image]
            old_path = repo / "data/reviews/fronts-2026-12-03-r111/labels" / (image + ".txt")
            returned_path = args.return_dir / "references/r111/labels" / (image + ".txt")
            new_path = manifest_path.parent / entry["path"]
            old, returned, new = old_path.read_bytes(), returned_path.read_bytes(), new_path.read_bytes()
            need(old == returned == new, "Full competing label-file bytes changed: " + image)
            expected_label = protocol["sources"]["label/" + image]["sha256"]
            need(digest(new) == expected_label == entry["sha256"] == entry["parent_sha256"] ==
                 current["inputs"]["reference_files"][str(new_path.relative_to(repo))], "Label-source hash chain differs")
            image_path = args.images / (image + ".png")
            expected_image = protocol["sources"]["image/" + image]["sha256"]
            need(sha(image_path) == expected_image == entry["image_sha256"] == current["inputs"]["images"][image], "Source pixels differ")
            gold = []
            for line in new.decode().splitlines():
                v = list(map(float, line.split()))
                x, y, w, h = v[1:5]
                gold.append({"box": [(x-w/2)*1280, (y-h/2)*720, (x+w/2)*1280, (y+h/2)*720], "known": int(v[7] > 0) + int(v[10] > 0)})
            need(len(gold) == entry["rows"], "Reference count differs")
            image_report = {"full_competing_reference_count": len(gold), "label_sha256": expected_label,
                "r111_return_r111_repo_r116_label_bytes_identical": True, "image_sha256": expected_image,
                "saved_gt_boxes": arrdesc(assigned[image + "/gt_boxes"]),
                "saved_gt_keypoints": arrdesc(assigned[image + "/gt_keypoints"]), "roles": {}, "named_candidate_anchors": {}}
            for role in ROLES:
                decoded = raw[f"{role}/one2one/{image}/decoded"][0]
                role_report = {"raw_decoded": arrdesc(decoded), "conditions": {}}
                for condition in CONDITIONS:
                    prefix = f"{role}/{condition}/{image}/"
                    fg, owner, q = (assigned[prefix+k] for k in ("fg", "owner", "q"))
                    need(int(fg.sum()) == len(gold), "R115 positive count differs")
                    for gi, target in enumerate(gold):
                        identity = f"{image}/R{gi+1:03d}"
                        record = indexed[role, condition, identity]
                        need(record["known_corners"] == target["known"] and len(record["assigned"]) == 1, "R115 target record differs")
                        stored = record["assigned"][0]
                        anchor = stored["anchor"]
                        need(bool(fg[anchor]) and int(owner[anchor]) == gi and float(q[anchor]) == stored["quality_target"] and
                             float(decoded[4, anchor]) == stored["score"], "R115 owner/q/score record differs")
                        box, _ = mapped(decoded, anchor)
                        error = abs(overlap(box, target["box"]) - stored["clipped_reference_iou"])
                        need(error < 1e-12, "Inherited R115 IoU arithmetic bound exceeded")
                        max_iou_error = max(max_iou_error, error)
                        checked_rows += 1
                    checks = [r for r in result["native_numpy_checks"] if r["role"] == role and r["condition"] == condition and r["image"] == image]
                    need(len(checks) == 1 and checks[0]["foreground_and_owner_exact"] and checks[0]["center_and_final_masks_exact"], "Original R115 assignment parity missing")
                    role_report["conditions"][condition] = {"foreground": arrdesc(fg), "owner": arrdesc(owner), "q": arrdesc(q),
                        "original_R115_normalizer": checks[0]["target_score_sum_clamped"], "original_R115_native_numpy_check": checks[0]}
                image_report["roles"][role] = role_report
            named_id = image + ("/R001" if image == IMAGES[0] else "/R020")
            group = cases[named_id]
            gi = int(named_id.rsplit("R", 1)[1]) - 1
            need(group["known_corners"] == gold[gi]["known"], "Named reference known-corner count differs")
            decoded = raw[f"candidate/one2one/{image}/decoded"][0]
            image_report["named_reference_id"] = named_id
            image_report["named_reference_known_corners"] = gold[gi]["known"]
            for candidate in group["candidates"]:
                a = candidate["anchor_id"]
                box, points = mapped(decoded, a)
                need(candidate["confidence"] == float(decoded[4, a]) and candidate["bbox_xyxy"] == box.tolist() and
                     candidate["keypoints"] == points.tolist(), "R119 named prediction differs from R115 raw source")
                observed = {"score": float(decoded[4, a]), "box_xyxy": box.tolist(), "reference_iou": overlap(box, gold[gi]["box"]), "conditions": {}}
                need(abs(observed["reference_iou"] - candidate["iou_with_named_reference"]) < 1e-12, "Named R119 reference IoU differs")
                for condition in CONDITIONS:
                    p = f"candidate/{condition}/{image}/"
                    fg, owner, q = (assigned[p+k] for k in ("fg", "owner", "q"))
                    pair = np.flatnonzero((assigned[p+"pair_gt"] == gi) & (assigned[p+"pair_anchor"] == a))
                    need(len(pair) <= 1, "Duplicate sparse pair")
                    values = {"native_foreground": bool(fg[a]), "owner_reference": f"{image}/R{int(owner[a])+1:03d}" if fg[a] else None,
                        "q": float(q[a]), "eligible_for_named_reference": bool(len(pair))}
                    if len(pair):
                        s = int(pair[0])
                        values.update({key: float(assigned[p+key][s]) for key in ("ciou", "oks", "native_pair_quality", "pair_quality", "pair_alignment")})
                        values.update(initial_top7=bool(assigned[p+"pair_initial_top7"][s]), final_mask=bool(assigned[p+"pair_final_mask"][s]))
                    observed["conditions"][condition] = values
                image_report["named_candidate_anchors"][str(a)] = observed
                checked_named += 1
            image_report["named_reference_assignments"] = {condition: indexed["candidate", condition, named_id] for condition in CONDITIONS}
            report[image] = image_report
    need(checked_rows == 228 and checked_named == 5, "Bounded audit coverage differs")
    need(not any(n.split(".")[0] in {"torch", "ultralytics"} for n in sys.modules), "Model runtime was imported")
    out = {"schema": "r120-r115-unchanged-image-assignment-carryforward-v1", "status": "passed", "completed_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": COMMIT, "script_sha256": sha(__file__), "r120_completed_producer_receipt_sha256": sha(producer),
        "current_reference_manifest_sha256": sha(manifest_path), "raw_prediction_archive_sha256": original_sha,
        "sources": sources, "images": report, "checked_reference_role_condition_rows": checked_rows, "checked_named_R119_prediction_rows": checked_named,
        "max_retained_row_iou_error": max_iou_error, "model_loads": 0, "model_forwards": 0, "criterion_calls": 0,
        "native_assigner_calls": 0, "numpy_assigner_calls": 0, "gradient_calls": 0, "optimizer_updates": 0,
        "scope": "Existing R115 per-image q/ownership records remain applicable to the unchanged R116 labels and R119 raw predictions for images8/58. This is byte-identity carry-forward, not new assignment execution.",
        "limits": ["No all20-image aggregate R115 claim is carried forward; images53/88 have amended competing labels.",
            "This is saved EVAL-output, batch-one diagnostic assignment, not TRAIN supervision or historical optimizer state.",
            "The q target and assignment ownership do not measure shared-parameter gradients, learned ranking changes, recognition gain, or verified physical background."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(out, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: out[k] for k in ("status", "checked_reference_role_condition_rows", "checked_named_R119_prediction_rows", "max_retained_row_iou_error", "model_forwards", "native_assigner_calls")}, indent=2))


if __name__ == "__main__":
    main()
