"""Zero-forward fixed-threshold R140 failure-stage diagnostic.

Replays saved outputs and the unchanged R114/R129 evaluation functions. It
never imports or loads a model, changes a threshold, fits, or reads images.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--execution", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / "scripts"))
    from analyze_training_label_return_r114 import evaluate, ious, read, sha, stage_rows, need, _box_iou
    from analyze_weak_size_r129 import load_gold, primary
    from run_current_heads_r75 import mapped_records

    receipt = read(args.execution / "receipt.json")
    need(receipt["status"] == "completed" and receipt["failure"] is None, "Execution did not complete")
    filenames = ["plan.json", "results.json", "details.json.gz"] + [role + suffix for role in ("baseline", "candidate")
                for suffix in ("-arrays.npz", "-predictions.json.gz")]
    inputs = {}
    for name in filenames:
        path = args.execution / name
        need(sha(path) == receipt["output_sha256"][name], "Execution artifact differs: " + name)
        inputs[name] = sha(path)
    plan, reported = read(args.execution / "plan.json"), read(args.execution / "results.json")
    sources = {name: sha(args.repo / name) for name in (
        "scripts/analyze_training_label_return_r114.py", "scripts/analyze_weak_size_r129.py",
        "scripts/run_current_heads_r75.py", "scripts/run_one2one_background_r94.py",
        "scripts/run_corner_average_r58.py", "scripts/analyze_corner_suppression_r69.py",
        "scripts/evaluate_pose.py", "scripts/pose_scoring.py", "scripts/audit_reflection_return.py")}
    need(all(value == plan["source_sha256"][name] for name, value in sources.items()), "Evaluation sources changed")
    images = sorted(row["id"] for row in plan["dev"])
    gold = load_gold(args.evidence, images)
    original_details = read(args.execution / "details.json.gz")
    raw, stages, details, summaries = {}, {}, {}, {}
    for role in ("baseline", "candidate"):
        raw[role] = np.load(args.execution / (role + "-arrays.npz"), allow_pickle=False)
        stages[role] = {image: primary(raw[role], image, .25) for image in images}
        need(stages[role] == read(args.execution / (role + "-predictions.json.gz")), "Saved final predictions differ")
        summaries[role], details[role] = evaluate(gold,
            {image: stage["predictions"] for image, stage in stages[role].items()},
            {image: stage["final_anchor_ids"] for image, stage in stages[role].items()})
        need(summaries[role] == reported["measurements"][role] and details[role] == original_details[role],
             "Independent complete matching replay differs")
    cases = {role: {case["reference_id"]: case for case in value["cases"]} for role, value in details.items()}
    misses = {role: {identity for identity, case in value.items() if not case["detected"]} for role, value in cases.items()}
    union = sorted(misses["baseline"] | misses["candidate"])
    need(len(union) == 8 and sorted(misses["candidate"] - misses["baseline"]) == ["new_000009/R057"], "Unexpected miss union")
    rows, same_anchor = [], []
    for identity in union:
        image, label = identity.split("/")
        target = gold[image][int(label[1:]) - 1]
        row = {"reference_id": identity, "reference_box": target["bbox_xyxy"],
               "known_corners": sum(point[2] == 2 for point in target["keypoints"]), "roles": {}}
        baseline_matched_anchor = cases["baseline"][identity]["anchor"]
        for role in ("baseline", "candidate"):
            prefix = "candidate/one2one/" + image
            decoded = raw[role][prefix + "/decoded"]
            values = decoded[0]
            boxes = values[:4].T.copy()
            # Same inverse letterbox and clipping used by R114.stage_audit.
            boxes[:, [1, 3]] -= np.float32(8)
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, 1280)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, 720)
            pool = raw[role][prefix + "/pool_anchor_ids"].tolist()
            independent = mapped_records(stage_rows(decoded, np.asarray(pool)))
            need(np.array_equal(boxes[pool], np.asarray([r["bbox_xyxy"] for r in independent], dtype=np.float32)),
                 "Dense vector mapping differs from unchanged native record mapping")
            overlaps = ious(boxes, target["bbox_xyxy"])
            eligible = np.flatnonzero(overlaps >= .5)
            above = [int(anchor) for anchor in eligible if values[4, anchor] > .25]
            pooled = [anchor for anchor in above if anchor in pool]
            final_ids = stages[role][image]["final_anchor_ids"]
            final = [anchor for anchor in pooled if anchor in final_ids]
            case = cases[role][identity]
            stage = ("matched" if case["detected"] else "no_eligible_geometry" if not len(eligible)
                     else "score" if not above else "top300" if not pooled
                     else "postclip_suppression" if not final else "matching_competition")
            best = int(eligible[np.argmax(values[4, eligible])]) if len(eligible) else None
            max_iou = int(np.argmax(overlaps))

            def anchor_record(anchor):
                return {"anchor": int(anchor), "score": float(values[4, anchor]),
                        "target_iou": float(overlaps[anchor]), "box": boxes[anchor].tolist(),
                        "eligible_geometry": bool(overlaps[anchor] >= .5),
                        "above_fixed_score": bool(values[4, anchor] > .25),
                        "in_native_top300": anchor in pool, "in_final_output": anchor in final_ids}

            if best is not None:
                need(abs(_box_iou(boxes[best].tolist(), target["bbox_xyxy"]) - overlaps[best]) < 1e-12,
                     "Vector/scalar IoU differs")
            row["roles"][role] = {"detected": case["detected"], "matched_anchor": case["anchor"],
                "earliest_failure": stage, "dense_anchors": len(values[4]),
                "eligible_dense_count": int(len(eligible)), "eligible_above_score_count": len(above),
                "eligible_top300_regardless_score_count": sum(int(a) in pool for a in eligible),
                "eligible_above_score_top300_count": len(pooled), "eligible_final_count": len(final),
                "eligible_above_score_anchors": above, "eligible_final_anchors": final,
                "best_eligible": anchor_record(best) if best is not None else None,
                "maximum_iou_anchor": anchor_record(max_iou)}
            if baseline_matched_anchor is not None:
                same_anchor.append({"reference_id": identity, "role": role,
                                    **anchor_record(baseline_matched_anchor)})
        rows.append(row)

    extras = {role: {(r["image"], r["anchor"]): r for r in detail["unmatched"]} for role, detail in details.items()}
    old, new = set(extras["baseline"]), set(extras["candidate"])
    extras_result = {"comparison_unit": "(image, dense output anchor index); output position, not physical identity",
                     "baseline": len(old), "candidate": len(new), "shared_output_positions": len(old & new),
                     "removed_output_positions": len(old - new), "new_output_positions": len(new - old),
                     "baseline_categories": dict(Counter(r["category"] for r in extras["baseline"].values())),
                     "candidate_categories": dict(Counter(r["category"] for r in extras["candidate"].values()))}
    for label, keys in (("shared", old & new), ("removed", old - new), ("new", new - old)):
        result = []
        for image, anchor in sorted(keys):
            item = {"image": image, "anchor": anchor}
            for role in ("baseline", "candidate"):
                extra = extras[role].get((image, anchor))
                item[role] = {"is_extra": extra is not None,
                              "extra_category": extra["category"] if extra is not None else None,
                              "same_output_position_score": float(raw[role]["candidate/one2one/" + image + "/decoded"][0, 4, anchor]),
                              "in_final_output": anchor in stages[role][image]["final_anchor_ids"],
                              "matched_reference_ids": sorted(identity for identity, case in cases[role].items()
                                  if case["image"] == image and case["anchor"] == anchor)}
            result.append(item)
        extras_result[label] = result
    result = {"schema": "r140-zero-forward-failure-diagnostic-v1", "status": "pass", "model_forwards": 0,
              "optimizer_updates": 0, "threshold_sweep": False, "score_rule": "strictly > 0.25",
              "box_match_iou": .5, "dense_mapping": "R114 inverse LetterBox y-8; clip to 1280x720; pool cross-check via R75 mapped_records",
              "input_sha256": inputs, "execution_receipt_sha256": sha(args.execution / "receipt.json"),
              "reference_manifest_sha256": sha(args.evidence / "references/r116/manifest.json"),
              "source_sha256": sources, "diagnostic_source_sha256": sha(Path(__file__)),
              "complete_matching_reproduced": True, "baseline_misses": sorted(misses["baseline"]),
              "candidate_misses": sorted(misses["candidate"]), "recoveries": sorted(misses["baseline"] - misses["candidate"]),
              "new_losses": sorted(misses["candidate"] - misses["baseline"]), "union_miss_cases": rows,
              "new_loss_baseline_matched_output_position": same_anchor, "extras_output_position_comparison": extras_result,
              "scope": "Descriptive saved-output attribution, not causal proof about individual BN layers or a fitted remedy."}
    for value in raw.values():
        value.close()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "failure-diagnostic.json"
    encoded = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if path.exists():
        need(path.read_bytes() == encoded, "Existing diagnostic differs; preserve it")
    else:
        path.write_bytes(encoded)
    print(json.dumps({"output": str(path), "new_loss_same_anchor": same_anchor,
                      "case_stages": [{"reference_id": r["reference_id"], **{role: {
                          "stage": v["earliest_failure"], "eligible": v["eligible_dense_count"],
                          "best_score": v["best_eligible"]["score"] if v["best_eligible"] else None}
                          for role, v in r["roles"].items()}} for r in rows],
                      "extras": {k: v for k, v in extras_result.items() if k not in ("shared", "removed", "new")}}, indent=2))


if __name__ == "__main__":
    main()
