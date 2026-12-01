#!/usr/bin/env python3
"""Replay three marked boundaries and all four-row exclusion subsets.

The only exported reference change is the three reviewed x boundaries. All
exclusions and the nonpositive-area output filter are counterfactual diagnostics.
No model forward pass, training update, threshold search or promotion is run.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.dont_write_bytecode = True
from compare_main_recipes_r97 import counts, source_bytes, source_json
from evaluate_pose import parse_pose_labels
from profile_returned_failures_r100 import independent_match, ious
from review_annotations_r101 import load_outputs, write, set_field, fresh_case
from run_corner_average_r58 import report, clipped_prediction_indices

ROOT = Path(__file__).resolve().parents[1]
PARENT = "data/reviews/fronts-2026-12-01-r101"
REFERENCE = "data/reviews/fronts-2026-12-01-r102"
EVIDENCE = "docs/thesis/evidence/annotation-inclusion-r102"
PARENT_EVIDENCE = "docs/thesis/evidence/annotation-review-r101"
PARENT_COMMIT = "f6662dab095d05a85e5d73772444358d587edd97"
REQUESTED = ("new_000008/R001", "new_000010/R034", "new_000053/R022", "new_000055/R023")
W, H = 1280, 720


def digest(data):
    return hashlib.sha256(data).hexdigest()


def make_reference(feedback_root):
    mapping = source_json(EVIDENCE + "/mark-mapping.json")
    parent = source_json(PARENT + "/manifest.json")
    edits = mapping["amendments"] if "amendments" in mapping else mapping["cases"]
    before, after, files, amendments = {}, {}, {}, []
    for image, record in sorted(parent["files"].items()):
        original = source_bytes(PARENT + "/labels/" + image + ".txt")
        assert digest(original) == record["sha256"]
        before[image] = parse_pose_labels(original.decode(), W, H, image)
        lines = original.decode().splitlines(keepends=True)
        selected = [e for e in edits if e["image"] == image]
        for edit in selected:
            rid = edit["reference_id"].split("/")[-1]
            gi = int(rid[1:]) - 1
            old = before[image][gi]
            assert old == {k: v for k, v in edit["old"].items() if k != "id"}
            assert set(edit["fields"]) <= {"bbox.0", "bbox.2"}
            new = deepcopy(old)
            for field, value in edit["fields"].items():
                set_field(new, field, value)
            x1, _, x2, _ = new["bbox_xyxy"]
            tokens = lines[gi].strip().split()
            # Only normalized x-centre and width change. Preserve every y and
            # keypoint token, including unknown coordinates and visibility.
            tokens[1] = f"{(x1+x2)/(2*W):.12f}"
            tokens[3] = f"{(x2-x1)/W:.12f}"
            lines[gi] = " ".join(tokens) + "\n"
            attachment = feedback_root / edit["attachment"]
            if not attachment.is_file():
                attachment = feedback_root / f"user-marked-{image}-{rid}.jpg"
            assert digest(attachment.read_bytes()) == edit["attachment_sha256"]
            dest = ROOT / EVIDENCE / f"user-marked-{image}-{rid}.jpg"
            if attachment.resolve() != dest.resolve():
                shutil.copyfile(attachment, dest)
            amendments.append({"image": image, "reference_id": rid, "fields": edit["fields"],
                               "before": old, "after_requested": new,
                               "feedback_path": str(dest.relative_to(ROOT)),
                               "feedback_sha256": edit["attachment_sha256"],
                               "coordinate_sensitivity_px": 2})
        content = "".join(lines).encode() if selected else original
        path = ROOT / REFERENCE / "labels" / (image + ".txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        after[image] = parse_pose_labels(content.decode(), W, H, image)
        assert len(before[image]) == len(after[image])
        changes = {int(e["reference_id"].split("/")[-1][1:])-1 for e in selected}
        for gi, (old, new) in enumerate(zip(before[image], after[image])):
            if gi not in changes:
                assert old == new and lines[gi] == original.decode().splitlines(keepends=True)[gi]
            else:
                assert old["keypoints"] == new["keypoints"]
                assert old["bbox_xyxy"][1::2] == new["bbox_xyxy"][1::2]
        for edit in amendments:
            if edit["image"] != image:
                continue
            new = after[image][int(edit["reference_id"][1:])-1]
            edit["after"] = new
            assert all(abs(a-b) < 2e-8 for a, b in zip(new["bbox_xyxy"], edit["after_requested"]["bbox_xyxy"]))
            assert new["bbox_xyxy"][0] < new["bbox_xyxy"][2]
        files[image] = {"path": "labels/"+image+".txt", "bytes": len(content), "rows": len(after[image]),
                        "sha256": digest(content), "parent_sha256": digest(original),
                        "image_sha256": record["image_sha256"], "changed_rows": sorted(i+1 for i in changes)}
    groups = Counter(sum(p[2] == 2 for p in g["keypoints"]) for rows in after.values() for g in rows)
    assert groups == {0: 17, 1: 58, 2: 583}
    manifest = {"schema": "visible-front-reference-r102-v1", "reference": "r102", "parent": PARENT,
                "development_only": True, "evaluation_only": True, "training_labels_modified": False,
                "inclusion_changes": [], "expected_counts": {"images": 20, "fronts": 658,
                    "changed_images": 3, "changed_fronts": 3, "known_corners": 1224,
                    "complete_pairs": 583, "known_corner_groups": dict(groups)},
                "files": files, "amendments": amendments,
                "limits": ["All reference identities remain stable. No exclusion scenario is exported as labels.",
                           "Two-pixel perturbations are a transfer-sensitivity envelope, not a confidence interval.",
                           "All unmarked fields and both earlier references remain unchanged."]}
    write(ROOT / REFERENCE / "manifest.json", manifest)
    return before, after, manifest


def reference_ids(refs):
    return {image: [f"R{i+1:03d}" for i in range(len(rows))] for image, rows in refs.items()}


def prediction_ids(outputs):
    return {image: list(range(len(rows))) for image, rows in outputs.items()}


def evaluate(refs, preds, ids, pids=None):
    measurement, scores, rows = report(refs, preds)
    measurement["detection"].pop("endpoint_errors_px", None)
    pids = pids or prediction_ids(preds)
    for image, gold in refs.items():
        independent = independent_match(gold, preds[image])
        assert all(independent[k] == scores[image][k] for k in ("fn", "duplicate_fp", "other_fp"))
        assert independent["matches"] == [{k: m[k] for k in ("gold_index", "prediction_index", "iou")} for m in scores[image]["matches"]]
    for row in rows:
        image = row["image"]
        row["reference_id"] = ids[image][row["reference_index"]]
        pi = row["prediction_index"]
        row["prediction_id"] = f"P{pids[image][pi]+1:03d}" if pi is not None else None
    return measurement, scores, rows


def categories(scores, ids, pids):
    result = {}
    for image, s in scores.items():
        out = {m["prediction_index"]: "matched/"+ids[image][m["gold_index"]] for m in s["matches"]}
        out.update({i: "duplicate" for i in s["duplicate_prediction_indices"]})
        out.update({i: "other" for i in s["other_fp_prediction_indices"]})
        assert set(out) == set(range(len(pids[image])))
        result.update({(image, f"P{pids[image][i]+1:03d}"): value for i, value in out.items()})
    return result


def compare(before, after, old_ids, new_ids, preds, new_pids=None):
    _, old_scores, old_rows = before
    _, new_scores, new_rows = after
    a = {r["image"]+"/"+r["reference_id"]: r for r in old_rows}
    b = {r["image"]+"/"+r["reference_id"]: r for r in new_rows}
    common = sorted(a.keys() & b.keys())
    out = {field: {"gained_ids": [k for k in common if not a[k][field] and b[k][field]],
                   "lost_ids": [k for k in common if a[k][field] and not b[k][field]]}
           for field in ("detected", "within5", "within10")}
    out["retained_assignment_changes"] = [{"reference": k, "before": a[k]["prediction_id"],
                                           "after": b[k]["prediction_id"]} for k in common
                                          if a[k]["prediction_id"] != b[k]["prediction_id"]]
    out["removed_references"] = [{"reference": k, "before": a[k]} for k in sorted(a.keys()-b.keys())]
    old_pids = prediction_ids(preds)
    ca, cb = categories(old_scores, old_ids, old_pids), categories(new_scores, new_ids, new_pids or old_pids)
    out["prediction_category_transitions"] = [{"image": image, "prediction_id": pid,
                                               "before": ca.get((image, pid), "not_returned"),
                                               "after": cb.get((image, pid), "filtered_nonpositive_area")}
        for image, pid in sorted(ca.keys() | cb.keys()) if ca.get((image, pid)) != cb.get((image, pid))]
    return out


def exclusions(refs, ids, baseline, outputs):
    scenarios = []
    for mask in range(16):
        deleted = [rid for bit, rid in enumerate(REQUESTED) if mask & (1 << bit)]
        gs, kept_ids = {}, {}
        for image, values in refs.items():
            keep = [i for i, rid in enumerate(ids[image]) if image+"/"+rid not in deleted]
            gs[image] = [values[i] for i in keep]
            kept_ids[image] = [ids[image][i] for i in keep]
        scenario = {"id": f"exclude-{mask:04b}", "mask": mask, "excluded_reference_ids": deleted,
                    "counterfactual_only": True, "fronts": sum(map(len, gs.values())),
                    "known_corners": sum(p[2] == 2 for rows in gs.values() for g in rows for p in g["keypoints"]),
                    "complete_pairs": 583, "counts": {}, "changes": {}, "common_retained_counts": {},
                    "common_retained_state_sha256": {}}
        for model, preds in outputs.items():
            result = evaluate(gs, preds, kept_ids) if mask else baseline[model]
            scenario["counts"][model] = counts(result[0])
            change = compare(baseline[model], result, ids, kept_ids, preds)
            scenario["changes"][model] = change
            # These 654 identities are retained in every scenario, including
            # mask zero. This makes apparent gains from denominator removal visible.
            common = [r for r in result[2] if r["image"]+"/"+r["reference_id"] not in REQUESTED]
            scenario["common_retained_counts"][model] = {"fronts": len(common),
                "matched": sum(r["detected"] for r in common), "missed": sum(not r["detected"] for r in common),
                "within5": sum(r["within5"] for r in common), "within10": sum(r["within10"] for r in common)}
            common_states = [{k: r[k] for k in ("image", "reference_id", "prediction_id", "detected",
                              "complete_reference", "maximum_corner_error_px", "within5", "within10")}
                             for r in common]
            scenario["common_retained_state_sha256"][model] = digest(json.dumps(common_states, sort_keys=True, allow_nan=False).encode())
            removed_misses = sum(not r["before"]["detected"] for r in change["removed_references"])
            assert scenario["counts"][model]["missed"] == counts(baseline[model][0])["missed"] - removed_misses + len(change["detected"]["lost_ids"]) - len(change["detected"]["gained_ids"])
            assert scenario["counts"][model]["outputs"] == counts(baseline[model][0])["outputs"]
        scenarios.append(scenario)
    return {"schema": "exclusion-counterfactuals-r102-v1", "parent_reference": REFERENCE,
            "requested_resolved_references": list(REQUESTED), "unresolved_request": "new_000010/R036",
            "anchor_neighbourhood": "A14606 is not a reference and does not add a second deletion beside R034.",
            "scenarios": scenarios, "scenario_count": 16,
            "all_common_retained_counts_identical": all(s["common_retained_counts"] == scenarios[0]["common_retained_counts"] for s in scenarios),
            "all_common_retained_outcomes_identical": all(s["common_retained_state_sha256"] == scenarios[0]["common_retained_state_sha256"] for s in scenarios),
            "exported_reference_deletions": 0, "training_updates": 0, "model_forwards": 0}


def sensitivity(refs, ids, baseline, outputs, amendments):
    records = []
    for amendment in amendments:
        image, rid = amendment["image"], amendment["reference_id"]
        field, nominal = next(iter(amendment["fields"].items()))
        gi = int(rid[1:])-1
        for offset in (-2, 0, 2):
            gold = deepcopy(refs[image])
            set_field(gold[gi], field, nominal+offset)
            models = {}
            for model, preds in outputs.items():
                current = evaluate({image: gold}, {image: preds[image]}, {image: ids[image]})
                s = current[1][image]
                old = baseline[model][1][image]
                selected = next((m for m in s["matches"] if m["gold_index"] == gi), None)
                models[model] = {"counts": counts(current[0]), "focus_matched": selected is not None,
                    "focus_prediction_id": f"P{selected['prediction_index']+1:03d}" if selected else None,
                    "focus_match_iou": selected["iou"] if selected else None,
                    "same_count_vector_as_nominal": all(s[k] == old[k] for k in ("tp", "fn", "duplicate_fp", "other_fp")),
                    "same_assignments_as_nominal": [(m["gold_index"],m["prediction_index"]) for m in s["matches"]] == [(m["gold_index"],m["prediction_index"]) for m in old["matches"]]}
            records.append({"image": image, "reference_id": rid, "field": field, "offset_px": offset, "value_px": nominal+offset, "models": models})
    return {"schema": "boundary-transfer-sensitivity-r102-v1", "records": records,
            "image_reference_positions": len(records), "model_image_replays": len(records)*len(outputs),
            "all_count_vectors_stable": all(m["same_count_vector_as_nominal"] for r in records for m in r["models"].values()),
            "all_assignment_identities_stable": all(m["same_assignments_as_nominal"] for r in records for m in r["models"].values()),
            "interpretation": "Declared ±2 px coordinate-transfer sensitivity, not annotator repeatability or a confidence interval."}


def validity_probe(refs, ids, baseline, outputs, anchors):
    result = {"schema": "positive-area-output-probe-r102-v1", "reference": REFERENCE,
              "applied_to_default": False, "annotation_changes": 0, "models": {}}
    for model, preds in outputs.items():
        retained, pids, removed = {}, {}, []
        for image, rows in preds.items():
            invalid = set(clipped_prediction_indices(rows))
            pids[image] = [i for i in range(len(rows)) if i not in invalid]
            retained[image] = [rows[i] for i in pids[image]]
            for pi in sorted(invalid):
                removed.append({"image": image, "prediction_id": f"P{pi+1:03d}",
                                "anchor": anchors.get(model, {}).get(image, [None]*len(rows))[pi],
                                "prediction": rows[pi]})
        replay = evaluate(refs, retained, ids, pids)
        changes = compare(baseline[model], replay, ids, ids, preds, pids)
        assert not changes["detected"]["gained_ids"] and not changes["detected"]["lost_ids"]
        assert not changes["retained_assignment_changes"]
        result["models"][model] = {"removed": removed, "counts": counts(replay[0]), "changes": changes}
    return result


def dense_diagnostic(before, after, results, outputs, anchors, details, return_root, focus_ids):
    records = []
    with np.load(return_root/"evaluation"/"native-stage-arrays.npz", allow_pickle=False) as arrays:
        for identity in focus_ids:
            image, rid = identity.split("/")
            gi = int(rid[1:])-1
            for model in ("fresh_reference", "fresh_candidate"):
                versions = {}
                for version, gold in (("r101", before), ("r102", after)):
                    score = results[version][model][1][image]
                    row = fresh_case(gold[image][gi], model, image, score, outputs[model][image], anchors, details, arrays)
                    role = "reference" if model == "fresh_reference" else "candidate"
                    prefix = f"{role}/one2one/{image}/"
                    decoded = arrays[prefix+"decoded"][0]
                    boxes = decoded[:4].T.copy()
                    boxes[:, [1, 3]] -= np.float32(8)
                    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, W)
                    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, H)
                    eligible = np.flatnonzero(ious(boxes, gold[image][gi]["bbox_xyxy"]) >= .5)
                    row["best_eligible_raw_score"] = float(decoded[4, eligible].max()) if len(eligible) else None
                    row["eligible_raw_above_score"] = int((decoded[4, eligible] > np.float32(.25)).sum())
                    match = next((m for m in score["matches"] if m["gold_index"] == gi), None)
                    if match:
                        row["mechanism"] = "matched"
                        row["matched_prediction_id"] = f"P{match['prediction_index']+1:03d}"
                    else:
                        row["matched_prediction_id"] = None
                    versions[version] = row
                records.append({"reference": identity, "model": model, "versions": versions})
    return {"schema": "reference-conditioned-dense-diagnostic-r102-v1", "records": records,
            "dense_queries": len(records)*2, "model_forwards": 0, "training_updates": 0,
            "models": ["fresh_reference", "fresh_candidate"],
            "limits": ["Uses the returned one-to-one arrays only. Historical main QFL dense stages are not reconstructed.",
                       "Stages depend on the specified visible-front box. Changed eligibility is not a changed prediction.",
                       "The mechanism names the earliest rejection. A top-300 rejection can also fail the score gate.",
                       "For matched fronts, the display candidate can differ from the assigned final prediction."]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--return-root", type=Path, required=True)
    p.add_argument("--feedback-root", type=Path, default=ROOT/EVIDENCE,
                   help="Original upload directory or archived case-marked images (default).")
    a = p.parse_args()
    before, after, manifest = make_reference(a.feedback_root)
    outputs, anchors, details, returned, sources = load_outputs(a.return_root)
    ids = reference_ids(before)
    saved = source_json(PARENT_EVIDENCE + "/summary.json")
    saved_cases = source_json(PARENT_EVIDENCE + "/cases.json.gz")
    results = {version: {model: evaluate(refs, preds, ids) for model, preds in outputs.items()}
               for version, refs in (("r101", before), ("r102", after))}
    for model in outputs:
        assert results["r101"][model][0] == saved["measurements"]["r101"][model], model
        assert results["r101"][model][1] == saved_cases["per_image"]["r101"][model], model
    changes = {model: compare(results["r101"][model], results["r102"][model], ids, ids, preds) for model, preds in outputs.items()}
    subset = exclusions(after, ids, results["r102"], outputs)
    transfer = sensitivity(after, ids, results["r102"], outputs, manifest["amendments"])
    validity = validity_probe(after, ids, results["r102"], outputs, anchors)
    focus_ids = sorted(set(REQUESTED) | {e["image"]+"/"+e["reference_id"] for e in manifest["amendments"]} | {"new_000010/R032"})
    dense = dense_diagnostic(before, after, results, outputs, anchors, details, a.return_root, focus_ids)
    focus = {}
    for identity in focus_ids:
        image, rid = identity.split("/")
        gi = int(rid[1:])-1
        focus[identity] = {"before": before[image][gi], "after": after[image][gi], "outcomes": {}}
        for model in outputs:
            focus[identity]["outcomes"][model] = {}
            for version in results:
                r = next(r for r in results[version][model][2] if r["image"] == image and r["reference_id"] == rid)
                s = results[version][model][1][image]
                match = next((m for m in s["matches"] if m["gold_index"] == gi), None)
                focus[identity]["outcomes"][model][version] = {**r, "match_iou": match["iou"] if match else None}
    summary = {"schema": "annotation-inclusion-r102-v1", "source_parent_commit": PARENT_COMMIT,
               "reference_manifest_sha256": digest((ROOT/REFERENCE/"manifest.json").read_bytes()),
               "script_sha256": digest(Path(__file__).read_bytes()), "sources": sources,
               "parent_reference": PARENT, "primary_reference": REFERENCE,
               "evaluation_only": True, "development_only": True,
               "model_forwards": 0, "training_updates": 0, "automatic_promotion": False,
               "predictions_unchanged_in_reference_scenarios": True, "exported_reference_deletions": 0,
               "measurements": {v: {m: r[0] for m,r in models.items()} for v,models in results.items()},
               "counts": {v: {m: counts(r[0]) for m,r in models.items()} for v,models in results.items()},
               "changes": changes, "focus_cases": focus,
               "validation": {"all_eight_r101_measurements_exact": True, "all_eight_r101_image_scores_exact": True,
                              "all_scenarios_independently_matched": True,
                              "reference_count": 658, "unchanged_pair_count": 583, "unchanged_known_corners": 1224,
                              "exclusion_scenarios": 16, "reference_scenario_dataset_replays": 136,
                              "positive_area_dataset_replays": 8,
                              "boundary_sensitivity_model_image_replays": transfer["model_image_replays"],
                              "saved_dense_array_queries": dense["dense_queries"]},
               "limits": ["Counterfactual exclusions change scored population, not learned predictions.",
                          "No instance ignore mechanism is implemented or implied by deletion.",
                          "R036 has no current reference identity and is excluded from the requested subset sweep.",
                          "A14606 is a zero-height prediction near R034, not a separate reference.",
                          "No training-label contamination or independent-capture accuracy is established."]}
    write(ROOT/EVIDENCE/"summary.json", summary)
    write(ROOT/EVIDENCE/"cases.json.gz", {"per_front": {v: {m: r[2] for m,r in models.items()} for v,models in results.items()},
                                         "per_image": {v: {m: r[1] for m,r in models.items()} for v,models in results.items()}})
    write(ROOT/EVIDENCE/"exclusion-scenarios.json", subset)
    write(ROOT/EVIDENCE/"sensitivity.json", transfer)
    write(ROOT/EVIDENCE/"positive-area-probe.json", validity)
    write(ROOT/EVIDENCE/"dense-stage-diagnostic.json", dense)
    print(json.dumps({"r102": summary["counts"]["r102"], "changes": changes,
                      "exclude_all": subset["scenarios"][-1]["counts"],
                      "common_retained_unchanged": subset["all_common_retained_outcomes_identical"],
                      "sensitivity_counts_stable": transfer["all_count_vectors_stable"],
                      "sensitivity_assignments_stable": transfer["all_assignment_identities_stable"]}, indent=2))


if __name__ == "__main__":
    main()
