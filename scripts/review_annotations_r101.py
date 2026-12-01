#!/usr/bin/env python3
"""Apply the four user-marked evaluation amendments and replay frozen outputs.

No training, model forward pass, score tuning, or automatic promotion occurs.
The R73 reference remains byte-for-byte unchanged. R101 is a separately named
development reference, and all results retain both reference versions.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import gzip
import hashlib
import io
import itertools
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

sys.dont_write_bytecode = True
from compare_main_recipes_r97 import (
    BASE_ARCHIVE, BASE_SHA, QFL_CACHE, QFL_CACHE_SHA, source_bytes, source_json,
    counts, case_changes,
)
from evaluate_pose import parse_pose_labels
from pose_scoring import _box_iou
from profile_returned_failures_r100 import independent_match, ious
from run_corner_average_r58 import report
from run_original_comparison_r59 import assemble

ROOT = Path(__file__).resolve().parents[1]
PARENT = "data/reviews/fronts-2026-11-29-r73"
REFERENCE = "data/reviews/fronts-2026-12-01-r101"
EVIDENCE = "docs/thesis/evidence/annotation-review-r101"
W, H = 1280, 720
PDF_MODELS = ("main_qfl", "fresh_reference", "fresh_candidate")
MODEL_LABELS = {
    "supplied": "Supplied detector", "adapted": "Adapted detector",
    "adapted_average": "Adapted + reflected corners", "main_qfl": "Main QFL one-to-one",
    "fresh_reference": "Fresh reference one-to-one", "fresh_candidate": "Fresh candidate one-to-one",
    "fresh_reference_many": "Fresh reference one-to-many",
    "fresh_candidate_many": "Fresh candidate one-to-many",
}
AMENDMENTS = [
    {"image": "new_000008", "reference_id": "R034",
     "fields": {"bbox.1": 453.0, "bbox.3": 487.0},
     "note": "Orange upper/lower traces tighten the visible strip. Use the minimum upper and maximum lower trace extrema for an axis-aligned box; preserve the left edge, image clipping and known left corner."},
    {"image": "new_000010", "reference_id": "R013",
     "fields": {"bbox.1": 428.0, "bbox.2": 755.0, "point.0.0": 601.0, "point.0.1": 459.0, "point.0.2": 2},
     "note": "Orange L-shaped trace changes the upper and right extents of the visible rim. Purple mark supplies the actual lower-left corner. The lower-right corner remains unavailable."},
    {"image": "new_000010", "reference_id": "R032",
     "fields": {"bbox.0": 693.0},
     "note": "Orange trace identifies the left boundary of the exposed right-hand cassette fragment. The previous x=599 extent included material not belonging to this visible front. Both lower corners remain unavailable."},
    {"image": "new_000053", "reference_id": "R002",
     "fields": {"point.1.0": 634.0, "point.1.1": 39.0},
     "note": "Purple mark relocates the lower-right physical corner. A physical corner need not coincide with an axis-aligned box corner; the unmarked box and lower-left corner are preserved."},
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def set_field(target, field, value):
    parts = field.split(".")
    if parts[0] == "bbox":
        target["bbox_xyxy"][int(parts[1])] = value
    else:
        target["keypoints"][int(parts[1])][int(parts[2])] = value


def get_field(target, field):
    parts = field.split(".")
    return target["bbox_xyxy"][int(parts[1])] if parts[0] == "bbox" else target["keypoints"][int(parts[1])][int(parts[2])]


def make_reference(feedback):
    parent = source_json(PARENT + "/manifest.json")
    before, after, files, amendments = {}, {}, {}, []
    for image, record in sorted(parent["files"].items()):
        old_bytes = source_bytes(PARENT + "/labels/" + image + ".txt")
        assert sha(old_bytes) == record["sha256"], image
        before[image] = parse_pose_labels(old_bytes.decode(), W, H, image)
        rows = old_bytes.decode().splitlines(keepends=True)
        edits = [a for a in AMENDMENTS if a["image"] == image]
        for amendment in edits:
            gi = int(amendment["reference_id"][1:]) - 1
            old = before[image][gi]
            new = deepcopy(old)
            for field, value in amendment["fields"].items():
                set_field(new, field, value)
            tokens = rows[gi].strip().split()
            if any(k.startswith("bbox.") for k in amendment["fields"]):
                x1, y1, x2, y2 = new["bbox_xyxy"]
                tokens[1:5] = [f"{v:.12f}" for v in ((x1+x2)/(2*W), (y1+y2)/(2*H), (x2-x1)/W, (y2-y1)/H)]
            for field in amendment["fields"]:
                if field.startswith("point."):
                    _, point, axis = field.split(".")
                    point, axis = int(point), int(axis)
                    v = new["keypoints"][point][axis]
                    tokens[5+3*point+axis] = str(int(v)) if axis == 2 else f"{v / (W if axis == 0 else H):.12f}"
            rows[gi] = " ".join(tokens) + "\n"
            amendments.append({**amendment, "before": old, "after_requested": new})
        new_bytes = "".join(rows).encode() if edits else old_bytes
        dest = ROOT / REFERENCE / "labels" / (image + ".txt")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(new_bytes)
        after[image] = parse_pose_labels(new_bytes.decode(), W, H, image)
        assert len(before[image]) == len(after[image])
        changed_indices = {int(a["reference_id"][1:])-1 for a in edits}
        for gi, (old, new) in enumerate(zip(before[image], after[image])):
            if gi not in changed_indices:
                assert old == new, (image, gi)
        for a in amendments:
            if a["image"] != image:
                continue
            new = after[image][int(a["reference_id"][1:])-1]
            a["after"] = new
            assert max(abs(get_field(new, f) - get_field(a["after_requested"], f)) for f in
                       [*(f"bbox.{i}" for i in range(4)), *(f"point.{p}.{v}" for p in range(2) for v in range(3))]) < 2e-8
            a["coordinate_sensitivity_px"] = 2
            a["sensitivity_fields"] = [f for f in a["fields"] if not f.endswith(".2") or f.startswith("bbox.")]
        files[image] = {"path": "labels/"+image+".txt", "bytes": len(new_bytes), "rows": len(after[image]),
                        "sha256": sha(new_bytes), "parent_sha256": sha(old_bytes), "image_sha256": record["image_sha256"],
                        "changed_rows": [int(a["reference_id"][1:]) for a in edits]}
    corners = Counter(sum(p[2] == 2 for p in g["keypoints"]) for rows in after.values() for g in rows)
    assert corners == {0: 17, 1: 58, 2: 583}, corners
    manifest = {"schema": "visible-front-reference-r101-v1", "reference": "r101", "parent": PARENT,
                "development_only": True, "evaluation_only": True, "training_labels_modified": False,
                "feedback": {"path": EVIDENCE+"/user-marked-review.jpg", "sha256": sha(feedback.read_bytes())},
                "expected_counts": {"images": 20, "fronts": 658, "changed_images": 3, "changed_fronts": 4,
                                    "complete_pairs": 583, "known_corners": 1224, "known_corner_groups": dict(corners)},
                "files": files, "amendments": amendments,
                "limits": ["Coordinates transferred from a registered marked screenshot, not a repeatability study.",
                           "Two-pixel perturbations are a declared sensitivity envelope, not confidence intervals.",
                           "Rows/instance identities and all unmarked fields are preserved; R73 remains frozen.",
                           "R014 in image10 and R033 in image8 have no new user marks and are unchanged."]}
    write(ROOT / REFERENCE / "manifest.json", manifest)
    return before, after, manifest


def load_outputs(return_root):
    archive = source_bytes(BASE_ARCHIVE)
    assert sha(archive) == BASE_SHA
    with ZipFile(io.BytesIO(archive)) as z:
        native = json.loads(gzip.decompress(z.read("native-predictions.json.gz")))
    assembled, _, _ = assemble(native)
    outputs = {label: assembled[arm] for arm, label in (("original", "supplied"), ("trained", "adapted"), ("proposed", "adapted_average"))}
    qbytes = source_bytes(QFL_CACHE)
    assert sha(qbytes) == QFL_CACHE_SHA
    q = json.loads(gzip.decompress(qbytes))
    outputs["main_qfl"] = {i: r["predictions"] for i, r in q["images"].items()}
    anchors = {"main_qfl": {i: r["anchors"] for i, r in q["images"].items()}}
    ev = return_root / "evaluation"
    returned_summary = json.loads((ev / "summary.json").read_text())
    for name, expected in returned_summary["evidence_sha256"].items():
        assert sha((ev/name).read_bytes()) == expected, name
    details = json.loads(gzip.decompress((ev/"details.json.gz").read_bytes()))
    for role in ("reference", "candidate"):
        for head in ("one2one", "one2many"):
            label = "fresh_"+role+("_many" if head == "one2many" else "")
            outputs[label] = details["predictions"][role][head]
            anchors[label] = details["final_anchor_ids"][role][head]
    sources = {"base_archive_sha256": BASE_SHA, "main_qfl_selected_sha256": QFL_CACHE_SHA,
               "main_qfl_source": q["source"], "fresh_return_commit": "7cff91176c761a871b3221ce5bd8f9057505a14a",
               "fresh_evaluation_sha256": returned_summary["evidence_sha256"],
               "fresh_checkpoint_sha256": returned_summary["model_sha256"]}
    return outputs, anchors, details, returned_summary, sources


def replay(before, after, outputs, details):
    expected = source_json("docs/thesis/evidence/main-recipes-r97/summary.json")["measurements"]["r73"]
    measurements, scores, rows, changes, validation = {}, {}, {}, {}, []
    for version, refs in (("r73", before), ("r101", after)):
        measurements[version], scores[version], rows[version] = {}, {}, {}
        for model, preds in outputs.items():
            m, s, r = report(refs, preds)
            for image, gold in refs.items():
                independent = independent_match(gold, preds[image])
                assert all(independent[k] == s[image][k] for k in ("fn", "duplicate_fp", "other_fp"))
                assert independent["matches"] == [{k: match[k] for k in ("gold_index", "prediction_index", "iou")} for match in s[image]["matches"]]
            m["detection"].pop("endpoint_errors_px", None)
            measurements[version][model], scores[version][model], rows[version][model] = m, s, r
            if version == "r73":
                if model.startswith("fresh_"):
                    role = "candidate" if "candidate" in model else "reference"
                    head = "one2many" if model.endswith("_many") else "one2one"
                    assert s == details["references"]["r73"][role][head]["per_image"], model
                else:
                    key = "qfl_one2one" if model == "main_qfl" else model
                    assert m == expected[key], model
                validation.append({"model": model, "original_reference_replay_exact": True})
    for model in outputs:
        changes[model] = case_changes(rows["r73"][model], rows["r101"][model])
        transitions = []
        for image in sorted(before):
            old, new = scores["r73"][model][image], scores["r101"][model][image]
            def classes(s):
                out = {m["prediction_index"]: "matched/R"+str(m["gold_index"]+1).zfill(3) for m in s["matches"]}
                out.update({i: "duplicate" for i in s["duplicate_prediction_indices"]})
                out.update({i: "other" for i in s["other_fp_prediction_indices"]})
                return out
            a, b = classes(old), classes(new)
            assert set(a) == set(b) == set(range(len(outputs[model][image])))
            transitions += [{"image": image, "prediction_id": f"P{i+1:03d}", "before": a[i], "after": b[i]}
                            for i in a if a[i] != b[i]]
        changes[model]["prediction_category_transitions"] = transitions
    return measurements, scores, rows, changes, validation


def fresh_case(ref, model, image, score, preds, anchors, details, arrays):
    role = "candidate" if model == "fresh_candidate" else "reference"
    prefix = f"{role}/one2one/{image}/"
    dec = arrays[prefix+"decoded"][0]
    pool = set(map(int, arrays[prefix+"pool_anchor_ids"]))
    final = set(anchors[model][image])
    boxes = dec[:4].T.copy()
    boxes[:, [1, 3]] -= np.float32(8)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, W)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, H)
    ov = ious(boxes, ref["bbox_xyxy"])
    eligible = np.flatnonzero(ov >= .5).tolist()
    top = [i for i in eligible if i in pool]
    above = [i for i in top if dec[4, i] > .25]
    retained = [i for i in above if i in final]
    mechanism = "geometry" if not eligible else "top300" if not top else "score" if not above else "suppression" if not retained else "matching_competition"
    anchor = max(top or eligible, key=lambda i: (float(dec[4, i]), -i)) if eligible else int(np.argmax(ov))
    keypoints = dec[5:11, anchor].reshape(2, 3).copy()
    keypoints[:, 1] -= np.float32(8)
    keypoints[:, 0] = np.clip(keypoints[:, 0], 0, W)
    keypoints[:, 1] = np.clip(keypoints[:, 1], 0, H)
    record = {"bbox_xyxy": boxes[anchor].astype(float).tolist(), "keypoints": keypoints.astype(float).tolist(),
              "confidence": float(dec[4, anchor]), "anchor": anchor, "iou": float(ov[anchor]),
              "state": "returned" if anchor in final else "not_returned",
              "note": "Highest-score eligible top-300 candidate" if top else "Highest-score eligible raw candidate outside top 300" if eligible else "Highest-overlap raw candidate; no eligible dense box"}
    return {"mechanism": mechanism, "display_candidate": record, "max_dense_iou": float(max(ov)),
            "eligible_raw": len(eligible), "eligible_top300": len(top), "eligible_above_score": len(above),
            "best_eligible_score": max((float(dec[4, i]) for i in top), default=None)}


def review_input(after, manifest, outputs, anchors, details, scores, measurements, changes, return_root):
    arrays = np.load(return_root/"evaluation/native-stage-arrays.npz", allow_pickle=False)
    historical = source_json("docs/thesis/evidence/one2one-r92/cases.json.gz")["r73"]
    old_misses = {(r["image"], r["reference_index"]): r for r in historical["misses"]}
    changed_boxes = {(a["image"], int(a["reference_id"][1:])-1) for a in manifest["amendments"] if any(f.startswith("bbox.") for f in a["fields"])}
    result = {"schema": "missed-unmatched-review-r101-v1", "reference_version": "r101 (R73 retained for comparison)",
              "date": "1 December 2026", "models": [{"id": m, "label": MODEL_LABELS[m]} for m in PDF_MODELS],
              "image_sha256": {i: r["image_sha256"] for i, r in manifest["files"].items()},
              "amendments": manifest["amendments"], "images": {},
              "summary": {"counts": {v: {m: counts(row) for m, row in arms.items()} for v, arms in measurements.items()},
                          "changes": changes, "fronts": 658, "complete_pairs": 583, "known_corners": 1224,
                          "model_forwards": 0, "training_updates": 0, "annotation_changes": 4}}
    for amendment in result["amendments"]:
        image = amendment["image"]
        gi = int(amendment["reference_id"][1:])-1
        for version, field in (("r73", "before_outcomes"), ("r101", "after_outcomes")):
            amendment[field] = {}
            for model in PDF_MODELS:
                sc = scores[version][model][image]
                match = next((m for m in sc["matches"] if m["gold_index"] == gi), None)
                amendment[field][model] = {"detected": match is not None,
                    "matched_prediction_id": f"P{match['prediction_index']+1:03d}" if match else None,
                    "iou": match["iou"] if match else None,
                    "image_counts": {"misses": sc["fn"], "duplicates": sc["duplicate_fp"], "other": sc["other_fp"]}}
    for image, refs in sorted(after.items()):
        entry = {"references": [{"id": f"R{i+1:03d}", **ref} for i, ref in enumerate(refs)], "models": {}}
        for model in PDF_MODELS:
            sc = scores["r101"][model][image]
            old_sc = scores["r73"][model][image]
            matches = {m["gold_index"]: m for m in sc["matches"]}
            pm = {m["prediction_index"]: m["gold_index"] for m in sc["matches"]}
            old_pm = {m["prediction_index"]: m["gold_index"] for m in old_sc["matches"]}
            preds = []
            for pi, pred in enumerate(outputs[model][image]):
                category = "matched" if pi in pm else "duplicate" if pi in sc["duplicate_prediction_indices"] else "other"
                old_category = "matched" if pi in old_pm else "duplicate" if pi in old_sc["duplicate_prediction_indices"] else "other"
                ovs = [_box_iou(pred["bbox_xyxy"], r["bbox_xyxy"]) for r in refs]
                gi = max(range(len(refs)), key=lambda j: (ovs[j], -j))
                preds.append({"id": f"P{pi+1:03d}", "anchor": anchors[model][image][pi], **pred,
                              "category": category, "previous_category": old_category,
                              "matched_reference_id": f"R{pm[pi]+1:03d}" if pi in pm else None,
                              "best_reference_id": f"R{gi+1:03d}" if ovs[gi] > 0 else None,
                              "best_reference_iou": ovs[gi]})
            front_cases = {}
            old_detected = {m["gold_index"] for m in old_sc["matches"]}
            for gi, ref in enumerate(refs):
                case = {"detected": gi in matches, "previously_detected": gi in old_detected,
                        "matched_prediction_id": f"P{matches[gi]['prediction_index']+1:03d}" if gi in matches else None,
                        "mechanism": "matched", "display_candidate": None}
                if gi not in matches:
                    if model != "main_qfl":
                        case.update(fresh_case(ref, model, image, sc, preds, anchors, details, arrays))
                    elif (image, gi) in old_misses:
                        saved = old_misses[image, gi]
                        candidate = saved.get("highest_score_eligible") or saved["highest_iou_candidate"]
                        candidate = {**candidate["prediction"], "anchor": candidate["anchor"], "state": "not_returned" if not candidate["selected_after_suppression"] else "returned",
                                     "iou": _box_iou(candidate["prediction"]["bbox_xyxy"], ref["bbox_xyxy"]),
                                     "note": "Candidate retained in the historical R73 audit; overlap shown against R101"}
                        case["display_candidate"] = candidate
                        case["mechanism"] = "changed_reference_untraced" if (image, gi) in changed_boxes else {"confidence": "score"}.get(saved["mechanism"], saved["mechanism"])
                    else:
                        case["mechanism"] = "changed_reference_untraced"
                front_cases[f"R{gi+1:03d}"] = case
            entry["models"][model] = {"predictions": preds, "reference_cases": front_cases,
                                      "counts": {"misses": sc["fn"], "duplicates": sc["duplicate_fp"], "other": sc["other_fp"]}}
        result["images"][image] = entry
    arrays.close()
    return result


def residual_profile(review):
    """Describe corrected-reference cases without inferring physical causes."""
    result = {"schema": "corrected-residual-profile-r101-v1", "reference": "r101", "models": {},
              "definitions": {"short_side_le16": "Descriptive pixel stratum, not a physical detectability limit.",
                              "border": "At least one reference side within 1 original pixel of the image border.",
                              "partial": "Fewer than two annotated corners; not a measured occlusion fraction."},
              "limits": ["All 658 fronts remain in evaluation, including small ones.",
                         "Box dimensions describe the reference rectangle, not visible material area or camera distance.",
                         "A score exclusion identifies an output-stage failure, not its training cause.",
                         "No sample-count shortage, blur, material reflectance, or lighting cause is inferred from these descriptors."]}
    for model in PDF_MODELS:
        rows, extras = [], []
        for image, entry in review["images"].items():
            lookup = {r["id"]: r for r in entry["references"]}
            for ref in entry["references"]:
                box = ref["bbox_xyxy"]
                case = entry["models"][model]["reference_cases"][ref["id"]]
                rows.append({"reference": image+"/"+ref["id"], "image": image,
                             "width_px": box[2]-box[0], "height_px": box[3]-box[1],
                             "short_side_px": min(box[2]-box[0], box[3]-box[1]),
                             "known_corners": sum(k[2] == 2 for k in ref["keypoints"]),
                             "border": min(box[0],box[1],W-box[2],H-box[3]) <= 1,
                             "detected": case["detected"], "mechanism": case["mechanism"]})
            for pred in entry["models"][model]["predictions"]:
                if pred["category"] == "matched":
                    continue
                ref = lookup.get(pred["best_reference_id"])
                extras.append({"image": image, "prediction_id": pred["id"], "anchor": pred["anchor"],
                               "category": pred["category"], "best_reference_id": pred["best_reference_id"],
                               "best_iou": pred["best_reference_iou"],
                               "reference_known_corners": sum(k[2] == 2 for k in ref["keypoints"]) if ref else None,
                               "width_ratio": (pred["bbox_xyxy"][2]-pred["bbox_xyxy"][0])/(ref["bbox_xyxy"][2]-ref["bbox_xyxy"][0]) if ref else None})
        groups = {"all": rows, "complete": [r for r in rows if r["known_corners"] == 2],
                  "partial": [r for r in rows if r["known_corners"] < 2],
                  "partial_short_side_le16": [r for r in rows if r["known_corners"] < 2 and r["short_side_px"] <= 16],
                  "partial_short_side_gt16": [r for r in rows if r["known_corners"] < 2 and r["short_side_px"] > 16],
                  "partial_interior_short_side_gt16": [r for r in rows if r["known_corners"] < 2 and r["short_side_px"] > 16 and not r["border"]]}
        cohorts = {name: {"fronts": len(items), "misses": sum(not r["detected"] for r in items),
                          "photographs": len({r["image"] for r in items}),
                          "miss_ids": [r["reference"] for r in items if not r["detected"]],
                          "miss_mechanisms": dict(Counter(r["mechanism"] for r in items if not r["detected"]))}
                   for name, items in groups.items()}
        other = [p for p in extras if p["category"] == "other"]
        associated = [p for p in other if p["best_iou"] > 0]
        partial = [p for p in associated if p["reference_known_corners"] < 2]
        result["models"][model] = {"cohorts": cohorts, "unmatched": extras,
                                   "other_extra_summary": {"count": len(other), "positive_overlap": len(associated),
                                                           "greatest_overlap_partial": len(partial),
                                                           "partial_width_ratio_gt1_5": sum(p["width_ratio"] > 1.5 for p in partial)}}
    return result


def sensitivity(after, outputs, nominal_scores, manifest):
    """Exhaust all -2/0/+2 combinations per affected image, then combine ranges.

    Matching is independent between photographs. Joint bounds can therefore be
    obtained by summing independently attainable per-image extrema. These are
    bounds only over the declared discrete grid, not all continuous positions.
    """
    by_image = {}
    for a in manifest["amendments"]:
        by_image.setdefault(a["image"], []).extend((int(a["reference_id"][1:])-1, f) for f in a["sensitivity_fields"])
    result = {"schema": "annotation-coordinate-sensitivity-r101-v1", "offsets_px": [-2, 0, 2],
              "scope": "All Cartesian combinations within each changed image; all other fields fixed. Per-image extrema combine independently across images.",
              "interpretation": "Declared discrete sensitivity envelope, not measured annotator variance, a confidence interval, or an exhaustive continuous bound.",
              "images": {}, "models": {}}
    for image, fields in sorted(by_image.items()):
        image_result = {"components": [{"reference_id": f"R{gi+1:03d}", "field": f} for gi, f in fields],
                        "grid_positions": 3**len(fields), "models": {}}
        outcomes = {m: [] for m in outputs}
        for offsets in itertools.product((-2, 0, 2), repeat=len(fields)):
            refs = deepcopy(after[image])
            for (gi, field), delta in zip(fields, offsets):
                set_field(refs[gi], field, get_field(after[image][gi], field)+delta)
            for model, predictions in outputs.items():
                m, s, rows = report({image: refs}, {image: predictions[image]})
                outcomes[model].append({"offsets": offsets, "counts": counts(m),
                                        "matches": [(r["reference_index"], r["prediction_index"]) for r in rows if r["detected"]],
                                        "within5_ids": [r["reference_index"] for r in rows if r["within5"]],
                                        "within10_ids": [r["reference_index"] for r in rows if r["within10"]]})
        for model, trials in outcomes.items():
            ranges = {k: {"minimum": min(t["counts"][k] for t in trials), "maximum": max(t["counts"][k] for t in trials)}
                      for k in ("missed", "duplicates", "other_extras", "within5", "within10")}
            match_sets = {tuple(tuple(v) for v in t["matches"]) for t in trials}
            image_result["models"][model] = {"ranges": ranges, "distinct_match_assignments": len(match_sets),
                "example_extreme_offsets": {k: {"minimum": min(trials, key=lambda t: t["counts"][k])["offsets"],
                                                "maximum": max(trials, key=lambda t: t["counts"][k])["offsets"]} for k in ranges}}
        result["images"][image] = image_result
    for model in outputs:
        unaffected = {image: refs for image, refs in after.items() if image not in by_image}
        fixed, _, _ = report(unaffected, outputs[model])
        fixed_counts = counts(fixed)
        result["models"][model] = {k: {"minimum": fixed_counts[k]+sum(v["models"][model]["ranges"][k]["minimum"] for v in result["images"].values()),
                                       "maximum": fixed_counts[k]+sum(v["models"][model]["ranges"][k]["maximum"] for v in result["images"].values())}
                                      for k in ("missed", "duplicates", "other_extras", "within5", "within10")}
    result["total_image_reference_positions"] = sum(v["grid_positions"] for v in result["images"].values())
    result["image_model_replays"] = len(outputs)*result["total_image_reference_positions"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--return-root", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--feedback", type=Path, default=ROOT/EVIDENCE/"user-marked-review.jpg")
    parser.add_argument("--skip-sensitivity", action="store_true", help="Generate the review PDF input before the coordinate grid finishes.")
    args = parser.parse_args()
    out = ROOT/EVIDENCE
    out.mkdir(parents=True, exist_ok=True)
    feedback = args.feedback.read_bytes()
    (out/"user-marked-review.jpg").write_bytes(feedback)
    before, after, manifest = make_reference(out/"user-marked-review.jpg")
    for image, record in manifest["files"].items():
        assert sha((args.image_root/(image+".png")).read_bytes()) == record["image_sha256"], image
    outputs, anchors, details, returned, sources = load_outputs(args.return_root)
    measurements, scores, rows, changes, validation = replay(before, after, outputs, details)
    summary = {"schema": "annotation-reference-replay-r101-v1", "primary_reference": "r101",
               "parent_reference": "r73", "development_only": True, "evaluation_only": True,
               "source_parent_commit": "753357f553d18e73134edd5fa3821d5acd193624",
               "predictions_unchanged": True, "model_forwards": 0, "training_updates": 0, "automatic_promotion": False,
               "counts": {version: {m: counts(row) for m, row in arms.items()} for version, arms in measurements.items()},
               "measurements": measurements, "changes": changes, "validation": validation, "sources": sources,
               "reference_manifest_sha256": sha((ROOT/REFERENCE/"manifest.json").read_bytes()),
               "limits": ["Four error-directed user amendments do not estimate the frequency of label errors elsewhere.",
                          "Re-scored gains or losses are reference effects; the models and outputs did not change.",
                          "The same development photographs have been repeatedly inspected; these are not independent test results.",
                          "Historical QFL dense raw arrays are not loaded. Its unchanged-box stage labels are retained from the R92 audit; changed-box misses have no newly asserted dense-stage classification.",
                          "Clipped nonpositive-area outputs remain counted as other extras exactly as in the source evaluation."]}
    write(out/"summary.json", summary)
    write(out/"cases.json.gz", {"per_front": rows, "per_image": scores})
    review = review_input(after, manifest, outputs, anchors, details, scores, measurements, changes, args.return_root)
    write(out/"review-input.json.gz", review)
    write(out/"residual-profile.json", residual_profile(review))
    if not args.skip_sensitivity:
        write(out/"sensitivity.json", sensitivity(after, outputs, scores["r101"], manifest))
    print(json.dumps({"counts": summary["counts"], "changes": changes, "review_input": str(out/"review-input.json.gz")}, indent=2))


if __name__ == "__main__":
    main()
