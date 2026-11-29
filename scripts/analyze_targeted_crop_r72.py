#!/usr/bin/env python3
"""Test local-crop confirmation of an existing corner-agreement suppression rule."""

import argparse
from collections import Counter
from copy import deepcopy
import csv
import gzip
import io
import json
import os
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np

sys.dont_write_bytecode = True
import analyze_crop_context_r71 as crop
import analyze_targeted_crop_coverage_r72 as coverage_study
import diagnose_current_proposals_r69 as current
from analyze_corner_suppression_r69 import accepted, corner_agreement, select
from analyze_duplicate_audit_r66 import digest, encoded, need, read
from analyze_partial_detection_r68 import REFERENCES, known_corner_outcomes
from analyze_proposal_stages_r63 import endpoint_outcomes, score_identity
from evaluate_pose import INFERENCE
from pose_checkpoint import check_loaded_pose_model
from pose_scoring import _box_iou
from replay_partial_inclusion_r67 import matrix_row
from run_corner_average_r58 import report
from run_reference_matrix_r60 import verified_zip


PROTOCOL_PATH = coverage_study.PROTOCOL_PATH
CONTROL_DIRECTORY, CONTROL_FILES = crop.CONTROL_DIRECTORY, crop.CONTROL_FILES
ROLES = ("reviewed_labels", "original_labels")
VARIANTS = ("baseline", "corner_qualified_suppression", "crop_confirmed_suppression")
MODEL_HASHES = {"reviewed_labels": current.MODEL_SHA,
                "original_labels": "493f34d4af03e6f0e96b21b026da52437837e631bafe893a5df3cec0c92cd232"}
RESULT_NAME = "baomai-targeted-crop-r72-results.zip"
SOURCES = tuple(dict.fromkeys(("analyze_targeted_crop_r72.py", "analyze_targeted_crop_coverage_r72.py", *crop.SOURCES)))
IMPLEMENTATION_CONTRACT = {
    "models": list(ROLES),
    "checkpoint_sha256": MODEL_HASHES,
    "baseline": "fresh original/reflected two-view corner averaging at input 1280 on 20 existing photographs",
    "variants": list(VARIANTS),
    "suppression_control": "unchanged R69 greedy rule: box IoU strictly above 0.60 and two accepted corresponding corners within 5 px",
    "crop_groups": "broad box-IoU components containing at least one R69 proposed removal",
    "crop_geometry": coverage_study.IMPLEMENTATION_CONTRACT["crop_extent"] + "; " + coverage_study.IMPLEMENTATION_CONTRACT["crop_position"],
    "crop_input_size": 768,
    "crop_reflection": False,
    "confidence_strictly_above": .25,
    "native_nms_iou": .70,
    "native_max_det_per_call": 300,
    "corner_confidence_inclusive": .50,
    "matching_iou_inclusive": .50,
    "artificial_crop_edge_rejection_margin_px": 1.,
    "point_validity_before_mapping": "finite unclipped crop coordinates in [0,width) x [0,height)",
    "invalid_crop_point": [None, None, "original confidence"],
    "confirmation": "For an R69 removal pair, exactly one retained same-class crop record has IoU >= 0.50 with either member. That record has IoU >= 0.50 with both, two accepted valid corners, and corresponding distances <= 5 px to each baseline pair member.",
    "removals": "Only R69 proposed losers whose pairs are confirmed are deleted. All other surviving baseline records keep original order, coordinates and scores.",
    "references": list(REFERENCES),
    "primary_reference": "r67",
    "reviewed_control": "exact native and two-view record equality with R69 fresh CPU before crop inference",
    "supplied_control": "record fresh CPU versus archived L4 target matching and known-corner differences, then all three arms use the fresh CPU baseline",
    "counterexample": "explicitly trace original_labels new_000009/R012 and check whether the R69 loss repeats on CPU",
    "trigger_uses_reference_labels": False,
    "output_additions": False,
    "coordinate_replacements": False,
    "training": False,
    "optimizer_updates": 0,
    "labels_changed": False,
    "threshold_search": False,
    "automatic_promotion": False,
}


def protocol(root):
    value, sha = coverage_study.protocol(root)
    need(value.get("inference_contract") == IMPLEMENTATION_CONTRACT,
         "R72 fixed inference protocol and implementation differ")
    return value, sha


def prepare(root, directory):
    root, directory = Path(root), Path(directory)
    protocol(root)
    plan = crop.prepare(root, directory)
    models = plan["model_return_manifest"]["models"]
    for role in ROLES:
        model = models[role]
        need(model["model_sha256"] == MODEL_HASHES[role] and model["model_bytes"] == current.MODEL_BYTES,
             "Frozen checkpoint manifest differs: " + role)
        weights = directory / model["model_file"]
        if not weights.exists():
            parts = []
            for spec in model["parts"]:
                data = current.obtain("https://raw.githubusercontent.com/Siuuuers/dl/" + current.RETURN_COMMIT + "/"
                    + current.RETURN_DIRECTORY + spec["file"], directory / spec["file"], spec["sha256"], spec["bytes"])
                with ZipFile(io.BytesIO(data)) as archive:
                    need(archive.namelist() == [spec["member"]] and archive.testzip() is None, "Checkpoint wrapper differs")
                    part = archive.read(spec["member"])
                need(len(part) == spec["member_bytes"] and digest(part) == spec["member_sha256"], "Checkpoint part differs")
                parts.append(part)
            data = b"".join(parts)
            need(len(data) == current.MODEL_BYTES and digest(data) == MODEL_HASHES[role], "Reconstructed checkpoint differs")
            current.frozen(weights, data)
        current.checked(weights, MODEL_HASHES[role], current.MODEL_BYTES)
    plan["checkpoints"] = {role: {"filename": models[role]["model_file"], "bytes": current.MODEL_BYTES,
                                   "sha256": MODEL_HASHES[role]} for role in ROLES}
    return plan


def map_local_prediction(prediction, unclipped, group, native_index):
    mapped, row = crop.map_crop_prediction(prediction, unclipped, group["group_id"], group["crop_xyxy"], native_index)
    left, top, right, bottom = group["crop_xyxy"]
    box = prediction["bbox_xyxy"]
    if top > 0 and box[1] <= 1.:
        row["boundary_rejection_reasons"].append("box_touches_artificial_top_edge")
    if bottom < 720 and box[3] >= bottom - top - 1.:
        row["boundary_rejection_reasons"].append("box_touches_artificial_bottom_edge")
    row["retained_for_pool"] = not row["boundary_rejection_reasons"]
    return mapped, row


def confirmation(records, removal, crop_rows):
    """Use crop predictions only to approve an already proposed R69 deletion."""
    winner = records[removal["suppressor_original_index"]]
    loser = records[removal["original_index"]]
    candidates = []
    for row in crop_rows:
        candidate = row["mapped_prediction"]
        if not row["retained_for_pool"] or candidate["class_id"] != winner["class_id"]:
            continue
        overlaps = [_box_iou(candidate["bbox_xyxy"], p["bbox_xyxy"]) for p in (winner, loser)]
        if max(overlaps) < .50:
            continue
        agreements = [corner_agreement(candidate, p) for p in (winner, loser)]
        candidates.append({"native_index": row["native_index"], "iou_to_winner_loser": overlaps,
                           "corner_agreement_to_winner_loser": agreements,
                           "has_both_accepted_valid_corners": all(accepted(p) for p in candidate["keypoints"]),
                           "both_boxes_eligible": min(overlaps) >= .50,
                           "both_corner_agreements": all(a["both_distances_within5"] for a in agreements)})
    sole = candidates[0] if len(candidates) == 1 else None
    confirmed = sole is not None and sole["both_boxes_eligible"] and sole["has_both_accepted_valid_corners"] and sole["both_corner_agreements"]
    reasons = []
    if len(candidates) != 1:
        reasons.append("crop_overlap_candidate_count_is_not_one")
    elif not sole["both_boxes_eligible"]:
        reasons.append("sole_crop_record_does_not_match_both_boxes")
    if sole is not None and not sole["has_both_accepted_valid_corners"]:
        reasons.append("sole_crop_record_has_unavailable_corner")
    if sole is not None and not sole["both_corner_agreements"]:
        reasons.append("sole_crop_record_corners_do_not_agree_with_both_baseline_records")
    return {**removal, "confirmed": confirmed, "unconfirmed_reasons": reasons,
            "overlap_candidate_count": len(candidates), "crop_candidates": candidates}


def initialize_second(weights, predictor_type):
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import NUM_THREADS
    # Native select_device replaces the requested pre-setup intra-op count.
    need(torch.get_num_threads() == NUM_THREADS and torch.get_num_interop_threads() == 1,
         "Effective native CPU thread configuration changed")
    model = YOLO(str(weights))
    check_loaded_pose_model(model)
    model.model.requires_grad_(False)
    with torch.inference_mode():
        model.predict(source=np.zeros((720, 1280, 3), dtype=np.uint8), predictor=predictor_type,
                      device="cpu", conf=.25, **INFERENCE)
    need(not model.predictor.model.end2end and not model.predictor.model.fp16
         and str(model.predictor.model.device) == "cpu", "Expected ordinary FP32 CPU pose inference")
    need(not any(m.training for m in model.model.modules()), "Inference model is not fully in eval mode")
    return model, current.native_runtime(), current.state_hash(model.model)


def compare_archived(references, fresh_native, fresh_baseline, archived_native):
    archived, _ = current.completed_outputs(archived_native)
    before = archived["two_view"]
    differences, target_differences, comparisons = [], [], []
    for view in ("original", "reflected"):
        for image in sorted(fresh_native[view]):
            comparisons.append({"scope": "native_" + view, "image": image,
                **current.record_difference(archived_native[view][image], fresh_native[view][image])})
    for image in sorted(fresh_baseline):
        comparisons.append({"scope": "two_view", "image": image,
            **current.record_difference(before[image], fresh_baseline[image])})
    for reference in REFERENCES:
        old_measurement, old_scores, old_states = report(references[reference], before)
        new_measurement, new_scores, new_states = report(references[reference], fresh_baseline)
        for image in sorted(fresh_baseline):
            differences.append({"reference": reference, "image": image,
                "matching_and_count_identities_equal": score_identity(old_scores[image]) == score_identity(new_scores[image]),
                "known_corner_outcomes_equal": endpoint_outcomes(references[reference][image], before[image], old_scores[image])
                    == endpoint_outcomes(references[reference][image], fresh_baseline[image], new_scores[image]),
                "exact_score_object_equal": old_scores[image] == new_scores[image]})
        for old, new in zip(old_states, new_states):
            need((old["image"], old["reference_index"]) == (new["image"], new["reference_index"]), "Reference target order changed")
            if old != new:
                target_differences.append({"reference": reference, "before": old, "after": new})
    return {"control": "PR158 supplied-label archived L4 versus fresh CPU",
            "record_comparisons": comparisons, "per_image_gates": differences,
            "target_state_differences": target_differences,
            "all_records_exact": all(c["exact_record_equality"] for c in comparisons),
            "matching_and_corner_outcomes_all_equal": all(d["matching_and_count_identities_equal"] and d["known_corner_outcomes_equal"] for d in differences),
            "crop_inference_started": False}


def evaluate(references, outputs, selected, lineage):
    stable = {(r["image"], r["candidate_index"]): r["stable_id"] for r in lineage}
    matrices, measurements, scores, states, paired_rows, output_rows = [], {}, {}, {}, [], []
    for role, variants in outputs.items():
        measurements[role], scores[role], states[role] = {}, {}, {}
        for variant, predictions in variants.items():
            measurements[role][variant], scores[role][variant], states[role][variant] = {}, {}, {}
            for reference in REFERENCES:
                measurement, per_image, cases = report(references[reference], predictions)
                measurements[role][variant][reference], scores[role][variant][reference], states[role][variant][reference] = measurement, per_image, cases
                matrices.append({"model": role, "variant": variant, **matrix_row(reference, role + "/" + variant, measurement, cases, references[reference], predictions)})
                for image, records in predictions.items():
                    matches = {m["prediction_index"]: m["gold_index"] for m in per_image[image]["matches"]}
                    duplicates = set(per_image[image]["duplicate_prediction_indices"])
                    for pi in range(len(records)):
                        gi = matches.get(pi)
                        output_rows.append({"model": role, "variant": variant, "reference": reference,
                            "image": image, "prediction_index": pi, "baseline_prediction_index": selected[role][variant][image][pi],
                            "status": "matched" if gi is not None else "duplicate" if pi in duplicates else "other_extra", "reference_index": gi})
        for variant in VARIANTS[1:]:
            for reference in REFERENCES:
                before, after = states[role]["baseline"][reference], states[role][variant][reference]
                need(len(before) == len(after), "Paired target count changed")
                for a, b in zip(before, after):
                    image, gi = a["image"], a["reference_index"]
                    need((image, gi) == (b["image"], b["reference_index"]), "Paired target order changed")
                    bi, ai = a["prediction_index"], b["prediction_index"]
                    bp = outputs[role]["baseline"][image][bi] if bi is not None else None
                    ap = outputs[role][variant][image][ai] if ai is not None else None
                    original_ai = selected[role][variant][image][ai] if ai is not None else None
                    target = references[reference][image][gi]
                    paired_rows.append({"model": role, "variant": variant, "reference": reference,
                        "image": image, "reference_index": gi, "reference_id": f"{reference}/{image}/R{gi+1:03d}",
                        "stable_reference_id": stable[(image, gi)] if reference == "r67" else f"{reference}/{image}/R{gi+1:03d}",
                        "known_corners": sum(p[2] == 2 for p in target["keypoints"]),
                        "detection_gain": not a["detected"] and b["detected"], "detection_loss": a["detected"] and not b["detected"],
                        "source_changed": bi != original_ai,
                        "pair_within5_gain": not a["within5"] and b["within5"], "pair_within5_loss": a["within5"] and not b["within5"],
                        "pair_within10_gain": not a["within10"] and b["within10"], "pair_within10_loss": a["within10"] and not b["within10"],
                        "before": {**a, "baseline_prediction_index": bi, "known_corner_outcomes": known_corner_outcomes(target, bp)},
                        "after": {**b, "baseline_prediction_index": original_ai, "known_corner_outcomes": known_corner_outcomes(target, ap)}})
    paired = {}
    for role in ROLES:
        paired[role] = {}
        for variant in VARIANTS[1:]:
            paired[role][variant] = {}
            for reference in REFERENCES:
                rows = [r for r in paired_rows if (r["model"], r["variant"], r["reference"]) == (role, variant, reference)]
                names = ("detection_gain", "detection_loss", "source_changed", "pair_within5_gain", "pair_within5_loss", "pair_within10_gain", "pair_within10_loss")
                paired[role][variant][reference] = {name: sum(r[name] for r in rows) for name in names}
                for name in ("detection_gain", "detection_loss"):
                    paired[role][variant][reference][name + "_ids"] = [r["reference_id"] for r in rows if r[name]]
    counterexample = [r for r in paired_rows if r["model"] == "original_labels" and r["reference"] == "r67"
                     and r["image"] == "new_000009" and r["reference_index"] == 11]
    need(len(counterexample) == 2, "Counterexample trace missing")
    return matrices, paired, counterexample, {"measurements": measurements, "per-image": scores, "target-states": states,
                                              "paired-targets": paired_rows, "output-states": output_rows}


def analyze(root, inputs, output, plan):
    import cv2
    import torch
    from ultralytics.utils import NUM_THREADS, torch_utils
    root, inputs, output = Path(root), Path(inputs), Path(output)
    _, protocol_sha = protocol(root)
    need(not output.exists() or not any(output.iterdir()), "Existing R72 output preserved. Choose a fresh output directory.")
    output.mkdir(parents=True, exist_ok=True)
    references, reference_text, lineage, reference_hashes, _, _ = current.reference_inputs(root, inputs)
    archived = read(verified_zip(inputs / current.INPUTS["pr158"]["filename"], current.INPUTS["pr158"]["sha256"], current.INPUTS["pr158"]["bytes"]), "native-predictions.json.gz")
    images = {}
    for row in plan["images"]:
        path = inputs / "images" / (row["id"] + ".png")
        current.checked(path, row["image_sha256"])
        image = cv2.imread(str(path))
        need(image is not None and image.shape == (720, 1280, 3), "Photograph dimensions differ")
        images[row["id"]] = image
    native, associations, calls, baselines, runtimes, gates = {}, {}, [], {}, {}, {}
    models, frozen_states = {}, {}
    for role in ROLES:
        weights = inputs / plan["checkpoints"][role]["filename"]
        current.checked(weights, MODEL_HASHES[role], current.MODEL_BYTES)
        if not models:
            model, runtime, state = crop.initialize_predictor(weights)
        else:
            model, runtime, state = initialize_second(weights, type(models[ROLES[0]].predictor))
        runtime.update(cpu_threads=torch.get_num_threads(), cpu_interop_threads=torch.get_num_interop_threads(),
            requested_cpu_threads=2, requested_cpu_interop_threads=1, native_cpu_thread_default=NUM_THREADS,
            native_thread_setup_source_sha256=digest(Path(torch_utils.__file__).read_bytes()),
            cpu_thread_note="Ultralytics select_device resets the requested intra-op count to its native NUM_THREADS during CPU setup.")
        models[role], runtimes[role], frozen_states[role] = model, runtime, state
        native[role] = {"original": {}, "reflected": {}}
        for image, raster in images.items():
            for view, value in (("original", raster), ("reflected", np.ascontiguousarray(raster[:, ::-1, :]))):
                records, trace = crop.predict(model, value, 1280, f"{role}/baseline/{view}/{image}")
                need(trace["input_tensor_shape"] == [1, 3, 736, 1280], "Baseline tensor shape differs")
                native[role][view][image] = records
                calls.append({"model": role, "image": image, "variant": "baseline", "view": view, **trace})
        completed, associations[role] = current.completed_outputs(native[role])
        baselines[role] = completed["two_view"]
        if role == "reviewed_labels":
            gate = crop.check_control(root, references, native[role], baselines[role], output)
            need(gate["all_records_exact"], "Reviewed-model native and two-view records differ from the fixed CPU baseline")
        else:
            gate = compare_archived(references, native[role], baselines[role], archived[role])
        gates[role] = gate
    # All baselines and controls are established before the first crop is run.
    groups, decisions, crop_rows, selected, outputs = {}, {}, {}, {}, {}
    for role in ROLES:
        baseline, model = baselines[role], models[role]
        groups[role], decisions[role], crop_rows[role] = {}, {}, {}
        selected[role] = {variant: {} for variant in VARIANTS}
        outputs[role] = {variant: {} for variant in VARIANTS}
        for image, records in baseline.items():
            broad_groups = coverage_study.trigger_groups(records, "box_overlap")
            narrow_groups = coverage_study.trigger_groups(records, "box_and_corner_agreement")
            keep, removals = select(records, "corner_qualified_nms_060")
            requested = [group for group in broad_groups if any(r["original_index"] in group["prediction_indices"] for r in removals)]
            groups[role][image] = {"broad_groups": broad_groups, "narrow_groups": narrow_groups, "requested_groups": requested}
            crop_rows[role][image] = {}
            for group in requested:
                left, top, right, bottom = group["crop_xyxy"]
                raster = np.ascontiguousarray(images[image][top:bottom, left:right])
                predictions, trace = crop.predict(model, raster, 768, f"{role}/crop/{image}/{group['group_id']}")
                rows = [map_local_prediction(p, trace["unclipped_keypoints"][i], group, i)[1] for i, p in enumerate(predictions)]
                crop_rows[role][image][group["group_id"]] = rows
                calls.append({"model": role, "image": image, "variant": "crop_confirmed_suppression",
                              "group_id": group["group_id"], "crop_xyxy": group["crop_xyxy"], **trace})
            decisions[role][image] = []
            for removal in removals:
                containing = [g for g in requested if removal["original_index"] in g["prediction_indices"]]
                need(len(containing) == 1 and removal["suppressor_original_index"] in containing[0]["prediction_indices"],
                     "An R69 removal pair is outside its broad component crop")
                group = containing[0]
                decision = confirmation(records, removal, crop_rows[role][image][group["group_id"]])
                decisions[role][image].append({"group_id": group["group_id"], "crop_xyxy": group["crop_xyxy"], **decision})
            deleted = {r["original_index"] for r in decisions[role][image] if r["confirmed"]}
            selected[role]["baseline"][image] = list(range(len(records)))
            selected[role]["corner_qualified_suppression"][image] = keep
            selected[role]["crop_confirmed_suppression"][image] = [i for i in range(len(records)) if i not in deleted]
            need(set(keep) <= set(selected[role]["crop_confirmed_suppression"][image]), "Confirmed selection is not a subset of proposed removals")
            for variant in VARIANTS:
                ids = selected[role][variant][image]
                need(ids == sorted(ids), "Surviving baseline order changed")
                outputs[role][variant][image] = [deepcopy(records[i]) for i in ids]
                need(all(value == records[i] for i, value in zip(ids, outputs[role][variant][image])), "A surviving whole record changed")
        need(current.state_hash(model.model) == frozen_states[role], "Frozen model state changed")
        need(torch.get_num_interop_threads() == 1, "CPU inter-op thread count changed")
        current.checked(inputs / plan["checkpoints"][role]["filename"], MODEL_HASHES[role], current.MODEL_BYTES)
        runtimes[role].update(frozen_fused_state_sha256=frozen_states[role], frozen_fused_state_unchanged=True,
            checkpoint_file_unchanged=True, optimizer_updates=0,
            cpu_threads_after_inference=torch.get_num_threads(),
            cpu_interop_threads_after_inference=torch.get_num_interop_threads())
    matrix, paired, counterexample, evaluated = evaluate(references, outputs, selected, lineage)
    counts = {}
    for role in ROLES:
        rows = [r for by_group in crop_rows[role].values() for values in by_group.values() for r in values]
        removals = [r for values in decisions[role].values() for r in values]
        counts[role] = {"baseline_outputs": sum(len(v) for v in baselines[role].values()),
            "broad_groups": sum(len(v["broad_groups"]) for v in groups[role].values()),
            "narrow_groups": sum(len(v["narrow_groups"]) for v in groups[role].values()),
            "requested_crop_groups": sum(len(v["requested_groups"]) for v in groups[role].values()),
            "requested_photographs": sum(bool(v["requested_groups"]) for v in groups[role].values()),
            "r69_proposed_removals": len(removals), "crop_confirmed_removals": sum(r["confirmed"] for r in removals),
            "native_crop_outputs": len(rows), "boundary_rejected": sum(not r["retained_for_pool"] for r in rows),
            "invalid_native_crop_points": sum(bool(p["invalid_reasons"]) for r in rows for p in r["point_mapping"]),
            "unconfirmed_reasons": dict(Counter(reason for r in removals for reason in r["unconfirmed_reasons"]))}
    summary = {"schema": "cassette-targeted-crop-r72-v1", "status": "completed",
        "protocol_sha256": protocol_sha, "implementation_contract": IMPLEMENTATION_CONTRACT,
        "analysis_source_sha256": {"scripts/"+name: digest((root/"scripts"/name).read_bytes()) for name in SOURCES},
        "checkpoints": plan["checkpoints"], "image_inputs": [{"id": r["id"], "image_sha256": r["image_sha256"]} for r in plan["images"]],
        "reference_input_sha256": reference_hashes, "runtime": runtimes, "reviewed_control_records_exact": gates["reviewed_labels"]["all_records_exact"],
        "supplied_archive_matching_corner_outcomes_equal": gates["original_labels"]["matching_and_corner_outcomes_all_equal"],
        "matrix": matrix, "paired_changes": paired, "counterexample": counterexample, "crop_counts": counts,
        "record_counts": {"baseline_forward_calls": 80, "crop_forward_calls": len(calls) - 80,
                          "forward_calls": len(calls), "matrix_rows": len(matrix), "paired_targets": len(evaluated["paired-targets"])},
        "fresh_inference": True, "training": False, "optimizer_updates": 0, "labels_changed": False,
        "threshold_search": False, "automatic_promotion": False, "development_only": True,
        "interpretation": "A crop only confirms an R69 deletion. It adds no detection or coordinate and cannot directly recover an absent candidate."}
    records = {"native-baseline": native, "baseline-associations": associations, "control-gates": gates,
        "inference-calls": calls, "trigger-groups": groups, "crop-lineage": crop_rows, "confirmation-decisions": decisions,
        "selected-indices": selected, "predictions": outputs, "reference-labels": reference_text, "reference-lineage": lineage, **evaluated}
    return summary, records


def markdown(summary):
    lines = ["# Targeted crop confirmation", "",
        "The frozen reviewed-label and supplied-label models were run on the same 20 development photographs. "
        "A crop is requested only around an overlap component containing a deletion proposed by the existing corner-agreement rule. "
        "The crop can approve that deletion. Surviving full-image records keep their coordinates and scores.", "",
        "| Model | Variant | r67 misses | Extras | Duplicates | Both corners within 5 px | Both within 10 px |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for row in summary["matrix"]:
        if row["reference"] == "r67":
            lines.append(f"| {row['model']} | {row['variant']} | {row['missed']} | {row['extras']} | {row['duplicates']} | {row['within5']}/{row['eligible_pairs']} | {row['within10']}/{row['eligible_pairs']} |")
    lines += ["", "## Crop requests", ""]
    for role, count in summary["crop_counts"].items():
        lines.append(f"- {role}: {count['requested_crop_groups']} crops on {count['requested_photographs']} photographs, "
                     f"{count['r69_proposed_removals']} proposed removals and {count['crop_confirmed_removals']} confirmed removals.")
    lines += ["", "The complete package retains all four reference evaluations, prediction-only crop groups, pre-clamp coordinates, "
        "four-edge boundary decisions, confirmation tests and paired target outcomes. The supplied-label control includes a direct trace "
        "of new_000009/R012, the earlier corner-suppression counterexample.", "",
        "All three arms use each model's fresh CPU baseline. Reviewed-model records must exactly reproduce the earlier CPU baseline. "
        "The archive records supplied-model differences from its earlier L4 return. No training, label change, threshold search or deployment promotion is performed.", ""]
    return "\n".join(lines)


def write_outputs(root, output, summary, records):
    output = Path(output)
    payload = {"summary.json": encoded(summary), "results.md": markdown(summary).encode(),
               "protocol.json": (Path(root) / PROTOCOL_PATH).read_bytes()}
    payload.update({name+".json.gz": gzip.compress(encoded(value), mtime=0) for name, value in records.items()})
    table = io.StringIO(newline="")
    rows = []
    for row in summary["matrix"]:
        flat = {k: v for k, v in row.items() if k != "known_corner_groups"}
        for known, values in row["known_corner_groups"].items():
            flat.update({f"known{known}_{key}": value for key, value in values.items()})
        rows.append(flat)
    writer = csv.DictWriter(table, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    payload["matrix.csv"] = table.getvalue().encode()
    payload["inventory.json"] = encoded({name: {"bytes": len(data), "sha256": digest(data)} for name, data in payload.items()})
    for name, data in payload.items():
        current.frozen(output / name, data)


def package_results(output, source_commit):
    need(re.fullmatch("[0-9a-f]{40}", source_commit) is not None, "A complete source commit is required")
    output = Path(output)
    inventory = json.loads((output / "inventory.json").read_bytes())
    payload = {name: (output / name).read_bytes() for name in inventory}
    for name, spec in inventory.items():
        need(spec == {"bytes": len(payload[name]), "sha256": digest(payload[name])}, "Saved output differs: " + name)
    summary = json.loads(payload["summary.json"])
    payload["source.json"] = encoded({"source_commit": source_commit,
        "analysis_source_sha256": summary["analysis_source_sha256"], "protocol_sha256": summary["protocol_sha256"],
        "checkpoints": summary["checkpoints"], "fresh_inference": True, "training": False, "optimizer_updates": 0})
    payload["inventory.json"] = encoded({name: {"bytes": len(data), "sha256": digest(data)} for name, data in payload.items()})
    path = output / RESULT_NAME
    current.fixed_zip(path, payload)
    need(verified_zip(path) == payload, "Final result package differs")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-commit")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.output.parent / "runtime-config"))
    plan = prepare(root, args.inputs)
    summary, records = analyze(root, args.inputs, args.output, plan)
    write_outputs(root, args.output, summary, records)
    if args.source_commit:
        package_results(args.output, args.source_commit)
    print(markdown(summary))


if __name__ == "__main__":
    main()
