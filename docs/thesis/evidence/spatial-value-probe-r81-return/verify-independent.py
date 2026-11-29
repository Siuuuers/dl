#!/usr/bin/env python3
"""Replay R81 through unchanged R78 gates/scoring and independent image arithmetic.

No checkpoint is imported and no model inference is performed.  The R81 driver,
measure, analyze, transform and verify functions are never imported or called.
"""
from __future__ import annotations
import argparse
import ast
import csv
import gzip
import hashlib
import importlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

COMMIT = "f67e638fb26a7df240e733ab276b432d11fb5617"
ARCHIVE_SHA = "54b871836b78c1af0b6cddf76b82318fc9d82d241cc3f29494d8a580dba3d2d9"
ARCHIVE_NAME = "baomai-spatial-value-probe-r81-results.zip"
TREATMENTS = ("identity", "global_curve", "local_curve")
CHECKPOINTS = ("r76_native_decay", "r76_constant_many", "r77_native_decay", "r77_constant_many")


def digest(data): return hashlib.sha256(data).hexdigest()
def sha(path): return digest(Path(path).read_bytes())
def byte_sha(array): return digest(np.ascontiguousarray(array).tobytes())


def json_write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def csv_write(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rename_keys(value):
    if isinstance(value, dict): return {("identity" if k == "1.0" else k): rename_keys(v) for k, v in value.items()}
    if isinstance(value, list): return [rename_keys(v) for v in value]
    return value


def independent_context(value):
    positions = np.arange(-96, 97, dtype=np.float64)
    kernel = np.exp(-(positions * positions) / (2 * 32. * 32.))
    kernel /= kernel.sum()
    horizontal = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="valid"),
        1, np.pad(value, ((0, 0), (96, 96)), mode="reflect"))
    return np.apply_along_axis(lambda column: np.convolve(column, kernel, mode="valid"),
        0, np.pad(horizontal, ((96, 96), (0, 0)), mode="reflect"))


def distribution(array):
    return {"minimum": float(np.min(array)), "maximum": float(np.max(array)), "mean": float(np.mean(array)),
            "quantiles": {str(q): float(np.quantile(array, q, method="linear")) for q in (.05, .25, .5, .75, .95)}}


def photo_receipt(image, output, treatment, value, illumination, mask, gain):
    normalized = image.astype(np.float64) / 255.
    scaled = 255. * gain[:, :, None] * normalized
    delta = output.astype(np.int16) - image.astype(np.int16)
    continuous = normalized * gain[:, :, None]
    ratio_error = max(float(np.max(np.abs(continuous[:, :, a] * normalized[:, :, b] -
        continuous[:, :, b] * normalized[:, :, a]))) for a, b in ((0, 1), (0, 2), (1, 2)))
    nonblack = value > 0.
    before = normalized[nonblack]
    after = output[nonblack].astype(np.float64)
    share_error = float(np.max(np.abs(before / before.sum(axis=1, keepdims=True) - after / after.sum(axis=1, keepdims=True)))) if len(after) else 0.
    arrays = {"value": value, "mask": mask, "gain": gain}
    if illumination is not None: arrays["illumination"] = illumination
    return {"treatment": treatment, "pixels": int(value.size), "channels": int(image.size),
        "decoded_bgr_sha256": byte_sha(image), "transformed_bgr_sha256": byte_sha(output),
        "reflected_bgr_sha256": byte_sha(output[:, ::-1]),
        "float64_little_endian_sha256": {k: digest(np.ascontiguousarray(v, dtype="<f8").tobytes()) for k, v in arrays.items()},
        "continuous_channel_range": [float(scaled.min()), float(scaled.max())],
        "output_channel_range": [int(output.min()), int(output.max())], "hard_clipping_applied": False,
        "changed_pixels": int(np.any(delta != 0, axis=2).sum()), "changed_pixel_fraction": float(np.any(delta != 0, axis=2).mean()),
        "changed_channels": int((delta != 0).sum()), "maximum_channel_increment": int(delta.max()),
        "mean_channel_increment": float(delta.mean()), "black_pixels": int((value == 0.).sum()),
        "maximum_value_pixels": int((value == 1.).sum()), "black_pixels_preserved": True,
        "maximum_value_pixels_preserved": True, "common_gain_crossproduct_max_abs_error": ratio_error,
        "maximum_channel_share_change_after_quantization": share_error, "value": distribution(value),
        "mask": {**distribution(mask), "zero_fraction": float((mask == 0.).mean()), "one_fraction": float((mask == 1.).mean())},
        "gain": distribution(gain), "illumination": distribution(illumination) if illumination is not None else None}


def known(target): return sum(point[2] > 0 for point in target["keypoints"])
def reference_id(case): return case["image"] + "/R" + str(case["reference_index"] + 1).zfill(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo, source_root, work, out = (p.resolve() for p in (args.repo, args.source, args.work, args.out))
    out.mkdir(parents=True, exist_ok=True)
    archive_path = work / ARCHIVE_NAME
    assert sha(archive_path) == ARCHIVE_SHA
    assert subprocess.check_output(["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True).strip() == COMMIT
    assert not subprocess.check_output(["git", "-C", str(source_root), "status", "--porcelain", "--untracked-files=all"], text=True).strip()
    with ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(set(archive.namelist()))
        files = {name: archive.read(name) for name in archive.namelist()}
    inventory = json.loads(files["inventory.json"])
    assert set(files) == set(inventory) | {"inventory.json"}
    assert inventory == {name: {"bytes": len(data), "sha256": digest(data)} for name, data in files.items() if name != "inventory.json"}
    source = json.loads(files["source.json"])
    assert source["commit"] == COMMIT
    for path, expected in source["files_sha256"].items():
        assert not Path(path).is_absolute() and ".." not in Path(path).parts
        assert digest(files["source/" + path]) == expected == sha(source_root / path)
        assert digest(subprocess.check_output(["git", "-C", str(source_root), "show", COMMIT + ":" + path])) == expected
    assert source["driver_sha256"] == source["files_sha256"]["scripts/run_spatial_value_probe_r81.py"]
    assert len(source["files_sha256"]) == 99
    if (out / ARCHIVE_NAME).exists(): assert sha(out / ARCHIVE_NAME) == ARCHIVE_SHA
    else: shutil.copyfile(archive_path, out / ARCHIVE_NAME)
    for name, data in files.items():
        if "/" not in name:
            if (out / name).exists(): assert (out / name).read_bytes() == data
            else: (out / name).write_bytes(data)

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source_root / "scripts"))
    old = importlib.import_module("run_intensity_probe_r78")
    protocol = json.loads(files["protocol.json"])
    assert files["protocol.json"] == files["source/docs/thesis/evidence/spatial-value-probe-r81/protocol.json"]
    inherited = json.loads(files["source/docs/thesis/evidence/intensity-probe-r78-return/source.json"])
    for path, value in inherited["files_sha256"].items(): assert source["files_sha256"][path] == value
    for key in ("inference", "scoring", "references", "identity_tolerances", "identity_gate", "inference_calls", "packages", "inference_source_sha256"):
        assert protocol[key] == old.protocol()[key]
    assert protocol["transform"]["annotation_access"] is False
    assert "does not isolate spatial placement from strength" in protocol["interpretation"]
    payload = {name[len("inputs/"):]: data for name, data in files.items() if name.startswith("inputs/")}
    inputs = old.load_inputs(payload)
    native = json.loads(gzip.decompress(files["native-predictions.json.gz"]))
    assert set(native) == set(CHECKPOINTS) == set(inputs["expected"])
    gates = {key: old.baseline_gate(inputs["references"], inputs["expected"][key], native[key]["identity"]) for key in CHECKPOINTS}
    assert gates == json.loads(files["baseline-gates.json"])
    passed = all(g["passed"] for g in gates.values())
    assert all(set(arms) == (set(TREATMENTS) if passed else {"identity"}) for arms in native.values())
    ids = sorted(row["id"] for row in inputs["images"])
    calls_expected = [[key, "identity", view, image] for key in CHECKPOINTS for image in ids for view in ("original", "reflected")]
    if passed:
        calls_expected += [[key, treatment, view, image] for key in CHECKPOINTS for treatment in TREATMENTS[1:] for image in ids for view in ("original", "reflected")]
    calls = json.loads(files["calls.json"])
    assert calls == calls_expected and len(set(map(tuple, calls))) == len(calls)
    summary = json.loads(files["summary.json"])
    assert summary["status"] == ("completed" if passed else "blocked_identity")
    assert summary["interpretation_allowed"] == passed and summary["inference_calls"] == len(calls)
    assert summary["training"] is False and summary["fresh_inference"] is True and summary["automatic_promotion"] is False and summary["development_only"] is True
    assert summary["treatments"] == list(TREATMENTS)
    assert summary["model_sha256"] == {name + "_" + arm: d["models"][arm] for name, d in old.RETURNS.items() for arm in old.ARMS}
    for key, value in summary["model_sha256"].items(): assert sha(work / "models" / (key + ".pt")) == value
    runtime = json.loads(files["runtime.json"])
    assert runtime["packages"] | protocol["packages"] == runtime["packages"]
    assert runtime["inference"] == protocol["inference"] and runtime["inference_sources_verified"] == protocol["inference_source_sha256"]
    assert runtime["tf32"] is False and runtime["cudnn_benchmark"] is False and runtime["cudnn_deterministic"] is True

    returned_details = json.loads(gzip.decompress(files["replay-details.json.gz"]))
    replayed, details, changes, primary, empty_rows = {}, {}, {}, [], []
    score_comparisons = case_states = change_groups = 0
    if passed:
        for key in CHECKPOINTS:
            adapted = {("1.0" if name == "identity" else name): value for name, value in native[key].items()}
            measurement, detail = old.measure(inputs["references"], adapted)
            measurement, detail = rename_keys(measurement), rename_keys(detail)
            measurement["baseline_arm"] = "identity"
            assert measurement == summary["measurement"][key]
            assert detail == returned_details[key]
            replayed[key], details[key] = measurement, detail
            changes[key] = {}
            for reference, arms in detail["cases"].items():
                changes[key][reference] = {}
                for treatment, outputs in arms.items():
                    changes[key][reference][treatment] = {}
                    for output, cases in outputs.items():
                        baseline = arms["identity"][output]
                        assert [(r["image"], r["reference_index"]) for r in baseline] == [(r["image"], r["reference_index"]) for r in cases]
                        gained = [reference_id(b) for a, b in zip(baseline, cases) if not a["detected"] and b["detected"]]
                        lost = [reference_id(b) for a, b in zip(baseline, cases) if a["detected"] and not b["detected"]]
                        assert measurement["detection_changes"][reference][treatment][output] == {"gained": gained, "lost": lost}
                        result = {"gained": gained, "lost": lost, "gained_by_known_corners": {str(k): [] for k in (0, 1, 2)}, "lost_by_known_corners": {str(k): [] for k in (0, 1, 2)}}
                        for outcome, values in (("gained", gained), ("lost", lost)):
                            for identity in values:
                                image, rid = identity.split("/")
                                result[outcome + "_by_known_corners"][str(known(inputs["references"][reference][image][int(rid[1:]) - 1]))].append(identity)
                        result["corner_pairs"] = {}
                        for tolerance in (5, 10):
                            gain_pair = [reference_id(b) for a, b in zip(baseline, cases) if not a[f"within{tolerance}"] and b[f"within{tolerance}"]]
                            lose_pair = [reference_id(b) for a, b in zip(baseline, cases) if a[f"within{tolerance}"] and not b[f"within{tolerance}"]]
                            value = {"gained": len(gain_pair), "lost": len(lose_pair), "gained_ids": gain_pair, "lost_ids": lose_pair}
                            if treatment != "identity": assert value == measurement["paired_changes"][reference][treatment][output][str(tolerance)]
                            result["corner_pairs"][str(tolerance)] = value
                        changes[key][reference][treatment][output] = result
                        score_comparisons += 1
                        case_states += len(cases)
                        change_groups += treatment != "identity"
            for treatment in TREATMENTS:
                row = measurement["references"]["r73"][treatment]["two_view"]
                detection, pairs = row["detection"], row["pairs"]
                item = dict(checkpoint=key, treatment=treatment, reference="r73", output="two_view", fronts=detection["gold_count"],
                    tp=detection["tp"], fn=detection["fn"], fp=detection["fp"], duplicate_fp=detection["duplicate_fp"], other_fp=detection["other_fp"],
                    pair_eligible=pairs["eligible"], pair_returned=pairs["returned_pairs"], pair_within5=pairs["within5"], pair_within10=pairs["within10"],
                    mean_maximum_corner_error_px=row["mean_maximum_corner_error_px"])
                for k in (0, 1, 2): item[f"known_{k}_missed"] = row["known_corner_groups"][str(k)]["missed"]
                primary.append(item)
                for image in ids:
                    if not inputs["references"]["r73"][image]:
                        score = detail["per-image"]["r73"][treatment]["two_view"][image]
                        empty_rows.append(dict(checkpoint=key, treatment=treatment, image=image, predictions=score["fp"], duplicates=score["duplicate_fp"]))
            print("Independent R78 score replay:", key, flush=True)
        assert score_comparisons == 96 and case_states == 63408 and change_groups == 64
    else:
        assert summary["measurement"] == returned_details == {}
    maximum_drift = {name: max(g["maximum_drift"][name] for g in gates.values()) for name in old.TOLERANCES}

    photometry = json.loads(files["photometry.json"])
    assert set(photometry) == set(TREATMENTS) and all(set(v) == set(ids) for v in photometry.values())
    pixel_checks, front_rows, photometry_summary = {}, [], {}
    max_context_error = 0.
    for row in inputs["images"]:
        image_id, expected_sha = row["id"], row["image_sha256"]
        image_path = work / "images" / (image_id + ".png")
        assert sha(image_path) == expected_sha
        image = np.ascontiguousarray(np.asarray(Image.open(image_path).convert("RGB"))[:, :, ::-1])
        assert image.dtype == np.uint8 and image.shape == (720, 1280, 3)
        normalized = image.astype(np.float64) / 255.
        value = normalized.max(axis=2)
        independent = independent_context(value)
        context = cv2.GaussianBlur(value, (193, 193), sigmaX=32., sigmaY=32., borderType=cv2.BORDER_REFLECT_101)
        error = float(np.max(np.abs(independent - context)))
        assert error < 3e-15
        max_context_error = max(max_context_error, error)
        u = np.clip((.75 - context) / .5, 0., 1.)
        mask_local = 3. * u ** 2 - 2. * u ** 3
        independent_u = np.maximum(0., np.minimum(1., (.75 - independent) / .5))
        independent_mask = 3. * independent_u ** 2 - 2. * independent_u ** 3
        pixel_checks[image_id] = {"original_sha256": expected_sha, "maximum_independent_context_difference": error, "treatments": {}}
        before_brightness = .0722 * image[:, :, 0] + .7152 * image[:, :, 1] + .2126 * image[:, :, 2]
        for treatment in TREATMENTS:
            mask = mask_local if treatment == "local_curve" else np.full(value.shape, 0. if treatment == "identity" else 1.)
            gain = 1. + .5 * mask * (1. - value)
            independent_gain = 1. + .5 * (independent_mask if treatment == "local_curve" else mask) * (1. - value)
            continuous = 255. * independent_gain[:, :, None] * normalized
            assert continuous.min() >= 0. and continuous.max() <= 255.
            result = np.ascontiguousarray(image.copy() if treatment == "identity" else np.rint(continuous).astype(np.uint8))
            assert np.all(result >= image)
            assert np.array_equal(result[value == 0.], image[value == 0.]) and np.array_equal(result[value == 1.], image[value == 1.])
            assert byte_sha(result) == photometry[treatment][image_id]["transformed_bgr_sha256"]
            checked_receipt = photo_receipt(image, result, treatment, value, context if treatment == "local_curve" else None, mask, gain)
            assert checked_receipt == photometry[treatment][image_id], (image_id, treatment)
            pixel_checks[image_id]["treatments"][treatment] = {"output_sha256": byte_sha(result), "reflected_sha256": byte_sha(result[:, ::-1])}
            changed = np.any(result != image, axis=2)
            after_brightness = .0722 * result[:, :, 0] + .7152 * result[:, :, 1] + .2126 * result[:, :, 2]
            for i, target in enumerate(inputs["references"]["r73"][image_id]):
                x0, y0, x1, y1 = [math.ceil(v - .5) for v in target["bbox_xyxy"]]
                x0, x1 = max(0, x0), min(1280, x1)
                y0, y1 = max(0, y0), min(720, y1)
                region = np.s_[y0:y1, x0:x1]
                assert changed[region].size > 0
                front_rows.append(dict(image=image_id, reference_id=image_id + "/R" + str(i + 1).zfill(3), known_corners=known(target),
                    treatment=treatment, region_pixels=int(changed[region].size), changed_pixel_fraction=float(changed[region].mean()),
                    median_mask=float(np.median(mask[region])), median_gain=float(np.median(gain[region])),
                    before_brightness_median=float(np.median(before_brightness[region])), after_brightness_median=float(np.median(after_brightness[region]))))
        print("Independent pixel replay:", image_id, flush=True)
    for treatment in TREATMENTS:
        rows = list(photometry[treatment].values())
        photometry_summary[treatment] = {
            "changed_pixel_fraction": distribution(np.array([r["changed_pixel_fraction"] for r in rows])),
            "per_photo_mean_channel_increment": distribution(np.array([r["mean_channel_increment"] for r in rows])),
            "maximum_channel_increment": max(r["maximum_channel_increment"] for r in rows),
            "mask_mean": distribution(np.array([r["mask"]["mean"] for r in rows])),
            "hard_clipping_applied_any": any(r["hard_clipping_applied"] for r in rows)}

    execution = json.loads((out / "notebook-execution.json").read_text())
    notebook_path = repo / "notebooks/baomai_spatial_value_probe_r81.ipynb"
    original = json.loads(notebook_path.read_text())
    executed = json.loads((out / "executed-notebook.ipynb").read_text())
    assert sha(notebook_path) == execution["notebook_sha256"]
    assert sha(out / "executed-notebook.ipynb") == execution["executed_notebook_sha256"]
    assert execution["source_commit"] == COMMIT and execution["driver_sha256"] == source["driver_sha256"]
    assert execution["status"] == "passed" and execution["unchanged_code_cells_executed"] == 4
    assert execution["inference_calls"] == len(calls) and execution["result_status"] == summary["status"]
    assert execution["archive"]["sha256"] == ARCHIVE_SHA and execution["archive"]["bytes"] == archive_path.stat().st_size
    code_indices = [i for i, c in enumerate(original["cells"]) if c["cell_type"] == "code"]
    assert len(code_indices) == len(execution["cells"]) == 4
    for i, (index, receipt) in enumerate(zip(code_indices, execution["cells"]), 1):
        code = "".join(original["cells"][index]["source"])
        assert code == "".join(executed["cells"][index]["source"])
        assert digest(code.encode()) == receipt["code_sha256"] and receipt["cell_index"] == index
        assert receipt["status"] == "passed" and receipt["execution_count"] == i
        assert sha(out / f"cell-{i}.log") == receipt["output_sha256"]
    assert sha(out / "execution.log") == execution["combined_log_sha256"]
    assert sha(out / "new_000090-fixed-treatment-panel.png") == execution["before_inference_panel_review"]["panel_sha256"]
    assert execution["before_inference_panel_review"]["fresh_inference_before_review"] is False

    json_write(out / "independent-case-changes.json", changes)
    json_write(out / "independent-pixel-validation.json", {"images": pixel_checks, "summary": photometry_summary,
        "maximum_context_difference": max_context_error, "method": "Independent separable Gaussian and pixel arrays; full direct numerical receipt reconstruction without importing the R81 producer."})
    if primary: csv_write(out / "independent-primary-two-view.csv", primary)
    if empty_rows: csv_write(out / "independent-empty-images.csv", empty_rows)
    csv_write(out / "independent-front-transform-regions.csv", front_rows)
    empty_by_treatment = {name: sum(r["predictions"] for r in empty_rows if r["treatment"] == name) for name in TREATMENTS}
    output_names = [name for name in files if "/" not in name]
    output_names += [ARCHIVE_NAME, "notebook-execution.json", "executed-notebook.ipynb", "execution.log",
        "cell-1.log", "cell-2.log", "cell-3.log", "cell-4.log", "verification.json", "new_000090-fixed-treatment-panel.png",
        "independent-case-changes.json", "independent-pixel-validation.json", "independent-front-transform-regions.csv"]
    if primary: output_names += ["independent-primary-two-view.csv", "independent-empty-images.csv"]
    result = {"schema": "spatial-value-probe-r81-independent-return-v1", "status": "passed", "interpretation_allowed": passed,
        "source_commit": COMMIT, "driver_sha256": source["driver_sha256"], "protocol_sha256": digest(files["protocol.json"]),
        "archive_file": ARCHIVE_NAME, "archive_path_base": "return_evidence_directory", "archive_sha256": ARCHIVE_SHA,
        "verifier_sha256": sha(__file__), "source_files_sha256": source["files_sha256"],
        "source_path_base": "repository_root", "input_path_base": "archive_member",
        "input_files_sha256": {name: digest(data) for name, data in files.items() if name.startswith("inputs/")},
        "output_path_base": "return_evidence_directory", "outputs_sha256": {name: sha(out / name) for name in sorted(output_names)},
        "original_notebook_path": "notebooks/baomai_spatial_value_probe_r81.ipynb", "original_notebook_sha256": sha(notebook_path),
        "original_images_sha256": {row["id"]: row["image_sha256"] for row in inputs["images"]},
        "inference_calls": {"total": len(calls), "controls": 160, "treatments": len(calls) - 160, "all_controls_first": True},
        "maximum_identity_drift": maximum_drift, "identity_gates": gates,
        "primary_two_view_rows": primary, "photometry_summary": photometry_summary,
        "empty_image_predictions_by_treatment": empty_by_treatment,
        "checks": {"archive_inventory_crc_and_all_inputs": "passed", "source_files": len(source["files_sha256"]),
            "all_unchanged_r78_gates": passed, "outcome_comparisons": score_comparisons, "case_states_compared": case_states,
            "nonidentity_case_change_groups": change_groups, "all_detection_and_5_10px_case_changes": "passed",
            "independent_pixel_arrays": 60, "full_photometry_receipts": 60,
            "maximum_independent_gaussian_absolute_difference": max_context_error,
            "notebook_cells_and_logs_bound": 4, "front_region_rows": len(front_rows)},
        "methods": {"r81_producer_imported": False, "r81_measure_used": False, "unchanged_r78_gate_and_measure_used": True,
            "scoring_adapter": "Independent recursive key restoration after direct unchanged R78 measure; every returned summary/detail object compared.",
            "pixel_method": "Independent NumPy separable exponential Gaussian, reflect padding and shared-channel gain; exact quantized bytes checked. OpenCV used only for direct float-hash receipt reconstruction after independent context agreement."},
        "model_forwards_in_this_verification": 0, "checkpoint_loads": 0, "optimizer_updates": 0,
        "interpretation_limits": [
            "Complete recipes differ in spatial weighting and average enhancement strength; no isolated location effect is established.",
            "Local is content-dependent, not a small fixed ROI; changed-pixel fractions must be reported.",
            "No hard numeric clipping does not guarantee preserved detector features or prove the cause of a lost front.",
            "Gained/lost IDs derive from retained predictions and matching, not a raw confidence/NMS stage audit.",
            "Reference rectangles are used only for post-inference descriptive region measurements, not filter generation.",
            "Empty-image outputs are separately counted; good empty-image behavior does not negate occupied-scene regressions.",
            "The 20 reused development photos and repeated checkpoints do not establish unseen-session performance or temporal stability."]}
    result["primary_detection_changes"] = {
        key: {treatment: {field: changes[key]["r73"][treatment]["two_view"][field]
                           for field in ("gained", "lost", "gained_by_known_corners", "lost_by_known_corners")}
              for treatment in TREATMENTS[1:]} for key in CHECKPOINTS} if passed else {}
    if passed:
        rows_by_key = {(row["checkpoint"], row["treatment"]): row for row in primary}
        joint = {}
        for treatment in TREATMENTS[1:]:
            joint[treatment] = {}
            for key in CHECKPOINTS:
                control, altered = rows_by_key[(key, "identity")], rows_by_key[(key, treatment)]
                deltas = [altered[name] - control[name] for name in ("fn", "fp", "duplicate_fp")]
                deltas += [control[name] - altered[name] for name in ("pair_within5", "pair_within10")]
                joint[treatment][key] = all(value <= 0 for value in deltas) and any(value < 0 for value in deltas)
        result["decision"] = {
            "scope": "Descriptive same-checkpoint comparison on the primary R73 two-view outputs; no automatic promotion.",
            "joint_improvement_rule": "No worse on misses, all extras, duplicate extras and both 5px/10px eligible-pair success counts, with at least one strict improvement.",
            "joint_improvement_by_checkpoint": joint,
            "recommend_identity": not any(value for checkpoints in joint.values() for value in checkpoints.values()),
            "complete_front_losses": {treatment: {key: changes[key]["r73"][treatment]["two_view"]["lost_by_known_corners"]["2"] for key in CHECKPOINTS} for treatment in TREATMENTS[1:]},
            "case_cause_limit": "A detected-to-missed matching transition does not identify a raw confidence, suppression, localisation or feature-loss cause. No hard output clipping is applied, but that alone does not guarantee preserved detector behaviour."}
    json_write(out / "independent-validation.json", result)
    print(json.dumps({"status": "passed", "calls": result["inference_calls"], "checks": result["checks"],
        "maximum_identity_drift": maximum_drift, "primary_two_view_rows": primary, "empty_images": empty_by_treatment,
        "photometry_summary": photometry_summary}, indent=2))


if __name__ == "__main__": main()
