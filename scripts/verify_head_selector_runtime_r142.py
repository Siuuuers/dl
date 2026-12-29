#!/usr/bin/env python3
"""Replay the sealed R142 inference adapter without detector or fitting imports.

Checks the same fixed policy on 20 saved DEV frames, 30 saved calibration
frames, and the TRAIN frame with an invalid protected primary box. Expected
outputs are compared after admission; no reference label is given to the adapter.
No model inference, classifier fit, threshold search or recognition rescoring.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.abc
import json
from pathlib import Path
import platform
import sys
import time

FORBIDDEN = {"torch", "torchvision", "ultralytics", "sklearn", "scipy"}


class NoModelsOrFitting(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in FORBIDDEN:
            raise RuntimeError("Runtime verification prohibits this import: " + fullname)


sys.meta_path.insert(0, NoModelsOrFitting())
sys.dont_write_bytecode = True
import numpy as np
import head_selector_r142 as helper
from run_head_selector_r142 import policy_outputs, score_frames
from run_current_heads_r75 import mapped_records
from run_one2one_background_r94 import fixed_suppression

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_SHA = "2b18ee90a130d77da15c5568925e8d7d907eda8903dfdb86ce8513e93e53c32e"
NATIVE_PREDICTIONS_SHA = "cfd6958682633a511fce246beb04bc2254ddd1a02c0a79b5523ecf591b68600c"
INVALID_IMAGE = "new_000031"
INVALID_ID = "one2one/A14591"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked(path, expected):
    need(Path(path).is_file() and sha(path) == expected, "Input hash differs: " + Path(path).name)
    return Path(path)


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def dev_frames(native, protocol):
    """Use only saved model records/arrays; never open reference annotation TXT."""
    payload = read(checked(native / "evaluation/native-predictions.json.gz", NATIVE_PREDICTIONS_SHA))
    frames = {}
    with np.load(checked(native / "evaluation/native-stage-arrays.npz", protocol["inputs"]["development_arrays_sha256"]),
                 allow_pickle=False) as arrays:
        images = sorted(payload["predictions"]["candidate"]["one2one"])
        need(len(images) == 20, "Development image inventory differs")
        for image in images:
            frame = {}
            for head in ("one2one", "one2many"):
                prefix = f"candidate/{head}/{image}"
                records = mapped_records(arrays[prefix + "/preclip_rows"])
                anchors = arrays[prefix + "/selected_anchor_ids"].tolist()
                need(records == payload["predictions"]["candidate"][head][image]
                     and anchors == payload["anchor_ids"]["candidate"][head][image], "Saved native records differ")
                final, suppression = fixed_suppression(records, head)
                frame[head] = {"predictions": final,
                    "final_anchor_ids": [anchors[i] for i in suppression["retained_native_prediction_indices"]]}
            prefix = "candidate/one2one/" + image
            stage, anchors = arrays[prefix + "/stage_input"], arrays[prefix + "/pool_anchor_ids"]
            need(stage.shape == (1, 300, 12) and anchors.shape == (300,), "Support pool shape differs")
            rows = mapped_records(stage[0])
            valid = [i for i, row in enumerate(rows) if row["bbox_xyxy"][2] > row["bbox_xyxy"][0]
                     and row["bbox_xyxy"][3] > row["bbox_xyxy"][1]]
            frame["primary_pool_predictions"] = [rows[i] for i in valid]
            frame["primary_pool_anchor_ids"] = [int(anchors[i]) for i in valid]
            frames[image] = frame
    return frames


def saved_scores(rows, frames):
    result = {image: [None] * len(frame["one2many"]["predictions"]) for image, frame in frames.items()}
    seen = set()
    for row in rows:
        image, index = row["image"], row["alternate_index"]
        need(image in frames and (image, index) not in seen, "Saved score row inventory differs")
        need(row["anchor"] == frames[image]["one2many"]["final_anchor_ids"][index], "Saved score anchor differs")
        result[image][index] = row["margin"]
        seen.add((image, index))
    need(len(seen) == sum(map(len, result.values())), "Saved margins incomplete")
    return result


def without_margin(rows):
    return [{k: v for k, v in row.items() if k != "margin"} for row in rows]


def check_group(name, frames, expected, expected_margins, model, threshold):
    rows, failures, check_count = [], [], 0
    model_before = fingerprint(model)
    for image, frame in sorted(frames.items()):
        before = fingerprint(frame)
        primary, alternate = frame["one2one"], frame["one2many"]
        started = time.perf_counter()
        actual = helper.apply_frame(primary["predictions"], primary["final_anchor_ids"],
            alternate["predictions"], alternate["final_anchor_ids"], frame["primary_pool_predictions"],
            model, threshold, image_size=(1280, 720))
        elapsed = time.perf_counter() - started
        previous = expected[image]
        checks = {
            "head_qualified_output_id_order_exact": actual["final_prediction_ids"] == previous["final_prediction_ids"],
            "all_output_records_exact": actual["predictions"] == previous["predictions"],
            "primary_prefix_records_exact": actual["predictions"][:len(primary["predictions"])] == primary["predictions"],
            "primary_prefix_ids_exact": actual["final_prediction_ids"][:len(primary["predictions"])] == [f"one2one/A{a}" for a in primary["final_anchor_ids"]],
            "added_decisions_exact": without_margin(actual["added"]) == without_margin(previous["added"]),
            "blocked_decisions_exact": without_margin(actual["blocked"]) == without_margin(previous["blocked"]),
            "inputs_unmodified": fingerprint(frame) == before,
            "model_unmodified": fingerprint(model) == model_before,
            "fixed_threshold_unchanged": actual["threshold_logit"] == threshold == previous["threshold_logit"],
        }
        old = expected_margins[image]
        checks["margin_availability_exact"] = len(actual["margins"]) == len(old) and all(
            (a is None) == (b is None) for a, b in zip(actual["margins"], old))
        difference = [abs(a - b) for a, b in zip(actual["margins"], old) if a is not None and b is not None]
        check_count += len(checks)
        failures.extend(f"{name}/{image}: {key}" for key, value in checks.items() if not value)
        rows.append({"image": image, "checks": checks, "primary_records": len(primary["predictions"]),
            "alternate_records": len(alternate["predictions"]), "outputs": len(actual["predictions"]),
            "added_ids": [r["prediction_id"] for r in actual["added"]],
            "output_ids": actual["final_prediction_ids"], "output_records_sha256": fingerprint(actual["predictions"]),
            "margin_max_absolute_error": max(difference, default=0.0),
            "margin_values_compared": len(difference), "adapter_elapsed_seconds": elapsed})
    return {"images": len(frames), "checks": check_count, "passed": not failures,
        "failures": failures, "maximum_margin_absolute_error": max((r["margin_max_absolute_error"] for r in rows), default=0.0),
        "margin_values_compared": sum(r["margin_values_compared"] for r in rows), "frames": rows}


def verify(args):
    need(not args.output.exists(), "Existing audit preserved; choose a fresh output path")
    protocol = read(checked(ROOT / "docs/thesis/evidence/head-selector-r142/protocol.json", PROTOCOL_SHA))
    implementation, seal = read(args.implementation), read(args.fitted / "sealed-fit.json")
    need(sha(args.implementation) == seal["implementation_sha256"]
         and implementation["source_sha256"] == seal["source_sha256"]
         and seal["protocol_sha256"] == PROTOCOL_SHA and seal["actual_helper_fit_calls"] == 1,
         "Implementation/fit seal binding differs")
    for name, expected in seal["source_sha256"].items():
        checked(ROOT / name, expected)
    for name, expected in seal["files"].items():
        checked(args.fitted / name, expected)
    model, policy, split = read(args.fitted / "model.json"), read(args.fitted / "policy.json"), read(args.fitted / "split.json")
    need(policy["model_sha256"] == sha(args.fitted / "model.json") and policy["protocol_sha256"] == PROTOCOL_SHA,
         "Model/policy binding differs")
    helper.validate_model(model)
    threshold = policy["threshold_logit"]
    receipt = read(checked(args.train_export / "receipt.json", seal["train_export_receipt_sha256"]))
    train = read(checked(args.train_export / "proposals.json.gz", receipt["output_sha256"]["proposals.json.gz"]))["images"]
    calibration_frames = {image: train[image] for image in split["calibration"]}
    need(len(calibration_frames) == 30 and INVALID_IMAGE in split["fit"], "Calibration/invalid-frame split differs")
    calibration = read(args.fitted / "calibration.json.gz")
    calibration_margins = saved_scores(read(args.fitted / "calibration-scores.json.gz")["rows"], calibration_frames)
    development_result = read(args.development / "results.json")
    need(development_result["sealed_fit_sha256"] == sha(args.fitted / "sealed-fit.json")
         and development_result["source_sha256"] == seal["source_sha256"], "Development source/fit binding differs")
    for name, expected in development_result["output_sha256"].items():
        checked(args.development / name, expected)
    frames = dev_frames(args.native, protocol)
    dev_expected = read(args.development / "predictions.json.gz")["images"]
    dev_margins = saved_scores(read(args.development / "scores.json.gz")["rows"], frames)
    invalid_frame = {INVALID_IMAGE: train[INVALID_IMAGE]}
    invalid_scores, _, _ = score_frames(invalid_frame, model)
    invalid_expected = policy_outputs(invalid_frame, invalid_scores, threshold)
    result = {"schema": "r142-runtime-adapter-verification-v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "numpy": np.__version__, "threshold_logit": threshold,
        "adapter": "head_selector_r142.apply_frame", "script_sha256": sha(Path(__file__)),
        "implementation_sha256": sha(args.implementation), "sealed_fit_sha256": sha(args.fitted / "sealed-fit.json"),
        "model_sha256": sha(args.fitted / "model.json"), "policy_sha256": sha(args.fitted / "policy.json"),
        "source_sha256": {"scripts/head_selector_r142.py": sha(ROOT / "scripts/head_selector_r142.py"),
                          "scripts/run_head_selector_r142.py": sha(ROOT / "scripts/run_head_selector_r142.py")},
        "groups": {"development": check_group("development", frames, dev_expected, dev_margins, model, threshold),
                   "calibration": check_group("calibration", calibration_frames, calibration["selected_outputs"], calibration_margins, model, threshold),
                   "invalid_primary": check_group("invalid_primary", invalid_frame, invalid_expected, invalid_scores, model, threshold)},
        "invalid_frame_expectation": "current-runtime study assembly (score_frames plus policy_outputs); not an additional stored development result",
        "ground_truth_labels_given_to_adapter": False, "annotation_txt_read": False,
        "detector_forwards": 0, "helper_fit_calls": 0, "optimizer_updates": 0, "threshold_searches": 0,
        "new_recognition_measurements": False, "forbidden_packages_loaded": sorted(FORBIDDEN & set(sys.modules)),
        "numpy_portability_scope": "this fixed model/policy and the reported frames; no claim of universal exactness"}
    invalid_ids = invalid_expected[INVALID_IMAGE]["final_prediction_ids"]
    need(INVALID_ID in invalid_ids, "Invalid protected primary was removed")
    index = invalid_ids.index(INVALID_ID)
    invalid_box = invalid_expected[INVALID_IMAGE]["predictions"][index]["bbox_xyxy"]
    need(invalid_box[3] == invalid_box[1] == 720, "Expected invalid primary example differs")
    result["invalid_primary_preserved"] = {"image": INVALID_IMAGE, "prediction_id": INVALID_ID,
                                           "box": invalid_box, "prefix_index": index}
    result["actual_adapter_calls"] = sum(g["images"] for g in result["groups"].values())
    result["assertions"] = sum(g["checks"] for g in result["groups"].values())
    result["passed"] = all(g["passed"] for g in result["groups"].values()) and not result["forbidden_packages_loaded"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False); stream.write("\n")
    print(json.dumps({"passed": result["passed"], "numpy": np.__version__, "adapter_calls": result["actual_adapter_calls"],
        "assertions": result["assertions"], "margin_maximum": {k: v["maximum_margin_absolute_error"] for k, v in result["groups"].items()},
        "output_sha256": sha(args.output)}, indent=2))
    need(result["passed"], "Runtime adapter decisions differ; preserve audit and do not modify the fixed policy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("implementation", "fitted", "development", "train-export", "native", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    verify(parser.parse_args())


if __name__ == "__main__":
    main()
