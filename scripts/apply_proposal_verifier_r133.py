#!/usr/bin/env python3
"""Optional R133 rejection adapter, called after the frozen baseline postprocess.

Load once with ``model, policy = load_fixed_verifier()``. For each original RGB
Pillow frame call ``kept, audit = reject_frame(frame, predictions, model, policy)``.
Kept records are the original objects in their original order. Invalid ROIs stay;
feature/model errors stop the call. This adapter admits no additional proposals.
"""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

import proposal_appearance_r133 as appearance


FIT_DIRECTORY = Path(__file__).resolve().parents[1] / "docs/thesis/evidence/proposal-verifier-r133/fit"
MODEL_SHA256 = "952c710c5fdd08f6cf25c607e684b564db0c713e25278b645395c60c27b7663e"
CALIBRATION_SHA256 = "bc3c5310c80a62bfd6202922beb5c4d41f51ef1cfe43b11e22e9c4bc85ee9023"
CORE_SHA256 = "2020c038fc69806b28f3527fb25de7640340937f7789415161de170c515ce697"
PROTOCOL_SHA256 = "a491b140f66695fde45aa6e82557b1a6b0a8338f0d3781aaabdc7b51e1ff1033"
REJECTION_THRESHOLD = -7.3502650135572845


def load_fixed_verifier(fit_directory=FIT_DIRECTORY):
    """Load only the measured artifacts; library versions are checked by the core."""
    root = Path(fit_directory)
    payloads = {}
    for name, expected in (("model.json", MODEL_SHA256),
                           ("calibration.json.gz", CALIBRATION_SHA256)):
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Fixed R133 artifact differs: " + name)
        payloads[name] = data
    if hashlib.sha256(Path(appearance.__file__).read_bytes()).hexdigest() != CORE_SHA256:
        raise ValueError("Measured R133 feature implementation differs")
    model = json.loads(payloads["model.json"])
    calibration = json.loads(gzip.decompress(payloads["calibration.json.gz"]))
    if model.get("protocol_sha256") != PROTOCOL_SHA256 or calibration.get("protocol_sha256") != PROTOCOL_SHA256:
        raise ValueError("Model and calibration protocol differ")
    if calibration["policies"]["admission"]["threshold_logit"] is not None:
        raise ValueError("R133 weak-admission policy must abstain")
    appearance.validate_artifact(model)
    policy = {key: calibration["policies"]["rejection"][key]
              for key in ("kind", "status", "threshold_logit")}
    policy.update(model_sha256=MODEL_SHA256, calibration_sha256=CALIBRATION_SHA256,
                  protocol_sha256=PROTOCOL_SHA256)
    return model, policy


def reject_frame(image_rgb, baseline_predictions, model, policy):
    """Return (unchanged kept records, explicit audit); never fit or retune."""
    if not isinstance(image_rgb, Image.Image) or image_rgb.mode != "RGB":
        raise ValueError("Expected an original RGB Pillow image")
    if not isinstance(baseline_predictions, list) or any(not isinstance(p, dict) for p in baseline_predictions):
        raise ValueError("Expected a list of baseline prediction records")
    threshold = policy.get("threshold_logit")
    if (policy.get("kind") != "rejection" or policy.get("status") != "selected"
            or policy.get("model_sha256") != MODEL_SHA256
            or policy.get("calibration_sha256") != CALIBRATION_SHA256
            or policy.get("protocol_sha256") != PROTOCOL_SHA256
            or threshold != REJECTION_THRESHOLD):
        raise ValueError("Expected the fixed R133 rejection policy from load_fixed_verifier")
    started = time.perf_counter()
    valid, features, invalid = [], [], []
    logits = [None] * len(baseline_predictions)
    for index, prediction in enumerate(baseline_predictions):
        box = prediction.get("bbox_xyxy")
        try:
            appearance.crop_bounds(image_rgb, box)
        except (ValueError, TypeError, OverflowError) as error:
            invalid.append({"prediction_index": index, "reason": str(error)})
            continue
        # Descriptor/model failures are fatal, not invalid-ROI abstentions.
        features.append(appearance.extract_features(image_rgb, box))
        valid.append(index)
    matrix = np.stack(features) if features else np.empty((0, appearance.FEATURE_COUNT))
    for index, value in zip(valid, appearance.decision_function(model, matrix)):
        logits[index] = float(value)
    removed = [index for index, value in enumerate(logits) if value is not None and value < threshold]
    removed_set = set(removed)
    kept_indices = [index for index in range(len(baseline_predictions)) if index not in removed_set]
    kept = [baseline_predictions[index] for index in kept_indices]
    return kept, {"kept_indices": kept_indices, "removed_indices": removed,
                  "logits": logits, "invalid_roi_kept": invalid,
                  "threshold_logit": threshold, "weak_admission": "abstain_keep_baseline",
                  "seconds_crop_hog_and_score": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="JSON list, or one object containing predictions and optional final_anchor_ids")
    parser.add_argument("--output", type=Path, required=True, help="New candidate JSON; existing files are refused")
    parser.add_argument("--fit-directory", type=Path, default=FIT_DIRECTORY)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Existing output preserved; choose a new candidate filename")
    model, policy = load_fixed_verifier(args.fit_directory)
    prediction_bytes = args.predictions.read_bytes()
    payload = json.loads(prediction_bytes)
    baseline = payload["predictions"] if isinstance(payload, dict) else payload
    anchors = payload.get("final_anchor_ids") if isinstance(payload, dict) else None
    if anchors is not None and (not isinstance(anchors, list) or len(anchors) != len(baseline)):
        raise ValueError("Baseline anchor and prediction counts differ")
    image_bytes = args.image.read_bytes()
    with Image.open(io.BytesIO(image_bytes)) as source:
        kept, audit = reject_frame(source.convert("RGB"), baseline, model, policy)
    output = {"schema": "r133-optional-rejection-output-v1", "predictions": kept,
              "audit": audit, "policy": policy,
              "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
              "baseline_predictions_sha256": hashlib.sha256(prediction_bytes).hexdigest(),
              "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "feature_core_sha256": CORE_SHA256}
    if anchors is not None:
        output["final_anchor_ids"] = [anchors[index] for index in audit["kept_indices"]]
        output["removed_anchor_ids"] = [anchors[index] for index in audit["removed_indices"]]
    encoded = json.dumps(output, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as destination:
        destination.write(encoded)
    print(json.dumps({"output": str(args.output), "kept": len(kept),
                      "removed": len(audit["removed_indices"]),
                      "invalid_roi_kept": len(audit["invalid_roi_kept"])}))


if __name__ == "__main__":
    main()
