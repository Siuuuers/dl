#!/usr/bin/env python3
"""Fixed R133 proposal-appearance features and portable linear verifier.

This module does not select an operating threshold, alter detections, or read
development data. Its sigmoid output is a ranking score, not a calibrated
probability that a physical cassette exists.
"""

from collections import Counter
import hashlib
import importlib.metadata
import json
import math
import warnings

import numpy as np
from PIL import Image


SCHEMA = "proposal-appearance-r133-v1"
FEATURE_COUNT = 1620
FEATURE_SPEC = {
    "input": "original RGB Pillow image",
    "crop": "clip float xyxy to image; floor minima, ceil maxima; no padding",
    "grayscale": "Pillow RGB.convert(L) before resizing",
    "resize_wh": [128, 32],
    "resample": "Pillow BILINEAR",
    "input_scale": "uint8 L converted to float64 and divided by 255",
    "hog": {
        "orientations": 9,
        "pixels_per_cell": [8, 8],
        "cells_per_block": [2, 2],
        "block_norm": "L2-Hys",
        "transform_sqrt": False,
        "feature_vector": True,
    },
    "feature_count": FEATURE_COUNT,
}
FIT_SPEC = {
    "scaler": "StandardScaler(with_mean=True, with_std=True), fit partition only",
    "classifier": "LogisticRegression",
    "C": 1.0,
    "penalty": "l2",
    "solver": "lbfgs",
    "max_iter": 2000,
    "class_weight": "balanced",
    "random_state": 133,
    "fit_thread_limit": 1,
}
FEATURE_PACKAGES = ("numpy", "Pillow", "scikit-image")


def _box(value):
    try:
        box = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if box.shape != (4,) or not np.isfinite(box).all():
        return None
    width, height = float(box[2] - box[0]), float(box[3] - box[1])
    if width <= 0 or height <= 0 or not math.isfinite(width * height):
        return None
    return box


def crop_bounds(image, xyxy):
    """Return the fixed half-open integer crop; even a subpixel ROI is eligible."""
    if not isinstance(image, Image.Image) or image.mode != "RGB":
        raise ValueError("Expected an original RGB Pillow image")
    box = _box(xyxy)
    if box is None:
        raise ValueError("Proposal box must be finite and have positive dimensions")
    width, height = image.size
    clipped = np.clip(box, [0, 0, 0, 0], [width, height, width, height])
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        raise ValueError("Proposal has no positive-area intersection with the image")
    return (math.floor(clipped[0]), math.floor(clipped[1]),
            math.ceil(clipped[2]), math.ceil(clipped[3]))


def extract_features(image, xyxy):
    """Extract the one fixed 1620-value HOG representation, without context."""
    from skimage.feature import hog

    crop = image.crop(crop_bounds(image, xyxy)).convert("L")
    raster = np.asarray(crop.resize((128, 32), Image.Resampling.BILINEAR),
                        dtype=np.float64) / 255.0
    values = np.asarray(hog(raster, orientations=9, pixels_per_cell=(8, 8),
                            cells_per_block=(2, 2), block_norm="L2-Hys",
                            transform_sqrt=False, feature_vector=True), dtype=np.float64)
    if values.shape != (FEATURE_COUNT,) or not np.isfinite(values).all():
        raise ValueError("HOG output does not satisfy the fixed feature contract")
    return values


def extract_feature_matrix(image, boxes):
    """Extract rows in caller-provided order, including an empty candidate set."""
    values = [extract_features(image, box) for box in boxes]
    return np.stack(values) if values else np.empty((0, FEATURE_COUNT), dtype=np.float64)


def select_training_examples(proposals, references, anchor_ids=None):
    """Select adequate boxes, annotation-empty boxes, and explicit ignored rows.

    Proposals/references have ``bbox_xyxy`` in original pixels. Supply native
    integer anchor IDs either separately or as each proposal's ``anchor``.
    A positive has IoU >= 0.50 with exactly one reference and is that reference's
    highest-IoU representative (lower anchor breaks a tie). A background row has
    zero rectangle intersection with every reference. All other rows are ignored.
    These are annotation-defined targets, not certification of physical absence.
    """
    if anchor_ids is None:
        anchor_ids = [row["anchor"] for row in proposals]
    if len(anchor_ids) != len(proposals):
        raise ValueError("Proposal and native-anchor counts differ")
    if any(isinstance(a, bool) or not isinstance(a, (int, np.integer)) or a < 0
           for a in anchor_ids):
        raise ValueError("Native anchor IDs must be nonnegative integers")
    anchor_ids = [int(a) for a in anchor_ids]
    if len(set(anchor_ids)) != len(anchor_ids):
        raise ValueError("Native anchor IDs must be unique within an image")
    reference_boxes = [_box(row.get("bbox_xyxy")) for row in references]
    if any(box is None for box in reference_boxes):
        raise ValueError("Invalid reference geometry cannot define training targets")
    reference_boxes = np.asarray(reference_boxes, dtype=np.float64).reshape(-1, 4)
    reference_area = ((reference_boxes[:, 2] - reference_boxes[:, 0]) *
                      (reference_boxes[:, 3] - reference_boxes[:, 1]))
    ledger, candidates = [], {}
    for index, (proposal, anchor) in enumerate(zip(proposals, anchor_ids)):
        item = {"proposal_index": index, "anchor": anchor, "label": None,
                "reference_index": None, "status": "ignored_invalid_geometry"}
        box = _box(proposal.get("bbox_xyxy"))
        if box is not None:
            intersection = np.maximum(0.0, np.minimum(box[2:], reference_boxes[:, 2:]) -
                                      np.maximum(box[:2], reference_boxes[:, :2])).prod(axis=1)
            area = (box[2] - box[0]) * (box[3] - box[1])
            overlap = intersection / (area + reference_area - intersection)
            eligible = np.flatnonzero(overlap >= 0.50).tolist()
            item.update(maximum_iou=float(overlap.max()) if len(overlap) else 0.0,
                        eligible_reference_indices=eligible)
            if len(eligible) > 1:
                item["status"] = "ignored_multiple_eligible_references"
            elif eligible:
                reference = eligible[0]
                item.update(status="ignored_duplicate", reference_index=reference,
                            reference_iou=float(overlap[reference]))
                candidates.setdefault(reference, []).append(item)
            elif not bool(np.any(intersection > 0.0)):
                item.update(status="background", label=0)
            else:
                item["status"] = "ignored_partial_overlap"
        ledger.append(item)
    for reference, options in candidates.items():
        chosen = min(options, key=lambda row: (-row["reference_iou"], row["anchor"]))
        chosen.update(status="positive", label=1)
        points = references[reference].get("keypoints")
        chosen["known_corners"] = (sum(point[2] == 2 for point in points)
                                   if points is not None else None)
    selected = sorted((row.copy() for row in ledger if row["label"] is not None),
                      key=lambda row: row["anchor"])
    counts = dict(sorted(Counter(row["status"] for row in ledger).items()))
    return {
        "selected": selected,
        "ledger": ledger,
        "counts": counts,
        "proposal_count": len(proposals),
        "reference_count": len(references),
        "represented_references": len(candidates),
        "unrepresented_reference_indices": sorted(set(range(len(references))) - set(candidates)),
        "positive_known_corner_counts": dict(sorted(Counter(
            str(row.get("known_corners")) for row in selected if row["label"] == 1).items())),
        "negative_meaning": "zero intersection with every annotated reference; not physical absence proof",
    }


def _matrix(features):
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != FEATURE_COUNT or not np.isfinite(values).all():
        raise ValueError("Expected a finite N-by-1620 feature matrix")
    return values


def _versions(packages):
    return {name: importlib.metadata.version(name) for name in packages}


def validate_artifact(artifact):
    """Reject a changed feature recipe, runtime feature version, or model shape."""
    if artifact.get("schema") != SCHEMA or artifact.get("feature_spec") != FEATURE_SPEC:
        raise ValueError("Verifier feature/schema contract differs")
    if artifact.get("fit_spec") != FIT_SPEC or artifact.get("classes") != [0, 1]:
        raise ValueError("Verifier fit/class contract differs")
    if artifact.get("feature_versions") != _versions(FEATURE_PACKAGES):
        raise ValueError("Feature library versions differ from the fitted artifact")
    if artifact.get("converged") is not True:
        raise ValueError("Verifier fit is not recorded as converged")
    arrays = {}
    for key in ("mean", "scale", "coef"):
        value = np.asarray(artifact[key], dtype=np.float64)
        if value.shape != (FEATURE_COUNT,) or not np.isfinite(value).all():
            raise ValueError(f"Invalid verifier {key}")
        arrays[key] = value
    if bool(np.any(arrays["scale"] <= 0)) or not math.isfinite(float(artifact["intercept"])):
        raise ValueError("Invalid verifier scaling/intercept")
    return arrays


def decision_function(artifact, features):
    """Return logits using portable JSON coefficients; no pickle/model loading."""
    values, params = _matrix(features), validate_artifact(artifact)
    result = ((values - params["mean"]) / params["scale"]) @ params["coef"] + artifact["intercept"]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite verifier logits")
    return result


def score(artifact, features):
    """Return stable sigmoid ranking scores, with no operating-threshold policy."""
    logits = decision_function(artifact, features)
    result = np.empty_like(logits)
    nonnegative = logits >= 0
    result[nonnegative] = 1.0 / (1.0 + np.exp(-logits[nonnegative]))
    exponential = np.exp(logits[~nonnegative])
    result[~nonnegative] = exponential / (1.0 + exponential)
    return result


def fit(features, labels, sample_weight=None):
    """Fit the one declared recipe; refuse one-class or unconverged fits."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    values = _matrix(features)
    target = np.asarray(labels)
    if target.shape != (len(values),) or set(target.tolist()) != {0, 1}:
        raise ValueError("A nonempty binary fit partition with both classes is required")
    target = target.astype(np.int8)
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if weights is not None and (weights.shape != (len(values),) or not np.isfinite(weights).all()
                                or bool(np.any(weights <= 0))):
        raise ValueError("Sample weights must be finite and strictly positive")
    scaler = StandardScaler(with_mean=True, with_std=True)
    classifier = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=2000,
                                    class_weight="balanced", random_state=133)
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        transformed = scaler.fit(values, sample_weight=weights).transform(values)
        classifier.fit(transformed, target, sample_weight=weights)
    if any(issubclass(item.category, ConvergenceWarning) for item in caught) or int(classifier.n_iter_.max()) >= 2000:
        raise RuntimeError("Fixed verifier failed to converge; no artifact may be evaluated")
    digest = lambda value: hashlib.sha256(value).hexdigest()
    artifact = {
        "schema": SCHEMA,
        "feature_spec": json.loads(json.dumps(FEATURE_SPEC)),
        "fit_spec": dict(FIT_SPEC),
        "feature_versions": _versions(FEATURE_PACKAGES),
        "fit_versions": _versions((*FEATURE_PACKAGES, "scipy", "scikit-learn", "threadpoolctl")),
        "classes": classifier.classes_.astype(int).tolist(),
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "coef": classifier.coef_[0].tolist(), "intercept": float(classifier.intercept_[0]),
        "converged": True, "iterations": int(classifier.n_iter_[0]),
        "fit_rows": len(values),
        "class_counts": {str(label): int(np.sum(target == label)) for label in (0, 1)},
        "feature_array_sha256_f64_le": digest(np.ascontiguousarray(values, dtype="<f8").tobytes()),
        "label_array_sha256_i8": digest(target.tobytes()),
        "sample_weight_sha256_f64_le": (digest(np.ascontiguousarray(weights, dtype="<f8").tobytes())
                                        if weights is not None else None),
        "fit_warnings": [{"category": item.category.__name__, "message": str(item.message)} for item in caught],
        "score_meaning": "sigmoid ranking score; not validated probability of physical cassette existence",
    }
    # The JSON path must reproduce the actual fitted model before any use.
    portable = json.loads(json.dumps(artifact, allow_nan=False))
    expected = classifier.decision_function(transformed)
    observed = decision_function(portable, values)
    delta = float(np.max(np.abs(expected - observed)))
    if not np.allclose(expected, observed, rtol=1e-12, atol=1e-10):
        raise RuntimeError("Portable verifier does not reproduce fitted-model logits")
    artifact["portable_max_absolute_logit_delta"] = delta
    return artifact
