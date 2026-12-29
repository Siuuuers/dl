#!/usr/bin/env python3
"""Fixed R142 cross-head adequacy features and protected-primary admission.

Feature extraction and application use no reference labels. Fitting uses one
declared regularized linear recipe. Its margin is a ranking score, not an
established probability of adequate localization or physical cassette presence.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import copy
import hashlib
import importlib.metadata
import math
import warnings

import numpy as np


SCHEMA = "head-selector-r142-v1"
FEATURE_NAMES = (
    "alternate_logit", "support_logit", "support_iou", "support_score_times_iou",
    "log_width_ratio", "log_height_ratio", "nearest_normalized_edge_distance",
    "maximum_iou_with_primary_output",
)
FEATURE_COUNT = len(FEATURE_NAMES)
FEATURE_SPEC = {
    "names": list(FEATURE_NAMES),
    "coordinates": "unchanged original-image clipped xyxy boxes",
    "support_pool": "primary native top300, native order, without score filtering or suppression",
    "support_choice": "maximum primary confidence times IoU; first native-pool row breaks ties",
    "support_requirement": "positive confidence-times-IoU; invalid or zero-area pool geometry excluded",
    "logit_clip": [1e-6, 1 - 1e-6],
    "ratio_formula": "log(max(alternate size,1e-6px)/max(support size,1e-6px))",
    "edge_formula": "min(xmin/W,ymin/H,(W-xmax)/W,(H-ymax)/H)",
    "no_support": "support raw score 0 before clipped logit; IoU, product and log size ratios 0",
    "no_primary_outputs": "maximum primary-output IoU 0",
    "unknown_corners_used": False,
    "reference_labels_used": False,
    "feature_count": FEATURE_COUNT,
}
FIT_SPEC = {
    "scaler": "StandardScaler(with_mean=True,with_std=True), fit photographs only",
    "classifier": "LogisticRegression",
    "C": 1.0,
    "penalty": "l2",
    "solver": "liblinear",
    "dual": False,
    "fit_intercept": True,
    "intercept_scaling": 1.0,
    "class_weight": "balanced",
    "random_state": 47,
    "max_iter": 2000,
    "tol": 1e-8,
    "fit_thread_limit": 1,
}
SELECTION_SPEC = {
    "eligible_reference_iou_at_least": .5,
    "positive": "one unique eligible reference; highest IoU, then higher detector confidence, then lower native anchor",
    "negative": "maximum reference IoU below .5; partial-overlap and zero-intersection kept separate",
    "excluded": ["invalid_geometry", "multiple_eligible_references", "duplicate_adequate_proposal"],
    "meaning": "proposal adequacy for an annotated visible front; not physical-background classification",
}
POLICY_SPEC = {
    "alternate_candidate_source": "already accepted native one2many outputs with confidence strictly above .25",
    "primary": "retain every original record in the original order, without modification",
    "admission": "finite learned margin at least the fixed threshold",
    "ordering": "descending learned margin, descending detector confidence, ascending native anchor",
    "conflict": "reject IoU strictly above .50 with any primary record or previously added record",
    "threshold_none": "abstain and return unchanged primary records",
    "maximum_output_count": 600,
    "score_replacement": False,
    "reference_labels_used": False,
}


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(name + " must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(name + " must be finite")
    return result


def _score(record):
    if not isinstance(record, Mapping):
        raise ValueError("Prediction must be a mapping")
    score = _number(record.get("confidence"), "confidence")
    if not 0 <= score <= 1:
        raise ValueError("Confidence must be in [0,1]")
    label = record.get("class_id")
    if isinstance(label, (bool, np.bool_)) or not isinstance(label, (int, np.integer)) or label != 0:
        raise ValueError("R142 requires the frozen single cassette class")
    return score


def _box(record):
    try:
        value = record.get("bbox_xyxy")
        if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 4:
            return None
        result = np.asarray([_number(v, "box coordinate") for v in value], dtype=np.float64)
    except (ValueError, TypeError):
        return None
    if result[2] <= result[0] or result[3] <= result[1]:
        return None
    area = (result[2] - result[0]) * (result[3] - result[1])
    return result if math.isfinite(float(area)) and area > 0 else None


def _size(image_size):
    if not isinstance(image_size, (tuple, list)) or len(image_size) != 2:
        raise ValueError("Image size must be (width,height)")
    width, height = (_number(v, "image dimension") for v in image_size)
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    return width, height


def _inside(box, width, height):
    return box[0] >= 0 and box[1] >= 0 and box[2] <= width and box[3] <= height


def box_iou(first, second):
    """Float64 rectangle IoU; callers supply finite positive-area xyxy boxes."""
    a, b = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a, area_b = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    return float(intersection / (area_a + area_b - intersection))


def _overlaps(box, boxes):
    if not len(boxes):
        return np.empty(0, dtype=np.float64)
    intersection = np.maximum(0.0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])).prod(axis=1)
    area = (box[2] - box[0]) * (box[3] - box[1])
    other_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return intersection / (area + other_area - intersection)


def _logit(score):
    clipped = min(1 - 1e-6, max(1e-6, score))
    return math.log(clipped / (1 - clipped))


def _context(primary_pool_records, primary_records, image_size):
    width, height = _size(image_size)
    pool_boxes, pool_scores, primary_boxes, pool_indices = [], [], [], []
    if len(primary_pool_records) > 300 or len(primary_records) > 300:
        raise ValueError("Frozen native head output limit exceeded")
    for pool_index, record in enumerate(primary_pool_records):
        score, box = _score(record), _box(record)
        if box is None:
            continue
        if not _inside(box, width, height):
            raise ValueError("Primary pool box has not been clipped to original-image coordinates")
        pool_boxes.append(box)
        pool_scores.append(score)
        pool_indices.append(pool_index)
    for record in primary_records:
        if _score(record) <= .25:
            raise ValueError("Primary accepted record does not exceed fixed .25 floor")
        box = _box(record)
        if box is None:
            continue
        if not _inside(box, width, height):
            raise ValueError("Primary output box has not been clipped to original-image coordinates")
        primary_boxes.append(box)
    return (width, height, np.asarray(pool_boxes, dtype=np.float64).reshape(-1, 4),
            np.asarray(pool_scores, dtype=np.float64), np.asarray(primary_boxes, dtype=np.float64).reshape(-1, 4),
            pool_indices)


def _features(record, context, return_support=False):
    width, height, pool_boxes, pool_scores, primary_boxes, pool_indices = context
    score, box = _score(record), _box(record)
    if score <= .25:
        raise ValueError("Alternate accepted record does not exceed fixed .25 floor")
    if box is None or not _inside(box, width, height):
        raise ValueError("Alternate candidate needs finite positive-area original-image clipped geometry")
    overlap = _overlaps(box, pool_boxes)
    agreement = pool_scores * overlap
    support_score, support_iou, support_agreement, width_ratio, height_ratio = 0.0, 0.0, 0.0, 0.0, 0.0
    support_index = None
    if len(agreement) and float(agreement.max()) > 0:
        index = int(np.argmax(agreement))
        support_index = pool_indices[index]
        support_score, support_iou, support_agreement = float(pool_scores[index]), float(overlap[index]), float(agreement[index])
        support = pool_boxes[index]
        width_ratio = math.log(max(float(box[2] - box[0]), 1e-6) / max(float(support[2] - support[0]), 1e-6))
        height_ratio = math.log(max(float(box[3] - box[1]), 1e-6) / max(float(support[3] - support[1]), 1e-6))
    output_overlaps = _overlaps(box, primary_boxes)
    edge = min(box[0] / width, box[1] / height, (width - box[2]) / width, (height - box[3]) / height)
    values = np.asarray([_logit(score), _logit(support_score), support_iou, support_agreement,
                         width_ratio, height_ratio, edge,
                         float(output_overlaps.max()) if len(output_overlaps) else 0.0], dtype=np.float64)
    if values.shape != (FEATURE_COUNT,) or not np.isfinite(values).all():
        raise ValueError("Feature contract failed")
    return (values, support_index) if return_support else values


def feature_matrix(alternate_records, primary_pool_records, primary_records, image_size=(1280, 720)):
    """Extract eight label-free features for valid accepted alternate proposals."""
    return feature_matrix_and_support(alternate_records, primary_pool_records, primary_records, image_size)[0]


def feature_matrix_and_support(alternate_records, primary_pool_records, primary_records, image_size=(1280, 720)):
    """Return feature matrix and chosen input-pool indices (None for no support)."""
    if len(alternate_records) > 300:
        raise ValueError("Frozen alternate head output limit exceeded")
    context = _context(primary_pool_records, primary_records, image_size)
    extracted = [_features(record, context, return_support=True) for record in alternate_records]
    rows = [row for row, _ in extracted]
    return (np.stack(rows) if rows else np.empty((0, FEATURE_COUNT), dtype=np.float64),
            [index for _, index in extracted])


def _anchors(records, anchor_ids):
    if len(records) != len(anchor_ids):
        raise ValueError("Prediction and native anchor counts differ")
    if any(isinstance(a, (bool, np.bool_)) or not isinstance(a, (int, np.integer)) or a < 0 for a in anchor_ids):
        raise ValueError("Native anchors must be nonnegative integers")
    anchors = [int(a) for a in anchor_ids]
    if len(set(anchors)) != len(anchors):
        raise ValueError("Native anchors must be unique within a head and image")
    return anchors


def select_training_examples(proposals, references, anchor_ids):
    """Retain adequate unique owners and inadequate boxes; record exclusions."""
    anchors = _anchors(proposals, anchor_ids)
    reference_boxes = []
    for reference in references:
        box = _box(reference)
        if box is None:
            raise ValueError("Invalid reference geometry cannot define supervision")
        if reference.get("class_id") != 0:
            raise ValueError("Reference class differs from the frozen cassette class")
        reference_boxes.append(box)
    reference_boxes = np.asarray(reference_boxes, dtype=np.float64).reshape(-1, 4)
    ledger, owners = [], {}
    for index, (proposal, anchor) in enumerate(zip(proposals, anchors)):
        score, box = _score(proposal), _box(proposal)
        if score <= .25:
            raise ValueError("Fit examples must be accepted alternate outputs above .25")
        row = {"proposal_index": index, "anchor": anchor, "label": None, "reference_index": None,
               "status": "invalid_geometry", "detector_confidence": score}
        if box is not None:
            overlap = _overlaps(box, reference_boxes)
            eligible = np.flatnonzero(overlap >= .5).tolist()
            row.update(maximum_iou=float(overlap.max()) if len(overlap) else 0.0,
                       eligible_reference_indices=eligible)
            if len(eligible) > 1:
                row["status"] = "multiple_eligible_references"
            elif eligible:
                reference = eligible[0]
                row.update(status="duplicate_adequate_proposal", reference_index=reference,
                           reference_iou=float(overlap[reference]))
                owners.setdefault(reference, []).append(row)
            else:
                row.update(status="inadequate_overlap" if row["maximum_iou"] > 0 else "zero_intersection", label=0)
        ledger.append(row)
    for reference, candidates in owners.items():
        chosen = min(candidates, key=lambda r: (-r["reference_iou"], -r["detector_confidence"], r["anchor"]))
        points = references[reference].get("keypoints")
        chosen.update(status="positive", label=1,
                      known_corners=sum(p[2] == 2 for p in points) if points is not None else None)
    selected = [copy.deepcopy(row) for row in sorted(ledger, key=lambda r: r["anchor"]) if row["label"] is not None]
    return {"selected": selected, "ledger": ledger,
            "counts": dict(sorted(Counter(row["status"] for row in ledger).items())),
            "proposal_count": len(proposals), "reference_count": len(references),
            "positive_known_corner_counts": dict(sorted(Counter(str(r["known_corners"]) for r in selected if r["label"] == 1).items())),
            "selection_spec": copy.deepcopy(SELECTION_SPEC)}


def _matrix(features):
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != FEATURE_COUNT or not np.isfinite(values).all():
        raise ValueError("Expected a finite N-by-8 feature matrix")
    return values


def validate_model(model):
    if not isinstance(model, Mapping) or model.get("schema") != SCHEMA or model.get("feature_spec") != FEATURE_SPEC:
        raise ValueError("Model feature/schema contract differs")
    if model.get("fit_spec") != FIT_SPEC or model.get("classes") != [0, 1] or model.get("converged") is not True:
        raise ValueError("Model fit/class/convergence contract differs")
    arrays = {}
    for name in ("mean", "scale", "coef"):
        value = np.asarray(model.get(name), dtype=np.float64)
        if value.shape != (FEATURE_COUNT,) or not np.isfinite(value).all():
            raise ValueError("Invalid model " + name)
        arrays[name] = value
    if np.any(arrays["scale"] <= 0):
        raise ValueError("Model scale must be positive")
    arrays["intercept"] = _number(model.get("intercept"), "intercept")
    return arrays


def decision_function(model, features):
    values, params = _matrix(features), validate_model(model)
    result = ((values - params["mean"]) / params["scale"]) @ params["coef"] + params["intercept"]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite selector margins")
    return result


def fit(features, labels):
    """Fit the one predeclared recipe once; refuse missing classes/nonconvergence."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    values, target = _matrix(features), np.asarray(labels)
    if target.shape != (len(values),) or set(target.tolist()) != {0, 1}:
        raise ValueError("Fit partition needs both binary classes")
    target = target.astype(np.int8)
    scaler = StandardScaler(with_mean=True, with_std=True)
    classifier = LogisticRegression(C=1.0, penalty="l2", solver="liblinear", dual=False,
                                    fit_intercept=True, intercept_scaling=1.0, class_weight="balanced",
                                    random_state=47, max_iter=2000, tol=1e-8)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        scaled = scaler.fit_transform(values)
        classifier.fit(scaled, target)
    if classifier.classes_.tolist() != [0, 1] or int(classifier.n_iter_.max()) >= FIT_SPEC["max_iter"]:
        raise ValueError("Declared fit did not converge")
    artifact = {"schema": SCHEMA, "feature_spec": copy.deepcopy(FEATURE_SPEC),
                "fit_spec": copy.deepcopy(FIT_SPEC), "classes": [0, 1], "converged": True,
                "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                "coef": classifier.coef_[0].tolist(), "intercept": float(classifier.intercept_[0]),
                "iterations": classifier.n_iter_.tolist(), "fit_rows": len(values),
                "class_counts": dict(sorted(Counter(str(int(v)) for v in target).items())),
                "runtime_versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "threadpoolctl")},
                "feature_array_sha256_f64_le": hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest(),
                "label_array_sha256_i8": hashlib.sha256(target.tobytes()).hexdigest(),
                "score_meaning": "regularized linear adequacy-ranking margin; not an established probability"}
    portable = decision_function(artifact, values)
    expected = classifier.decision_function(scaled)
    if not np.allclose(portable, expected, rtol=0, atol=1e-12):
        raise ValueError("Portable coefficients do not reproduce fitted margins")
    artifact["portable_fit_margin_max_absolute_error"] = float(np.abs(portable - expected).max())
    return artifact


def score_frame(alternate_records, primary_pool_records, primary_records, model, image_size=(1280, 720)):
    """Score valid candidates and explicitly mark invalid geometry as ineligible."""
    context = _context(primary_pool_records, primary_records, image_size)
    rows, indices, margins = [], [], [None] * len(alternate_records)
    for index, record in enumerate(alternate_records):
        score = _score(record)
        if score <= .25:
            raise ValueError("Alternate output does not exceed fixed .25 floor")
        if _box(record) is None:
            continue
        rows.append(_features(record, context))
        indices.append(index)
    values = np.stack(rows) if rows else np.empty((0, FEATURE_COUNT), dtype=np.float64)
    for index, value in zip(indices, decision_function(model, values)):
        margins[index] = float(value)
    return margins


def apply_policy(primary_records, primary_anchor_ids, alternate_records, alternate_anchor_ids, logits, threshold):
    """Protect primary records and append selected conflict-free alternate rows.

Head-qualified IDs are audit identifiers. Native prediction dictionaries remain
unchanged, including detector confidence and keypoints. Fresh reference matching
is still required to determine recognition effects.
"""
    primary_ids, alternate_ids = _anchors(primary_records, primary_anchor_ids), _anchors(alternate_records, alternate_anchor_ids)
    if len(primary_records) > 300 or len(alternate_records) > 300 or len(logits) != len(alternate_records):
        raise ValueError("Frozen head/margin count contract differs")
    for record in list(primary_records) + list(alternate_records):
        if _score(record) <= .25:
            raise ValueError("Accepted head output does not exceed fixed .25 floor")
    values = [None if value is None else _number(value, "selector margin") for value in logits]
    cutoff = None if threshold is None else _number(threshold, "selector threshold")
    output = list(primary_records)
    identities = [f"one2one/A{a}" for a in primary_ids]
    boxes = [(i, _box(record)) for i, record in enumerate(primary_records)]
    boxes = [(i, box) for i, box in boxes if box is not None]
    added, blocked = [], []
    eligible = []
    for index, (record, anchor, margin) in enumerate(zip(alternate_records, alternate_ids, values)):
        reason = ("invalid_geometry" if _box(record) is None else "unscored" if margin is None
                  else "abstention" if cutoff is None else "below_threshold" if margin < cutoff else None)
        if reason is not None:
            blocked.append({"alternate_index": index, "anchor": anchor, "margin": margin, "reason": reason})
        else:
            eligible.append(index)
    eligible.sort(key=lambda i: (-values[i], -float(alternate_records[i]["confidence"]), alternate_ids[i]))
    for index in eligible:
        record, anchor, margin, box = alternate_records[index], alternate_ids[index], values[index], _box(alternate_records[index])
        conflict = next(((j, box_iou(box, old)) for j, old in boxes if box_iou(box, old) > .5), None)
        if conflict is not None:
            old, overlap = conflict
            blocked.append({"alternate_index": index, "anchor": anchor, "margin": margin,
                            "reason": "primary_conflict" if old < len(primary_records) else "added_conflict",
                            "conflict_prediction_id": identities[old], "iou": overlap})
            continue
        final_index = len(output)
        output.append(record)
        identities.append(f"one2many/A{anchor}")
        boxes.append((final_index, box))
        added.append({"alternate_index": index, "anchor": anchor, "margin": margin,
                      "prediction_id": identities[-1], "final_prediction_index": final_index})
    if output[:len(primary_records)] != list(primary_records) or len(output) > POLICY_SPEC["maximum_output_count"]:
        raise ValueError("Protected primary invariant failed")
    return {"predictions": output, "final_prediction_ids": identities, "added": added,
            "blocked": sorted(blocked, key=lambda row: row["alternate_index"]),
            "primary_prefix_preserved": True, "threshold_logit": cutoff,
            "policy_spec": copy.deepcopy(POLICY_SPEC)}


def apply_frame(primary_records, primary_anchor_ids, alternate_records, alternate_anchor_ids,
                primary_pool_records, model, threshold, image_size=(1280, 720)):
    """Portable inference adapter; consumes predictions, model and image size only."""
    logits = score_frame(alternate_records, primary_pool_records, primary_records, model, image_size)
    result = apply_policy(primary_records, primary_anchor_ids, alternate_records, alternate_anchor_ids, logits, threshold)
    result["margins"] = logits
    return result
