#!/usr/bin/env python3
"""Compare fixed box-loss derivatives on cached R74 assignments, without model inference."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import inspect
import json
import math
from collections import defaultdict
from pathlib import Path


SCHEMA = "cassette-box-gradient-r74-v1"
MIX = 0.5
BOX_GAIN = 7.5
AUX_GAIN = 1.5
EXPECTED_TRAINING_TARGETS = 3784
PINNED_SOURCES = {
    "loss.py": "f8db64a3093ef310b23cb83d587dd5c8aa3db20a27da94d95a62a734a6c055d2",
    "metrics.py": "e2f216964bb0d89ac26efecb4e0a76750b554d2e670a27e6ed4a8f42d998b2a0",
    "tal.py": "7fc3127e4b094247ccbbcf8af9829972295f96fc53027313ef51b076d27274cd",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, value):
    path = Path(path)
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if path.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    path.write_bytes(data)


def rows_of(document):
    if isinstance(document, list):
        return document
    require(isinstance(document, dict) and isinstance(document.get("rows"), list),
            "Input must be a row list or an object with a rows list")
    return document["rows"]


def protocol():
    """Fixed choices to copy into the published R74 protocol before inference."""
    return {
        "schema": SCHEMA,
        "scope": "cached one2many assigned foreground boxes, no image forwards or model backward",
        "branch_scope": "conditional one-image one2many box objective before E2ELoss scheduled branch multiplier, not the historical batch-training gradient",
        "mixture": MIX,
        "native_box_gain": BOX_GAIN,
        "native_aux_gain": AUX_GAIN,
        "native": "q/normalizer * (7.5*(1-CIoU) + 1.5*normalized_L1)",
        "candidate": "q/normalizer * (7.5*(0.5*(1-CIoU)+0.5*(1-NWD)) + 1.5*normalized_L1)",
        "CIoU": "pinned native bbox_iou on xyxy_input_px/stride, native detached alpha and eps",
        "normalized_L1": "mean(abs(pred_xyxy-target_xyxy)/[input_width,input_height,input_width,input_height])",
        "NWD": "exp(-norm(pred_xyxy-target_xyxy)/(sqrt(2)*C))",
        "C": "arithmetic mean sqrt(box area) of exact 3784 unique nominal training boxes only",
        "target_weight": "detached q / max(sum(all assigned foreground q in its image),1), native FP32 normalizer retained",
        "gradient_coordinates": "decoded xyxy in input-image pixels",
        "gradient_dtype": "float64 after conversion of cached native float32 boxes",
        "zero_NWD_error": "torch vector_norm zero subgradient",
        "corrective_projection": "dot(loss_gradient, error/norm(error)), positive means local gradient descent reduces error",
        "nearly_aligned_edge_px": 1.0,
        "known_side": "horizontal box edge on the side of the one known lower corner, not an assertion that corner equals box edge",
        "groups": ["training", "development", "known corners 0/1/2", "all development miss cases", "all development unmatched cases"],
        "case_projection": "actual assigned-owner gradient projected onto separately stored descriptive-reference error",
        "unassigned_case": "native box gradient is zero, no nearest-reference target or q is substituted",
        "no_descriptive_reference": "retain the case and actual owner loss/gradient, with reference errors and geometric projections null",
        "aggregation_units": "per assigned anchor and per reference target within each photograph, neither is an independent capture",
        "per_target_geometry": "concatenate each target's assigned-box errors and gradients for joint L2 norm, projection and cosine, sum its assigned losses",
        "invalid_box_policy": "retain the input and stop if any assigned predicted or target box has nonpositive width or height",
        "equivalence": {
            "native_FP32_value_atol": 2e-6, "native_FP32_value_rtol": 2e-5,
            "native_FP32_gradient_atol": 2e-6, "native_FP32_gradient_rtol": 2e-4,
            "NWD_analytic_FP64_atol": 1e-12, "NWD_analytic_FP64_rtol": 1e-10,
        },
        "native_sources_sha256": PINNED_SOURCES,
        "interpretation": "gradient potential at fixed boxes and fixed assignment, not a training or accuracy outcome",
    }


def runtime():
    import torch
    import ultralytics
    import ultralytics.utils.loss as native_loss
    import ultralytics.utils.metrics as native_metrics
    import ultralytics.utils.tal as native_tal
    require(torch.__version__.split("+")[0] == "2.10.0", "Torch version differs from the fixed diagnostic")
    require(ultralytics.__version__ == "8.4.182", "Ultralytics version differs from the fixed diagnostic")
    actual = {}
    for module in (native_loss, native_metrics, native_tal):
        path = Path(inspect.getfile(module))
        actual[path.name] = sha256(path)
    require(actual == PINNED_SOURCES, "Native source hashes differ")
    return torch, native_loss, native_metrics, native_tal, actual


def loss_terms(pred, target, stride, input_hw, c_value, bbox_iou):
    """Unweighted per-anchor terms. CIoU stays in native feature units."""
    import torch
    ciou_loss = 1.0 - bbox_iou(pred / stride, target / stride, xywh=False, CIoU=True).flatten()
    normalizer = torch.stack((input_hw[:, 1], input_hw[:, 0], input_hw[:, 1], input_hw[:, 0]), dim=1)
    l1 = ((pred - target).abs() / normalizer).mean(dim=1)
    distance = torch.linalg.vector_norm(pred - target, dim=1) / math.sqrt(2.0)
    nwd_loss = -torch.expm1(-distance / c_value)
    return ciou_loss, l1, nwd_loss, distance


def fixture_checks(torch, native_loss, native_metrics, native_tal):
    """Check the actual native BboxLoss and the analytic NWD edge derivative."""
    target = torch.tensor([
        [16, 24, 48, 56], [16, 24, 48, 56], [16, 24, 48, 56],
        [16, 24, 48, 56], [16, 24, 34, 55], [16, 24, 48, 56],
    ], dtype=torch.float32)
    pred = torch.tensor([
        [16, 24, 48, 56], [16, 24, 73, 56], [-9, 24, 48, 56],
        [80, 88, 112, 120], [19, 27, 39, 60], [15, 22, 53, 63],
    ], dtype=torch.float32)
    stride = torch.tensor([8, 16, 32, 8, 16, 32], dtype=torch.float32)[:, None]
    q = torch.tensor([0.8, 0.6, 0.4, 0.2, 0.7, 0.0], dtype=torch.float32)
    normalizer = q.sum().clamp(min=1)
    anchor = ((pred[:, :2] + pred[:, 2:]) / (2 * stride)).detach()
    pred_dist = native_tal.bbox2dist(anchor, pred / stride).detach().requires_grad_(True)
    decoded = native_tal.dist2bbox(pred_dist, anchor, xywh=False)
    native_terms = native_loss.BboxLoss(reg_max=1)(
        pred_dist[None], decoded[None], anchor, (target / stride)[None],
        q[None, :, None], normalizer, torch.ones((1, len(q)), dtype=torch.bool),
        torch.tensor([736.0, 1280.0]), stride,
    )
    native_value = BOX_GAIN * native_terms[0] + AUX_GAIN * native_terms[1]
    native_dist_gradient = torch.autograd.grad(native_value, pred_dist)[0]
    sign = torch.tensor([-1.0, -1.0, 1.0, 1.0])
    native_xyxy_gradient = native_dist_gradient * sign / stride

    leaf = (decoded.detach() * stride).requires_grad_(True)
    hw = torch.tensor([[736.0, 1280.0]] * len(q), dtype=torch.float32)
    terms = loss_terms(leaf, target, stride, hw, 31.0, native_metrics.bbox_iou)
    equivalent_value = ((BOX_GAIN * terms[0] + AUX_GAIN * terms[1]) * q / normalizer).sum()
    equivalent_gradient = torch.autograd.grad(equivalent_value, leaf)[0]
    torch.testing.assert_close(equivalent_value, native_value, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(equivalent_gradient, native_xyxy_gradient, rtol=2e-4, atol=2e-6)

    dleaf = pred.double().requires_grad_(True)
    dterms = loss_terms(dleaf, target.double(), stride.double(), hw.double(), 31.0, native_metrics.bbox_iou)
    nwd_gradient = torch.autograd.grad(dterms[2].sum(), dleaf)[0]
    errors = dleaf.detach() - target.double()
    radii = dterms[3].detach()
    expected = torch.zeros_like(errors)
    nonzero = radii > 0
    expected[nonzero] = (torch.exp(-radii[nonzero] / 31.0) / (2 * 31.0 * radii[nonzero]))[:, None] * errors[nonzero]
    torch.testing.assert_close(nwd_gradient, expected, rtol=1e-10, atol=1e-12)
    require(bool(torch.equal(equivalent_gradient[-1], torch.zeros(4))), "Zero-q native gradient must be zero")
    require(bool(torch.equal(nwd_gradient[0], torch.zeros(4, dtype=torch.float64))), "Exact box must have zero NWD derivative")
    require(nwd_gradient[1, 2] > 0 and torch.count_nonzero(nwd_gradient[1]).item() == 1,
            "A right-edge-only overextension must receive only a corrective right-edge NWD derivative")
    require(nwd_gradient[2, 0] < 0 and torch.count_nonzero(nwd_gradient[2]).item() == 1,
            "A left-edge-only overextension must receive only a corrective left-edge NWD derivative")
    require(bool(torch.isfinite(nwd_gradient).all()), "NWD fixture produced a nonfinite derivative")
    return {
        "status": "passed", "fixture_count": len(q),
        "fixtures": ["exact", "opposite right edge", "opposite left edge", "disjoint", "thin partial", "zero target weight"],
        "mixed_strides_px": [8, 16, 32],
        "native_value": float(native_value.detach()), "decoded_equivalent_value": float(equivalent_value.detach()),
        "value_abs_difference": float((native_value - equivalent_value).detach().abs()),
        "xyxy_gradient_max_abs_difference": float((native_xyxy_gradient - equivalent_gradient).abs().max()),
        "NWD_analytic_max_abs_difference": float((nwd_gradient - expected).abs().max()),
        "native_equivalence_mixture": 0.0,
        "native_leaf": "pred_dist_ltrb_feature, converted to xyxy_input_px by [-1,-1,1,1]/stride",
    }


def finite_box(box, name):
    require(isinstance(box, list) and len(box) == 4 and all(math.isfinite(float(x)) for x in box), name + " must have four finite coordinates")
    require(box[2] > box[0] and box[3] > box[1], name + " has a nonpositive width or height")


def actual_native_equivalence(rows, torch, native_loss, native_metrics, native_tal):
    """Replay native loss on cached regression leaves for every image with foreground."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["image_id"])].append(row)
    records = []
    for (split, image_id), batch in groups.items():
        dist = torch.tensor([r["pred_dist_ltrb_feature"] for r in batch], dtype=torch.float32, requires_grad=True)
        anchor = torch.tensor([r["anchor_point_feature"] for r in batch], dtype=torch.float32)
        stride = torch.tensor([r["stride_px"] for r in batch], dtype=torch.float32)[:, None]
        target = torch.tensor([r["target_bbox_xyxy_input_px"] for r in batch], dtype=torch.float32)
        cached_pred = torch.tensor([r["pred_bbox_xyxy_input_px"] for r in batch], dtype=torch.float32)
        q = torch.tensor([r["q"] for r in batch], dtype=torch.float32)
        normalizer = torch.tensor(batch[0]["target_scores_sum"], dtype=torch.float32)
        hw = torch.tensor(batch[0]["input_hw"], dtype=torch.float32)
        require(all(r["input_hw"] == batch[0]["input_hw"] for r in batch), "One image has inconsistent input dimensions")
        decoded = native_tal.dist2bbox(dist, anchor, xywh=False)
        require(bool(torch.equal(decoded.detach()*stride, cached_pred)), "Cached native pred_dist does not exactly reproduce assigned pixel boxes")
        native_terms = native_loss.BboxLoss(reg_max=1)(
            dist[None], decoded[None], anchor, (target/stride)[None], q[None, :, None],
            normalizer, torch.ones((1, len(batch)), dtype=torch.bool), hw, stride,
        )
        native_value = BOX_GAIN*native_terms[0] + AUX_GAIN*native_terms[1]
        dist_gradient = torch.autograd.grad(native_value, dist)[0]
        expected_gradient = dist_gradient * torch.tensor([-1.0, -1.0, 1.0, 1.0]) / stride
        leaf = cached_pred.detach().clone().requires_grad_(True)
        terms = loss_terms(leaf, target, stride, hw[None].repeat(len(batch), 1), 31.0, native_metrics.bbox_iou)
        equivalent_value = ((BOX_GAIN*terms[0] + AUX_GAIN*terms[1])*q/normalizer).sum()
        equivalent_gradient = torch.autograd.grad(equivalent_value, leaf)[0]
        torch.testing.assert_close(equivalent_value, native_value, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(equivalent_gradient, expected_gradient, rtol=2e-4, atol=2e-6)
        records.append({
            "split": split, "image_id": image_id, "foreground_anchors": len(batch),
            "value_abs_difference": float((equivalent_value-native_value).detach().abs()),
            "xyxy_gradient_max_abs_difference": float((equivalent_gradient-expected_gradient).abs().max()),
        })
    return {
        "status": "passed", "images_with_foreground": len(records), "foreground_anchors": len(rows),
        "value_max_abs_difference": max(r["value_abs_difference"] for r in records),
        "xyxy_gradient_max_abs_difference": max(r["xyxy_gradient_max_abs_difference"] for r in records),
        "records": records,
    }


def training_scale(rows):
    require(len(rows) == EXPECTED_TRAINING_TARGETS, "Training C requires exactly 3784 unique targets")
    identities = [(r["image_id"], r["target_id"]) for r in rows]
    require(len(set(identities)) == len(rows), "Training C target identities repeat")
    sizes = []
    for row in rows:
        box = row["bbox_xyxy_input_px"]
        finite_box(box, "C training box")
        sizes.append(math.sqrt((box[2] - box[0]) * (box[3] - box[1])))
    return {
        "C_px": math.fsum(sizes) / len(sizes),
        "unique_training_targets": len(rows),
        "training_images_with_targets": len({r["image_id"] for r in rows}),
        "calculation": "math.fsum(sqrt((x2-x1)*(y2-y1)) for every unique nominal training target)/3784",
        "development_boxes_used": 0,
    }


def validate_assigned(rows):
    require(bool(rows), "Assigned row input is empty")
    keys = set()
    image_q = defaultdict(list)
    image_norm = defaultdict(set)
    for row in rows:
        key = (row["split"], row["image_id"], int(row["anchor_index"]))
        require(key not in keys, "Assigned anchor identity repeats")
        keys.add(key)
        require(row["split"] in ("training", "development"), "Unknown split")
        require(int(row["known_corners"]) in (0, 1, 2), "Known corner count differs")
        if int(row["known_corners"]) == 1:
            require(row.get("known_corner_side") in ("left", "right"), "One-corner target lacks its known side")
        finite_box(row["pred_bbox_xyxy_input_px"], "Assigned prediction")
        finite_box(row["target_bbox_xyxy_input_px"], "Assigned target")
        require(row["stride_px"] > 0 and row["input_hw"][0] > 0 and row["input_hw"][1] > 0, "Invalid stride or input size")
        require(math.isfinite(row["q"]) and 0 <= row["q"] <= 1, "Invalid q")
        require(math.isfinite(row["target_scores_sum"]) and row["target_scores_sum"] >= 1, "Invalid target score normalizer")
        require(row["native_box_gain"] == BOX_GAIN and row["native_aux_gain"] == AUX_GAIN, "Native loss gains differ")
        image_key = key[:2]
        image_q[image_key].append(row["q"])
        image_norm[image_key].add(row["target_scores_sum"])
    for key, values in image_q.items():
        require(len(image_norm[key]) == 1, "Per-image target score normalizer changed between anchors")
        normalizer = next(iter(image_norm[key]))
        require(math.isclose(normalizer, max(math.fsum(values), 1.0), rel_tol=2e-6, abs_tol=2e-6),
                "Cached normalizer does not agree with all assigned q values for " + str(key))
    return {"anchors": len(rows), "images_with_foreground": len(image_q), "normalizers_checked": len(image_q)}


def vector_metrics(gradient, error, known_side):
    norm_e = math.sqrt(math.fsum(x*x for x in error))
    norm_g = math.sqrt(math.fsum(x*x for x in gradient))
    projection = math.fsum(g*e for g, e in zip(gradient, error)) / norm_e if norm_e else 0.0
    metrics = {
        "gradient_l2": norm_g,
        "corrective_projection": projection,
        "corrective_cosine": projection / norm_g if norm_g and norm_e else None,
        "nearly_aligned_edge_abs_gradient_sum": math.fsum(abs(g) for g, e in zip(gradient, error) if abs(e) <= 1.0),
        "edge_corrective_projection": [g * (1 if e > 0 else -1 if e < 0 else 0) for g, e in zip(gradient, error)],
    }
    if known_side in ("left", "right"):
        known, opposite = (0, 2) if known_side == "left" else (2, 0)
        total_horizontal = abs(gradient[0]) + abs(gradient[2])
        metrics.update({
            "known_side_abs_error_px": abs(error[known]), "opposite_side_abs_error_px": abs(error[opposite]),
            "known_side_abs_gradient": abs(gradient[known]), "opposite_side_abs_gradient": abs(gradient[opposite]),
            "known_side_corrective_projection": metrics["edge_corrective_projection"][known],
            "opposite_side_corrective_projection": metrics["edge_corrective_projection"][opposite],
            "opposite_side_horizontal_gradient_share": abs(gradient[opposite]) / total_horizontal if total_horizontal else None,
        })
    return metrics


def calculate_assigned(rows, c_value, torch, bbox_iou):
    output = []
    for start in range(0, len(rows), 4096):
        batch = rows[start:start+4096]
        pred = torch.tensor([r["pred_bbox_xyxy_input_px"] for r in batch], dtype=torch.float64, requires_grad=True)
        target = torch.tensor([r["target_bbox_xyxy_input_px"] for r in batch], dtype=torch.float64)
        stride = torch.tensor([r["stride_px"] for r in batch], dtype=torch.float64)[:, None]
        hw = torch.tensor([r["input_hw"] for r in batch], dtype=torch.float64)
        weights = torch.tensor([r["q"] / r["target_scores_sum"] for r in batch], dtype=torch.float64)
        ciou, l1, nwd, distance = loss_terms(pred, target, stride, hw, c_value, bbox_iou)
        values = [BOX_GAIN * weights * ciou, AUX_GAIN * weights * l1, BOX_GAIN * weights * nwd]
        gradients = [torch.autograd.grad(v.sum(), pred, retain_graph=(j < 2))[0].detach() for j, v in enumerate(values)]
        require(all(bool(torch.isfinite(g).all()) for g in gradients), "A gradient is nonfinite")
        native_grad = gradients[0] + gradients[1]
        mixed_grad = (1-MIX) * gradients[0] + MIX * gradients[2] + gradients[1]
        arrays = {
            "errors": (pred.detach()-target).tolist(), "ciou": ciou.detach().tolist(), "l1": l1.detach().tolist(),
            "nwd": nwd.detach().tolist(), "distance": distance.detach().tolist(),
            "native_grad": native_grad.tolist(), "mixed_grad": mixed_grad.tolist(),
            "native_value": (values[0]+values[1]).detach().tolist(),
            "mixed_value": ((1-MIX)*values[0]+MIX*values[2]+values[1]).detach().tolist(),
            "ciou_grad": gradients[0].tolist(), "l1_grad": gradients[1].tolist(), "nwd_grad": gradients[2].tolist(),
        }
        for i, row in enumerate(batch):
            error = arrays["errors"][i]
            result = {
                "split": row["split"], "image_id": row["image_id"], "target_id": row["target_id"],
                "anchor_index": row["anchor_index"], "known_corners": row["known_corners"],
                "known_corner_side": row.get("known_corner_side"), "stride_px": row["stride_px"],
                "q": row["q"], "target_scores_sum": row["target_scores_sum"], "p": row.get("p"),
                "pred_bbox_xyxy_input_px": row["pred_bbox_xyxy_input_px"],
                "target_bbox_xyxy_input_px": row["target_bbox_xyxy_input_px"],
                "edge_error_px": error, "ciou_loss": arrays["ciou"][i], "normalized_l1": arrays["l1"][i],
                "nwd_loss": arrays["nwd"][i], "W2_px": arrays["distance"][i],
                "weighted_component_gradients_xyxy": {"ciou": arrays["ciou_grad"][i], "l1": arrays["l1_grad"][i], "nwd": arrays["nwd_grad"][i]},
            }
            for arm, prefix in (("native", "native"), ("mixture", "mixed")):
                gradient = arrays[prefix+"_grad"][i]
                result[arm] = {"weighted_loss": arrays[prefix+"_value"][i], "gradient_xyxy_input_px": gradient,
                               **vector_metrics(gradient, error, row.get("known_corner_side"))}
            result["mixture_minus_native_corrective_projection"] = result["mixture"]["corrective_projection"] - result["native"]["corrective_projection"]
            output.append(result)
    return output


def numeric_summary(values):
    values = sorted(float(x) for x in values if x is not None)
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    n = len(values)
    median = values[n//2] if n % 2 else (values[n//2-1] + values[n//2]) / 2
    return {"n": n, "mean": math.fsum(values)/n, "median": median, "min": values[0], "max": values[-1]}


def summarize(rows):
    result = {"rows": len(rows), "unique_images": len({r["image_id"] for r in rows}),
              "unique_targets": len({(r["image_id"], r.get("target_id")) for r in rows if r.get("target_id") is not None}),
              "q_zero_rows": sum(r.get("q", 0) == 0 for r in rows)}
    for arm in ("native", "mixture"):
        arm_rows = [r[arm] for r in rows]
        metrics = ("weighted_loss", "gradient_l2", "corrective_projection", "corrective_cosine",
                   "nearly_aligned_edge_abs_gradient_sum", "known_side_corrective_projection",
                   "opposite_side_corrective_projection", "opposite_side_horizontal_gradient_share")
        result[arm] = {name: numeric_summary(r.get(name) for r in arm_rows) for name in metrics}
        result[arm]["negative_corrective_projection_rows"] = sum(r["corrective_projection"] is not None and r["corrective_projection"] < 0 for r in arm_rows)
    result["mixture_minus_native_corrective_projection"] = numeric_summary(
        r["mixture"]["corrective_projection"]-r["native"]["corrective_projection"]
        for r in rows if r["mixture"]["corrective_projection"] is not None and r["native"]["corrective_projection"] is not None
    )
    return result


def target_results(assigned_results):
    """Give each reference target one record without treating its anchors as observations."""
    groups = defaultdict(list)
    for row in assigned_results:
        groups[(row["split"], row["image_id"], row["target_id"])].append(row)
    output = []
    for (split, image_id, target_id), rows in groups.items():
        require(len({r["known_corners"] for r in rows}) == 1, "One target has inconsistent corner counts")
        require(len({r["known_corner_side"] for r in rows}) == 1, "One target has inconsistent known sides")
        side = rows[0]["known_corner_side"]
        flat_errors = [x for r in rows for x in r["edge_error_px"]]
        error_norm = math.sqrt(math.fsum(x*x for x in flat_errors))
        result = {"split": split, "image_id": image_id, "target_id": target_id,
                  "known_corners": rows[0]["known_corners"], "known_corner_side": side,
                  "assigned_anchors": len(rows), "q": math.fsum(r["q"] for r in rows),
                  "joint_edge_error_l2_px": error_norm}
        for arm in ("native", "mixture"):
            gradients = [x for r in rows for x in r[arm]["gradient_xyxy_input_px"]]
            gradient_norm = math.sqrt(math.fsum(x*x for x in gradients))
            projection = math.fsum(g*e for g,e in zip(gradients, flat_errors))/error_norm if error_norm else 0.0
            record = {
                "weighted_loss": math.fsum(r[arm]["weighted_loss"] for r in rows),
                "gradient_l2": gradient_norm, "corrective_projection": projection,
                "corrective_cosine": projection/gradient_norm if gradient_norm and error_norm else None,
                "nearly_aligned_edge_abs_gradient_sum": math.fsum(r[arm]["nearly_aligned_edge_abs_gradient_sum"] for r in rows),
            }
            if side in ("left", "right"):
                known, opposite = (0,2) if side == "left" else (2,0)
                opposite_abs = math.fsum(abs(r[arm]["gradient_xyxy_input_px"][opposite]) for r in rows)
                horizontal_abs = math.fsum(abs(r[arm]["gradient_xyxy_input_px"][j]) for r in rows for j in (0,2))
                record.update({
                    "known_side_corrective_projection": math.fsum(r[arm]["known_side_corrective_projection"] for r in rows),
                    "opposite_side_corrective_projection": math.fsum(r[arm]["opposite_side_corrective_projection"] for r in rows),
                    "opposite_side_horizontal_gradient_share": opposite_abs/horizontal_abs if horizontal_abs else None,
                })
            result[arm] = record
        output.append(result)
    return output


def case_results(cases, assigned_results):
    lookup = {(r["split"], r["image_id"], r["anchor_index"]): r for r in assigned_results}
    output = []
    identities = set()
    for row in cases:
        require(row["case_kind"] in ("miss", "unmatched"), "Unknown case kind")
        identity = (row["image_id"], row["case_kind"], row["case_id"], row["anchor_role"])
        require(identity not in identities, "Case role repeats")
        identities.add(identity)
        key = (row["split"], row["image_id"], row["anchor_index"])
        owner = lookup.get(key)
        require(bool(owner is not None) == bool(row["foreground"]), "Case foreground status differs from assigned cache")
        pred = row["pred_bbox_xyxy_input_px"]
        reference = row.get("descriptive_reference_bbox_xyxy_input_px")
        if reference is not None:
            finite_box(reference, "Case descriptive reference")
        else:
            require(row.get("descriptive_reference_id") is None, "Missing descriptive box has a reference identity")
        if owner is not None:
            require(owner["target_id"] == row["owner_target_id"], "Case owner differs from assignment cache")
            require(owner["pred_bbox_xyxy_input_px"] == pred, "Case prediction differs from assignment cache")
            require(owner["q"] == row["q"], "Case q differs from assignment cache")
        else:
            require(row["q"] == 0 and row.get("owner_target_id") is None, "Unassigned case must have no owner and zero q")
        error = [a-b for a, b in zip(pred, reference)] if reference is not None else None
        result = {k: row.get(k) for k in ("split", "image_id", "case_kind", "case_id", "anchor_role", "anchor_index", "foreground", "owner_target_id", "q", "p", "descriptive_reference_id", "descriptive_known_corners", "descriptive_known_corner_side")}
        result.update({"pred_bbox_xyxy_input_px": pred, "descriptive_reference_bbox_xyxy_input_px": reference,
                       "descriptive_reference_edge_error_px": error,
                       "gradient_supervision": "actual assigned owner" if owner else "unassigned, zero native box supervision",
                       "target_id": row.get("descriptive_reference_id")})
        for arm in ("native", "mixture"):
            gradient = owner[arm]["gradient_xyxy_input_px"] if owner else [0.0]*4
            metrics = vector_metrics(gradient, error, row.get("descriptive_known_corner_side")) if error is not None else {
                "gradient_l2": math.sqrt(math.fsum(x*x for x in gradient)),
                "corrective_projection": None, "corrective_cosine": None,
                "nearly_aligned_edge_abs_gradient_sum": None, "edge_corrective_projection": None,
            }
            result[arm] = {"weighted_loss": owner[arm]["weighted_loss"] if owner else 0.0,
                           "gradient_xyxy_input_px": gradient,
                           **metrics}
        output.append(result)
    return output


def run_gradient_audit(assigned_path, case_path, training_boxes_path, output_dir):
    """Public integration API. All inputs must already exist from cached diagnostic forwards."""
    torch, native_loss, native_metrics, native_tal, source_hashes = runtime()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    assigned = rows_of(read_json(assigned_path))
    cases = rows_of(read_json(case_path))
    training = rows_of(read_json(training_boxes_path))
    scale = training_scale(training)
    validation = validate_assigned(assigned)
    # The enclosing driver may use inference_mode for forwards. Disable it here only
    # to create independent box-coordinate leaves, never model-parameter gradients.
    with torch.inference_mode(False), torch.enable_grad():
        fixtures = fixture_checks(torch, native_loss, native_metrics, native_tal)
        native_equivalence = actual_native_equivalence(assigned, torch, native_loss, native_metrics, native_tal)
        results = calculate_assigned(assigned, scale["C_px"], torch, native_metrics.bbox_iou)
    case_rows = case_results(cases, results)
    target_rows = target_results(results)
    groups = {}
    per_target_groups = {}
    for split in ("training", "development"):
        selected = [r for r in results if r["split"] == split]
        groups[split] = {"all": summarize(selected)}
        selected_targets = [r for r in target_rows if r["split"] == split]
        per_target_groups[split] = {"all": summarize(selected_targets)}
        for count in (0, 1, 2):
            groups[split]["known_"+str(count)] = summarize([r for r in selected if r["known_corners"] == count])
            per_target_groups[split]["known_"+str(count)] = summarize([r for r in selected_targets if r["known_corners"] == count])
        groups[split]["one_known_opposite_error_larger"] = summarize([
            r for r in selected if r["known_corners"] == 1
            and r["native"]["opposite_side_abs_error_px"] > r["native"]["known_side_abs_error_px"]
        ])
    case_groups = {}
    for kind in ("miss", "unmatched"):
        selected = [r for r in case_rows if r["case_kind"] == kind]
        case_groups[kind] = {"all_roles": summarize(selected), "unique_cases": len({(r["image_id"],r["case_id"]) for r in selected}),
                             "no_descriptive_reference_rows": sum(r["descriptive_reference_bbox_xyxy_input_px"] is None for r in selected)}
        for role in sorted({r["anchor_role"] for r in selected}):
            case_groups[kind][role] = summarize([r for r in selected if r["anchor_role"] == role])
    require(case_groups["miss"]["unique_cases"] == 18, "The fixed 18 miss cases are incomplete")
    require(case_groups["unmatched"]["unique_cases"] == 50, "The fixed 50 unmatched cases are incomplete")
    write_json(output_dir/"assigned-gradients.json.gz", {"schema": SCHEMA, "rows": results})
    write_json(output_dir/"target-gradients.json.gz", {"schema": SCHEMA, "rows": target_rows})
    write_json(output_dir/"case-gradients.json.gz", {"schema": SCHEMA, "rows": case_rows})
    summary = {
        "schema": SCHEMA, "status": "completed", "protocol": protocol(), "training_scale": scale,
        "input_validation": validation, "fixtures": fixtures, "actual_native_equivalence": native_equivalence,
        "groups": groups, "per_target_groups": per_target_groups, "cases": case_groups,
        "aggregation_units": {"groups": "assigned foreground anchors", "per_target_groups": "reference targets within photographs", "cases": "explicit diagnostic anchor roles, with unique case counts"},
        "counts": {"assigned_foreground_rows": len(results), "assigned_reference_targets": len(target_rows), "case_anchor_rows": len(case_rows), "model_forward_calls": 0, "optimizer_updates": 0, "model_parameter_backward_calls": 0},
        "runtime": {"torch": torch.__version__, "gradient_dtype": "float64", "native_sources_sha256": source_hashes},
        "inputs": {str(Path(p).name): sha256(p) for p in (assigned_path, case_path, training_boxes_path)},
        "outputs_sha256": {name: sha256(output_dir/name) for name in ("assigned-gradients.json.gz", "target-gradients.json.gz", "case-gradients.json.gz")},
        "script_sha256": sha256(__file__),
    }
    write_json(output_dir/"summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assigned", type=Path)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--training-boxes", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-fixtures", action="store_true")
    parser.add_argument("--print-protocol", action="store_true")
    args = parser.parse_args()
    if args.print_protocol:
        print(json.dumps(protocol(), indent=2))
    elif args.check_fixtures:
        torch, native_loss, native_metrics, native_tal, _ = runtime()
        with torch.inference_mode(False), torch.enable_grad():
            result = fixture_checks(torch, native_loss, native_metrics, native_tal)
        print(json.dumps(result, indent=2))
    else:
        require(all((args.assigned, args.cases, args.training_boxes, args.output)), "All four input/output paths are required")
        summary = run_gradient_audit(args.assigned, args.cases, args.training_boxes, args.output)
        print(json.dumps({"schema": summary["schema"], "status": summary["status"], "counts": summary["counts"], "C_px": summary["training_scale"]["C_px"]}, indent=2))


if __name__ == "__main__":
    main()
