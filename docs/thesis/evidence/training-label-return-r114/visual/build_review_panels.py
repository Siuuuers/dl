#!/usr/bin/env python3
"""Render original-pixel R113/R114 review figures from retained outputs only."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--evidence", type=Path, required=True,
                    help="Extracted R113 return containing staging.json, evaluation/ and references/")
parser.add_argument("--images", type=Path, required=True,
                    help="Original validation PNG directory; every used image is hash-verified")
parser.add_argument("--analysis", type=Path, required=True,
                    help="R114 saved-output audit directory containing summary.json")
parser.add_argument("--output", type=Path, required=True,
                    help="Destination for the four PNG panels and panel-provenance.json")
args = parser.parse_args()
for name in ("evidence", "images", "analysis"):
    if not getattr(args, name).is_dir():
        parser.error(f"--{name} must name an existing directory")
RETURN, ORIGINALS, ANALYSIS, OUT = [getattr(args, name).resolve()
                                   for name in ("evidence", "images", "analysis", "output")]
OUT.mkdir(parents=True, exist_ok=True)
HEAD = "one2one"
REF_COLOR = "#ffda44"
PRED_COLOR = "#00d5ed"
OTHER_COLOR = "#f565df"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


stage = read(RETURN / "staging.json")
summary = read(RETURN / "evaluation/summary.json")
details = json.loads(gzip.decompress((RETURN / "evaluation/details.json.gz").read_bytes()))
assert digest(RETURN / "evaluation/details.json.gz") == summary["evidence_sha256"]["details.json.gz"]
image_entries = {r["id"]: r for r in stage["roles"]["reference"] if r["split"] == "val"}
ref_source = stage["references"]["r111"]
assert digest(RETURN / "references/r111/manifest.json") == ref_source["manifest_sha256"]
rasters, gold, source_records = {}, {}, {}


def inputs(identity):
    if identity in rasters:
        return rasters[identity], gold[identity]
    path = ORIGINALS / (identity + ".png")
    assert digest(path) == image_entries[identity]["image_sha256"], identity
    raster = np.asarray(Image.open(path).convert("RGB"))
    assert raster.shape == (720, 1280, 3)
    label = RETURN / "references/r111/labels" / (identity + ".txt")
    assert digest(label) == ref_source["labels"][identity]["sha256"]
    rows = []
    for line in label.read_text().splitlines():
        if not line.strip():
            continue
        values = [float(v) for v in line.split()]
        assert len(values) == 11 and values[0] == 0
        cx, cy, w, h = np.asarray(values[1:5]) * [1280, 720, 1280, 720]
        rows.append({"bbox_xyxy": [float(cx-w/2), float(cy-h/2), float(cx+w/2), float(cy+h/2)],
                     "keypoints": [[values[5]*1280, values[6]*720, values[7]],
                                   [values[8]*1280, values[9]*720, values[10]]]})
    rasters[identity], gold[identity] = raster, rows
    source_records[identity] = {"image": str(path), "image_sha256": digest(path),
                                "label": str(label), "label_sha256": digest(label)}
    return raster, rows


def iou(a, b):
    intersection = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    union = max(0., a[2]-a[0])*max(0., a[3]-a[1]) + max(0., b[2]-b[0])*max(0., b[3]-b[1]) - intersection
    return intersection / union if union else 0.


def crop_bounds(boxes, min_width=240, min_height=138, pad=22):
    x1 = min(b[0] for b in boxes)-pad
    y1 = min(b[1] for b in boxes)-pad
    x2 = max(b[2] for b in boxes)+pad
    y2 = max(b[3] for b in boxes)+pad
    width, height = max(min_width, x2-x1), max(min_height, y2-y1)
    ratio = min_width/min_height
    width = min(1280, max(width, height*ratio))
    height = min(720, max(height, width/ratio))
    cx, cy = (x1+x2)/2, (y1+y2)/2
    left = min(max(0, cx-width/2), 1280-width)
    top = min(max(0, cy-height/2), 720-height)
    return [int(math.floor(left)), int(math.floor(top)), int(math.ceil(left+width)), int(math.ceil(top+height))]


def canvas(ax, identity, crop):
    raster, _ = inputs(identity)
    x1, y1, x2, y2 = crop
    ax.imshow(raster[y1:y2, x1:x2], extent=(x1, x2, y2, y1), interpolation="nearest", aspect="equal")
    ax.set_xlim(x1, x2)
    ax.set_ylim(y2, y1)
    ax.tick_params(labelsize=7, length=2, pad=2)
    ax.locator_params(axis="both", nbins=4)
    for spine in ax.spines.values():
        spine.set_color("#777")
        spine.set_linewidth(.6)


def draw_box(ax, row, color, *, dashed=False, reference=False, label=None, linewidth=1.6):
    x1, y1, x2, y2 = row["bbox_xyxy"]
    ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor=color,
                           linewidth=linewidth, linestyle="--" if dashed else "-", zorder=4))
    for x, y, confidence in row["keypoints"]:
        if (confidence == 2 if reference else confidence >= .5):
            ax.plot(x, y, marker="D" if reference else "o", ms=4.0, mfc=color if reference else PRED_COLOR,
                    mec="#101010", mew=.6, linestyle="none", zorder=6)
    if label:
        limits = ax.get_xlim(), ax.get_ylim()
        x = max(limits[0][0]+3, min(x1+3, limits[0][1]-30))
        y = max(limits[1][1]+8, min(y1+9, limits[1][0]-4))
        ax.text(x, y, label, color=color, fontsize=7, va="center", zorder=7,
                bbox={"facecolor": "#101010", "edgecolor": "none", "alpha": .8, "pad": 1.3})


def case_for(role, identity, index):
    return next(r for r in details["references"]["r111"][role][HEAD]["cases"]
                if r["image"] == identity and r["reference_index"] == index)


def selected_output(role, identity, index):
    _, refs = inputs(identity)
    case = case_for(role, identity, index)
    predictions = details["predictions"][role][HEAD][identity]
    if case["detected"]:
        pi = case["prediction_index"]
        return {"kind": "matched", "index": pi, "anchor": case["anchor"],
                "iou": iou(refs[index]["bbox_xyxy"], predictions[pi]["bbox_xyxy"]), "prediction": predictions[pi]}
    values = [iou(refs[index]["bbox_xyxy"], p["bbox_xyxy"]) for p in predictions]
    if not values or max(values) <= 0:
        return None
    pi = int(np.argmax(values))
    return {"kind": "highest_IoU_emitted_unmatched_to_target", "index": pi,
            "anchor": details["final_anchor_ids"][role][HEAD][identity][pi],
            "iou": values[pi], "prediction": predictions[pi]}


def render_selection(ax, selected):
    if selected is None:
        return "No overlapping final output"
    matched = selected["kind"] == "matched"
    pred = selected["prediction"]
    draw_box(ax, pred, PRED_COLOR if matched else OTHER_COLOR, dashed=not matched)
    name = "Matched" if matched else "Closest by IoU; not matched"
    return f"{name} | p={pred['confidence']:.3f}, IoU={selected['iou']:.3f}"


def legend(fig, *, extra=False, y=.044):
    handles = [Patch(facecolor="none", edgecolor=REF_COLOR, linewidth=2, label="R111 reference box"),
               Line2D([], [], marker="D", color="none", markerfacecolor=REF_COLOR,
                      markeredgecolor="#101010", markersize=5, label="Known reference corner"),
               Patch(facecolor="none", edgecolor=OTHER_COLOR, linewidth=2, linestyle="--",
                     label="Selected final output" if extra else "Closest final output if target is missed"),
               Line2D([], [], marker="o", color="none", markerfacecolor=PRED_COLOR,
                      markeredgecolor="#101010", markersize=5, label="Predicted corner, confidence ≥0.50")]
    if not extra:
        handles.insert(2, Patch(facecolor="none", edgecolor=PRED_COLOR, linewidth=2, label="Matched final output"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, y),
               ncol=3 if not extra else 2, fontsize=8, frameon=False)


plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white",
                     "axes.titleweight": "normal", "axes.titlesize": 10, "savefig.facecolor": "white"})
metadata = {"source_commit": summary["source"], "head": HEAD,
            "input_directories": {"evidence": str(RETURN), "images": str(ORIGINALS), "analysis": str(ANALYSIS)},
            "summary_sha256": digest(RETURN / "evaluation/summary.json"),
            "details_sha256": digest(RETURN / "evaluation/details.json.gz"),
            "reference_manifest_sha256": ref_source["manifest_sha256"],
            "coordinate_system": "original 1280x720 pixels; no image warps or photometric changes",
            "original_pixel_rendering": "nearest-neighbor display; crops shared across paired arms",
            "output_selection": "matched final output if present; otherwise highest-IoU overlapping final output; no dense proposals",
            "thresholds": {"score_strictly_greater_than": .25, "match_iou_at_least": .5, "shown_point_confidence_at_least": .5},
            "transitions": [], "remaining_misses": [], "other_extras": []}


def transitions_panel():
    cohort = [("new_000008", 35, "Gain"), ("new_000010", 33, "Gain"), ("new_000008", 32, "Loss")]
    fig, axes = plt.subplots(3, 3, figsize=(13.2, 8.8), squeeze=False)
    fig.subplots_adjust(top=.89, bottom=.14, left=.05, right=.99, wspace=.12, hspace=.39)
    fig.suptitle("Two detection gains and one loss on the same development images", fontsize=15, x=.52, y=.985)
    fig.text(.52, .945, "Final one-to-one outputs only · same crop in every column · lower-scoring dense proposals are not shown", ha="center", fontsize=10)
    for rownum, (identity, index, outcome) in enumerate(cohort):
        _, refs = inputs(identity)
        ref = refs[index]
        selections = {role: selected_output(role, identity, index) for role in ["reference", "candidate"]}
        boxes = [ref["bbox_xyxy"]] + [s["prediction"]["bbox_xyxy"] for s in selections.values() if s and s["iou"] >= .1]
        crop = crop_bounds(boxes, min_width=270, min_height=150)
        identifier = f"{int(identity.split('_')[-1])} / R{index+1:03d}"
        for col in range(3):
            canvas(axes[rownum, col], identity, crop)
        axes[rownum, 0].set_title(f"{outcome}: {identifier} — original pixels", loc="left", fontsize=10)
        for col, role, title in [(1, "reference", "Fresh control"), (2, "candidate", "Corrected labels")]:
            ax = axes[rownum, col]
            draw_box(ax, ref, REF_COLOR, reference=True)
            status = render_selection(ax, selections[role])
            ax.set_title(title + "\n" + status, fontsize=9, loc="left")
        metadata["transitions"].append({"reference_id": identity+f"/R{index+1:03d}", "outcome": outcome,
            "reference": ref, "crop_xyxy": crop, "arms": selections})
    legend(fig, y=.04)
    fig.text(.5, .016, "Coordinates are original pixels. Only the selected final output is overlaid; other outputs are omitted. Unknown reference corners are not drawn.",
             ha="center", fontsize=8)
    path = OUT / "detection-transitions-original-pixels.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)


def misses_panel():
    cohort = [c for c in details["references"]["r111"]["candidate"][HEAD]["cases"] if not c["detected"]]
    assert len(cohort) == 10
    fig, axes = plt.subplots(5, 2, figsize=(10.8, 14.4), squeeze=False)
    fig.subplots_adjust(top=.915, bottom=.09, left=.06, right=.99, wspace=.15, hspace=.39)
    fig.suptitle("All ten remaining candidate misses", fontsize=16, y=.985)
    fig.text(.5, .962, "Original pixels + target reference + highest-IoU overlapping final output, if any", ha="center", fontsize=10)
    for ax, case in zip(axes.flat, cohort):
        identity, index = case["image"], case["reference_index"]
        _, refs = inputs(identity)
        ref = refs[index]
        selection = selected_output("candidate", identity, index)
        boxes = [ref["bbox_xyxy"]] + ([selection["prediction"]["bbox_xyxy"]] if selection and selection["iou"] >= .1 else [])
        crop = crop_bounds(boxes)
        canvas(ax, identity, crop)
        draw_box(ax, ref, REF_COLOR, reference=True)
        status = render_selection(ax, selection)
        corners = sum(p[2] == 2 for p in ref["keypoints"])
        ax.set_title(f"{int(identity.split('_')[-1])} / R{index+1:03d} · {corners} known corner(s)\n{status}", fontsize=9, loc="left")
        metadata["remaining_misses"].append({"reference_id": case["reference_id"], "reference": ref,
            "crop_xyxy": crop, "selected_candidate_final_output": selection})
    legend(fig, extra=True, y=.025)
    fig.text(.5, .009, "No dense proposals shown. A nearby output is not assigned physical ownership by this panel. Coordinates are original pixels.", ha="center", fontsize=8)
    fig.savefig(OUT / "candidate-ten-misses-original-pixels.png", dpi=165)
    plt.close(fig)


def extras_panel():
    cohort = details["references"]["r111"]["candidate"][HEAD]["unmatched"]
    assert len(cohort) == 15 and all(r["category"] == "other" for r in cohort)
    fig, axes = plt.subplots(5, 3, figsize=(15.2, 14.7), squeeze=False)
    fig.subplots_adjust(top=.915, bottom=.085, left=.045, right=.99, wspace=.16, hspace=.40)
    fig.suptitle("All fifteen candidate “other” extras", fontsize=17, y=.985)
    fig.text(.5, .962, "Original pixels · each unmatched final output · highest-IoU R111 reference, if overlapping", ha="center", fontsize=11)
    for number, (ax, entry) in enumerate(zip(axes.flat, cohort), 1):
        identity, prediction = entry["image"], entry["prediction"]
        _, refs = inputs(identity)
        overlaps = [iou(prediction["bbox_xyxy"], r["bbox_xyxy"]) for r in refs]
        best = int(np.argmax(overlaps)) if overlaps and max(overlaps) > 0 else None
        boxes = [prediction["bbox_xyxy"]] + ([refs[best]["bbox_xyxy"]] if best is not None and overlaps[best] >= .1 else [])
        crop = crop_bounds(boxes, min_width=245, min_height=142)
        canvas(ax, identity, crop)
        if best is not None:
            draw_box(ax, refs[best], REF_COLOR, reference=True, label=f"R{best+1:03d}")
        draw_box(ax, prediction, OTHER_COLOR, dashed=True)
        # Give predicted corner markers the same cyan meaning across all figures.
        for x, y, confidence in prediction["keypoints"]:
            if confidence >= .5:
                ax.plot(x, y, "o", ms=4, mfc=PRED_COLOR, mec="#101010", mew=.6, zorder=8)
        matchtext = f"Best reference IoU={overlaps[best]:.3f}" if best is not None else "No overlapping reference box"
        ax.set_title(f"E{number:02d} · image {int(identity.split('_')[-1])} · p={prediction['confidence']:.3f}\n{matchtext} · A{entry['anchor']}", fontsize=9, loc="left")
        metadata["other_extras"].append({"review_id": f"E{number:02d}", "image_id": identity,
            "prediction_index": entry["prediction_index"], "anchor": entry["anchor"], "prediction": prediction,
            "crop_xyxy": crop, "highest_iou_reference_index": best,
            "highest_iou_reference_id": identity+f"/R{best+1:03d}" if best is not None else None,
            "highest_reference_iou": overlaps[best] if best is not None else 0.})
    legend(fig, extra=True, y=.025)
    fig.text(.5, .009, "R denotes a reference row; A denotes a saved anchor index. Highest IoU is a geometric comparison, not a physical ownership claim.", ha="center", fontsize=8)
    fig.savefig(OUT / "candidate-fifteen-extras-original-pixels.png", dpi=165)
    plt.close(fig)


def suppression_panel():
    """Render the root-audited event, mapping retained rows with frozen geometry."""
    audit_path = ANALYSIS / "summary.json"
    audit = read(audit_path)
    event = next(r for r in audit["misses"]["candidate"] if r["reference_id"] == "new_000008/R001")
    assert event["earliest_failure"] == "postclip_suppression"
    link = next(r for r in event["suppression_links"] if r["anchor"] == 239 and r["suppressor_anchor"] == 14759)
    npz_path = RETURN / "evaluation/native-stage-arrays.npz"
    assert digest(npz_path) == summary["evidence_sha256"]["native-stage-arrays.npz"]
    with np.load(npz_path) as arrays:
        prefix = "candidate/one2one/new_000008/"
        indices = arrays[prefix+"selected_anchor_ids"]
        rows = arrays[prefix+"preclip_rows"]
        source_rows = np.stack([rows[np.flatnonzero(indices == anchor)[0]] for anchor in (239, 14759)])
    # Literal fixed inverse mapping from returned run_current_heads_r75.mapped_records.
    values = np.asarray(source_rows, dtype=np.float32).copy()
    values[:, [1, 3, 7, 10]] -= np.float32(8)
    values[:, [0, 2, 6, 9]] = np.clip(values[:, [0, 2, 6, 9]], 0, 1280)
    values[:, [1, 3, 7, 10]] = np.clip(values[:, [1, 3, 7, 10]], 0, 720)
    outputs = [{"class_id": int(r[5]), "bbox_xyxy": r[:4].tolist(), "confidence": float(r[4]),
                "keypoints": r[6:].reshape(2, 3).tolist()} for r in values]
    assert outputs[0]["bbox_xyxy"] == event["best_eligible_box"]
    final = details["predictions"]["candidate"][HEAD]["new_000008"]
    final_ids = details["final_anchor_ids"]["candidate"][HEAD]["new_000008"]
    assert 239 not in final_ids and outputs[1] == final[final_ids.index(14759)]
    _, refs = inputs("new_000008")
    target = refs[0]
    assert abs(iou(outputs[0]["bbox_xyxy"], target["bbox_xyxy"])-link["target_iou"]) < 1e-7
    assert abs(iou(outputs[1]["bbox_xyxy"], target["bbox_xyxy"])-link["suppressor_target_iou"]) < 1e-7
    assert abs(iou(outputs[0]["bbox_xyxy"], outputs[1]["bbox_xyxy"])-link["mutual_iou"]) < 1e-7
    crop = crop_bounds([target["bbox_xyxy"]]+[r["bbox_xyxy"] for r in outputs], min_width=285, min_height=110, pad=18)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    fig.subplots_adjust(top=.76, bottom=.28, left=.04, right=.99, wspace=.13)
    fig.suptitle("One miss and one extra linked by the recorded suppression step", fontsize=15, y=.98)
    fig.text(.5, .865, "Candidate image 8 / R001 · eligible proposal A239 is removed; higher-score output A14759 remains", ha="center", fontsize=10)
    for ax in axes:
        canvas(ax, "new_000008", crop)
    axes[0].set_title("Original pixels", fontsize=10, loc="left")
    for ax, pred, color, title in zip(axes[1:], outputs, [PRED_COLOR, OTHER_COLOR],
                                    ["A239 — suppressed", "A14759 — retained other extra"]):
        draw_box(ax, target, REF_COLOR, reference=True)
        draw_box(ax, pred, color, dashed=True)
        ax.set_title(title+f"\np={pred['confidence']:.5f}, reference IoU={iou(pred['bbox_xyxy'],target['bbox_xyxy']):.5f}",
                     fontsize=9, loc="left")
    handles = [Patch(facecolor="none", edgecolor=REF_COLOR, linewidth=2, label="R111 reference"),
               Patch(facecolor="none", edgecolor=PRED_COLOR, linewidth=2, linestyle="--", label="Suppressed eligible proposal"),
               Patch(facecolor="none", edgecolor=OTHER_COLOR, linewidth=2, linestyle="--", label="Retained final output"),
               Line2D([], [], marker="D", color="none", markerfacecolor=REF_COLOR, markeredgecolor="#101010", markersize=5, label="Known reference corner"),
               Line2D([], [], marker="o", color="none", markerfacecolor=PRED_COLOR, markeredgecolor="#101010", markersize=5, label="Predicted corner, confidence ≥0.50")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .075), ncol=3, fontsize=8, frameon=False)
    fig.text(.5, .195, f"The two prediction boxes overlap at IoU={link['mutual_iou']:.5f}, above the fixed 0.50 suppression threshold.", ha="center", fontsize=10)
    fig.text(.5, .025, "Both scores pass 0.25. The retained box falls below the 0.50 reference-match threshold. This is a recorded output-stage event, not a new inference run.", ha="center", fontsize=8)
    fig.savefig(OUT / "suppression-linked-miss-extra-original-pixels.png", dpi=180)
    plt.close(fig)
    metadata["suppression_event"] = {"reference_id": "new_000008/R001", "source_audit_sha256": digest(audit_path),
        "native_arrays_sha256": digest(npz_path), "crop_xyxy": crop, "suppressed": {"anchor":239, "prediction":outputs[0]},
        "retained": {"anchor":14759, "prediction":outputs[1]}, "audited_link":link}


transitions_panel()
misses_panel()
extras_panel()
suppression_panel()
metadata["sources"] = source_records
metadata["figures"] = {p.name: {"sha256": digest(p), "bytes": p.stat().st_size}
                       for p in sorted(OUT.glob("*-original-pixels.png"))}
metadata["renderer_sha256"] = digest(Path(__file__))
(OUT / "panel-provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
print(json.dumps({"figures": metadata["figures"], "original_images_verified": len(source_records),
                  "transitions": len(metadata["transitions"]), "misses": len(metadata["remaining_misses"]),
                  "extras": len(metadata["other_extras"])}, indent=2))
