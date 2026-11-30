#!/usr/bin/env python3
"""Render the PR168 miss audit from saved evidence and verified photographs.

No inference, training, or threshold optimization is performed.
The contact sheet crops original photographs and draws the fixed R73 reference
boxes. The chart displays the exact score-event curves and diagnostic operating
points already selected by analyze_r94_return_misses.py.

Example:
    python -B scripts/render_r94_miss_audit.py \
      --evidence docs/thesis/evidence/r94-return-misses \
      --returned-evidence /path/to/extracted/pr168/evidence
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw, ImageFont, __version__ as PILLOW_VERSION


ROOT = Path(__file__).resolve().parents[1]
ROLES = ("reference", "candidate")
COLORS = {"reference": "#2468A0", "candidate": "#BA510D"}
INK = "#172D3B"
MUTED = "#526473"
YELLOW = (255, 224, 0)
POINT_NAMES = ("published_025", "best_at_control_extra_limits", "fewest_extras_at_control_misses")


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path)
    payload = path.read_bytes()
    return json.loads(gzip.decompress(payload) if path.suffix == ".gz" else payload)


def font(size, bold=False):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def box_iou(a, b):
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    if not intersection:
        return 0.
    area_a, area_b = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    scale = max(area_a, area_b)
    return (intersection / scale) / (area_a / scale + area_b / scale - intersection / scale)


def validate(evidence, returned, images_root, manifest_path):
    """Check evidence identity and every development photograph before rendering."""
    summary = read(evidence / "summary.json")
    misses = read(evidence / "misses.json.gz")
    returned_summary = read(returned / "evaluation/summary.json")
    details_path = returned / "evaluation/details.json.gz"
    require(summary["schema"] == "r94-return-miss-audit-v1", "Unexpected audit schema")
    require(summary["development_only"] and not summary["automatic_promotion"], "Audit scope differs")
    require(summary["source_commit"] == returned_summary["source"], "Returned source differs")
    require(summary["published_measurement"] == returned_summary["measurement"], "Published measurements differ")
    require(sha(details_path) == returned_summary["evidence_sha256"]["details.json.gz"], "Returned details SHA differs")
    details = read(details_path)
    plan = read(returned / "staging.json")
    require(sha(returned / "staging.json") == returned_summary["staging_sha256"], "Staging SHA differs")
    manifest = read(manifest_path)
    inventory = {r["id"]: r for r in manifest["records"] if r["split"] == "val"}
    entries = {r["id"]: r for r in plan["roles"]["reference"] if r["split"] == "val"}
    require(set(inventory) == set(entries) and len(entries) == 20, "Development photograph membership differs")
    image_paths, photo_hashes = {}, {}
    for image_id, record in sorted(entries.items()):
        expected = record["image_sha256"]
        require(inventory[image_id]["image_sha256"] == expected, "Manifest photograph SHA differs")
        path = images_root / Path(record["image"]).name
        require(sha(path) == expected, "Photograph SHA differs: " + image_id)
        with Image.open(path) as image:
            require(image.size == (1280, 720), "Photograph dimensions differ: " + image_id)
        image_paths[image_id], photo_hashes[image_id] = path, expected
    rows = sorted((c for c in misses["r73"]["candidate"] if c["other_arm_detected"]), key=lambda r: r["reference_id"])
    lost = summary["published_measurement"]["paired_changes"]["r73"]["one2one"]["lost_reference_ids"]
    require([r["reference_id"] for r in rows] == sorted(lost), "New-miss membership differs")
    require(len(rows) == 9, "This R94 contact sheet expects exactly nine newly missed fronts")
    return summary, details, rows, image_paths, photo_hashes


def crop_bounds(box, size, aspect=2.):
    """Keep a reproducible context margin; use integer crop bounds for mapping."""
    width, height = size
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    crop_width = max(320., box[2] - box[0] + 160., aspect * (box[3] - box[1] + 100.))
    crop_width = min(crop_width, width, height * aspect)
    crop_height = crop_width / aspect
    left = int(math.floor(max(0., min(width - crop_width, cx - crop_width / 2))))
    top = int(math.floor(max(0., min(height - crop_height, cy - crop_height / 2))))
    right = min(width, int(math.ceil(left + crop_width)))
    bottom = min(height, int(math.ceil(top + crop_height)))
    return left, top, right, bottom


def contact_sheet(out, rows, details, image_paths):
    panel_w, picture_w, picture_h = 600, 576, 288
    panel_h, gap, margin, top = 414, 18, 28, 134
    width = 2 * margin + 3 * panel_w + 2 * gap
    height = top + 3 * panel_h + 2 * gap + 110
    sheet = Image.new("RGB", (width, height), "#F7F9FB")
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 22), "Nine fronts detected by the control and missed by the R94 candidate", font=font(32, True), fill=INK)
    draw.text((margin, 70), "R73 reference | one-to-one outputs | fixed score > 0.25 | same 20 development photographs", font=font(21), fill=MUTED)
    draw.rectangle((margin, 106, margin + 23, 122), outline=YELLOW, width=3)
    draw.text((margin + 33, 102), "Yellow: annotated visible-front extent. Crops provide context; no prediction box is drawn.", font=font(19), fill=MUTED)
    reference = {c["reference_id"]: c for c in details["references"]["r73"]["reference"]["one2one"]["cases"]}
    rendered = []
    for index, case in enumerate(rows):
        x = margin + (index % 3) * (panel_w + gap)
        y = top + (index // 3) * (panel_h + gap)
        draw.rounded_rectangle((x, y, x + panel_w, y + panel_h), radius=8, fill="white", outline="#D8E1E8", width=1)
        rid, image_id = case["reference_id"], case["image"]
        control = reference[rid]
        require(control["detected"] and control["prediction_index"] is not None, "Control is not matched: " + rid)
        prediction = details["predictions"]["reference"]["one2one"][image_id][control["prediction_index"]]
        control_iou = box_iou(prediction["bbox_xyxy"], case["target"]["bbox_xyxy"])
        require(control_iou >= .5 and prediction["confidence"] > .25, "Control witness differs")
        witness = case["highest_score_eligible"]
        require(witness is not None and witness["iou"] >= .5, "Candidate lacks an eligible geometry witness")
        require(abs(box_iou(witness["prediction"]["bbox_xyxy"], case["target"]["bbox_xyxy"]) - witness["iou"]) < 1e-12, "Witness IoU differs")
        draw.text((x + 12, y + 9), rid, font=font(22, True), fill=INK)
        known = f"Known corners: {case['known_corners']}"
        draw.text((x + panel_w - 12 - draw.textlength(known, font=font(17)), y + 14), known, font=font(17), fill=MUTED)
        draw.text((x + 12, y + 42), f"Control matched: score {prediction['confidence']:.3f} | IoU {control_iou:.3f}", font=font(18), fill=COLORS["reference"])
        draw.text((x + 12, y + 68), f"Candidate best eligible: score {witness['confidence']:.3f} | IoU {witness['iou']:.3f}", font=font(18), fill=COLORS["candidate"])
        with Image.open(image_paths[image_id]) as original:
            original = original.convert("RGB")
            box = case["target"]["bbox_xyxy"]
            bounds = crop_bounds(box, original.size)
            crop = original.crop(bounds).resize((picture_w, picture_h), Image.Resampling.LANCZOS)
        left, top_edge, right, bottom = bounds
        scaled = [(box[0] - left) * picture_w / (right - left), (box[1] - top_edge) * picture_h / (bottom - top_edge),
                  (box[2] - left) * picture_w / (right - left), (box[3] - top_edge) * picture_h / (bottom - top_edge)]
        ImageDraw.Draw(crop).rectangle(scaled, outline=YELLOW, width=3)
        sheet.paste(crop, (x + 12, y + 102))
        stage = {"confidence_below_cutoff": "Eligible box exists; its score does not pass 0.25.",
                 "top300_exclusion": "Eligible raw box is outside native top300.",
                 "postclip_suppression": "Eligible above-cutoff box is suppressed.",
                 "matching_competition": "Eligible final output matches another reference."}.get(case["category"], case["category"])
        draw.text((x + 12, y + 391), stage, font=font(16), fill=MUTED)
        rendered.append({"reference_id": rid, "image_id": image_id, "crop_xyxy": list(bounds),
                         "control_score": prediction["confidence"], "control_iou": control_iou,
                         "candidate_anchor": witness["anchor"], "candidate_score": witness["confidence"],
                         "candidate_iou": witness["iou"], "candidate_in_top300": witness["in_top300"]})
    footer = height - 86
    draw.text((margin, footer), "Candidate best eligible = highest-score raw box with reference IoU >= 0.50; scores are model outputs, not calibrated probabilities.", font=font(19), fill=MUTED)
    draw.text((margin, footer + 29), "Known corners describe annotation availability. These nine fixed-cutoff losses do not establish a training-time causal mechanism.", font=font(19), fill=MUTED)
    draw.text((margin, footer + 58), "Original photograph bytes were SHA-256 verified; the figure uses only crops, resizing, and a reference-box overlay.", font=font(18), fill=MUTED)
    path = out / "new-misses-contact-sheet.png"
    sheet.save(path, optimize=True)
    return path, rendered


def load_curves(path):
    rows = defaultdict(list)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["reference"] != "r73":
                continue
            rows[row["role"]].append({"threshold": float(row["threshold_strict_gt"]),
                                       **{k: int(row[k]) for k in ("fn", "fp", "duplicate_fp", "other_fp")}})
    require(set(rows) == set(ROLES), "Confidence curve roles differ")
    for role, entries in rows.items():
        require(all(a["threshold"] >= b["threshold"] and a["fp"] <= b["fp"] and a["fn"] >= b["fn"] for a, b in zip(entries, entries[1:])), "Confidence curve order differs: " + role)
    return rows


def confidence_plot(out, summary, csv_path):
    curves = load_curves(csv_path)
    settings = summary["confidence_sensitivity"]["r73"]
    points = []
    for point_name in POINT_NAMES:
        for role in ROLES:
            point = settings[role]["points"].get(point_name)
            if point is None:
                continue
            measured = next((r for r in reversed(curves[role]) if r["threshold"] >= point["threshold_strict_gt"]), None)
            # A fixed cutoff need not coincide with a score event; all its counts must still lie on the curve.
            require(measured is not None and all(measured[k] == point[k] for k in ("fn", "fp", "duplicate_fp", "other_fp")), "Operating point is not reproduced by score events")
            points.append({"id": chr(ord("A") + len(points)), "name": point_name, "role": role, **point})
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 11,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#A8B7C2",
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"}):
        fig = plt.figure(figsize=(13.4, 8.4), facecolor="white")
        grid = fig.add_gridspec(1, 2, width_ratios=(1.72, 1.), left=.07, right=.98, bottom=.18, top=.81, wspace=.13)
        ax, key = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
        fig.text(.07, .94, "R94 confidence sensitivity on the same development photographs", fontsize=18, weight="bold")
        fig.text(.07, .895, "R73 | 658 reference fronts in 20 photographs | fixed native top300 and postclip IoU > 0.50", fontsize=10.5, color=MUTED)
        fig.text(.07, .855, "Exact attainable score events; markers identify the independently replayed diagnostic operating points.", fontsize=10, color=MUTED)
        for role in ROLES:
            entries = curves[role]
            require(len(entries) == settings[role]["events"], "Curve event count differs")
            ax.plot([r["fp"] for r in entries], [r["fn"] for r in entries], color=COLORS[role], lw=1.8, marker=".", markersize=2.2, alpha=.9)
        ax.set(xlim=(0, 80), ylim=(0, 60), xlabel="Total extra outputs (duplicates + other extras)", ylabel="Missed reference fronts")
        ax.set_xticks(range(0, 81, 10)); ax.set_yticks(range(0, 61, 10))
        ax.grid(True, color="#E6ECF1", linewidth=.7)
        ax.set_axisbelow(True)
        ax.text(.025, .035, "Fewer misses and extras are preferred", transform=ax.transAxes, color=MUTED, fontsize=9)
        ax.legend(handles=[Line2D([0], [0], color=COLORS[role], lw=2, label="QFL control" if role == "reference" else "Background-mixture candidate") for role in ROLES], loc="upper right", frameon=False, fontsize=9.5)
        groups = defaultdict(list)
        for point in points:
            groups[(point["role"], point["fp"], point["fn"])].append(point)
        offsets = {"A": (24, 32), "B": (-35, 18), "C": (26, -13), "D": (-34, -29), "E": (-45, 8), "F": (-34, -29)}
        for (role, extras, misses), same in groups.items():
            label = "/".join(p["id"] for p in same)
            marker = "o" if any(p["name"] == "published_025" for p in same) else "s"
            ax.scatter([extras], [misses], s=62, marker=marker, color=COLORS[role], edgecolor="white", linewidth=.8, zorder=5)
            ax.annotate(label, (extras, misses), xytext=offsets[same[0]["id"]], textcoords="offset points",
                        color=COLORS[role], weight="bold", fontsize=10.5,
                        arrowprops={"arrowstyle": "-", "color": COLORS[role], "linewidth": .8}, zorder=6)
        key.axis("off")
        control = settings["reference"]["points"]["published_025"]
        key.text(0., 1., "Marked operating points", fontsize=12, weight="bold", va="top")
        key.text(0., .93, "M = misses    D = duplicates    O = other extras", fontsize=9, color=MUTED)
        descriptions = {"published_025": "Published fixed cutoff",
                        "best_at_control_extra_limits": f"Minimum M with D <= {control['duplicate_fp']}, O <= {control['other_fp']}",
                        "fewest_extras_at_control_misses": f"Minimum extras with M <= {control['fn']}"}
        for index, point in enumerate(points):
            y = .85 - index * .135
            role_label = "Control" if point["role"] == "reference" else "Candidate"
            threshold = f"{point['threshold_strict_gt']:.10g}"
            key.text(0., y, f"{point['id']}  {role_label}  |  M {point['fn']}   D {point['duplicate_fp']}   O {point['other_fp']}", color=COLORS[point["role"]], weight="bold", fontsize=10.2)
            key.text(.055, y - .042, descriptions[point["name"]], color=MUTED, fontsize=9)
            key.text(.055, y - .079, f"Strict score > {threshold}", color=MUTED, fontsize=9)
        fig.text(.07, .105, "Exploratory development analysis: thresholds were examined and selected on these same photographs.", fontsize=10.5, weight="bold", color=INK)
        fig.text(.07, .068, "The plotted range is limited to <=80 extras and <=60 misses for readability; the CSV retains every score event.", fontsize=9.5, color=MUTED)
        fig.text(.07, .035, "No independent-test improvement, probability calibration, or automatic model/threshold promotion is established.", fontsize=9.5, color=MUTED)
        png, pdf = out / "confidence-tradeoff.png", out / "confidence-tradeoff.pdf"
        fig.savefig(png, dpi=180)
        fig.savefig(pdf, metadata={"Creator": "render_r94_miss_audit.py", "CreationDate": None, "ModDate": None})
        plt.close(fig)
    return (png, pdf), points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True, help="Audit output folder containing summary.json, misses.json.gz and confidence-curves.csv")
    parser.add_argument("--returned-evidence", type=Path, required=True, help="Verified extracted PR168 evidence folder, containing evaluation/ and staging.json")
    parser.add_argument("--images-root", type=Path, default=ROOT / "data/images/val", help="Folder containing the twenty original development photographs")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifest.json", help="Repository image identity manifest")
    args = parser.parse_args()
    summary, details, rows, images, photo_hashes = validate(args.evidence, args.returned_evidence, args.images_root, args.manifest)
    contact, rendered = contact_sheet(args.evidence, rows, details, images)
    charts, points = confidence_plot(args.evidence, summary, args.evidence / "confidence-curves.csv")
    provenance = {"schema": "r94-return-miss-figures-v1", "source_commit": summary["source_commit"],
                  "return_commit": summary["return_commit"], "development_only": True,
                  "automatic_promotion": False, "model_forwards": 0, "optimizer_updates": 0,
                  "renderer_sha256": sha(Path(__file__)),
                  "audit_inputs_sha256": {name: sha(args.evidence / name) for name in ("summary.json", "misses.json.gz", "confidence-curves.csv")},
                  "returned_details_sha256": sha(args.returned_evidence / "evaluation/details.json.gz"),
                  "image_manifest_sha256": sha(args.manifest), "verified_photo_sha256": photo_hashes,
                  "contact_sheet_cases": rendered, "marked_operating_points": points,
                  "plot_limits": {"total_extras": [0, 80], "misses": [0, 60]},
                  "versions": {"python": platform.python_version(), "matplotlib": matplotlib.__version__, "pillow": PILLOW_VERSION},
                  "outputs_sha256": {path.name: sha(path) for path in (contact, *charts)}}
    (args.evidence / "figure-manifest.json").write_text(json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"photos_verified": len(photo_hashes), "new_misses_rendered": len(rows), "figures": [str(p) for p in (contact, *charts)]}, indent=2))


if __name__ == "__main__":
    main()
