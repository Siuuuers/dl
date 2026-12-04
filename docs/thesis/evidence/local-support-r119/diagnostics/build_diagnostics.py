#!/usr/bin/env python3
"""Describe sealed R119 arrays and draw original-pixel review panels.

This script does not extract features, run optical flow, score detections, or
replay a policy. It reads the saved decisions and R116 evaluation. Reference
overlaps added here are post-hoc geometric descriptions, not identity evidence.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import html
import json
import math
import platform
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, __version__ as PIL_VERSION


SCHEMA = "r119-retained-array-diagnostics-v1"
CONDITIONS = ("baseline_025", "positive_area_010", "local_gate")
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
BOLD = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
COLORS = {
    "background": "#101a29", "text": "#ecf1f8", "muted": "#bac7d9",
    "reference": "#7ca8ff", "target": "#e976ff", "candidate": "#ff665f",
    "owner": "#ffdf59", "zero": "#42f5dd", "affine": "#ffab47",
    "ambiguous": "#ef73ed", "rejected": "#d0d7e2",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(clean(value), indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def intersection(a, b):
    return max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(
        0., min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b):
    v = intersection(a, b)
    union = max(0., a[2] - a[0]) * max(0., a[3] - a[1]) + max(
        0., b[2] - b[0]) * max(0., b[3] - b[1]) - v
    return v / union if union > 0 else 0.


def short_image(name):
    return str(int(name.rsplit("_", 1)[1]))


def font(size=18, bold=False):
    return ImageFont.truetype(str(BOLD if bold else FONT), size)


def text(draw, xy, value, size=18, color=None, bold=False):
    draw.text(xy, str(value), font=font(size, bold), fill=color or COLORS["text"])


def crop_for(box, image_size, width=360, height=220):
    iw, ih = image_size
    x = max(0, min(iw - width, math.floor((box[0] + box[2] - width) / 2)))
    y = max(0, min(ih - height, math.floor((box[1] + box[3] - height) / 2)))
    return (x, y, min(iw, x + width), min(ih, y + height))


def union_box(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


class Diagnostics:
    def __init__(self, repo, images):
        self.repo, self.images_root = Path(repo), Path(images)
        self.root = self.repo / "docs/thesis/evidence/local-support-r119"
        self.out = self.root / "diagnostics"
        if (self.out / "receipt.json").exists():
            raise RuntimeError("Completed diagnostics exist; refusing overwrite")
        self.out.mkdir(exist_ok=True)
        (self.out / "figures").mkdir(exist_ok=True)
        self.original_receipt_hash = sha256(self.root / "receipt.json")
        self.receipt = load_json(self.root / "receipt.json")
        self.verify_original_receipt()
        self.inputs = load_json(self.root / "inputs/candidates.json.gz")
        self.records = load_json(self.root / "support-records.json.gz")
        self.record_map = {(r["image"], r["anchor_id"]): r for r in self.records["records"]}
        with np.load(self.root / "support-arrays.npz", allow_pickle=False) as f:
            self.arrays = {k: f[k] for k in f.files}
        self.outcomes = load_json(self.root / "outcomes.json.gz")
        self.summary = load_json(self.root / "summary.json")
        self.scoring = load_json(self.root / "reference-scoring.json")
        self.miss_path = self.repo / "docs/thesis/evidence/temporal-support-r118/cutoff/miss-cases.json"
        self.misses = load_json(self.miss_path)
        self.label_root = self.repo / "data/reviews/fronts-2026-12-03-r116"
        assert sha256(self.label_root / "manifest.json") == self.scoring["reference_sha256"]
        self.images, self.references, self.input_hashes = {}, {}, {}
        for name, inp in self.inputs["images"].items():
            image_path = self.images_root / (name + ".png")
            assert sha256(image_path) == inp["image_sha256"], name
            self.input_hashes[str(image_path)] = sha256(image_path)
            self.images[name] = Image.open(image_path).convert("RGB")
            assert self.images[name].size == (inp["width"], inp["height"])
            lr = self.scoring["label_receipts"][name]
            label_path = self.label_root / lr["path"]
            assert sha256(label_path) == lr["sha256"], name
            self.input_hashes[str(label_path)] = sha256(label_path)
            refs = []
            for index, line in enumerate(label_path.read_text().splitlines()):
                a = list(map(float, line.split()))
                assert len(a) == 11
                w, h = self.images[name].size
                cx, cy, bw, bh = a[1] * w, a[2] * h, a[3] * w, a[4] * h
                refs.append({"reference_id": f"{name}/R{index + 1:03d}",
                             "class_id": int(a[0]),
                             "bbox_xyxy": [cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2],
                             "keypoints": [[a[j]*w, a[j+1]*h, int(a[j+2])]
                                           for j in (5, 8)]})
            assert len(refs) == lr["rows"]
            self.references[name] = refs
        self.input_hashes[str(self.label_root / "manifest.json")] = self.scoring["reference_sha256"]
        self.input_hashes[str(self.miss_path)] = sha256(self.miss_path)
        self.input_hashes[str(FONT)] = sha256(FONT)
        self.input_hashes[str(BOLD)] = sha256(BOLD)
        self.figures = []

    def verify_original_receipt(self):
        assert sha256(self.root / "receipt.json") == self.original_receipt_hash
        for rel, receipt in self.receipt["files"].items():
            p = self.root / rel
            assert p.stat().st_size == receipt["bytes"] and sha256(p) == receipt["sha256"], rel

    def status(self, condition, image, anchor):
        outcome = self.outcomes[condition]
        native = outcome["native_anchor_ids"][image]
        final = outcome["final_anchor_ids"][image]
        matches = [x["reference_id"] for x in outcome["evaluation"]["cases"]
                   if x["image"] == image and x["detected"] and x["anchor"] == anchor]
        extras = [x for x in outcome["evaluation"]["unmatched"]
                  if x["image"] == image and x["anchor"] == anchor]
        suppressions = [x for x in outcome["suppression"][image] if x["anchor_id"] == anchor]
        dup = [x for x in outcome["evaluation"]["duplicate_owners"]
               if x["image"] == image and x["anchor"] == anchor]
        return {"in_native_input": anchor in native,
                "native_input_index": native.index(anchor) if anchor in native else None,
                "retained_after_nms": anchor in final,
                "final_index": final.index(anchor) if anchor in final else None,
                "suppression": suppressions,
                "matched_reference_ids": matches,
                "extra_category": extras[0]["category"] if extras else None,
                "duplicate_reference_owners": dup[0]["matched_reference_owners"] if dup else []}

    def point_records(self, record):
        start, count = record["point_offset"], record["point_count"]
        points = []
        for local in range(count):
            global_index = start + local
            row = {"candidate_point_index": local, "global_array_index": global_index}
            for key in ("source_xy", "selected_hypothesis", "selected_previous_xy",
                        "hypothesis_distance_px", "ambiguous_point"):
                row[key] = self.arrays[key][global_index]
            for hypothesis in ("zero", "affine"):
                row[hypothesis] = {k[len(hypothesis)+1:]: v[global_index]
                                   for k, v in self.arrays.items() if k.startswith(hypothesis + "_")}
            points.append(row)
        return clean(points)

    def candidate_trace(self, image, anchor):
        record = self.record_map.get((image, anchor))
        if record is None:
            return {"image": image, "anchor_id": anchor, "in_staged_010_pool": False,
                    "support_assessed": False,
                    "reason": "No record in the fixed >0.10 current candidate pool"}
        trace = dict(record)
        trace["in_staged_010_pool"] = True
        trace["support_assessed"] = record["previous_image"] is not None and record["point_count"] > 0
        trace["condition_decisions"] = {c: self.status(c, image, anchor) for c in CONDITIONS}
        trace["points"] = self.point_records(record)
        trace["previous_owner_candidates"] = [dict(x, baseline_evaluation=self.status(
            "baseline_025", record["previous_image"], x["previous_anchor_id"]))
            for x in record["previous_owner_candidates"]]
        trace["current_reference_overlaps"] = sorted(
            [{"reference_id": r["reference_id"], "iou": iou(record["bbox_xyxy"], r["bbox_xyxy"])}
             for r in self.references[image] if intersection(record["bbox_xyxy"], r["bbox_xyxy"]) > 0],
            key=lambda x: -x["iou"])
        return trace

    def make_report(self):
        added = self.scoring["changes_from_baseline"]["added_extra_anchors"]
        extras = [self.candidate_trace(im, anchor) for im, anchor in added]
        for e in extras:
            assert e["condition_decisions"]["local_gate"]["extra_category"] in ("duplicate", "other")
            assert e["condition_decisions"]["local_gate"]["retained_after_nms"]
        misses = []
        for m in self.misses:
            image = m["reference_id"].split("/")[0]
            anchor = m["best_eligible_anchor"]
            tr = self.candidate_trace(image, anchor) if anchor is not None else None
            if anchor is None:
                barrier = "No eligible useful current candidate in the audited dense outputs"
            elif not tr["in_staged_010_pool"]:
                barrier = "Useful candidate is below the fixed >0.10 input cutoff; support was not assessed"
            elif tr["high_native"]:
                barrier = "High native candidate is preserved before NMS; a higher score suppresses it"
            elif tr["previous_image"] is None:
                barrier = "Previous numeric frame unavailable; retain the separate feature-status constraint"
            elif tr["selected_points"] == 0:
                barrier = "No individually accepted unambiguous point; no qualifying previous owner"
            else:
                barrier = "Some points accepted, but no previous owner passes the two-point separation rule"
            refs = {c: next(x for x in self.outcomes[c]["evaluation"]["cases"]
                            if x["reference_id"] == m["reference_id"]) for c in CONDITIONS}
            misses.append({"reference_id": m["reference_id"], "known_corners": m["known_corners"],
                           "reference": m["reference"],
                           "best_useful_candidate_definition": "R118 fixed best_eligible_anchor; not reselected using R119 outcomes",
                           "best_eligible_anchor": anchor, "best_eligible_score": m["best_eligible_score"],
                           "best_eligible_iou": m["best_eligible_iou"],
                           "eligible_dense_count": m["eligible_dense_count"],
                           "highest_iou_anchor": m["highest_iou_anchor"], "highest_iou": m["highest_iou"],
                           "barrier": barrier, "candidate_trace": tr,
                           "saved_reference_outcomes": refs, "saved_r118_conditions": m["conditions"]})
        competitors = []
        for refid, anchors in (("new_000008/R001", [14759, 239, 238]),
                               ("new_000058/R020", [9527, 9687])):
            m = next(x for x in self.misses if x["reference_id"] == refid)
            traces = [self.candidate_trace(refid.split("/")[0], a) for a in anchors]
            for tr in traces:
                tr["iou_with_named_reference"] = iou(tr["bbox_xyxy"], m["reference"]["bbox_xyxy"])
            pairwise = [{"a": a["anchor_id"], "b": b["anchor_id"],
                         "iou": iou(a["bbox_xyxy"], b["bbox_xyxy"])}
                        for i, a in enumerate(traces) for b in traces[i+1:]]
            shared = []
            for i, a in enumerate(traces):
                for b in traces[i+1:]:
                    for pa in a["points"]:
                        if pa["selected_hypothesis"] == 0:
                            continue
                        for pb in b["points"]:
                            if (pb["selected_hypothesis"] != 0
                                    and pa["source_xy"] == pb["source_xy"]
                                    and pa["selected_previous_xy"] == pb["selected_previous_xy"]):
                                shared.append({"a": a["anchor_id"], "b": b["anchor_id"],
                                               "a_point_index": pa["candidate_point_index"],
                                               "b_point_index": pb["candidate_point_index"],
                                               "source_xy": pa["source_xy"],
                                               "selected_previous_xy": pa["selected_previous_xy"]})
            competitors.append({"reference_id": refid, "reference": m["reference"],
                                "known_corners": m["known_corners"], "candidates": traces,
                                "pairwise_candidate_iou": pairwise,
                                "exact_shared_accepted_correspondences": shared,
                                "identity_interpretation": "Shared image texture is not an independently verified physical owner"})
        owners = collections.defaultdict(list)
        for e in extras:
            for a in e["qualifying_previous_anchors"]:
                owners[(e["image"], e["previous_image"], a)].append(e["anchor_id"])
        many = [{"current_image": key[0], "previous_image": key[1], "previous_anchor_id": key[2],
                 "current_anchor_ids": vals} for key, vals in owners.items() if len(vals) > 1]
        weak = [r for r in self.records["records"] if not r["high_native"] and r["admitted_by_local_gate"]]
        weak_suppressed = []
        for r in weak:
            decision = self.status("local_gate", r["image"], r["anchor_id"])
            for sup in decision["suppression"]:
                suppressor = self.record_map[(r["image"], sup["suppressor_anchor_id"])]
                weak_suppressed.append({"image": r["image"], **sup,
                                        "suppressor_high_native": suppressor["high_native"]})
        return {"schema": SCHEMA, "post_hoc_diagnostics": True,
                "decision": "Reject the frozen local support gate on this development cohort; do not tune or adopt it",
                "new_optical_flow_calls": 0, "new_feature_extractions": 0, "new_model_calls": 0,
                "original_receipt_sha256": self.original_receipt_hash,
                "summary_from_sealed_run": self.summary,
                "added_final_weak_outputs": extras,
                "baseline_miss_useful_proposals": misses,
                "named_competitor_groups": competitors,
                "many_current_outputs_to_one_previous_owner": many,
                "weak_admission_accounting": {"admitted": len(weak),
                    "suppressed": len(weak_suppressed), "retained": len(extras),
                    "suppressed_by_high": sum(x["suppressor_high_native"] for x in weak_suppressed),
                    "suppressed_by_weak": sum(not x["suppressor_high_native"] for x in weak_suppressed),
                    "suppression_records": weak_suppressed},
                "limits": [
                    "All evaluator categories are the saved R116 categories; an other unmatched extra is not a verified physical absence.",
                    "Reference box overlaps in this report are post-hoc geometry only, not re-scoring or identity evidence.",
                    "Texture points are not pose corners; no predicted geometry, keypoint, score, or policy decision is changed.",
                    "Per-current-candidate unique ownership does not impose cross-candidate exclusivity.",
                    "Accepted patch correspondences can come from repeated texture or different visible surfaces.",
                    "Guarded interiors and failed flow are reasons to abstain, not evidence that a cassette is absent.",
                    "The original receipt-bound package is verified before and after diagnostic generation."]}

    def annotated_crop(self, image, crop, trace=None, previous=False, target=None,
                       candidates=None, draw_points=True):
        scale = 2
        view = self.images[image].crop(crop).resize((720, 440), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(view)

        def xy(p):
            return ((p[0] - crop[0]) * scale, (p[1] - crop[1]) * scale)

        def box(b, color, width=2):
            # Pillow clips annotations at the crop boundary; original pixels are untouched in clean panels.
            draw.rectangle((*xy(b[:2]), *xy(b[2:])), outline=color, width=width)

        for ref in self.references[image]:
            b = ref["bbox_xyxy"]
            if intersection(b, crop) <= 0:
                continue
            box(b, COLORS["reference"], 1)
            lx, ly = xy(b[:2])
            label = ref["reference_id"].split("/")[-1]
            lx, ly = max(1, min(675, lx)), max(1, min(419, ly - 16))
            draw.text((lx, ly), label, font=font(13), fill=COLORS["reference"],
                      stroke_width=2, stroke_fill="#071020")
        if target is not None:
            box(target, COLORS["target"], 3)
        if candidates:
            for b, color in candidates:
                box(b, color, 3)
        if trace is None:
            return view, {"crop_xyxy": list(crop), "scale": 2}
        owned = set()
        if previous:
            for owner in trace["previous_owner_candidates"]:
                if owner["qualified"]:
                    box(owner["previous_bbox_xyxy"], COLORS["owner"], 3)
        else:
            box(trace["bbox_xyxy"], COLORS["candidate"], 3)
        for owner in trace["previous_owner_candidates"]:
            if owner["qualified"]:
                owned.update(owner["contained_point_indices"])
        drawn, outside = [], []
        if draw_points:
            for p in trace["points"]:
                idx, selected = p["candidate_point_index"], p["selected_hypothesis"]
                if previous and not selected:
                    continue
                coordinate = p["selected_previous_xy"] if previous else p["source_xy"]
                if any(v is None for v in coordinate):
                    continue
                px, py = xy(coordinate)
                if not (0 <= px < 720 and 0 <= py < 440):
                    outside.append(idx)
                    continue
                if selected:
                    color = COLORS["zero"] if selected == 1 else COLORS["affine"]
                    if idx in owned:
                        draw.ellipse((px-8, py-8, px+8, py+8), outline=COLORS["owner"], width=2)
                    draw.ellipse((px-4, py-4, px+4, py+4), fill=color, outline="#071020", width=1)
                    draw.text((px+5, py+2), str(idx), font=font(14, True), fill=color,
                              stroke_width=2, stroke_fill="#071020")
                elif p["ambiguous_point"]:
                    color = COLORS["ambiguous"]
                    draw.line((px-5, py-5, px+5, py+5), fill=color, width=2)
                    draw.line((px-5, py+5, px+5, py-5), fill=color, width=2)
                else:
                    draw.ellipse((px-1, py-1, px+1, py+1), fill=COLORS["rejected"])
                drawn.append(idx)
        return view, {"crop_xyxy": list(crop), "scale": 2, "drawn_point_indices": drawn,
                      "points_outside_display_crop": outside,
                      "intersecting_reference_ids": [r["reference_id"] for r in self.references[image]
                                                     if intersection(r["bbox_xyxy"], crop) > 0]}

    def stage_text(self, trace):
        local = trace["condition_decisions"]["local_gate"]
        if local["retained_after_nms"]:
            nms = "retained"
        elif local["suppression"]:
            nms = "suppressed by A" + str(local["suppression"][0]["suppressor_anchor_id"])
        else:
            nms = "not entered"
        return [
            f"Current features: {trace['point_count']} ({trace['feature_status']}); passing points: zero {trace['zero_pass_points']}, affine {trace['affine_pass_points']}",
            f"Ambiguous points excluded: {trace['ambiguous_points']}; selected: {trace['selected_points']}; qualifying previous owners: {len(trace['qualifying_previous_anchors'])}",
            f"Owner gate: {trace['support_status']}; admitted: {str(trace['admitted_by_local_gate']).lower()}; local-gate NMS: {nms}",
        ]

    def support_panel(self, trace, relative, title, subtitle, target=None):
        image, previous = trace["image"], trace["previous_image"]
        current_crop = crop_for(trace["bbox_xyxy"], self.images[image].size)
        owners = [x["previous_bbox_xyxy"] for x in trace["previous_owner_candidates"] if x["qualified"]]
        points = [p["selected_previous_xy"] for p in trace["points"] if p["selected_hypothesis"]]
        focus = owners[:]
        if points:
            focus += [[p[0], p[1], p[0], p[1]] for p in points]
        prev_box = union_box(focus) if focus else trace["bbox_xyxy"]
        prev_crop = crop_for(prev_box, self.images[previous].size) if previous else None
        canvas = Image.new("RGB", (1484, 1240), COLORS["background"])
        d = ImageDraw.Draw(canvas)
        text(d, (18, 14), title, 25, bold=True)
        text(d, (18, 52), subtitle, 18, color=COLORS["muted"])
        text(d, (18, 83), f"Current image {short_image(image)} | red: current proposal | blue: R116 references", 18)
        text(d, (758, 83), f"Previous image {short_image(previous)} | yellow: qualifying saved >0.25 owner" if previous else "Previous frame unavailable", 17)
        current, cm = self.annotated_crop(image, current_crop, trace, target=target)
        canvas.paste(current, (18, 114))
        if previous:
            prior, pm = self.annotated_crop(previous, prev_crop, trace, previous=True)
            canvas.paste(prior, (758, 114))
        else:
            pm = {"unavailable": True}
        text(d, (18, 562), "Original current pixels, same crop, 2x nearest-neighbor display", 18, color=COLORS["muted"])
        text(d, (758, 562), "Original previous pixels, same crop, 2x nearest-neighbor display", 18, color=COLORS["muted"])
        canvas.paste(self.images[image].crop(current_crop).resize((720, 440), Image.Resampling.NEAREST), (18, 593))
        if previous:
            canvas.paste(self.images[previous].crop(prev_crop).resize((720, 440), Image.Resampling.NEAREST), (758, 593))
        y = 1045
        for line in self.stage_text(trace):
            text(d, (18, y), line, 18)
            y += 27
        text(d, (18, y+2), "Texture points: teal = zero, orange = affine; pink X = ambiguous; gray = rejected; yellow rings = owner-contained.", 18)
        text(d, (18, y+29), "Point numbers are candidate-local indices. A correspondence or owner is algorithmic evidence, not verified physical identity.", 18)
        owner_text = []
        for owner in trace["previous_owner_candidates"]:
            if owner["qualified"]:
                status = owner["baseline_evaluation"]
                category = "matched " + ", ".join(s.split("/")[-1] for s in status["matched_reference_ids"]) if status["matched_reference_ids"] else status["extra_category"] + " unmatched extra"
                owner_text.append(f"A{owner['previous_anchor_id']}: {category}")
        text(d, (18, y+56), "Previous-owner baseline evaluation: " + ("; ".join(owner_text) or "none qualifies"), 18, color=COLORS["muted"])
        path = self.out / relative
        canvas.save(path)
        info = {"path": relative, "title": title, "current_image": image,
                "previous_image": previous, "anchor_id": trace["anchor_id"],
                "current_display": cm, "previous_display": pm}
        self.figures.append(info)
        return relative

    def competitor_panel(self, group, relative):
        refid, ref = group["reference_id"], group["reference"]
        image = refid.split("/")[0]
        traces = group["candidates"]
        crop = crop_for(union_box([ref["bbox_xyxy"]] + [t["bbox_xyxy"] for t in traces]), self.images[image].size)
        canvas = Image.new("RGB", (1484, 1210), COLORS["background"])
        d = ImageDraw.Draw(canvas)
        text(d, (18, 14), f"Image {short_image(image)} / {refid.split('/')[-1]}: current-frame competition", 26, bold=True)
        text(d, (18, 53), "Saved candidates and saved decisions only. Magenta = named R116 reference; red = candidate; blue = other references.", 18)
        clean_view = self.images[image].crop(crop).resize((720, 440), Image.Resampling.NEAREST)
        canvas.paste(clean_view, (18, 112))
        text(d, (18, 82), "Original pixels | 2x nearest-neighbor display", 18)
        positions = [(758, 112), (18, 610), (758, 610)]
        for tr, (x, y) in zip(traces, positions):
            view, _ = self.annotated_crop(image, crop, target=ref["bbox_xyxy"],
                                         candidates=[(tr["bbox_xyxy"], COLORS["candidate"])])
            canvas.paste(view, (x, y))
            text(d, (x, y-31), f"A{tr['anchor_id']} | score {tr['confidence']:.6f} | target IoU {tr['iou_with_named_reference']:.6f}", 18, bold=True)
        y = 1062
        for tr in traces:
            dec = tr["condition_decisions"]
            def brief(c):
                q = dec[c]
                if q["retained_after_nms"]:
                    return "retained"
                if q["suppression"]:
                    return "suppressed by A" + str(q["suppression"][0]["suppressor_anchor_id"])
                return "not admitted"
            text(d, (18, y), f"A{tr['anchor_id']}: baseline {brief('baseline_025')}; broad >0.10 {brief('positive_area_010')}; local gate {brief('local_gate')}", 18)
            y += 28
        text(d, (18, y+3), "Target IoU alone is not identity. The unchanged higher-score suppression rule can reject useful current geometry.", 18, color=COLORS["muted"])
        canvas.save(self.out / relative)
        self.figures.append({"path": relative, "title": refid + " competitor overview",
                             "current_image": image, "crop_xyxy": list(crop), "scale": 2})

    def write_readme(self, report):
        lines = ["# R119 retained-array diagnostics", "",
                 "**Decision: reject the frozen local support gate on this development cohort.** It recovered no baseline-missed fronts and added eight final outputs, all extras under the unchanged R116 evaluator. This diagnostic package does not tune or rerun the method.", "",
                 "| Saved condition | Missed fronts | Duplicate extras | Other extras | Final outputs |",
                 "|---|---:|---:|---:|---:|"]
        for condition in CONDITIONS:
            d = self.summary["conditions"][condition]["detection"]
            lines.append(f"| {condition} | {d['fn']} | {d['duplicate_fp']} | {d['other_fp']} | {d['prediction_count']} |")
        lines += ["", "46 weak proposals passed the owner gate; unchanged NMS suppressed 38 (35 by native-high proposals and 3 by other weak proposals). Eight survived. Baseline high outputs, matched anchors, and existing extra categories remain unchanged.", "",
                  "## Eight added final weak outputs", "",
                  "Counts in the point column are current features / zero-pass / affine-pass / ambiguous / selected. A point accepted by both hypotheses can occur in both pass counts; selected counts exclude ambiguity. The previous owner is a saved baseline final prediction, without recursive history.", "",
                  "| Current output | Saved R116 category | Score | Points | Qualifying previous owner | Previous owner's baseline evaluation | Figure |",
                  "|---|---|---:|---|---|---|---|"]
        for e in report["added_final_weak_outputs"]:
            owner = next(x for x in e["previous_owner_candidates"] if x["qualified"])
            dec = owner["baseline_evaluation"]
            prior_eval = ", ".join(dec["matched_reference_ids"]) or (dec["extra_category"] + " unmatched extra")
            points = "/".join(str(e[k]) for k in ("point_count", "zero_pass_points", "affine_pass_points", "ambiguous_points", "selected_points"))
            lines.append(f"| {short_image(e['image'])}/A{e['anchor_id']} | {e['condition_decisions']['local_gate']['extra_category']} extra | {e['confidence']:.6f} | {points} | {short_image(e['previous_image'])}/A{owner['previous_anchor_id']} | {prior_eval} | [pixels]({e['figure']}) |")
        lines += ["", "Two pairs of added outputs share a previous owner: 89/A9528 and 89/A9848 both use 88/A17003; 90/A9688 and 90/A10168 both use 89/A10007. The unique-owner rule applies separately to each current proposal and does not impose exclusivity across proposals. This is descriptive evidence, not an invitation to tune an additional gate on these outcomes.", "",
                  "88/A9208 is a new duplicate whose qualifying owner, 87/A17005, was itself an 'other' unmatched extra under baseline evaluation. The other five distinct previous owners are baseline matches. A matched previous box also does not certify a correct current box or a physical identity.", "",
                  "## All ten baseline misses", "",
                  "The useful proposal is the already saved R118 `best_eligible_anchor`, so this report does not choose a new proposal after seeing R119 support. The report retains the reference, exact score, geometry, feature status, both hypothesis arrays, owner details, and all three saved condition decisions. A below-cutoff proposal was not assessed by the support experiment.", "",
                  "| Missed reference | Useful anchor | Score | Current feature status / count | Zero / affine / ambiguous / selected | Local-gate barrier |",
                  "|---|---|---:|---|---|---|"]
        for m in report["baseline_miss_useful_proposals"]:
            t = m["candidate_trace"]
            anchor = "none eligible" if m["best_eligible_anchor"] is None else f"A{m['best_eligible_anchor']}"
            score = "—" if m["best_eligible_score"] is None else f"{m['best_eligible_score']:.6f}"
            if t and t["in_staged_010_pool"]:
                status = f"{t['feature_status']} / {t['point_count']}"
                pts = "/".join(str(t[k]) for k in ("zero_pass_points", "affine_pass_points", "ambiguous_points", "selected_points"))
            else:
                status, pts = "not assessed", "—"
            lines.append(f"| {m['reference_id']} | {anchor} | {score} | {status} | {pts} | {m['barrier']} |")
        lines += ["", "For 86/R057, both constraints remain visible: the previous numeric frame is unavailable and the current guarded interior contains no admissible feature center. Neither is proof of physical absence.", "",
                  "## Named current-frame competitors", ""]
        for group in report["named_competitor_groups"]:
            lines += [f"### {group['reference_id']}", "", f"[Competition overview]({group['figure']})", "",
                      "| Anchor | Current score | Target IoU | Features / selected | Local gate | Broad >0.10 | Support detail |",
                      "|---|---:|---:|---|---|---|---|"]
            for t in group["candidates"]:
                def desc(cond):
                    st = t["condition_decisions"][cond]
                    return "retained" if st["retained_after_nms"] else ("suppressed by A" + str(st["suppression"][0]["suppressor_anchor_id"]) if st["suppression"] else "not admitted")
                lines.append(f"| A{t['anchor_id']} | {t['confidence']:.6f} | {t['iou_with_named_reference']:.6f} | {t['point_count']} / {t['selected_points']} | {desc('local_gate')} | {desc('positive_area_010')} | [pixels]({t['figure']}) |")
            lines += [""]
        lines += ["Image 8's A14759 and A239 retain exactly the same two accepted zero-initialization correspondences. A238 retains one of them. None has a qualifying previous owner. These shared texture correspondences do not distinguish the geometrically useful current box from the higher-score competitor. A239 is already above 0.25 and survives admission by design, then is suppressed by A14759. Lowering the cutoff also admits A238, which the same competitor suppresses.", "",
                  "For Image 58/R020, neither A9687 nor A9527 has any accepted point. The local gate admits neither. The broader >0.10 replay admits both, and A9527 suppresses the useful A9687. It would be incorrect to attribute A9687's R119 local-gate rejection to NMS: it never reaches that NMS input.", "",
                  "## Reading the figures", "",
                  "Each support panel has current and previous annotated crops plus identical clean original-pixel crops. All image display uses an explicit 2× nearest-neighbor scale; no interpolation, denoising, synthesis, or photometric change is applied. Red outlines mark current proposals, yellow outlines qualifying previous prediction owners, blue outlines intersecting R116 references, and magenta outlines a named reference in the competitor cases. Teal/orange points use zero/affine initialization. Magenta crosses are ambiguous source points, small gray marks are rejected source points, and yellow point rings identify accepted correspondences contained in the qualifying previous owner. Numbers are candidate-local texture-point indices, not pose corners. Crop bounds and any omitted point indices are retained in the figure manifest.", "",
                  "Saved 'duplicate' and 'other' categories come from the unchanged evaluator. 'Other' does not by itself establish that the original pixels contain no physical cassette. Boxes and point correspondences do not independently verify physical identity, a rigid motion regime, or a common surface.", "",
                  "## Reproducibility", "",
                  "`case-report.json` contains all named candidate records, all their retained point arrays including failed hypotheses, prior-owner details, saved suppression records, post-hoc target overlaps, and saved evaluator categories. JSON uses null for nonfinite array values; the original NPZ retains the original NaNs. `review.html` is a self-contained local index of the PNG files. `receipt.json` binds this script, consumed files, image/label hashes, rendering dependencies, and new output hashes. The original R119 receipt and every file it covers are verified unchanged before and after drawing. No features, optical flow, models, evaluations, or policy conditions are executed here.", ""]
        (self.out / "README.md").write_text("\n".join(lines))

    def write_html(self):
        sections = []
        for f in self.figures:
            sections.append(f'<section><h2>{html.escape(f["title"])}</h2><a href="{f["path"]}"><img loading="lazy" src="{f["path"]}" alt="{html.escape(f["title"])}"></a></section>')
        body = '<!doctype html><meta charset="utf-8"><title>R119 retained-array review</title><style>body{background:#101a29;color:#ecf1f8;font:18px system-ui;margin:2rem auto;max-width:1500px;padding:0 1rem}a{color:#8ab7ff}img{width:100%;height:auto}section{margin:3rem 0}p{line-height:1.6}</style><h1>R119 retained-array review</h1><p>Rejected gate: zero recovered fronts and eight added extras. These original-pixel diagnostic figures use saved arrays only. Point matches and prior-owner mappings are algorithmic evidence, not verified physical identity. Click any figure for its full-resolution PNG.</p><p><a href="README.md">Case notes</a> · <a href="case-report.json">Machine-readable report</a> · <a href="receipt.json">Hashes and source</a></p>'
        (self.out / "review.html").write_text(body + "\n".join(sections))

    def run(self):
        report = self.make_report()
        for e in report["added_final_weak_outputs"]:
            im, anchor = short_image(e["image"]), e["anchor_id"]
            category = e["condition_decisions"]["local_gate"]["extra_category"]
            e["figure"] = self.support_panel(e, f"figures/extra-{im}-A{anchor}.png",
                f"ADDED {category.upper()} EXTRA — image {im} / A{anchor}",
                f"Current score {e['confidence']:.6f}; saved R116 evaluation; no baseline-missed front recovered")
        for g in report["named_competitor_groups"]:
            im, refid = short_image(g["reference_id"].split("/")[0]), g["reference_id"].split("/")[-1]
            for t in g["candidates"]:
                t["figure"] = self.support_panel(t, f"figures/competitor-{im}-{refid}-A{t['anchor_id']}.png",
                    f"COMPETITOR — image {im} / {refid} / A{t['anchor_id']}",
                    f"Score {t['confidence']:.6f}; target IoU {t['iou_with_named_reference']:.6f}; magenta: named R116 reference",
                    target=g["reference"]["bbox_xyxy"])
            g["figure"] = f"figures/competition-{im}-{refid}.png"
            self.competitor_panel(g, g["figure"])
        report["figures"] = self.figures
        write_json(self.out / "case-report.json", report)
        self.write_readme(report)
        self.write_html()
        self.verify_original_receipt()
        source = Path(__file__).resolve()
        generated = {str(p.relative_to(self.out)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                     for p in sorted(self.out.rglob("*")) if p.is_file() and p.name != "receipt.json"}
        write_json(self.out / "receipt.json", {"schema": SCHEMA + "-receipt",
            "source": str(source), "source_sha256": sha256(source),
            "original_receipt_sha256": self.original_receipt_hash,
            "original_receipt_bound_files_verified_before_and_after": True,
            "original_receipt_bound_file_hashes": self.receipt["files"],
            "additional_consumed_inputs": self.input_hashes,
            "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pillow": PIL_VERSION},
            "new_optical_flow_calls": 0, "new_feature_extractions": 0, "new_model_calls": 0,
            "new_evaluations": 0, "new_policy_replays": 0, "files": generated})
        print(json.dumps({"figures": len(self.figures), "added_outputs": len(report["added_final_weak_outputs"]),
                          "baseline_misses": len(report["baseline_miss_useful_proposals"]),
                          "named_competitor_groups": len(report["named_competitor_groups"]),
                          "original_package_unchanged": True, "output": str(self.out)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="/workspace/scratch/2f546f6364db/dl")
    parser.add_argument("--images", default="/workspace/scratch/2f546f6364db/recovered-r113/images/val")
    args = parser.parse_args()
    Diagnostics(args.repo, args.images).run()
