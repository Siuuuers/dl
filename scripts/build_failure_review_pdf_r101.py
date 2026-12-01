#!/usr/bin/env python3
"""Build a complete, image-led review of fixed cassette outputs and revised labels.

The input is an explicit normalized JSON or JSON.gz evidence file. This script
runs no model, changes no label, and assigns no new physical ownership. It draws
original source pixels with vector overlays and verifies coverage of every
missed reference and unmatched final prediction in the supplied three models.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

PAGE_W, PAGE_H = A4
MARGIN = 36.0
CONTENT_W = PAGE_W - 2 * MARGIN
INDEX_ROWS = 31
FONT = "ReviewSans"
BOLD = "ReviewSansBold"
ORANGE = colors.HexColor("#EA7400")
PURPLE = colors.HexColor("#8F37AC")
CYAN = colors.HexColor("#007FAD")
RED = colors.HexColor("#C52E28")
GREY = colors.HexColor("#737373")
LIGHT = colors.HexColor("#C7C7C7")
INK = colors.HexColor("#171717")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def box_iou(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + bb - inter) if aa + bb > inter else 0.0


def intersects(a, b):
    return min(a[2], b[2]) >= max(a[0], b[0]) and min(a[3], b[3]) >= max(a[1], b[1])


def short_rid(value):
    return str(value).split("/")[-1]


def fmt_box(box):
    return "(" + ", ".join(f"{0.0 if abs(x) < .05 else x:.1f}" for x in box) + ")"


def fmt_corner(keypoints, slot):
    if slot >= len(keypoints) or keypoints[slot][2] <= 0:
        return "unavailable"
    return f"({keypoints[slot][0]:.1f}, {keypoints[slot][1]:.1f})"


def fmt_score(value):
    if abs(value - .25) < .0005:
        return f"{value:.6f}"
    return f"{value:.3f}" if value >= .001 else f"{value:.2g}"


def resolve_candidate(arm, candidate):
    """Return the actual final record only when the supplied evidence says returned."""
    if not candidate or candidate.get("state") != "returned":
        return candidate, False
    matches = [p for p in arm["predictions"] if p.get("anchor") == candidate.get("anchor")]
    assert len(matches) == 1, (candidate.get("anchor"), len(matches))
    result = matches[0]
    assert max(abs(a-b) for a, b in zip(result["bbox_xyxy"], candidate["bbox_xyxy"])) < 1e-3
    assert abs(result["confidence"] - candidate["confidence"]) < 1e-6
    return result, True


def normalized_input(raw):
    models = raw["models"]
    if isinstance(models, dict):
        models = [{"id": k, "label": v.get("label", k)} for k, v in models.items()]
    raw["models"] = models
    assert len(models) == 3, "The comparison layout requires exactly three named models."
    labels = {"main_qfl": "Main QFL", "fresh_reference": "Fresh reference", "fresh_candidate": "Fresh candidate"}
    for model in models:
        model.setdefault("short_label", labels.get(model["id"], model["label"]))
    for image_id, image in raw["images"].items():
        image["width"] = image.get("width", 1280)
        image["height"] = image.get("height", 720)
        refs = image["references"]
        if isinstance(refs, dict):
            refs = [{"id": k, **v} for k, v in refs.items()]
        for ref in refs:
            ref["id"] = short_rid(ref.get("id", ref.get("reference_id")))
        image["references"] = refs
        image["reference_lookup"] = {r["id"]: r for r in refs}
        assert len(image["reference_lookup"]) == len(refs)
        for model in models:
            arm = image["models"][model["id"]]
            arm["reference_cases"] = {short_rid(k): v for k, v in arm["reference_cases"].items()}
            arm["prediction_lookup"] = {p["id"]: p for p in arm["predictions"]}
            assert len(arm["prediction_lookup"]) == len(arm["predictions"])
            assert set(arm["reference_cases"]) == set(image["reference_lookup"])
            for p in arm["predictions"]:
                assert p["category"] in {"matched", "duplicate", "other"}
                assert len(p["bbox_xyxy"]) == 4
    return raw


def build_cases(data):
    cases = []
    missed_records, extra_records = set(), set()
    for image_id, image in sorted(data["images"].items()):
        for rid in image["reference_lookup"]:
            missed = []
            for model in data["models"]:
                if not image["models"][model["id"]]["reference_cases"][rid]["detected"]:
                    missed.append(model["id"])
                    missed_records.add((image_id, model["id"], rid))
            if missed:
                cases.append({"kind": "miss", "image": image_id, "reference_id": rid, "models_with_error": missed,
                              "key": f"miss_{image_id}_{rid}", "index_label": f"{image_id} / {rid}", "kind_label": "Missed reference"})
    groups = {}
    for image_id, image in sorted(data["images"].items()):
        for model in data["models"]:
            mid = model["id"]
            for pred in image["models"][mid]["predictions"]:
                if pred["category"] == "matched":
                    continue
                record = (image_id, mid, pred["id"])
                assert record not in extra_records
                extra_records.add(record)
                anchor = pred.get("anchor")
                group_id = str(anchor) if anchor is not None else f"{mid}_{pred['id']}"
                key = (image_id, group_id)
                if key not in groups:
                    groups[key] = {"kind": "extra", "image": image_id, "anchor": anchor, "group_id": group_id,
                                   "error_records": {}, "key": f"extra_{image_id}_{group_id}",
                                   "index_label": f"{image_id} / A{anchor}" if anchor is not None else f"{image_id} / {mid} {pred['id']}",
                                   "kind_label": "Unmatched final output"}
                groups[key]["error_records"][mid] = pred["id"]
    cases += [groups[k] for k in sorted(groups)]
    return cases, missed_records, extra_records


def make_display(data, case):
    image = data["images"][case["image"]]
    refs = image["references"]
    display = {}
    boxes = []
    if case["kind"] == "miss":
        focus = image["reference_lookup"][case["reference_id"]]
        boxes.append(focus["bbox_xyxy"])
        for model in data["models"]:
            mid = model["id"]
            arm = image["models"][mid]
            state = arm["reference_cases"][focus["id"]]
            if state["detected"]:
                pred = arm["prediction_lookup"][state["matched_prediction_id"]]
                item = {"record": pred, "state": "MATCHED", "returned": True, "focus": focus,
                        "iou": box_iou(pred["bbox_xyxy"], focus["bbox_xyxy"])}
            else:
                pred, returned = resolve_candidate(arm, state.get("display_candidate"))
                mechanism = {"score": "SCORE REJECTED", "top300": "OUTSIDE TOP 300", "geometry": "BOX OVERLAP TOO LOW",
                             "suppression": "SUPPRESSED", "changed_reference_untraced": "STAGE NOT RETRACED"}.get(state.get("mechanism"), state.get("mechanism", "miss").replace("_", " ").upper())
                item = {"record": pred, "state": mechanism, "returned": returned, "focus": focus,
                        "iou": box_iou(pred["bbox_xyxy"], focus["bbox_xyxy"]) if pred else None}
            display[mid] = item
            if item["record"]:
                boxes.append(item["record"]["bbox_xyxy"])
    else:
        for model in data["models"]:
            mid = model["id"]
            arm = image["models"][mid]
            pred = None
            if mid in case["error_records"]:
                pred = arm["prediction_lookup"][case["error_records"][mid]]
            elif case["anchor"] is not None:
                candidates = [p for p in arm["predictions"] if p.get("anchor") == case["anchor"]]
                assert len(candidates) <= 1
                pred = candidates[0] if candidates else None
            association = max(refs, key=lambda ref: box_iou(pred["bbox_xyxy"], ref["bbox_xyxy"])) if pred and refs else None
            overlap = box_iou(pred["bbox_xyxy"], association["bbox_xyxy"]) if association else 0.0
            focus = association if overlap > 0 else None
            display[mid] = {"record": pred, "state": ("OTHER EXTRA" if pred["category"] == "other" else pred["category"].upper()) if pred else "NOT RETURNED",
                            "returned": pred is not None, "focus": focus, "iou": overlap if pred else None}
            if pred:
                boxes.append(pred["bbox_xyxy"])
                if focus:
                    boxes.append(focus["bbox_xyxy"])
    assert boxes, case["key"]
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    # Fixed contextual floor, then common bounds across the three model panels.
    width = max(200.0, (x2 - x1) * 1.55)
    height = max(118.0, (y2 - y1) * 2.0)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    crop = [max(0, math.floor(cx - width / 2)), max(0, math.floor(cy - height / 2)),
            min(image["width"], math.ceil(cx + width / 2)), min(image["height"], math.ceil(cy + height / 2))]
    return display, crop


class ReviewPDF:
    def __init__(self, data, image_root, destination, total_pages):
        self.data = data
        self.image_root = image_root
        self.destination = destination
        self.total_pages = total_pages
        self.c = canvas.Canvas(str(destination), pagesize=A4, pageCompression=1, invariant=1)
        self.c.setTitle("Missed and unmatched embedding cassette review")
        self.c.setAuthor("Embedding cassette project")
        self.c.setSubject("Fixed model predictions and versioned visible-front annotation amendments")
        self.styles = {
            "body": ParagraphStyle("body", fontName=FONT, fontSize=10, leading=14, textColor=INK, alignment=TA_LEFT),
            "small": ParagraphStyle("small", fontName=FONT, fontSize=9.5, leading=12.6, textColor=INK),
            "note": ParagraphStyle("note", fontName=FONT, fontSize=8.5, leading=11.3, textColor=GREY),
        }
        self.page_records = []

    def text(self, x, y, text, size=10, bold=False, color=INK):
        self.c.setFillColor(color)
        self.c.setFont(BOLD if bold else FONT, size)
        self.c.drawString(x, y, str(text))

    def para(self, text, x, top, width, style="body"):
        paragraph = Paragraph(text, self.styles[style])
        _, height = paragraph.wrap(width, PAGE_H)
        paragraph.drawOn(self.c, x, top - height)
        return top - height

    def start_page(self, title, subtitle="", bookmark=None):
        number = len(self.page_records) + 1
        if bookmark:
            self.c.bookmarkPage(bookmark)
            self.c.addOutlineEntry(title, bookmark, level=0, closed=False)
        self.text(MARGIN, PAGE_H - 36, title, size=15, bold=True)
        if subtitle:
            self.text(MARGIN, PAGE_H - 54, subtitle, size=9.5, color=GREY)
        self.page_records.append({"page": number, "title": title, "cases": []})

    def end_page(self):
        number = len(self.page_records)
        self.c.setStrokeColor(LIGHT)
        self.c.setLineWidth(.5)
        self.c.line(MARGIN, 29, PAGE_W - MARGIN, 29)
        self.text(MARGIN, 16, "Original pixels | x rightwards, y downwards | No new inference", size=8.2, color=GREY)
        self.c.setFont(FONT, 8.2)
        self.c.drawRightString(PAGE_W - MARGIN, 16, f"{number} / {self.total_pages}")
        self.c.showPage()

    def locator(self, image_id, crop, x, y, width=125, height=70.3125):
        image = self.data["images"][image_id]
        scale = min(width / image["width"], height / image["height"])
        iw, ih = image["width"] * scale, image["height"] * scale
        self.c.drawImage(str(self.image_root / f"{image_id}.png"), x, y, width=iw, height=ih)
        self.c.setStrokeColor(ORANGE)
        self.c.setLineWidth(1.15)
        self.c.rect(x + crop[0] * scale, y + (image["height"] - crop[3]) * scale,
                    (crop[2] - crop[0]) * scale, (crop[3] - crop[1]) * scale, fill=0, stroke=1)

    def image_panel(self, image_id, crop, rect, refs, focus=None, pred=None, pred_color=CYAN, annotations=True):
        x, y, width, height = rect
        image = self.data["images"][image_id]
        scale = min(width / (crop[2] - crop[0]), height / (crop[3] - crop[1]))
        iw, ih = (crop[2] - crop[0]) * scale, (crop[3] - crop[1]) * scale
        ox, oy = x + (width - iw) / 2, y + (height - ih) / 2

        def point(px, py):
            return ox + (px - crop[0]) * scale, oy + (crop[3] - py) * scale

        self.c.saveState()
        clip = self.c.beginPath()
        clip.rect(ox, oy, iw, ih)
        self.c.clipPath(clip, stroke=0, fill=0)
        self.c.drawImage(str(self.image_root / f"{image_id}.png"), ox - crop[0] * scale,
                         oy - (image["height"] - crop[3]) * scale,
                         width=image["width"] * scale, height=image["height"] * scale)
        focus_label = None
        if annotations:
            for ref in refs:
                box = ref["bbox_xyxy"]
                if not intersects(box, crop):
                    continue
                is_focus = focus is not None and ref["id"] == focus["id"]
                self.c.setStrokeColor(ORANGE if is_focus else colors.HexColor("#D8A46E"))
                self.c.setLineWidth(1.5 if is_focus else .55)
                self.c.setDash()
                xx, yy = point(box[0], box[3])
                self.c.rect(xx, yy, (box[2] - box[0]) * scale, (box[3] - box[1]) * scale, stroke=1, fill=0)
                for k, kp in enumerate(ref.get("keypoints", [])):
                    if kp[2] > 0:
                        px, py = point(kp[0], kp[1])
                        self.c.setFillColor(PURPLE)
                        self.c.setStrokeColor(colors.white)
                        self.c.setLineWidth(.4)
                        self.c.circle(px, py, 2.5 if is_focus else 1.5, fill=1, stroke=1)
                if is_focus:
                    label = ref["id"]
                    lx = max(ox + 2, min(ox + iw - 31, point(box[0], box[1])[0] + 2))
                    # Keep the label outside the target so tiny physical fragments
                    # remain visible. Top-clipped targets use the space below.
                    above = point(box[0], box[1])[1] + 4
                    below = point(box[0], box[3])[1] - 12
                    ly = above if above + 9 <= oy + ih else max(oy + 4, below)
                    focus_label = (lx, ly, label)
        if pred:
            b = pred["bbox_xyxy"]
            xx, yy = point(b[0], b[3])
            self.c.setStrokeColor(pred_color)
            self.c.setLineWidth(1.35)
            self.c.setDash(3, 2)
            self.c.rect(xx, yy, max(0, b[2] - b[0]) * scale, max(0, b[3] - b[1]) * scale, stroke=1, fill=0)
            self.c.setDash()
            for kp in pred.get("keypoints", []):
                if len(kp) >= 3 and all(math.isfinite(float(v)) for v in kp):
                    px, py = point(kp[0], kp[1])
                    self.c.setStrokeColor(pred_color)
                    self.c.setFillColor(pred_color)
                    self.c.circle(px, py, 2.2, stroke=1, fill=int(kp[2] >= .5))
        if focus_label:
            lx, ly, label = focus_label
            # Paint the tag last so dashed prediction strokes cannot cross its text.
            self.c.setFillColor(colors.white)
            self.c.rect(lx - 1, ly - 2, 31, 11, fill=1, stroke=0)
            self.text(lx, ly, label, size=7.2, bold=True, color=ORANGE)
        self.c.restoreState()
        self.c.setStrokeColor(GREY)
        self.c.setLineWidth(.45)
        self.c.rect(ox, oy, iw, ih, stroke=1, fill=0)
        self.text(ox, oy - 11, f"x {crop[0]} to {crop[2]}", size=8.2, color=GREY)
        self.text(ox, oy + ih + 3, f"y {crop[1]} to {crop[3]}", size=8.2, color=GREY)

    def guide(self, counts, cases, amendments):
        self.start_page("Missed and unmatched cassette review", "Embedding cassettes | Versioned annotations and fixed predictions", "guide")
        top = PAGE_H - 88
        top = self.para("<b>Purpose.</b> Review the visible cassette boundaries, known lower corners and model outputs in the original photographs. The active reference incorporates the four marked amendments. The previous reference and all model predictions remain available for comparison.", MARGIN, top, CONTENT_W) - 16
        inventory = self.data.get("summary", {})
        top = self.para(f"<b>Reference:</b> {escape(str(self.data.get('reference_version', 'R101')))}. <b>Date:</b> {escape(str(self.data.get('date', '1 December 2026')))}. Scope: {len(self.data['images'])} photographs, {inventory.get('fronts', 658)} fronts and {inventory.get('complete_pairs', 583)} complete corner pairs. Coordinates refer to the original 1280 by 720 image. Screenshot-guided coordinates have finite transfer precision.", MARGIN, top, CONTENT_W) - 23
        self.text(MARGIN, top, "Current counts under the amended reference", 12, True)
        top -= 25
        cols = [MARGIN, MARGIN + 265, MARGIN + 342, MARGIN + 425]
        for xx, heading in zip(cols, ["Model", "Misses", "Duplicates", "Other extras"]):
            self.text(xx, top, heading, 10, True)
        self.c.setStrokeColor(LIGHT)
        self.c.line(MARGIN, top - 8, PAGE_W - MARGIN, top - 8)
        for model in self.data["models"]:
            top -= 27
            v = counts[model["id"]]
            for xx, value in zip(cols, [model["label"], v["misses"], v["duplicates"], v["other"]]):
                self.text(xx, top, value, 10)
        top -= 30
        top = self.para("The main QFL model is the previously selected historical QFL one-to-one model. The fresh reference and fresh candidate are the paired PR175 one-to-one models. They are different checkpoints. A missed reference has no matched final output. An unmatched final output is a duplicate or an other extra.", MARGIN, top, CONTENT_W) - 22
        self.text(MARGIN, top, "Reading the overlays", 12, True)
        top -= 24
        legend = [(ORANGE, "Solid orange: active reference box"), (PURPLE, "Purple dots: known reference lower corners"),
                  (CYAN, "Dashed blue: the displayed prediction or raw candidate"), (RED, "Dashed red: an unmatched final output")]
        for color, text in legend:
            self.c.setFillColor(color)
            self.c.rect(MARGIN, top - 2, 15, 7, stroke=0, fill=1)
            self.text(MARGIN + 24, top, text, 10)
            top -= 22
        top -= 3
        top = self.para("Filled prediction dots have corner score at least 0.50. Open dots have a lower score. Missing reference corners are not invented. Final output scores exceed 0.25; matching requires box IoU at least 0.50. A miss page can show a candidate <b>not returned</b> by the detector, or an unmatched returned box. The state is explicit. Only final outputs receive P identifiers.", MARGIN, top, CONTENT_W, "small") - 16
        top = self.para("R identifiers are annotation rows within one image. P identifiers are final-output rows within one image and one model. An anchor group compares a numeric model-grid index across checkpoints; it is <b>not a physical-object identity</b>. The reference with greatest positive overlap is a contextual association, not an adjudicated owner.", MARGIN, top, CONTENT_W, "small") - 16
        self.para(f"Coverage: {sum(c['kind'] == 'miss' for c in cases)} distinct missed references and {sum(c['kind'] == 'extra' for c in cases)} unmatched anchor groups, plus {len(amendments)} amendment examples. Every model-specific miss and unmatched final output is included. Use the linked index and PDF bookmarks to jump to a case. All panels within a case use the same crop.", MARGIN, top, CONTENT_W, "small")
        self.end_page()

    def index(self, entries, page_no):
        self.start_page("Case index", "Tap an entry to jump to its page", f"index_{page_no}")
        top = PAGE_H - 88
        for entry in entries:
            self.text(MARGIN, top, entry["kind"], 9.5, color=GREY)
            self.text(MARGIN + 110, top, entry["label"], 9.5)
            self.c.setFont(FONT, 9.5)
            self.c.setFillColor(INK)
            self.c.drawRightString(PAGE_W - MARGIN, top, str(entry["page"]))
            self.c.linkRect("", entry["key"], (MARGIN, top - 4, PAGE_W - MARGIN, top + 11), relative=0, thickness=0)
            top -= 23.5
        self.end_page()

    def amendment(self, amendment, number):
        image_id, rid = amendment["image"], short_rid(amendment["reference_id"])
        self.start_page(f"Amendment {number}: {image_id} / {rid}", "Before and after labels | Same main-model prediction in both panels", f"amend_{image_id}_{rid}")
        before = {"id": rid, **amendment["before"]}
        after = {"id": rid, **amendment["after"]}
        arm = self.data["images"][image_id]["models"]["main_qfl"]
        state = arm["reference_cases"][rid]
        if state["detected"]:
            pred, returned = arm["prediction_lookup"][state["matched_prediction_id"]], True
        else:
            pred, returned = resolve_candidate(arm, state.get("display_candidate"))
        boxes = [before["bbox_xyxy"], after["bbox_xyxy"]]
        if pred:
            boxes.append(pred["bbox_xyxy"])
        x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        ww, hh = max(210, (x2 - x1) * 1.5), max(130, (y2 - y1) * 2.3)
        crop = [max(0, math.floor(cx - ww / 2)), max(0, math.floor(cy - hh / 2)), min(1280, math.ceil(cx + ww / 2)), min(720, math.ceil(cy + hh / 2))]
        self.locator(image_id, crop, MARGIN, PAGE_H - 165, width=150, height=84.375)
        self.para(escape(amendment.get("note", "User-marked boundary or corner amendment.")), MARGIN + 171, PAGE_H - 85, CONTENT_W - 171, "body")
        width = (CONTENT_W - 20) / 2
        panel_top = PAGE_H - 207
        self.text(MARGIN, panel_top, "Previous reference", 12, True)
        self.text(MARGIN + width + 20, panel_top, "Amended reference", 12, True)
        previous_category = pred.get("previous_category", pred.get("category")) if pred else None
        old_color = RED if returned and previous_category in {"duplicate", "other"} else CYAN
        new_color = RED if returned and pred.get("category") in {"duplicate", "other"} else CYAN
        self.image_panel(image_id, crop, (MARGIN, panel_top - 205, width, 180), [before], before, pred, old_color)
        self.image_panel(image_id, crop, (MARGIN + width + 20, panel_top - 205, width, 180), [after], after, pred, new_color)
        top = panel_top - 231
        if pred:
            ident = pred["id"] if returned else f"raw A{pred.get('anchor')} (NOT RETURNED)"
            self.text(MARGIN, top, f"Fixed main QFL {ident}; score {fmt_score(pred['confidence'])}; box IoU {box_iou(pred['bbox_xyxy'], before['bbox_xyxy']):.3f} to {box_iou(pred['bbox_xyxy'], after['bbox_xyxy']):.3f}.", 10)
        top -= 26
        for i, (label, ref) in enumerate([("Previous coordinates", before), ("Amended coordinates", after)]):
            x = MARGIN + i * (width + 20)
            self.text(x, top, label, 11, True)
            self.text(x, top - 20, "Box " + fmt_box(ref["bbox_xyxy"]), 9.5)
            self.text(x, top - 39, "Left: " + fmt_corner(ref.get("keypoints", []), 0), 10)
            self.text(x, top - 58, "Right: " + fmt_corner(ref.get("keypoints", []), 1), 10)
        top -= 98
        self.text(MARGIN, top, "Detection outcome with the same saved outputs", 11, True)
        top -= 24
        columns = [MARGIN, MARGIN + 195, MARGIN + 350]
        for x, label in zip(columns, ["Model", "Previous labels", "Amended labels"]):
            self.text(x, top, label, 10, True)
        self.c.setStrokeColor(LIGHT)
        self.c.line(MARGIN, top - 8, PAGE_W - MARGIN, top - 8)
        for model in self.data["models"]:
            top -= 25
            self.text(columns[0], top, model["short_label"], 10)
            for x, version in zip(columns[1:], ["before_outcomes", "after_outcomes"]):
                outcome = amendment[version][model["id"]]
                label = f"Matched {outcome['matched_prediction_id']}" if outcome["detected"] else "Missed"
                self.text(x, top, label, 10)
        top -= 27
        self.para("Only marked fields are amended. Other coordinates and the number of fronts are preserved. Coordinates are rounded from the screenshot. A separate discrete sensitivity grid checks marked coordinates at their nominal values and +/-2 px; detection and matching identities remain stable over that grid. These are reference comparisons, not evidence of new model learning.", MARGIN, top, CONTENT_W, "small")
        self.page_records[-1]["amendment"] = f"{image_id}/{rid}"
        self.end_page()

    def case(self, case, top):
        c = self.c
        image_id = case["image"]
        image = self.data["images"][image_id]
        display, crop = make_display(self.data, case)
        c.bookmarkHorizontalAbsolute(case["key"], top + 5)
        c.addOutlineEntry(case["index_label"], case["key"], level=1, closed=False)
        self.text(MARGIN, top, case["index_label"], 12, True)
        self.text(MARGIN, top - 18, case["kind_label"], 9.5, color=GREY)
        self.locator(image_id, crop, MARGIN, top - 109)
        detail_x = MARGIN + 141
        if case["kind"] == "miss":
            ref = image["reference_lookup"][case["reference_id"]]
            b = ref["bbox_xyxy"]
            details = f"Reference extent: {b[2]-b[0]:.1f} by {b[3]-b[1]:.1f} px.<br/>Known corners: {sum(k[2] > 0 for k in ref.get('keypoints', []))}.<br/>Box: {escape(fmt_box(b))}."
        else:
            details = "Every red panel is an unmatched <b>final output</b>.<br/>The same anchor can be matched, unmatched or absent in another checkpoint. Compare the actual boxes, not the anchor number alone."
        self.para(details, detail_x, top - 39, CONTENT_W - 141, "small")
        gap = 13
        panel_w = (CONTENT_W - 2 * gap) / 3
        for i, model in enumerate(self.data["models"]):
            x = MARGIN + i * (panel_w + gap)
            item = display[model["id"]]
            pred = item["record"]
            label = model.get("short_label", model["label"])
            self.text(x, top - 132, label, 11, True)
            col = RED if item["returned"] and pred and pred.get("category") in {"duplicate", "other"} else CYAN
            self.image_panel(image_id, crop, (x, top - 268, panel_w, 117), image["references"], item["focus"], pred, col)
            metric_y = top - 292
            if pred:
                confidence = pred.get("confidence", pred.get("score"))
                metric = f"score {fmt_score(confidence)}  IoU {item['iou']:.3f}" if confidence is not None and item["iou"] is not None else "Coordinates shown"
                self.text(x, metric_y, metric, 9.5)
                row = pred.get("id") if item["returned"] else None
                anchor = pred.get("anchor")
                ident = f"{row} / A{anchor}" if row and anchor is not None else str(row or (f"A{anchor}" if anchor is not None else "raw candidate"))
                self.text(x, metric_y - 14, ident, 9.5, color=GREY)
            else:
                self.text(x, metric_y, "No displayed prediction", 9.0, color=GREY)
            state = item["state"]
            if not item["returned"] and pred:
                state += "<br/>NOT RETURNED"
            elif item["returned"] and case["kind"] == "miss" and state != "MATCHED":
                state += "<br/>RETURNED / UNMATCHED"
            self.para(state, x, metric_y - 23, panel_w, "small")
        self.page_records[-1]["cases"].append(case["key"])

    def case_page(self, cases, section):
        self.start_page(section, "Orange reference | Purple known corner | Blue prediction | Red unmatched final output", f"section_{len(self.page_records)+1}")
        self.case(cases[0], PAGE_H - 82)
        if len(cases) == 2:
            self.c.setStrokeColor(LIGHT)
            self.c.setLineWidth(.5)
            self.c.line(MARGIN, PAGE_H / 2 - 5, PAGE_W - MARGIN, PAGE_H / 2 - 5)
            self.case(cases[1], PAGE_H / 2 - 27)
        self.end_page()

    def feedback_page(self, path):
        self.start_page("User supplied amendment guide", "Orange traces indicate visible boundaries; purple marks indicate lower corners", "user_feedback")
        with Image.open(path) as image:
            width, height = image.size
        max_height = PAGE_H - 145
        scale = min(CONTENT_W / width, max_height / height)
        w, h = width * scale, height * scale
        self.c.drawImage(str(path), MARGIN + (CONTENT_W - w) / 2, PAGE_H - 83 - h, width=w, height=h)
        self.para("The supplied image is preserved here as the amendment guide. The four amendment pages transfer those marks to the original photograph coordinates. Unmarked example rows are unchanged.", MARGIN, 93, CONTENT_W, "small")
        self.end_page()

    def save(self):
        assert len(self.page_records) == self.total_pages
        self.c.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--feedback-image", type=Path)
    args = parser.parse_args()
    font_root = Path("/usr/share/fonts/truetype/dejavu")
    pdfmetrics.registerFont(TTFont(FONT, str(font_root / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont(BOLD, str(font_root / "DejaVuSans-Bold.ttf")))
    data = normalized_input(load_json(args.input))
    image_hashes = {}
    for iid, entry in data["images"].items():
        path = args.image_root / f"{iid}.png"
        actual = sha256(path)
        want = data["image_sha256"][iid]
        if isinstance(want, dict):
            want = want["image_sha256"]
        assert actual == want, iid
        with Image.open(path) as image:
            assert image.size == (entry["width"], entry["height"])
        image_hashes[iid] = actual
    cases, missed_records, extra_records = build_cases(data)
    amendments = data.get("amendments", [])
    amendment_ids = {(a["image"], short_rid(a["reference_id"])) for a in amendments}
    resolved_previous_misses, resolved_previous_extras = [], []
    for iid, image in data["images"].items():
        for model in data["models"]:
            mid = model["id"]
            arm = image["models"][mid]
            for rid, state in arm["reference_cases"].items():
                if state.get("previously_detected", state.get("previous_detected", True)) is False and state["detected"]:
                    assert (iid, rid) in amendment_ids
                    resolved_previous_misses.append([iid, mid, rid])
            for pred in arm["predictions"]:
                if pred.get("previous_category") in {"other", "duplicate"} and pred["category"] == "matched":
                    assert (iid, pred["matched_reference_id"]) in amendment_ids
                    resolved_previous_extras.append([iid, mid, pred["id"]])
    counts = {m["id"]: {"misses": 0, "duplicates": 0, "other": 0} for m in data["models"]}
    for image in data["images"].values():
        for model in data["models"]:
            arm = image["models"][model["id"]]
            counts[model["id"]]["misses"] += sum(not x["detected"] for x in arm["reference_cases"].values())
            counts[model["id"]]["duplicates"] += sum(p["category"] == "duplicate" for p in arm["predictions"])
            counts[model["id"]]["other"] += sum(p["category"] == "other" for p in arm["predictions"])
    index_items = len(cases) + len(amendments)
    index_pages = math.ceil(index_items / INDEX_ROWS)
    groups = []
    for kind in ("miss", "extra"):
        subset = [c for c in cases if c["kind"] == kind]
        groups += [(kind, subset[start:start+2]) for start in range(0, len(subset), 2)]
    total_pages = 1 + index_pages + len(amendments) + len(groups) + bool(args.feedback_image)
    entries = []
    for i, amendment in enumerate(amendments):
        rid = short_rid(amendment["reference_id"])
        entries.append({"kind": "Amendment", "label": f"{amendment['image']} / {rid}", "key": f"amend_{amendment['image']}_{rid}", "page": 2 + index_pages + i})
    for i, (kind, batch) in enumerate(groups):
        page = 2 + index_pages + len(amendments) + i
        for case in batch:
            case["page"] = page
            entries.append({"kind": "Miss" if kind == "miss" else "Unmatched", "label": case["index_label"], "key": case["key"], "page": page})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc = ReviewPDF(data, args.image_root, args.output, total_pages)
    doc.guide(counts, cases, amendments)
    for i in range(index_pages):
        doc.index(entries[i*INDEX_ROWS:(i+1)*INDEX_ROWS], i+1)
    for i, amendment in enumerate(amendments, 1):
        doc.amendment(amendment, i)
    for kind, batch in groups:
        doc.case_page(batch, "Missed reference cases" if kind == "miss" else "Unmatched final output cases")
    if args.feedback_image:
        doc.feedback_page(args.feedback_image)
    doc.save()
    manifest = {
        "schema": "cassette-review-pdf-r101-v1", "input_sha256": sha256(args.input),
        "builder_sha256": sha256(__file__), "pdf": {"name": args.output.name, "bytes": args.output.stat().st_size, "sha256": sha256(args.output)},
        "reference_version": data.get("reference_version"), "models": data["models"], "counts": counts,
        "image_sha256": image_hashes, "pages": doc.page_records, "page_count": total_pages,
        "coverage": {"distinct_missed_references": sum(c["kind"] == "miss" for c in cases), "unmatched_anchor_groups": sum(c["kind"] == "extra" for c in cases),
                     "model_specific_misses": len(missed_records), "model_specific_unmatched_final_outputs": len(extra_records),
                     "miss_records": sorted(missed_records), "unmatched_records": sorted(extra_records),
                     "resolved_previous_misses_shown_in_amendments": sorted(resolved_previous_misses),
                     "resolved_previous_extras_shown_in_amendments": sorted(resolved_previous_extras),
                     "all_cases_assigned_exactly_once": len({k for p in doc.page_records for k in p["cases"]}) == len(cases)},
        "index": entries, "model_forwards": 0, "label_mutations": 0,
        "limits": ["Anchor groups are numeric checkpoint comparisons, not physical-object identities.",
                   "Raw candidates shown for misses are explicitly distinguished from returned final predictions.",
                   "Visual review of rendered pages is a separate delivery gate."]}
    if args.feedback_image:
        manifest["user_feedback_sha256"] = sha256(args.feedback_image)
    manifest["displayed_cases"] = []
    for case in cases:
        display, crop = make_display(data, case)
        record = {"key": case["key"], "page": case["page"], "image": case["image"], "kind": case["kind"], "crop_xyxy": crop, "models": {}}
        for mid, item in display.items():
            pred = item["record"]
            record["models"][mid] = {"returned": item["returned"], "state": item["state"], "prediction_id": pred.get("id") if pred else None,
                                     "anchor": pred.get("anchor") if pred else None, "confidence": pred.get("confidence") if pred else None,
                                     "iou": item["iou"], "context_reference_id": item["focus"]["id"] if item["focus"] else None}
        manifest["displayed_cases"].append(record)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"pages": total_pages, "cases": len(cases), "counts": counts, "pdf_bytes": args.output.stat().st_size}))


if __name__ == "__main__":
    main()
