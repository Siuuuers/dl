#!/usr/bin/env python3
"""Build a six-page scientific casebook from verified original photographs.

All boxes and points come from the cached audit. Unknown reference-corner slots
are never drawn. Crops retain source pixels, and overlays are separate vectors.
"""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess

from PIL import Image
from pypdf import PdfReader
from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle


NAVY = "#183247"
TEAL = "#007D83"
ORANGE = "#D86A19"
GRAY = "#667582"
LIGHT = "#E0E7EB"
PALE = "#F3F7F8"
PAGE_W, PAGE_H = landscape(A4)
MARGIN = 32
BODY_W = PAGE_W - 2 * MARGIN
BRANCH = "https://github.com/Siuuuers/dl/blob/codex/thesis-next-diagnosis-20261129/"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def valid(point):
    return (all(isinstance(v, (int, float)) and math.isfinite(v) for v in point)
            and 0 <= point[0] < 1280 and 0 <= point[1] < 720 and point[2] >= .5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--url-base", default=BRANCH)
    args = parser.parse_args()
    evidence = args.repo / "docs/thesis/evidence/qfl-case-audit-r87"
    rule_dir = args.repo / "docs/thesis/evidence/qfl-output-review-r87"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    panel_dir = args.output.parent / "casebook-panels"
    panel_dir.mkdir(exist_ok=True)
    render_dir = args.output.parent / "casebook-render"
    render_dir.mkdir(exist_ok=True)

    font_root = Path("/usr/share/fonts/truetype/dejavu")
    fonts = {"DV": font_root / "DejaVuSans.ttf", "DV-Bold": font_root / "DejaVuSans-Bold.ttf"}
    for name, path in fonts.items():
        pdfmetrics.registerFont(TTFont(name, str(path)))
    summary = read(evidence / "summary.json")
    misses = read(evidence / "misses-and-recoveries.json")["cases"]
    dup = read(evidence / "duplicates.json")["cases"]
    extras = read(evidence / "other-extras.json")["cases"]
    corners = read(evidence / "corner-changes.json")["changed_cases"]
    r73 = read(evidence / "r73-reference-only-replay.json")
    rule_changes = read(rule_dir / "rule-target-changes.json")
    staging = read(args.raw / "staging.json")
    image_hashes = {}
    for row in staging["roles"]["reference"]:
        if row["split"] != "val":
            continue
        path = args.images / (row["id"] + ".png")
        assert sha(path) == row["image_sha256"], row["id"]
        with Image.open(path) as im:
            assert im.size == (1280, 720), row["id"]
        image_hashes[row["id"]] = sha(path)
    assert len(image_hashes) == 20
    assert summary["reference_fronts"] == 654 and r73["reference_fronts"] == 658

    c = canvas.Canvas(str(args.output), pagesize=(PAGE_W, PAGE_H), invariant=1)
    c.setTitle("QFL case review: recovered fronts and unmatched outputs")
    c.setAuthor("Cassette vision research")
    c.setSubject("Cached r50 audit and separate r73 reference-only replay")
    panels, page_titles = [], []
    page_number = 0

    def txt(text, x, y, size=10, color=NAVY, bold=False):
        c.setFillColor(HexColor(color))
        c.setFont("DV-Bold" if bold else "DV", size)
        c.drawString(x, y, str(text))

    def para(text, x, top, width, size=10, leading=None, color=NAVY, bold=False):
        style = ParagraphStyle("body", fontName="DV-Bold" if bold else "DV", fontSize=size,
                               leading=leading or size * 1.42, textColor=HexColor(color), spaceAfter=0)
        p = Paragraph(text, style)
        _, h = p.wrap(width, 1000)
        p.drawOn(c, x, top - h)
        return h

    def header(title, subtitle):
        nonlocal page_number
        page_number += 1
        page_titles.append(title)
        txt("CASSETTE VISION  /  CACHED CASE REVIEW  /  R87", MARGIN, PAGE_H - 28, 8, TEAL, True)
        txt(title, MARGIN, PAGE_H - 60, 23, NAVY, True)
        para(subtitle, MARGIN, PAGE_H - 75, BODY_W, 9.6, 13.2, GRAY)
        c.setStrokeColor(HexColor(LIGHT))
        c.line(MARGIN, PAGE_H - 107, PAGE_W - MARGIN, PAGE_H - 107)
        c.line(MARGIN, 36, PAGE_W - MARGIN, 36)
        txt("Exact photographs + recorded outputs. No inference, training or threshold search.", MARGIN, 22, 7.5, GRAY)
        txt(f"{page_number} / 6", PAGE_W - 63, 22, 8, NAVY)

    def legend(items, x, y, size=8.1):
        cursor = x
        for label, color, dash in items:
            c.setStrokeColor(HexColor(color))
            c.setLineWidth(1.5)
            c.setDash([3, 2] if dash else [])
            c.line(cursor, y + 2, cursor + 16, y + 2)
            c.setDash([])
            txt(label, cursor + 21, y - 1, size, GRAY)
            cursor += 21 + pdfmetrics.stringWidth(label, "DV", size) + 20

    def table(data, x, top, widths, size=9.1, row_height=None):
        cooked = []
        for ri, row in enumerate(data):
            style = ParagraphStyle("cell", fontName="DV-Bold" if ri == 0 else "DV", fontSize=size,
                                   leading=size * 1.32, textColor=HexColor(NAVY))
            cooked.append([Paragraph(str(value), style) for value in row])
        t = Table(cooked, colWidths=widths, rowHeights=row_height)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), HexColor("#E8F0F2")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, HexColor("#F8FAFB")]),
            ("LINEBELOW", (0, 0), (-1, 0), .6, HexColor(LIGHT)),
            ("LINEBELOW", (0, -1), (-1, -1), .6, HexColor(LIGHT)),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ]))
        _, h = t.wrap(sum(widths), 1000)
        t.drawOn(c, x, top - h)
        return h

    def overlay(record, color, label, dash=False, points=True):
        return {"record": record, "color": color, "label": label, "dash": dash, "points": points}

    def crop_bounds(target, overlays, aspect):
        records = ([target] if target else []) + [layer["record"] for layer in overlays]
        boxes = [r["bbox_xyxy"] for r in records]
        xs = [v for box in boxes for v in (box[0], box[2])]
        ys = [v for box in boxes for v in (box[1], box[3])]
        if target:
            for layer in overlays:
                if layer["points"]:
                    for slot, point in enumerate(layer["record"]["keypoints"]):
                        if target["keypoints"][slot][2] == 2 and valid(point):
                            xs.append(point[0]); ys.append(point[1])
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
        width = max((right - left) * 1.5, 140)
        height = max((bottom - top) * 1.8, 84)
        if width / height < aspect:
            width = height * aspect
        else:
            height = width / aspect
        width, height = min(width, 1280), min(height, 720)
        cx, cy = (left + right) / 2, (top + bottom) / 2
        x0 = math.floor(max(0, min(1280 - width, cx - width / 2)))
        y0 = math.floor(max(0, min(720 - height, cy - height / 2)))
        return [x0, y0, min(1280, math.ceil(x0 + width)), min(720, math.ceil(y0 + height))]

    def photo(panel_id, image, target, overlays, x, y, width, height, fixed_crop=None):
        crop = fixed_crop or crop_bounds(target, overlays, width / height)
        with Image.open(args.images / (image + ".png")) as source:
            cut = source.crop(crop)
            crop_path = panel_dir / (panel_id + ".png")
            cut.save(crop_path)
        scale = min(width / cut.width, height / cut.height)
        dw, dh = cut.width * scale, cut.height * scale
        dx, dy = x + (width - dw) / 2, y + (height - dh) / 2
        # Draw the frame first so it cannot cover an output on the true image edge.
        c.setStrokeColor(HexColor(LIGHT)); c.setLineWidth(.5)
        c.rect(dx, dy, dw, dh, stroke=1, fill=0)
        c.saveState()
        clip = c.beginPath(); clip.rect(dx, dy, dw, dh)
        c.clipPath(clip, stroke=0, fill=0)
        c.drawImage(ImageReader(cut), dx, dy, width=dw, height=dh)
        draw_layers = ([overlay(target, TEAL, "reviewed reference", points=True)] if target else []) + overlays
        drawing = []
        for layer in draw_layers:
            record, color = layer["record"], layer["color"]
            b = record["bbox_xyxy"]
            bx = dx + (b[0] - crop[0]) * scale
            by = dy + dh - (b[3] - crop[1]) * scale
            bw, bh = (b[2] - b[0]) * scale, (b[3] - b[1]) * scale
            c.setStrokeColor(HexColor(color)); c.setLineWidth(1.05)
            c.setDash([4, 2.3] if layer["dash"] else [])
            if bw > 0 and bh > 0:
                c.rect(bx, by, bw, bh, stroke=1, fill=0)
            else:
                c.setLineWidth(2.1)
                c.line(bx, by, bx + bw, by + bh)
            c.setDash([])
            drawn_points = []
            if target and layer["points"]:
                for slot, point in enumerate(record["keypoints"]):
                    if target["keypoints"][slot][2] != 2:
                        continue
                    is_ref = record is target
                    if not is_ref and not valid(point):
                        continue
                    px, py = dx + (point[0] - crop[0]) * scale, dy + dh - (point[1] - crop[1]) * scale
                    c.setFillColor(HexColor(color)); c.setLineWidth(.9)
                    c.circle(px, py, 2.2 if is_ref else 3.0, stroke=1, fill=1 if is_ref else 0)
                    drawn_points.append({"slot": slot, "source_point": point})
            drawing.append({**layer, "drawn_points": drawn_points})
        c.restoreState()
        panels.append({"panel_id": panel_id, "page": page_number, "image": image,
            "source_image_sha256": image_hashes[image], "source_image_dimensions": [1280, 720],
            "crop_xyxy_source_pixels": crop, "crop_png_sha256": sha(crop_path),
            "pdf_image_rect_points": [dx, dy, dw, dh], "reference": target,
            "overlays": drawing, "unknown_reference_slots_drawn": False})

    def link(label, path, x, y, size=8.8):
        txt(label, x, y, size, TEAL)
        width = pdfmetrics.stringWidth(label, "DV", size)
        c.linkURL(args.url_base + path, (x, y - 2, x + width, y + size + 2), relative=0)

    # Page 1: exact populations and the current-reference sensitivity replay.
    header("Six recovered fronts. More unmatched outputs.",
           "Completed paired QFL experiment, re-examined case by case. The current-reference replay changes labels only.")
    card_width = (BODY_W - 24) / 3
    for i, (value, label, detail) in enumerate([
        ("6", "recovered reviewed fronts", "Four one-corner + two zero-corner references"),
        ("+34", "unmatched outputs", "+13 duplicates +21 other extras on r50"),
        ("1", "ten-pixel pair regression", "new_000008/R011 already fails in original view")]):
        x = MARGIN + i * (card_width + 12)
        c.setFillColor(HexColor(PALE)); c.roundRect(x, 404, card_width, 70, 5, stroke=0, fill=1)
        txt(value, x + 12, 440, 25, TEAL, True)
        txt(label, x + 86, 441, 9.2, NAVY, True)
        para(detail, x + 12, 426, card_width - 24, 8.6, 11.2, GRAY)
    rows = [["Reference / arm", "Misses", "Extras", "Dup. subset", "Other extras", "Pairs <=5 px", "Pairs <=10 px"],
            ["r50: 654 fronts / native", 18, 49, 4, 45, "568/583", "583/583"],
            ["r50: 654 fronts / QFL", 12, 83, 17, 66, "570/583", "582/583"],
            ["r73: 658 fronts / native", 21, 48, 4, 44, "568/583", "583/583"],
            ["r73: 658 fronts / QFL", 15, 82, 17, 65, "570/583", "582/583"]]
    table(rows, MARGIN, 386, [235, 62, 62, 81, 81, 125, BODY_W - 646], 9.0)
    para("<b>Two reference versions, one set of predictions.</b><br/>The r50 audit has 654 fronts: 583 complete pairs, 54 one-corner and 17 zero-corner references. R73 appends four fronts and corrects one existing box edge. The same six QFL recoveries persist, with no loss or rematching of the original 654 fronts.",
         MARGIN, 215, 373, 10.0, 14.0)
    para("<b>One completed training pair.</b><br/>These older native/QFL checkpoints use 142 training photographs and 3999 fronts. They are distinct from later 137-photograph checkpoints and from pending R85 training. Reused development photographs do not establish new-session performance.",
         431, 215, BODY_W - 399, 10.0, 14.0)
    para("<b>Fixed settings:</b> object score >0.25 | reference IoU >=0.50 | endpoint score >=0.50 | native/postclip NMS 0.70. Duplicate counts are already included in extras. Pair counts use the same 583 complete references and two-view corners.",
         MARGIN, 104, BODY_W, 9.4, 13.0)
    c.showPage()

    # Page 2: every recovery, with its best-scored eligible native saved box.
    header("The six recovered fronts", "Every recovery has an eligible native saved low-floor box below the operating cutoff. Scores compare each model's selected output, not the same tracked anchor.")
    legend([("reviewed box + known corner", TEAL, False), ("native eligible saved box", GRAY, True), ("QFL fixed output + known-slot point", ORANGE, False)], MARGIN, 473, 8.0)
    recoveries = [row for row in misses if row["outcome"] == "recovered"]
    cw = (BODY_W - 24) / 3
    for i, row in enumerate(recoveries):
        col, grid_row = i % 3, i // 3
        x, top = MARGIN + col * (cw + 12), 454 - grid_row * 199
        target = row["reference"]; image = target["id"].split("/")[0]
        old = row["models"]["native"]["pools"]["saved_low_floor_native_outputs"]["highest_scored_eligible_output"]
        new = row["models"]["qfl"]["fixed_output"]["two_view"]["prediction"]
        err = row["models"]["qfl"]["fixed_output"]["two_view"]["known_corners"]["maximum_known_corner_error_px"]
        txt(target["id"], x, top, 10.1, NAVY, True)
        txt(f"Known corners: {target['known_corners']}  |  native {old['confidence']:.3f}  /  QFL {new['confidence']:.3f}", x, top - 15, 8.2, GRAY)
        photo("recovery-" + target["id"].replace("/", "-"), image, target,
              [overlay(old, GRAY, "highest-scored eligible native saved box", True, False),
               overlay(new, ORANGE, "QFL fixed two-view output")], x, top - 151, cw, 126)
        label = f"Known-corner error: {err:.3f} px" if err is not None else "No reference corners available for accuracy scoring."
        para(label + f"<br/>QFL primary P{new['primary_prediction_id']}; all unknown slots omitted.", x, top - 159, cw, 8.4, 11.1, GRAY)
    c.showPage()

    # Page 3: the complete persistent-miss population, with geometry examples.
    header("What remains missed by QFL", "Twelve original r50 references remain missed: nine have eligible saved boxes only below 0.25, and three lack an eligible box in the saved low-floor pool.")
    persistent = [row for row in misses if row["outcome"] == "persistent_miss"]
    rows = [["r50 reference", "Known", "QFL saved support"]]
    for row in persistent:
        pool = row["models"]["qfl"]["pools"]["saved_low_floor_native_outputs"]
        selected = pool["highest_scored_eligible_output"]
        text = f"eligible score {selected['confidence']:.3f}" if selected else f"max IoU {pool['maximum_iou']:.3f}"
        rows.append([row["reference"]["id"], row["reference"]["known_corners"], text])
    table(rows, MARGIN, 474, [151, 57, 143], 8.8)
    para("<b>The same three geometry-support gaps occur in both models:</b> new_000009/R051 and new_000011/R057, R060.<br/><br/>These records have already passed native NMS at score 0.001 and a 300-output cap. Absence here does not prove absence before NMS, missing training assignment or a particular training cause.",
         MARGIN, 154, 351, 9.3, 13.0)
    for j, identity in enumerate(("new_000009/R051", "new_000011/R057")):
        row = next(r for r in persistent if r["reference"]["id"] == identity)
        target = row["reference"]; image = identity.split("/")[0]
        output = row["models"]["qfl"]["pools"]["saved_low_floor_native_outputs"]["best_overlap_output"]
        x, top, width = 405, 474 - j * 205, PAGE_W - 437
        txt(identity + "  |  highest-IoU saved QFL box", x, top, 9.7, NAVY, True)
        photo("miss-" + identity.replace("/", "-"), image, target,
              [overlay(output, ORANGE, "highest-IoU saved QFL box")], x, top - 155, width, 141)
        para(f"Reference IoU {output['iou']:.3f}; output score {output['confidence']:.3f}. Teal: reference. Orange: saved output. Only known corner slots are drawn.",
             x, top - 162, width, 8.5, 11.3, GRAY)
    c.showPage()

    # Page 4: a formal duplicate, two width discrepancies, and the zero-height FP.
    header("Different kinds of unmatched output", "A duplicate has an already matched reference at IoU >=0.50. Other extras lack that support. Neither label alone establishes a physical negative.")
    legend([("reviewed reference", TEAL, False), ("matched QFL output", NAVY, False), ("duplicate or other extra", ORANGE, False)], MARGIN, 473)
    qdup = next(r for r in dup if r["role"] == "qfl" and r["image"] == "new_000007" and r["prediction"]["primary_prediction_id"] == 58)
    owner = qdup["eligible_owners"][0]
    wide_right = next(r for r in extras if r["role"] == "qfl" and r["image"] == "new_000011" and r["prediction"]["primary_prediction_id"] == 62)
    wide_left = next(r for r in extras if r["role"] == "qfl" and r["image"] == "new_000089" and r["prediction"]["primary_prediction_id"] == 56)
    zero = next(r for r in extras if r["nonpositive_box_preserved"])
    examples = [("dup-R037", "new_000007/R037: formal duplicate", qdup["image"], owner["reference"],
        [overlay(owner["matched_output"], NAVY, "matched P2"), overlay(qdup["prediction"], ORANGE, "duplicate P58")],
        "Matched P2 and duplicate P58 have output IoU 0.660, below the fixed 0.70 suppression threshold."),
        ("wide-R059", "new_000011/R059: wider other extra", wide_right["image"], wide_right["associated_reference"],
         [overlay(next(r for r in recoveries if r["reference"]["id"] == "new_000011/R059")["models"]["qfl"]["fixed_output"]["two_view"]["prediction"], NAVY, "matched P67"),
          overlay(wide_right["two_view_prediction"], ORANGE, "other-extra P62")],
         "Extra P62: reference IoU 0.382, width ratio 1.942. Its known right corner is within 1.999 px."),
        ("wide-R043", "new_000089/R043: wider other extra", wide_left["image"], wide_left["associated_reference"],
         [overlay(next(r for r in recoveries if r["reference"]["id"] == "new_000089/R043")["models"]["qfl"]["fixed_output"]["two_view"]["prediction"], NAVY, "matched P64"),
          overlay(wide_left["two_view_prediction"], ORANGE, "other-extra P56")],
         "Extra P56: reference IoU 0.458, width ratio 1.850. Its known left corner is within 0.863 px."),
        ("zero-height", "new_000057/P22: zero-height box retained", zero["image"], None,
         [overlay(zero["prediction"], ORANGE, "zero-height other-extra P22", points=False)],
         "Score 0.257153; y1 = y2 = 0. The orange line lies at the original image top. It remains an unmatched output.")]
    width = (BODY_W - 20) / 2
    for j, (pid, title, image, target, layers, caption) in enumerate(examples):
        x, top = MARGIN + (j % 2) * (width + 20), 453 - (j // 2) * 199
        txt(title, x, top, 10.3, NAVY, True)
        photo(pid, image, target, layers, x, top - 137, width, 124)
        para(caption, x, top - 145, width, 9.0, 12.0, GRAY)
    c.showPage()

    # Page 5: rematching can change a known partial corner, and R011 fails before averaging.
    header("Detection counts can hide corner changes", "Known-corner identity and complete-pair accuracy answer different questions. Both must be checked after a suppression change.")
    rematch = next(d for row in rule_changes if row["reference"] == "r50" and row["method"] == "pr157_qfl" and row["variant"] == "additional_nms_060"
                   for d in row["details"] if d["reference_id"] == "r50/new_000056/R014")
    assert rematch["before"]["source_id"].endswith("O021") and rematch["after"]["source_id"].endswith("O024")
    rd = next(r for r in dup if r["role"] == "qfl" and r["image"] == "new_000056" and r["prediction"]["primary_prediction_id"] == 24)
    rt = rd["associated_reference"]
    # Source O021 is the baseline retained index 20. The after-rule index is shifted.
    raw_details = json.loads(gzip.decompress((args.raw / "evaluation/details.json.gz").read_bytes()))
    before = raw_details["predictions"]["candidate"]["two_view"]["new_000056"][20]
    after = rd["two_view_prediction"]
    for record, expected in ((before, rematch["before"]), (after, rematch["after"])):
        p, g = record["keypoints"][0], rt["keypoints"][0]
        assert abs(math.hypot(p[0] - g[0], p[1] - g[1]) - expected["known_corner_outcomes"][0]["error_px"]) < 1e-10
    txt("new_000056/R014: same detected front, different output", MARGIN, 473, 10.0, NAVY, True)
    photo("suppression-rematch-R014", "new_000056", rt,
          [overlay(before, NAVY, "before suppression: source O021/P21"),
           overlay(after, ORANGE, "after suppression: source O024/P24")], MARGIN, 272, 373, 184)
    legend([("reference", TEAL, False), ("before: P21", NAVY, False), ("after: P24", ORANGE, False)], MARGIN, 258, 8.0)
    para("Additional 0.60 suppression removes the former match. Another surviving output rematches R014. The known left-corner error changes from <b>2.435 to 15.263 px</b>, while the front remains detected. R014 has one known corner and is outside the 583-complete-pair denominator.",
         MARGIN, 241, 373, 10.0, 14.2)
    para("The 0.50 rule produces the same rematch. These are existing rule replays, not newly selected thresholds.",
         MARGIN, 135, 373, 9.4, 13.2, GRAY)

    rc = next(r for r in corners if r["reference"]["id"] == "new_000008/R011")
    target = rc["reference"]; original = rc["models"]["qfl"]["original"]["prediction"]; averaged = rc["models"]["qfl"]["two_view"]["prediction"]
    txt("new_000008/R011: QFL fails before averaging", 430, 473, 10.0, NAVY, True)
    crop = crop_bounds(target, [overlay(original, ORANGE, "original"), overlay(averaged, ORANGE, "averaged")], 1.02)
    for j, (label, record) in enumerate((("Original: 14.958 px", original), ("Two-view: 18.103 px", averaged))):
        x = 430 + j * 196
        txt(label, x, 452, 9.1, NAVY, True)
        photo("R011-" + str(j), "new_000008", target, [overlay(record, ORANGE, label)],
              x, 272, 184, 170, crop)
    legend([("reference", TEAL, False), ("QFL output", ORANGE, False)], 430, 258, 8.0)
    para("The native control gives 7.165 px originally and 7.533 px after averaging. QFL gives 14.958 and 18.103 px. Averaging worsens this QFL error, but does not solely introduce the ten-pixel failure.",
         430, 241, PAGE_W - 462, 10.0, 14.2)
    para("<b>Across all 583 complete fronts:</b> original-view mean maximum error improves 2.3362 to 2.3196 px with QFL, while the two-view mean worsens 2.1858 to 2.1997 px. Aggregate improvement in one view does not guarantee improvement of every averaged corner.",
         430, 149, PAGE_W - 462, 9.4, 13.2, GRAY)
    c.showPage()

    # Page 6: measured tradeoffs and a bounded next step, with live ledger links.
    header("Keep the next decision measurable", "The completed experiment supports a coverage-versus-extra-output tradeoff. It does not establish a universal new default.")
    rows = [["Completed r50 output rule", "Native M / E / D", "QFL M / E / D", "Observed consequence"],
            ["Unchanged two-view output", "18 / 49 / 4", "12 / 83 / 17", "Original six recoveries"],
            ["Additional hard suppression at IoU >0.60", "22 / 35 / 0", "14 / 58 / 4", "Two QFL losses; R014 rematches"],
            ["IoU >0.60 plus both accepted corners within 5 px", "18 / 45 / 4", "12 / 77 / 16", "Same r50 matches and known corners"],
            ["Add unpaired reflected outputs, then existing suppression", "12 / 61 / 9", "8 / 116 / 33", "Further coverage and many extras"]]
    table(rows, MARGIN, 474, [319, 121, 121, BODY_W - 561], 9.0)
    para("M = misses; E = all extras; D = duplicate subset. Both arms receive the same named rule. These reused development-image comparisons do not establish transfer to new captures.",
         MARGIN, 276, BODY_W, 8.7, 12.0, GRAY)
    para("<b>Preserve the case-level checks.</b><br/>Any next candidate should report the missed-reference set, duplicate and other-extra counts, every known-corner outcome, matched-output identity, and the three empty images. A stable complete-pair count alone misses the R014 failure.",
         MARGIN, 236, 373, 10.0, 14.0)
    para("<b>Keep R85 separate.</b><br/>The prepared R85 native classification-gain comparison (0.5 versus 1.0) remains untrained in this review. A later change to QFL requires its own matched control and declared acceptance criteria. The present audit adds no training result or model promotion.",
         431, 236, BODY_W - 399, 10.0, 14.0)
    txt("FULL LEDGERS AND REPRODUCTION", MARGIN, 125, 8.8, TEAL, True)
    prefix = "docs/thesis/evidence/qfl-case-audit-r87/"
    for i, (label, path) in enumerate([
        ("All 17 QFL duplicates + four native duplicates", prefix + "duplicates.json"),
        ("All 66 QFL other extras + 45 native extras", prefix + "other-extras.json"),
        ("All 12 QFL misses + six recovered references", prefix + "misses-and-recoveries.json"),
        ("Current r73 reference-only replay", prefix + "r73-reference-only-replay.json"),
        ("Audit methods, identifiers and reproducible commands", prefix + "README.md"),
        ("All completed suppression rules and their case changes", "docs/thesis/evidence/qfl-output-review-r87/README.md")]):
        link(label, path, MARGIN + (i % 2) * 399, 108 - (i // 2) * 18, 8.4)
    c.showPage()
    c.save()

    assert page_number == 6
    reader = PdfReader(args.output)
    assert len(reader.pages) == 6
    extracted = "\n".join(page.extract_text() for page in reader.pages)
    for row in recoveries:
        assert row["reference"]["id"] in extracted
    assert len(panels) == 15
    panel_data = {"schema": "qfl-casebook-panels-r87-v1", "pages": 6, "panels": panels,
                  "corner_policy": "Only reference-known slots are drawn. Prediction slots also require finite in-image coordinates and score >=0.50. No unavailable corner is inferred or drawn."}
    write(evidence / "casebook-panels.json", panel_data)
    subprocess.run(["pdftoppm", "-r", "150", "-png", str(args.output), str(render_dir / "page")], check=True)
    rendered = sorted(render_dir.glob("page-*.png"))
    assert len(rendered) == 6
    source_files = [evidence / name for name in ("summary.json", "misses-and-recoveries.json", "duplicates.json",
                    "other-extras.json", "corner-changes.json", "r73-reference-only-replay.json", "verification.json")]
    source_files += [rule_dir / "rule-target-changes.json", rule_dir / "summary.json",
                     rule_dir / "matrix.csv", args.raw / "staging.json",
                     args.raw / "evaluation/details.json.gz"]
    receipt = {"schema": "qfl-casebook-build-r87-v1", "status": "rendered_awaiting_visual_review", "pages": 6,
        "panel_count": len(panels), "page_titles": page_titles, "pdf_sha256": sha(args.output),
        "builder_sha256": sha(Path(__file__)), "panel_data_sha256": sha(evidence / "casebook-panels.json"),
        "source_hashes": {str(p.relative_to(args.repo)) if p.is_relative_to(args.repo) else p.name: sha(p) for p in source_files},
        "verified_original_image_hashes": image_hashes, "font_hashes": {k: sha(v) for k, v in fonts.items()},
        "rendered_page_hashes": {p.name: sha(p) for p in rendered}, "ledger_url_base": args.url_base,
        "model_execution": False, "image_generation": False, "unknown_reference_corners_drawn": False}
    write(evidence / "casebook-build.json", receipt)
    print(json.dumps({"pdf": str(args.output), "pages": 6, "panels": len(panels), "pdf_sha256": receipt["pdf_sha256"]}))


if __name__ == "__main__":
    main()
