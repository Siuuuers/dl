#!/usr/bin/env python3
"""Render the R129 companion review from retained measurements and previews."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle


NAVY = colors.HexColor("#142D42")
TEAL = colors.HexColor("#006C73")
GREY = colors.HexColor("#50606C")
PALE = colors.HexColor("#EEF4F5")
ORANGE = colors.HexColor("#A54B16")
PAGE_W, PAGE_H = A4
M = 37
WIDTH = PAGE_W - 2 * M
BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=10.8, leading=15.3,
                      textColor=NAVY, alignment=TA_LEFT, spaceAfter=8)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=9.2, leading=12.5)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=9.6, leading=12)


def paragraph(c, text, y, style=BODY, x=M, width=WIDTH):
    p = Paragraph(text, style)
    _, h = p.wrap(width, PAGE_H)
    if y - h < 40:
        raise ValueError("Text exceeds page body")
    p.drawOn(c, x, y - h)
    return y - h - 8


def title(c, section, heading, number):
    c.setFillColor(TEAL)
    c.setFont("Helvetica-Bold", 9)
    c.drawString(M, PAGE_H - 38, section.upper())
    c.setFillColor(NAVY)
    c.setFont("Helvetica-Bold", 23)
    c.drawString(M, PAGE_H - 68, heading)
    c.setStrokeColor(colors.HexColor("#C7D4D9"))
    c.line(M, 35, PAGE_W - M, 35)
    c.setFillColor(GREY)
    c.setFont("Helvetica", 8)
    c.drawString(M, 23, "R129  |  24 December 2026  |  Existing-data development study")
    c.drawRightString(PAGE_W - M, 23, str(number))
    return PAGE_H - 91


def heading(c, text, y):
    c.setFillColor(TEAL)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(M, y - 4, text)
    return y - 19


def table(c, rows, y, widths):
    cells = [[Paragraph(str(v), CELL) for v in row] for row in rows]
    t = Table(cells, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PALE),
        ("TEXTCOLOR", (0, 0), (-1, -1), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LINEBELOW", (0, 0), (-1, 0), .8, TEAL),
        ("LINEBELOW", (0, 1), (-1, -1), .3, colors.HexColor("#D8E0E4"))]))
    _, h = t.wrap(WIDTH, PAGE_H)
    if y - h < 40:
        raise ValueError("Table exceeds page body")
    t.drawOn(c, M, y - h)
    return y - h - 15


def crop_panel(c, path, label, x, top, width, crop, affected):
    source = Image.open(path).convert("RGB")
    region = source.crop(crop)
    scale = width / region.width
    height = region.height * scale
    c.setFillColor(NAVY)
    c.setFont("Helvetica-Bold", 10)
    c.drawString(x, top, label)
    bottom = top - 12 - height
    c.drawImage(ImageReader(region), x, bottom, width=width, height=height)
    c.saveState()
    c.setStrokeColor(colors.HexColor("#00FFFF"))
    c.setFillColor(colors.HexColor("#00FFFF"))
    c.setLineWidth(.6)
    for target in affected:
        left, upper, right, lower = target["original_bbox_xyxy"]
        left, right = (left-crop[0])*scale+x, (right-crop[0])*scale+x
        upper, lower = top-12-(upper-crop[1])*scale, top-12-(lower-crop[1])*scale
        c.rect(left, lower, right-left, upper-lower, fill=0, stroke=1)
        c.setFont("Helvetica-Bold", 6.8)
        c.drawRightString(left-2, (upper+lower)/2-2, str(target["source_row"]))
        for kx, ky, known in target["original_keypoints"]:
            if known == 2 and crop[0] <= kx <= crop[2] and crop[1] <= ky <= crop[3]:
                c.circle(x+(kx-crop[0])*scale, top-12-(ky-crop[1])*scale, 1.4, fill=1, stroke=0)
    c.restoreState()
    return bottom


def render(repo, preview, output):
    root = repo / "docs/thesis/evidence/local-size-r129"
    train = json.loads((root / "train-results.json").read_text())
    dev = json.loads((root / "dev-results.json").read_text())
    pm = json.loads((preview / "preview-manifest.json").read_text())
    pp = json.loads((repo / "docs/thesis/evidence/occlusion-preview-r129/protocol.json").read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(output), pagesize=A4)
    c.setTitle("Cassette recognition: size feasibility and occlusion review")
    c.setAuthor("Cassette recognition project")

    y = title(c, "Decision and measured evidence", "A smaller next experiment", 1)
    y = paragraph(c, "<b>Keep the current score cutoff. Do not add a hard average-size filter.</b> "
                     "The next useful training hypothesis is reviewed gripper occlusion with correct visible-front labels. "
                     "This report records completed size/score checks and a preparation preview, not a new trained model.", y)
    y = heading(c, "What the completed rotation pair established", y-6)
    y = table(c, [["Matched seed-47 condition", "Misses", "Total extras", "Pairs within 5 px"],
                  ["Added rotation +/-5 degrees", 9, 26, "570 / 583"],
                  ["Zero added rotation", 7, 19, "570 / 583"]], y, [240,65,85,WIDTH-390])
    y = paragraph(c, "The same-pair comparison improves both detection counts. It includes four recovered fronts and two new losses. "
                     "The older seed-46 result is 10 misses / 15 extras, so comparing it with 7 / 19 remains a cross-seed tradeoff. "
                     "Corner success within 10 px decreases from 582 to 581, and one complete pair becomes unavailable.", y)
    y = heading(c, "New R129 test: only the score floor changes", y-5)
    rows = [["Fixed score rule", "Misses", "Duplicates", "Other extras", "Total extras"]]
    for key, name in (("baseline", "Score >0.25"), ("lower", "Score >0.10")):
        d = dev["measurements"][key]["detection"]
        rows.append([name,d["fn"],d["duplicate_fp"],d["other_fp"],d["fp"]])
    y = table(c, rows, y, [173,65,85,95,WIDTH-418])
    y = paragraph(c, "<b>Five recoveries cost 82 additional extras.</b> The 87 new weak outputs contain five recovered fronts, "
                     "three duplicate extras and 79 other extras. Two reference-empty images gain an output. One zero-area output remains counted. "
                     "No existing detection is lost. Complete-pair success stays at 570/583 within 5 px and 581/583 within 10 px.", y)
    y = heading(c, "What was actually run", y-5)
    y = paragraph(c, "All 142 TRAIN label files were authenticated. The saved primary predictions were replayed on all 20 DEV images, "
                     "with exact baseline agreement in scores, matching and suppression. Both new protocols were fixed before their new measurements. "
                     "<b>Zero model loads, zero forwards and zero optimizer updates.</b>", y)
    paragraph(c, "Scope: all 20 DEV images share a video with 106 TRAIN images. DEV also influenced initializer selection. "
                 "These are dependent development observations, not performance on an unseen recording.", y, SMALL)
    c.showPage()

    y = title(c, "Local geometry", "Size helps, with a clear limit", 2)
    y = paragraph(c, "For each TRAIN front, estimate its visible width and height using other fronts in the same image with two known lower corners. "
                     "Compare the whole-image donor median with the median of the nearest five donors. Exclude the query and require at least three donors. "
                     "This is an <b>oracle label-geometry check</b>, not a detector.", y)
    rows = [["Known corners", "Fronts", "Width: whole", "Width: local", "Height: whole", "Height: local"]]
    for group in ("2","1","0"):
        q=train["cohorts"][group]
        def err(est,dim): return f'{100*q[est][dim]["absolute_relative_error"]["median"]:.2f}%'
        rows.append([group,q["queries"],err("whole_image","width"),err("local","width"),err("whole_image","height"),err("local","height")])
    y=table(c,rows,y,[81,57,94,94,94,WIDTH-420])
    y=paragraph(c,"Values are median absolute relative dimension errors. All 3,998 fronts and 13 empty TRAIN images remain accounted for. "
                  "Known-corner count is an annotation property, not a measurement of occlusion severity.",y,SMALL)
    y=paragraph(c,"<b>The zero-known group is decisive.</b> Its local median signed width error is +100.65%, "
                  "so the estimated width is typically about 2.01 times the labelled visible width. Replacing the box with that estimate "
                  "would expand into material the visible-front target does not claim.",y)
    y=heading(c,"Does typical size separate weak detections from extras?",y-5)
    y=paragraph(c,"The DEV test uses only confident baseline predictions as donors, with both predicted endpoints available. "
                  "It excludes overlapping donors, uses the same nearest-five idea and seals features before joining reference outcomes. "
                  "There is no fitted size gate.",y)
    rows=[["New output category","Feature rows","Median width ratio","Median height ratio"]]
    for key,name in (("recovery","Recovered front"),("duplicate","Duplicate extra"),("other_extra","Other extra")):
        q=dev["feature_groups"][key]["features"]["query_to_median_ratios"]
        rows.append([name,q["width"]["n"],f'{q["width"]["median"]:.3f}',f'{q["height"]["median"]:.3f}'])
    y=table(c,rows,y,[172,85,132,WIDTH-389])
    y=paragraph(c,"A ratio of one means equal to the donor median. The five recovered widths span only 0.118 to 0.728 of that median. "
                  "Extras overlap this range and often have more typical dimensions. Features are available for 84/87 outputs, with two sparse-donor "
                  "abstentions and one invalid-box abstention.",y)
    paragraph(c,"<b>Decision:</b> stop the simple full-size compatibility hypothesis here. Appearance-informed context is not disproved, "
                "but the current evidence does not justify a new inference rule or more threshold tuning.",y)
    c.showPage()

    y=title(c,"Review-only TRAIN preparation","Gripper-material preview",3)
    y=paragraph(c,"Three bounded composites use authentic pixels from TRAIN image 040. A proposed hand-traced gripper mask is copied upward "
                  "by 16, 32 or 48 px. The original gripper remains. These are appearance previews, not a physical motion simulation or training-ready labels.",y)
    crop=pp["review_crop_xyxy"]
    affected=pm["cases"][0]["affected_targets"]
    gap=16
    pw=(WIDTH-gap)/2
    bottom=crop_panel(c,preview/"original.png","Original TRAIN crop",M,y-5,pw,crop,affected)
    crop_panel(c,preview/"O01-preview.png","O01: material copied up 16 px",M+pw+gap,y-5,pw,crop,affected)
    next_top=bottom-25
    bottom=crop_panel(c,preview/"O02-preview.png","O02: material copied up 32 px",M,next_top,pw,crop,affected)
    crop_panel(c,preview/"O03-preview.png","O03: material copied up 48 px",M+pw+gap,next_top,pw,crop,affected)
    y=bottom-17
    y=paragraph(c,"Cyan boxes and points are the <b>original source annotations shown for review</b>. They are not proposed new labels. "
                  "All panels use the same crop and scale. Full source pixels, masks and composite hashes are retained in the preview workflow.",y,SMALL)
    y=heading(c,"What the preview reveals before training",y-5)
    y=paragraph(c,"All three masks intersect original rows 14, 15, 16, 34 and 35. These five fronts each already have one known corner. "
                  "No known corner centre is newly covered in this narrow preview, so it does not yet test newly hidden-corner handling. "
                  "Mask-box overlap is a review cue, not proof that every overlapped pixel belongs to the cassette.",y)
    y=paragraph(c,"Review the gripper silhouette, seams and scene plausibility. For each affected front, decide its remaining visible extent, "
                  "whether it remains identifiable and which actual corners remain visible. Keep separated visible pieces under one identity. "
                  "Do not delete a small but identifiable fragment or invent a boundary behind the gripper.",y)
    paragraph(c,"<b>Status:</b> proposed mask and visible-boundary decisions are not adjudicated. No replacement labels were exported. "
                "The next preview must include more TRAIN scenes and a case that actually covers a previously known corner before a training policy is fixed.",y,SMALL)
    c.showPage()

    y=title(c,"Next method and research","One question per training pair",4)
    y=paragraph(c,"<b>Hypothesis:</b> reviewed gripper occlusion creates useful partial-front appearances and improves real-image detection "
                  "without an increase in total extras. This is plausible but untested. Data shortage remains a hypothesis, not the explanation established by low scores.",y)
    y=table(c,[["Shared controls","Only treatment difference"],
               ["Same source labels, supplied initializer, architecture, QFL, zero added rotation, optimizer budget and final-checkpoint policy.",
                "Candidate receives one fixed TRAIN-only gripper-occlusion policy with reviewed visible bounds and corner availability."],
               ["Log the same non-occlusion source order and augmentation draws. Use a separate recorded generator for compositing.",
                "Composite pixels and their valid visible-front targets may differ intentionally. Retain application and skip counts."]],y,[WIDTH/2,WIDTH/2])
    y=paragraph(c,"Primary outcome: misses and total extras on the unchanged real DEV cohort, with every gain and loss retained. "
                  "Also report duplicates, empty-image outputs, corner availability and coordinate error. A tradeoff stays a tradeoff. "
                  "A synthetic stress-set gain alone is insufficient. No numerical exchange rate between misses and extras is assumed.",y)
    y=heading(c,"What the literature supports",y-5)
    sources=[
        ("TIDE, Bolya et al., ECCV 2020", "Separate error types and inspect side effects. Diagnostic oracle fixes are not deployable corrections.", "https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123480562.pdf"),
        ("Simple Copy-Paste, Ghiasi et al., CVPR 2021", "Object compositing can help its tested segmentation tasks. Its method updates occluded targets. A cassette benefit remains to be tested.", "https://arxiv.org/abs/2012.07177"),
        ("Synthetic Occlusion, Sarandi et al., ECCV PoseTrack Workshop 2018", "Real-object occluders helped human pose estimation. That result does not validate this visible-only two-corner task.", "https://arxiv.org/abs/1809.04987"),
        ("Online Hard Example Mining, Shrivastava et al., CVPR 2016", "Difficult foreground/background examples deserve attention. A later reviewed hard-negative dataset would be a separate adaptation.", "https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.html"),
        ("Ultralytics augmentation documentation", "The ordinary copy_paste/erasing switches do not establish that our pose occlusion treatment ran. Inspect actual transformed samples in the pinned stack.", "https://docs.ultralytics.com/guides/yolo-data-augmentation/")]
    for i,(name,idea,url) in enumerate(sources,1):
        y=paragraph(c,f'<b>[{i}] <link href="{url}" color="#006C73">{name}</link>.</b> {idea}',y,SMALL)
    y=heading(c,"Two remaining domain questions",y-3)
    paragraph(c,"Can racks mix physical cassette formats? Has access to an independent recording changed? Neither answer changes the visible-front target, "
                "and work on existing data can continue. A new recording would strengthen the final generalization claim.",y,SMALL)
    c.save()
    print(output)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--preview",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    render(args.repo,args.preview,args.output)
