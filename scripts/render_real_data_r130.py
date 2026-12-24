#!/usr/bin/env python3
"""Render the R130 decision brief and explicitly training-excluded fixture."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from render_size_occlusion_r129 import (BODY, SMALL, M, WIDTH, PAGE_W, PAGE_H,
                                       NAVY, TEAL, GREY, paragraph, heading, table)


def title(c, section, text, number):
    c.setFillColor(TEAL)
    c.setFont("Helvetica-Bold", 9)
    c.drawString(M, PAGE_H - 38, section.upper())
    c.setFillColor(NAVY)
    c.setFont("Helvetica-Bold", 23)
    c.drawString(M, PAGE_H - 68, text)
    c.setStrokeColor(colors.HexColor("#C7D4D9"))
    c.line(M, 35, PAGE_W - M, 35)
    c.setFillColor(GREY)
    c.setFont("Helvetica", 8)
    c.drawString(M, 23, "R130  |  24 December 2026  |  Preparation, not a trained-model result")
    c.drawRightString(PAGE_W - M, 23, str(number))
    return PAGE_H - 91


def picture(c, path, x, top, width, label):
    im = Image.open(path).convert("RGB")
    height = width * im.height / im.width
    c.setFillColor(NAVY)
    c.setFont("Helvetica-Bold", 10)
    c.drawString(x, top, label)
    c.drawImage(ImageReader(im), x, top - 12 - height, width=width, height=height)
    return top - 12 - height


def render(repo, fixture, output):
    audit = json.loads((repo / "docs/thesis/evidence/upstream-data-r130/audit.json").read_text())
    counts = audit["why_315_remain_outside"]
    result = json.loads((fixture / "fixture-results.json").read_text())
    assert result["training_eligibility"] is False
    assert result["fronts_before_after"] == [20, 20]
    assert result["known_corners_before_after"] == [38, 36]
    output.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(output), pagesize=A4)
    c.setTitle("R130: existing real data and visible-occlusion supervision")
    c.setAuthor("Cassette recognition project")

    y = title(c, "Decision and source audit", "Go deeper into real partial fronts", 1)
    y = paragraph(c, "<b>Review the small existing real-image queue before expanding synthetic augmentation.</b> "
                  "Keep the current score policy and visible-front target. The user confirms that all physical "
                  "cassettes have the same format and size; their currently visible rectangles can still differ.", y)
    y = heading(c, "No newer upstream upload was found", y)
    y = paragraph(c, "All three original repository branches match the retained 7 November intake. "
                  "Baomai is the same 157-image package. The only two tracked videos are synthetic smoke tests. "
                  "However, the current cohort does not exhaust the available real photographs.", y)
    rows = [["Existing white-box photographs outside current cohort", "Count"],
            ["Complete agent-reviewed proposal, not trained", counts["annotation_complete_untrained"]],
            ["Reviewed whole photographs with unresolved fields", counts["reviewed_whole_photos_held"]],
            ["No documented complete local review", counts["no_documented_complete_local_review"]],
            ["Total unused", 315]]
    y = table(c, rows, y, [WIDTH - 70, 70])
    y = paragraph(c, "The six held proposals contain <b>249 provisional fronts</b>: 203 two-known, "
                  "36 one-known and 10 zero-known corner annotations. <b>Twelve rows / 31 fields remain held.</b> "
                  "These are proposal counts, not accepted TRAIN inventory. The already complete frame_0001 "
                  "adds 43 fronts but only two partial examples.", y)
    y = heading(c, "A bounded next experiment", y)
    y = paragraph(c, "First review all twelve held identities and their full photographs, retaining unknown "
                  "corners and any still-identifiable fragments. Freeze a coherent qualified real-image/label "
                  "treatment. Then prepare one matched comparison with unchanged model, loss, zero-added-rotation "
                  "and scoring, and a declared optimization/exposure budget. Keep synthesis separate.", y)
    y = paragraph(c, "Different hashes, filenames or exports do not establish a new recording. Current DEV "
                  "overlap and initializer-selection exposure remain. No new GPU run is needed for this review, "
                  "and no detection improvement is claimed.", y)
    y = heading(c, "Retained sources", y)
    y = paragraph(c, '<link href="https://github.com/an94-doll/embedding_vision/blob/9a6bf2432582af517d789c94eab2ac27e03a304b/box_in_basket/white_box_pose/manifest.json" color="#006C73">Pinned upstream white-box manifest</link>; '
                  '<link href="https://github.com/Siuuuers/dl/blob/6fc6caca856e8d17b057e100197a18f953738308/docs/front-review-r52.md" color="#006C73">R52 whole-photo review</link>; '
                  '<link href="https://github.com/Siuuuers/dl/pull/208" color="#006C73">published R129 study, PR208</link>. '
                  'The R130 repository evidence preserves full branch identities, counts and qualification limits.', y, SMALL)
    c.showPage()

    y = title(c, "Completed label fixture", "Correct labels do not fix a seam", 2)
    y = paragraph(c, "C01 uses photographed gripper material from TRAIN image 080. It covers two previously "
                  "known physical corners. <b>The full scene is implausible, so this case is excluded from "
                  "recognition training.</b> It is retained only to check visible-target label handling.", y)
    gap, width = 14, (WIDTH - 14) / 2
    top = y - 2
    bottom = picture(c, fixture / "C01-original.png", M, top, width, "Original full image")
    picture(c, fixture / "C01-composite.png", M + width + gap, top, width, "Composite: artificial seam marked")
    s = width / 1280
    c.setStrokeColor(colors.HexColor("#D43731"))
    c.setLineWidth(1.5)
    sx = M + width + gap
    sy = top - 12 - 537 * s
    c.line(sx + 662 * s, sy, sx + 761 * s, sy)
    y = paragraph(c, "The cutout terminates near y537 as an additional slab/prong. A tight target crop "
                  "would conceal that scene-level failure.", bottom - 12, SMALL)
    y = picture(c, fixture / "C01-proposed-review.png", M, y - 2, WIDTH,
                "Detail: proposed visible boxes and still-available physical corners") - 13
    y = table(c, [["Source row", "Supported fixture target"],
                  ["8", "Retain box and both corners despite mask/rectangle overlap."],
                  ["11", "Keep x bounds and ymin; nominal ymax 384.03 to 380.0. Right corner becomes unknown."],
                  ["12", "Retain visible box; left corner becomes unknown; right corner remains."]],
              y, [65, WIDTH - 65])
    paragraph(c, "All 20 fronts remain; known corners 38 to 36. Eighteen source TXT lines are exact. "
              "Independent agent visual review supports these fixture labels; there is no human adjudication, "
              "native-loader/loss execution or recognition result.", y, SMALL)
    c.save()
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    render(args.repo, args.fixture, args.output)
