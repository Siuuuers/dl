#!/usr/bin/env python3
"""Build a read-only original-pixel packet for all 12 inherited R52 holds.

Only the seven pinned JPEGs may be downloaded. Existing proposals are displayed,
never amended, exported as new labels, qualified for training, or used by a model.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import hashlib
import html
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import textwrap
import urllib.request

sys.dont_write_bytecode = True
from audit_front_geometry_r52 import geometry
from PIL import Image, ImageDraw, ImageFont, __version__ as PILLOW_VERSION

ROOT = Path(__file__).resolve().parents[1]
AUDIT = "docs/thesis/evidence/upstream-data-r130/audit.json"
R52 = "data/reviews/additional-fronts-2026-11-27-r52"
R52_SHA = "9c65b8247018fe539aa6d79d4bca030856c208bcb15609249a5c59b37bf957f0"
R47 = "docs/front-review-r47.md"
R47_SHA = "54d7a3abcda49a58e2738222707aab40795b384620c122e034057ca1e2d84e5f"
UPSTREAM = "9a6bf2432582af517d789c94eab2ac27e03a304b"
IDS = ("frame_0001", "frame_0038", "frame_0074", "frame_0128", "frame_0225", "frame_0280", "frame_0301")
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
INK, BLUE, ORANGE, LEFT, RIGHT = "#172634", "#2475c3", "#ff920f", "#00e5ed", "#ff56df"


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def repo_bytes(root, relative):
    """Read sparse-checkout omissions from Git without changing the worktree."""
    path = root / relative
    return path.read_bytes() if path.is_file() else subprocess.check_output(
        ["git", "show", "HEAD:" + relative], cwd=root)


def held_questions(source):
    """Preserve the exact competing interpretations in the existing R47 table."""
    result = {}
    for line in source.decode().splitlines():
        if not line.startswith("| `"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        match = re.fullmatch(r"`(\d{4}) / ([\d,]+)`", cells[0])
        if match:
            image, rows = match.groups()
            for row in rows.split(","):
                result[f"frame_{image}:source:{int(row):03d}"] = cells[2]
    return result


def corners(line):
    tokens = line.split()
    values = list(map(float, tokens))
    need(len(values) == 11 and values[0] == 0 and all(map(math.isfinite, values)), "Invalid source pose row")
    result = []
    for side, index in (("left", 5), ("right", 8)):
        x, y, visibility = values[index:index + 3]
        need(visibility in (0, 2), "Unexpected corner visibility")
        need((visibility == 0 and x == y == 0) or (visibility == 2 and 0 <= x <= 1 and 0 <= y <= 1),
             "Unknown corner was assigned a position or known corner is outside the image")
        result.append({"side": side, "encoded_tokens": tokens[index:index + 3],
                       "visibility": int(visibility), "status": "known" if visibility else "unknown",
                       "xy_original_px": [x * 1280, y * 720] if visibility else None})
    return result


def crop_for(box):
    width, height = max(256, math.ceil(box[2] - box[0]) + 96), max(160, math.ceil(box[3] - box[1]) + 96)
    width, height = min(1280, width), min(720, height)
    left = max(0, min(1280 - width, math.floor((box[0] + box[2] - width) / 2)))
    top = max(0, min(720 - height, math.floor((box[1] + box[3] - height) / 2)))
    return [left, top, left + width, top + height]


def load_queue(root, image_dir, download=False):
    audit_bytes = repo_bytes(root, AUDIT)
    audit = json.loads(audit_bytes)
    need(audit["repository"] == "an94-doll/embedding_vision" and any(
        b["branch"] == "grasp-vision" and b["commit"] == UPSTREAM for b in audit["branches"]), "Upstream pin differs")
    manifest_bytes = repo_bytes(root, R52 + "/manifest.json")
    need(sha(manifest_bytes) == R52_SHA == audit["local_evidence"]["r52_manifest"]["sha256"], "R52 manifest differs")
    manifest = json.loads(manifest_bytes)
    ledger_bytes = repo_bytes(root, R52 + "/audit-ledger.json")
    need(sha(ledger_bytes) == manifest["audit_sha256"], "R52 ledger differs")
    ledger = json.loads(ledger_bytes)
    need(ledger["human_review_performed"] is False and manifest["all_hold_fields_unchanged"] is True,
         "Historical review status differs")
    question_bytes = repo_bytes(root, R47)
    need(sha(question_bytes) == R47_SHA, "Historical held-question text differs")
    questions = held_questions(question_bytes)
    source_frames = {row["image_id"]: row for row in audit["why_315_remain_outside"]["reviewed_unused"]}
    need(set(source_frames) == set(IDS), "The seven-frame census differs")
    frames = {frame["image_id"]: frame for frame in manifest["frames"] if frame["image_id"] in IDS}
    records = {row["stable_id"]: row for row in ledger["rows"]}
    images, frame_metadata, queue_rows = {}, [], []
    for identity in IDS:
        frame, source = frames[identity], source_frames[identity]
        need(frame["source_image_sha256"] == source["image_sha256"], "Image source disagreement")
        proposal = "proposals/" + identity + ".txt"
        proposal_bytes = repo_bytes(root, R52 + "/" + proposal)
        need(sha(proposal_bytes) == manifest["files"][proposal], "R52 proposal hash differs")
        need(proposal_bytes.decode().splitlines() == [r["after_line"] for r in frame["rows"]], "Output row order differs")
        image_path = image_dir / (identity + ".jpg")
        url = "https://media.githubusercontent.com/media/an94-doll/embedding_vision/" + UPSTREAM + "/" + source["image_path"]
        if not image_path.exists():
            need(download, "Missing pinned JPEG; supply --download or verified images: " + identity)
            with urllib.request.urlopen(url, timeout=45) as response:
                raw = response.read()
            need(sha(raw) == source["image_sha256"], "Downloaded JPEG differs: " + identity)
            image_dir.mkdir(parents=True, exist_ok=True)
            with image_path.open("xb") as stream:
                stream.write(raw)
        raw = image_path.read_bytes()
        need(sha(raw) == source["image_sha256"], "Original JPEG differs: " + identity)
        image = Image.open(io.BytesIO(raw))
        need(image.format == "JPEG" and image.size == (1280, 720), "Original image dimensions/format differ")
        images[identity] = image.convert("RGB")
        audit_holds = {r["stable_id"]: r["fields"] for r in source["holds"]}
        actual_holds = {r["stable_id"]: r["unresolved_fields"] for r in frame["rows"] if r["unresolved_fields"]}
        need(actual_holds == audit_holds, "Audit/current held-row membership differs")
        counts = Counter()
        for output_row, row in enumerate(frame["rows"], 1):
            need(row["output_row"] == output_row, "Current output row differs")
            slots = corners(row["after_line"])
            counts[str(sum(c["visibility"] == 2 for c in slots))] += 1
            old = records[row["stable_id"]]
            need(all(row[k] == old[k] for k in ("stable_id", "source_row", "output_row", "after_line")) and
                 row["unresolved_fields"] == old["remaining_holds"], "Manifest/ledger row disagreement")
            if row["unresolved_fields"]:
                box, _ = geometry(row["after_line"])
                queue_rows.append({"image_id": identity, **row, "box_xyxy_original_px": box,
                    "corner_slots": slots, "context_crop_xyxy_original_px": crop_for(box),
                    "held_question_verbatim": questions[row["stable_id"]], "question_source": R47,
                    "r52_ledger_record": old, "decision_status": "held_unchanged"})
        need(dict(counts) == {k: v for k, v in source["known_corner_counts"].items() if v}, "Corner census differs")
        need(frame["annotation_complete"] == (identity == "frame_0001") and frame["training_split"] == "unassigned",
             "Whole-photo gate or split assignment differs")
        frame_metadata.append({"image_id": identity, "source_image_path": source["image_path"],
            "source_image_sha256": sha(raw), "source_image_bytes": len(raw), "download_url": url,
            "proposal_path": R52 + "/" + proposal, "proposal_sha256": sha(proposal_bytes),
            "fronts": len(frame["rows"]), "known_corner_counts": {str(i): counts[str(i)] for i in range(3)},
            "annotation_complete": frame["annotation_complete"], "human_review_performed": False,
            "training_split": "unassigned", "held_rows": len(actual_holds),
            "held_fields": sum(map(len, actual_holds.values())), "whole_photo_status": source["current_local_status"]})
    all_current_holds = {r["stable_id"] for r in ledger["rows"] if r["remaining_holds"]}
    need(len(queue_rows) == 12 and sum(len(r["unresolved_fields"]) for r in queue_rows) == 31 and
         {r["stable_id"] for r in queue_rows} == all_current_holds, "All 12 rows/31 fields must be preserved")
    need(sum(f["fronts"] for f in frame_metadata if f["held_rows"]) == 249, "Held whole-photo proposal census differs")
    complete = R52 + "/complete-candidates/labels/frame_0001.txt"
    need(sha(repo_bytes(root, complete)) == audit["why_315_remain_outside"]["complete_frame_0001"]["label_sha256"] ==
         next(f["proposal_sha256"] for f in frame_metadata if f["image_id"] == "frame_0001"), "Complete context labels differ")
    queue = {"schema": "real-data-review-queue-r130-v1", "date": "2026-12-24", "status": "read_only_held_unchanged",
        "selection": "All six locally reviewed unused held photographs and all their 12 current held identities; frame_0001 is annotation-complete untrained context. No current DEV prediction mining.",
        "upstream_repository": audit["repository"], "upstream_commit": UPSTREAM,
        "sources": {AUDIT: sha(audit_bytes), R52 + "/manifest.json": sha(manifest_bytes),
                    R52 + "/audit-ledger.json": sha(ledger_bytes), R47: sha(question_bytes)},
        "counts": {"original_jpegs": 7, "held_photographs": 6, "held_rows": 12, "held_fields": 31,
                   "held_photo_proposed_fronts": 249, "annotation_complete_untrained_context_fronts": 43},
        "corner_contract": "Known=2; unknown=(0,0,0), has no plotted location. Exact source tokens retained; no hidden extent or corner is inferred.",
        "whole_photo_gate": "All six photographs remain held. Do not delete an unresolved row and use its occupied pixels as background.",
        "human_review_performed": False, "labels_changed": False, "holds_cleared": 0,
        "training_split_assigned": False, "model_loads": 0, "model_forwards": 0,
        "frames": frame_metadata, "rows": queue_rows,
        "verification": {"all_original_sha256_verified": True, "r52_manifest_ledger_and_proposal_bytes_verified": True,
            "all_12_current_held_identities_and_31_fields_exact": True, "stable_source_output_row_mapping_verified": True,
            "all_unknown_corner_tokens_preserved": True, "context_complete_label_hash_verified": True}}
    return queue, frames, images


def font(size):
    return ImageFont.truetype(str(FONT), size)


def paragraph(draw, xy, text, width=110, size=20, color=INK):
    x, y = xy
    for line in textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False):
        draw.text((x, y), line, font=font(size), fill=color)
        y += size + 7
    return y


def overlay(image, rows, crop=(0, 0, 1280, 720), scale=1, selected=None):
    result = image.crop(crop).resize(((crop[2] - crop[0]) * scale, (crop[3] - crop[1]) * scale), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(result)
    for row in rows:
        box, _ = geometry(row["after_line"])
        if box[2] < crop[0] or box[0] > crop[2] or box[3] < crop[1] or box[1] > crop[3]:
            continue
        tr = lambda x, y: ((x - crop[0]) * scale, (y - crop[1]) * scale)
        focus = row["stable_id"] == selected if selected else bool(row["unresolved_fields"])
        draw.rectangle((*tr(*box[:2]), *tr(*box[2:])), outline=ORANGE if focus else BLUE, width=3 if focus else 1)
        for corner in corners(row["after_line"]):
            if corner["visibility"]:
                x, y = tr(*corner["xy_original_px"])
                radius = 4 if focus else 2
                draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=LEFT if corner["side"] == "left" else RIGHT,
                             outline="black", width=1)
        if focus and selected is None:
            x, y = tr(box[0], box[1])
            label = f"S{row['source_row']:03d}/O{row['output_row']:03d}"
            y = max(1, y - 19)
            draw.rectangle((x, y, x + 112, y + 18), fill="#102330")
            draw.text((x + 2, y), label, font=font(13), fill=ORANGE)
    return result


def row_card(row, frame, image):
    crop = row["context_crop_xyxy_original_px"]
    scale = min(3, 600 // (crop[2] - crop[0]), 360 // (crop[3] - crop[1]))
    need(scale >= 1, "Review crop exceeds card")
    raw = image.crop(crop).resize(((crop[2]-crop[0])*scale, (crop[3]-crop[1])*scale), Image.Resampling.NEAREST)
    marked = overlay(image, frame["rows"], crop, scale, row["stable_id"])
    canvas = Image.new("RGB", (1320, 650), "#f8fafc")
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 18), row["stable_id"] + f"  |  source {row['source_row']:03d} / output {row['output_row']:03d}", font=font(25), fill=INK)
    y = paragraph(draw, (24, 59), "HELD: " + ", ".join(row["unresolved_fields"]), 116, 19)
    y = paragraph(draw, (24, y + 4), row["held_question_verbatim"], 108, 20)
    top = max(160, y + 40)
    for x, title, panel in ((24, "Original pixels", raw), (688, "Current R52 proposal + surrounding labels", marked)):
        draw.text((x, top - 30), title, font=font(19), fill=INK)
        canvas.paste(panel, (x, top))
    footer = top + raw.height + 15
    paragraph(draw, (24, footer), f"Original crop {crop}; {scale}x nearest-neighbor enlargement. Enlargement adds no detail.", 125, 17)
    status = []
    for c in row["corner_slots"]:
        if c["visibility"]:
            status.append(f"{c['side']}: known v=2, ({c['xy_original_px'][0]:.3f}, {c['xy_original_px'][1]:.3f}) px")
        else:
            status.append(c["side"] + ": unknown (0,0,0), not drawn")
    paragraph(draw, (24, footer + 28), " | ".join(status), 125, 17)
    paragraph(draw, (24, footer + 56), "Orange: held target; blue: other proposals; cyan/magenta: known left/right corners. No hidden geometry inferred.", 133, 16)
    return canvas.crop((0, 0, 1320, min(650, footer + 91)))


def data_uri(path, mime="image/png"):
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode()


def build_packet(root, queue, frames, images, image_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    esc = html.escape
    nav = " ".join(f'<a href="#{r["stable_id"].replace(":", "-")}">{r["stable_id"]}</a>' for r in queue["rows"])
    parts = ["<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>R130 real cassette review — 12 held identities</title><style>body{font:17px/1.5 system-ui,sans-serif;color:#172634;background:#f1f5f9;margin:0}main{max-width:1320px;margin:auto;padding:24px}h1,h2,h3{line-height:1.2}section,article{background:white;border:1px solid #dce4ec;border-radius:12px;margin:22px 0;padding:22px}img{max-width:100%;height:auto}code,pre{font-size:14px;overflow-wrap:anywhere}pre{white-space:pre-wrap}nav a{display:inline-block;margin:5px 10px 5px 0;color:#165c9b}summary{cursor:pointer;padding:10px;background:#edf3f8}table{border-collapse:collapse;width:100%;font-size:15px}td,th{text-align:left;padding:8px;border-bottom:1px solid #ddd}.held{color:#925000;font-weight:700}.notice{background:#fff1d9;padding:16px;border-left:5px solid #e38c10}details{margin:12px 0}.scroll{overflow:auto}.native{width:1280px;max-width:none}.small{font-size:14px;color:#526372}@media print{section,article{break-inside:avoid}nav{display:none}}</style><main>",
        "<h1>Real cassette review: twelve held identities</h1><p>Seven original photographs from the existing upstream pool. Six photographs retain all <strong>12 held rows / 31 unresolved fields</strong>; frame_0001 is annotation-complete, untrained context.</p>",
        "<p class='notice'>Read-only review packet. These are current annotation proposals, not detector predictions or new ground truth. No labels or holds have been changed. The historical review was agent-assisted, without independent human adjudication. All six held photographs remain ineligible for complete-photo training export.</p>",
        "<p>Review the original pixels and the exact competing interpretation. For each stable ID, resolve only what the visible material supports or retain the hold. Unknown corners stay (0,0,0). A review response should name the stable ID and affected field; this packet has no editing or save controls.</p>",
        "<p class='small'>Coordinates are original 1280×720 pixels, x right / y down. Orange = held proposal; blue = surrounding current proposals; cyan / magenta = known left / right corners. Unknown slots have no plotted location. Crops use nearest-neighbor enlargement; no enhancement or generated imagery is used.</p><nav>" + nav + "</nav>"]
    files = []
    for meta in queue["frames"]:
        identity, frame = meta["image_id"], frames[meta["image_id"]]
        overview = output / (identity + "-current.png")
        overlay(images[identity], frame["rows"]).save(overview)
        files.append(overview)
        title = "Annotation-complete, untrained context" if meta["annotation_complete"] else f"HELD — {meta['held_rows']} rows / {meta['held_fields']} fields"
        parts += [f'<section id="{identity}"><h2>{identity}: {title}</h2>',
            f'<p>{meta["fronts"]} current proposals; known-corner cohorts 0 / 1 / 2 = {meta["known_corner_counts"]["0"]} / {meta["known_corner_counts"]["1"]} / {meta["known_corner_counts"]["2"]}. Training split remains unassigned.</p>',
            '<p class="small">Full-frame current proposal overlay. Expand the original below to inspect source pixels without annotations.</p>',
            f'<img src="{data_uri(overview)}" alt="{identity} current R52 proposals">',
            '<details><summary>Full original JPEG — unannotated, native 1280×720 pixels</summary><div class="scroll">',
            f'<img class="native" src="{data_uri(image_dir / (identity + ".jpg"), "image/jpeg")}" alt="{identity} original photograph"></div></details>']
        if meta["annotation_complete"]:
            parts.append('<p>frame_0001 has 43 annotation-complete proposals, including two one-known-corner fronts. Its final xmin hold was resolved historically in R48. This status does not mean independent human sign-off, a TRAIN assignment, or a measured benefit from adding this photograph.</p>')
        for row in (r for r in queue["rows"] if r["image_id"] == identity):
            slug = row["stable_id"].replace(":", "-")
            card = output / (slug + ".png")
            row_card(row, frame, images[identity]).save(card)
            files.append(card)
            parts += [f'<article id="{slug}"><h3>{row["stable_id"]}</h3>',
                f'<p class="held">Unresolved fields: {esc(", ".join(row["unresolved_fields"]))}</p>',
                f'<p><strong>Exact recorded competing interpretation:</strong> {esc(row["held_question_verbatim"])}</p>',
                f'<img src="{data_uri(card)}" alt="Original and current proposal crop for {row["stable_id"]}">',
                '<details><summary>Exact current row, corner slots and inherited hold record</summary>',
                f'<p>Source row {row["source_row"]}; current output row {row["output_row"]}. Stable identity is kept separate from TXT position.</p>',
                '<pre>' + esc(row["after_line"]) + '</pre>',
                '<pre>' + esc(json.dumps(row["corner_slots"], indent=2)) + '</pre>',
                '<p>' + esc(row["r52_ledger_record"]["reason"]) + '</p></details></article>']
        parts.append('</section>')
    parts += ['<section><h2>Scope and provenance</h2><p>This is the complete queue of existing holds, not a random sample of the 315 unused frames. These frames are not certified independent capture sessions or an independent test set. No model is loaded, no forward pass is run, and no training/evaluation claim is made.</p>',
        f'<p>Upstream grasp-vision commit: <code>{UPSTREAM}</code>. Local current proposal release: R52; historical question text: R47. All seven original JPEG hashes, the R52 manifest/ledger, all seven proposal files, stable identities and the frame_0001 complete-label file were checked.</p>',
        '<details><summary>Exact queue and source hashes</summary><pre>' + esc(encoded(queue).decode()) + '</pre></details></section></main></html>']
    packet = output / "cassette_real_review_r130.html"
    packet.write_text("\n".join(parts), encoding="utf-8")
    files.append(packet)
    receipt = {"schema": "real-review-packet-r130-render-v1", "builder_sha256": sha(Path(__file__).read_bytes()),
        "queue_sha256": sha(encoded(queue)), "pillow": PILLOW_VERSION, "font_sha256": sha(FONT.read_bytes()),
        "display": "Original JPEG decoding; integer nearest-neighbor crop enlargement; existing labels only.",
        "files": {p.name: {"sha256": sha(p.read_bytes()), "bytes": p.stat().st_size} for p in files}}
    (output / "packet-manifest.json").write_bytes(encoded(receipt))
    return receipt


def note(queue):
    lines = ["# R130: bounded real-data review packet", "", "All **12 current held identities / 31 unresolved fields across six unused real photographs** are preserved. `frame_0001` supplies annotation-complete, untrained context (43 fronts). The six held photographs contain 249 provisional fronts. No label, corner, hold, split or model is changed.", "", "The source is the pinned `grasp-vision` commit `" + UPSTREAM + "`. The seven JPEG SHA-256 identities come from [the upstream audit](../upstream-data-r130/audit.json). [queue.json](queue.json) preserves exact R52 source/output row mappings, current TXT lines, all unresolved fields, full inherited R52 ledger records and the exact historical competing interpretations from R47.", "", "| Stable identity | Source / output row | Unresolved fields |", "| --- | --- | --- |"]
    for row in queue["rows"]:
        lines.append(f"| `{row['stable_id']}` | {row['source_row']} / {row['output_row']} | {', '.join(row['unresolved_fields'])} |")
    lines += ["", "The self-contained `cassette_real_review_r130.html` contains full-frame current proposals, expandable unannotated original JPEGs, and every held raw/overlay crop. PNG cards and a hash-bound rendering manifest accompany it. Known left/right corners are cyan/magenta; unknown `(0,0,0)` slots have no plotted location. Crops only use nearest-neighbor enlargement; visible pixel information is not enhanced or completed.", "", "The historical review was agent-assisted without independent human adjudication. Annotation-complete status for `frame_0001` is not a training split assignment. All six held photographs retain their whole-photo hold; omitting unresolved occupied rows would not make the remainder qualified training data. This queue is a census of the existing holds, not a random sample or evidence of independent capture sessions.", "", "## Reproduce", "", "```bash", "python scripts/build_real_review_r130.py --images /path/to/upstream-r130 \\", "  --output /path/to/real-review-r130 --download", "```", "", "`--download` retrieves only the seven named JPEGs from the immutable upstream commit and verifies their audited SHA-256 hashes. Omit it when verified images already exist. The builder verifies the pinned R52 manifest/ledger, every proposal TXT and row mapping, all 12 holds/31 fields, unknown-corner encoding and the complete context label. In a sparse checkout, missing tracked text inputs are read with `git show`; no checkout pattern or historical label is changed. The repository receives only this note and the compact queue, while rendered artifacts go to the specified output directory.", "", "No detector, optimizer, synthetic occlusion, annotation editor or automatic hold resolution is part of this packet.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--queue-dir", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    need(not output.is_relative_to(root), "Rendered images must stay outside the source repository")
    need(FONT.is_file(), "The recorded DejaVuSans renderer font is required")
    queue, frames, images = load_queue(root, args.images.resolve(), args.download)
    queue_dir = args.queue_dir or root / "docs/thesis/evidence/real-review-r130"
    queue_dir.mkdir(parents=True, exist_ok=True)
    (queue_dir / "queue.json").write_bytes(encoded(queue))
    (queue_dir / "note.md").write_text(note(queue), encoding="utf-8")
    receipt = build_packet(root, queue, frames, images, args.images.resolve(), output)
    print(json.dumps({"held_rows": 12, "held_fields": 31, "original_jpegs": 7,
        "rendered_files": len(receipt["files"]), "html": str(output / "cassette_real_review_r130.html"),
        "labels_changed": False, "holds_cleared": 0}, indent=2))


if __name__ == "__main__":
    main()
