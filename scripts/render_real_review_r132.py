#!/usr/bin/env python3
"""Render the six R132 review working copies as a read-only, standalone HTML file."""

import argparse
import base64
import hashlib
import html
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from evaluate_pose import parse_pose_labels
from verify_pose_candidate import check_geometry

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/thesis/evidence"
REVIEW = EVIDENCE / "real-review-r132"
IDS = ("frame_0035", "frame_0107", "frame_0166", "frame_0223", "frame_0287", "frame_0356")
SELECTION_SHA256 = "82ff050b06a87056afaba9681555d094c04eb37253fb424b0e2f2923c23812dd"
FOCUS = {"frame_0223": (32, 33, 35, 36, 37), "frame_0287": (34, 39, 40), "frame_0356": (24,)}
esc = html.escape


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bound(path, expected):
    raw = path.read_bytes()
    require(sha(raw) == expected, f"SHA-256 mismatch: {path}")
    return raw


def number(value):
    return f"{value:.9f}".rstrip("0").rstrip(".")


def data_image(raw):
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


def box_svg(obj, label=None):
    x1, y1, x2, y2 = obj["bbox_xyxy"]
    parts = [f'<rect x="{number(x1)}" y="{number(y1)}" width="{number(x2-x1)}" '
             f'height="{number(y2-y1)}"/>']
    if label is not None:
        parts.append(f'<text x="{number(x1+2)}" y="{number(y1-4 if y1 >= 16 else y1+13)}">{esc(label)}</text>')
    for index, (x, y, visible) in enumerate(obj["keypoints"]):
        if visible:
            parts.append(f'<circle class="point-{index}" cx="{number(x)}" cy="{number(y)}" r="2.5"/>')
    return "".join(parts)


def crop_bounds(before, after):
    boxes = [before["bbox_xyxy"]] + ([after["bbox_xyxy"]] if after else [])
    left, top = min(b[0] for b in boxes), min(b[1] for b in boxes)
    right, bottom = max(b[2] for b in boxes), max(b[3] for b in boxes)
    width, height = max(240, right-left+60), max(130, bottom-top+70)
    width, height = min(1280, math.ceil(width)), min(720, math.ceil(height))
    left = max(0, min(1280-width, math.floor((left+right-width)/2)))
    top = max(0, min(720-height, math.floor((top+bottom-height)/2)))
    return [left, top, width, height]


def figure(image_id, bounds=None, row=None, before=None, after=None):
    view = bounds or [0, 0, 1280, 720]
    label = image_id + (f", source row {row}" if row else ", whole original photograph")
    highlight = ""
    if row is not None:
        highlight = ('<g class="source-overlay focus">' + box_svg(before) + '</g>')
        if after is not None:
            highlight += '<g class="working-overlay focus">' + box_svg(after) + '</g>'
    return (f'<svg class="photo{ " crop" if bounds else ""}" viewBox="{" ".join(map(str, view))}" '
            f'role="img" aria-label="{esc(label)}">'
            f'<title>{esc(label)}; use the overlay selector to compare labels</title>'
            f'<use href="#photo-{image_id}"/>'
            f'<g class="source-overlay"><use href="#source-{image_id}"/></g>'
            f'<g class="working-overlay"><use href="#working-{image_id}"/></g>'
            f'{highlight}</svg>')


def load_inputs(images, ledger_path, candidates):
    selection_raw = (EVIDENCE / "real-sample-r131/selection.json").read_bytes()
    require(sha(selection_raw) == SELECTION_SHA256, "R131 selection SHA-256 mismatch")
    selection = json.loads(selection_raw)
    require(tuple(item["image_id"] for item in selection["selected"]) == IDS, "Unexpected source sample")
    ledger_raw = ledger_path.read_bytes()
    ledger = json.loads(ledger_raw)
    require(ledger.get("selection_sha256") == SELECTION_SHA256, "Ledger/selection binding differs")
    records = ledger["images"]
    require(len(records) == 6 and {r["image_id"] for r in records} == set(IDS), "Expected six review records")
    by_id = {r["image_id"]: r for r in records}
    loaded = []
    for source in selection["selected"]:
        image_id = source["image_id"]
        item = by_id[image_id]
        require(item["training_admission"] is False, f"Unexpected TRAIN admission: {image_id}")
        require(item["image_sha256"] == source["image_sha256"] and
                item["source_label_sha256"] == source["source_label_sha256"], f"Source binding differs: {image_id}")
        image = bound(images / (image_id + ".jpg"), source["image_sha256"])
        source_raw = bound(images / (image_id + ".txt"), source["source_label_sha256"])
        candidate_raw = bound(candidates / (image_id + ".txt"), item["candidate_label_sha256"])
        source_lines, candidate_lines = source_raw.decode().splitlines(), candidate_raw.decode().splitlines()
        old = parse_pose_labels(source_raw.decode(), 1280, 720, image_id + ":source")
        new = parse_pose_labels(candidate_raw.decode(), 1280, 720, image_id + ":working")
        check_geometry(old, 1280, 720, image_id + ":source")
        check_geometry(new, 1280, 720, image_id + ":working")
        require(len(old) == len(source_lines) == item["source_rows"] and
                len(new) == len(candidate_lines) == item["candidate_rows"], f"Row counts differ: {image_id}")
        rows = item["rows"]
        require(len(rows) == len(old) and {r["source_row"] for r in rows} == set(range(1, len(old)+1)),
                f"Incomplete source-row ledger: {image_id}")
        outputs = []
        for row in rows:
            require(row["before_line"] == source_lines[row["source_row"]-1], f"Before-line differs: {image_id}")
            if row["action"] == "remove":
                require(row["output_row"] is None and row["after_line"] is None, f"Removed row retained: {image_id}")
            else:
                target = row["output_row"]
                require(row["action"] in ("keep", "amend", "hold") and type(target) is int and 1 <= target <= len(new),
                        f"Invalid working-row mapping: {image_id}")
                require(row["after_line"] == candidate_lines[target-1], f"After-line differs: {image_id}")
                outputs.append(target)
        require(sorted(outputs) == list(range(1, len(new)+1)), f"Working rows not covered exactly once: {image_id}")
        loaded.append({"record": item, "original": image, "source": old, "working": new})
    shape = EVIDENCE / "front-shape-r131"
    shape_meta = json.loads((shape / "provenance.json").read_bytes())
    trace_raw = (EVIDENCE / "shape-trace-r132/trace.json").read_bytes()
    trace = json.loads(trace_raw)
    require(trace["screenshot_sha256"] == shape_meta["sha256"] and trace["source_image_id"] == "new_000080"
            and trace["matching_review_asset"] == "C01-proposed-review.png" and trace["row_8_changed_by_C01"] is False,
            "Cyan-trace identity differs")
    screenshot = bound(shape / shape_meta["retained_file"], trace["screenshot_sha256"])
    return loaded, ledger_raw, trace, trace_raw, screenshot


STYLE = """
:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f1f4f5;color:#17313a;font:16px/1.55 system-ui,sans-serif}
main{max-width:1160px;margin:auto;padding:22px}header,article,section{background:white;border:1px solid #dbe4e8;border-radius:12px;padding:23px;margin:0 0 22px}
h1,h2,h3{line-height:1.2;margin:0 0 14px}h1{font-size:clamp(28px,5vw,42px)}h2{font-size:25px}h3{font-size:19px}p{margin:12px 0}
a{color:#166581}.quiet,figcaption{font-size:14px;color:#506a75}.eyebrow{font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:#506a75}
.notice{background:#fff5de;border-left:4px solid #bd8330;padding:12px 16px}.status{display:inline-block;font-size:14px;font-weight:650;padding:3px 10px;border-radius:20px;background:#e6f3ee}.held{background:#ffedce;color:#785000}
nav{display:flex;flex-wrap:wrap;gap:8px 18px}.toolbar{position:sticky;top:0;z-index:2;background:#f8fbfcf5;border:1px solid #cbd9df;border-radius:9px;padding:12px 16px;margin-bottom:22px;box-shadow:0 2px 6px #18313a12}
fieldset{border:0;margin:0;padding:0;display:flex;gap:8px;align-items:center;flex-wrap:wrap}legend{font-weight:650;margin-bottom:5px}.toolbar label{cursor:pointer;padding:5px 9px;border-radius:6px;border:1px solid #cbd9df;background:#fff}.toolbar input{accent-color:#166581;margin-right:5px}.toolbar p{margin:5px 0 0;font-size:13px}
figure{margin:17px 0}.photo{display:block;width:100%;height:auto;background:#17272e;border:1px solid #d1dce0;border-radius:5px}.crop{max-height:480px}figcaption{margin-top:7px}.shape{display:block;width:100%;height:auto;border-radius:5px}
.source-overlay,.working-overlay{fill:none;stroke-width:1.2}.source-overlay{stroke:#00e1fa;color:#00e1fa}.working-overlay{stroke:#ffd166;color:#ffd166}.source-overlay rect,.working-overlay rect{vector-effect:non-scaling-stroke}
.source-overlay text,.working-overlay text{fill:currentColor;stroke:#101a20;stroke-width:2.5;paint-order:stroke;font:13px system-ui,sans-serif}.point-0{fill:#13ee84;stroke:#13292a;stroke-width:.7}.point-1{fill:#4da3ff;stroke:#13292a;stroke-width:.7}.focus rect{stroke:white;stroke-width:2.3;stroke-dasharray:5 3}.focus circle{display:none}
body[data-mode="original"] .source-overlay,body[data-mode="original"] .working-overlay,body[data-mode="source"] .working-overlay,body[data-mode="working"] .source-overlay{display:none}
.detail{border-top:1px solid #dbe4e8;padding-top:18px;margin-top:22px}.legend{display:flex;flex-wrap:wrap;gap:7px 18px;font-size:14px}.swatch{display:inline-block;width:15px;height:4px;vertical-align:middle;margin-right:5px}.cyan{background:#00a8bd}.gold{background:#b67c00}.green{background:#00a455}.blue{background:#337bdd}
details{margin:15px 0}summary{cursor:pointer;font-weight:650}pre,code{font:12px/1.5 ui-monospace,monospace;overflow-wrap:anywhere}pre{white-space:pre-wrap;background:#f2f6f7;padding:12px;border-radius:5px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;vertical-align:top;border-bottom:1px solid #dbe4e8;padding:8px}th{white-space:nowrap}ul{padding-left:21px}
@media(max-width:650px){main{padding:11px}header,article,section{padding:16px}.toolbar{padding:10px}.toolbar label{padding:5px}h2{font-size:22px}th,td{padding:6px}.quiet{font-size:13px}}
@media print{body{background:white}main{padding:0;max-width:none}.toolbar{position:static;box-shadow:none}article{break-before:page}figure,.detail{break-inside:avoid}nav{display:none}}
"""


def render(loaded, ledger_raw, trace, trace_raw, screenshot):
    ledger = json.loads(ledger_raw)
    source_count = sum(len(item["source"]) for item in loaded)
    working_count = sum(len(item["working"]) for item in loaded)
    held_count = sum(bool(item["record"]["holds"]) for item in loaded)
    definitions = []
    for item in loaded:
        record, old, new = item["record"], item["source"], item["working"]
        identity = record["image_id"]
        definitions.append(f'<image id="photo-{identity}" href="{data_image(item["original"])}" width="1280" height="720"/>')
        definitions.append(f'<g id="source-{identity}" class="source-overlay">' + "".join(box_svg(obj, f"S{i}") for i, obj in enumerate(old, 1)) + '</g>')
        definitions.append(f'<g id="working-{identity}" class="working-overlay">' + "".join(
            box_svg(new[row["output_row"]-1], f'S{row["source_row"]}') for row in record["rows"]
            if row["output_row"] is not None) + '</g>')
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1"><title>Cassette review — R132</title>',
        '<style>' + STYLE + '</style></head><body data-mode="original">',
        '<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>' + "".join(definitions) + '</defs></svg>',
        '<main><header><div class="eyebrow">Thesis annotation review · 24 December 2026 · R132</div>',
        '<h1>Six photographs, with every decision traceable</h1>',
        f'<p>{source_count} source proposals → {working_count} working rows. '
        f'{6-held_count} complete review candidates; {held_count} whole photographs remain held.</p>',
        '<p class="notice"><strong>No image is admitted to TRAIN.</strong> These are assistant-reviewed working proposals, '
        'with independent spot checks, not human-adjudicated labels or model predictions. Held photographs retain their unresolved proposals.</p>',
        '<p>Compare each exact original with its source annotations and current working copy. '
        'The labels describe the observed frontal face and actual lower physical corners. A missing corner stays unknown.</p><nav>',
        "".join(f'<a href="#{identity}">{identity}</a>' for identity in IDS),
        '<a href="#cyan-reference">Your cyan-label reference</a></nav></header>',
        '<div class="toolbar"><fieldset><legend>Overlay for the six photographs and their detail crops</legend>',
        '<label><input type="radio" name="overlay" value="original" checked>Original</label>',
        '<label><input type="radio" name="overlay" value="source">Source</label>',
        '<label><input type="radio" name="overlay" value="working">Working copy</label></fieldset>',
        '<p id="mode-status" aria-live="polite">Original pixels; annotations hidden.</p></div>',
        '<section><h2>Reading the comparison</h2><p>Every visible ID uses its original <strong>source row</strong>: '
        '<strong>S24</strong> always means source row 24, even if later rows shift in the working TXT. '
        'A removed row appears only in Source mode. White dashed bounds identify the row discussed in a detail view.</p>',
        '<div class="legend"><span><i class="swatch cyan"></i>Source boxes</span><span><i class="swatch gold"></i>Working boxes</span>'
        '<span><i class="swatch green"></i>Known lower-left corner</span><span><i class="swatch blue"></i>Known lower-right corner</span></div>',
        '<p class="quiet">Photographs are embedded once each as their exact original JPEG bytes. Detail views reuse those images with SVG viewports; '
        'no enhancement, generated pixels, or hidden-boundary reconstruction is used. Mobile reading requires no folder permission. '
        'The separate desktop editor saves working labels; this report is read-only.</p></section>']
    for item in loaded:
        record, old, new = item["record"], item["source"], item["working"]
        identity = record["image_id"]
        status = "Held — unresolved whole-photo review" if record["holds"] else "Complete review candidate — not TRAIN admitted"
        parts += [f'<article id="{identity}"><h2>{identity}</h2><span class="status{ " held" if record["holds"] else ""}">{status}</span>',
            f'<p>{len(old)} source rows → {len(new)} working rows. {record["changed_retained_rows"]} retained rows changed.</p>',
            '<figure>' + figure(identity) + '<figcaption>Whole original, 1280 × 720. Overlay mode follows the selector above.</figcaption></figure>']
        if record["holds"]:
            parts += ['<div class="notice"><strong>Remaining holds</strong><ul>']
            parts += [f'<li><strong>S{hold["source_row"]}:</strong> {esc(hold["reason"])}</li>' for hold in record["holds"]]
            parts += ['</ul></div>']
        row_map = {row["source_row"]: row for row in record["rows"]}
        for source_row in FOCUS.get(identity, ()):
            row = row_map[source_row]
            before = old[source_row-1]
            after = new[row["output_row"]-1] if row["output_row"] is not None else None
            bounds = crop_bounds(before, after)
            action = {"keep": "Retained", "amend": "Amended working proposal", "hold": "Held proposal", "remove": "Removed duplicate proposal"}[row["action"]]
            mapping = f'Working TXT row {row["output_row"]}' if after else 'No working TXT row; visible only in Source mode'
            parts += [f'<div class="detail" id="{identity}-S{source_row}"><h3>S{source_row} · {action}</h3>',
                f'<p class="quiet">{mapping}</p><p>{esc(row["reason"])}</p><figure>',
                figure(identity, bounds, source_row, before, after),
                f'<figcaption>Context view [left, top, width, height] = {bounds} in original pixels. '
                'Switch to Original to inspect material without annotation lines.</figcaption></figure>',
                '<details><summary>Exact source and working row</summary><p>Source</p>',
                f'<pre>{esc(row["before_line"])}</pre><p>Working copy</p><pre>{esc(row["after_line"] or "Removed; no replacement row.")}</pre></details></div>']
        parts += [f'<details><summary>All {len(old)} source-row decisions</summary><div class="scroll"><table>',
            '<thead><tr><th>Source</th><th>Working TXT</th><th>Decision</th><th>Reason</th></tr></thead><tbody>']
        for row in record["rows"]:
            parts.append(f'<tr><td>S{row["source_row"]}</td><td>{row["output_row"] if row["output_row"] is not None else "—"}</td>'
                         f'<td>{esc(row["action"])}</td><td>{esc(row["reason"])}</td></tr>')
        parts += ['</tbody></table></div></details><details><summary>Review scope and exact input hashes</summary>',
            f'<p>{esc(record["review_scope"])}</p>',
            '<p class="quiet">Boundary uncertainty is a reviewer estimate, not measured repeatability or subpixel physical accuracy.</p>',
            '<pre>' + esc(json.dumps({key: record[key] for key in ("image_sha256", "source_label_sha256", "candidate_label_sha256", "whole_image_status", "training_admission")}, indent=2)) + '</pre></details></article>']
    parts += ['<section id="cyan-reference"><h2>Your cyan-label reference, traced</h2>',
        '<p>The marked screenshot matches <strong>TRAIN new_000080, source row 8</strong> in our existing '
        '<strong>C01-proposed-review.png</strong>. Its cyan rectangles and numbers were drawn from saved annotations. '
        'They are not detector outputs or confidence estimates.</p>',
        f'<p>{esc(trace["interpretation"])}</p>',
        '<p>Row 8 was unchanged by C01; that fixture changed source rows 11 and 12. '
        'The marked, resized JPEG is an illustration, not a source for precise annotation coordinates. '
        'C01 remains outside recognition training.</p>',
        f'<figure><img class="shape" src="{data_image(screenshot)}" width="1536" height="742" '
        'alt="Exact user-provided orange outline over cyan annotation boxes">'
        '<figcaption>Exact original user attachment, separate from the six photographs. Its existing marks are part of the JPEG and do not toggle.</figcaption></figure>',
        f'<p class="quiet">{esc(trace["container_limit"])}</p>',
        '<details><summary>Trace evidence</summary><pre>' + esc(trace_raw.decode()) + '</pre></details></section>',
        '<section><h2>Audit record</h2><p>This report changes no label file, runs no model and reports no recognition gain. '
        f'The {6-held_count} complete candidates still need a separate versioned data-admission decision; '
        f'the {held_count} held photographs need their listed ambiguities resolved first.</p>',
        f'<p class="quiet">Ledger SHA-256: <code>{sha(ledger_raw)}</code><br>Source selection SHA-256: <code>{SELECTION_SHA256}</code></p>',
        '<details><summary>Complete review ledger JSON</summary><pre>' + esc(ledger_raw.decode()) + '</pre></details></section>',
        '</main><script>\n'
        'const messages = {original:"Original pixels; annotations hidden.", source:"Source proposals in cyan; IDs retain original source-row numbering.", working:"Working proposals in gold; held rows are provisional and no image is TRAIN admitted."};\n'
        'document.querySelectorAll("input[name=overlay]").forEach(input => input.addEventListener("change", () => {\n'
        '  if (!input.checked) return;\n'
        '  document.body.dataset.mode = input.value;\n'
        '  document.getElementById("mode-status").textContent = messages[input.value];\n'
        '}));\n</script></body></html>']
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Original six JPEGs and source TXT files")
    parser.add_argument("--ledger", type=Path, default=REVIEW / "review-ledger.json")
    parser.add_argument("--candidates", type=Path, default=REVIEW / "candidate-labels")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(args.output.suffix.lower() == ".html", "Output must use the .html extension")
    require(not args.output.resolve().is_relative_to(ROOT.resolve()), "Deliverable must be outside the Git project")
    receipt_path = args.output.with_suffix(".json")
    require(not args.output.exists() and not receipt_path.exists(), "Refusing to overwrite an existing report or receipt")
    loaded, ledger_raw, trace, trace_raw, screenshot = load_inputs(args.images, args.ledger, args.candidates)
    page = render(loaded, ledger_raw, trace, trace_raw, screenshot).encode("utf-8")
    receipt = {
        "schema": "real-review-r132-render-v1", "renderer_sha256": sha(Path(__file__).read_bytes()),
        "selection_sha256": SELECTION_SHA256, "review_ledger_sha256": sha(ledger_raw),
        "cyan_trace_sha256": sha(trace_raw), "original_jpegs_embedded_once": 6,
        "separate_user_screenshot_embedded_once": True, "source_pixels_edited": False,
        "model_forwards": 0, "training_admitted": False,
        "detail_source_rows": {key: list(value) for key, value in FOCUS.items()},
        "source_rows": sum(len(item["source"]) for item in loaded),
        "working_rows": sum(len(item["working"]) for item in loaded),
        "artifact": {"filename": args.output.name, "bytes": len(page), "sha256": sha(page)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(page)
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
