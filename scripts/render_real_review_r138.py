#!/usr/bin/env python3
"""Render the sealed R138 working review and optionally package its existing editor.

Read-only with respect to inputs. This is source/geometry verification and artifact
construction, not model execution, human adjudication, or TRAIN admission.
"""

import argparse
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import sys
import zipfile

sys.dont_write_bytecode = True
from evaluate_pose import parse_pose_labels
from prepare_real_review_r138 import apply, counts
from render_real_review_r132 import (STYLE, bound, box_svg, crop_bounds, data_image,
                                    esc, figure, number, require, sha)
from run_partial_classification_r51 import image_size
from verify_pose_candidate import check_geometry

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "docs/thesis/evidence/real-review-r138"
QUEUE = ROOT / "docs/thesis/evidence/research-direction-r137/review-queue.json"
SELECTION_SHA256 = "c5f1f21ef2b21b3703934599d22d84635ef7cb74d7eed474d1421d6b3a0237cc"
IDS = ("frame_0005", "frame_0127", "frame_0179", "frame_0226", "frame_0263", "frame_0363")
UPSTREAM = "9a6bf2432582af517d789c94eab2ac27e03a304b"
ACTIONS = {"retain": "Retained", "amend": "Amended", "hold": "Held proposal", "remove": "Removed proposal"}


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def indexed(records, label):
    require(isinstance(records, list) and len(records) == 6, f"Expected six {label} records")
    result = {record["image_id"]: record for record in records}
    require(len(result) == 6 and set(result) == set(IDS), f"Unexpected {label} identities")
    return result


def expected_summary(records):
    complete = [row for row in records if row["annotation_complete"]]
    return {
        "schema": "real-front-review-r138-summary-v1",
        "source_rows": sum(row["source_rows"] for row in records),
        "candidate_rows_including_holds": sum(row["candidate_rows"] for row in records),
        "changed_retained_rows": sum(len(row["changed_retained_rows"]) for row in records),
        "removed_rows": sum(len(row["removed_source_rows"]) for row in records),
        "source_known_corners": sum(row["source_counts"]["known_corners"] for row in records),
        "candidate_known_corners_including_holds": sum(row["candidate_counts"]["known_corners"] for row in records),
        "complete_candidate_ids": [row["image_id"] for row in complete],
        "complete_candidate_rows": sum(row["candidate_rows"] for row in complete),
        "complete_candidate_corner_groups": {
            str(i): sum(row["candidate_counts"]["known_corner_groups"][str(i)] for row in complete)
            for i in range(3)},
        "held_photo_ids": [row["image_id"] for row in records if not row["annotation_complete"]],
        "training_admitted_images": 0,
        "native_training_executed": False,
    }


def load_inputs(images, review=REVIEW):
    """Bind every source byte and replay every working row before rendering."""
    queue_raw = bound(QUEUE, SELECTION_SHA256)
    queue = json.loads(queue_raw)
    require(tuple(row["image_id"] for row in queue["selected"]) == IDS and
            queue["upstream_commit"] == UPSTREAM, "R137 queue identities or upstream revision differ")
    raw = {name: (review / name).read_bytes()
           for name in ("review-ledger.json", "summary.json", "decisions.json")}
    ledger, summary, decisions = (json.loads(raw[name]) for name in
                                  ("review-ledger.json", "summary.json", "decisions.json"))
    require(ledger["schema"] == "real-front-review-r138-v1" and
            ledger["selection_sha256"] == decisions["selection_sha256"] == SELECTION_SHA256 and
            ledger["decisions_sha256"] == sha(raw["decisions.json"]), "Review/decision/selection binding differs")
    require(ledger["source_repository"] == "an94-doll/embedding_vision" and
            ledger["source_commit"] == UPSTREAM and ledger["model_forwards"] == 0 and
            ledger["optimizer_updates"] == 0, "Review source or execution scope differs")
    by_id, decision_by_id = indexed(ledger["images"], "ledger"), indexed(decisions["images"], "decision")
    require(tuple(row["image_id"] for row in ledger["images"]) == IDS, "Ledger order differs from selection")
    expected_names = {identity + ".txt" for identity in IDS}
    for folder in ("source-labels", "candidate-labels"):
        require({path.name for path in (review / folder).glob("*.txt")} == expected_names,
                f"Unexpected {folder} inventory")
    loaded = []
    for selected in queue["selected"]:
        identity = selected["image_id"]
        record, decision = by_id[identity], decision_by_id[identity]
        require(record["training_admission"] is False and record["human_adjudication"] is False,
                f"Review/admission scope differs: {identity}")
        require(record["image_sha256"] == selected["image_sha256"] and
                record["source_label_sha256"] == selected["source_label_sha256"],
                f"Ledger/source binding differs: {identity}")
        original = bound(images / (identity + ".jpg"), selected["image_sha256"])
        require(image_size(original) == (1280, 720), f"Original dimensions differ: {identity}")
        source_raw = bound(review / "source-labels" / (identity + ".txt"), selected["source_label_sha256"])
        # The images directory may contain JPEGs alone. If raw TXT files are present,
        # authenticate those too, rather than silently using a conflicting copy.
        if (images / (identity + ".txt")).exists():
            bound(images / (identity + ".txt"), selected["source_label_sha256"])
        working_raw = bound(review / "candidate-labels" / (identity + ".txt"), record["candidate_label_sha256"])
        source_lines, working_lines = source_raw.decode("utf-8").splitlines(), working_raw.decode("utf-8").splitlines()
        old = parse_pose_labels(source_raw.decode("utf-8"), 1280, 720, identity + ":source")
        new = parse_pose_labels(working_raw.decode("utf-8"), 1280, 720, identity + ":working")
        check_geometry(old, 1280, 720, identity + ":source")
        check_geometry(new, 1280, 720, identity + ":working")
        require(len(old) == len(source_lines) == record["source_rows"] == selected["unreviewed_source_counts"]["rows"] and
                len(new) == len(working_lines) == record["candidate_rows"], f"Row counts differ: {identity}")
        require(counts(old) == record["source_counts"] and counts(new) == record["candidate_counts"] and
                counts(old)["known_corner_groups"] == selected["unreviewed_source_counts"]["known_corner_groups"],
                f"Corner census differs: {identity}")
        require(decision["reviewed_all_source_rows"] is True and not decision["additions"],
                f"Incomplete source review or unsupported addition: {identity}")
        rows = sorted(decision["rows"], key=lambda row: row["source_row"])
        require([row["source_row"] for row in rows] == list(range(1, len(old) + 1)),
                f"Source-row coverage differs: {identity}")
        rebuilt, rebuilt_rows = [], []
        for row, before_line in zip(rows, source_lines):
            action, change = row["decision"], row.get("changes", {})
            require(action in ACTIONS and (action not in ("retain", "remove") or not change),
                    f"Unsupported row decision: {identity}/S{row['source_row']}")
            after_line = None if action == "remove" else apply(before_line, change)
            if after_line is not None:
                rebuilt.append(after_line)
            rebuilt_rows.append({**row, "before_line": before_line, "after_line": after_line,
                                 "output_row": len(rebuilt) if after_line is not None else None})
        require(record["rows"] == rebuilt_rows and working_raw == ("\n".join(rebuilt) + "\n").encode("utf-8"),
                f"Decision replay or source-stable row mapping differs: {identity}")
        require(record["changed_retained_rows"] == [row["source_row"] for row in rebuilt_rows
                if row["after_line"] is not None and row["before_line"] != row["after_line"]] and
                record["removed_source_rows"] == [row["source_row"] for row in rows if row["decision"] == "remove"],
                f"Changed/removed census differs: {identity}")
        held = decision["whole_photo_status"] == "hold"
        require(decision["whole_photo_status"] in ("hold", "complete_candidate") and
                record["whole_photo_status"] == decision["whole_photo_status"] and
                record["annotation_complete"] is (not held) and
                record["holds"] == decision["whole_photo_holds"] and held == bool(record["holds"]) and
                (held or all(row["decision"] != "hold" and not row.get("holds") for row in rows)),
                f"Whole-photo hold status differs: {identity}")
        require(record["whole_photo_omission_review"] == decision["whole_photo_omission_review"],
                f"Whole-photo review scope differs: {identity}")
        loaded.append({"record": record, "original": original, "source_raw": source_raw,
                       "working_raw": working_raw, "source": old, "working": new})
    require(summary == expected_summary([item["record"] for item in loaded]), "Summary differs from verified row ledger")
    return {"loaded": loaded, "ledger": ledger, "summary": summary, "queue": queue,
            "raw": {**raw, "source-selection.json": queue_raw}}


def hold_description(hold):
    if isinstance(hold, str):
        return hold
    require(isinstance(hold, dict), "Unsupported hold description")
    prefix = f"S{hold['source_row']}: " if hold.get("source_row") is not None else ""
    return prefix + str(hold.get("reason", hold.get("question", json.dumps(hold, sort_keys=True))))


def coordinates(obj):
    if obj is None:
        return "No working row"
    box = ", ".join(number(value) for value in obj["bbox_xyxy"])
    points = []
    for slot, (x, y, visible) in zip(("Left", "Right"), obj["keypoints"]):
        points.append(slot + (f": ({number(x)}, {number(y)}), known" if visible else ": unknown (0 0 0)"))
    return "Box [x1, y1, x2, y2]: [" + box + "]\n" + "\n".join(points)


EXTRA_STYLE = """
.row-detail{border:1px solid #dbe4e8;border-radius:8px;padding:12px 14px;margin:10px 0}
.row-detail>summary{display:list-item}.row-detail[open]>summary{margin-bottom:12px}
.comparison{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.comparison>div{min-width:0}.comparison h4{margin:8px 0}.comparison pre{margin:7px 0}
.small-status{font-size:12px;font-weight:500;margin-left:8px}.hashes{word-break:break-all}
.table-wrap{overflow:auto}.table-wrap:focus{outline:2px solid #166581}
@media(max-width:650px){.comparison{grid-template-columns:1fr}.row-detail{padding:10px}.crop{max-height:none}}
"""


def render(context):
    loaded, summary, ledger = context["loaded"], context["summary"], context["ledger"]
    definitions = []
    for item in loaded:
        record, identity = item["record"], item["record"]["image_id"]
        definitions += [f'<image id="photo-{identity}" href="{data_image(item["original"])}" width="1280" height="720"/>',
                        f'<g id="source-{identity}" class="source-overlay">' + "".join(
                            box_svg(obj, f"S{index}") for index, obj in enumerate(item["source"], 1)) + "</g>",
                        f'<g id="working-{identity}" class="working-overlay">' + "".join(
                            box_svg(item["working"][row["output_row"] - 1], f'S{row["source_row"]}')
                            for row in record["rows"] if row["output_row"] is not None) + "</g>"]
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width,initial-scale=1"><title>Cassette review — R138</title>',
             '<style>' + STYLE + EXTRA_STYLE + '</style></head><body data-mode="original">',
             '<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>' + "".join(definitions) + '</defs></svg>',
             '<main><header><div class="eyebrow">Cassette annotation review · R138 · ' + esc(ledger["date"]) + '</div>',
             '<h1>Six photographs, every source row preserved in the record</h1>',
             f'<p>{summary["source_rows"]} source proposals → {summary["candidate_rows_including_holds"]} working rows, including holds. '
             f'{summary["changed_retained_rows"]} retained rows changed; {summary["removed_rows"]} source rows removed.</p>',
             '<p class="notice"><strong>These are review working copies. No photograph is TRAIN admitted.</strong> '
             'A held photograph retains unresolved occupied material. Saving or packaging a label does not resolve its hold.</p>',
             '<p>Compare the exact originals with source annotations and reviewed working proposals. '
             'Boxes follow visible frontal material; points mark physical lower junctions. An unlocatable corner remains unknown.</p>',
             '<nav aria-label="Photographs">' + "".join(f'<a href="#{identity}">{identity}</a>' for identity in IDS) + '</nav></header>',
             '<div class="toolbar"><fieldset><legend>View photographs and detail crops</legend>',
             '<label><input type="radio" name="overlay" value="original" checked>Original</label>',
             '<label><input type="radio" name="overlay" value="source">Source</label>',
             '<label><input type="radio" name="overlay" value="working">Working copy</label></fieldset>',
             '<p id="mode-status" aria-live="polite">Original pixels; annotations hidden.</p></div>',
             '<noscript><p class="notice">JavaScript is disabled: original images and all written comparisons remain readable; '
             'the overlay selector needs JavaScript.</p></noscript>',
             '<section><h2>Review outcome</h2>',
             f'<p>{len(summary["complete_candidate_ids"])} complete review candidates and {len(summary["held_photo_ids"])} held photographs. '
             f'The complete candidates contain {summary["complete_candidate_rows"]} proposed fronts.</p>',
             '<div class="table-wrap" tabindex="0" role="region" aria-label="Photo review counts"><table><thead><tr>',
             '<th>Photograph</th><th>Status</th><th>Source → working rows</th><th>Working corners: two / one / none</th>',
             '</tr></thead><tbody>']
    for item in loaded:
        record = item["record"]
        groups = record["candidate_counts"]["known_corner_groups"]
        status = "Held" if record["holds"] else "Complete candidate"
        parts.append(f'<tr><td><a href="#{record["image_id"]}">{record["image_id"]}</a></td><td>{status}</td>'
                     f'<td>{record["source_rows"]} → {record["candidate_rows"]}</td>'
                     f'<td>{groups["2"]} / {groups["1"]} / {groups["0"]}</td></tr>')
    parts += ['</tbody></table></div>',
              f'<p>Known corner flags: {summary["source_known_corners"]} in source proposals → '
              f'{summary["candidate_known_corners_including_holds"]} in working files, including held rows.</p>',
              '<p class="quiet">These are annotation counts, not recognition results or accepted training counts. '
              'Corner availability does not measure the percentage of a cassette that is occluded.</p>',
              '<h3>Reading the overlays</h3><p><strong>S24 always means source row 24.</strong> Working TXT rows may shift after a removal. '
              'Every row below gives both identities, exact text and original-pixel coordinates.</p>',
              '<div class="legend"><span><i class="swatch cyan"></i>Source box</span><span><i class="swatch gold"></i>Working box</span>'
              '<span><i class="swatch green"></i>Known lower-left corner</span><span><i class="swatch blue"></i>Known lower-right corner</span></div>',
              '<p class="quiet">Each original JPEG is embedded once without re-encoding. SVG detail viewports reuse it. '
              'A dashed white box highlights the selected row. This report is read-only; the optional ZIP includes the existing desktop editor.</p></section>']
    for item in loaded:
        record, old, new = item["record"], item["source"], item["working"]
        identity = record["image_id"]
        status = "Held — unresolved whole photograph" if record["holds"] else "Complete review candidate — not TRAIN admitted"
        parts += [f'<article id="{identity}"><h2>{identity}</h2><span class="status{ " held" if record["holds"] else ""}">{status}</span>',
                  f'<p>{len(old)} source rows → {len(new)} working rows; {len(record["changed_retained_rows"])} retained rows changed.</p>',
                  '<figure>' + figure(identity) + '<figcaption>Exact original, 1280 × 720. The selector controls this image and every detail crop.</figcaption></figure>']
        if record["holds"]:
            parts += ['<div class="notice"><strong>Unresolved occupied material</strong><ul>',
                      *["<li>" + esc(hold_description(hold)) + "</li>" for hold in record["holds"]],
                      '</ul><p>These holds apply to the whole photograph. Removing uncertain occupied rows would teach those regions as background.</p></div>']
        parts += ['<p class="quiet">Expand a source row to inspect its original pixels, coordinate changes and exact TXT lines.</p>']
        for row in record["rows"]:
            source_row, output_row = row["source_row"], row["output_row"]
            before, after = old[source_row - 1], new[output_row - 1] if output_row is not None else None
            mapping = f"Working TXT row {output_row}" if after is not None else "No working TXT row"
            parts += [f'<details class="row-detail" id="{identity}-S{source_row}"><summary>S{source_row} · {ACTIONS[row["decision"]]}'
                      f'<span class="small-status">{mapping}</span></summary>',
                      '<p>' + esc(row["reason"]) + '</p>']
            if row.get("holds"):
                parts += ['<div class="notice"><strong>Row hold</strong><ul>',
                          *["<li>" + esc(hold_description(hold)) + "</li>" for hold in row["holds"]], '</ul></div>']
            bounds = crop_bounds(before, after)
            parts += ['<figure>' + figure(identity, bounds, source_row, before, after),
                      '<figcaption>Context viewport [left, top, width, height] = ' + esc(str(bounds)) +
                      '. Original mode removes annotation lines; removed rows have no working overlay.</figcaption></figure>',
                      '<div class="comparison"><div><h4>Source proposal</h4><pre>' + esc(coordinates(before)) + '</pre><pre>' +
                      esc(row["before_line"]) + '</pre></div><div><h4>Working proposal</h4><pre>' + esc(coordinates(after)) +
                      '</pre><pre>' + esc(row["after_line"] if row["after_line"] is not None else "Removed; no replacement row.") + '</pre></div></div>',
                      '<p class="quiet">Coordinates refer to original pixels. Unknown physical corners are stored as 0 0 0. '
                      'The exact normalized TXT lines above remain authoritative for serialization.</p>']
            if row.get("nominal_boundary_uncertainty_px") is not None:
                parts.append('<p class="quiet">Nominal boundary uncertainty: ' + esc(str(row["nominal_boundary_uncertainty_px"])) +
                             ' pixels. This reviewer estimate is not measured repeatability or a geometry-validation tolerance.</p>')
            parts.append('</details>')
        parts += ['<details><summary>Whole-photo review and exact identities</summary><p>' + esc(record["whole_photo_omission_review"]) + '</p>',
                  '<pre class="hashes">' + esc(json.dumps({key: record[key] for key in
                  ("image_sha256", "source_label_sha256", "candidate_label_sha256", "whole_photo_status", "training_admission", "human_adjudication")}, indent=2)) + '</pre></details></article>']
    parts += ['<section><h2>Scope and audit</h2><p>This review changes no current TRAIN or DEV input, runs no model and reports no recognition gain. '
              'Complete candidates require a separate fixed data treatment; held photographs first need their listed ownership questions resolved.</p>',
              '<p>Original-pixel review and independent spot checks support these working decisions. They are not human adjudication or an inter-reviewer repeatability study. '
              'Mechanical checks validate source bytes, row replay and geometry; they cannot decide physical ownership.</p>',
              '<p class="quiet hashes">R137 queue SHA-256: <code>' + SELECTION_SHA256 + '</code><br>Review ledger SHA-256: <code>' +
              sha(context["raw"]["review-ledger.json"]) + '</code></p>',
              '<details><summary>Verified summary JSON</summary><pre>' + esc(context["raw"]["summary.json"].decode("utf-8")) + '</pre></details>',
              '<details><summary>Complete source-row ledger JSON</summary><pre>' + esc(context["raw"]["review-ledger.json"].decode("utf-8")) + '</pre></details></section>',
              '</main><script>\n'
              'const messages = {original:"Original pixels; annotations hidden.", source:"Source proposals in cyan; S numbers retain source-row identities.", working:"Working proposals in gold; held rows remain provisional and no photograph is TRAIN admitted."};\n'
              'document.querySelectorAll("input[name=overlay]").forEach(input => input.addEventListener("change", () => {\n'
              '  if (!input.checked || !(input.value in messages)) return;\n'
              '  document.body.dataset.mode = input.value;\n'
              '  document.getElementById("mode-status").textContent = messages[input.value];\n'
              '}));\n</script></body></html>']
    page = "\n".join(parts).encode("utf-8")
    require(page.count(b"data:image/jpeg;base64,") == 6 and
            all(page.count(data_image(item["original"]).encode("ascii")) == 1 for item in loaded),
            "Original JPEGs must be embedded exactly once each")
    return page


class EditorResources(HTMLParser):
    """The existing editor is inline; fail if packaging would miss a new asset."""
    def __init__(self):
        super().__init__()
        self.resources = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag in ("script", "img", "iframe", "source") and values.get("src"):
            self.resources.append(values["src"])
        if tag == "link" and values.get("href"):
            self.resources.append(values["href"])


def pack_readme(context):
    rows = [f"| {item['record']['image_id']} | {item['record']['whole_photo_status']} | " +
            (", ".join("S" + str(row["source_row"]) for row in item["record"]["rows"] if row.get("holds")) or "See ledger") + " |"
            for item in context["loaded"]]
    return ("""# Cassette review working copy — R138

All six photographs and label files are unassigned review working copies.
**No photograph in this ZIP is TRAIN admitted.** Held files preserve unresolved
occupied material. Saving a label does not clear a hold or approve training use.

## Review status at packaging

| Photograph | Status | Source rows with recorded holds |
| --- | --- | --- |
""" + "\n".join(rows) + """

Read `review-ledger.json` for the full whole-photo and row-level hold descriptions.

## Read and edit

1. Extract the ZIP into a new folder and retain the downloaded ZIP as the frozen copy.
2. Open `review-report.html` to read originals, source and working overlays. It is
   read-only and needs no folder permission. Its S numbers always refer to source
   rows. The ledger maps them to current working TXT row numbers.
3. To edit, open the included existing `index.html` in desktop Chrome or Edge.
   If local-file directory access is unavailable, run
   `python3 -m http.server 8000 --bind 127.0.0.1` in the extracted folder and open
   `http://localhost:8000/`. The editor is self-contained; no packages or account
   are required. Actual browser folder permissions depend on your browser.
4. Click **Open data folder**, choose this extracted folder containing `images/`
   and `labels/`, and allow access to this working copy. Choose a `review/` image.
   Uncheck **Show annotations** to inspect original pixels.
5. Edit the observed front envelope and actual physical lower corners. Use
   **Left missing** / **Right missing** for an unlocatable corner: it must remain
   `0 0 0`. Do not reconstruct hidden corners or extents from physical cassette size.
   One identifiable visible front is one row, even with both corners unknown.
6. **Undo** reverses an edit. **Save label** writes the complete working TXT to
   `labels/review/<image>.txt`. **Save & Next** saves before moving on. Apply or
   reset pending text before saving or editing graphically.

The editor numbers the current TXT rows. After insertions/removals those numbers
can change. Its saved edits do not update the frozen report, ledger, decisions,
summary, source labels or manifest. Preserve the original ZIP and record a new
versioned review before relying on edited labels for training.

## Contents and exact identities

- `images/review/`: six exact original JPEGs, without re-encoding.
- `labels/review/`: complete working TXT files, including provisional held rows.
- `source-labels/`: exact frozen upstream source proposals.
- `source-selection.json`: the authenticated R137 queue; its original source
  split fields are historical and do not assign a split in this pack.
- `review-ledger.json`, `decisions.json`, `summary.json`: frozen review evidence.
- `review-report.html`, `review-report.json`: standalone report and its receipt.
- `index.html`: the current existing cassette editor, with inline runtime code.
- `manifest.json`: SHA-256, byte count and role for each payload file. The manifest
  describes this frozen ZIP and excludes its own hash; the ZIP receipt binds it.

Input hashes, decision replay, schema and geometry are verified during packaging.
Those checks do not establish physical ownership, label completeness, human
repeatability, browser rendering, native folder permissions or model accuracy.
The report and editor do no training or inference. Resolve each whole-photo hold
and specify a separate training treatment before admitting any photograph.
""").encode("utf-8")


def build_pack(context, page, report_receipt):
    editor = (ROOT / "tools/cassette_labeler/index.html").read_bytes()
    parser = EditorResources()
    parser.feed(editor.decode("utf-8"))
    require(not parser.resources, "Editor gained runtime resource dependencies; package them explicitly before release")
    packaged_report_receipt = {**report_receipt, "artifact": {**report_receipt["artifact"],
                                                           "filename": "review-report.html"}}
    payload = {"index.html": editor, "README.md": pack_readme(context),
               "review-report.html": page, "review-report.json": encoded(packaged_report_receipt), **context["raw"]}
    roles = {"index.html": "existing_review_editor", "README.md": "working_copy_instructions",
             "review-report.html": "standalone_read_only_report", "review-report.json": "report_receipt",
             "source-selection.json": "frozen_r137_source_queue", "review-ledger.json": "source_row_ledger_and_holds",
             "summary.json": "verified_review_summary", "decisions.json": "frozen_review_decisions"}
    for item in context["loaded"]:
        identity = item["record"]["image_id"]
        for name, data, role in ((f"images/review/{identity}.jpg", item["original"], "exact_original_jpeg"),
                                 (f"labels/review/{identity}.txt", item["working_raw"], "unassigned_working_label"),
                                 (f"source-labels/{identity}.txt", item["source_raw"], "frozen_source_proposal")):
            payload[name], roles[name] = data, role
    manifest = {"schema": "cassette-review-pack-r138-v1", "status": "unassigned_review_working_copies",
                "training_admitted": False, "selection_sha256": SELECTION_SHA256,
                "review_ledger_sha256": sha(context["raw"]["review-ledger.json"]),
                "decisions_sha256": sha(context["raw"]["decisions.json"]),
                "summary_sha256": sha(context["raw"]["summary.json"]), "upstream_commit": UPSTREAM,
                "editor_runtime_dependencies": [], "editor_code": "unchanged_existing_inline_index_html",
                "candidate_rows_including_holds": context["summary"]["candidate_rows_including_holds"],
                "complete_candidate_ids": context["summary"]["complete_candidate_ids"],
                "held_photo_ids": context["summary"]["held_photo_ids"],
                "files": {name: {"sha256": sha(data), "bytes": len(data), "role": roles[name]}
                          for name, data in sorted(payload.items())}}
    payload["manifest.json"] = encoded(manifest)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(payload.items()):
            info = zipfile.ZipInfo(name)  # Canonical DOS epoch, never the execution time.
            info.create_system, info.external_attr = 3, 0o100644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    raw = buffer.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        require(archive.testzip() is None and set(archive.namelist()) == set(payload), "ZIP member/CRC validation failed")
        require(all(archive.read(name) == data for name, data in payload.items()), "ZIP payload differs")
    return raw, manifest, sha(payload["manifest.json"])


def receipt(context, page, filename):
    direct_helpers = ("render_real_review_r132.py", "prepare_real_review_r138.py", "evaluate_pose.py",
                      "verify_pose_candidate.py", "run_partial_classification_r51.py")
    return {"schema": "real-review-r138-render-v1", "renderer_sha256": sha(Path(__file__).read_bytes()),
            "direct_helper_sha256": {name: sha((ROOT / "scripts" / name).read_bytes()) for name in direct_helpers},
            "selection_sha256": SELECTION_SHA256, "review_ledger_sha256": sha(context["raw"]["review-ledger.json"]),
            "decisions_sha256": sha(context["raw"]["decisions.json"]), "summary_sha256": sha(context["raw"]["summary.json"]),
            "source_rows": context["summary"]["source_rows"],
            "working_rows_including_holds": context["summary"]["candidate_rows_including_holds"],
            "complete_candidate_ids": context["summary"]["complete_candidate_ids"], "held_photo_ids": context["summary"]["held_photo_ids"],
            "all_source_rows_have_collapsible_comparisons": True, "source_row_identities_preserved": True,
            "original_jpegs_embedded_once": 6, "original_jpeg_dimensions_verified": [1280, 720],
            "source_pixels_edited": False, "model_forwards": 0, "optimizer_updates": 0, "training_admitted": False,
            "browser_rendering_exercised": False, "mobile_layout_exercised": False,
            "validation_scope": "Exact source hashes, decision replay, row mapping, summary and label geometry; no native model/loader or browser execution.",
            "artifact": {"filename": filename, "bytes": len(page), "sha256": sha(page)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Directory containing the six authenticated original JPEGs")
    parser.add_argument("--output", type=Path, required=True, help="New standalone .html path outside the repository")
    parser.add_argument("--zip", dest="zip_path", type=Path, help="Optional new editable working-copy .zip path")
    args = parser.parse_args()
    require(args.output.suffix.lower() == ".html", "Report output must have .html extension")
    targets = [args.output, args.output.with_suffix(".json")]
    if args.zip_path is not None:
        require(args.zip_path.suffix.lower() == ".zip", "Pack output must have .zip extension")
        targets += [args.zip_path, args.zip_path.with_suffix(".json")]
    require(len({path.resolve() for path in targets}) == len(targets), "Output/receipt paths collide; use distinct HTML and ZIP stems")
    require(all(not path.exists() and not path.is_symlink() for path in targets), "Refusing to overwrite an existing artifact or receipt")
    require(all(not path.resolve().is_relative_to(ROOT.resolve()) for path in targets), "Deliverables must remain outside the source repository")
    context = load_inputs(args.images)
    page = render(context)
    report_receipt = receipt(context, page, args.output.name)
    artifacts = {args.output: page, args.output.with_suffix(".json"): encoded(report_receipt)}
    result = {"report": report_receipt}
    if args.zip_path is not None:
        archive, manifest, manifest_sha = build_pack(context, page, report_receipt)
        pack_receipt = {"schema": "real-review-r138-pack-receipt-v1", "selection_sha256": SELECTION_SHA256,
                        "review_ledger_sha256": report_receipt["review_ledger_sha256"],
                        "manifest_sha256": manifest_sha, "payload_files_including_manifest": len(manifest["files"]) + 1,
                        "original_jpegs": 6, "working_label_files": 6, "source_label_files": 6,
                        "source_rows": report_receipt["source_rows"], "working_rows_including_holds": report_receipt["working_rows_including_holds"],
                        "training_admitted": False, "editor_browser_permissions_exercised": False,
                        "artifact": {"filename": args.zip_path.name, "bytes": len(archive), "sha256": sha(archive)}}
        artifacts.update({args.zip_path: archive, args.zip_path.with_suffix(".json"): encoded(pack_receipt)})
        result["pack"] = pack_receipt
    for path, data in artifacts.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
