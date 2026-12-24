#!/usr/bin/env python3
"""Package the frozen six-image R132 review working copy; never assign TRAIN."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_pose import parse_pose_labels
from verify_pose_candidate import check_geometry

IDS = ("frame_0035", "frame_0107", "frame_0166", "frame_0223", "frame_0287", "frame_0356")
SELECTION = ROOT / "docs/thesis/evidence/real-sample-r131/selection.json"
SELECTION_SHA256 = "82ff050b06a87056afaba9681555d094c04eb37253fb424b0e2f2923c23812dd"
REVIEW = ROOT / "docs/thesis/evidence/real-review-r132"
README = """# Cassette review working copy — R132

All six photographs and labels are **unassigned review working copies**. No image
in this pack is TRAIN admitted. `review-ledger.json` records the exact per-image
review status, changes and remaining holds. Held photographs retain partial
corrections for further review; their current label rows are not a completeness
claim. Saving a label in the editor does not clear a hold or approve training use.

## Open and correct

1. Extract this ZIP to a new folder. Keep the downloaded ZIP as the frozen copy.
2. Open `index.html` in desktop Chrome or Edge. If your browser does not permit the
   directory picker from a local file, run `python3 -m http.server 8000 --bind
   127.0.0.1` from the extracted folder, then open `http://localhost:8000/`.
3. Click **Open data folder** and choose the extracted folder containing `images/`
   and `labels/`. Allow read/write access to this working copy.
4. Choose a `review/` image. Uncheck **Show annotations** to inspect the original.
   Check **Show annotations** again before selecting or dragging.
   Select a cassette, move its observed front-face box or its actual lower-front
   corners, or use **Label text** and **Apply**. Green is left and blue is right,
   ordered by image X. Use **Left missing** or **Right missing** for an unknown
   corner; its stored values must remain `0 0 0`. Do not infer hidden corners from
   cassette size. One identifiable visible front is one row, including fronts with
   both corners unknown.
5. **Undo** restores the previous edit. **Save label** writes the complete current
   photo label to `labels/review/<stem>.txt`; **Save & Next** saves before moving on.
   Apply or reset pending text before saving or editing graphically.

## Contents and provenance

- `images/review/`: all six exact upstream JPEG originals, with no re-encoding.
- `labels/review/`: six complete label files holding the current review proposals.
  A complete file is not a claim that every front in the photograph is accepted.
- `source-labels/`: exact upstream TXT proposals preserved for comparison.
- `review-ledger.json`: the review decisions at the time this pack was built.
- `source-selection.json`: the pinned R131 source sample and upstream revision.
- `review-report.html` and its JSON receipt, when included: a read-only comparison
  with exact original pixels, source/working overlays and remaining holds.
- `manifest.json`: SHA-256 and byte count for every payload file, including the
  editor, originals, labels, ledger and this README. It describes the frozen pack;
  it is not automatically updated when you save an edit.

The editor performs schema and geometry checks. Those checks do not decide whether
a front is real, whether a corner is visible, or whether all fronts are annotated.
Review the whole original photograph and resolve all ledger holds before any
separate, versioned dataset admission. This pack runs no model and measures no
detection accuracy. The editor never writes image bytes or the source-label files.
"""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def build(source_dir, candidate_dir, ledger, report=None):
    selection_bytes = SELECTION.read_bytes()
    if sha256(selection_bytes) != SELECTION_SHA256:
        raise ValueError("R131 source selection SHA-256 mismatch")
    selection = json.loads(selection_bytes)
    if tuple(record["image_id"] for record in selection["selected"]) != IDS:
        raise ValueError("expected the frozen six R131 image IDs")
    if {path.name for path in candidate_dir.glob("*.txt")} != {f"{i}.txt" for i in IDS}:
        raise ValueError("candidate directory must contain exactly the six R131 TXT files")
    ledger_bytes = ledger.read_bytes()
    decisions = json.loads(ledger_bytes)
    if not isinstance(decisions, dict):
        raise ValueError("review ledger must be a JSON object")
    if decisions.get("selection_sha256") != SELECTION_SHA256:
        raise ValueError("ledger source selection SHA-256 mismatch")
    reviewed = decisions.get("images", [])
    if len(reviewed) != 6 or {item.get("image_id") for item in reviewed} != set(IDS):
        raise ValueError("ledger must describe exactly the six R131 image IDs")
    by_id = {item["image_id"]: item for item in reviewed}
    status_rows = []
    for image_id in IDS:
        item = by_id[image_id]
        status = item.get("whole_image_status")
        holds = item.get("holds")
        if not isinstance(status, str) or not isinstance(holds, list) or item.get("training_admission") is not False:
            raise ValueError(f"missing review status/holds or training admission is not false: {image_id}")
        held_rows = ", ".join(str(hold.get("source_row") or "whole photo") for hold in holds) or "none recorded"
        status_rows.append(f"| {image_id} | {status.replace('|', '/').replace(chr(10), ' ')} | {held_rows} |")
    status_table = ("## Review status at packaging\n\n| Image | Review status | Source rows on hold |\n"
                    "| --- | --- | --- |\n" + "\n".join(status_rows) + "\n\n"
                    "See the ledger for each hold's reason and required review.\n\n")
    payload = {}
    roles = {}

    def add(name, data, role):
        payload[name], roles[name] = data, role

    add("index.html", (Path(__file__).parent / "index.html").read_bytes(), "review_editor")
    add("README.md", README.replace("## Open and correct", status_table + "## Open and correct").encode("utf-8"),
        "working_copy_instructions")
    add("source-selection.json", selection_bytes, "frozen_source_selection")
    add("review-ledger.json", ledger_bytes, "review_decisions_and_holds")
    counts = {}
    for record in selection["selected"]:
        image_id = record["image_id"]
        for suffix, hash_key, directory, role in (
            ("jpg", "image_sha256", "images/review", "exact_original_image"),
            ("txt", "source_label_sha256", "source-labels", "unreviewed_source_proposal"),
        ):
            data = (source_dir / f"{image_id}.{suffix}").read_bytes()
            if sha256(data) != record[hash_key]:
                raise ValueError(f"source SHA-256 mismatch: {image_id}.{suffix}")
            add(f"{directory}/{image_id}.{suffix}", data, role)
        candidate = (candidate_dir / f"{image_id}.txt").read_bytes()
        objects = parse_pose_labels(candidate.decode("utf-8"), 1280, 720, image_id)
        check_geometry(objects, 1280, 720, image_id)
        item = by_id[image_id]
        for key, expected in (("image_sha256", record["image_sha256"]),
                              ("source_label_sha256", record["source_label_sha256"]),
                              ("candidate_label_sha256", sha256(candidate)),
                              ("candidate_rows", len(objects)),
                              ("source_rows", record["source_manifest_object_count_unreviewed"])):
            if item.get(key) != expected:
                raise ValueError(f"ledger {key} mismatch: {image_id}")
        counts[image_id] = len(objects)
        add(f"labels/review/{image_id}.txt", candidate, "unassigned_review_working_label")
    if report is not None:
        report_bytes = report.read_bytes()
        receipt_bytes = report.with_suffix(".json").read_bytes()
        receipt = json.loads(receipt_bytes)
        if (receipt.get("review_ledger_sha256") != sha256(ledger_bytes)
                or receipt.get("artifact", {}).get("sha256") != sha256(report_bytes)
                or receipt.get("artifact", {}).get("bytes") != len(report_bytes)
                or receipt.get("training_admitted") is not False):
            raise ValueError("report/receipt is not bound to this review ledger and exact HTML")
        add("review-report.html", report_bytes, "standalone_review_report")
        add("review-report.json", receipt_bytes, "standalone_review_report_receipt")
    manifest = {
        "schema": "cassette-review-pack-r132-v1",
        "status": "unassigned_review_working_copies",
        "training_admitted": False,
        "source_selection_sha256": SELECTION_SHA256,
        "upstream_repository": selection["upstream_repository"],
        "upstream_commit": selection["upstream_commit"],
        "candidate_row_counts": counts,
        "validation": "Schema and geometry only; review-ledger.json retains semantic holds.",
        "files": {name: {"sha256": sha256(data), "bytes": len(data), "role": roles[name]}
                  for name, data in sorted(payload.items())},
    }
    payload["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
        for name, data in sorted(payload.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 24, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            bundle.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return archive.getvalue(), manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, default=REVIEW / "candidate-labels")
    parser.add_argument("--ledger", type=Path, default=REVIEW / "review-ledger.json")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data, manifest = build(args.source_dir, args.candidate_dir, args.ledger, args.report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        output.write(data)
    print(json.dumps({"output": str(args.output), "sha256": sha256(data), "bytes": len(data),
                      "candidate_row_counts": manifest["candidate_row_counts"],
                      "training_admitted": False}, indent=2))


if __name__ == "__main__":
    main()
