#!/usr/bin/env python3
"""Export the two adjudicated TRAIN overlays against exact consumed R104 bytes.

This performs no model inference or optimization. The pixel extrema are nominal
manual annotations, not calibrated subpixel measurements or inferred corners.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path


STAGING_SHA256 = "0dc05dc79a7b877cbb26925067fd95db5fad00d9ad758a060292fc056565edca"
RELEASE = Path("data/reviews/training-fronts-2026-12-03-r113")
EVIDENCE = Path("docs/thesis/evidence/training-labels-r113")
WIDTH, HEIGHT = Decimal(1280), Decimal(720)
AFFECTED = {"new_000041", "new_000114"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def box(line: str) -> list[float]:
    p = list(map(Decimal, line.split()[1:5]))
    return [float((p[0] - p[2] / 2) * WIDTH),
            float((p[1] - p[3] / 2) * HEIGHT),
            float((p[0] + p[2] / 2) * WIDTH),
            float((p[1] + p[3] / 2) * HEIGHT)]


def replace_x(line: bytes, *, xmin: Decimal | None = None,
              xmax: Decimal | None = None) -> bytes:
    p = line.decode().split()
    cx, width = Decimal(p[1]), Decimal(p[3])
    left = (cx - width / 2) * WIDTH if xmin is None else xmin
    right = (cx + width / 2) * WIDTH if xmax is None else xmax
    p[1] = format((left + right) / (2 * WIDTH), "f")
    p[3] = format((right - left) / WIDTH, "f")
    ending = b"\r\n" if line.endswith(b"\r\n") else b"\n" if line.endswith(b"\n") else b""
    revised = " ".join(p).encode() + ending
    # Preserve class, y geometry and all six corner tokens exactly.
    assert all(line.split()[i] == revised.split()[i] for i in (0, 2, 4, 5, 6, 7, 8, 9, 10))
    return revised


def count(labels: dict[str, bytes]) -> dict[str, int]:
    result = dict(images=len(labels), fronts=0, known_corners=0,
                  unknown_corners=0, zero_known=0, one_known=0,
                  complete=0, partial=0, empty_images=0)
    for data in labels.values():
        lines = data.splitlines()
        result["empty_images"] += not lines
        for line in lines:
            p = list(map(Decimal, line.decode().split()))
            assert len(p) == 11 and p[0] == 0
            assert p[3] > 0 and p[4] > 0
            known = 0
            for offset in (5, 8):
                assert p[offset + 2] in (0, 1, 2)
                assert 0 <= p[offset] <= 1 and 0 <= p[offset + 1] <= 1
                if p[offset + 2] == 0:
                    assert p[offset] == p[offset + 1] == 0
                else:
                    known += 1
            result["fronts"] += 1
            result["known_corners"] += known
            result["unknown_corners"] += 2 - known
            result[("zero_known", "one_known", "complete")[known]] += 1
            result["partial"] += known < 2
    return result


def figure(images: Path, before: dict[str, bytes], after: dict[str, bytes], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.2), layout="constrained")
    specifications = [
        ("new_000041", (600, 395, 800, 495), [(7, "R008", "#087fab"), (8, "R009", "#d06600")],
         [(7, "R008", "#087fab"), (8, "R009", "#d06600")]),
        ("new_000114", (580, 0, 790, 65), [(6, "R007", "#d06600"), (7, "R008", "#087fab")],
         [(6, "R008", "#087fab")]),
    ]
    for row, (image_id, crop, prior_rows, new_rows) in enumerate(specifications):
        im = Image.open(images / (image_id + ".png")).convert("RGB")
        assert im.size == (1280, 720)
        left, top, right, bottom = crop
        for column, title in enumerate(("Original pixels", "Consumed training labels", "Reviewed training labels")):
            ax = axes[row, column]
            ax.imshow(im.crop(crop), extent=(left, right, bottom, top), interpolation="nearest")
            ax.set(xlim=(left, right), ylim=(bottom, top), xlabel="Original x (pixels)", ylabel="Original y (pixels)")
            heading = f"{image_id} · {title}"
            if column == 2:
                heading += "\nR009 xmax ≈720 px · corners unknown" if row == 0 else "\nOne R008 instance · both corners retained"
            ax.set_title(heading, fontsize=10)
            if column:
                data = before[image_id] if column == 1 else after[image_id]
                lines = data.decode().splitlines()
                for index, identity, color in prior_rows if column == 1 else new_rows:
                    line = lines[index]
                    x1, y1, x2, y2 = box(line)
                    ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, color=color, lw=1.6))
                    tx, ty = x1+2, max(y1+10, top+10)
                    if row == 1 and column == 1:
                        tx, ty = (645, 13) if identity == "R007" else (600, 30)
                    ax.text(tx, ty, identity, color=color, fontsize=9,
                            bbox=dict(facecolor="white", alpha=.8, edgecolor="none", pad=1))
                    p = list(map(float, line.split()))
                    for k in (5, 8):
                        if p[k+2] > 0:
                            ax.plot(p[k]*1280, p[k+1]*720, "o", color=color, markersize=3)
    fig.suptitle("Two adjudicated TRAIN images · same original pixels · stable historical identities", fontsize=14)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--train-labels", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    args = parser.parse_args()
    assert sha(args.staging.read_bytes()) == STAGING_SHA256
    staging = json.loads(args.staging.read_text())
    records = [r for r in staging["roles"]["reference"] if r["split"] == "train"]
    assert len(records) == 142 and len({r["id"] for r in records}) == 142
    baseline = {}
    for record in records:
        data = (args.train_labels / (record["id"] + ".txt")).read_bytes()
        assert sha(data) == record["label_sha256"], record["id"]
        baseline[record["id"]] = data
    candidate = dict(baseline)
    release = args.repo / RELEASE
    evidence = args.repo / EVIDENCE
    (release / "labels").mkdir(parents=True, exist_ok=True)
    (evidence / "original-labels").mkdir(parents=True, exist_ok=True)
    image_records = []
    for image_id in sorted(AFFECTED):
        original = baseline[image_id]
        rows = original.splitlines(keepends=True)
        record = next(r for r in records if r["id"] == image_id)
        assert sha((args.images / (image_id + ".png")).read_bytes()) == record["image_sha256"]
        if image_id == "new_000041":
            rows[8] = replace_x(rows[8], xmax=Decimal(720))
            edits = [{"original_id": "R009", "action": "tighten_right_extent",
                      "nominal_xmax_px": 720, "visual_transition_range_px": [718, 721],
                      "reason": "User identifies a separate front. Its visible right extent reaches the inner edge of the right gripper jaw.",
                      "coordinate_note": "The full visible extent reaches farther right than the upper jaw tip. The blurred boundary is nominal, not a subpixel physical measurement."}]
        else:
            rows[7] = replace_x(rows[7], xmin=Decimal(595))
            del rows[6]
            edits = [{"original_id": "R007", "action": "merge_ownership", "owner_id": "R008",
                      "reason": "The user identifies this strip as the retained blue cassette's cap, not another front."},
                     {"original_id": "R008", "action": "include_visible_owned_cap",
                      "nominal_xmin_px": 595, "visual_transition_range_px": [594.5, 596],
                      "reason": "Include the visible left cap edge. The old R007 rectangle extended into both rack dividers, so its numerical union is not adopted."}]
        revised = b"".join(rows)
        candidate[image_id] = revised
        (release / "labels" / (image_id + ".txt")).write_bytes(revised)
        (evidence / "original-labels" / (image_id + ".txt")).write_bytes(original)
        identity_map = []
        old_lines, new_lines = original.decode().splitlines(), revised.decode().splitlines()
        for old_row in range(1, len(old_lines) + 1):
            removed = image_id == "new_000114" and old_row == 7
            new_row = None if removed else old_row - int(image_id == "new_000114" and old_row > 7)
            identity_map.append({"original_id": f"R{old_row:03}", "new_row": new_row,
                                 "status": "merged_into_R008" if removed else "retained"})
            if not removed and not (image_id == "new_000041" and old_row == 9) and not (image_id == "new_000114" and old_row == 8):
                assert original.splitlines(keepends=True)[old_row-1] == rows[new_row-1]
        for edit in edits:
            old_row = int(edit["original_id"][1:])
            mapping = identity_map[old_row-1]
            edit["old_line"] = old_lines[old_row-1]
            edit["old_box_xyxy_px"] = box(edit["old_line"])
            edit["new_line"] = None if mapping["new_row"] is None else new_lines[mapping["new_row"]-1]
            edit["new_box_xyxy_px"] = None if edit["new_line"] is None else box(edit["new_line"])
        image_records.append(dict(image_id=image_id, image_file=image_id+".png", image_sha256=record["image_sha256"],
                                  image_source=record["image_source"], base_label_sha256=sha(original),
                                  candidate_label_path=(RELEASE / "labels" / (image_id+".txt")).as_posix(),
                                  candidate_label_sha256=sha(revised), base_row_count=len(old_lines),
                                  candidate_row_count=len(new_lines), identity_map=identity_map, changes=edits))
    counts = {"control": count(baseline), "candidate": count(candidate)}
    assert counts["control"] == dict(images=142, fronts=3999, known_corners=7259, unknown_corners=739,
                                     zero_known=137, one_known=465, complete=3397, partial=602, empty_images=13)
    assert counts["candidate"] == dict(images=142, fronts=3998, known_corners=7259, unknown_corners=737,
                                       zero_known=136, one_known=465, complete=3397, partial=601, empty_images=13)
    inventory = [{**r, "control_label_sha256": sha(baseline[r["id"]]),
                  "candidate_label_sha256": sha(candidate[r["id"]]), "changed": r["id"] in AFFECTED} for r in records]
    dump(evidence / "training-inventory.json", inventory)
    manifest = dict(schema="training-fronts-r113-v1", date="2026-12-03", timezone="Asia/Hong_Kong",
                    status="adjudicated_training_overlay_not_a_trained_result", image_dimensions=[1280, 720],
                    source=dict(r104_staging_sha256=STAGING_SHA256, r104_executable_source=staging["source"],
                                train_inventory_path=(EVIDENCE / "training-inventory.json").as_posix(),
                                train_inventory_sha256=sha((evidence / "training-inventory.json").read_bytes())),
                    treatment=dict(changed_files=2, unchanged_files=140, retained_box_edits=2,
                                   merged_duplicate_part_rows=1, corners_changed=0, images_changed=0,
                                   evaluation_labels_changed=0, model_updates=0),
                    counts=counts, images=image_records,
                    interpretation=dict(ownership="User adjudication on 3 December 2026, not proof inferred from model outputs.",
                                        extent="Independent original-pixel review and root review, nominal rounded extrema with disclosed blur.",
                                        uncertainty="Visual transition ranges are descriptive, not measured annotator variance or confidence intervals.",
                                        identities="Original R identifiers remain historical identities. YOLO row positions after the merge follow identity_map.",
                                        evaluation="The separate R111 20-photo, 666-front development reference is unchanged.",
                                        result="No new recognition result or measured improvement is produced by this export."))
    dump(release / "manifest.json", manifest)
    figure(args.images, baseline, candidate, evidence / "training-ownership-review.png")
    audit = dict(schema="training-ownership-r113-audit-v1", passed=True, counts=counts,
                 verified_base_label_files=142, changed_label_files=2, unchanged_label_files=140,
                 preserved_known_corner_tokens=True, preserved_unknown_corner_tokens=True,
                 preserved_unamended_row_bytes=True, verified_original_images=2,
                 manifest_sha256=sha((release / "manifest.json").read_bytes()),
                 figure_sha256=sha((evidence / "training-ownership-review.png").read_bytes()),
                 model_forwards=0, optimizer_updates=0, recognition_evaluations=0)
    dump(evidence / "annotation-audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
