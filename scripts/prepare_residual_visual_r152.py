#!/usr/bin/env python3
"""Prepare authenticated original-pixel review of the fixed R152 residual cohort.

This program makes no semantic decision, label change, model load or detector
call. Source identities, case coordinates and all camera pixels stay in a
private work directory outside the repository. Public output contains counts
and cryptographic bindings only.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path, PurePosixPath
import platform
import ssl
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
import urllib.request
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, __version__ as PIL_VERSION

from evaluate_pose import parse_pose_labels

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/thesis/evidence/residual-visual-r152/protocol.json"
PROTOCOL_SHA = "ca90c7b91252e6ac65ed92051ba331410abb5bb095d2b103913af0e1e2a163d1"
INVENTORY_SHA = "46251cbd67a870a0632f014a533f6327f86d14057e496082856ed04731918556"
R151_RESULTS = ROOT / "docs/thesis/evidence/orientation-return-r151/results.json"
SELECTED, SOURCE, ACCEPTED, RAW = "#ea3e98", "#23b785", "#37b7ef", "#f29f38"


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def checked(path, expected):
    path = Path(path)
    need(path.is_file() and not path.is_symlink() and sha(path.read_bytes()) == expected,
         "Bound artifact checksum differs: " + path.name)
    return path


def put(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        need(not path.is_symlink() and path.read_bytes() == raw,
             "Existing different artifact preserved: " + path.name)
    else:
        with path.open("xb") as stream:
            stream.write(raw)


def put_json(path, value):
    put(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def input_member(root, inventory, relative):
    name = PurePosixPath(relative)
    need(not name.is_absolute() and ".." not in name.parts and relative in inventory,
         "Unsafe or unbound input member")
    path = checked(root / relative, inventory[relative]["sha256"])
    need(path.stat().st_size == inventory[relative]["bytes"], "Member byte length differs")
    return path


def raw_primary(root, inventory, image, anchor):
    relative = f"work/exports/candidate/full-decoder-{image}.npz"
    path = input_member(root, inventory, relative)
    with np.load(path, allow_pickle=False) as archive:
        a = archive["one2one"]
        need(a.dtype == np.float32 and a.shape == (1, 11, 19320) and np.isfinite(a).all(),
             "Dense primary decoder identity differs")
        row = a[0, :, anchor].copy()
    box = row[:4].copy()
    box[[1, 3]] -= np.float32(8)
    box[[0, 2]] = np.clip(box[[0, 2]], 0, 1280)
    box[[1, 3]] = np.clip(box[[1, 3]], 0, 720)
    points = row[5:].reshape(2, 3).copy()
    points[:, 1] -= np.float32(8)
    points[:, 0] = np.clip(points[:, 0], 0, 1280)
    points[:, 1] = np.clip(points[:, 1], 0, 720)
    return {"bbox_xyxy": box.tolist(), "keypoints": points.tolist(),
            "confidence": float(row[4]), "class_id": 0}


def selection(args, protocol):
    checked(args.return_dir / "inventory.json", INVENTORY_SHA)
    inventory = read(args.return_dir / "inventory.json")
    checked(R151_RESULTS, protocol["bindings"]["r151_results_sha256"])
    checked(args.r151_private, protocol["bindings"]["r151_private_ledger_sha256"])
    audit_path = input_member(args.return_dir, inventory, "work/inputs/audit.json")
    checked(audit_path, protocol["bindings"]["role_manifest_sha256"])
    records = {r["id"]: r for r in read(audit_path)["records"] if r["role"] == "heldout"}
    need(len(records) == 30, "C30 source inventory differs")
    ledger = read(args.r151_private)
    proposals = {role: read(input_member(args.return_dir, inventory,
                 f"work/exports/{role}/proposals.json.gz"))["images"] for role in ("reference", "candidate")}
    cases, gold, kind_counts = [], {}, {"candidate_zero_overlap": 0,
                                      "reference_zero_overlap": 0, "lost_reference": 0}
    for image in ledger["per_image"]:
        identity = image["image_id"]
        record = records[identity]
        label = checked(args.labels_root / record["label_relative_path"], record["label_sha256"])
        targets = parse_pose_labels(label.read_text(), record["width"], record["height"], identity)
        need(len(targets) == record["front_count"], "Original front inventory differs")
        gold[identity] = targets
        for role in ("reference", "candidate"):
            for extra in image["arms"][role]["one2one"]["extras"]["rows"]:
                if extra["category"] != "valid_other_zero_overlap":
                    continue
                pi = extra["prediction_index"]
                branch = proposals[role][identity]["one2one"]
                need(branch["final_anchor_ids"][pi] == extra["anchor"], "Extra anchor binding differs")
                prediction = branch["predictions"][pi]
                key = f"{identity}/{role}/zero/{extra['anchor']}"
                cases.append({"case_key": key, "kind": "zero_overlap_extra", "role": role,
                              "image_id": identity, "prediction_index": pi, "anchor": extra["anchor"],
                              "selected_bbox": prediction["bbox_xyxy"], "selected_prediction": prediction,
                              "original_reference": None, "accepted_comparator": None, "raw_diagnostic": None})
                kind_counts[role + "_zero_overlap"] += 1
        lost = image["identity_transitions"]["one2one"]["lost_matched"]
        baseline = image["arms"]["reference"]["one2one"]
        matches = {x["gold_index"]: x["prediction_index"] for x in baseline["snapshot"]["score"]["matches"]}
        support = {x["gold_index"]: x for x in image["arms"]["candidate"]["one2one"]["box_support"]["references"]}
        for gi in lost:
            reference = targets[gi]
            pi = matches[gi]
            comparator = proposals["reference"][identity]["one2one"]["predictions"][pi]
            anchor = support[gi]["best_adequate_raw_anchor"]
            raw = raw_primary(args.return_dir, inventory, identity, anchor) if anchor is not None else None
            cases.append({"case_key": f"{identity}/reference/lost/{gi}", "kind": "lost_reference",
                          "role": "reference_identity", "image_id": identity, "gold_index": gi,
                          "selected_bbox": reference["bbox_xyxy"], "selected_prediction": None,
                          "original_reference": reference, "accepted_comparator": comparator,
                          "raw_diagnostic": raw, "raw_diagnostic_anchor": anchor,
                          "candidate_miss_support_bottleneck": support[gi]["miss_support_bottleneck"]})
            kind_counts["lost_reference"] += 1
    need(kind_counts == {"candidate_zero_overlap": 82, "reference_zero_overlap": 39, "lost_reference": 19}
         and len(cases) == 140 and len({c["case_key"] for c in cases}) == 140, "Fixed review cohort differs")
    cases.sort(key=lambda x: sha(("r152-review-order-v1\0" + x["case_key"]).encode()))
    identities = sorted({c["image_id"] for c in cases})
    contexts = {identity: f"S{i + 1:02}" for i, identity in enumerate(identities)}
    for i, case in enumerate(cases):
        case["case_id"] = f"V{i + 1:03}"
        case["context_id"] = contexts[case["image_id"]]
    sources = [{"context_id": contexts[identity], "record": records[identity], "gold": gold[identity]}
               for identity in identities]
    result = {"schema": "r152-private-selection-v1", "protocol_sha256": PROTOCOL_SHA,
              "kind_counts": kind_counts, "cases": cases, "sources": sources}
    put_json(args.work / "selection-before-pixels.json", result)
    return result


def obtain(url, path, expected, context, offline):
    if path.exists():
        raw = path.read_bytes()
    else:
        need(not offline, "Required source absent in offline mode")
        with urllib.request.urlopen(url, context=context, timeout=90) as response:
            raw = response.read()
    if sha(raw) != expected:
        put(path.with_name(path.name + ".rejected-" + sha(raw)[:12]), raw)
        raise ValueError("Source identity mismatch, rejected bytes retained")
    put(path, raw)
    return raw


def materialize(args, selected):
    context = ssl.create_default_context(cafile=str(args.ca_bundle) if args.ca_bundle else None)
    archives = {}
    for source in selected["sources"]:
        r = source["record"]
        origin = r["source"]
        path = args.work / "images" / r["image_file"]
        if "archive" in origin and not path.exists() and origin["archive_sha256"] not in archives:
            url = (f"https://raw.githubusercontent.com/{origin['repository']}/"
                   f"{origin['commit']}/{origin['archive']}")
            data = obtain(url, args.work / "cache" / (origin["archive_sha256"] + ".zip"),
                          origin["archive_sha256"], context, args.offline)
            archives[origin["archive_sha256"]] = data

    def one(source):
        r, origin = source["record"], source["record"]["source"]
        path = args.work / "images" / r["image_file"]
        if path.exists():
            raw = checked(path, r["image_sha256"]).read_bytes()
        elif "archive" in origin:
            with ZipFile(BytesIO(archives[origin["archive_sha256"]])) as archive:
                need(len(archive.namelist()) == len(set(archive.namelist())), "Duplicate source archive member")
                raw = archive.read(origin["member"])
            need(sha(raw) == r["image_sha256"], "Archived source image differs")
            put(path, raw)
        else:
            url = (f"https://media.githubusercontent.com/media/{origin['repository']}/"
                   f"{origin['commit']}/{origin['path']}")
            raw = obtain(url, path, r["image_sha256"], context, args.offline)
        need(len(raw) == r["image_bytes"], "Image byte count differs")
        with Image.open(BytesIO(raw)) as image:
            need(image.size == (r["width"], r["height"]), "Original dimensions differ")
            rgb = image.convert("RGB")
            decoded = sha(b"r144-decoded-rgb-v1\0" + struct.pack(">II", *rgb.size) + rgb.tobytes())
            need(decoded == r["decoded_rgb_sha256"], "Decoded RGB pixels differ")
            array = np.asarray(rgb).copy()
        return r["id"], array, {"context_id": source["context_id"], "encoded_sha256": sha(raw),
                                "decoded_rgb_sha256": decoded, "bytes": len(raw), "width": r["width"],
                                "height": r["height"], "label_sha256": r["label_sha256"]}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        output = list(pool.map(one, selected["sources"]))
    return {identity: array for identity, array, _ in output}, [binding for _, _, binding in output]


def crop_bounds(box, width=1280, height=720):
    x1, y1, x2, y2 = box
    need(x2 > x1 and y2 > y1, "Selected box has invalid geometry")
    left, right = min(x1 - 48, (x1 + x2) / 2 - 80), max(x2 + 48, (x1 + x2) / 2 + 80)
    top, bottom = min(y1 - 48, (y1 + y2) / 2 - 80), max(y2 + 48, (y1 + y2) / 2 + 80)
    if left < 0:
        right -= left
        left = 0
    if right > width:
        left -= right - width
        right = width
    if top < 0:
        bottom -= top
        top = 0
    if bottom > height:
        top -= bottom - height
        bottom = height
    result = [max(0, math.floor(left)), max(0, math.floor(top)), min(width, math.ceil(right)),
              min(height, math.ceil(bottom))]
    need(result[0] <= x1 <= x2 <= result[2] and result[1] <= y1 <= y2 <= result[3]
         and result[2] - result[0] >= 160 and result[3] - result[1] >= 160,
         "Crop does not contain selected box at required minimum size")
    return result


def box_patch(ax, box, color, width=1.1, style="-"):
    x1, y1, x2, y2 = box
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                           edgecolor=color, linewidth=width, linestyle=style))


def known_points(ax, reference, color=SOURCE):
    for point in reference["keypoints"]:
        if point[2] == 2:
            ax.plot(point[0], point[1], marker="o", markersize=2.6,
                    markerfacecolor=color, markeredgecolor="black", markeredgewidth=.25)


def view(ax, rgb, gold, case=None, overlay=False, whole=False):
    ax.imshow(rgb, origin="upper", interpolation="nearest", extent=(0, rgb.shape[1], rgb.shape[0], 0))
    if overlay:
        for reference in gold:
            box_patch(ax, reference["bbox_xyxy"], SOURCE, .75)
            known_points(ax, reference)
        if case:
            if case["accepted_comparator"]:
                box_patch(ax, case["accepted_comparator"]["bbox_xyxy"], ACCEPTED, 1.1, "--")
            if case["raw_diagnostic"]:
                box_patch(ax, case["raw_diagnostic"]["bbox_xyxy"], RAW, 1.1, ":")
            box_patch(ax, case["selected_bbox"], SELECTED, 1.7)
            if case["original_reference"]:
                known_points(ax, case["original_reference"], SELECTED)
    if case and not whole:
        x1, y1, x2, y2 = case["crop_bounds"]
        ax.set_xlim(x1, x2)
        ax.set_ylim(y2, y1)
    else:
        ax.set_xlim(0, rgb.shape[1])
        ax.set_ylim(rgb.shape[0], 0)
    ax.set_aspect("equal")
    ax.set_axis_off()


def figure_bytes(fig):
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=160, facecolor="white",
                metadata={"Software": "R152 exact source-pixel review renderer"})
    plt.close(fig)
    return stream.getvalue()


def render(args, selected, images):
    by_image = {s["record"]["id"]: s for s in selected["sources"]}
    cases = selected["cases"]
    renders = []
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})

    def save(relative, fig, case_ids, contexts, kind):
        raw = figure_bytes(fig)
        put(args.work / relative, raw)
        renders.append({"path": relative, "sha256": sha(raw), "bytes": len(raw),
                        "case_ids": case_ids, "context_ids": contexts, "kind": kind})

    for case in cases:
        case["crop_bounds"] = crop_bounds(case["selected_bbox"])
    for start in range(0, len(cases), 8):
        batch = cases[start:start + 8]
        index = start // 8 + 1
        for mode in ("raw", "paired"):
            fig, axes = plt.subplots(4, 2 if mode == "raw" else 4,
                                     figsize=(12, 15) if mode == "raw" else (20, 15))
            fig.subplots_adjust(left=.025, right=.975, top=.95, bottom=.055, wspace=.06, hspace=.15)
            for ax in axes.flat:
                ax.set_axis_off()
            for j, case in enumerate(batch):
                source = by_image[case["image_id"]]
                if mode == "raw":
                    ax = axes[j // 2, j % 2]
                    view(ax, images[case["image_id"]], source["gold"], case)
                    ax.set_title(f"{case['case_id']} · {case['context_id']} · raw", fontsize=12)
                else:
                    for side in range(2):
                        ax = axes[j // 2, 2 * (j % 2) + side]
                        view(ax, images[case["image_id"]], source["gold"], case, overlay=side == 1)
                        ax.set_title(f"{case['case_id']} · {case['context_id']} · " + ("raw" if side == 0 else "overlay"), fontsize=12)
            fig.suptitle(f"R152 original-pixel cases · sheet {index:02}", fontsize=16)
            footer = ("Anonymous cases. Inspect the corresponding full source context. Original RGB and original annotation geometry.")
            if mode == "paired":
                footer += "\nMagenta: selected region. Green: source references / known corners. Cyan dashed: accepted comparator. Orange dotted: raw diagnostic proposal, not accepted output."
            fig.text(.025, .015, footer, fontsize=10)
            save(f"sheets/{mode}-{index:02}.png", fig, [c["case_id"] for c in batch],
                 sorted({c["context_id"] for c in batch}), mode)
    for start in range(0, len(selected["sources"]), 2):
        batch = selected["sources"][start:start + 2]
        index = start // 2 + 1
        fig, axes = plt.subplots(2, 2, figsize=(18, 11))
        fig.subplots_adjust(left=.02, right=.98, top=.94, bottom=.05, wspace=.04, hspace=.12)
        for ax in axes.flat:
            ax.set_axis_off()
        for j, source in enumerate(batch):
            for side in range(2):
                view(axes[j, side], images[source["record"]["id"]], source["gold"], overlay=side == 1, whole=True)
                axes[j, side].set_title(source["context_id"] + (" · original RGB" if side == 0 else " · source references"), fontsize=13)
        fig.suptitle(f"R152 full source contexts · sheet {index:02}", fontsize=16)
        fig.text(.02, .015, "Green boxes: original source references. Dots: only originally known corners. Unknown corners are not reconstructed.", fontsize=11)
        save(f"contexts/context-{index:02}.png", fig, [], [s["context_id"] for s in batch], "context")
    return renders


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--return-dir", type=Path, required=True)
    p.add_argument("--r151-private", type=Path, required=True)
    p.add_argument("--labels-root", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--public", type=Path, default=ROOT / "docs/thesis/evidence/residual-visual-r152/input-receipt.json")
    p.add_argument("--ca-bundle", type=Path)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    for name in ("return_dir", "r151_private", "labels_root", "work", "public"):
        setattr(args, name, getattr(args, name).resolve())
    need(not args.work.is_relative_to(ROOT) and args.work != ROOT and args.workers > 0,
         "Private camera work must be outside repository and worker count positive")
    checked(PROTOCOL, PROTOCOL_SHA)
    protocol = read(PROTOCOL)
    args.work.mkdir(parents=True, exist_ok=True)
    selected = selection(args, protocol)
    print(json.dumps({"stage": "selection-sealed", "records": len(selected["cases"]),
                      "source_photographs": len(selected["sources"]),
                      "selection_sha256": sha((args.work / "selection-before-pixels.json").read_bytes())}), flush=True)
    images, bindings = materialize(args, selected)
    print(json.dumps({"stage": "source-pixels-authenticated", "photographs": len(images)}), flush=True)
    renders = render(args, selected, images)
    manifest = selected | {"schema": "r152-private-review-inputs-v1", "source_bindings": bindings, "renders": renders}
    put_json(args.work / "case-manifest.json", manifest)
    need(not any(name in sys.modules for name in ("torch", "ultralytics", "cv2")), "Model runtime unexpectedly imported")
    receipt = {"schema": "r152-visual-input-receipt-v1", "status": "inputs-complete-review-pending",
               "protocol_sha256": PROTOCOL_SHA, "renderer_sha256": sha(Path(__file__).read_bytes()),
               "selection_before_pixels_sha256": sha((args.work / "selection-before-pixels.json").read_bytes()),
               "private_case_manifest_sha256": sha((args.work / "case-manifest.json").read_bytes()),
               "case_records": len(selected["cases"]), "case_counts": selected["kind_counts"],
               "source_photographs": len(images), "source_contexts": len(selected["sources"]),
               "source_encoded_and_decoded_hashes_verified": len(bindings),
               "source_binding_digest": sha(canonical(bindings)),
               "render_count": len(renders), "render_inventory_sha256": sha(canonical(renders)),
               "raw_case_sheets": sum(r["kind"] == "raw" for r in renders),
               "paired_case_sheets": sum(r["kind"] == "paired" for r in renders),
               "context_sheets": sum(r["kind"] == "context" for r in renders),
               "geometry": {"coordinate_edits": 0, "unknown_corner_promotions": 0,
                            "minimum_case_crop_original_pixels": [160, 160]},
               "execution": {"model_loads": 0, "detector_forwards": 0, "training_updates": 0,
                             "source_images_decoded": len(images), "source_labels_modified": 0},
               "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                           "Pillow": PIL_VERSION, "matplotlib": matplotlib.__version__},
               "interpretation": {"semantic_review_performed": False, "independent_human_review": False,
                   "case_count_is_not_unique_physical_object_count": True,
                   "new_negative_supervision_released": False,
                   "public_camera_pixels_or_scene_identifiers": False}}
    put_json(args.public, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
