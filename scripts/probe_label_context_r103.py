#!/usr/bin/env python3
"""Measure hypothetical box padding with frozen predictions; export no labels.

Padding is a target-definition counterfactual, not extra image context. The
recorded training curves are a separate descriptive audit of the PR175 return.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
from compare_main_recipes_r97 import counts, source_bytes, source_json
from evaluate_pose import parse_pose_labels
from pose_scoring import _box_iou
from review_annotations_r101 import load_outputs, write
from review_inclusion_r102 import evaluate, compare, reference_ids

ROOT = Path(__file__).resolve().parents[1]
REF = "data/reviews/fronts-2026-12-01-r102"
OUT = "docs/thesis/evidence/initialization-context-r103"
W, H = 1280, 720


def sha(data):
    return hashlib.sha256(data).hexdigest()


def area(box):
    return max(0, box[2]-box[0])*max(0, box[3]-box[1])


def clipped(box):
    return [min(W, max(0, box[0])), min(H, max(0, box[1])),
            min(W, max(0, box[2])), min(H, max(0, box[3]))]


def padded(box, margin):
    return clipped([box[0]-margin, box[1]-margin, box[2]+margin, box[3]+margin])


def reference():
    manifest = source_json(REF+"/manifest.json")
    gold = {}
    for image, rec in sorted(manifest["files"].items()):
        data = source_bytes(REF+"/labels/"+image+".txt")
        assert sha(data) == rec["sha256"]
        gold[image] = parse_pose_labels(data.decode(), W, H, image)
    return gold, manifest


def geometry(gold, margin):
    edited = deepcopy(gold)
    rows = []
    for image, objects in gold.items():
        for gi, target in enumerate(objects):
            known = sum(p[2] == 2 for p in target["keypoints"])
            if known == 2:
                continue
            original = target["bbox_xyxy"]
            new = padded(original, margin) if margin else list(original)
            edited[image][gi]["bbox_xyxy"] = new
            a = clipped(original)
            old_overlaps = [_box_iou(a, clipped(o["bbox_xyxy"])) for j, o in enumerate(objects) if j != gi]
            new_overlaps = [_box_iou(new, clipped(o["bbox_xyxy"])) for j, o in enumerate(objects) if j != gi]
            rows.append({"image": image, "reference_id": f"R{gi+1:03d}", "known_corners": known,
                "original_box": original, "hypothetical_box": new,
                "original_short_side_px": min(a[2]-a[0], a[3]-a[1]),
                "perfect_original_box_iou_with_padded_reference": _box_iou(a, new),
                "original_box_area_px2": area(a), "padded_box_area_px2": area(new),
                "added_box_area_fraction": 1-area(a)/area(new),
                "original_overlap_neighbours": sum(v > 0 for v in old_overlaps),
                "padded_overlap_neighbours": sum(v > 0 for v in new_overlaps),
                "original_max_other_reference_iou": max(old_overlaps, default=0),
                "padded_max_other_reference_iou": max(new_overlaps, default=0)})
    assert len(rows) == 75
    return edited, rows


def training_curves(return_root):
    inventory = json.loads((return_root/"inventory.json").read_text())
    staging = json.loads((return_root/"staging.json").read_text())
    original = source_json("data/manifest.json")
    original_val = {r["id"]: r["label_sha256"] for r in original["records"] if r["split"] == "val"}
    result = {"schema": "recorded-training-curves-r103-v1", "return_commit": "7cff91176c761a871b3221ce5bd8f9057505a14a",
        "inventory_sha256": sha((return_root/"inventory.json").read_bytes()),
        "staging_sha256": sha((return_root/"staging.json").read_bytes()), "roles": {},
        "windows": {"early": [1,2,3,4,5], "late": [26,27,28,29,30]},
        "native_validation_reference": "supplied664", "r102_recognition_metrics": False,
        "limitations": ["These native CSV monitor values are not the fixed-threshold R102 one-to-one recognition evaluation.",
            "Training and validation losses have different data and criterion contexts. Native branch weights and learning rates vary with epoch.",
            "A falling training loss does not establish that longer training will improve recognition. These curves do not prove overfitting or convergence.",
            "No epoch is selected from these curves and no new model is trained."]}
    for role in ("reference", "candidate"):
        val = {r["id"]: r["label_sha256"] for r in staging["roles"][role] if r["split"] == "val"}
        assert val == original_val
        paths = [role+"/fit/results.csv", role+"/receipt.json"]
        for name in paths:
            b=(return_root/name).read_bytes()
            assert len(b) == inventory[name]["bytes"] and sha(b) == inventory[name]["sha256"]
        with (return_root/paths[0]).open() as f:
            rows = [{k.strip(): float(v) for k,v in r.items()} for r in csv.DictReader(f)]
        assert [r["epoch"] for r in rows] == list(range(1,31))
        receipt = json.loads((return_root/paths[1]).read_text())
        summary = {}
        for key in ("train/box_loss", "train/pose_loss", "train/cls_loss", "val/box_loss", "val/pose_loss", "val/cls_loss", "metrics/mAP50-95(B)", "lr/pg0"):
            early, late = statistics.mean(r[key] for r in rows[:5]), statistics.mean(r[key] for r in rows[-5:])
            summary[key] = {"early_five_epoch_mean": early, "late_five_epoch_mean": late,
                            "first_epoch": rows[0][key], "last_epoch": rows[-1][key]}
        result["roles"][role] = {"csv_sha256": inventory[paths[0]]["sha256"],
            "receipt_sha256": inventory[paths[1]]["sha256"], "epochs": len(rows),
            "optimizer_steps": receipt["steps"], "batches": receipt["batches"], "image_presentations": receipt["images"],
            "native_validation_label_hashes_match_original_manifest": True,
            "summary": summary, "rows": rows}
    return result


def figure(image_root, manifest, geometry_rows, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image
    image = "new_000053"
    path = image_root/(image+".png")
    assert sha(path.read_bytes()) == manifest["files"][image]["image_sha256"]
    row = next(r for r in geometry_rows if r["image"] == image and r["reference_id"] == "R022")
    crop = [605, 0, 725, 85]
    pixels = Image.open(path).convert("RGB").crop(crop)
    fig, axes = plt.subplots(1,2,figsize=(10.6,4.8),dpi=180)
    titles = ("Visible-front annotation", "Hypothetical 10 px box padding")
    for i, ax in enumerate(axes):
        ax.imshow(pixels,extent=(crop[0],crop[2],crop[3],crop[1]),interpolation="nearest")
        b = row["original_box"]
        ax.add_patch(Rectangle((b[0],max(0,b[1])),b[2]-b[0],b[3]-max(0,b[1]),
                               fill=False,edgecolor="#e56b00",linewidth=2.2,zorder=3))
        if i:
            b = row["hypothetical_box"]
            ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,
                                  edgecolor="#13749b",linewidth=2.2,linestyle="--",zorder=4))
        ax.set_title(titles[i],fontsize=12,pad=12)
        ax.set_xlim(crop[0],crop[2]);ax.set_ylim(crop[3],crop[1]);ax.set_xlabel("Original image x (pixels)")
        ax.set_ylabel("Original image y (pixels)");ax.tick_params(labelsize=8)
    fig.suptitle("The pixels are identical. The requested output box changes.",fontsize=14,y=.98)
    fig.text(.5,.085,"Orange: visible front, about 47 × 10 px. Dashed blue: padded target, about 67 × 20 px.",ha="center",fontsize=10)
    fig.text(.5,.035,f"An exact original-front box has IoU {row['perfect_original_box_iou_with_padded_reference']:.3f} with the padded target. Display crops only; full-image detector input is unchanged.",ha="center",fontsize=9)
    fig.subplots_adjust(left=.065,right=.98,top=.84,bottom=.22,wspace=.22)
    dest.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest,facecolor="white",metadata={"Software":"Matplotlib; original pixels and exact coordinate overlays"})
    plt.close(fig)
    return {"path": str(dest.relative_to(ROOT)), "sha256": sha(dest.read_bytes()),
            "image": image, "image_sha256": manifest["files"][image]["image_sha256"],
            "reference_id": "R022", "crop_xyxy": crop, "source_row": row,
            "generation": "Original photograph pixels with exact coordinate overlays. No generative editing."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--return-root",type=Path,required=True)
    p.add_argument("--image-root",type=Path,required=True)
    a=p.parse_args()
    gold,manifest=reference()
    ids=reference_ids(gold)
    outputs,anchors,details,returned,sources=load_outputs(a.return_root)
    expected=source_json("docs/thesis/evidence/annotation-inclusion-r102/summary.json")
    baseline={m:evaluate(gold,v,ids) for m,v in outputs.items()}
    assert all(v[0]==expected["measurements"]["r102"][m] for m,v in baseline.items())
    scenarios=[]
    all_rows={}
    for margin in (0,5,10):
        refs,rows=geometry(gold,margin)
        all_rows[str(margin)]=rows
        result={"padding_px":margin,"fronts":658,"partial_fronts":75,"complete_pairs":583,
                "hypothetical_only":bool(margin),"counts":{},"changes":{},"geometry":{}}
        for name,group in (("all_partial",rows),("partial_short_side_at_most_16px",[r for r in rows if r["original_short_side_px"] <= 16])):
            result["geometry"][name]={"fronts":len(group),
                "perfect_original_box_below_matching_iou":sum(r["perfect_original_box_iou_with_padded_reference"] < .5 for r in group),
                "median_perfect_original_box_iou":statistics.median(r["perfect_original_box_iou_with_padded_reference"] for r in group),
                "median_added_box_area_fraction":statistics.median(r["added_box_area_fraction"] for r in group),
                "fronts_with_more_overlapping_neighbours":sum(r["padded_overlap_neighbours"] > r["original_overlap_neighbours"] for r in group)}
        for model,preds in outputs.items():
            value=evaluate(refs,preds,ids) if margin else baseline[model]
            result["counts"][model]=counts(value[0])
            result["changes"][model]=compare(baseline[model],value,ids,ids,preds)
        scenarios.append(result)
    graphic=figure(a.image_root,manifest,all_rows["10"],ROOT/OUT/"target-context-example.png")
    summary={"schema":"context-target-padding-r103-v1","reference":REF,
        "parent_commit":"744a513fb989ce35f50f6cf4652c96d67dab6b07",
        "script_sha256":sha(Path(__file__).read_bytes()),"sources":sources,
        "reference_manifest_sha256":sha(source_bytes(REF+"/manifest.json")),
        "all_eight_r102_measurements_reproduced":True,"scenarios":scenarios,"figure":graphic,
        "label_files_written":0,"model_forwards":0,"training_updates":0,"prediction_changes":0,
        "interpretation":["Padding changes annotation geometry, not image context, resolution, weights or outputs.",
            "Added box area is geometric area outside the original box, not a measured rack-pixel or background fraction.",
            "Reference-box overlap is not a segmentation or physical ownership measurement.",
            "These are reused development images. No padded reference is adopted and no training benefit is established.",
            "All partial fronts are padded by the same declared margin. Model errors do not select the edited subset."]}
    write(ROOT/OUT/"padding-summary.json",summary)
    write(ROOT/OUT/"padding-geometry.json",all_rows)
    write(ROOT/OUT/"recorded-training-curves.json",training_curves(a.return_root))
    print(json.dumps({"scenarios":[{"padding":s["padding_px"],"geometry":s["geometry"],"main_qfl":s["counts"]["main_qfl"]} for s in scenarios],"figure":graphic["path"]},indent=2))


if __name__=="__main__":
    main()
