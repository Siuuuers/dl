#!/usr/bin/env python3
"""Select and render a bounded training-label review without changing labels.

Run --phase raw first and inspect original pixels before --phase overlay.
The helper chooses rows using geometry only, never model outputs.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
STAGING_SHA = "e99320d759cebea32d7be25b5efe07fb3b4c9b91012dbbec72cc10272d00f959"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def selection(return_root):
    data = (return_root / "staging.json").read_bytes()
    assert sha(data) == STAGING_SHA
    staging = json.loads(data)
    rows, files = [], {}
    for entry in staging["roles"]["reference"]:
        if entry["split"] != "train":
            continue
        data = (return_root / "datasets/reference" / entry["label"]).read_bytes()
        assert sha(data) == entry["label_sha256"]
        files[entry["id"]] = entry
        for i, line in enumerate(data.decode().splitlines()):
            q = list(map(float, line.split()))
            cx, cy, w, h = q[1:5]
            box = [(cx-w/2)*1280, (cy-h/2)*720, (cx+w/2)*1280, (cy+h/2)*720]
            points = [[q[5]*1280, q[6]*720, int(q[7])], [q[8]*1280, q[9]*720, int(q[10])]]
            rows.append(dict(image=entry["id"], reference_id=f"R{i+1:03d}", row=i+1,
                             known_corners=sum(p[2] == 2 for p in points), box=box, points=points,
                             width=w*1280, height=h*720, area=w*1280*h*720,
                             label_sha256=entry["label_sha256"], image_sha256=entry["image_sha256"],
                             source=entry["image_source"], raw_label=line))
    assert len(files) == 142 and len(rows) == 3999
    partial = sorted((r for r in rows if r["known_corners"] < 2), key=lambda r: (min(r["width"], r["height"]), r["image"], r["row"]))
    interior_partial = [r for r in partial if r["box"][0] > 0 and r["box"][1] > 0 and r["box"][2] < 1280 and r["box"][3] < 720]
    seeds = [(partial[0], "Shortest partial box"),
             (next(r for r in partial if r["image"] != partial[0]["image"]), "Next shortest partial box in a different photograph"),
             (max(interior_partial, key=lambda r:r["area"]), "Largest-area interior partial box"),
             (max((r for r in partial if r["known_corners"] == 0), key=lambda r:r["area"]), "Largest-area box with zero annotated corners")]
    chosen = []
    for target, reason in seeds:
        chosen.append(dict(target, selection_reason=reason))
        def distance(other):
            a, b = target["box"], other["box"]
            return ((a[0]+a[2]-b[0]-b[2])/2)**2 + ((a[1]+a[3]-b[1]-b[3])/2)**2
        control = min((r for r in rows if r["image"] == target["image"] and r["known_corners"] == 2), key=lambda r:(distance(r), r["row"]))
        chosen.append(dict(control, selection_reason="Nearest complete-corner geometric control for " + target["reference_id"]))
    images = {r["image"] for r in chosen}
    eligible = [r for r in rows if r["known_corners"] == 2 and min(r["width"], r["height"]) > 16
                and r["box"][0] > 0 and r["box"][1] > 0 and r["box"][2] < 1280 and r["box"][3] < 720
                and r["source"].startswith("data/")]
    ordered = sorted(eligible, key=lambda r:sha(("r104-unflagged-104|" + r["image"] + "|" + str(r["row"])).encode()))
    for r in ordered:
        if r["image"] not in images:
            chosen.append(dict(r, selection_reason="Hash-ordered unflagged complete-corner sample"))
            images.add(r["image"])
            if len(chosen) == 10:
                break
    for row in chosen:
        b = row["box"]
        row["crop_xyxy"] = [max(0, math.floor(b[0]-45)), max(0, math.floor(b[1]-45)),
                            min(1280, math.ceil(b[2]+45)), min(720, math.ceil(b[3]+45))]
    return {"schema":"training-label-review-selection-r104-v1", "staging_sha256":STAGING_SHA,
            "training_photographs":142, "training_fronts":3999,
            "known_corner_counts":dict(sorted(Counter(r["known_corners"] for r in rows).items())),
            "selected_rows":10, "selected_photographs":len(images), "model_outputs_used":False,
            "selection_uses_label_geometry":True, "labels_changed":0, "rows":chosen}


def render(selection_record, image_root, phase):
    fig, axes = plt.subplots(5, 2, figsize=(11.7, 14.5), dpi=140)
    for ax, row in zip(axes.flat, selection_record["rows"]):
        source = image_root / (row["image"] + ".png")
        assert sha(source.read_bytes()) == row["image_sha256"]
        original = Image.open(source).convert("RGB")
        assert original.size == (1280,720)
        crop = row["crop_xyxy"]
        ax.imshow(original.crop(crop), extent=(crop[0],crop[2],crop[3],crop[1]), interpolation="nearest")
        if phase == "overlay":
            b = row["box"]
            ax.add_patch(Rectangle((b[0],b[1]), b[2]-b[0],b[3]-b[1], fill=False, color="#e67300", linewidth=1.8))
            for i,(x,y,v) in enumerate(row["points"]):
                if v == 2:
                    ax.scatter([x],[y],s=25,c="#8b28a6",edgecolors="white",linewidths=.5,zorder=4)
                    ax.annotate("L" if i == 0 else "R",(x,y),xytext=(4,-10),textcoords="offset points",fontsize=7,color="#6f1c85")
        ax.set_title(row["image"]+" / "+row["reference_id"]+"  | known corners "+str(row["known_corners"]),fontsize=9)
        ax.set_xlim(crop[0],crop[2]);ax.set_ylim(crop[3],crop[1]);ax.tick_params(labelsize=7)
        ax.set_xlabel("Original x (px)",fontsize=8);ax.set_ylabel("Original y (px)",fontsize=8)
    title = "Original-pixel training review — no annotation overlay" if phase == "raw" else "Current reviewed training labels — no proposed edits applied"
    fig.suptitle(title,fontsize=14,y=.995)
    fig.text(.5,.009,"10 geometry-selected rows in 6 photographs. No predictions shown. Display crops preserve the original image evidence.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.025,1,.975),h_pad=2)
    name = "training-review-originals.png" if phase == "raw" else "training-review-labels.png"
    dest = OUT/name
    fig.savefig(dest,facecolor="white",metadata={"Software":"Matplotlib original photograph pixels and coordinate overlays"})
    plt.close(fig)
    return {"path":str(dest.relative_to(ROOT)),"sha256":sha(dest.read_bytes()),"phase":phase}


def priorities(selection_record, image_root):
    fig, axes = plt.subplots(2,2,figsize=(10.8,6.8),dpi=160)
    cases = [("new_000041","R009","R008",[595,390,805,495]),
             ("new_000114","R007","R008",[580,0,790,65])]
    for pair, (identity,question,control,crop) in zip(axes,cases):
        rows = {r["reference_id"]:r for r in selection_record["rows"] if r["image"] == identity}
        source = image_root/(identity+".png")
        assert sha(source.read_bytes()) == rows[question]["image_sha256"]
        pixels = Image.open(source).convert("RGB").crop(crop)
        for j, ax in enumerate(pair):
            ax.imshow(pixels,extent=(crop[0],crop[2],crop[3],crop[1]),interpolation="nearest")
            if j:
                for ref,color in [(control,"#1879ad"),(question,"#e67300")]:
                    b=rows[ref]["box"]
                    ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor=color,linewidth=2))
            ax.set_xlim(crop[0],crop[2]);ax.set_ylim(crop[3],crop[1]);ax.tick_params(labelsize=8)
            ax.set_xlabel("Original x (px)",fontsize=9);ax.set_ylabel("Original y (px)",fontsize=9)
            ax.set_title(identity+" — "+("original pixels" if not j else f"orange {question}; blue {control}"),fontsize=10)
    fig.suptitle("Two ownership questions for adjudication",fontsize=14,y=.99)
    fig.text(.5,.025,"Current training labels only. Neither row is deleted or amended. Box overlap alone does not establish a duplicate.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.95),h_pad=2)
    dest=OUT/"training-label-review-priorities.png"
    fig.savefig(dest,facecolor="white",metadata={"Software":"Matplotlib original photograph pixels and current annotation overlays"})
    plt.close(fig)
    return {"path":str(dest.relative_to(ROOT)),"sha256":sha(dest.read_bytes()),"phase":"priorities"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--return-root",type=Path,required=True)
    parser.add_argument("--image-root",type=Path,required=True)
    parser.add_argument("--phase",choices=["raw","overlay","priorities"],required=True)
    args = parser.parse_args()
    result = selection(args.return_root)
    result["helper_sha256"] = sha(Path(__file__).read_bytes())
    (OUT/"training-review-selection.json").write_text(json.dumps(result,indent=2)+"\n")
    result_file = priorities(result,args.image_root) if args.phase == "priorities" else render(result,args.image_root,args.phase)
    print(json.dumps(result_file,indent=2))


if __name__ == "__main__":
    main()
