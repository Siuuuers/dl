#!/usr/bin/env python3
"""Exact-pixel diagnostic displays. This script performs no model inference."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

CASES = [
    ("new_000008/R011", "r77_native_decay", "Darkening loses the ten-pixel corner tolerance"),
    ("new_000007/R013", "r77_native_decay", "Brightening loses a thin front with two known corners"),
    ("new_000011/R059", "r76_constant_many", "A partial-front recovery crosses the overlap cutoff narrowly"),
]
GAINS = ["1.0", "0.8", "1.2"]
GREEN, ORANGE = "#00865A", "#D44A00"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def overlap(a, b):
    area = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - area
    return area / union if union > 0 else 0.


def errors(ref, pred):
    result = []
    for r, p in zip(ref["keypoints"], pred["keypoints"]):
        ok = r[2] > 0 and p[2] >= .5 and all(math.isfinite(v) for v in p)
        ok = ok and 0 <= p[0] < 1280 and 0 <= p[1] < 720
        result.append(math.hypot(p[0]-r[0], p[1]-r[1]) if ok else None)
    return result


def draw_overlay(ax, record):
    ref, pred = record["reference"], record["display_prediction"]
    for target, color, style in ((ref, GREEN, "-"), (pred, ORANGE, "-" if record["detected"] else "--")):
        x0, y0, x1, y1 = target["bbox_xyxy"]
        ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor=color, lw=1.8, ls=style))
    for r, p in zip(ref["keypoints"], pred["keypoints"]):
        if r[2] <= 0:
            continue
        ax.plot(r[0], r[1], "o", ms=8, mfc="none", mec=GREEN, mew=1.8)
        if p[2] >= .5 and all(math.isfinite(v) for v in p):
            ax.plot([r[0], p[0]], [r[1], p[1]], color=ORANGE, lw=1.1)
            ax.plot(p[0], p[1], "x", ms=7, color=ORANGE, mew=1.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--return-dir", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    evidence = args.repo / "docs/thesis/evidence/intensity-probe-r78-return"
    paths = {
        "changed_cases": evidence / "independent-primary-changed-cases.json",
        "independent_cases": evidence / "independent-reference-cases.json.gz",
        "photometry": evidence / "photometry.json",
        "replay_details": args.return_dir / "replay-details.json.gz",
        "independent_validation": evidence / "independent-validation.json",
    }
    changed = read(paths["changed_cases"])
    independent = read(paths["independent_cases"])
    photometry = read(paths["photometry"])
    replay = read(paths["replay_details"])
    validation = read(paths["independent_validation"])
    assert validation["status"] == "passed"
    args.out.mkdir(parents=True, exist_ok=True)
    data = {"schema": "intensity-case-panels-r79-v1", "input_sha256": {k: sha(p) for k, p in paths.items()},
            "display_only": True, "model_forwards": 0, "annotation_changes": False,
            "view": "two_view", "reference": "r73", "cases": []}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    for identity, model, subtitle in CASES:
        example = next(r for r in changed if r["id"] == identity and r["model"] == model and r["view"] == "two_view")
        base = example["baseline"]
        ref, imname, ri = base["reference"], base["image"], base["reference_index"]
        image_path = args.images / (imname + ".png")
        rgb = np.asarray(Image.open(image_path).convert("RGB"))
        assert rgb.shape == (720, 1280, 3)
        bx0, by0, bx1, by1 = ref["bbox_xyxy"]
        xs = (np.arange(1280, dtype=np.float64) + .5 >= bx0) & (np.arange(1280, dtype=np.float64) + .5 < bx1)
        ys = (np.arange(720, dtype=np.float64) + .5 >= by0) & (np.arange(720, dtype=np.float64) + .5 < by1)
        reference_region = ys[:, None] & xs[None, :]
        reference_pixels = int(reference_region.sum())
        assert reference_pixels > 0
        rows, arrays = [], []
        for gain in GAINS:
            c = next(r for r in independent[model]["r73"][gain]["two_view"] if r["image"] == imname and r["reference_index"] == ri)
            predictions = replay[model]["predictions"][gain]["two_view"][imname]
            pi = c["prediction_index"] if c["detected"] else max(range(len(predictions)), key=lambda i: overlap(ref["bbox_xyxy"], predictions[i]["bbox_xyxy"]))
            pred = predictions[pi]
            err = errors(ref, pred)
            if c["detected"] and c["complete_reference"]:
                assert all(v is not None for v in err)
                assert abs(max(err) - c["maximum_corner_error_px"]) < 1e-11
            output = rgb.copy() if gain == "1.0" else np.clip(np.rint(rgb.astype(np.float64)*float(gain)), 0, 255).astype(np.uint8)
            scaled = rgb.astype(np.float64)*float(gain)
            clipped = np.any((scaled < 0) | (scaled > 255), axis=2)
            full_clipped_fraction = float(clipped.mean())
            assert abs(full_clipped_fraction-photometry[gain][imname]["clipped_any_pixel_fraction"]) < 1e-15
            ref_clipped_pixels = int((clipped & reference_region).sum())
            digest = hashlib.sha256(np.ascontiguousarray(output[:, :, ::-1]).tobytes()).hexdigest()
            assert digest == photometry[gain][imname]["transformed_bgr_sha256"]
            for change in changed:
                if change["id"] == identity and change["model"] == model and change["view"] == "two_view" and change["gain"] == gain:
                    expected = change["changed"]
                    assert c["detected"] == expected["detected"]
                    expected_pred = expected["prediction"] if expected["detected"] else expected["highest_overlap_retained"][0]["prediction"]
                    assert pred == expected_pred
            rows.append({"gain": gain, **c, "reference": ref, "display_prediction_index": pi,
                         "display_prediction": pred, "selection": "accepted match" if c["detected"] else "greatest-overlap retained candidate, not a match",
                         "display_iou": overlap(ref["bbox_xyxy"], pred["bbox_xyxy"]),
                         "display_known_corner_distances_px": err,
                         "distances_are_official_errors": c["detected"],
                         "full_image_newly_clipped_any_pixel_fraction": full_clipped_fraction,
                         "reference_region_pixels": reference_pixels,
                         "reference_region_newly_clipped_any_pixels": ref_clipped_pixels,
                         "reference_region_newly_clipped_any_pixel_fraction": ref_clipped_pixels/reference_pixels,
                         "transformed_bgr_sha256": digest})
            arrays.append(output)
        boxes = [ref["bbox_xyxy"]] + [r["display_prediction"]["bbox_xyxy"] for r in rows]
        x0 = max(0, int(math.floor(min(b[0] for b in boxes))) - 24)
        y0 = max(0, int(math.floor(min(b[1] for b in boxes))) - 20)
        x1 = min(1280, int(math.ceil(max(b[2] for b in boxes))) + 24)
        y1 = min(720, int(math.ceil(max(b[3] for b in boxes))) + 20)
        bounds = [x0, y0, x1, y1]
        fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.4), squeeze=False)
        for j, (r, output) in enumerate(zip(rows, arrays)):
            for i in range(2):
                ax = axes[i, j]
                ax.imshow(output[y0:y1, x0:x1], extent=(x0, x1, y1, y0), interpolation="nearest", aspect="equal")
                ax.set_xlim(x0, x1)
                ax.set_ylim(y1, y0)
                ax.tick_params(labelsize=8)
                ax.set_xlabel("Original-image x (px)", fontsize=9)
                if j == 0:
                    ax.set_ylabel("Original-image y (px)", fontsize=9)
            axes[0, j].set_title("Original pixels (gain 1.0)" if r["gain"] == "1.0" else "Exact gain " + r["gain"] + " pixels", fontsize=12, fontweight="bold", pad=9)
            draw_overlay(axes[1, j], r)
            status = "MATCHED" if r["detected"] else "MISSED: candidate shown"
            distances = "  ".join(f"{side} " + ("unavailable" if value is None else f"{value:.2f} px") for side, value in zip(("L", "R"), r["display_known_corner_distances_px"]))
            prefix = "Corner errors: " if r["detected"] else "Candidate distances: "
            axes[1, j].set_title(f"{status} | IoU {r['display_iou']:.6f}\nScore {r['display_prediction']['confidence']:.4f}\n{prefix}{distances}", fontsize=10, pad=9, linespacing=1.35)
        seed, arm = ("47" if model.startswith("r77") else "46"), ("native decay" if model.endswith("native_decay") else "constant weight")
        fig.suptitle(f"{identity} — {subtitle}\nSeed {seed}, {arm}, original-view boxes with averaged corners", fontsize=14, fontweight="bold", y=.98)
        handles = [Line2D([0], [0], color=GREEN, lw=1.8, marker="o", mfc="none", label="Reference box / observed corner"),
                   Line2D([0], [0], color=ORANGE, lw=1.8, marker="x", label="Matched prediction / predicted corner"),
                   Line2D([0], [0], color=ORANGE, lw=1.8, ls="--", label="Greatest-overlap candidate when missed")]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .047), ncol=3, frameon=False, fontsize=9)
        fig.text(.5, .018, "Display crops do not enter inference. Coordinates use the original 1280 × 720 image, x right and y down. No annotation change.", ha="center", fontsize=9)
        fig.subplots_adjust(left=.055, right=.985, top=.83, bottom=.17, hspace=.63, wspace=.24)
        destination = args.out / (identity.replace("/", "-") + ".png")
        fig.savefig(destination, dpi=180, facecolor="white", metadata={"Software": "matplotlib exact-pixel scientific diagnostic"})
        plt.close(fig)
        data["cases"].append({"id": identity, "model": model, "image_sha256": sha(image_path), "crop_xyxy": bounds,
                               "reference_region_rule": "Pixel centres (x+0.5,y+0.5) in the half-open fixed original reference rectangle. Clipping means pre-rounding scaled value outside [0,255] in any channel.",
                               "panel": destination.name, "panel_sha256": sha(destination), "gains": rows})
    data["builder_sha256"] = sha(Path(__file__))
    (args.out / "case-data.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "passed", "panels": len(data["cases"]), "gain_pixel_hashes_verified": 9,
                      "corner_errors_recomputed": True, "case_data_sha256": sha(args.out / "case-data.json")}, indent=2))


if __name__ == "__main__":
    main()
