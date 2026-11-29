#!/usr/bin/env python3
"""Bounded, descriptive spatial-brightness audit of 20 frozen development photos.

No detector import, prediction generation, annotation mutation, cutoff search,
or training.  Existing outcomes are joined only after checking input identities.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess

import numpy as np
from PIL import Image, ImageDraw, __version__ as pillow_version


BANDS = ("top", "middle", "bottom")
RUNS = ("r76_native_decay", "r76_constant_many", "r77_native_decay", "r77_constant_many")
BRIGHT = "docs/thesis/evidence/size-brightness-r78"
RECEIPT = "docs/thesis/evidence/intensity-probe-r78-return/independent-validation.json"
LABELS = "data/reviews/fronts-2026-11-29-r73/labels"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows:
        raise ValueError("unexpected empty output: " + str(path))
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def stats(values):
    a = np.asarray(values, dtype=np.float64).ravel()
    if not len(a):
        return dict(n=0, mean=None, median=None, p10=None, p90=None, min=None, max=None)
    q = np.quantile(a, [0, .1, .5, .9, 1], method="linear")
    return dict(n=len(a), mean=float(a.mean()), median=float(q[2]),
                p10=float(q[1]), p90=float(q[3]), min=float(q[0]), max=float(q[4]))


def band_for_y(y, height=720):
    return BANDS[min(2, max(0, int(y * 3 / height)))]


def pixel_slice(box, width, height):
    left, top, right, bottom = box
    x0, x1 = [min(width, max(0, math.ceil(v - .5))) for v in (left, right)]
    y0, y1 = [min(height, max(0, math.ceil(v - .5))) for v in (top, bottom)]
    return x0, y0, x1, y1


def target_summary(rows):
    return dict(fronts=len(rows), images=len(set(r["image"] for r in rows)),
                any_run_missed=sum(r["missed_run_count"] > 0 for r in rows),
                all_four_runs_missed=sum(r["missed_run_count"] == 4 for r in rows),
                missed_presentations=sum(r["missed_run_count"] for r in rows),
                reference_region_brightness_median=stats([r["brightness_median"] for r in rows]),
                width_px=stats([r["width_px"] for r in rows]),
                height_px=stats([r["height_px"] for r in rows]),
                center_y_px=stats([r["center_y_px"] for r in rows]),
                misses_by_run={run: sum(not r[run + "_detected"] for r in rows) for run in RUNS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo, images, out = [p.resolve() for p in (args.repo, args.images, args.out)]
    out.mkdir(exist_ok=True, parents=True)
    source_commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    inputs = json.loads((repo / BRIGHT / "inputs.json").read_text())
    receipt = json.loads((repo / RECEIPT).read_text())
    assert receipt["status"] == "passed"
    saved_validation = json.loads((repo / BRIGHT / "validation.json").read_text())
    assert saved_validation["status"] == "passed"
    for name in ("inputs.json", "reference-cases.csv", "prediction-cases.csv", "per-image.csv"):
        assert sha(repo / BRIGHT / name) == saved_validation["outputs"][name]
    expected = {r["image"]: r for r in inputs["images"]}
    assert set(expected) == set(receipt["original_images_sha256"])
    assert len(expected) == 20
    input_paths = [BRIGHT + "/" + x for x in (
        "inputs.json", "protocol.json", "validation.json", "reference-cases.csv", "prediction-cases.csv", "per-image.csv")]
    input_paths += [RECEIPT]
    references = read_csv(repo / BRIGHT / "reference-cases.csv")
    per_image = read_csv(repo / BRIGHT / "per-image.csv")
    predictions = read_csv(repo / BRIGHT / "prediction-cases.csv")
    grouped = collections.defaultdict(list)
    for row in references:
        grouped[row["image"]].append(row)
    band_rows, target_rows, image_rows, image_identities = [], [], [], []
    max_brightness_discrepancy, max_box_discrepancy = 0., 0.
    sheet = Image.new("RGB", (1280, 1040), "white")
    draw = ImageDraw.Draw(sheet)

    for index, (image_id, spec) in enumerate(sorted(expected.items())):
        path = images / (image_id + ".png")
        image_sha = sha(path)
        assert image_sha == spec["sha256"] == receipt["original_images_sha256"][image_id]
        assert path.stat().st_size == spec["bytes"]
        label_rel = LABELS + "/" + image_id + ".txt"
        input_paths.append(label_rel)
        label_path = repo / label_rel
        assert sha(label_path) == spec["label_sha256"]
        labels = [[float(v) for v in line.split()] for line in label_path.read_text().splitlines() if line.strip()]
        assert len(labels) == spec["fronts"] == len(grouped[image_id])
        im = Image.open(path).convert("RGB")
        width, height = im.size
        assert (width, height) == (spec["width"], spec["height"]) == (1280, 720)
        rgb = np.asarray(im, dtype=np.float64)
        yprime = .2126 * rgb[:, :, 0] + .7152 * rgb[:, :, 1] + .0722 * rgb[:, :, 2]
        mask = np.zeros((height, width), dtype=bool)
        these_targets = []
        for old in grouped[image_id]:
            lab = labels[int(old["reference_index"])]
            assert len(lab) == 11 and lab[0] == 0
            assert lab[7] in (0., 2.) and lab[10] in (0., 2.)
            known = int(lab[7] > 0) + int(lab[10] > 0)
            assert known == int(old["known_corners"])
            box = [float(old[k]) for k in ("left_px", "top_px", "right_px", "bottom_px")]
            raw_box = [(lab[1] - lab[3] / 2) * width, (lab[2] - lab[4] / 2) * height,
                       (lab[1] + lab[3] / 2) * width, (lab[2] + lab[4] / 2) * height]
            discrepancy = max(abs(a - b) for a, b in zip(box, raw_box))
            max_box_discrepancy = max(max_box_discrepancy, discrepancy)
            assert discrepancy < 1e-7
            x0, y0, x1, y1 = pixel_slice(box, width, height)
            region = yprime[y0:y1, x0:x1]
            assert region.size == int(old["region_pixels"])
            brightness = float(np.median(region))
            delta = abs(brightness - float(old["brightness_median"]))
            max_brightness_discrepancy = max(max_brightness_discrepancy, delta)
            assert delta < 1e-8
            mask[y0:y1, x0:x1] = True
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            target = dict(image=image_id, reference_id=old["reference_id"], known_corners=known,
                          center_x_px=cx, center_y_px=cy, center_y_fraction=cy / height,
                          center_band=band_for_y(cy, height), center_half="upper" if cy < 360 else "lower",
                          left_px=box[0], top_px=box[1],
                          right_px=box[2], bottom_px=box[3], width_px=float(old["width_px"]),
                          height_px=float(old["height_px"]), brightness_median=brightness,
                          missed_run_count=int(old["missed_run_count"]))
            for run in RUNS:
                assert old[run + "_detected"] in ("True", "False")
                target[run + "_detected"] = old[run + "_detected"] == "True"
            assert target["missed_run_count"] == sum(not target[r + "_detected"] for r in RUNS)
            for b, name in enumerate(BANDS):
                target[name + "_fraction_of_reference_region_pixels"] = (
                    max(0, min(y1, (b + 1) * 240) - max(y0, b * 240)) * max(0, x1 - x0) / region.size)
            these_targets.append(target)
            target_rows.append(target)

        for b, band in enumerate(BANDS):
            ya, yb = b * 240, (b + 1) * 240
            band_data, band_mask = yprime[ya:yb], mask[ya:yb]
            for population, values in (("all_pixels", band_data.ravel()),
                                       ("reference_rectangle_union", band_data[band_mask]),
                                       ("reference_rectangle_complement", band_data[~band_mask])):
                band_rows.append(dict(image=image_id, band=band, rows_start_inclusive=ya,
                                      rows_end_exclusive=yb, population=population, **stats(values)))

        image_row = dict(image=image_id, fronts=len(these_targets),
                         any_missed_fronts=sum(r["missed_run_count"] > 0 for r in these_targets),
                         all_runs_missed_fronts=sum(r["missed_run_count"] == 4 for r in these_targets))
        for population in ("all_pixels", "reference_rectangle_union", "reference_rectangle_complement"):
            selected = {r["band"]: r for r in band_rows if r["image"] == image_id and r["population"] == population}
            for band in BANDS:
                image_row[population + "_" + band + "_median"] = selected[band]["median"]
                image_row[population + "_" + band + "_pixels"] = selected[band]["n"]
            a, b = selected["top"]["median"], selected["bottom"]["median"]
            image_row[population + "_bottom_minus_top_median"] = None if a is None or b is None else b - a
        for band in BANDS:
            rows_here = [r for r in these_targets if r["center_band"] == band]
            image_row["target_center_" + band + "_fronts"] = len(rows_here)
            image_row["target_center_" + band + "_median_of_front_brightness_medians"] = stats([r["brightness_median"] for r in rows_here])["median"]
        a = image_row["target_center_top_median_of_front_brightness_medians"]
        b = image_row["target_center_bottom_median_of_front_brightness_medians"]
        image_row["target_center_bottom_minus_top_median"] = None if a is None or b is None else b - a
        image_rows.append(image_row)
        image_identities.append(dict(image=image_id, original_path=str(path), sha256=image_sha,
                                     width=width, height=height, fronts=len(labels),
                                     label_path=label_rel, label_sha256=sha(label_path)))
        sheet.paste(im.resize((320, 180)), ((index % 4) * 320, (index // 4) * 208))
        draw.text(((index % 4) * 320 + 8, (index // 4) * 208 + 184), image_id, fill="black")

    assert len(target_rows) == 658
    assert collections.Counter(r["known_corners"] for r in target_rows) == {0: 18, 1: 57, 2: 583}
    for check in per_image:
        rows = [r for r in target_rows if r["image"] == check["image"]]
        assert len(rows) == int(check["gold_count"])
        assert sum(not r[check["run"] + "_detected"] for r in rows) == int(check["fn"])
        for k in (0, 1, 2):
            selected = [r for r in rows if r["known_corners"] == k]
            assert len(selected) == int(check[f"known_{k}_fronts"])
            assert sum(not r[check["run"] + "_detected"] for r in selected) == int(check[f"known_{k}_missed"])
        selected_predictions = [r for r in predictions if r["image"] == check["image"] and r["run"] == check["run"]]
        categories = collections.Counter(r["category"] for r in selected_predictions)
        assert len(selected_predictions) == int(check["prediction_count"])
        assert categories["matched"] == int(check["tp"])
        assert categories["duplicate"] == int(check["duplicate_fp"])
        assert categories["other_extra"] == int(check["other_fp"])

    all_strata = {}
    for known in ("all", 0, 1, 2):
        sel = [r for r in target_rows if known == "all" or r["known_corners"] == known]
        all_strata[str(known)] = dict(overall=target_summary(sel), by_center_band={
            band: target_summary([r for r in sel if r["center_band"] == band]) for band in BANDS},
            by_center_half={half: target_summary([r for r in sel if r["center_half"] == half]) for half in ("upper", "lower")})

    paired_target_rows = []
    for known in ("all", 0, 1, 2):
        for image_id in expected:
            selected = [r for r in target_rows if r["image"] == image_id and
                        (known == "all" or r["known_corners"] == known)]
            top = [r["brightness_median"] for r in selected if r["center_band"] == "top"]
            bottom = [r["brightness_median"] for r in selected if r["center_band"] == "bottom"]
            if top and bottom:
                paired_target_rows.append(dict(image=image_id, known_corners=known, top_n=len(top),
                                               bottom_n=len(bottom), top_median=float(np.median(top)),
                                               bottom_median=float(np.median(bottom)),
                                               bottom_minus_top=float(np.median(bottom) - np.median(top))))
    paired_by_known = {}
    for known in ("all", 0, 1, 2):
        values = [r["bottom_minus_top"] for r in paired_target_rows if r["known_corners"] == known]
        paired_by_known[str(known)] = dict(bottom_minus_top=stats(values),
                                          bottom_darker=sum(v < 0 for v in values),
                                          bottom_brighter=sum(v > 0 for v in values), equal=sum(v == 0 for v in values))

    photo_differences = {}
    for population in ("all_pixels", "reference_rectangle_union", "reference_rectangle_complement", "target_center"):
        key = population + "_bottom_minus_top_median"
        values = [r[key] for r in image_rows if r[key] is not None]
        photo_differences[population] = dict(bottom_minus_top=stats(values),
                                           bottom_darker=sum(x < 0 for x in values),
                                           equal=sum(x == 0 for x in values),
                                           bottom_brighter=sum(x > 0 for x in values),
                                           missing_photos=len(image_rows) - len(values))

    contrasts = []
    for run in RUNS:
        for image_id in expected:
            for known in (0, 1, 2):
                for band in ("all",) + BANDS:
                    selected = [r for r in target_rows if r["image"] == image_id and r["known_corners"] == known
                                and (band == "all" or r["center_band"] == band)]
                    hit = [r for r in selected if r[run + "_detected"]]
                    miss = [r for r in selected if not r[run + "_detected"]]
                    if not hit or not miss:
                        continue
                    contrasts.append(dict(run=run, image=image_id, known_corners=known, center_band=band,
                                          matched_n=len(hit), missed_n=len(miss),
                                          missed_minus_matched_median_brightness=float(np.median([r["brightness_median"] for r in miss]) - np.median([r["brightness_median"] for r in hit])),
                                          missed_minus_matched_median_y_px=float(np.median([r["center_y_px"] for r in miss]) - np.median([r["center_y_px"] for r in hit]))))
    prediction_bands = []
    for run in RUNS:
        for category in sorted(set(r["category"] for r in predictions)):
            for band in BANDS:
                selected = [r for r in predictions if r["run"] == run and r["category"] == category
                            and band_for_y((float(r["top_px"]) + float(r["bottom_px"])) / 2) == band]
                prediction_bands.append(dict(run=run, category=category, center_band=band,
                                             predictions=len(selected), images=len(set(r["image"] for r in selected)),
                                             median_brightness=stats([float(r["brightness_median"]) for r in selected])["median"]))

    protocol = dict(schema="local-spatial-brightness-r81-exploratory-protocol-v1",
                    purpose="Design input for possible local intensity preprocessing. Not detector performance evidence.",
                    measurement="Yprime = 0.2126 Rprime + 0.7152 Gprime + 0.0722 Bprime, stored RGB 0..255, no linearization or profile conversion.",
                    partitions={"top": [0, 240], "middle": [240, 480], "bottom": [480, 720]},
                    secondary_target_partition={"upper_half": [0, 360], "lower_half": [360, 720]},
                    pixel_region_rule="Pixel centres within half-open reference boxes: ceil(edge - 0.5), clipped to image bounds.",
                    population_rules="Reference rectangle union and its complement are geometry masks, not cassette material/background segmentation.",
                    target_assignment="Band containing reference bounding-box centre. Pixel overlap fractions are also retained.",
                    outcomes="Four cached gain=1.0 seed-by-arm detector outcomes from the existing size-brightness evidence, verified against existing per-image counts.",
                    comparisons="Per-photo bottom-minus-top medians; strata by known-corner count; within-photo and within-known-count comparisons retained. Equal thirds are exploratory summaries, not a learned gate.",
                    model_forwards=0, optimizer_updates=0, annotation_changes=0, threshold_searches=0,
                    no_inference="No intensity filter is applied and no claim of detector benefit can follow from this audit.",
                    limitations=[
                        "Encoded brightness is not physical illuminance, calibrated luminance, material reflectance, or a visibility measure.",
                        "Rectangle masks contain mixed materials; their complement also contains rack, surroundings, and unannotated non-target surfaces.",
                        "Spatial bands confound camera pose, target size and distribution, shadows, gripper position, exposure, and scene content.",
                        "Known-corner availability is an annotation attribute, not measured occlusion fraction.",
                        "Twenty reused development photographs and repeated model outcomes are not independent fresh samples.",
                        "A moving arm-mounted camera does not imply a fixed relation between image row and scene illumination.",
                        "No brightness cutoff, spatial gate, inference policy, or deployment change is selected by these descriptive data."])
    summary = dict(schema="local-spatial-brightness-r81-exploratory-result-v1", status="complete",
                   source_commit=source_commit, script_sha256=sha(__file__),
                   dependencies=dict(python=platform.python_version(), numpy=np.__version__, pillow=pillow_version),
                   inputs_sha256={name: sha(repo / name) for name in sorted(input_paths)},
                   images=image_identities, validation=dict(images=20, empty_images=3, fronts=658,
                       known_0=18, known_1=57, known_2=583, cached_runs=4,
                       max_reference_box_discrepancy_px=max_box_discrepancy,
                       max_reference_brightness_discrepancy=max_brightness_discrepancy,
                       cached_per_image_miss_counts_verified=True, model_forwards=0, optimizer_updates=0),
                   bottom_minus_top_by_photo=photo_differences,
                   target_brightness_paired_by_photo_and_known_corners=paired_by_known,
                   target_strata=all_strata,
                   unique_ever_missed=sum(r["missed_run_count"] > 0 for r in target_rows),
                   unique_always_missed=sum(r["missed_run_count"] == 4 for r in target_rows),
                   prediction_region_bands=prediction_bands)
    write_json(out / "protocol.json", protocol)
    write_json(out / "summary.json", summary)
    write_csv(out / "per-image.csv", image_rows)
    write_csv(out / "row-band-pixels.csv", band_rows)
    write_csv(out / "reference-regions.csv", target_rows)
    write_csv(out / "ever-missed-locations.csv", [r for r in target_rows if r["missed_run_count"] > 0])
    write_csv(out / "within-image-known-corner-contrasts.csv", contrasts)
    write_csv(out / "paired-top-bottom-target-regions.csv", paired_target_rows)
    write_csv(out / "prediction-region-bands.csv", prediction_bands)
    sheet.save(out / "contact-original-20.png")
    output_names = ["protocol.json", "summary.json", "per-image.csv", "row-band-pixels.csv",
                    "reference-regions.csv", "ever-missed-locations.csv", "within-image-known-corner-contrasts.csv",
                    "paired-top-bottom-target-regions.csv", "prediction-region-bands.csv", "contact-original-20.png"]
    write_json(out / "output-hashes.json", {name: sha(out / name) for name in output_names})
    print(json.dumps({"output": str(out), "source_commit": source_commit,
                      "checks": summary["validation"], "bottom_minus_top": photo_differences}, indent=2))


if __name__ == "__main__":
    main()
