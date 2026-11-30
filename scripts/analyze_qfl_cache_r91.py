#!/usr/bin/env python3
"""Verify the R90 return and inspect its saved heads and background budget.

NumPy and the project's frozen scorers only. No model loads, forwards, updates,
new thresholds, annotation amendments, or claim of native Torch top-k replay.
The one-class top-300 selection is reconstructed and score ties are audited.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import stat
import subprocess
import sys
import zipfile

sys.dont_write_bytecode = True
import numpy as np
from analyze_qfl_assignment_r90 import terms, prediction
from evaluate_pose import parse_pose_labels
from pose_scoring import _box_iou
from run_corner_average_r58 import score_image_counting_clipped

RETURN_COMMIT = "49a46bbc1d41c6a7e7c4c8cb64124079e70878e1"
SOURCE_COMMIT = "9f8c710fb2f14f14c9508c3206af905088e1a239"
ARCHIVE_SHA = "83e215e7a8ec349de9283bf7d118902e00e20efe96980cf4abac11ecb0578966"
MANIFEST_SHA = "1b38fc324b3d3466f202a182d4ad8abb22c0842b476218fae48893aad83e1d26"
PREFIX = "baomai-qfl-assignment-r90"
ROOT = Path(__file__).resolve().parents[1]


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def write(path, value):
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    path.write_bytes(data)


def verify_return(directory, work, check_git=True):
    manifest_path = directory / (PREFIX + "-return-manifest.json")
    require(sha(manifest_path.read_bytes()) == MANIFEST_SHA, "Return manifest changed")
    manifest = read(manifest_path)
    require([p["index"] for p in manifest["parts"]] == list(range(1, 9)), "Part order differs")
    aggregate = hashlib.sha256()
    total = 0
    for spec in manifest["parts"]:
        data = (directory / spec["file"]).read_bytes()
        require(len(data) == spec["bytes"] and sha(data) == spec["sha256"], "Wrapper differs")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            require(z.namelist() == [spec["member"]], "Wrapper members differ")
            data = z.read(spec["member"])
        require(len(data) == spec["member_bytes"] and sha(data) == spec["member_sha256"], "Part differs")
        aggregate.update(data)
        total += len(data)
    require(total == manifest["archive"]["bytes"] == 150088271 and
            aggregate.hexdigest() == manifest["archive"]["sha256"] == ARCHIVE_SHA, "Archive differs")
    archive_path = directory / manifest["archive"]["file"]
    require(sha(archive_path.read_bytes()) == ARCHIVE_SHA, "Reassembled file differs")
    with zipfile.ZipFile(archive_path) as z:
        names = z.namelist()
        require(len(set(names)) == len(names), "Duplicate archive members")
        require(sum(i.file_size for i in z.infolist()) < 800000000, "Unexpected expanded archive size")
        for info in z.infolist():
            p = Path(info.filename)
            require(not p.is_absolute() and ".." not in p.parts and "\\" not in info.filename and
                    not stat.S_ISLNK(info.external_attr >> 16), "Unsafe archive member")
            require((work / p).read_bytes() == z.read(info.filename), "Extracted bytes differ: " + info.filename)
    spec = manifest["verification"]
    data = (directory / spec["file"]).read_bytes()
    require(len(data) == spec["bytes"] and sha(data) == spec["sha256"], "Receipt differs")
    inventory = read(work / "inventory.json")
    for name, item in inventory.items():
        p = Path(name)
        require(not p.is_absolute() and ".." not in p.parts and "\\" not in name, "Unsafe member")
        data = (work / p).read_bytes()
        require(len(data) == item["bytes"] and sha(data) == item["sha256"], "Inventory differs: " + name)
    source = read(work / "source.json")
    require(source["commit"] == SOURCE_COMMIT, "Source pin differs")
    for name, expected in source["files_sha256"].items():
        require(sha((work / "source" / name).read_bytes()) == expected, "Embedded source differs: " + name)
        require(sha((ROOT / name).read_bytes()) == expected, "Executed dependency or fixed evidence differs: " + name)
        if check_git:
            data = subprocess.check_output(["git", "show", SOURCE_COMMIT + ":" + name], cwd=ROOT)
            require(sha(data) == expected, "Published source differs: " + name)
    states = read(work / "states.json")
    for row in states.values():
        require(row["before_sha256"] == row["after_sha256"] and
                row["all_named_parameters_and_buffers_before_sha256"] ==
                row["all_named_parameters_and_buffers_after_sha256"] and
                row["image_forwards"] == 20 and row["optimizer_updates"] == row["model_backwards"] == 0,
                "Recorded frozen-state invariant differs")
    return {"status": "passed", "return_commit": RETURN_COMMIT, "archive_sha256": ARCHIVE_SHA,
            "archive_bytes": total, "wrapper_and_member_hashes_verified": 8,
            "inventory_files_verified": len(inventory), "source_commit": SOURCE_COMMIT,
            "extracted_members_bound_to_verified_archive": len(names),
            "embedded_source_files_verified": len(source["files_sha256"]),
            "current_dependency_and_evidence_files_verified": len(source["files_sha256"]),
            "source_files_compared_to_published_git": check_git,
            "recorded_frozen_state_checks_passed": True,
            "new_model_forwards": 0, "new_optimizer_updates": 0,
            "limitation": "Verifies saved bytes and records. Does not repeat the producer's native Torch assignment or forwards."}


def nms_indices(records, threshold):
    kept = []
    for i in sorted(range(len(records)), key=lambda i: (-records[i]["confidence"], i)):
        if not any(_box_iou(records[i]["bbox_xyxy"], records[j]["bbox_xyxy"]) > threshold for j in kept):
            kept.append(i)
    return kept


def reference_id(image, i):
    return f"{image}/R{i + 1:03d}"


def crossover():
    lo, hi = .5, .99
    for _ in range(80):
        p = (lo + hi) / 2
        ratio = p * p - 2 * p * (1 - p) * np.log1p(-p)
        if ratio > 1:
            hi = p
        else:
            lo = p
    return (lo + hi) / 2


def analyze(work, output):
    observations = {(r["checkpoint"], r["image_id"], r["branch"], r["reference"]): r
                    for r in read(work / "images.json")}
    plan = read(work / "plan.json")
    images = [r["id"] for r in plan["entries"]]
    references = {ref: {i: parse_pose_labels((work / "dataset/labels" / ref / (i + ".txt")).read_text(),
                                            1280, 720, i) for i in images} for ref in ("r50", "r73")}
    recorded = read(work / "outputs.json.gz")
    summary = read(work / "summary.json")
    boundary = crossover()
    bins = [("p_below_0.001", 0., .001), ("p_0.001_to_0.01", .001, .01),
            ("p_0.01_to_0.1", .01, .1), ("p_0.1_to_0.25", .1, .25),
            ("p_0.25_to_crossover", .25, boundary), ("p_at_or_above_crossover", boundary, 1.00001)]
    budgets = defaultdict(Counter)
    image_budgets = []
    head_totals = defaultdict(Counter)
    head_cases, topk_checks, selected_rows = {}, [], []
    replay_checks = []
    for role, spec in read(work / "raw-files.json").items():
        path = work / spec["filename"]
        require(path.stat().st_size == spec["bytes"] and sha(path.read_bytes()) == spec["sha256"], "Raw cache changed")
        with np.load(path, allow_pickle=False) as cache:
            for image in images:
                for branch in ("one2many", "one2one"):
                    common = image + "/" + branch + "/"
                    logits = cache[common + "logits"]
                    native_p = cache[common + "native_probabilities"]
                    matrix = cache[common + "original_predictions"]
                    require(logits.shape == native_p.shape == (19320,) and matrix.shape == (19320, 11), "Raw shape differs")
                    for ref in references:
                        prefix = common + ref + "/"
                        fg, q = cache[prefix + "foreground"], cache[prefix + "q"]
                        obs = observations[role, image, branch, ref]
                        p, losses, gradients = terms(logits, q, fg)
                        scale = obs["native_class_gain"] / obs["normalizer"]
                        unscaled = {"checkpoint": role, "branch": branch, "reference": ref, "image": image,
                                    "q_sum_float64": float(q.astype(np.float64).sum()),
                                    "empty_image": not references[ref][image]}
                        for objective in ("qfl_beta2", "background_half_bce_qfl"):
                            unscaled[objective + "/background_loss_numerator"] = float(losses[objective][~fg].sum())
                            unscaled[objective + "/background_derivative_numerator"] = float(gradients[objective][~fg].sum())
                        image_budgets.append(unscaled)
                        masks = [("all", np.ones(len(q), dtype=bool)), ("foreground", fg), ("background", ~fg)]
                        masks += [(name, (~fg) & (p >= low) & (p < high)) for name, low, high in bins]
                        masks += [("background_empty_image" if not references[ref][image] else "background_nonempty_image", ~fg)]
                        for name, mask in masks:
                            row = budgets[role, branch, ref, name]
                            row["anchors"] += int(mask.sum())
                            row["images_scanned"] += 1
                            row["images_with_selected_anchors"] += int(mask.any())
                            for objective in ("qfl_beta2", "background_half_bce_qfl"):
                                g = gradients[objective][mask] * scale
                                row[objective + "/normalized_loss"] += float(losses[objective][mask].sum() * scale)
                                row[objective + "/decrease_score_mass"] += float(np.maximum(g, 0).sum())
                                row[objective + "/increase_score_mass"] += float(np.maximum(-g, 0).sum())
                        require(np.array_equal(losses["qfl_beta2"][fg], losses["background_half_bce_qfl"][fg]) and
                                np.array_equal(gradients["qfl_beta2"][fg], gradients["background_half_bce_qfl"][fg]), "Foreground changed")
                    if branch == "one2many":
                        anchors = recorded[role][image]["operating_anchors"]
                        variants = {"one2many_existing_070": anchors}
                        rows = [prediction(matrix, a) for a in anchors]
                        variants["one2many_existing_050"] = [anchors[i] for i in nms_indices(rows, .50)]
                    else:
                        ordered = np.lexsort((np.arange(len(native_p)), -native_p))
                        anchors = [int(a) for a in ordered[:300] if native_p[a] > np.float32(.25)]
                        above = int((native_p > np.float32(.25)).sum())
                        ties = len(anchors) - len(set(float(native_p[a]) for a in anchors))
                        require(above < 300 and ties == 0, "Top-k cap or above-cutoff ties require native replay")
                        topk_checks.append({"checkpoint": role, "image": image, "above_cutoff": above,
                                            "cap_reached": False, "above_cutoff_score_ties": ties,
                                            "ordered_anchor_ids": anchors})
                        rows = [prediction(matrix, a) for a in anchors]
                        variants = {"one2one_top300": anchors,
                                    "one2one_postclip_070": [anchors[i] for i in nms_indices(rows, .70)],
                                    "one2one_postclip_050": [anchors[i] for i in nms_indices(rows, .50)]}
                    for variant, anchors in variants.items():
                        predictions = [prediction(matrix, a) for a in anchors]
                        selected_rows.append({"checkpoint": role, "image": image, "variant": variant, "anchors": anchors})
                        for ref, by_image in references.items():
                            gold = by_image[image]
                            score = score_image_counting_clipped(gold, predictions, 1280, 720, .5, .5)
                            total = head_totals[role, variant, ref]
                            for name in ("gold_count", "prediction_count", "tp", "fn", "fp", "duplicate_fp", "other_fp", "visible_endpoints", "returned_endpoints"):
                                total[name] += score[name]
                            total["known5"] += sum(e <= 5 for e in score["endpoint_errors_px"])
                            total["known10"] += sum(e <= 10 for e in score["endpoint_errors_px"])
                            key = "/".join((role, variant, ref))
                            head_cases.setdefault(key, {"matched": [], "missed": [], "images": {}})
                            head_cases[key]["matched"].extend(reference_id(image, m["gold_index"]) for m in score["matches"])
                            head_cases[key]["missed"].extend(reference_id(image, i) for i in score["unmatched_gold_indices"])
                            head_cases[key]["images"][image] = {"anchors": anchors, "score": score}
    for g in summary["groups"]:
        if g["direction"] != "all" or g["stratum"] not in ("all", "foreground", "unassigned"):
            continue
        key = g["checkpoint"], g["branch"], g["reference"], "background" if g["stratum"] == "unassigned" else g["stratum"]
        row = budgets[key]
        for objective in ("qfl_beta2", "background_half_bce_qfl"):
            for metric in ("normalized_loss", "decrease_score_mass", "increase_score_mass"):
                actual, expected = row[objective + "/" + metric], g["objectives"][objective][metric]
                require(np.isclose(actual, expected, rtol=2e-12, atol=2e-12), "Returned group replay differs")
                replay_checks.append(abs(actual - expected))
    table = [{"checkpoint": k[0], "variant": k[1], "reference": k[2], **v} for k, v in sorted(head_totals.items())]
    changes = []
    for role in ("native", "qfl"):
        for ref in references:
            for baseline, candidate in (("one2many_existing_070", "one2one_top300"),
                                        ("one2many_existing_070", "one2one_postclip_070"),
                                        ("one2many_existing_050", "one2one_postclip_050")):
                old = set(head_cases["/".join((role, baseline, ref))]["matched"])
                new = set(head_cases["/".join((role, candidate, ref))]["matched"])
                changes.append({"checkpoint": role, "reference": ref, "baseline": baseline, "candidate": candidate,
                                "gains": sorted(new - old), "losses": sorted(old - new)})
    budget_rows = [{"checkpoint": k[0], "branch": k[1], "reference": k[2], "stratum": k[3], **v}
                   for k, v in sorted(budgets.items())]
    pooled = []
    for role in ("native", "qfl"):
        for branch in ("one2many", "one2one"):
            for ref in references:
                ordered = [next(r for r in image_budgets if
                                (r["checkpoint"], r["branch"], r["reference"], r["image"]) ==
                                (role, branch, ref, image)) for image in images]
                totals = Counter()
                groups = []
                for offset in range(0, len(ordered), 4):
                    group = ordered[offset:offset + 4]
                    normalizer = max(1., sum(r["q_sum_float64"] for r in group))
                    groups.append({"images": [r["image"] for r in group], "normalizer_float64": normalizer})
                    for objective in ("qfl_beta2", "background_half_bce_qfl"):
                        for metric in ("background_loss_numerator", "background_derivative_numerator"):
                            totals[objective + "/" + metric.replace("_numerator", "_normalized_sum")] += \
                                len(group) * .5 * sum(r[objective + "/" + metric] for r in group) / normalizer
                pooled.append({"checkpoint": role, "branch": branch, "reference": ref,
                               "groups": groups, **totals})
    result = {"schema": "qfl-cache-r91-v1", "status": "completed", "archive_sha256": ARCHIVE_SHA,
              "script_sha256": sha(Path(__file__).read_bytes()), "new_model_forwards": 0, "new_optimizer_updates": 0,
              "current_dependency_and_evidence_sha256": read(work / "source.json")["files_sha256"],
              "references": {ref: sum(map(len, rows.values())) for ref, rows in references.items()},
              "background_gradient_crossover_probability": boundary,
              "returned_group_statistics_recomputed": len(replay_checks),
              "maximum_group_absolute_difference": max(replay_checks), "head_rows": table, "head_changes": changes,
              "topk_images_checked": len(topk_checks), "budgets": budget_rows,
              "fixed_four_image_denominator_sensitivity": pooled,
              "denominator_sensitivity_scope": "Saved eval-mode outputs and assignments regrouped in immutable plan order, four photographs per denominator. Float64 sums of saved q, native class gain0.5 and native batch-size multiplier4. This changes denominator bookkeeping only, not outputs, BatchNorm, train-mode detach behavior, augmentation, assignment, sampling or optimizer. It is not a native training-batch replay or a batch-size recommendation.",
              "interpretation": "Exploratory saved-current-head transfer, not new training or a native end-to-end inference replay. No operating score ties or cap effects. Original-view corners only; reflected outputs are absent from this cache. Loss budgets are sums of per-image normalized direct-logit terms before branch schedule weights, not shared-parameter gradient norms."}
    write(output / "cache-analysis.json", result)
    write(output / "head-cases.json.gz", head_cases)
    write(output / "head-selection.json.gz", {"topk_audit": topk_checks, "selected": selected_rows})
    with (output / "head-matrix.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--return-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-published-source-check", action="store_true")
    args = parser.parse_args()
    directory, output = args.return_dir.resolve(), args.output.resolve()
    work = directory / "extracted"
    integrity = verify_return(directory, work, not args.skip_published_source_check)
    write(output / "package-verification.json", integrity)
    result = analyze(work, output)
    print(json.dumps({"integrity": integrity, "heads": result["head_rows"],
                      "crossover": result["background_gradient_crossover_probability"],
                      "group_replay_checks": result["returned_group_statistics_recomputed"]}, indent=2))


if __name__ == "__main__":
    main()
