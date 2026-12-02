#!/usr/bin/env python3
"""Review retained R112 arrays with independent arithmetic; never load a model."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        return json.load(stream)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close(actual, expected, label, atol=2e-12):
    error = float(np.max(np.abs(np.asarray(actual, dtype=np.float64)
                                - np.asarray(expected, dtype=np.float64))))
    require(np.isfinite(error) and error <= atol, f"{label}: difference {error}")
    return error


def original_boxes(channels):
    values = channels[:4].T.astype(np.float64)
    return np.column_stack((np.minimum(1280, np.maximum(0, values[:, 0])),
                            np.minimum(720, np.maximum(0, values[:, 1] - 8)),
                            np.minimum(1280, np.maximum(0, values[:, 2])),
                            np.minimum(720, np.maximum(0, values[:, 3] - 8))))


def overlap(first, second):
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    return intersection / max(first_area + second_area - intersection, 1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dense", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evidence = args.repo / "docs/thesis/evidence/normalization-r112"
    output = args.output or evidence
    prior = args.repo / "docs/thesis/evidence/annotation-clarifications-r111"
    source_paths = {
        "runner": args.repo / "scripts/probe_normalization_r112.py",
        "protocol": evidence / "protocol.json", "freeze": evidence / "freeze.json",
        "results": evidence / "results.json", "execution": evidence / "execution.json",
        "cohort": prior / "mechanism/mechanism-cohort.json",
        "replay": prior / "replay-details.json.gz", "saved_dense": args.dense,
    }
    protocol, freeze = load(source_paths["protocol"]), load(source_paths["freeze"])
    results, execution = load(source_paths["results"]), load(source_paths["execution"])
    cohort, reference = load(source_paths["cohort"]), load(source_paths["replay"])["gold"]["r111"]
    require(digest(source_paths["runner"]) == freeze["runner_sha256"], "Frozen runner hash")
    require(digest(source_paths["protocol"]) == freeze["protocol_sha256"], "Frozen protocol hash")
    for key, source in (("cohort", "cohort"), ("replay", "replay"), ("saved_dense", "dense")):
        require(digest(source_paths[key]) == protocol["sources"][source]["sha256"], "Source hash: " + key)
    require(results["runner_sha256"] == freeze["runner_sha256"]
            and results["protocol_sha256"] == freeze["protocol_sha256"], "Result source identities")
    expected_budget = {"model_loads": 1, "model_forwards": 6, "stored_forwards": 3,
                       "batch_forwards": 3, "backwards": 0, "optimizer_updates": 0,
                       "EMA_updates": 0, "new_recognition_evaluations": 0}
    require(protocol["budget"] == results["counters"] == execution["counters"] == expected_budget,
            "Declared and recorded execution budgets")
    require(results["status"] == execution["status"] == "completed"
            and execution["completed_batches"] == 3 and results["automatic_promotion"] is False,
            "Completion and promotion status")
    image_names = [name for batch in protocol["batches"] for name in batch["images"]]
    require(image_names == cohort["images"] == [row["image"] for row in results["images"]], "Image order")
    require([len(batch["images"]) for batch in protocol["batches"]] == [4, 4, 1], "Batch partition")
    expected_probes = {row["probe_id"]: row for row in cohort["probes"]}
    measured = [row for row in cohort["probes"] if row["anchor"] is not None]
    require(len(expected_probes) == 32 and len(measured) == 31, "Frozen cohort size")
    rows_by_image = {row["image"]: row for row in results["images"]}
    reviewed_ids, all_pairs, parity, raw_receipts, state_receipts = [], [], [], [], []
    max_sigmoid_error = max_iou_error = max_corner_error = 0.0
    transitions, no_geometry = [], []
    coordinate_columns, probability_columns = [0, 1, 2, 3, 5, 6, 8, 9], [4, 7, 10]

    with np.load(args.dense, allow_pickle=False) as saved:
        for batch_number, declared in enumerate(protocol["batches"], 1):
            batch_path = evidence / f"batch-{batch_number}.json"
            record = load(batch_path)
            require(record["input"] == declared and record["batch"] == batch_number, "Recorded batch inputs")
            require(record["images"] == [rows_by_image[name] for name in declared["images"]], "Duplicated result rows")
            arrays = {}
            for mode in ("stored", "batch"):
                receipt = record["arrays"][mode]
                raw_path = evidence / receipt["path"]
                require(digest(raw_path) == receipt["sha256"] and raw_path.stat().st_size == receipt["bytes"],
                        "Raw array receipt: " + raw_path.name)
                raw_receipts.append(receipt)
                log = load(evidence / f"batch-{batch_number}-{mode}-execution.json")
                require(log["arrays"] == receipt and {k: v for k, v in log.items() if k != "arrays"}
                        == record[mode + "_execution"], "Execution record agreement")
                require(log["state_buffers_modes_flags_rng_and_forward_methods_restored"] is True
                        and log["state_sha256_before"] == log["state_sha256_after"], "Recorded state restoration")
                state_receipts.append(log["state_sha256_before"])
                with np.load(raw_path, allow_pickle=False) as archive:
                    arrays[mode] = {key: archive[key] for key in archive.files}
                raw = arrays[mode]
                require(raw["decoded"].shape == (len(declared["images"]), 11, 19320)
                        and raw["logits"].shape == (len(declared["images"]), 1, 19320), "Raw array shapes")
                require(all(np.isfinite(value).all() for value in raw.values()), "Finite retained arrays")
                # logaddexp is stable even for extremely negative class logits.
                from_logits = np.exp(-np.logaddexp(0.0, -raw["logits"][:, 0].astype(np.float64)))
                max_sigmoid_error = max(max_sigmoid_error, close(raw["decoded"][:, 4], from_logits,
                                         "Decoded scores versus independently computed sigmoid", 2e-7))
                for key, module in log["bn_modules"].items():
                    channels = raw[key + "/running_mean"].shape
                    require(raw[key + "/running_var"].shape == channels, "Running moment shapes")
                    require((raw[key + "/running_var"] >= 0).all(), "Nonnegative running variance")
                    for call, shape in enumerate(module["input_shapes"]):
                        require(shape[0] == len(declared["images"]) and channels == (shape[1],), "BN input dimensions")
                        require(raw[f"{key}/call{call}/input_mean"].shape == channels
                                and raw[f"{key}/call{call}/input_variance_biased"].shape == channels,
                                "Observed moment dimensions")
                        require((raw[f"{key}/call{call}/input_variance_biased"] >= 0).all(), "Nonnegative batch variance")
                    require(module["calls"] == len(module["input_shapes"]), "BN call count")
            stored, batch = arrays["stored"], arrays["batch"]
            require(record["stored_execution"]["bn_modules"] == record["batch_execution"]["bn_modules"],
                    "BN inventory, calls, epsilon and shapes across conditions")
            for key in stored:
                if key.endswith("/running_mean") or key.endswith("/running_var"):
                    require(np.array_equal(stored[key], batch[key]), "Identical stored moments across modes")
            recorded_parity = load(evidence / f"batch-{batch_number}-parity.json")
            require(recorded_parity == record["parity"], "Duplicated parity records")
            for index, name in enumerate(declared["images"]):
                row = rows_by_image[name]
                channels = {mode: arrays[mode]["decoded"][index] for mode in arrays}
                boxes = {mode: original_boxes(channels[mode]) for mode in arrays}
                pools = {mode: arrays[mode]["pool_anchor_ids"][index].tolist() for mode in arrays}
                old = saved[f"reference/one2one/{name}/decoded"][0]
                old_pool = saved[f"reference/one2one/{name}/pool_anchor_ids"].tolist()
                coords = float(np.abs(channels["stored"][coordinate_columns].astype(np.float64)
                                      - old[coordinate_columns]).max())
                probs = float(np.abs(channels["stored"][probability_columns].astype(np.float64)
                                     - old[probability_columns]).max())
                pr = recorded_parity[index]
                close(coords, pr["coordinate_max_absolute_error_px"], "Stored coordinate parity maximum")
                close(probs, pr["probability_max_absolute_error"], "Stored probability parity maximum")
                require(coords <= protocol["bounds"]["decoded_coordinate_atol_px"]
                        and probs <= protocol["bounds"]["decoded_probability_atol"], "Frozen parity bounds")
                require(np.array_equal(channels["stored"][4] > .25, old[4] > .25), "Stored score mask parity")
                require(pr["top300_order_exact"] == (pools["stored"] == old_pool)
                        and pr["top300_common_count"] == len(set(pools["stored"]) & set(old_pool)), "Stored pool parity")
                parity.append({"image": name, "coordinate_max_error_px": coords, "probability_max_error": probs})
                for mode, pool in pools.items():
                    scores = channels[mode][4]
                    require(len(pool) == len(set(pool)) == 300 and min(pool) >= 0 and max(pool) < 19320, "Pool identities")
                    remaining = np.ones(19320, dtype=bool)
                    remaining[pool] = False
                    require(scores[pool].min() >= scores[remaining].max(), "Top300 cutoff consistency")
                for probe in row["probes"]:
                    frozen = expected_probes[probe["probe_id"]]
                    require(frozen["image"] == name, "Probe image identity")
                    for key in ("reference_id", "role", "level", "known_corners"):
                        require(probe[key] == frozen[key], "Probe metadata: " + key)
                    ref = reference[name][frozen["reference_index"]]["bbox_xyxy"]
                    close(ref, frozen["bbox_xyxy"], "Frozen reference box")
                    anchor = frozen["anchor"]
                    reviewed_ids.append(probe["probe_id"])
                    for mode in arrays:
                        reported = probe[mode]
                        require(reported["anchor"] == anchor, "Frozen probe anchor")
                        if anchor is None:
                            overlaps = np.asarray([overlap(box, ref) for box in boxes[mode]])
                            max_iou_error = max(max_iou_error, close(overlaps.max(), reported["maximum_dense_reference_iou"], "No-geometry maximum overlap"))
                            require(int(np.count_nonzero(overlaps >= .5)) == reported["dense_geometry_eligible_count"], "No-geometry eligible count")
                            continue
                        values = channels[mode][:, anchor]
                        raw_logit = float(arrays[mode]["logits"][index, 0, anchor])
                        close(values[4], reported["score"], "Fixed anchor score")
                        close(raw_logit, reported["logit"], "Fixed anchor logit")
                        close(boxes[mode][anchor], reported["bbox_xyxy"], "Independent original-coordinate box")
                        iou = overlap(boxes[mode][anchor], ref)
                        max_iou_error = max(max_iou_error, close(iou, reported["reference_iou"], "Independent reference IoU"))
                        corners = [[float(values[5]), float(values[6]) - 8, float(values[7])],
                                   [float(values[8]), float(values[9]) - 8, float(values[10])]]
                        max_corner_error = max(max_corner_error, close(corners, reported["keypoints_unpadded_unclipped"], "Independent corner unpadding", 1e-4))
                        require(reported["geometry_eligible"] == (iou >= .5)
                                and reported["above_score_gate"] == bool(values[4] > .25)
                                and reported["in_top300"] == (anchor in pools[mode]), "Fixed eligibility and selection flags")
                    if anchor is None:
                        no_geometry.append({"reference_id": probe["reference_id"], "stored": probe["stored"], "batch": probe["batch"]})
                    else:
                        close(probe["batch"]["logit"] - probe["stored"]["logit"], probe["logit_change"], "Logit change")
                        close(probe["batch"]["score"] - probe["stored"]["score"], probe["score_change"], "Score change")
                        transitions.append({"reference_id": probe["reference_id"], "role": probe["role"],
                                            "stored_score": probe["stored"]["score"], "batch_score": probe["batch"]["score"],
                                            "stored_iou": probe["stored"]["reference_iou"], "batch_iou": probe["batch"]["reference_iou"],
                                            "logit_change": probe["logit_change"]})
                        require(probe["stored"]["geometry_eligible"] == (frozen["saved_reference_iou"] >= .5)
                                and probe["stored"]["in_top300"] == frozen["saved_in_top300"], "Frozen selected-probe parity")
                expected_pairs = [("eligible_minus_suppressor", p["reference_id"], p["eligible_anchor"], p["competitor_anchor"])
                                  for p in cohort["suppression_margin_pairs"] if p["image"] == name]
                owners = [p for p in cohort["probes"] if p["image"] == name and p["role"] == "duplicate_owner_match"]
                duplicates = [p for p in cohort["probes"] if p["image"] == name and p["role"] == "duplicate_extra"]
                if owners or duplicates:
                    require(len(owners) == len(duplicates) == 1, "Sole duplicate pair")
                    expected_pairs.append(("matched_minus_duplicate_extra", owners[0]["reference_id"], owners[0]["anchor"], duplicates[0]["anchor"]))
                require(expected_pairs == [(p["kind"], p["reference_id"], p["first_anchor"], p["second_anchor"]) for p in row["fixed_pairs"]], "Frozen margin pairs")
                for pair in row["fixed_pairs"]:
                    for mode in arrays:
                        logits = arrays[mode]["logits"][index, 0]
                        close(float(logits[pair["first_anchor"]]) - float(logits[pair["second_anchor"]]), pair[mode + "_logit_margin"], "Independent pair margin")
                    close(pair["batch_logit_margin"] - pair["stored_logit_margin"], pair["logit_margin_change"], "Independent margin change")
                    all_pairs.append(pair)
                ss, bs = channels["stored"][4], channels["batch"][4]
                ds = bs.astype(np.float64) - ss
                dl = batch["logits"][index, 0].astype(np.float64) - stored["logits"][index, 0]
                descriptors = {"count": len(ss), "score_change_median": float(np.median(ds)),
                    "score_absolute_change_max": float(np.abs(ds).max()), "logit_change_median": float(np.median(dl)),
                    "logit_absolute_change_max": float(np.abs(dl).max()), "stored_above_cutoff_anchors": int(np.count_nonzero(ss > .25)),
                    "batch_above_cutoff_anchors": int(np.count_nonzero(bs > .25)),
                    "crossed_up_cutoff_anchors": int(np.count_nonzero((ss <= .25) & (bs > .25))),
                    "crossed_down_cutoff_anchors": int(np.count_nonzero((ss > .25) & (bs <= .25))),
                    "top300_common_count": len(set(pools["stored"]) & set(pools["batch"])),
                    "decoded_coordinate_absolute_change_max_px": float(np.abs(channels["batch"][coordinate_columns].astype(np.float64) - channels["stored"][coordinate_columns]).max())}
                require(set(descriptors) == set(row["all_anchor_descriptors"]), "Descriptor inventory")
                for key, value in descriptors.items():
                    close(value, row["all_anchor_descriptors"][key], "Independent all-anchor descriptor: " + key)

    require(len(reviewed_ids) == len(set(reviewed_ids)) == 32 and set(reviewed_ids) == set(expected_probes), "All fixed rows retained exactly once")
    require(len(all_pairs) == 3 and len(state_receipts) == 6 and len(set(state_receipts)) == 1, "Pair and restoration receipts")
    findings = {
        "miss_probes_crossing_up_score_gate": [row for row in transitions if row["role"] == "miss" and row["stored_score"] <= .25 < row["batch_score"]],
        "control_probes_crossing_down_score_gate": [row for row in transitions if row["role"].endswith("control") and row["batch_score"] <= .25 < row["stored_score"]],
        "miss_probes_losing_geometry_eligibility": [row for row in transitions if row["role"] == "miss" and row["batch_iou"] < .5 <= row["stored_iou"]],
        "duplicate_probes_crossing_down_score_gate": [row for row in transitions if row["role"] == "duplicate_extra" and row["batch_score"] <= .25 < row["stored_score"]],
        "no_geometry_cases": no_geometry, "fixed_pair_margins": all_pairs,
        "eligible_miss_logit_directions": {"up": sum(row["role"] == "miss" and row["logit_change"] > 0 for row in transitions),
                                          "down": sum(row["role"] == "miss" and row["logit_change"] < 0 for row in transitions)},
    }
    summary = {
        "schema": "r112-independent-retained-array-review-v1", "status": "passed",
        "reviewer_sha256": digest(Path(__file__)), "inputs": {key: digest(path) for key, path in source_paths.items()},
        "review_model_loads": 0, "review_model_forwards": 0, "production_arithmetic_helpers_imported": False,
        "verified_images": 9, "verified_cohort_rows": 32, "verified_fixed_anchors": 31,
        "verified_forward_artifacts": 6, "verified_pair_margins": 3,
        "recorded_execution_budget": expected_budget, "restoration_receipts_consistent": True,
        "maximum_independent_sigmoid_error": max_sigmoid_error,
        "maximum_independent_iou_error": max_iou_error,
        "maximum_independent_corner_unpadding_error_px": max_corner_error,
        "stored_parity": parity, "raw_arrays": raw_receipts, "findings": findings,
        "limits": ["This review recomputes arithmetic from retained arrays; it does not independently observe the earlier execution or re-run the model.",
                   "Recorded state hashes and restoration receipts agree; per-layer observed moments were not recomputed from unavailable activation tensors.",
                   "Fixed-anchor gate/overlap changes and pair margins are not post-suppression detection totals or a deployed accuracy gain.",
                   "The nine reused development images and fixed 4/4/1 batches do not establish generalization or a historical training cause.",
                   "All normalization layers changed together; later-layer moments cannot identify a causal layer."],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "independent-review.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    lines = ["# Independent retained-array review", "", "**Passed. No model was loaded or executed by the reviewer.**", "",
             "The independent script uses NumPy and scalar geometry arithmetic without importing the diagnostic's summarization or probe helpers. It verifies six raw-array hashes, all 32 frozen rows and 31 fixed anchors, sigmoid scores, original-image box clipping and reference overlaps, corner unpadding, three fixed pair margins, all-anchor cutoff crossings, and stored-output parity against the original saved arrays. Execution counters and restoration receipts are internally consistent; this is a review of the retained record, not a second observation of the run.", "",
             f"The largest independent sigmoid discrepancy is {max_sigmoid_error:.3g}; the largest overlap discrepancy is {max_iou_error:.3g}; corner-unpadding discrepancy is {max_corner_error:.3g} px. Stored parity maxima across the nine images are {max(p['coordinate_max_error_px'] for p in parity):.9g} px and {max(p['probability_max_error'] for p in parity):.9g} probability units.", "",
             "## Decision-relevant observations", "", "| Fixed candidate | Stored → batch score | Stored → batch reference IoU | Meaning |", "|---|---:|---:|---|"]
    groups = [("miss_probes_crossing_up_score_gate", "Crosses the score cutoff upward"),
              ("control_probes_crossing_down_score_gate", "A detected control candidate crosses downward"),
              ("miss_probes_losing_geometry_eligibility", "Loses the required overlap"),
              ("duplicate_probes_crossing_down_score_gate", "The duplicate candidate crosses downward")]
    for key, meaning in groups:
        for row in findings[key]:
            lines.append(f"| {row['reference_id']} ({row['role']}) | {row['stored_score']:.6f} → {row['batch_score']:.6f} | {row['stored_iou']:.6f} → {row['batch_iou']:.6f} | {meaning} |")
    lines.extend(["", "These responses are mixed. In particular, a favorable suppression-pair ranking change can coexist with a box that fails the overlap criterion. The no-geometry case remains without an eligible candidate. The evidence does not support promoting direct batch-statistics inference; it supports retaining ordinary inference and deprioritizing this intervention as an immediate fix. It does not rule out a separately designed training-data calibration experiment.", "", "## Limits", ""])
    lines.extend("- " + item for item in summary["limits"])
    lines.extend(["", "## Reproduce the arithmetic review", "", "```bash", "python scripts/review_normalization_r112.py --repo . --dense /path/to/native-stage-arrays.npz", "```", ""])
    (output / "independent-review.md").write_text("\n".join(lines))
    print(json.dumps({key: summary[key] for key in ("status", "verified_images", "verified_cohort_rows", "verified_fixed_anchors", "verified_forward_artifacts", "verified_pair_margins", "maximum_independent_sigmoid_error", "maximum_independent_iou_error", "maximum_independent_corner_unpadding_error_px")}))


if __name__ == "__main__":
    main()
