#!/usr/bin/env python3
"""Frozen PR157 native/QFL assignment diagnostic on twenty development images.

The two checkpoints make forty image forwards in total. Both native branches
are observed under the original and corrected references on the same outputs.
No optimizer, augmentation, model backward pass or threshold search is used.
"""
import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile

sys.dont_write_bytecode = True
import numpy as np
import audit_score_assignment_r65 as native
import current_assignment_measurements_r74 as observe
import replay_classification_gradients_r83 as prior_math
from predict_pose_folder import postclip_nms
from evaluate_pose import parse_pose_labels as parse_labels
from run_corner_average_r58 import score_image_counting_clipped as score_image
from run_training_label_comparison_r61 import checked, digest, encoded, frozen, need, sha, write_zip

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "baomai-qfl-assignment-r90"
BRANCHES = ("one2many", "one2one")
REFERENCES = ("r50", "r73")
ROLES = {"native": "reference", "qfl": "candidate"}
PINNED_PACKAGES = {"ultralytics": "8.4.182", "opencv-python": "5.0.0.93",
                   "numpy": "2.4.6", "Pillow": "13.0.0"}
CASE_ROOT = "docs/thesis/evidence/qfl-case-audit-r87"
CASE_FILES = ("summary.json", "misses-and-recoveries.json", "duplicates.json",
              "other-extras.json", "corner-changes.json", "r73-reference-only-replay.json",
              "verification.json")
OBJECTIVES = ("native_bce", "qfl_beta2", "global_half_bce_qfl", "background_half_bce_qfl")
COORDINATE_ATOL = 0.01
PROBABILITY_ATOL = 1e-5


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def save(path, value):
    payload = encoded(value)
    frozen(path, gzip.compress(payload, mtime=0) if str(path).endswith(".gz") else payload)


def protocol():
    return {
        "schema": "qfl-assignment-r90-protocol-v1",
        "priority": {"primary": ["missed_fronts", "duplicate_extras", "other_extras"],
                     "duplicates_are_subset_of_all_extras": True,
                     "five_pixel_corner_error_is_not_a_selection_veto": True,
                     "corners": "Retain acceptance, availability and errors as secondary descriptions. No new physical acceptance threshold."},
        "checkpoints": {k: native.MODELS[v] for k, v in ROLES.items()},
        "return_commit": native.RETURN_COMMIT, "return_archive_sha256": native.EVIDENCE_SHA,
        "scope": {"photographs_each": 20, "image_forwards": 40, "setup_forwards": 0,
                  "raw_branch_images": 80, "native_assignment_records": 160,
                  "primary_reference": "r50", "sensitivity_reference": "r73",
                  "fronts_per_reference": {"r50": 654, "r73": 658}},
        "runtime": {"device": "cpu", "precision": "float32", "threads": 2,
                    "interop_threads": 1, "mode": "eval unfused, requires_grad=False",
                    "packages": PINNED_PACKAGES},
        "inputs": "Original 1280x720 pixels, native LetterBox736x1280, no reflection or augmentation. Both reference assignments reuse one raw model output.",
        "assignment": "Unmodified PoseLoss26/PoseTaskAlignedAssigner calls, actual foreground flags retained independently of q. R74 observer checks native arguments, outputs, CIoU/known-only OKS and exact normalized-q reconstruction.",
        "objectives": {"names": list(OBJECTIVES), "mixture_weight": 0.5,
                       "normalization": "Same native target-sum denominator clamped at one and native classification gain for all objectives. Native class weights must be absent as in the original checkpoint recipe.",
                       "targets_and_masks": "Detached, fixed within each comparison. QFL modulator remains differentiable.",
                       "branch_weights": "Branches reported separately before E2ELoss schedule weights. Record constructor weights as context, without claiming these are historical final-training signals."},
        "correspondence": {"coordinate_atol_px": COORDINATE_ATOL,
                           "probability_atol": PROBABILITY_ATOL,
                           "channels": "All four box edges, both corner xy coordinates, class probability and both corner probabilities after the same original-image clipping.",
                           "acceptance": "Exactly one raw anchor satisfies every bound, with no collision between distinct archived outputs. Zero, multiple or colliding candidates remain unavailable. Repeated roles for the same archived output remain explicit. This is numeric-bound uniqueness, not bitwise equivalence or a nearest-neighbour fallback.",
                           "replay": "Record native0.001-NMS, fixed>.25 filtering, postclipNMS0.70 and matchingIoU0.50 changes versus every archived original output."},
        "cache": "All anchor logits, original/input coordinates, native probabilities, q, foreground/owner arrays and sparse eligible-pair quality components. All background and empty-image anchors retained.",
        "case_selection": "Every archived operating output, every missed-front case in either arm, all six recoveries and the ten-pixel regression are frozen before inference. Newly traced best-IoU/highest-eligible-score roles follow a fixed rule and are labeled reconstructed.",
        "training": False, "optimizer_updates": 0, "model_parameter_backwards": 0,
        "interpretation": "Current frozen, label-conditioned development supervision. Not historical training replay, shared-parameter gradient norms, calibration, recognition improvement or automatic promotion.",
    }


def source_files(root):
    """Bind the import closure plus frozen evidence used before model execution."""
    pending = {Path(__file__).name, "build_qfl_assignment_r90_notebook.py",
               "analyze_detection_priorities_r90.py", "package_qfl_assignment_return_r90.py"}
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        path = root / "scripts" / name
        need(path.is_file(), "Missing source dependency: " + name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = ([x.name for x in node.names] if isinstance(node, ast.Import) else
                       [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            pending.update(m.split(".")[0] + ".py" for m in modules
                           if (root / "scripts" / (m.split(".")[0] + ".py")).is_file())
    files = {"scripts/" + name: sha(root / "scripts" / name) for name in sorted(seen)}
    files.update({CASE_ROOT + "/" + name: sha(root / CASE_ROOT / name) for name in CASE_FILES})
    import analyze_detection_priorities_r90 as priorities
    files.update(priorities.source_files(root))
    return files


def source_identity(root, commit, script_sha):
    need(root == ROOT and re.fullmatch("[0-9a-f]{40}", commit or "") and
         re.fullmatch("[0-9a-f]{64}", script_sha or ""), "Complete published source identities required")
    need(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() == commit,
         "Wrong source checkout")
    need(not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"],
                                    cwd=root, text=True).strip(), "Changed source preserved. Use a clean pinned checkout.")
    checked(Path(__file__), script_sha)
    files = source_files(root)
    blobs = {line.split("\t", 1)[1]: line.split()[2] for line in
             subprocess.check_output(["git", "ls-tree", "-r", "HEAD"], cwd=root, text=True).splitlines()}
    for name in files:
        payload = (root / name).read_bytes()
        need(hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest() == blobs.get(name),
             "Source differs from pinned Git object: " + name)
    return {"commit": commit, "script_sha256": script_sha, "files_sha256": files}


def terms(logits, targets, foreground):
    """Four objectives on identical detached targets and actual native masks."""
    z, q = np.asarray(logits, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    fg = np.asarray(foreground, dtype=bool)
    need(z.shape == q.shape == fg.shape and np.isfinite(z).all() and
         np.isfinite(q).all() and ((q >= 0) & (q <= 1)).all(), "Invalid scalar arrays")
    need(not np.any((~fg) & (q != 0)), "Native background cannot have a positive target")
    p = np.exp(-np.logaddexp(0.0, -z))
    ce = np.logaddexp(0.0, -z) * q + np.logaddexp(0.0, z) * (1 - q)
    residual = p - q
    qfl = residual * residual * ce
    dqfl = residual * (residual * residual + 2 * p * (1 - p) * ce)
    losses = {"native_bce": ce, "qfl_beta2": qfl,
              "global_half_bce_qfl": (ce + qfl) / 2,
              "background_half_bce_qfl": np.where(fg, qfl, (ce + qfl) / 2)}
    gradients = {"native_bce": residual, "qfl_beta2": dqfl,
                 "global_half_bce_qfl": (residual + dqfl) / 2,
                 "background_half_bce_qfl": np.where(fg, dqfl, (residual + dqfl) / 2)}
    return p, losses, gradients


def correspond(matrix, saved):
    """A whole-record bound, without selecting the nearest convenient anchor."""
    box = np.asarray(saved["bbox_xyxy"], dtype=np.float64)
    points = np.asarray(saved["keypoints"], dtype=np.float64)
    target = np.concatenate((box, [saved["confidence"]], points.ravel()))
    tolerance = np.array([COORDINATE_ATOL] * 4 + [PROBABILITY_ATOL] +
                         [COORDINATE_ATOL, COORDINATE_ATOL, PROBABILITY_ATOL] * 2)
    difference = np.abs(np.asarray(matrix, dtype=np.float64) - target)
    selected = np.flatnonzero(np.all(difference <= tolerance, axis=1))
    result = {"status": "unique_within_fixed_bounds" if len(selected) == 1 else
                       "unavailable_no_candidate" if not len(selected) else "unavailable_ambiguous",
              "qualified_anchor_count": len(selected), "anchor_index": int(selected[0]) if len(selected) == 1 else None}
    if len(selected) == 1:
        delta = difference[selected[0]]
        result["maximum_coordinate_delta_px"] = float(delta[[0, 1, 2, 3, 5, 6, 8, 9]].max())
        result["maximum_probability_delta"] = float(delta[[4, 7, 10]].max())
        result["bitwise_values_equal"] = bool(np.array_equal(np.asarray(matrix)[selected[0]], target))
    return result


def reject_correspondence_collisions(matches, archived_identities):
    """Distinct archived outputs cannot borrow the same reconstructed anchor."""
    groups = defaultdict(list)
    for key, match in matches.items():
        if match["anchor_index"] is not None:
            groups[match["anchor_index"]].append(key)
    for anchor, keys in groups.items():
        if len({archived_identities[key] for key in keys}) > 1:
            for key in keys:
                matches[key] = {**matches[key], "status": "unavailable_cross_record_collision",
                                "rejected_unique_candidate_anchor_index": anchor, "anchor_index": None}
    return matches


def scalar_preflight():
    z, q = np.meshgrid(np.array([-12., -3., -1., 0., 1., 3., 12.]),
                       np.array([0., .1, .5, .9, 1.]))
    z, q = z.ravel(), q.ravel()
    z = np.concatenate((z, np.array([-12., -3., -1., 0., 1., 3., 12.])))
    q = np.concatenate((q, np.zeros(7)))
    fg = np.concatenate((np.ones(35, dtype=bool), np.zeros(7, dtype=bool)))
    _, loss, grad = terms(z, q, fg)
    h = 1e-5
    _, plus, _ = terms(z + h, q, fg)
    _, minus, _ = terms(z - h, q, fg)
    errors = {n: float(np.max(np.abs((plus[n] - minus[n]) / (2 * h) - grad[n]))) for n in OBJECTIVES}
    need(max(errors.values()) < 3e-9, "Independent finite-difference scalar check failed")
    need(np.array_equal(loss["background_half_bce_qfl"][fg], loss["qfl_beta2"][fg]) and
         np.array_equal(grad["background_half_bce_qfl"][fg], grad["qfl_beta2"][fg]),
         "Foreground direct term changed")
    saved = {"bbox_xyxy": [0., 0., 10., 10.], "confidence": .3,
             "keypoints": [[0., 9., .6], [10., 9., .7]]}
    matrix = np.array([[0., 0., 10., 10., .3, 0., 9., .6, 10., 9., .7]])
    need(correspond(matrix, saved)["anchor_index"] == 0, "Unique correspondence failed")
    need(correspond(np.repeat(matrix, 2, axis=0), saved)["anchor_index"] is None,
         "Ambiguous correspondence was silently resolved")
    changed = matrix.copy()
    changed[0, 0] += COORDINATE_ATOL * 2
    need(correspond(changed, saved)["anchor_index"] is None, "Out-of-bound candidate was borrowed")
    same = {key: correspond(matrix, saved) for key in ("a", "b")}
    different = reject_correspondence_collisions(dict(same), {"a": "old1", "b": "old2"})
    repeated_role = reject_correspondence_collisions(dict(same), {"a": "old1", "b": "old1"})
    need(all(r["anchor_index"] is None for r in different.values()) and
         all(r["anchor_index"] == 0 for r in repeated_role.values()),
         "Distinct output collision or repeated role distinction lost")
    rejected = False
    try:
        terms(np.array([0.]), np.array([.5]), np.array([False]))
    except RuntimeError:
        rejected = True
    need(rejected, "Invalid positive-background target accepted")
    common = "fixture/one2many/"
    prefix = common + "r50/"
    fixture = {common + "logits": np.array([0.], dtype=np.float32),
               common + "native_probabilities": np.array([.5], dtype=np.float32),
               common + "original_predictions": matrix,
               prefix + "q": np.array([0.], dtype=np.float32),
               prefix + "foreground": np.array([True]), prefix + "owner": np.array([0]),
               prefix + "gt_points": np.zeros((1, 2, 3), dtype=np.float32),
               prefix + "pair_gt": np.array([], dtype=np.int32),
               prefix + "pair_anchor": np.array([], dtype=np.int32)}
    row = anchor_case(fixture, common, "r50", 0, {"native_class_gain": .5, "normalizer": 1.},
                      ["r50/fixture/R001"])
    need(row["native_foreground"] and row["native_owner_reference_id"] == "r50/fixture/R001" and
         not row["owner_components"]["pair_evaluated_for_assignment"] and
         row["objectives"]["background_half_bce_qfl"] == row["objectives"]["qfl_beta2"],
         "Unevaluated zero-target foreground owner was dropped or reclassified")
    return {"status": "passed", "finite_difference_checks": len(z) * 4,
            "maximum_absolute_errors": errors, "foreground_identity_checks": int(fg.sum()) * 2,
            "zero_target_foreground_preserved": True, "ambiguity_and_no_match_stay_unavailable": True,
            "unevaluated_zero_target_foreground_owner_preserved": True,
            "distinct_archived_outputs_cannot_share_one_current_anchor": True,
            "repeated_roles_for_same_archived_output_preserved": True,
            "model_forwards": 0, "optimizer_updates": 0}


def verify_autograd(samples):
    import torch
    import torch.nn.functional as functional
    z = np.array([r[0] for r in samples], dtype=np.float64)
    q = np.array([r[1] for r in samples], dtype=np.float64)
    fg = np.array([r[2] for r in samples], dtype=bool)
    _, losses, gradients = terms(z, q, fg)
    checked_errors = {}
    for name in OBJECTIVES:
        leaf = torch.tensor(z, dtype=torch.float64, requires_grad=True)
        target = torch.tensor(q, dtype=torch.float64)
        probability = leaf.sigmoid()
        base = functional.binary_cross_entropy_with_logits(leaf, target, reduction="none")
        focal = (probability - target).square() * base
        actual = {"native_bce": base, "qfl_beta2": focal,
                  "global_half_bce_qfl": (base + focal) / 2,
                  "background_half_bce_qfl": torch.where(torch.tensor(fg), focal, (base + focal) / 2)}[name]
        derivative, = torch.autograd.grad(actual.sum(), leaf)
        error = float(np.max(np.abs(derivative.numpy() - gradients[name])))
        need(np.allclose(actual.detach().numpy(), losses[name], rtol=1e-10, atol=1e-12) and
             np.allclose(derivative.numpy(), gradients[name], rtol=1e-10, atol=1e-12),
             "Independent autograd comparison failed: " + name)
        checked_errors[name] = error
    return {"status": "passed", "points_per_objective": len(samples),
            "maximum_derivative_absolute_errors": checked_errors, "model_backwards": 0}


def preflight():
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for name, expected in PINNED_PACKAGES.items():
        need(version(name) == expected, "Runtime package differs: " + name)
    return {"status": "passed", "scalar": scalar_preflight(), "runtime": native.native_contract(),
            "native_observer": observe.synthetic_preflight(),
            "autograd": verify_autograd([(-3., .7, True), (2., 0., False),
                                         (0., 0., True), (0., .5, True)]),
            "image_forwards": 0, "checkpoint_loaded": False}


def archive_inputs(path):
    """Inspect immutable return bytes without loading a checkpoint."""
    checked(path, native.EVIDENCE_SHA)
    with ZipFile(path) as archive:
        inventory = json.loads(archive.read("inventory.json"))
        need(set(archive.namelist()) == set(inventory) | {"inventory.json"}, "Return archive members differ")
        for name, expected in inventory.items():
            payload = archive.read(name)
            need(len(payload) == expected["bytes"] and digest(payload) == expected["sha256"],
                 "Return inventory mismatch: " + name)
        staging = json.loads(archive.read("staging.json"))
        need(digest(archive.read("staging.json")) == native.STAGING_SHA, "Original staging identity differs")
        need(staging["roles"]["reference"] == staging["roles"]["candidate"], "Original paired image roles differ")
        entries = sorted((r for r in staging["roles"]["reference"] if r["split"] == "val"),
                         key=lambda r: r["id"])
        need(len(entries) == 20 and all(r["source_kind"] == "original" for r in entries),
             "Expected twenty original development images")
        labels = {r["id"]: archive.read("references/r50/labels/" + r["id"] + ".txt") for r in entries}
        for identity, payload in labels.items():
            need(digest(payload) == staging["references"]["r50"]["labels"][identity]["sha256"],
                 "Archived primary reference differs")
        detail = json.loads(gzip.decompress(archive.read("evaluation/details.json.gz")))
        summary = json.loads(archive.read("evaluation/summary.json"))
    return {"staging": staging, "entries": entries, "labels": labels, "detail": detail,
            "summary": summary, "inventory_members_verified": len(inventory)}


def freeze_selectors(data, root=ROOT):
    """Every operating output and the complete R87 target inventory, before inference."""
    detail = data["detail"]
    prior_predictions = read(root / "docs/thesis/evidence/partial-detection-r68/predictions.json.gz")
    prior_selections = read(root / "docs/thesis/evidence/duplicate-audit-r66/selected-original-indices.json.gz")
    outputs = []
    for role, arm in ROLES.items():
        for entry in data["entries"]:
            identity = entry["id"]
            score = detail["per-image"]["r50"][arm]["original"][identity]
            targets = parse_labels(data["labels"][identity].decode(), 1280, 720, identity)
            need(score_image(targets, detail["predictions"][arm]["original"][identity],
                             1280, 720, .5, .5) == score,
                 "Archived original-view scoring no longer replays exactly")
            method = "pr157_" + role
            need(prior_predictions[method]["unchanged"][identity] ==
                 detail["predictions"][arm]["two_view"][identity],
                 "Existing output-rule indices refer to another prediction pool")
            selected_050 = set(prior_selections[method]["additional_nms_050"][identity])
            matched = {row["prediction_index"]: row["reference_index"]
                       for row in detail["cases"]["r50"][arm]["original"]
                       if row["image"] == identity and row["detected"]}
            for index, prediction in enumerate(detail["predictions"][arm]["original"][identity]):
                category = ("matched" if index in matched else "duplicate" if index in
                            score["duplicate_prediction_indices"] else "other_extra")
                outputs.append({"checkpoint": role, "image_id": identity, "prediction_index": index,
                                "case_id": f"{role}/{identity}/P{index:03d}", "archived_r50_category": category,
                                "archived_r50_evaluation_reference_id": f"r50/{identity}/R{matched[index]+1:03d}" if index in matched else None,
                                "retained_by_existing_additional_nms_050": index in selected_050,
                                "saved_prediction": prediction,
                                "saved_two_view_prediction": detail["predictions"][arm]["two_view"][identity][index]})
    summary = read(root / CASE_ROOT / "summary.json")
    target_cases = read(root / CASE_ROOT / "misses-and-recoveries.json")["cases"]
    need(len(summary["recovered_ids"]) == 6 and not summary["lost_ids"] and len(target_cases) == 18,
         "Frozen QFL recoveries or miss inventory differs")
    regression = read(root / CASE_ROOT / "corner-changes.json")["comparisons"]["qfl_vs_native_two_view"]["10"]["lost"]
    need(regression == ["new_000008/R011"], "Frozen ten-pixel regression differs")
    counts = Counter((row["checkpoint"], row["archived_r50_category"]) for row in outputs)
    need(counts["native", "duplicate"] == 4 and counts["native", "other_extra"] == 45 and
         counts["qfl", "duplicate"] == 17 and counts["qfl", "other_extra"] == 66, "Frozen extra-output inventory differs")
    support_outputs = []
    for target_case in target_cases:
        target_id = target_case["reference"]["id"]
        for role in ROLES:
            pool = target_case["models"][role]["pools"]["saved_low_floor_native_outputs"]
            for selection in ("best_overlap_output", "highest_scored_eligible_output"):
                saved = pool[selection]
                support_outputs.append({"checkpoint": role, "image_id": target_id.split("/")[0],
                                        "case_id": role + "/" + target_id + "/" + selection,
                                        "archived_r50_reference_id": "r50/" + target_id, "archived_r50_outcome": target_case["outcome"],
                                        "role": selection, "saved_prediction": saved,
                                        "archived_r50_six_recovery_case": target_id in summary["recovered_ids"],
                                        "source": "Frozen archived low-floor post-native-NMS output pool"})
    return {"schema": "qfl-assignment-r90-selectors-v1", "archive_sha256": native.EVIDENCE_SHA,
            "evidence_sha256": {name: sha(root / CASE_ROOT / name) for name in CASE_FILES},
            "operating_outputs": outputs, "misses_and_recoveries": target_cases,
            "archived_support_outputs": support_outputs,
            "recovered_ids": summary["recovered_ids"], "ten_pixel_regression_ids": regression,
            "output_counts": {role: {k: counts[role, k] for k in ("matched", "duplicate", "other_extra")} for role in ROLES},
            "selection": protocol()["case_selection"]}


def prepare(work, cache, source):
    proof = preflight()
    returns = cache / "pr157"
    returns.mkdir(parents=True, exist_ok=True)
    archive = native.obtain_evidence(returns)
    data = archive_inputs(archive)
    manifest = native.obtain_models(returns, True)
    sensitivity = read(ROOT / CASE_ROOT / "r73-reference-only-replay.json")
    selectors = freeze_selectors(data)
    entries = []
    for old in data["entries"]:
        identity = old["id"]
        labels = {"r50": data["labels"][identity]}
        spec = sensitivity["label_hashes"][identity]
        newer = checked(ROOT / spec["git_path"], spec["sha256"])
        labels["r73"] = newer.read_bytes()
        paths = {ref: "labels/" + ref + "/" + identity + ".txt" for ref in REFERENCES}
        for ref in REFERENCES:
            frozen(work / "dataset" / paths[ref], labels[ref])
        entries.append({**old, "image": "images/" + identity + ".png", "label": paths["r50"],
                        "reference_labels": paths, "reference_sha256": {ref: digest(labels[ref]) for ref in REFERENCES}})
    def stage_image(row):
        path = native.download(
            f"https://media.githubusercontent.com/media/Siuuuers/dl/{native.r61.r47.SOURCE_INPUTS}/{row['image_source']}",
            cache / "images" / (row["id"] + ".png"), row["image_sha256"])
        frozen(work / "dataset" / row["image"], path.read_bytes())
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(stage_image, entries))
    for role, arm in ROLES.items():
        frozen(work / "models" / (role + ".pt"), checked(returns / manifest["models"][arm]["model_file"],
                                                       native.MODELS[arm]).read_bytes())
    save(work / "inputs/archived-details.json.gz", data["detail"])
    save(work / "inputs/archived-summary.json", data["summary"])
    save(work / "inputs/return-manifest.json", manifest)
    save(work / "selectors.json", selectors)
    plan = {"source": source, "protocol": protocol(), "entries": entries,
            "selectors_sha256": sha(work / "selectors.json"),
            "original_training_cohort": {"photographs": 142, "fronts": 3999},
            "original_archive_sha256": native.EVIDENCE_SHA,
            "original_archive_inventory_members_verified": data["inventory_members_verified"],
            "original_staging_sha256": native.STAGING_SHA,
            "recipe": native.r61.get_recipe(native.r61.RECIPE),
            "prepared_files_sha256": {str(p.relative_to(work)): sha(p) for p in sorted((work / "inputs").glob("*"))}}
    save(work / "plan.json", plan)
    save(work / "source.json", source)
    verify_inputs(work, source)
    save(work / "preflight.json", {**proof, "planned_image_forwards": 40,
                                  "full_run_status": "prepared_not_executed"})
    print("Prepared exact PR157 checkpoints, twenty images, both references and complete case inventory. Zero image forwards.", flush=True)


def verify_inputs(work, source):
    plan = read(work / "plan.json")
    need(plan["source"] == source and plan["protocol"] == protocol(), "Prepared source/protocol differs")
    checked(work / "selectors.json", plan["selectors_sha256"])
    counts = {ref: Counter() for ref in REFERENCES}
    for row in plan["entries"]:
        path = checked(work / "dataset" / row["image"], row["image_sha256"])
        need(native.r61.image_size(path.read_bytes()) == (1280, 720), "Image dimensions differ")
        for ref in REFERENCES:
            labels = checked(work / "dataset" / row["reference_labels"][ref], row["reference_sha256"][ref])
            targets = observe.nominal_targets(labels.read_text(), row["id"])
            counts[ref].update(images=1, fronts=len(targets), empty=int(not targets))
    need(dict(counts["r50"]) == {"images": 20, "fronts": 654, "empty": 3} and
         dict(counts["r73"]) == {"images": 20, "fronts": 658, "empty": 3}, "Reference cohort differs")
    for role, arm in ROLES.items():
        checked(work / "models" / (role + ".pt"), native.MODELS[arm])
    for name, expected in plan["prepared_files_sha256"].items():
        checked(work / name, expected)
    need(read(work / "selectors.json") == freeze_selectors(
        {"detail": read(work / "inputs/archived-details.json.gz"), "entries": plan["entries"],
         "labels": {row["id"]: (work / "dataset" / row["reference_labels"]["r50"]).read_bytes()
                    for row in plan["entries"]}}),
        "Frozen selectors no longer reproduce")
    return plan


def matrices(data):
    """All raw anchors in input and identically clipped original coordinates."""
    matrix = np.concatenate((data["pred_boxes"].numpy(), data["p"].numpy()[:, None],
                             np.concatenate((data["pred_points"].numpy(),
                                             data["point_probability"].numpy()[..., None]), axis=2).reshape(-1, 6)), axis=1)
    original = matrix.copy()
    original[:, [1, 3, 6, 9]] -= np.float32(8)
    original[:, [0, 2, 5, 8]] = np.clip(original[:, [0, 2, 5, 8]], 0, 1280)
    original[:, [1, 3, 6, 9]] = np.clip(original[:, [1, 3, 6, 9]], 0, 720)
    return matrix, original


def complete_state_hash(model):
    """All named parameters and registered buffers, including nonpersistent ones."""
    value = hashlib.sha256()
    for kind, values in (("parameter", model.named_parameters()), ("buffer", model.named_buffers())):
        for name, tensor in sorted(values):
            tensor = tensor.detach().cpu().contiguous()
            value.update(encoded([kind, name, str(tensor.dtype), list(tensor.shape)]))
            value.update(tensor.numpy().tobytes())
    return value.hexdigest()


def prediction(matrix, anchor):
    value = matrix[anchor]
    return {"class_id": 0, "bbox_xyxy": value[:4].tolist(), "confidence": float(value[4]),
            "keypoints": value[5:].reshape(2, 3).tolist()}


def operating_outputs(input_matrix, original_matrix):
    """Repeat the archived low-floor NMS, operating cutoff and postclip rule."""
    import torch
    import torchvision
    from ultralytics.utils import nms
    raw = input_matrix.copy()
    raw[:, :2] = (input_matrix[:, :2] + input_matrix[:, 2:4]) / 2
    raw[:, 2:4] = input_matrix[:, 2:4] - input_matrix[:, :2]
    _, kept = nms.non_max_suppression(torch.from_numpy(raw.T[None]).clone(), conf_thres=.001,
                                     iou_thres=.70, max_det=300, nc=1, end2end=False,
                                     rotated=False, return_idxs=True)
    low = [int(a) for a in kept[0].tolist()]
    selected = [a for a in low if float(original_matrix[a, 4]) > .25]
    predictions = [prediction(original_matrix, a) for a in selected]
    final, audit = postclip_nms(predictions)
    anchors = [selected[i - 1] for i in audit["retained_primary_prediction_ids"]]
    return {"native_low_floor_anchors": low, "operating_anchors": anchors,
            "operating_predictions": final, "postclip_audit": audit,
            "nms_operator": "torchvision.ops.nms",
            "native_output_cap_reached": len(low) >= 300}


def collect(work, source):
    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    plan = verify_inputs(work, source)
    proof = preflight()
    need(not (work / "raw").exists(), "Partial raw run preserved. Choose a fresh work directory.")
    (work / "raw").mkdir()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    observations, calls, states, raw_files, outputs = [], [], {}, {}, {}
    for role in ROLES:
        model = YOLO(str(work / "models" / (role + ".pt"))).model.float().to("cpu").eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.args = get_cfg(overrides={**plan["recipe"], "task": "pose", "mode": "train"})
        head = model.model[-1]
        need(type(head).__name__ == "Pose26" and head.reg_max == 1 and head.nc == 1 and
             list(head.kpt_shape) == [2, 3] and all(not m.training for m in model.modules()),
             "Expected unfused frozen two-corner Pose26")
        before = native.state_hash(model)
        complete_before = complete_state_hash(model)
        criterion = model.init_criterion()
        need(type(criterion).__name__ == "E2ELoss" and
             all(type(getattr(criterion, b)).__name__ == "PoseLoss26" for b in BRANCHES),
             "Expected native dual-head criterion")
        seen = []
        def count_forward(module, args):
            need(torch.get_num_threads() == 2, "Forward thread count differs")
            seen.append(list(args[0].shape))
        hook = model.register_forward_pre_hook(count_forward)
        arrays = {}
        outputs[role] = {}
        with torch.inference_mode():
            for row in plan["entries"]:
                batches = {ref: native.input_batch(work, {**row, "label": row["reference_labels"][ref]}, "cpu")
                           for ref in REFERENCES}
                batch = batches["r50"]
                need(torch.equal(batch["img"], batches["r73"]["img"]), "Reference sensitivity changed image input")
                need(list(batch["img"].shape) == [1, 3, 736, 1280], "Input shape differs")
                input_hash = digest(batch["img"].numpy().tobytes())
                result = model(batch["img"])
                calls.append([role, row["id"]])
                need(isinstance(result, tuple) and set(result[1]) == set(BRANCHES), "Both raw heads required")
                for branch_name in BRANCHES:
                    branch = getattr(criterion, branch_name)
                    for ref in REFERENCES:
                        data = observe.observe(branch, result[1][branch_name], batches[ref])
                        image_record = observe.image_record(data, "development", row["id"], branch_name, branch, input_hash)
                        image_record.update(checkpoint=role, reference=ref,
                                            constructor_branch_context={"one2many": criterion.o2m,
                                                                        "one2one": criterion.o2o,
                                                                        "updates": criterion.updates},
                                            branch_schedule_weight_applied=False)
                        need(image_record["native_class_gain"] == .5, "Native classification gain differs")
                        observations.append(image_record)
                        common = f"{row['id']}/{branch_name}/"
                        if ref == "r50":
                            input_matrix, original_matrix = matrices(data)
                            arrays.update({common + "logits": data["logits"].numpy(),
                                           common + "native_probabilities": data["p"].numpy(),
                                           common + "input_predictions": input_matrix,
                                           common + "original_predictions": original_matrix,
                                           common + "anchor_centers": data["centers"].numpy(),
                                           common + "strides": data["strides"].numpy()})
                            if branch_name == "one2many":
                                outputs[role][row["id"]] = operating_outputs(input_matrix, original_matrix)
                        else:
                            need(np.array_equal(arrays[common + "logits"], data["logits"].numpy()) and
                                 np.array_equal(arrays[common + "native_probabilities"], data["p"].numpy()),
                                 "Reference sensitivity changed raw scores")
                        prefix = common + ref + "/"
                        owner = data["gt"].numpy().astype(np.int32)
                        owner[~data["fg"].numpy().astype(bool)] = -1
                        pair_gt, pair_anchor = data["indices"][1], data["indices"][2]
                        arrays.update({prefix + "q": data["q"].numpy(),
                                       prefix + "foreground": data["fg"].numpy().astype(bool),
                                       prefix + "owner": owner,
                                       prefix + "gt_boxes": data["boxes"].numpy(),
                                       prefix + "gt_points": data["points"].numpy(),
                                       prefix + "pair_gt": pair_gt.numpy().astype(np.int32),
                                       prefix + "pair_anchor": pair_anchor.numpy().astype(np.int32),
                                       prefix + "pair_ciou": data["ciou"].numpy(),
                                       prefix + "pair_oks": data["oks"].numpy(),
                                       prefix + "pair_quality": data["quality"].numpy(),
                                       prefix + "pair_alignment": data["alignment"][pair_gt, pair_anchor].numpy()})
                print(role, len(seen), "/20 frozen image forwards", flush=True)
        hook.remove()
        after = native.state_hash(model)
        complete_after = complete_state_hash(model)
        need(before == after and complete_before == complete_after and seen == [[1, 3, 736, 1280]] * 20 and
             all(not p.requires_grad and p.grad is None for p in model.parameters()) and
             all(not m.training for m in model.modules()), "Model state or forward scope changed")
        filename = "raw/assignment-" + role + ".npz"
        np.savez_compressed(work / filename, **arrays)
        raw_files[role] = {"filename": filename, "sha256": sha(work / filename),
                           "bytes": (work / filename).stat().st_size}
        states[role] = {"before_sha256": before, "after_sha256": after, "image_forwards": len(seen),
                        "all_named_parameters_and_buffers_before_sha256": complete_before,
                        "all_named_parameters_and_buffers_after_sha256": complete_after,
                        "setup_forwards": 0, "optimizer_updates": 0, "model_backwards": 0,
                        "state_scope": "Both state_dict and all named parameters/registered buffers are hashed. Derived unregistered native decode caches are runtime tensors, not learned state."}
        del model, criterion, arrays
    need(len(calls) == 40 and len(observations) == 160, "Full run membership differs")
    for name, value in (("images.json", observations), ("calls.json", calls), ("states.json", states),
                        ("raw-files.json", raw_files), ("outputs.json.gz", outputs), ("run-preflight.json", proof)):
        save(work / name, value)
    return analyze(work, source)


def pair_lookup(cache, prefix):
    key = ("eligible_pair_lookup", prefix)
    if key not in cache:
        cache[key] = {(int(g), int(a)): i for i, (g, a) in
                      enumerate(zip(cache[prefix + "pair_gt"], cache[prefix + "pair_anchor"]))}
    return cache[key]


def anchor_case(cache, common, ref, anchor, obs, target_ids):
    """Record actual owner separately from an evaluation or descriptive identity."""
    prefix = common + ref + "/"
    fg = bool(cache[prefix + "foreground"][anchor])
    owner = int(cache[prefix + "owner"][anchor]) if fg else None
    z = float(cache[common + "logits"][anchor])
    q = float(cache[prefix + "q"][anchor])
    p, losses, gradients = terms([z], [q], [fg])
    scale = obs["native_class_gain"] / obs["normalizer"]
    components = None
    if fg:
        pairs = pair_lookup(cache, prefix)
        index = pairs.get((owner, anchor))
        known = int((cache[prefix + "gt_points"][owner, :, 2] > 0).sum())
        if index is None:
            need(q == 0, "Unevaluated native owner unexpectedly has positive q")
            components = {"pair_evaluated_for_assignment": False, "known_corners": known,
                          "ciou_clamped": None, "oks_known_only": None,
                          "combined_assignment_quality": 0., "alignment": 0.}
        else:
            components = {"pair_evaluated_for_assignment": True, "known_corners": known,
                          "ciou_clamped": float(cache[prefix + "pair_ciou"][index]),
                          "oks_known_only": float(cache[prefix + "pair_oks"][index]) if known else None,
                          "combined_assignment_quality": float(cache[prefix + "pair_quality"][index]),
                          "alignment": float(cache[prefix + "pair_alignment"][index])}
    return {"anchor_index": int(anchor), "native_foreground": fg,
            "native_owner_reference_id": target_ids[owner] if fg else None,
            "logit": z, "probability_native_float32": float(cache[common + "native_probabilities"][anchor]),
            "probability_float64_from_logit": float(p[0]), "q": q,
            "normalizer": obs["normalizer"], "native_class_gain": obs["native_class_gain"],
            "owner_components": components,
            "prediction": prediction(cache[common + "original_predictions"], anchor),
            "objectives": {name: {"loss": float(losses[name][0] * scale),
                                   "logit_derivative": float(gradients[name][0] * scale)}
                           for name in OBJECTIVES}}


def analyze(work, source):
    """Recalculate scalar objectives and case associations without model calls."""
    import torch
    import torch.nn.functional as functional
    torch.set_num_threads(2)
    plan = verify_inputs(work, source)
    selectors = read(work / "selectors.json")
    archived = read(work / "inputs/archived-details.json.gz")
    observations = read(work / "images.json")
    outputs = read(work / "outputs.json.gz")
    raw_files = read(work / "raw-files.json")
    expected_calls = [[role, row["id"]] for role in ROLES for row in plan["entries"]]
    need(read(work / "calls.json") == expected_calls, "Recorded forward membership differs")
    expected_obs = [(role, row["id"], branch, ref) for role in ROLES for row in plan["entries"]
                    for branch in BRANCHES for ref in REFERENCES]
    need([(x["checkpoint"], x["image_id"], x["branch"], x["reference"]) for x in observations] == expected_obs,
         "Assignment membership or order differs")
    obs_by_key = {(x["checkpoint"], x["image_id"], x["branch"], x["reference"]): x for x in observations}
    groups = defaultdict(list)
    image_strata, output_cases, support_cases, missed_roles, replay, samples = [], [], [], [], [], []
    correspondence = Counter()
    support_correspondence = Counter()
    recovered = set(selectors["recovered_ids"])
    regression = set(selectors["ten_pixel_regression_ids"])
    selector_by_image = defaultdict(list)
    for selection in selectors["operating_outputs"]:
        selector_by_image[selection["checkpoint"], selection["image_id"]].append(selection)
    support_by_image = defaultdict(list)
    for selection in selectors["archived_support_outputs"]:
        support_by_image[selection["checkpoint"], selection["image_id"]].append(selection)
    miss_ids = {r["reference"]["id"] for r in selectors["misses_and_recoveries"]}
    for role, arm in ROLES.items():
        with np.load(checked(work / raw_files[role]["filename"], raw_files[role]["sha256"]), allow_pickle=False) as serialized:
            cache = {key: serialized[key] for key in serialized.files}
            for row in plan["entries"]:
                identity = row["id"]
                mapped = {}
                common = identity + "/one2many/"
                matrix = cache[common + "original_predictions"]
                need(operating_outputs(cache[common + "input_predictions"], matrix) ==
                     outputs[role][identity], "Operating NMS/output reconstruction differs from raw cache")
                for selection in selector_by_image[role, identity]:
                    match = correspond(matrix, selection["saved_prediction"])
                    mapped[selection["prediction_index"]] = match
                reject_correspondence_collisions(mapped, {key: key for key in mapped})
                correspondence.update(m["status"] for m in mapped.values())
                mapped_support = {}
                support_identities = {}
                for selection in support_by_image[role, identity]:
                    saved = selection["saved_prediction"]
                    match = correspond(matrix, saved) if saved is not None else {
                        "status": "unavailable_no_archived_support", "qualified_anchor_count": 0,
                        "anchor_index": None}
                    mapped_support[selection["case_id"]] = match
                    support_identities[selection["case_id"]] = saved["native_record_index"] if saved else selection["case_id"]
                reject_correspondence_collisions(mapped_support, support_identities)
                support_correspondence.update(m["status"] for m in mapped_support.values())
                for branch in BRANCHES:
                    common = identity + "/" + branch + "/"
                    z32 = cache[common + "logits"]
                    need(z32.shape == (19320,) and z32.dtype == np.float32 and np.isfinite(z32).all(),
                         "Raw logit inventory differs")
                    for ref in REFERENCES:
                        prefix = common + ref + "/"
                        obs = obs_by_key[role, identity, branch, ref]
                        q32, fg, owners = (cache[prefix + k] for k in ("q", "foreground", "owner"))
                        need(q32.shape == fg.shape == owners.shape == z32.shape and q32.dtype == np.float32 and
                             fg.dtype == np.bool_ and np.array_equal(owners == -1, ~fg), "Cached assignment types differ")
                        denominator = float(torch.from_numpy(q32).sum().clamp(min=1))
                        bce = float(functional.binary_cross_entropy_with_logits(
                            torch.from_numpy(z32), torch.from_numpy(q32), reduction="none").sum())
                        need(denominator == obs["normalizer"] and bce == obs["class_BCE_sum"] and
                             int(fg.sum()) == obs["native_foreground"], "Exact native FP32 replay differs")
                        need(np.array_equal(torch.from_numpy(z32).sigmoid().numpy(),
                                            cache[common + "native_probabilities"]), "Native probabilities differ")
                        p, losses, gradients = terms(z32, q32, fg)
                        scale = obs["native_class_gain"] / denominator
                        gt_known = (cache[prefix + "gt_points"][..., 2] > 0).sum(-1)
                        owner_known = np.full(len(z32), -1, dtype=np.int32)
                        owner_known[fg] = gt_known[owners[fg]]
                        for stratum, mask in prior_math.masks(fg, q32, owner_known).items():
                            for direction, sign in (("all", np.ones(len(p), dtype=bool)),
                                                    ("increase_score", p < q32), ("decrease_score", p > q32),
                                                    ("stationary", p == q32)):
                                selected = mask & sign
                                metrics = {name: prior_math.metric(losses[name], gradients[name], selected, scale)
                                           for name in OBJECTIVES}
                                record = {"checkpoint": role, "image_id": identity, "reference": ref,
                                          "branch": branch, "stratum": stratum, "direction": direction,
                                          "objectives": metrics}
                                image_strata.append(record)
                                groups[role, ref, branch, stratum, direction].append(record)
                        for a in np.linspace(0, len(z32) - 1, 17, dtype=int):
                            samples.append((float(z32[a]), float(q32[a]), bool(fg[a])))
                        if branch != "one2many":
                            continue
                        targets = parse_labels((work / "dataset" / row["reference_labels"][ref]).read_text(),
                                               1280, 720, identity)
                        target_ids = [f"{ref}/{identity}/R{i+1:03d}" for i in range(len(targets))]
                        old_predictions = archived["predictions"][arm]["original"][identity]
                        new_predictions = outputs[role][identity]["operating_predictions"]
                        old_score = score_image(targets, old_predictions, 1280, 720, .5, .5)
                        new_score = score_image(targets, new_predictions, 1280, 720, .5, .5)
                        old_matched = {m["prediction_index"]: m["gold_index"] for m in old_score["matches"]}
                        old_by_ref = {m["gold_index"]: m["prediction_index"] for m in old_score["matches"]}
                        new_by_ref = {m["gold_index"]: m["prediction_index"] for m in new_score["matches"]}
                        rematched, unverifiable_matches = [], []
                        for gi in sorted(set(old_by_ref) & set(new_by_ref)):
                            old_anchor = mapped[old_by_ref[gi]]["anchor_index"]
                            new_anchor = outputs[role][identity]["operating_anchors"][new_by_ref[gi]]
                            if old_anchor is None:
                                unverifiable_matches.append(target_ids[gi])
                            elif old_anchor != new_anchor:
                                rematched.append(target_ids[gi])
                        replay.append({"checkpoint": role, "reference": ref, "image_id": identity,
                                       "archived": old_score, "reconstructed": new_score,
                                       "operating_anchor_indices": outputs[role][identity]["operating_anchors"],
                                       "lost_reference_ids": [target_ids[i] for i in sorted(set(old_by_ref)-set(new_by_ref))],
                                       "gained_reference_ids": [target_ids[i] for i in sorted(set(new_by_ref)-set(old_by_ref))],
                                       "rematched_reference_ids_with_available_correspondence": rematched,
                                       "matched_reference_ids_with_unavailable_old_correspondence": unverifiable_matches,
                                       "same_detection_counts": all(old_score[k] == new_score[k]
                                                                   for k in ("tp", "fn", "fp", "duplicate_fp", "other_fp"))})
                        for selection in selector_by_image[role, identity]:
                            match = mapped[selection["prediction_index"]]
                            prediction_index = selection["prediction_index"]
                            saved_box = selection["saved_prediction"]["bbox_xyxy"]
                            overlaps = [observe.box_iou(saved_box, target["bbox_xyxy"]) for target in targets]
                            greatest = int(np.argmax(overlaps)) if overlaps and max(overlaps) > 0 else None
                            eligible_refs = [target_ids[i] for i, value in enumerate(overlaps) if value >= .5]
                            matched_gt = old_matched.get(prediction_index)
                            category = ("matched" if matched_gt is not None else "duplicate" if
                                        prediction_index in old_score["duplicate_prediction_indices"] else "other_extra")
                            current = None
                            if match["anchor_index"] is not None:
                                current = anchor_case(cache, common, ref, match["anchor_index"], obs, target_ids)
                                samples.append((current["logit"], current["q"], current["native_foreground"]))
                            output_cases.append({**selection, "reference": ref, "correspondence": match,
                                                 "saved_output_evaluation_under_current_reference": {
                                                     "category": category,
                                                     "matched_reference_id": target_ids[matched_gt] if matched_gt is not None else None,
                                                     "eligible_reference_ids": eligible_refs,
                                                     "greatest_positive_overlap_reference_id": target_ids[greatest] if greatest is not None else None,
                                                     "greatest_reference_iou": overlaps[greatest] if greatest is not None else 0.,
                                                     "association_is_not_physical_identity": True},
                                                 "current_anchor": current,
                                                 "reconstructed_operating_output": match["anchor_index"] in
                                                 outputs[role][identity]["operating_anchors"] if current else None})
                        for selection in support_by_image[role, identity]:
                            match = mapped_support[selection["case_id"]]
                            current = None
                            if match["anchor_index"] is not None:
                                current = anchor_case(cache, common, ref, match["anchor_index"], obs, target_ids)
                                samples.append((current["logit"], current["q"], current["native_foreground"]))
                            support_cases.append({**selection, "reference": ref,
                                                  "correspondence": match, "current_anchor": current})
                        for gi, target in enumerate(targets):
                            target_id = target_ids[gi]
                            primary_id = f"{identity}/R{gi+1:03d}"
                            primary_focus = ref == "r50" and primary_id in miss_ids | recovered | regression
                            if (not primary_focus and
                                    gi not in old_score["unmatched_gold_indices"] and
                                    gi not in new_score["unmatched_gold_indices"]):
                                continue
                            overlap = np.array([observe.box_iou(box, target["bbox_xyxy"])
                                                for box in matrix[:, :4]])
                            best = int(np.argmax(overlap))
                            eligible = np.flatnonzero(overlap >= .5)
                            top = int(eligible[np.argmax(matrix[eligible, 4])]) if len(eligible) else None
                            for name, anchor in (("greatest_raw_iou", best), ("highest_scored_eligible_raw", top)):
                                current = anchor_case(cache, common, ref, anchor, obs, target_ids) if anchor is not None else None
                                missed_roles.append({"checkpoint": role, "reference": ref, "image_id": identity,
                                                     "reference_id": target_id, "known_corners": sum(x[2] > 0 for x in target["keypoints"]),
                                                     "role": name, "selection_source": "Fixed rule on reconstructed all-anchor outputs",
                                                     "archived_missed": gi in old_score["unmatched_gold_indices"],
                                                     "reconstructed_missed": gi in new_score["unmatched_gold_indices"],
                                                     "six_recovery_case": primary_id in recovered if ref == "r50" else None,
                                                     "ten_pixel_regression_case": primary_id in regression if ref == "r50" else None,
                                                     "r50_case_identity_transferred_to_other_reference": False,
                                                     "eligible_raw_anchors": len(eligible),
                                                     "reference_iou": float(overlap[anchor]) if anchor is not None else None,
                                                     "current_anchor": current})
    totals = []
    for key, records in sorted(groups.items()):
        metrics = {name: {field: sum(r["objectives"][name][field] for r in records)
                          for field in records[0]["objectives"][name]} for name in OBJECTIVES}
        totals.append({**dict(zip(("checkpoint", "reference", "branch", "stratum", "direction"), key)),
                       "images": len(records), "objectives": metrics})
    case_groups = {}
    for row in output_cases:
        for rule in (("unchanged", "existing_additional_nms_050") if
                     row["retained_by_existing_additional_nms_050"] else ("unchanged",)):
            key = (row["checkpoint"], row["reference"],
                   row["saved_output_evaluation_under_current_reference"]["category"], rule)
            if key not in case_groups:
                case_groups[key] = {
                    **dict(zip(("checkpoint", "reference", "archived_output_category", "rule_subset"), key)),
                    "cases": 0, "mapped": 0, "unavailable": 0, "native_foreground": 0,
                    "native_background": 0, "foreground_zero_q": 0, "positive_q": 0, "q_above025": 0,
                    "objectives": {name: {"normalized_loss_sum": 0., "gradient_signed_sum": 0.,
                                          "increase_score_mass": 0., "decrease_score_mass": 0.}
                                   for name in OBJECTIVES}}
            group = case_groups[key]
            group["cases"] += 1
            actual = row["current_anchor"]
            if actual is None:
                group["unavailable"] += 1
                continue
            group["mapped"] += 1
            group["native_foreground"] += int(actual["native_foreground"])
            group["native_background"] += int(not actual["native_foreground"])
            group["foreground_zero_q"] += int(actual["native_foreground"] and actual["q"] == 0)
            group["positive_q"] += int(actual["q"] > 0)
            group["q_above025"] += int(actual["q"] > .25)
            for name, values in actual["objectives"].items():
                derivative = values["logit_derivative"]
                group["objectives"][name]["normalized_loss_sum"] += values["loss"]
                group["objectives"][name]["gradient_signed_sum"] += derivative
                group["objectives"][name]["increase_score_mass"] += max(-derivative, 0.)
                group["objectives"][name]["decrease_score_mass"] += max(derivative, 0.)
    proof = verify_autograd(samples)
    summary = {"schema": "qfl-assignment-r90-results-v1", "status": "completed", "source": source,
               "protocol": protocol(), "image_forwards": 40, "branch_images": 80,
               "assignment_records": 160, "optimizer_updates": 0, "model_backwards": 0,
               "correspondence": dict(correspondence),
               "archived_support_correspondence": dict(support_correspondence),
               "archived_operating_outputs": len(selectors["operating_outputs"]),
               "archived_support_roles": len(selectors["archived_support_outputs"]),
               "archived_support_case_rows_under_both_references": len(support_cases),
               "case_rows_under_both_references": len(output_cases),
               "miss_recovery_regression_roles": len(missed_roles),
               "replay_image_reference_rows": len(replay),
               "replay_rows_with_changed_detection_counts": sum(not r["same_detection_counts"] for r in replay),
               "raw_to_operating_nms_and_output_replay_exact": True,
               "rematched_reference_records": sum(len(r["rematched_reference_ids_with_available_correspondence"]) for r in replay),
               "groups": totals, "case_groups": [case_groups[k] for k in sorted(case_groups)],
               "case_group_scope": "Categories recomputed for saved original outputs under each reference. Additional0.50 subset uses its frozen selected output identities, retaining the original category for mechanism comparison. Group subsets overlap. Derivative sums are direct logit terms, not shared-parameter gradients.",
               "raw_files": raw_files,
               "interpretation": protocol()["interpretation"]}
    need(len(observations) == 160 and len(replay) == 80 and
         sum(correspondence.values()) == len(selectors["operating_outputs"]) and
         sum(support_correspondence.values()) == len(selectors["archived_support_outputs"]),
         "Replay inventory differs")
    for name, value in (("summary.json", summary), ("image-strata.json.gz", image_strata),
                        ("output-cases.json.gz", output_cases), ("miss-recovery-roles.json.gz", missed_roles),
                        ("archived-support-cases.json.gz", support_cases),
                        ("operating-replay.json.gz", replay), ("autograd-validation.json", proof)):
        save(work / name, value)
    print("Replayed all fixed objectives and all cases from raw cache. No new model calls.", flush=True)
    return summary


def package(work, source):
    summary = analyze(work, source)
    subprocess.run([sys.executable, "-B", str(ROOT / "scripts/analyze_detection_priorities_r90.py"),
                    "--root", str(ROOT), "--output", str(work / "detection-priorities")], check=True)
    states = read(work / "states.json")
    need(set(states) == set(ROLES) and all(x["before_sha256"] == x["after_sha256"] and
         x["all_named_parameters_and_buffers_before_sha256"] == x["all_named_parameters_and_buffers_after_sha256"] and
         x["image_forwards"] == 20 and x["setup_forwards"] == x["optimizer_updates"] == x["model_backwards"] == 0
         for x in states.values()), "Frozen-state verification differs")
    names = ("plan.json", "source.json", "selectors.json", "preflight.json", "run-preflight.json",
             "images.json", "calls.json", "states.json", "raw-files.json", "outputs.json.gz",
             "summary.json", "image-strata.json.gz", "output-cases.json.gz", "miss-recovery-roles.json.gz",
             "archived-support-cases.json.gz", "operating-replay.json.gz", "autograd-validation.json")
    files = {name: (work / name).read_bytes() for name in names}
    files.update({spec["filename"]: checked(work / spec["filename"], spec["sha256"]).read_bytes()
                  for spec in summary["raw_files"].values()})
    for directory in ("inputs", "detection-priorities"):
        for path in sorted((work / directory).rglob("*")):
            if path.is_file():
                files[str(path.relative_to(work))] = path.read_bytes()
    files.update({"source/" + name: checked(ROOT / name, expected).read_bytes()
                  for name, expected in source["files_sha256"].items()})
    for row in read(work / "plan.json")["entries"]:
        for ref in REFERENCES:
            name = "dataset/" + row["reference_labels"][ref]
            files[name] = (work / name).read_bytes()
    files["protocol.json"] = encoded(protocol())
    files["internal-verification.json"] = encoded({"status": "passed", "recorded_image_forwards": 40,
                                                   "new_image_forwards_in_replay": 0,
                                                   "all_parameters_and_registered_buffers_unchanged": True,
                                                   "raw_caches_included": True,
                                                   "archive_sha256_receipt": "External verification.json binds the final ZIP without a self-hash cycle.",
                                                   "source": source})
    files["inventory.json"] = encoded({name: {"bytes": len(payload), "sha256": digest(payload)}
                                       for name, payload in files.items()})
    path = work / (PREFIX + "-results.zip")
    if not path.exists():
        write_zip(path, files)
    with ZipFile(path) as archive:
        need(archive.testzip() is None and set(archive.namelist()) == set(files) and
             all(archive.read(name) == payload for name, payload in files.items()), "Packaged evidence differs")
    save(work / "verification.json", {"status": "passed", "archive_sha256": sha(path),
                                     "archive_bytes": path.stat().st_size,
                                     "recorded_image_forwards": 40, "new_image_forwards_in_replay": 0,
                                     "raw_caches_included": True, "source": source})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify", "preflight"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--source-commit")
    parser.add_argument("--script-sha256")
    parser.add_argument("--scalar-only", action="store_true")
    args = parser.parse_args()
    if args.action == "preflight":
        print(json.dumps(scalar_preflight() if args.scalar_only else preflight(), indent=2))
        return
    need(not args.scalar_only, "--scalar-only is a preflight-only option")
    need(args.work is not None and args.cache_dir is not None, "--work and --cache-dir required")
    root, work, cache = (p.resolve() for p in (args.root, args.work, args.cache_dir))
    need(all(not a.is_relative_to(b) and not b.is_relative_to(a)
             for a, b in ((root, work), (root, cache), (work, cache))), "Keep source, work and cache separate")
    source = source_identity(root, args.source_commit, args.script_sha256)
    if args.action == "prepare":
        prepare(work, cache, source)
    elif args.action == "run":
        need(not (work / "summary.json").exists(), "Completed result preserved. Use verify or a fresh directory.")
        collect(work, source)
    else:
        package(work, source)


if __name__ == "__main__":
    main()
