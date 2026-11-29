#!/usr/bin/env python3
"""Independently audit the frozen R92 return in PR166 using NumPy only.

This verifies bytes, recorded provenance, direct-logit derivatives and arithmetic
from the returned per-parameter Gram matrices. It does not rerun a model, verify
unsaved parameter-gradient vectors, or reproduce an optimizer update.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import gzip
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RETURN_COMMIT = "490c29a9d42ca915126baa658d0a6ad9d31ce625"
RETURN_PATH = "results/l4/baomai-training-batch-r92-l4-001"
SOURCE_COMMIT = "346e989b2be7971fc8e46c3bfb33bfdf8bd436f6"
DRIVER_SHA = "623d0b0bdfed14848d9aace1cae75ac7a552a6d52bd32a26d46f7396ae61bd1f"
PROTOCOL_SHA = "47edaa2b61c60ef8dba08e09aafb725775a6757951e202e031aa26da5e57d8ff"
PREFIX = "baomai-training-batch-r92"
MANIFEST = PREFIX + "-return-manifest.json"
MANIFEST_SHA = "60c690fbbf28755d8a56688a3b3ca7308a3eb9dbacbd2e0ec5421155aad45518"
ARCHIVE_SHA = "66a6d9221b2bfcf96e0f46c4a8ee1267c175c2b00847c703e57bd60c57e13e5a"
HEADS = ("one2many", "one2one")
KINDS = ("mixed", "nonempty")
SNAPSHOTS = ("initializer", "qfl_return")
COMPONENTS = [h + "/" + c for h in HEADS for c in
              ("classification_qfl", "background_delta", "box", "pose")]
OBJECTIVES = ("qfl", "both_heads_background_half", "one2one_background_half")
BINS = (0., .001, .01, .1, .25, .7023634450182954, 1.)
SHA_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def array_digest(array):
    a = np.ascontiguousarray(array)
    return digest(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())


def close(actual, expected, context, *, rtol=3e-6, atol=1e-7):
    require(np.allclose(actual, expected, rtol=rtol, atol=atol), context)


def equal_tree(actual, expected, context):
    """Compare the independently generated numerical report without text rounding."""
    if isinstance(expected, dict):
        require(set(actual) == set(expected), context + ": keys differ")
        for key in expected:
            equal_tree(actual[key], expected[key], context + "/" + key)
    elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
        close(actual, expected, context, rtol=2e-12, atol=2e-12)
    else:
        require(actual == expected, context + ": values differ")


def git_bytes(commit, path):
    return subprocess.check_output(["git", "show", commit + ":" + path], cwd=ROOT)


def literal_constant(data, name):
    for node in ast.parse(data).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("Missing source constant: " + name)


def checked_zip(data, label):
    archive = ZipFile(io.BytesIO(data))
    infos = archive.infolist()
    names = [i.filename for i in infos]
    require(len(set(names)) == len(names), label + ": duplicate ZIP entries")
    for item in infos:
        p = PurePosixPath(item.filename)
        require(not p.is_absolute() and ".." not in p.parts and "\\" not in item.filename
                and not item.is_dir() and (item.external_attr >> 16) & 0o170000 != 0o120000,
                label + ": unsafe member " + item.filename)
    require(archive.testzip() is None, label + ": ZIP CRC failure")
    return archive


def package_audit(directory):
    if (directory / "committed" / MANIFEST).is_file():
        directory = directory / "committed"
    raw_manifest = (directory / MANIFEST).read_bytes()
    require(digest(raw_manifest) == MANIFEST_SHA, "PR166 manifest pin differs")
    manifest = json.loads(raw_manifest)
    require(manifest["schema"] == "qfl-assignment-r90-return-manifest-v1", "Packaging schema differs")
    require([r["index"] for r in manifest["parts"]] == [1, 2], "Wrapper order differs")
    committed_names = ["README.md", MANIFEST, "verification.json"] + [r["file"] for r in manifest["parts"]]
    committed = {}
    for name in committed_names:
        raw = (directory / name).read_bytes()
        require(raw == git_bytes(RETURN_COMMIT, RETURN_PATH + "/" + name), "Committed PR166 bytes differ: " + name)
        committed[name] = {"bytes": len(raw), "sha256": digest(raw)}
    chunks = []
    for row in manifest["parts"]:
        raw = (directory / row["file"]).read_bytes()
        require(len(raw) == row["bytes"] <= manifest["upload_limit_bytes"] and digest(raw) == row["sha256"], "Wrapper differs")
        with checked_zip(raw, row["file"]) as wrapped:
            require(wrapped.namelist() == [row["member"]], "Wrapper member differs")
            part = wrapped.read(row["member"])
        require(len(part) == row["member_bytes"] and digest(part) == row["member_sha256"], "Raw chunk differs")
        chunks.append(part)
    archive_raw = b"".join(chunks)
    require(len(archive_raw) == manifest["archive"]["bytes"] == 23519956
            and digest(archive_raw) == manifest["archive"]["sha256"] == ARCHIVE_SHA, "Inner archive differs")
    verification_raw = (directory / "verification.json").read_bytes()
    require(len(verification_raw) == manifest["verification"]["bytes"]
            and digest(verification_raw) == manifest["verification"]["sha256"], "Verification receipt differs")
    verification = json.loads(verification_raw)
    require(verification["status"] == "passed" and verification["archive_sha256"] == ARCHIVE_SHA
            and verification["archive_bytes"] == len(archive_raw)
            and verification["verification_model_forwards"] == verification["verification_optimizer_updates"] == 0,
            "Verification receipt is inconsistent")
    with checked_zip(archive_raw, "inner archive") as archive:
        payload = {name: archive.read(name) for name in archive.namelist()}
    inventory = json.loads(payload["inventory.json"])
    require(set(payload) == set(inventory) | {"inventory.json"} and len(inventory) == verification["inventory_files"] == 260,
            "Complete inventory differs")
    for name, row in inventory.items():
        require(len(payload[name]) == row["bytes"] and digest(payload[name]) == row["sha256"], "Inventory mismatch: " + name)
    return payload, verification, {"return_commit": RETURN_COMMIT, "return_path": RETURN_PATH,
        "committed_files": committed, "archive_sha256": ARCHIVE_SHA, "archive_bytes": len(archive_raw),
        "archive_members": len(payload), "verified_inventory_files": len(inventory), "all_member_crcs_passed": True,
        "duplicate_or_unsafe_members": 0, "git_object_bytes_match": True}


def source_audit(payload, verification, plan, runtime, summary):
    source = json.loads(payload["source.json"])
    require(source["commit"] == SOURCE_COMMIT and source["driver_sha256"] == DRIVER_SHA, "Executable source pin differs")
    require(source == verification["source"] == plan["source"] == summary["source"], "Source receipt mismatch")
    files = source["files_sha256"]
    require(len(files) == 100, "Runtime closure length differs")
    for path, expected in files.items():
        raw = payload["source/" + path]
        require(digest(raw) == expected and raw == git_bytes(SOURCE_COMMIT, path), "Embedded source differs: " + path)
    # Recompute the import closure from syntax; do not import the producer.
    available = {p.removeprefix("scripts/") for p in files}
    pending = {"analyze_training_batch_r92.py", "build_training_batch_r92_notebook.py"}
    visited = set()
    source_tree = set(subprocess.check_output(["git", "ls-tree", "-r", "--name-only", SOURCE_COMMIT, "scripts"], cwd=ROOT, text=True).splitlines())
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        require(name in available, "Missing closure dependency: " + name)
        visited.add(name)
        for node in ast.walk(ast.parse(payload["source/scripts/" + name])):
            modules = [n.name for n in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for module in modules:
                dependency = module.split(".")[0] + ".py"
                if "scripts/" + dependency in source_tree:
                    pending.add(dependency)
    require(visited == available, "Source closure has missing or extra files")
    protocol_raw = (ROOT / "docs/thesis/evidence/training-batch-r92/protocol.json").read_bytes()
    require(digest(protocol_raw) == PROTOCOL_SHA, "Prepared protocol changed")
    protocol = json.loads(protocol_raw)
    require(protocol == plan["protocol"] == summary["protocol"], "Prepared protocol differs from return")
    require(plan["models_sha256"] == protocol["snapshots"] and plan["recipe_settings"] == protocol["recipe_settings"], "Model or recipe pins differ")
    require(runtime == summary["runtime"], "Runtime receipt differs")
    producer = payload["source/scripts/analyze_training_batch_r92.py"]
    expected_native = literal_constant(payload["source/scripts/audit_score_assignment_r65.py"], "NATIVE_FILES")
    require(runtime["native_files_sha256"] == expected_native
            and runtime["extra_native_files_sha256"] == literal_constant(producer, "EXTRA_NATIVE"), "Native file hash declarations differ")
    for name, version in literal_constant(producer, "PINNED_PACKAGES").items():
        require(runtime["packages"][name] == version, "Pinned package differs: " + name)
    augmentation = runtime["augmentation_runtime"]
    require({k: v["git_blob_sha1"] for k, v in augmentation["native_files"].items()} ==
            literal_constant(payload["source/scripts/audit_training_augmentation_r63.py"], "NATIVE_BLOBS"), "Augmentation native pins differ")
    require(all(runtime["packages"][k] == augmentation["packages"][k] for k in runtime["packages"]), "Augmentation packages differ")
    require(runtime["prospective_clip_epsilon"] == 1e-6 and SHA_PATTERN.fullmatch(runtime["global_clip_helper_sha256"]), "Clip helper receipt differs")
    return source, {"source_commit": SOURCE_COMMIT, "driver_sha256": DRIVER_SHA,
        "embedded_python_files_checked_against_git": 100, "import_closure_reconstructed": True,
        "protocol_sha256": PROTOCOL_SHA, "protocol_content_matches": True,
        "checkpoint_hash_declarations": plan["models_sha256"], "native_source_pin_receipts_match_prepared_code": True,
        "runtime_device_receipt": runtime["device"], "runtime_gpu_receipt": runtime["gpu"],
        "runtime_packages_receipt": runtime["packages"],
        "scope": "Embedded project code and Git objects verified; installed native modules and checkpoint bytes are not in this return."}


def load_arrays(payload, name):
    with np.load(io.BytesIO(payload[name]), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def selection_kind(counts, corners):
    if len(counts) != 4 or corners <= 0:
        return None
    empty = sum(n == 0 for n in counts)
    return "mixed" if 0 < empty < 4 else "nonempty" if empty == 0 else None


def batch_audit(payload, plan, selection):
    label_counts = {}
    visible = invisible = empty = fronts = 0
    for row in plan["entries"]:
        raw = payload["dataset/" + row["label"]]
        require(digest(raw) == row["label_sha256"] and row["id"] not in label_counts, "Label identity differs")
        values = np.array([list(map(float, line.split())) for line in raw.decode().splitlines() if line.strip()]).reshape(-1, 11)
        require(np.isfinite(values).all() and np.all(values[:, 0] == 0), "Nonfinite or multiclass source labels")
        require(np.all((values[:, 1:7] >= 0) & (values[:, 1:7] <= 1))
                and np.all((values[:, 8:10] >= 0) & (values[:, 8:10] <= 1)), "Source label coordinate outside unit range")
        visibility = values[:, [7, 10]]
        require(np.isin(visibility, [0, 1, 2]).all(), "Source visibility code differs")
        label_counts[row["id"]] = len(values)
        fronts += len(values); empty += not len(values)
        visible += int((visibility > 0).sum()); invisible += int((visibility == 0).sum())
    counts = [len(label_counts), fronts, visible, invisible, empty]
    require(counts == plan["counts"] == selection["membership"]["counts"] == [142, 3999, 7259, 739, 13], "Training label census differs")
    require(digest(encode(plan["entries"])) == selection["membership"]["entries_sha256"], "Loader membership entry binding differs")
    require(selection["status"] == "prepared" and selection["seed"] == 46
            and selection["selection_uses_predictions"] is False
            and selection["model_forwards"] == selection["optimizer_updates"] == 0, "Selection receipt differs")
    first = {}
    for index, row in enumerate(selection["traversed"]):
        require(row["loader_batch_index"] == index, "Loader traversal is not consecutive")
        require([label_counts[k] for k in row["image_ids"]] == row["source_front_counts"], "Source front count differs")
        kind = selection_kind(row["augmented_front_counts"], row["one_corner_targets"])
        require(kind == row["kind"], "Recorded selection predicate differs")
        if kind is not None:
            first.setdefault(kind, row)
    require(set(first) == set(selection["selected"]) == set(KINDS) and len(selection["traversed"]) == 2, "Selected batch kinds or stop point differ")
    arrays = {}; reports = {}
    for kind in KINDS:
        row = selection["selected"][kind]
        require(all(row[k] == v for k, v in first[kind].items()), "Selection did not choose first qualifying recorded batch")
        raw = payload["batches/" + kind + ".npz"]
        require(digest(raw) == row["file_sha256"], "Selected NPZ differs")
        batch = load_arrays(payload, "batches/" + kind + ".npz")
        require(set(batch) == set(row["arrays"]) == {"batch_idx", "bboxes", "cls", "img", "keypoints"}, "Batch tensor keys differ")
        for name, array in batch.items():
            require({"shape": list(array.shape), "dtype": str(array.dtype), "sha256": array_digest(array)} == row["arrays"][name], "Consumed tensor differs: " + kind + "/" + name)
            require(np.isfinite(array).all(), "Nonfinite consumed tensor")
        require(batch["img"].shape == (4, 3, 736, 1280) and batch["img"].dtype == np.float32
                and batch["img"].min() >= 0 and batch["img"].max() <= 1, "Consumed image shape or range differs")
        index = batch["batch_idx"]
        require(np.array_equal(index, index.astype(int)) and np.isin(index, [0, 1, 2, 3]).all(), "Invalid batch target index")
        recomputed_counts = np.bincount(index.astype(int), minlength=4).tolist()
        one_corner = int(((batch["keypoints"][..., 2] > 0).sum(1) == 1).sum())
        require(recomputed_counts == row["augmented_front_counts"] and one_corner == row["one_corner_targets"], "Augmented target counts differ")
        require(np.all(batch["cls"] == 0) and len(batch["bboxes"]) == len(index) == len(batch["keypoints"]), "Consumed target shapes differ")
        rng = gzip.decompress(payload["batches/" + kind + "-rng.json.gz"])
        require(digest(rng) == row["rng_before_sha256"] and set(json.loads(rng)) == {"python", "numpy", "torch", "cuda"}, "Recorded pre-batch RNG differs")
        arrays[kind] = batch
        reports[kind] = {k: row[k] for k in ("loader_batch_index", "image_ids", "source_front_counts", "augmented_front_counts", "one_corner_targets", "file_sha256", "rng_before_sha256")}
        reports[kind]["input_tensor"] = row["arrays"]["img"]
    require(set(json.loads(gzip.decompress(payload["forward-rng.json.gz"]))) == {"python", "numpy", "torch", "cuda"}, "Forward RNG record incomplete")
    return arrays, {"label_census": counts, "all_142_label_byte_hashes_checked": True,
        "recorded_selection_first_qualifying_batches": True, "selected": reports,
        "scope": "Exact consumed arrays, label bytes and recorded selection predicates checked. No rerun of the native data loader; source image bytes are not returned."}


def coefficient_vectors(weights):
    m, o = weights["one2many"], weights["one2one"]
    base = np.array([m, 0, m, m, o, 0, o, o])
    both = base.copy(); both[[1, 5]] = [m, o]
    one = base.copy(); one[5] = o
    return dict(zip(OBJECTIVES, (base, both, one)))


def pair_metrics(gram, left, right):
    a, b, dot = float(np.einsum("i,ij,j", left, gram, left)), float(np.einsum("i,ij,j", right, gram, right)), float(np.einsum("i,ij,j", left, gram, right))
    tolerance = 1e-10 * max(float(np.abs(gram).max()), 1)
    require(min(a, b) >= -tolerance, "Negative squared norm beyond rounding")
    na, nb = math.sqrt(max(a, 0)), math.sqrt(max(b, 0))
    return {"left_norm": na, "right_norm": nb, "dot": dot, "cosine": dot / (na * nb) if na and nb else None}


def gram_audit(raw, record, epsilon):
    grams, connected = raw["parameter_gram"], raw["parameter_connected"]
    groups, names = record["parameter_groups"], record["parameter_names"]
    require(grams.shape == (498, 8, 8) and grams.dtype == np.float64
            and connected.shape == (498, 8) and connected.dtype == bool, "Gram shape or dtype differs")
    require(np.isfinite(grams).all() and np.array_equal(grams, grams.swapaxes(1, 2)), "Gram is nonfinite or asymmetric")
    require(len(names) == len(set(names)) == len(groups) == 498, "Parameter inventory differs")
    prefix = "model.23."
    expected_groups = ["shared_features" if not n.startswith(prefix) else "one2one_head" if n[len(prefix):].startswith("one2one_")
                       else "pose_flow" if n[len(prefix):].startswith("flow_model.") else "one2many_head" for n in names]
    require(expected_groups == groups and Counter(groups) == {"shared_features": 234, "one2many_head": 96, "one2one_head": 96, "pose_flow": 72}, "Parameter grouping differs")
    eigenvalues = np.linalg.eigvalsh(grams)
    scales = np.maximum(np.abs(grams).max(axis=(1, 2)), 1)
    require(np.all(eigenvalues[:, 0] >= -1e-10 * scales), "Gram has materially negative eigenvalue")
    require(np.count_nonzero(grams[~connected]) == 0, "Disconnected component has nonzero Gram row")
    coeff = coefficient_vectors(record["branch_weights"])
    zero = np.diagonal(grams, axis1=1, axis2=2) == 0
    summaries, extra = {}, {}
    for group in ("all", *sorted(set(groups))):
        mask = np.ones(len(groups), dtype=bool) if group == "all" else np.array(groups) == group
        g = grams[mask].sum(axis=0)
        objectives = {name: pair_metrics(g, coeff["qfl"], c) for name, c in coeff.items()}
        if group == "all":
            for row in objectives.values():
                row["prospective_global_clip_factor"] = min(1., 10. / (row["right_norm"] + epsilon))
        cls, box, pose = np.zeros((3, 8))
        weights = [record["branch_weights"][h] for h in HEADS]
        cls[[0, 4]] = weights; box[[2, 6]] = weights; pose[[3, 7]] = weights
        summaries[group] = {"parameters": int(mask.sum()), "objectives": objectives,
            "classification_vs_box": pair_metrics(g, cls, box), "classification_vs_pose": pair_metrics(g, cls, pose),
            "component_norms": dict(zip(COMPONENTS, np.sqrt(np.maximum(np.diag(g), 0)).tolist())),
            "connected_parameter_counts": dict(zip(COMPONENTS, connected[mask].sum(0).tolist())),
            "connected_zero_gradient_parameter_counts": dict(zip(COMPONENTS, (connected[mask] & zero[mask]).sum(0).tolist())),
            "disconnected_parameter_counts": dict(zip(COMPONENTS, (~connected[mask]).sum(0).tolist()))}
        group_extra = {}
        for name, c in coeff.items():
            delta = c - coeff["qfl"]
            m = pair_metrics(g, coeff["qfl"], delta)
            group_extra[name] = {"delta_norm": m["right_norm"], "delta_to_qfl_norm_ratio": m["right_norm"] / m["left_norm"] if m["left_norm"] else None,
                                 "delta_cosine_with_qfl": m["cosine"]}
        extra[group] = group_extra
    equal_tree(summaries, record["gradient_summary"], "independent Gram summary")
    shared = np.array(groups) == "shared_features"
    require(not connected[shared, 4:6].any() and np.count_nonzero(grams[shared, 4:6, :]) == 0, "O2o classification has shared route")
    g = grams.sum(0)
    one_class = np.zeros(8); one_class[4] = 1
    one_mix = one_class.copy(); one_mix[5] = 1
    one_delta = one_mix - one_class
    class_comparison = pair_metrics(g, one_class, one_mix)
    class_comparison["mixture_to_qfl_norm_ratio"] = class_comparison["right_norm"] / class_comparison["left_norm"]
    class_comparison["delta_to_qfl_norm_ratio"] = pair_metrics(g, one_class, one_delta)["right_norm"] / class_comparison["left_norm"]
    class_comparison["delta_cosine_with_qfl"] = pair_metrics(g, one_class, one_delta)["cosine"]
    one_vs_both = pair_metrics(g, coeff["one2one_background_half"], coeff["both_heads_background_half"])
    one_vs_both["difference_norm"] = pair_metrics(g, coeff["one2one_background_half"], coeff["both_heads_background_half"] - coeff["one2one_background_half"])["right_norm"]
    q_factor = summaries["all"]["objectives"]["qfl"]["prospective_global_clip_factor"]
    clip_ratios = {n: summaries["all"]["objectives"][n]["prospective_global_clip_factor"] / q_factor for n in OBJECTIVES}
    return {"summary": summaries, "objective_deltas": extra, "one2one_classification_unweighted": class_comparison,
        "one2one_vs_both_heads": one_vs_both, "prospective_single_graph_clip_factor_ratio_to_qfl": clip_ratios,
        "minimum_per_parameter_gram_eigenvalue": float(eigenvalues.min()),
        "gram_symmetric_finite_and_positive_semidefinite_within_rounding": True,
        "disconnected_gram_rows_zero": True, "one2one_classification_shared_route_absent_in_saved_connectivity": True}


def logit_audit(raw, record, batch):
    result = {}
    empty = np.bincount(batch["batch_idx"].astype(int), minlength=4) == 0
    target_counts = np.bincount(batch["batch_idx"].astype(int), minlength=4)
    scalar_components = []
    for head in HEADS:
        z, q = (raw[head + "/" + k].astype(np.float64) for k in ("logits", "q"))
        fg, owner = raw[head + "/foreground"], raw[head + "/owner"]
        gq_raw, gm_raw = raw[head + "/gradient_qfl"], raw[head + "/gradient_mixture"]
        require(z.shape == q.shape == gq_raw.shape == gm_raw.shape == (4, 19320, 1)
                and fg.shape == owner.shape == (4, 19320) and fg.dtype == bool and owner.dtype == np.int64, "Raw head array shape differs")
        require(all(np.isfinite(a).all() for a in (z, q, gq_raw, gm_raw)) and np.all((q >= 0) & (q <= 1))
                and np.all(q[~fg] == 0), "Nonfinite logits/gradients or invalid target quality")
        observed = record["direct_logit_budgets"][head]
        require(observed["branch"] == head and observed["class_gain"] == .5 and observed["batch_size_multiplier"] == 4, "Native class scaling receipt differs")
        require(observed["normalizer"] == max(observed["raw_target_sum"], 1), "Normalizer was not clamped once")
        close(q.sum(), observed["raw_target_sum"], "Target sum differs", rtol=2e-7, atol=1e-6)
        scale = .5 * 4 / observed["normalizer"]
        p = np.exp(-np.logaddexp(0., -z))
        bce = np.logaddexp(0., z) - q * z
        residual = p - q
        qloss = residual ** 2 * bce * scale
        gq = (residual ** 3 + 2 * residual * p * (1 - p) * bce) * scale
        gm = np.where(fg[..., None], gq, .5 * (gq + residual * scale))
        errors = {"qfl": float(np.abs(gq - gq_raw).max()), "mixture": float(np.abs(gm - gm_raw).max())}
        close(gq, gq_raw, "QFL direct derivative differs", rtol=2e-5, atol=1e-7)
        close(gm, gm_raw, "Mixture direct derivative differs", rtol=2e-5, atol=1e-7)
        require(np.array_equal(gq_raw[fg], gm_raw[fg]) and observed["foreground_direct_terms_unchanged"], "Foreground direct derivative changed")
        masks = {"all": np.ones_like(fg), "foreground": fg, "foreground_zero_q": fg & (q[..., 0] == 0), "background": ~fg,
                 "background_empty_image": (~fg) & empty[:, None], "background_nonempty_image": (~fg) & (~empty[:, None])}
        for lo, hi in zip(BINS, BINS[1:]):
            masks[f"background_score_{lo:g}_{hi:g}"] = (~fg) & (p[..., 0] >= lo) & ((p[..., 0] < hi) if hi < 1 else (p[..., 0] <= hi))
        require(set(masks) == set(observed["groups"]), "Direct budget groups differ")
        groups = {}
        for name, mask in masks.items():
            row = {"anchors": int(mask.sum()), "qfl_loss": float(qloss[mask].sum()),
                   "qfl_signed_logit_sum": float(gq[mask].sum()), "mixture_signed_logit_sum": float(gm[mask].sum()),
                   "qfl_downward_logit_sum": float(np.maximum(gq[mask], 0).sum()),
                   "mixture_downward_logit_sum": float(np.maximum(gm[mask], 0).sum())}
            require(row["anchors"] == observed["groups"][name]["anchors"], "Direct budget anchor count differs: " + name)
            for key in row:
                close(row[key], observed["groups"][name][key], "Direct budget differs: " + name + "/" + key)
            groups[name] = row
        vector = record["branch_losses"][head]["native_qfl_loss_vector"]
        delta = float((.5 * (bce * scale - qloss))[~fg].sum())
        close(float(qloss.sum()), vector[3], "Native classification loss differs")
        # FP32 BCE computed as (1-q)z - log_sigmoid(z) loses tiny negative-logit
        # background terms to cancellation. Keep the stable FP64 mathematical
        # value separate, and reproduce that finite-precision expression too.
        z32, q32 = raw[head + "/logits"], raw[head + "/q"]
        p32 = np.exp(-np.logaddexp(np.float32(0), -z32))
        log_sigmoid32 = np.minimum(z32, np.float32(0)) - np.log1p(np.exp(-np.abs(z32)))
        bce32 = (np.float32(1) - q32) * z32 - log_sigmoid32
        qloss32 = (p32 - q32) ** 2 * bce32
        scale32 = np.float32(2) / np.float32(observed["normalizer"])
        delta32 = float((np.float32(.5) * (bce32 - qloss32)[~fg].sum()) * scale32)
        qscalar32 = float(qloss32.sum() * scale32)
        delta_recorded = record["branch_losses"][head]["background_delta"]
        close(delta32, delta_recorded, "FP32 background loss delta replay differs")
        close(qscalar32, vector[3], "FP32 QFL loss replay differs")
        assigner = record["branch_losses"][head]["assigner"]
        require(assigner == {"alpha": .5, "beta": 6., "topk": 10 if head == "one2many" else 7, "topk2": 10 if head == "one2many" else 1}, "Native assigner receipt differs")
        per_image = []
        for i, count in enumerate(target_counts):
            assigned = owner[i][fg[i]]
            require(np.all((assigned >= 0) & (assigned < count)), "Foreground owner outside image target bounds")
            positives = np.bincount(assigned, minlength=count)
            per_image.append({"targets": int(count), "foreground_anchors": int(fg[i].sum()),
                              "targets_with_no_assigned_anchor": int((positives == 0).sum()),
                              "assigned_anchors_per_target_histogram": {str(k): v for k, v in sorted(Counter(positives.tolist()).items())}})
        scalar_components.extend((qscalar32, delta32, vector[0] + vector[4], vector[1] + vector[2] + vector[5]))
        bg = groups["background"]; bgempty = groups["background_empty_image"]
        below = sum(groups[k]["mixture_downward_logit_sum"] for k in groups if k in
                    ("background_score_0_0.001", "background_score_0.001_0.01", "background_score_0.01_0.1"))
        result[head] = {"maximum_absolute_direct_derivative_error": errors,
            "background_loss_delta": {"stable_float64_mathematical_value": delta,
                "recorded_native_float32_value": delta_recorded, "numpy_float32_expression_value": delta32,
                "float64_minus_recorded": delta - delta_recorded,
                "float32_expression_minus_recorded": delta32 - delta_recorded},
            "foreground_derivatives_bitwise_unchanged": True, "foreground_zero_quality_anchors": int((fg & (q[..., 0] == 0)).sum()),
            "independent_target_sum_float64": float(q.sum()), "recorded_native_normalizer": observed["normalizer"],
            "direct_logit_budgets": groups, "owner_census": per_image,
            "background_downward_derivative_multiplier": bg["mixture_downward_logit_sum"] / bg["qfl_downward_logit_sum"],
            "empty_image_share_of_background_mixture_downward_sum": bgempty["mixture_downward_logit_sum"] / bg["mixture_downward_logit_sum"],
            "score_below_0_1_share_of_background_mixture_downward_sum": below / bg["mixture_downward_logit_sum"]}
    scalar_components = np.array(scalar_components)
    coeff = coefficient_vectors(record["branch_weights"])
    for name, c in coeff.items():
        close(float(c @ scalar_components), record["scalar_objectives"][name], "Scalar objective differs: " + name)
    weighted = sum(np.array(record["branch_losses"][h]["native_qfl_loss_vector"]) * record["branch_weights"][h] for h in HEADS)
    close(weighted, record["native_weighted_loss_vector"], "Native weighted loss vector differs")
    close(weighted.sum(), record["scalar_objectives"]["qfl"], "Native scalar decomposition differs")
    return result


def finite_difference_fixture():
    """Check the derivative identity, including the unobserved foreground q=0 edge."""
    z = np.array([-8., -2., -.5, 0., 1., 3., 8.])
    q = np.array([0., .6, 0., .5, .9, 0., 1.])
    fg = np.array([True, True, False, True, True, False, True])
    def loss(values):
        p = np.exp(-np.logaddexp(0., -values))
        b = np.logaddexp(0., values) - q * values
        f = (p - q) ** 2 * b
        return f, np.where(fg, f, .5 * (f + b))
    p = np.exp(-np.logaddexp(0., -z)); b = np.logaddexp(0., z) - q * z
    exact = (p - q) ** 3 + 2 * (p - q) * p * (1 - p) * b
    mix = np.where(fg, exact, .5 * (exact + p - q))
    errors = [float(np.abs((hi - lo) / 2e-5 - e).max()) for hi, lo, e in zip(loss(z + 1e-5), loss(z - 1e-5), (exact, mix))]
    require(max(errors) < 2e-9 and np.array_equal(exact[fg], mix[fg]), "Independent derivative fixture failed")
    return {"maximum_absolute_finite_difference_error": max(errors), "foreground_q_zero_fixture_preserved": True,
            "fixture_is_an_observed_checkpoint_case": False}


def audit(directory):
    payload, receipt, packaging = package_audit(directory)
    plan, runtime, selection, summary = [json.loads(payload[n + ".json"]) for n in ("plan", "runtime", "selection", "summary")]
    require(summary["status"] == "completed" and summary["training_result"] is False and summary["automatic_promotion"] is False
            and tuple(summary[k] for k in ("model_forwards", "parameter_gradient_calls", "logit_gradient_calls", "optimizer_updates")) == (4, 32, 16, 0), "Completion counts or status differ")
    source, provenance = source_audit(payload, receipt, plan, runtime, summary)
    batches, batch_report = batch_audit(payload, plan, selection)
    graphs = {}; states = {}; max_error = 0.
    for snapshot in SNAPSHOTS:
        for kind in KINDS:
            key = snapshot + "-" + kind
            folder = "observations/" + key + "/"
            record = json.loads(payload[folder + "record.json"])
            require(record["snapshot"] == snapshot and record["batch_kind"] == kind and record["source"] == source,
                    "Graph provenance differs")
            require(record["image_ids"] == selection["selected"][kind]["image_ids"]
                    and record["input_sha256"] == selection["selected"][kind]["arrays"]["img"]["sha256"], "Graph consumed input receipt differs")
            require(record["components"] == COMPONENTS and tuple(record[k] for k in
                    ("model_forwards", "parameter_gradient_calls", "logit_gradient_calls", "optimizer_updates")) == (1, 8, 4, 0), "Graph execution receipt differs")
            close([record["branch_weights"][h] for h in HEADS], [.8, .2] if snapshot == "initializer" else [.1, .9], "Branch schedule context differs", rtol=0, atol=1e-15)
            require(record["complete_state_restored"] and record["state_sha256_before"] == record["state_sha256_after"]
                    and SHA_PATTERN.fullmatch(record["state_sha256_before"]), "State restoration receipt differs")
            require(all(record[k] for k in ("weighted_scalar_component_identity", "one2one_shared_classification_disconnected", "one2one_classification_shared_gradient_zero")), "Graph invariant receipt differs")
            states.setdefault(snapshot, record["state_sha256_before"])
            require(states[snapshot] == record["state_sha256_before"], "Same snapshot reports different restored state")
            require(len(set(record["temporary_changed_buffers"])) == len(record["temporary_changed_buffers"]) == 378
                    and all(n.endswith(("running_mean", "running_var", "num_batches_tracked")) for n in record["temporary_changed_buffers"]), "Temporary BN buffer receipt differs")
            require(digest(payload[folder + "raw.npz"]) == record["raw_sha256"], "Raw NPZ binding differs")
            raw = load_arrays(payload, folder + "raw.npz")
            expected_keys = {h + "/" + k for h in HEADS for k in ("logits", "q", "foreground", "owner", "gradient_qfl", "gradient_mixture")} | {"parameter_gram", "parameter_connected"}
            require(set(raw) == expected_keys, "Unexpected raw NPZ keys")
            gram = gram_audit(raw, record, runtime["prospective_clip_epsilon"])
            logits = logit_audit(raw, record, batches[kind])
            max_error = max(max_error, *(e for h in logits.values() for e in h["maximum_absolute_direct_derivative_error"].values()))
            matching = [r for r in summary["graphs"] if r["snapshot"] == snapshot and r["batch_kind"] == kind]
            require(len(matching) == 1 and all(record[k] == v for k, v in matching[0].items()), "Completion graph summary differs")
            graphs[key] = {"branch_weights": record["branch_weights"], "parameter_gram": gram, "direct_logits": logits,
                "scalar_objectives": record["scalar_objectives"], "complete_state_restoration_receipt_consistent": True,
                "state_hash_before_and_after": record["state_sha256_before"], "temporary_bn_buffers_changed_receipt": 378}
    require(len(summary["graphs"]) == 4, "Completion graph count differs")
    return {"schema": "training-batch-r93-independent-return-audit-v1", "status": "passed",
        "audit_script_sha256": digest(Path(__file__).read_bytes()), "audit_dependencies": {"numpy": np.__version__},
        "model_forwards_during_this_audit": 0, "parameter_backward_calls_during_this_audit": 0, "optimizer_updates_during_this_audit": 0,
        "packaging": packaging, "provenance": provenance, "batches": batch_report, "graphs": graphs,
        "maximum_absolute_direct_derivative_error": max_error, "independent_finite_difference_fixture": finite_difference_fixture(),
        "returned_execution_receipts": {"model_forwards": 4, "parameter_gradient_calls": 32, "logit_gradient_calls": 16, "optimizer_updates": 0},
        "claims_not_supported": ["Independent rerun of native state restoration, parameter backward or assignments",
            "A trained recognition improvement or reduction of missed/duplicate/other-extra detections",
            "Historical training-batch gradients or optimizer updates",
            "Foreground safety after a parameter update",
            "Actual optimizer-update scaling inferred from a single-graph clipping calculation"],
        "next_training_choice": "If training this intervention, use a paired QFL control versus one2one-only background mixture first; both-head modification is not justified as the first ablation by these four graphs.",
        "automatic_promotion": False, "training_result": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--return-dir", type=Path, required=True, help="Directory with the five committed PR166 files, or their parent containing committed/")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/thesis/evidence/training-batch-r93")
    args = parser.parse_args()
    result = audit(args.return_dir.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    audit_bytes = encode(result)
    (args.output / "audit.json").write_bytes(audit_bytes)
    repository_files = {}
    for name in ("scripts/audit_training_batch_return_r93.py", "docs/thesis/evidence/training-batch-r93/README.md"):
        content = (ROOT / name).read_bytes()
        repository_files[name] = {"bytes": len(content), "sha256": digest(content)}
    manifest = {"schema": "training-batch-r93-artifacts-v1", "status": "passed",
                "repository_files": repository_files,
                "files": {"audit.json": {"bytes": len(audit_bytes), "sha256": digest(audit_bytes)}}}
    (args.output / "artifact-manifest.json").write_bytes(encode(manifest))
    print(json.dumps({"status": result["status"], "graphs": len(result["graphs"]),
                      "maximum_absolute_direct_derivative_error": result["maximum_absolute_direct_derivative_error"],
                      "output": str(args.output / "audit.json")}, sort_keys=True))


if __name__ == "__main__":
    main()
