#!/usr/bin/env python3
"""Four frozen R95 TRAIN-mode graphs on the two exact saved R93 batches.

This measures current single-batch ordinary gradients, not a historical training
step, AdamW update, or recognition improvement. No optimization or EMA occurs.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import importlib
import importlib.metadata as md
import inspect
import io
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from zipfile import ZipFile

import numpy as np

sys.dont_write_bytecode = True
R93_COMMIT = "490c29a9d42ca915126baa658d0a6ad9d31ce625"
R93_MANIFEST_SHA = "60c690fbbf28755d8a56688a3b3ca7308a3eb9dbacbd2e0ec5421155aad45518"
R93_ARCHIVE_SHA = "66a6d9221b2bfcf96e0f46c4a8ee1267c175c2b00847c703e57bd60c57e13e5a"
R95_COMMIT = "df1b8f5578b1ea421815753ce8c5099a19feb0a3"
R95_MANIFEST_SHA = "a27db1960a1bb155d2548a9d64d857ed38730663ae1bc9fe2464dfe6460174ac"
R95_SOURCE = "537426e081c0f793507c1fcfc5dbc7c1a42bfe88"
COMPONENTS = ("unchanged", "one2one_foreground_beta2", "one2one_background_beta2", "one2one_background_beta1")
COEFFICIENTS = {"beta2": np.array([1., 1., 1., 0.]), "beta1": np.array([1., 1., 0., 1.])}
KINDS = ("mixed", "nonempty")
ROLES = ("reference", "candidate")
PRESELECTED = {"mixed": [0, 45, 13], "nonempty": [6, 42, 7]}


def require(value, message):
    if not value:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    data = encoded(value)
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def save_npz(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def array_sha(array):
    a = np.ascontiguousarray(array)
    return digest(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())


def verify_inputs(args):
    """Check all R93 members, source closures, exact batches and R95 model bytes."""
    prefix = "baomai-training-batch-r92"
    require(sha(args.r93_return / (prefix + "-return-manifest.json")) == R93_MANIFEST_SHA, "R93 manifest differs")
    manifest = read(args.r93_return / (prefix + "-return-manifest.json"))
    chunks = []
    for i, row in enumerate(manifest["parts"], 1):
        require(row["index"] == i, "R93 part order differs")
        data = (args.r93_return / row["file"]).read_bytes()
        require(len(data) == row["bytes"] and digest(data) == row["sha256"], "R93 wrapper differs")
        with ZipFile(io.BytesIO(data)) as z:
            require(z.namelist() == [row["member"]] and z.testzip() is None, "R93 wrapper inventory differs")
            value = z.read(row["member"])
        require(len(value) == row["member_bytes"] and digest(value) == row["member_sha256"], "R93 member differs")
        chunks.append(value)
    archive = b"".join(chunks)
    require(len(archive) == manifest["archive"]["bytes"] == 23519956
            and digest(archive) == manifest["archive"]["sha256"] == R93_ARCHIVE_SHA, "R93 complete archive differs")
    with ZipFile(io.BytesIO(archive)) as z:
        names = z.namelist(); inventory = json.loads(z.read("inventory.json"))
        require(len(names) == len(set(names)) and len(inventory) == 260 and set(names) == set(inventory) | {"inventory.json"}, "R93 inventory differs")
        for name, spec in inventory.items():
            require(not Path(name).is_absolute() and ".." not in Path(name).parts, "Unsafe member path")
            data = z.read(name)
            require(spec == {"bytes": len(data), "sha256": digest(data)}, "R93 inventory hash differs")
            require((args.r93_evidence / name).read_bytes() == data, "Extracted R93 evidence differs")
    r93_source, selection, r93_plan = [read(args.r93_evidence / n) for n in ("source.json", "selection.json", "plan.json")]
    require(r93_source["commit"] == "346e989b2be7971fc8e46c3bfb33bfdf8bd436f6"
            and r93_source["driver_sha256"] == "623d0b0bdfed14848d9aace1cae75ac7a552a6d52bd32a26d46f7396ae61bd1f", "R92 producer differs")
    require(sha(args.r95_work / "returned/return-manifest.json") == R95_MANIFEST_SHA, "R95 manifest differs")
    r95_manifest = read(args.r95_work / "returned/return-manifest.json")
    require(sha(args.r95_work / "evidence.zip") == r95_manifest["evidence"]["sha256"], "R95 evidence archive differs")
    with ZipFile(args.r95_work / "evidence.zip") as z:
        require(z.read("staging.json") == (args.r95_work / "evidence/staging.json").read_bytes(), "R95 extracted staging differs")
    r95_plan = read(args.r95_work / "evidence/staging.json")
    require(r95_plan["source"] == R95_SOURCE, "R95 source differs")
    closure = dict(r95_plan["source_files_sha256"])
    require(len(closure) == 111 and len(r93_source["files_sha256"]) == 100, "Source closure size differs")
    for name, expected in r93_source["files_sha256"].items():
        require(digest((args.r93_evidence / "source" / name).read_bytes()) == expected, "R92 embedded source differs")
        require(name not in closure or closure[name] == expected, "R92/R95 shared source differs")
        closure[name] = expected
    require(len(closure) == 114, "Union of frozen source files differs")
    for name, expected in closure.items():
        require(sha(args.source_root / name) == expected, "Executable frozen source differs: " + name)
    require(r93_plan["protocol"]["recipe"] == r95_plan["recipe"], "Recipe identity differs")
    lineage = lambda rows: {r["id"]: (r["image_sha256"], r["label_sha256"]) for r in rows}
    require(lineage(r93_plan["entries"]) == lineage([r for r in r95_plan["roles"]["reference"] if r["split"] == "train"]),
            "R93 saved-batch cohort differs from R95 training supervision")
    models = {}
    for role in ROLES:
        spec = r95_manifest["models"][role]
        path = args.r95_work / "models" / (role + "-last.pt")
        require(path.stat().st_size == spec["model_bytes"] and sha(path) == spec["model_sha256"], "R95 checkpoint differs")
        models[role] = {"bytes": path.stat().st_size, "sha256": spec["model_sha256"]}
    batches, targets = {}, {}
    require(selection["status"] == "prepared" and set(selection["selected"]) == set(KINDS), "Two saved batches required")
    for kind in KINDS:
        row = selection["selected"][kind]
        path = args.r93_evidence / "batches" / (kind + ".npz")
        require(sha(path) == row["file_sha256"], "Batch file differs")
        with np.load(path, allow_pickle=False) as raw:
            arrays = {k: raw[k] for k in raw.files}
        require(set(arrays) == set(row["arrays"]) == {"img", "batch_idx", "cls", "bboxes", "keypoints"}, "Saved tensor keys differ")
        for name, array in arrays.items():
            require({"shape": list(array.shape), "dtype": str(array.dtype), "sha256": array_sha(array)} == row["arrays"][name], "Saved tensor differs")
        require(arrays["img"].shape == (4, 3, 736, 1280) and arrays["img"].dtype == np.float32, "Saved input shape differs")
        indices = arrays["batch_idx"].astype(int)
        require(np.bincount(indices, minlength=4).tolist() == row["augmented_front_counts"], "Augmented target census differs")
        partial = (arrays["keypoints"][..., 2] > 0).sum(-1) == 1
        queues = [np.flatnonzero(partial & (indices == i)).tolist() for i in range(4)]
        chosen = []
        while len(chosen) < 3 and any(queues):
            for queue in queues:
                if queue and len(chosen) < 3:
                    chosen.append(queue.pop(0))
        require(chosen == PRESELECTED[kind], "Prespecified target rows differ")
        targets[kind] = [{"saved_batch_global_target_row": i, "batch_image_index": int(indices[i]),
            "image_id": row["image_ids"][int(indices[i])],
            "retained_image_target_row": int((indices[:i] == indices[i]).sum()),
            "known_corner_count": 1, "saved_normalized_box_xywh": arrays["bboxes"][i].tolist(),
            "saved_keypoints": arrays["keypoints"][i].tolist()} for i in chosen]
        batches[kind] = arrays
    return batches, targets, selection, r93_plan, r95_plan, closure, models


def protocol(targets, selection, models):
    return {"schema": "foreground-background-r97-protocol-v1", "graph_count": 4, "preflight_model_forwards": 0,
        "snapshots": models, "roles": list(ROLES), "batches": {k: {field: selection["selected"][k][field] for field in
            ("image_ids", "augmented_front_counts", "one_corner_targets", "file_sha256")} for k in KINDS},
        "batch_shape": [4, 3, 736, 1280], "source_return_commits": {"batches": R93_COMMIT, "models": R95_COMMIT},
        "model_mode": "Unfused FP32 TRAIN on CPU; native BatchNorm is temporarily active.",
        "fixed_within_graph": "Native owners, actual foreground mask and detached q captured once; no re-assignment between objective comparisons.",
        "components": list(COMPONENTS), "branch_schedule": {"updates": 29, "one2many": .1, "one2one": .9},
        "loss_scaling": "Preserve native class gain, unweighted target-score sum clamped once, batch-size multiplier and branch weights.",
        "foreground_rule": "Actual native mask, including assigned foreground q=0; target-zero is not a background proxy.",
        "classifier_block": "All model.23.one2one_cv3.* parameters, shared across spatial predictions in their native classifier layers.",
        "gradients": "Actual four component gradients over every model parameter; FP64 per-parameter Gram matrices; retain classifier gradient vectors.",
        "preselected_targets": targets,
        "preselection_rule": "Round-robin batch images in ascending order, taking saved one-known-corner target rows in ascending order, stop at three before predictions.",
        "positive_anchor_rule": "For each preselected target, choose its actual native foreground anchor with q>0; highest q then lower anchor index. No replacement for an unavailable target and no selection by derivative sign.",
        "direction": "For a selected logit z, report grad(z) dot negative complete gradient, its per-component contributions, and optional single-batch global-clip rescaling. Unit learning rate is a directional convention, not a proposed update.",
        "feature_detachment": "Native one-to-one features are detached: its foreground/background classification has no direct backbone gradient.",
        "clip": "Calculate only prospective max-norm10 factors from measured complete single-batch gradients if installed helper confirms epsilon1e-6; never apply clipping.",
        "state": "Restore parameters, persistent/nonpersistent buffers, BatchNorm state, module modes, requires_grad flags and Python/NumPy/Torch RNG after all derivatives in each graph.",
        "optimizer_updates": 0, "EMA_updates": 0, "recognition_evaluation": False,
        "limits": "Current final-EMA checkpoint/batch derivatives, not historical accumulated gradients, AdamW moments/steps, the seven development losses' actual training paths, or a trained improvement."}


def pair(gram, a, b):
    aa, bb, ab = float(a @ gram @ a), float(b @ gram @ b), float(a @ gram @ b)
    require(min(aa, bb) >= -1e-9 * max(float(np.abs(gram).max()), 1), "Gram norm is negative")
    na, nb = math.sqrt(max(aa, 0)), math.sqrt(max(bb, 0))
    return {"left_norm": na, "right_norm": nb, "dot": ab, "cosine": ab / (na * nb) if na and nb else None}


def gram_report(gram, clip_epsilon):
    basis = np.eye(4); fg, bg2, bg1 = basis[1], basis[2], basis[3]
    output = {"component_norms": dict(zip(COMPONENTS, np.sqrt(np.maximum(np.diag(gram), 0)).tolist())),
        "foreground_vs_background_beta2": pair(gram, fg, bg2), "foreground_vs_background_beta1": pair(gram, fg, bg1),
        "background_beta2_vs_beta1": pair(gram, bg2, bg1), "complete_beta2_vs_beta1": pair(gram, COEFFICIENTS["beta2"], COEFFICIENTS["beta1"]),
        "foreground_vs_complete": {key: pair(gram, fg, value) for key, value in COEFFICIENTS.items()}}
    output["foreground_directional_derivative"] = {key: -row["dot"] for key, row in output["foreground_vs_complete"].items()}
    output["prospective_single_batch_clip_factor"] = {key: min(1., 10. / (row["right_norm"] + clip_epsilon)) if clip_epsilon is not None else None
        for key, row in output["foreground_vs_complete"].items()}
    return output


def graph(role, kind, model, base, forward_rng, batch_arrays, preselected, helper, loss_module, torch, clip_epsilon, counters):
    helper.restore_state(model, base, torch)
    model.train().requires_grad_(True)
    helper.rng_restore(torch, forward_rng)
    before = helper.complete_model_hash(model)
    batch = {k: torch.from_numpy(v.copy()) for k, v in batch_arrays.items()}
    names, parameters = zip(*model.named_parameters())
    prefix = "model." + str(len(model.model) - 1) + "."
    require(prefix == "model.23.", "Unexpected model parameter prefix")
    classifier_ids = [i for i, n in enumerate(names) if n.startswith(prefix + "one2one_cv3.")]
    backbone_ids = [i for i, n in enumerate(names) if not n.startswith(prefix)]
    require(len(classifier_ids) == 42 and backbone_ids, "Classifier/backbone block differs")
    classifier_parameters = [parameters[i] for i in classifier_ids]
    criterion, captures, handles = helper.capture_criterion(model)
    criterion.updates = 29; criterion.o2m = criterion.decay(29); criterion.o2o = max(criterion.total - criterion.o2m, 0)
    weights = {"one2many": criterion.o2m, "one2one": criterion.o2o}
    require(weights == {"one2many": .1, "one2one": .9}, "Final native branch schedule differs")
    started = time.perf_counter()
    try:
        predictions = model(batch["img"])
        require(isinstance(predictions, dict) and set(predictions) == {"one2many", "one2one"}, "Native dual training output differs")
        require(all(t.requires_grad for t in predictions["one2many"]["feats"])
                and all(not t.requires_grad for t in predictions["one2one"]["feats"]), "One-to-one features are not detached")
        vectors = {h: getattr(criterion, h).loss(predictions[h], batch)[0] for h in weights}
        require(all(v.shape == (6,) and torch.isfinite(v).all() for v in vectors.values()), "Native loss vector differs")
        capture, branch = captures["one2one"], criterion.one2one
        z, q, assigned = capture["logits"], capture["targets"], capture["assigned"]
        fg, owner = assigned[3].bool(), assigned[4]
        require(torch.equal(assigned[2].to(q.dtype), q) and not q.requires_grad and bool((q[~fg] == 0).all()), "Native target/mask contract differs")
        normalizer = q.sum().clamp(min=1)
        scale = weights["one2one"] * branch.hyp.cls * len(batch["img"]) / normalizer
        fg_loss = capture["qfl"][fg].sum() * scale
        bg2_loss = capture["qfl"][~fg].sum() * scale
        bg1_loss = (capture["bce"] * z.sigmoid())[~fg].sum() * scale
        unchanged = weights["one2many"] * vectors["one2many"].sum() + weights["one2one"] * vectors["one2one"][[0, 1, 2, 4, 5]].sum()
        components = [unchanged, fg_loss, bg2_loss, bg1_loss]
        native_total = sum(weights[h] * vectors[h].sum() for h in weights)
        require(torch.allclose(native_total, unchanged + fg_loss + bg2_loss, rtol=3e-6, atol=1e-5), "Complete native QFL scalar decomposition differs")
        _, _, candidate_terms = loss_module.background_terms(z, q, fg, "candidate", "one2one", capture["bce"])
        require(torch.allclose(candidate_terms.sum() * scale, fg_loss + bg1_loss, rtol=3e-6, atol=1e-5), "R95 exponent-one scalar decomposition differs")
        direct_fg = torch.autograd.grad(fg_loss, z, retain_graph=True)[0]
        direct_delta = torch.autograd.grad(bg1_loss - bg2_loss, z, retain_graph=True)[0]
        counters["direct_logit_gradient_calls"] += 2
        require(torch.count_nonzero(direct_delta[fg]).item() == 0, "Background delta directly altered a foreground logit derivative")
        gradients = []
        for component in components:
            values = torch.autograd.grad(component, parameters, retain_graph=True, allow_unused=True)
            counters["parameter_component_gradient_calls"] += 1
            require(all(v is None or bool(torch.isfinite(v).all()) for v in values), "Nonfinite parameter gradient")
            gradients.append([None if v is None else v.detach().cpu().contiguous() for v in values])
        connected = np.array([[g[i] is not None for g in gradients] for i in range(len(parameters))], dtype=bool)
        require(not connected[backbone_ids, 1:4].any(), "One-to-one classification reached the backbone")
        grams = np.zeros((len(parameters), 4, 4), dtype=np.float64)
        for i in range(len(parameters)):
            vectors_i = [None if g[i] is None else g[i].reshape(-1).double() for g in gradients]
            for j in range(4):
                for k in range(j, 4):
                    value = 0. if vectors_i[j] is None or vectors_i[k] is None else float(torch.dot(vectors_i[j], vectors_i[k]))
                    grams[i, j, k] = grams[i, k, j] = value
        class_vectors = torch.stack([torch.cat([torch.zeros_like(parameters[i]).flatten() if g[i] is None else g[i].flatten()
            for i in classifier_ids]) for g in gradients]).detach().cpu().numpy()
        require(np.allclose(class_vectors.astype(np.float64) @ class_vectors.astype(np.float64).T,
                            grams[classifier_ids].sum(0), rtol=1e-10, atol=1e-10), "Saved classifier-vector Gram differs")
        full = gram_report(grams.sum(0), clip_epsilon)
        classifier = gram_report(grams[classifier_ids].sum(0), None)
        directions, jacobians = [], []
        for target in preselected:
            bi, local = target["batch_image_index"], target["retained_image_target_row"]
            anchors = torch.where(fg[bi] & (owner[bi] == local) & (q[bi, :, 0] > 0))[0].tolist()
            if not anchors:
                directions.append({**target, "status": "no_positive_owner", "replacement_selected": False})
                continue
            anchor = min(anchors, key=lambda a: (-float(q[bi, a, 0]), a))
            jac = torch.autograd.grad(z[bi, anchor, 0], classifier_parameters, retain_graph=True, allow_unused=True)
            counters["selected_logit_parameter_jacobian_calls"] += 1
            require(all(v is None or bool(torch.isfinite(v).all()) for v in jac), "Nonfinite selected-logit Jacobian")
            vector = torch.cat([torch.zeros_like(p).flatten() if v is None else v.flatten() for p, v in zip(classifier_parameters, jac)]).detach().cpu().numpy()
            per_component = -(class_vectors.astype(np.float64) @ vector.astype(np.float64))
            values = {key: float(coeff @ per_component) for key, coeff in COEFFICIENTS.items()}
            jacobians.append(vector)
            probability = float(z[bi, anchor, 0].detach().sigmoid())
            directions.append({**target, "status": "measured", "anchor": anchor, "eligible_positive_owner_count": len(anchors),
                "logit": float(z[bi, anchor, 0].detach()), "probability": probability, "quality_target": float(q[bi, anchor, 0]),
                "actual_foreground": True, "direct_foreground_dloss_dlogit": float(direct_fg[bi, anchor, 0]),
                "classifier_logit_jacobian_norm": float(np.linalg.norm(vector.astype(np.float64))),
                "negative_gradient_logit_direction_by_component": dict(zip(COMPONENTS, per_component.tolist())),
                "negative_complete_gradient_logit_direction": values,
                "negative_complete_gradient_probability_direction": {k: probability * (1 - probability) * v for k, v in values.items()},
                "prospective_single_batch_clipped_logit_direction": {k: None if full["prospective_single_batch_clip_factor"][k] is None else
                    v * full["prospective_single_batch_clip_factor"][k] for k, v in values.items()},
                "jacobian_array_row": len(jacobians) - 1})
        require(all(p.grad is None for p in parameters), "autograd.grad accumulated parameter .grad")
        require(all(torch.equal(p.detach().cpu(), base["state"][n]) for n, p in model.named_parameters()), "Frozen parameter changed")
        temporary_buffers = [n for n, v in model.named_buffers() if not torch.equal(v.detach().cpu(), base["buffers"][n])]
        arrays = {"parameter_gram": grams, "parameter_connected": connected, "classifier_component_gradients": class_vectors,
            "selected_logit_classifier_jacobians": np.stack(jacobians) if jacobians else np.zeros((0, class_vectors.shape[1]), np.float32),
            "one2one/logits": z.detach().cpu().numpy(), "one2one/q": q.cpu().numpy(), "one2one/foreground": fg.cpu().numpy(),
            "one2one/owner": owner.cpu().numpy(), "one2one/direct_foreground_logit_gradient": direct_fg.detach().cpu().numpy(),
            "one2one/direct_background_delta_logit_gradient": direct_delta.detach().cpu().numpy()}
        assigned_counts = {h: {"foreground": int(captures[h]["assigned"][3].sum()),
            "foreground_zero_q": int((captures[h]["assigned"][3].bool() & (captures[h]["targets"][..., 0] == 0)).sum()),
            "background": int((~captures[h]["assigned"][3].bool()).sum()), "target_sum": float(captures[h]["targets"].sum())} for h in weights}
        record = {"role": role, "batch_kind": kind, "components": list(COMPONENTS), "branch_schedule": {"updates": 29, **weights},
            "loss_scaling": {"class_gain": float(branch.hyp.cls), "batch_size_multiplier": len(batch["img"]),
                "raw_target_sum": float(q.sum()), "normalizer": float(normalizer), "weighted_classification_scale": float(scale)},
            "assigned_counts": assigned_counts, "native_weighted_qfl_scalar": float(native_total.detach()),
            "component_scalars": dict(zip(COMPONENTS, [float(c.detach()) for c in components])),
            "native_loss_vectors": {h: v.detach().cpu().tolist() for h, v in vectors.items()},
            "classifier": classifier, "all_parameters": full,
            "direct_background_delta_foreground_entries_exactly_zero": True,
            "one2one_classification_backbone_disconnected": True,
            "unchanged_classifier_gradient_norm": classifier["component_norms"]["unchanged"],
            "parameter_names": list(names), "parameter_shapes": [list(p.shape) for p in parameters],
            "classifier_parameter_indices": classifier_ids, "backbone_parameter_indices": backbone_ids,
            "selected_target_directions": directions, "temporarily_changed_buffer_names": temporary_buffers,
            "state_sha256_before": before, "model_forwards": 1, "optimizer_updates": 0, "EMA_updates": 0,
            "elapsed_seconds": time.perf_counter() - started}
    finally:
        for handle in handles:
            handle.remove()
        helper.restore_state(model, base, torch)
    require(helper.complete_model_hash(model) == before, "Complete post-graph state differs")
    record.update(state_sha256_after=helper.complete_model_hash(model), complete_state_restored=True,
        parameter_grads_remained_none=all(p.grad is None for p in parameters),
        modes_flags_buffers_rng_restored=True)
    return record, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r93-return", type=Path, required=True)
    parser.add_argument("--r93-evidence", type=Path, required=True)
    parser.add_argument("--r95-work", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    require(not (args.output / "execution-progress.json").exists(), "Existing execution preserved; no automatic retry or additional forwards")
    batches, targets, selection, old_plan, plan, closure, models = verify_inputs(args)
    spec = protocol(targets, selection, models)
    save(args.output / "protocol.json", spec)
    save(args.output / "input-verification.json", {"status": "passed", "r93_return_commit": R93_COMMIT,
        "r93_archive_sha256": R93_ARCHIVE_SHA, "r93_inventory_members": 260, "r95_return_commit": R95_COMMIT,
        "r95_manifest_sha256": R95_MANIFEST_SHA, "models": models, "source_files_sha256": closure,
        "source_union_files": len(closure), "exact_consumed_tensor_metadata": {k: selection["selected"][k]["arrays"] for k in KINDS},
        "preselected_targets": targets, "model_forwards": 0})
    sys.path.insert(0, str(args.source_root / "scripts"))
    helper = importlib.import_module("analyze_training_batch_r92")
    native_loss = importlib.import_module("one2one_background_r95")
    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import BaseModel
    native_loss.verify_native_sources()
    runtime = helper.native.native_contract()
    for package, expected in helper.PINNED_PACKAGES.items():
        require(md.version(package) == expected, "Package differs: " + package)
    import ultralytics
    for name, expected in helper.EXTRA_NATIVE.items():
        require(sha(Path(ultralytics.__file__).parent / name) == expected, "Extra native source differs")
    global_rng = helper.rng_snapshot(torch)
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    random.seed(46); np.random.seed(46); torch.manual_seed(46)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    clip_source = inspect.getsource(torch.nn.utils.clip_grad._clip_grads_with_norm_)
    clip_epsilon = 1e-6 if "max_norm/(total_norm+1e-6)" in re.sub(r"\s+", "", clip_source) else None
    runtime.update(device="cpu", torch=torch.__version__, python=sys.version.split()[0],
        native_training_source_hashes=native_loss.NATIVE_SOURCE_HASHES,
        global_clip_helper_sha256=digest(clip_source.encode()), prospective_clip_epsilon=clip_epsilon)
    save(args.output / "runtime.json", runtime)
    forward_rng = helper.rng_snapshot(torch)
    save(args.output / "forward-rng.json.gz", helper.rng_record(forward_rng))
    counters = {"model_forwards_started": 0, "model_forwards_completed": 0,
        "parameter_component_gradient_calls": 0, "direct_logit_gradient_calls": 0,
        "selected_logit_parameter_jacobian_calls": 0, "optimizer_updates": 0, "EMA_updates": 0}
    current = {"graph": None, "phase": "model_load"}
    def forward_counter(module, inputs):
        if isinstance(module, BaseModel):
            require(counters["model_forwards_started"] < 4, "Four-forward ceiling exceeded")
            counters["model_forwards_started"] += 1
            save(args.output / "execution-progress.json", {"status": "running", **current, **counters})
    def completed_counter(module, inputs, output):
        if isinstance(module, BaseModel):
            counters["model_forwards_completed"] += 1
    hooks = [torch.nn.modules.module.register_module_forward_pre_hook(forward_counter),
        torch.nn.modules.module.register_module_forward_hook(completed_counter)]
    records = []
    try:
        for role in ROLES:
            current.update(graph=None, phase="model_load")
            prior_count = counters["model_forwards_started"]
            model = YOLO(str(args.r95_work / "models" / (role + "-last.pt"))).model.float().cpu()
            require(counters["model_forwards_started"] == prior_count, "Unexpected model-load forward consumed the budget")
            model.args = get_cfg(overrides={**old_plan["recipe_settings"], "task": "pose", "mode": "train", "workers": 0})
            head = model.model[-1]
            require(type(head).__name__ == "Pose26" and head.reg_max == 1 and head.nc == 1 and list(head.kpt_shape) == [2, 3], "Checkpoint architecture differs")
            require(sum(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules()) > 10, "Expected unfused native BatchNorm model")
            require(all(p.grad is None for p in model.parameters()), "Existing parameter gradients")
            base = helper.model_state(model, torch)
            for kind in KINDS:
                current.update(graph=role + "/" + kind, phase="frozen_graph")
                before_count = counters["model_forwards_started"]
                print("Starting frozen graph", current["graph"], flush=True)
                record, arrays = graph(role, kind, model, base, forward_rng, batches[kind], targets[kind], helper,
                    native_loss, torch, clip_epsilon, counters)
                require(counters["model_forwards_started"] == before_count + 1
                        and counters["model_forwards_completed"] == counters["model_forwards_started"], "Forward accounting differs")
                folder = args.output / (role + "-" + kind)
                save_npz(folder / "raw.npz", arrays)
                record["raw_sha256"] = sha(folder / "raw.npz")
                save(folder / "record.json", record)
                records.append({key: record[key] for key in ("role", "batch_kind", "classifier", "all_parameters", "selected_target_directions",
                    "loss_scaling", "assigned_counts", "branch_schedule", "complete_state_restored", "elapsed_seconds")})
                save(args.output / "execution-progress.json", {"status": "running", "completed_graphs": len(records), **counters})
                print("Completed", current["graph"], "classifier gFG dot complete:",
                    {k: v["dot"] for k, v in record["classifier"]["foreground_vs_complete"].items()}, flush=True)
                del arrays, record; gc.collect()
            del model, base; gc.collect()
        require(counters["model_forwards_started"] == counters["model_forwards_completed"] == 4
                and counters["parameter_component_gradient_calls"] == 16 and counters["direct_logit_gradient_calls"] == 8
                and counters["selected_logit_parameter_jacobian_calls"] <= 12, "Executed graph/gradient count differs")
        for role in ROLES:
            require(sha(args.r95_work / "models" / (role + "-last.pt")) == models[role]["sha256"], "Checkpoint bytes changed")
        result = {"schema": "foreground-background-r97-results-v1", "status": "completed", "graphs": records,
            "protocol_sha256": sha(args.output / "protocol.json"), "counters": counters,
            "preflight_forwards": 0, "new_recognition_outputs": 0, "automatic_promotion": False,
            "scope": "Four current CPU TRAIN-mode single-batch graphs on immutable final EMA checkpoints. No optimizer state, accumulation history, exact GPU replay or historical-step claim."}
        save(args.output / "summary.json", result)
        save(args.output / "execution-progress.json", {"status": "completed", "completed_graphs": len(records), **counters})
    except BaseException as exc:
        save(args.output / "execution-progress.json", {"status": "failed", **current, "completed_graphs": len(records),
            "error_type": type(exc).__name__, "error": str(exc), **counters})
        raise
    finally:
        for hook in hooks:
            hook.remove()
        helper.rng_restore(torch, global_rng)
        require(helper.rng_record(helper.rng_snapshot(torch)) == helper.rng_record(global_rng), "Outer RNG not restored")
    dependencies = {Path(m.__file__).resolve().relative_to(args.source_root).as_posix(): sha(m.__file__) for m in list(sys.modules.values())
        if getattr(m, "__file__", None) and Path(m.__file__).resolve().is_relative_to(args.source_root)}
    require(all(closure.get(k) == v for k, v in dependencies.items()), "Unverified local dependency imported")
    artifacts = {p.relative_to(args.output).as_posix(): {"sha256": sha(p), "bytes": p.stat().st_size}
        for p in args.output.rglob("*") if p.is_file() and p.name != "validation.json"}
    save(args.output / "validation.json", {"status": "passed", "script_sha256": sha(Path(__file__)),
        "imported_frozen_dependencies": dependencies, "artifacts": artifacts, "counters": counters,
        "outer_rng_restored": True, "all_four_graph_states_restored": True})
    print("Completed four frozen graphs with no optimizer or EMA updates.", flush=True)


if __name__ == "__main__":
    main()
