#!/usr/bin/env python3
"""Two frozen current-R104 classifier graphs; no training or recognition run.

Prepare writes a prediction-independent protocol before model deserialization.
Run preserves that protocol, emits raw gradients, and restores model/RNG state.
The native capture/state pattern is adapted from analyze_training_batch_r92 and
probe_foreground_background_r97 without importing their old runtime closures.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata as metadata
import json
import math
from pathlib import Path
import random
import resource
import subprocess
import sys
import time
from zipfile import ZipFile

import numpy as np

sys.dont_write_bytecode = True
KINDS = ("mixed", "nonempty")
COMPONENTS = ("partial_foreground", "complete_foreground", "background")
R93_COMMIT = "490c29a9d42ca915126baa658d0a6ad9d31ce625"
R104_COMMIT = "e6a08a907bf674f25ede7ee793621e5311230297"
R104_SOURCE = "007cecb6e3918b1a1299c31a647648915aa2f0e0"
NATIVE_COMMIT = "ee00414e1d86e111ab17fe2aa12a29452eb4b55d"
R93_MANIFEST = "baomai-training-batch-r92-return-manifest.json"
R93_MANIFEST_SHA = "60c690fbbf28755d8a56688a3b3ca7308a3eb9dbacbd2e0ec5421155aad45518"
R93_ARCHIVE_SHA = "66a6d9221b2bfcf96e0f46c4a8ee1267c175c2b00847c703e57bd60c57e13e5a"
R104_MANIFEST_SHA = "3f71859626957f6a9391d5282e053b694b362a3fe085ed68f4efad3d6fdf0bbc"
R104_ARCHIVE = "baomai-initialization-r104-results.zip"
R104_ARCHIVE_SHA = "8e2c825bd0d67627ceeeec2cdb764dfac2a334ceb2ed309d1079b921fe8986d8"
MODEL_SHA = "532faf2b091a9dcd24859c5819bf5a9e5fe1776d311296a95d08eb3204c629b3"
QFL_SHA = "18105030962dead359ccab0aca74af050a184cd0544f1f510f0e0464343bca34"
NATIVE_HASHES = {
    "nn/tasks.py": "1048ab8db7504e7c57a77d05bfbd855e9de0ef477e15a5aae8cdb7e8a958246a",
    "nn/modules/head.py": "b471bb8a39cc1e38672c20feaa8c28bdf43739adb8eafd14226807b34b31f3ee",
    "nn/modules/conv.py": "927d511e0b494307e5e8104893f28addf27425999eab0ec83452bbf1f3b4df17",
    "nn/modules/block.py": "3be57fed557f10f76701f66cf91788bc6ec9ce1683f1a34b407aba65847c744f",
    "utils/loss.py": "f8db64a3093ef310b23cb83d587dd5c8aa3db20a27da94d95a62a734a6c055d2",
    "utils/tal.py": "7fc3127e4b094247ccbbcf8af9829972295f96fc53027313ef51b076d27274cd",
    "utils/ops.py": "499672757c9463187ce2b354585a9ada28325e57178f4bc3307d9548bd552089",
    "utils/metrics.py": "e2f216964bb0d89ac26efecb4e0a76750b554d2e670a27e6ed4a8f42d998b2a0",
}
BOUNDS = {
    "native_scalar_atol": 1e-5, "native_scalar_rtol": 3e-6,
    "gradient_closure_atol": 2e-6, "gradient_closure_operand_rtol": 5e-5,
    "analytic_derivative_atol": 2e-8, "analytic_derivative_rtol": 1e-5,
    "dot_atol": 1e-12, "dot_epsilon64_multiplier": 256,
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_sha(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded(value))


def output(args, stem):
    return args.output / ("classifier-" + stem)


def available_memory():
    rows = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return int(rows["MemAvailable"].split()[0]) * 1024


def memory_record():
    return {"system_available_bytes": available_memory(),
            "process_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}


def verify_inputs(args):
    """Verify bounded relevant closure, exact tensors, and full cohort lineage."""
    require(sha(args.r93_work / R93_MANIFEST) == R93_MANIFEST_SHA, "R93 manifest differs")
    require(sha(args.r93_work / "evidence.zip") == R93_ARCHIVE_SHA, "R93 archive differs")
    require(sha(args.r104_work / "return-manifest.json") == R104_MANIFEST_SHA, "R104 manifest differs")
    require(sha(args.r104_work / R104_ARCHIVE) == R104_ARCHIVE_SHA, "R104 archive differs")
    model = args.r104_work / "models/reference-last.pt"
    require(model.stat().st_size == 21_740_718 and sha(model) == MODEL_SHA, "R104 supplied EMA differs")
    needed = {
        "r93": (args.r93_work, "evidence.zip", ("inventory.json", "source.json", "plan.json", "selection.json", "batches/mixed.npz", "batches/nonempty.npz")),
        "r104": (args.r104_work, R104_ARCHIVE, ("inventory.json", "staging.json", "source/scripts/quality_focal_r61.py")),
    }
    identities = {}
    for tag, (work, archive_name, members) in needed.items():
        with ZipFile(work / archive_name) as archive:
            inventory = json.loads(archive.read("inventory.json"))
            for member in members:
                data = archive.read(member)
                path = work / "return" / member
                require(path.read_bytes() == data, "Extracted member differs: " + tag + "/" + member)
                spec = {"bytes": len(data), "sha256": sha(path)}
                if member != "inventory.json":
                    require(inventory[member] == spec, "Archived identity differs: " + member)
                identities[tag + "/" + member] = spec
    old = read(args.r93_work / "return/plan.json")
    current = read(args.r104_work / "return/staging.json")
    source = read(args.r93_work / "return/source.json")
    require(source["commit"] == "346e989b2be7971fc8e46c3bfb33bfdf8bd436f6"
            and source["driver_sha256"] == "623d0b0bdfed14848d9aace1cae75ac7a552a6d52bd32a26d46f7396ae61bd1f",
            "R93 producer differs")
    require(current["source"] == R104_SOURCE, "R104 source differs")
    lineage = lambda rows: {r["id"]: (r["image_sha256"], r["label_sha256"]) for r in rows}
    train = [row for row in current["roles"]["reference"] if row["split"] == "train"]
    require(len(old["entries"]) == len(train) == 142 and lineage(old["entries"]) == lineage(train),
            "Saved-batch training cohort differs from R104 supplied training cohort")
    recipe = current["recipe"]["settings"]
    require(recipe["epochs"] == 200 and recipe["batch"] == 4 and recipe["cls"] == .5, "R104 recipe differs")
    wrapper = Path(__file__).with_name("quality_focal_r61.py")
    require(sha(wrapper) == current["source_files_sha256"]["scripts/quality_focal_r61.py"] == QFL_SHA,
            "QFL wrapper differs from R104 training")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.native_root, text=True).strip()
    require(revision == NATIVE_COMMIT, "Native checkout revision differs")
    for name, expected in NATIVE_HASHES.items():
        require(sha(args.native_root / "ultralytics" / name) == expected, "Native source differs: " + name)
    selection = read(args.r93_work / "return/selection.json")
    require(selection["status"] == "prepared" and not selection["selection_uses_predictions"]
            and set(selection["selected"]) == set(KINDS), "Saved batch selection differs")
    batches, targets, summaries = {}, {}, {}
    for kind in KINDS:
        row = selection["selected"][kind]
        path = args.r93_work / "return/batches" / (kind + ".npz")
        require(sha(path) == row["file_sha256"], "Saved batch file differs")
        with np.load(path, allow_pickle=False) as raw:
            arrays = {name: raw[name] for name in raw.files}
        require(set(arrays) == set(row["arrays"]) == {"img", "batch_idx", "cls", "bboxes", "keypoints"},
                "Saved tensor keys differ")
        for name, a in arrays.items():
            require(np.isfinite(a).all() and {"shape": list(a.shape), "dtype": str(a.dtype), "sha256": array_sha(a)}
                    == row["arrays"][name], "Saved tensor differs: " + name)
        require(arrays["img"].shape == (4, 3, 736, 1280) and arrays["img"].dtype == np.float32,
                "Saved image shape/dtype differs")
        indices = arrays["batch_idx"].astype(int)
        require(np.array_equal(indices, arrays["batch_idx"]) and np.all(np.diff(indices) >= 0), "Ungrouped batch indices")
        require(np.bincount(indices, minlength=4).tolist() == row["augmented_front_counts"], "Target census differs")
        require(np.all(arrays["bboxes"][:, 2:] > 0), "Zero-area target would change native packing")
        known = (arrays["keypoints"][..., 2] > 0).sum(-1)
        selected = []
        for group, eligible in (("partial", known < 2), ("complete", known == 2)):
            queues = [np.flatnonzero(eligible & (indices == i)).tolist() for i in range(4)]
            chosen = []
            while len(chosen) < 3 and any(queues):
                for queue in queues:
                    if queue and len(chosen) < 3:
                        chosen.append(queue.pop(0))
            require(len(chosen) == 3, "Three preselected targets per group required")
            for i in chosen:
                selected.append({"group": group, "saved_batch_global_target_row": i,
                    "batch_image_index": int(indices[i]), "image_id": row["image_ids"][indices[i]],
                    "retained_image_target_row": int((indices[:i] == indices[i]).sum()),
                    "known_corner_count": int(known[i]), "saved_normalized_box_xywh": arrays["bboxes"][i].tolist(),
                    "saved_keypoints": arrays["keypoints"][i].tolist()})
        batches[kind], targets[kind] = arrays, selected
        summaries[kind] = {**{key: row[key] for key in ("file_sha256", "image_ids", "augmented_front_counts", "arrays")},
                           "target_known_corner_counts_0_1_2": np.bincount(known, minlength=3).tolist()}
    verification = {"schema": "classifier-balance-r108-input-validation-v1", "status": "passed",
        "return_commits": {"R93": R93_COMMIT, "R104": R104_COMMIT}, "model_sha256": MODEL_SHA,
        "native_commit": NATIVE_COMMIT, "native_source_sha256": NATIVE_HASHES, "qfl_wrapper_sha256": QFL_SHA,
        "relevant_archive_members": identities, "full_training_cohort_identity_equal": True,
        "training_cohort_images": 142, "batches": summaries, "preselected_targets": targets,
        "recipe": recipe, "R93_to_R104_recipe_differences": {k: {"R93": v, "R104": recipe.get(k)}
            for k, v in old["recipe_settings"].items() if v != recipe.get(k)},
        "model_loads": 0, "model_forwards": 0}
    return batches, verification


def make_protocol(verification):
    return {"schema": "classifier-balance-r108-protocol-v1", "graph_count": 2, "preflight_forwards": 0,
        "model": "R104 supplied-start final stripped EMA; optimizer moments unavailable", "model_sha256": MODEL_SHA,
        "native_commit": NATIVE_COMMIT, "native_source_sha256": NATIVE_HASHES, "qfl_wrapper_sha256": QFL_SHA,
        "batches": verification["batches"], "preselected_targets": verification["preselected_targets"],
        "preselection": "For partial (<2 known corners) and complete (=2) separately: round-robin ascending batch-image indices, earliest remaining target row per image, stop at 3; before prediction.",
        "positive_anchor": "Actual native foreground owner, including q=0; highest q then lowest anchor index if multiple; no replacement if absent.",
        "partial_definition": "Fewer than two nonzero keypoint visibilities in the consumed augmented target; not measured visible area.",
        "runtime": {"device": "cpu", "precision": "float32", "mode": "native TRAIN, including BatchNorm",
            "torch": "2.14.1+cpu", "ultralytics": "8.4.182", "threads": 2, "interop_threads": 1, "seed": 46},
        "differentiated_parameters": "Exactly 42 model.23.one2one_cv3.* tensors; all other model requires_grad flags temporarily false.",
        "feature_scope": "Native one2one input features and assignment targets detached; classifier-only current-state partial derivatives.",
        "branch_schedule": {"epochs": 200, "updates": 199, "one2many": .1, "one2one": .9},
        "normalization": "Original unweighted native target-score sum clamped at one, class gain0.5, batch multiplier4, branch gain0.9, unchanged in both objectives.",
        "components": list(COMPONENTS), "baseline_coefficients": [1, 1, 1], "candidate_coefficients": [2, 1, 1],
        "candidate": "One sensitivity only: multiply actual partial-foreground QFL terms by2 in one2one; other classification terms unchanged; do not reassign or renormalize.",
        "own_term": "a_i = d native weighted classification loss/dz_i; J_i = dz_i/d classifier parameters; own gradient = a_i J_i, retaining over-target cases.",
        "directions": "Report -J_i dot g, response per unit classifier-gradient norm -J_i dot g/norm(g), and negative cosine -J_i dot g/(norm(J_i) norm(g)); unit-learning-rate convention, not an applied optimizer update.",
        "checks": "Native classification scalar/gradient reconstruction; direct-QFL derivative analytic check; finite arrays; exact parameter/buffer/mode/flag/RNG restoration.",
        "numerical_bounds": BOUNDS,
        "sign_rule": "Float64 saved-vector dot signs must exceed the declared reduction envelope; additionally report propagated native-gradient closure envelopes. Engineering consistency bounds are not statistical confidence intervals.",
        "gradient_budget": {"component_parameter_calls": 8, "direct_logit_calls": 2, "selected_jacobian_calls_max": 12},
        "resource_guard": {"minimum_available_bytes_before_model_and_each_graph": 4 * 1024**3,
            "graphs": 2, "preflight_forwards": 0, "on_failure": "Preserve receipt; no automatic retry, reduced-size substitution or extra graph."},
        "passivity": "Save and restore persistent/nonpersistent buffers, model state, module modes, requires_grad flags, existing None gradients and Python/NumPy/Torch RNG in finally.",
        "optimizer_updates": 0, "EMA_updates": 0, "recognition_evaluations": 0, "loss_or_threshold_sweeps": 0,
        "limits": "Familiar saved training batches, no independent test, historical optimizer reconstruction, full-model clipping measurement, finite-step response, trained improvement, or automatic model promotion."}


def prepare(args):
    require(not output(args, "execution.json").exists(), "Existing execution preserved")
    require(not output(args, "protocol.json").exists(), "Existing protocol preserved")
    _, verification = verify_inputs(args)
    save(output(args, "input-validation.json"), verification)
    save(output(args, "protocol.json"), make_protocol(verification))
    freeze = {"schema": "classifier-balance-r108-freeze-v1", "prepared_before_model_import": True,
        "protocol_sha256": sha(output(args, "protocol.json")), "input_validation_sha256": sha(output(args, "input-validation.json")),
        "runner_sha256": sha(__file__), "model_loads": 0, "model_forwards": 0,
        "prepared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    save(output(args, "protocol-freeze.json"), freeze)
    print(json.dumps(freeze, indent=2), flush=True)


def rng_snapshot(torch):
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state().clone()}


def rng_record(state):
    return {"python": state["python"], "numpy": [state["numpy"][0], state["numpy"][1].tolist(), *state["numpy"][2:]],
            "torch": state["torch"].tolist()}


def rng_restore(torch, state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def model_hash(model):
    h = hashlib.sha256()
    for kind, values in (("parameter", model.named_parameters()), ("buffer", model.named_buffers())):
        for name, value in sorted(values):
            h.update(kind.encode() + name.encode() + array_sha(value.detach().cpu().numpy()).encode())
    return h.hexdigest()


def snapshot(model, torch):
    require(all(p.grad is None for p in model.parameters()), "Existing gradients would need separate preservation")
    return {"state": {k: v.detach().clone() for k, v in model.state_dict().items()},
            "buffers": {k: v.detach().clone() for k, v in model.named_buffers()},
            "modes": {k: m.training for k, m in model.named_modules()},
            "flags": {k: p.requires_grad for k, p in model.named_parameters()}, "rng": rng_snapshot(torch)}


def restore(model, state, torch):
    model.load_state_dict(state["state"], strict=True)
    with torch.no_grad():
        for name, value in model.named_buffers():
            value.copy_(state["buffers"][name])
    for name, module in model.named_modules():
        module.training = state["modes"][name]
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(state["flags"][name])
    rng_restore(torch, state["rng"])
    require(all(torch.equal(v, state["state"][k]) for k, v in model.state_dict().items()), "State restoration differs")
    require(all(torch.equal(v, state["buffers"][k]) for k, v in model.named_buffers()), "Nonpersistent buffer restoration differs")
    require({k: m.training for k, m in model.named_modules()} == state["modes"], "Modes not restored")
    require({k: p.requires_grad for k, p in model.named_parameters()} == state["flags"], "Flags not restored")
    require(all(p.grad is None for p in model.parameters()), "Parameter .grad changed")
    require(encoded(rng_record(rng_snapshot(torch))) == encoded(rng_record(state["rng"])), "RNG not restored")


def capture_criterion(model, torch, focal):
    criterion = model.init_criterion()
    require(type(criterion).__name__ == "E2ELoss" and type(criterion.one2one).__name__ == "PoseLoss26", "Native criterion differs")
    criterion.updates = 199
    criterion.o2m = criterion.decay(199)
    criterion.o2o = max(criterion.total - criterion.o2m, 0)
    require(criterion.o2m == .1 and criterion.o2o == .9, "Final native branch weights differ")
    branch = criterion.one2one
    require(branch.class_weights is None and type(branch.bce) is torch.nn.BCEWithLogitsLoss
            and branch.bce.reduction == "none" and branch.bce.weight is None and branch.bce.pos_weight is None,
            "Native classification contract differs")
    capture = {}

    def assignment(module, inputs, kwargs, result):
        require("assigned" not in capture, "Assignment repeated")
        capture["assigned"] = tuple(x.detach().clone() for x in result)

    class ObservedQFL(torch.nn.Module):
        def __init__(self, original):
            super().__init__()
            self.original = original

        def forward(self, logits, targets):
            require("logits" not in capture, "Classification call repeated")
            bce = self.original(logits, targets)
            terms = focal.quality_focal_terms(logits, targets, 2, bce)
            capture.update(logits=logits, targets=targets, qfl=terms)
            return terms

    handle = branch.assigner.register_forward_hook(assignment, with_kwargs=True)
    branch.bce = ObservedQFL(branch.bce)
    return criterion, capture, handle


def dot_report(left, right, negative=False):
    left, right = np.asarray(left, np.float64), np.asarray(right, np.float64)
    products = left * right
    value = float(np.sum(products, dtype=np.float64)) * (-1 if negative else 1)
    bound = BOUNDS["dot_atol"] + BOUNDS["dot_epsilon64_multiplier"] * np.finfo(np.float64).eps * float(np.abs(products).sum())
    nl, nr = float(np.linalg.norm(left)), float(np.linalg.norm(right))
    return {"value": value, "reduction_bound": bound, "resolved_sign": 1 if value > bound else -1 if value < -bound else 0,
            "left_norm": nl, "right_norm": nr, "value_over_right_norm": value / nr if nr else None,
            "cosine": value / (nl * nr) if nl and nr else None}


def derivative_analytic(logits, targets, scale):
    z, q = logits.astype(np.float64), targets.astype(np.float64)
    p = np.exp(-np.logaddexp(0., -z))
    bce = np.logaddexp(0., z) - q * z
    difference = p - q
    return scale * difference * (difference**2 + 2 * p * (1 - p) * bce)


def flatten(values, parameters, torch):
    require(all(v is None or bool(torch.isfinite(v).all()) for v in values), "Nonfinite gradient/Jacobian")
    return torch.cat([torch.zeros_like(p).flatten() if v is None else v.detach().flatten()
                      for p, v in zip(parameters, values)]).cpu().numpy().copy()


def frozen_graph(kind, model, arrays, targets, focal, torch, counters, args):
    require(available_memory() >= 4 * 1024**3, "Available memory below predeclared graph guard")
    state = snapshot(model, torch)
    before, memory_before = model_hash(model), memory_record()
    handle = None
    started = time.perf_counter()
    try:
        model.train()
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith("model.23.one2one_cv3."))
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        require(len(named) == 42, "Exactly42 classifier parameter tensors required")
        names, parameters = zip(*named)
        batch = {name: torch.from_numpy(value.copy()) for name, value in arrays.items()}
        criterion, capture, handle = capture_criterion(model, torch, focal)
        prediction = model(batch["img"])
        require(isinstance(prediction, dict) and set(prediction) == {"one2many", "one2one"}, "Native TRAIN output differs")
        require(all(not x.requires_grad and x.grad_fn is None for x in prediction["one2one"]["feats"]), "One2one feature detachment differs")
        require(prediction["one2one"]["scores"].requires_grad and not prediction["one2many"]["scores"].requires_grad,
                "Only intended classifier must retain prediction graph")
        native_vector = criterion.one2one.loss(prediction["one2one"], batch)[0]
        require(native_vector.shape == (6,) and bool(torch.isfinite(native_vector).all()), "Native loss vector differs")
        z, q, assigned = capture["logits"], capture["targets"], capture["assigned"]
        fg, owner = assigned[3].bool(), assigned[4].long()
        require(q.shape[-1] == 1 and not q.requires_grad and torch.equal(q, assigned[2].to(q.dtype))
                and bool((q[~fg] == 0).all()), "Native detached targets/masks differ")
        indices = batch["batch_idx"].long()
        known = (batch["keypoints"][..., 2] > 0).sum(-1)
        owner_known = torch.full_like(owner, -1)
        for image_index in range(len(batch["img"])):
            local = known[indices == image_index]
            selected_owners = owner[image_index, fg[image_index]]
            require(bool((selected_owners >= 0).all()) and bool((selected_owners < len(local)).all()), "Invalid native foreground owner")
            owner_known[image_index, fg[image_index]] = local[selected_owners]
        partial, complete, background = fg & (owner_known < 2), fg & (owner_known == 2), ~fg
        require(torch.equal(partial | complete, fg) and not bool((partial & complete).any()), "Foreground partition differs")
        normalizer = q.sum().clamp(min=1)
        scale = criterion.o2o * criterion.one2one.hyp.cls * len(batch["img"]) / normalizer
        components = [capture["qfl"][mask].sum() * scale for mask in (partial, complete, background)]
        native_loss = criterion.o2o * native_vector[3]
        require(torch.allclose(native_loss, sum(components), rtol=BOUNDS["native_scalar_rtol"], atol=BOUNDS["native_scalar_atol"]),
                "Native classification scalar reconstruction failed")
        gradients = []
        for loss in [*components, native_loss]:
            values = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
            counters["component_parameter_calls"] += 1
            gradients.append(flatten(values, parameters, torch))
        component_vectors = np.stack(gradients[:3])
        native_gradient = gradients[3]
        g = component_vectors.astype(np.float64)
        baseline, candidate = g.sum(0), np.array([2., 1., 1.]) @ g
        closure_error = np.abs(native_gradient.astype(np.float64) - baseline)
        closure_bound = BOUNDS["gradient_closure_atol"] + BOUNDS["gradient_closure_operand_rtol"] * np.abs(g).sum(0)
        require(np.all(closure_error <= closure_bound), "Native classification gradient reconstruction failed")
        direct = torch.autograd.grad(native_loss, z, retain_graph=True)[0]
        counters["direct_logit_calls"] += 1
        direct_array = direct.detach().cpu().numpy().copy()
        z_array, q_array = z.detach().cpu().numpy().copy(), q.cpu().numpy().copy()
        analytic = derivative_analytic(z_array, q_array, float(scale))
        derivative_error = np.abs(direct_array.astype(np.float64) - analytic)
        derivative_bound = BOUNDS["analytic_derivative_atol"] + BOUNDS["analytic_derivative_rtol"] * np.abs(analytic)
        require(np.isfinite(analytic).all() and np.all(derivative_error <= derivative_bound), "Analytic direct-QFL derivative check failed")
        records, jacobians = [], []
        for target in targets:
            bi, local = target["batch_image_index"], target["retained_image_target_row"]
            anchors = torch.where(fg[bi] & (owner[bi] == local))[0].tolist()
            if not anchors:
                records.append({**target, "status": "no_foreground_assignment", "replacement_selected": False})
                continue
            anchor = min(anchors, key=lambda a: (-float(q[bi, a, 0]), a))
            values = torch.autograd.grad(z[bi, anchor, 0], parameters, retain_graph=True, allow_unused=True)
            counters["selected_jacobian_calls"] += 1
            jac = flatten(values, parameters, torch)
            jacobians.append(jac)
            j = jac.astype(np.float64)
            a = float(direct_array[bi, anchor, 0])
            own = a * j
            own_partial = target["group"] == "partial"
            own_parts = {"own": own, "other_partial_foreground": g[0] - own if own_partial else g[0],
                         "other_complete_foreground": g[1] if own_partial else g[1] - own, "background": g[2]}
            per_part = {name: dot_report(j, value, negative=True) for name, value in own_parts.items()}
            candidate_parts = {name: value * (2 if name == "other_partial_foreground" or (name == "own" and own_partial) else 1)
                               for name, value in own_parts.items()}
            direction = {"baseline": dot_report(j, baseline, negative=True), "partial_factor2": dot_report(j, candidate, negative=True),
                         "native_direct_baseline": dot_report(j, native_gradient, negative=True)}
            propagated = float(np.abs(j) @ closure_bound)
            observed = float(np.abs(j) @ closure_error)
            for name in ("baseline", "partial_factor2"):
                direction[name]["native_gradient_closure_envelope"] = propagated
                direction[name]["observed_native_gradient_closure_projection_bound"] = observed
                direction[name]["sign_exceeds_closure_envelope"] = bool(abs(direction[name]["value"]) > propagated + direction[name]["reduction_bound"])
            probability = float(np.exp(-np.logaddexp(0., -float(z_array[bi, anchor, 0]))))
            quality = float(q_array[bi, anchor, 0])
            request = 1 if a < 0 else -1 if a > 0 else 0
            records.append({**target, "status": "measured", "anchor": anchor, "native_owner_anchor_count": len(anchors),
                "actual_foreground": True, "zero_quality_positive": quality == 0,
                "logit": float(z_array[bi, anchor, 0]), "probability": probability, "quality_target": quality,
                "probability_relative_to_quality": "below" if probability < quality else "above" if probability > quality else "equal",
                "direct_dloss_dlogit": a, "analytic_dloss_dlogit": float(analytic[bi, anchor, 0]),
                "own_requested_logit_direction": request, "jacobian_array_row": len(jacobians) - 1,
                "own_gradient_factor_candidate": 2 if own_partial else 1,
                "baseline_own_and_other_directions": per_part,
                "candidate_own_and_other_directions": {name: dot_report(j, value, negative=True) for name, value in candidate_parts.items()},
                "negative_gradient_logit_directions": direction,
                "negative_gradient_probability_directions": {name: probability * (1 - probability) * d["value"] for name, d in direction.items()},
                "direction_agrees_with_own_request": {name: bool(d["resolved_sign"] == request) if request and d["resolved_sign"] else None
                    for name, d in direction.items()},
                "candidate_minus_baseline_direction": dot_report(j, g[0], negative=True)})
        require(all(p.grad is None for p in model.parameters()), "autograd.grad changed .grad")
        require(all(torch.equal(p, state["state"][n]) for n, p in model.named_parameters()), "Frozen parameter changed")
        changed = [n for n, b in model.named_buffers() if not torch.equal(b, state["buffers"][n])]
        raw = {"component_gradients": component_vectors, "native_classification_gradient": native_gradient,
            "selected_logit_jacobians": np.stack(jacobians) if jacobians else np.zeros((0, baseline.size), np.float32),
            "logits": z_array, "quality_targets": q_array, "foreground": fg.cpu().numpy(), "owner": owner.cpu().numpy(),
            "owner_known_corners": owner_known.cpu().numpy(), "partial_foreground": partial.cpu().numpy(),
            "complete_foreground": complete.cpu().numpy(), "direct_native_logit_gradient": direct_array}
        require(all(np.isfinite(a).all() for a in raw.values()), "Nonfinite retained raw array")
        aggregates = {**dict(zip(COMPONENTS, g)), "foreground": g[0] + g[1], "candidate_weighted_foreground": 2 * g[0] + g[1]}
        gram = g @ g.T
        record = {"batch": kind, "elapsed_seconds": time.perf_counter() - started,
            "memory_before": memory_before, "memory_after_graph": memory_record(), "components": list(COMPONENTS),
            "classification_scalar": float(native_loss.detach()), "component_scalars": [float(loss.detach()) for loss in components],
            "candidate_scalar": float((2 * components[0] + components[1] + components[2]).detach()),
            "native_loss_vector": native_vector.detach().tolist(), "branch_schedule": {"updates": 199, "one2many": criterion.o2m, "one2one": criterion.o2o},
            "scaling": {"class_gain": float(criterion.one2one.hyp.cls), "batch_multiplier": 4, "raw_target_sum": float(q.sum()),
                        "normalizer": float(normalizer), "one2one_weight": criterion.o2o, "scale": float(scale)},
            "counts": {"partial_foreground": int(partial.sum()), "complete_foreground": int(complete.sum()), "background": int(background.sum()),
                       "foreground_zero_quality": int((fg & (q[..., 0] == 0)).sum()), "foreground": int(fg.sum())},
            "parameter_names": list(names), "parameter_shapes": [list(p.shape) for p in parameters], "classifier_parameter_count": int(baseline.size),
            "component_gram": gram.tolist(), "component_norms": dict(zip(COMPONENTS, np.sqrt(np.diag(gram)).tolist())),
            "component_dots_complete_gradients": {name: {"baseline": dot_report(value, baseline), "partial_factor2": dot_report(value, candidate)}
                                                  for name, value in aggregates.items()},
            "partial_vs_complete": dot_report(g[0], g[1]), "foreground_vs_background": dot_report(g[0] + g[1], g[2]),
            "baseline_vs_candidate": dot_report(baseline, candidate), "selected_target_directions": records,
            "checks": {"native_scalar_reconstructed": True, "native_gradient_reconstructed": True,
                "gradient_max_absolute_error": float(closure_error.max()), "gradient_max_fraction_of_envelope": float((closure_error / closure_bound).max()),
                "analytic_qfl_derivative_passed": True, "analytic_derivative_max_absolute_error": float(derivative_error.max()),
                "analytic_derivative_max_fraction_of_envelope": float((derivative_error / derivative_bound).max()),
                "all_raw_values_finite": True, "parameters_unchanged": True, "grad_fields_remained_none": True,
                "one2one_features_detached": True},
            "temporarily_changed_buffer_names": changed, "state_sha256_before": before}
    finally:
        if handle is not None:
            handle.remove()
        restore(model, state, torch)
    require(model_hash(model) == before, "Final complete model hash differs")
    record.update(state_sha256_after=model_hash(model), complete_state_restored=True,
                  buffers_modes_flags_rng_restored=True, memory_after_restoration=memory_record())
    return record, raw


def run(args):
    require(not output(args, "execution.json").exists(), "Existing execution preserved; no automatic retry")
    freeze = read(output(args, "protocol-freeze.json"))
    require(sha(__file__) == freeze["runner_sha256"] and sha(output(args, "protocol.json")) == freeze["protocol_sha256"]
            and sha(output(args, "input-validation.json")) == freeze["input_validation_sha256"], "Frozen executable/protocol/input record differs")
    batches, verification = verify_inputs(args)
    require(encoded(verification) == output(args, "input-validation.json").read_bytes(), "Reverified inputs differ")
    require(encoded(make_protocol(verification)) == output(args, "protocol.json").read_bytes(), "Executable protocol differs")
    counters = {"model_loads": 0, "model_forwards_started": 0, "model_forwards_completed": 0,
                "component_parameter_calls": 0, "direct_logit_calls": 0, "selected_jacobian_calls": 0,
                "optimizer_updates": 0, "EMA_updates": 0, "recognition_evaluations": 0}
    progress = {"phase": "runtime_import", "batch": None}
    save(output(args, "execution.json"), {"status": "running", **progress, **counters})
    hooks, records, global_rng, torch = [], [], None, None
    try:
        import torch
        from ultralytics import YOLO
        import ultralytics
        from ultralytics.cfg import get_cfg
        from ultralytics.nn.tasks import BaseModel
        import quality_focal_r61 as focal

        require(torch.__version__ == "2.14.1+cpu" and metadata.version("ultralytics") == "8.4.182", "Declared CPU runtime differs")
        require(Path(ultralytics.__file__).resolve().parent == (args.native_root / "ultralytics").resolve(), "Imported native package path differs")
        focal.verify_native_sources()
        global_rng = rng_snapshot(torch)
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        random.seed(46)
        np.random.seed(46)
        torch.manual_seed(46)
        save(output(args, "runtime.json"), {"device": "cpu", "torch": torch.__version__, "ultralytics": metadata.version("ultralytics"),
            "numpy": np.__version__, "python": sys.version.split()[0], "native_root": str(args.native_root),
            "native_commit": NATIVE_COMMIT, "native_source_sha256": NATIVE_HASHES,
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(), "memory_before_load": memory_record()})

        def started(module, inputs):
            if isinstance(module, BaseModel):
                require(counters["model_forwards_started"] < 2 and progress["phase"] == "frozen_graph", "Unexpected forward or two-graph ceiling exceeded")
                counters["model_forwards_started"] += 1
                save(output(args, "execution.json"), {"status": "running", **progress, **counters})

        def completed(module, inputs, result):
            if isinstance(module, BaseModel):
                counters["model_forwards_completed"] += 1

        hooks = [torch.nn.modules.module.register_module_forward_pre_hook(started),
                 torch.nn.modules.module.register_module_forward_hook(completed)]
        require(available_memory() >= 4 * 1024**3, "Available memory below predeclared model-load guard")
        progress["phase"] = "model_load"
        counters["model_loads"] += 1
        save(output(args, "execution.json"), {"status": "running", **progress, **counters})
        model = YOLO(str(args.r104_work / "models/reference-last.pt")).model.float().cpu()
        require(counters["model_forwards_started"] == 0, "Model loading consumed a graph")
        model.args = get_cfg(overrides={**verification["recipe"], "task": "pose", "mode": "train", "workers": 0})
        head = model.model[-1]
        require(type(head).__name__ == "Pose26" and head.reg_max == 1 and head.nc == 1 and list(head.kpt_shape) == [2, 3], "Native model architecture differs")
        require(sum(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules()) > 10, "Unfused BatchNorm model required")
        for kind in KINDS:
            progress.update(phase="frozen_graph", batch=kind)
            print("Starting frozen classifier graph:", kind, flush=True)
            record, raw = frozen_graph(kind, model, batches[kind], verification["preselected_targets"][kind], focal, torch, counters, args)
            require(counters["model_forwards_started"] == counters["model_forwards_completed"] == len(records) + 1, "Graph accounting differs")
            np.savez_compressed(output(args, kind + ".npz"), **raw)
            record["raw_sha256"] = sha(output(args, kind + ".npz"))
            save(output(args, kind + ".json"), record)
            records.append(record)
            save(output(args, "execution.json"), {"status": "running", "completed_graphs": len(records), **progress, **counters})
            print("Completed:", kind, "seconds:", round(record["elapsed_seconds"], 3), "probes:", len(record["selected_target_directions"]), flush=True)
            del raw
            gc.collect()
        require(counters["component_parameter_calls"] == 8 and counters["direct_logit_calls"] == 2
                and counters["selected_jacobian_calls"] <= 12, "Backward budget differs")
        require(sha(args.r104_work / "models/reference-last.pt") == MODEL_SHA, "Checkpoint bytes changed")
        result = {"schema": "classifier-balance-r108-results-v1", "status": "completed", "protocol_sha256": freeze["protocol_sha256"],
            "runner_sha256": freeze["runner_sha256"], "graphs": records, "counters": counters, "preflight_forwards": 0,
            "automatic_promotion": False, "scope": make_protocol(verification)["limits"]}
        save(output(args, "results.json"), result)
        save(output(args, "execution.json"), {"status": "completed", "completed_graphs": len(records), **counters})
    except BaseException as exc:
        save(output(args, "execution.json"), {"status": "failed", **progress, "completed_graphs": len(records),
            "error_type": type(exc).__name__, "error": str(exc), **counters})
        raise
    finally:
        for hook in hooks:
            hook.remove()
        if global_rng is not None:
            rng_restore(torch, global_rng)
            require(encoded(rng_record(rng_snapshot(torch))) == encoded(rng_record(global_rng)), "Outer RNG restoration failed")
    artifacts = {path.name: {"bytes": path.stat().st_size, "sha256": sha(path)} for path in args.output.glob("classifier-*")
                 if path.is_file() and path.name != "classifier-validation.json"}
    save(output(args, "validation.json"), {"status": "passed", "artifacts": artifacts, "counters": counters,
        "protocol_frozen_before_model_import": True, "outer_rng_restored": True,
        "two_model_states_restored": True, "all_finite_and_numerical_gates_passed": True})
    print("Completed two frozen graphs. No optimizer or EMA updates, recognition evaluation or promotion.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--r93-work", type=Path, required=True)
    parser.add_argument("--r104-work", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (prepare if args.action == "prepare" else run)(args)


if __name__ == "__main__":
    main()
