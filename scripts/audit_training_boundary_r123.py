#!/usr/bin/env python3
"""Audit the prepared R121 optimizer cadence without importing a training runtime.

This is source-derived arithmetic, not a model run or an audit of the unavailable
5b321ba checkpoint/restore implementation. Native source bytes are required.
"""
from __future__ import annotations

import argparse
import ast
import csv
from fractions import Fraction
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = "docs/thesis/evidence/training-continuation-r123/boundary-audit"
ANCHOR = "f66b5c3ebc161faaee30ab376bde05a056cfd95f"
NATIVE_COMMIT = "ee00414e1d86e111ab17fe2aa12a29452eb4b55d"
NATIVE_SHA = "7016131a47b61a8b9b9ea51ef5a9e59b0fb896a328eed4901c89ac7a83169655"
TORCH_UTILS_SHA = "274357cc6841205d1eb5a6016ff81bfd2ec961c53d1f689380bd0222ec3b1c33"
LOSS_SHA = "f8db64a3093ef310b23cb83d587dd5c8aa3db20a27da94d95a62a734a6c055d2"
INPUTS = {
    "scripts/run_training_labels_r113.py": "93c21fe0da79cc5430cd969ff5612928f584fcd59baedb0b818f5d94bee49d24",
    "scripts/pose_checkpoint.py": "c1311307fd49b37e60f2939c9b084bc36690c1d13b6b31b9e4c51ea9353562d4",
    "scripts/run_partial_classification_r51.py": "382b51e48013ec82b30eb1a44175546ae30ce716bd75882646338ae8b48b0852",
    "scripts/run_additional_front_pilot_r47.py": "8475e28cb113a59893f44c8420fdefeac722275f4a71f7b63a0dfbd93fe0879e",
    "scripts/rebuild_additional_front_pilot_r45.py": "e6a61f4bd6aa792c0bb74ee6a6e4c07259c72494211f40cb90402354a2ab2507",
    "scripts/quality_focal_r61.py": "18105030962dead359ccab0aca74af050a184cd0544f1f510f0e0464343bca34",
    "docs/thesis/evidence/training-seed-r121/protocol.json": "74281923e8f8f8ef2e64fa62c2c15594e7dcbdaf94fd9e30015d181833cd08eb",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, "Source hash differs: " + str(path))
    return data.decode("utf-8")


def literal(source, name):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("Missing literal: " + name)


def recipe_alias(source, expected):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple):
            names = [x.id if isinstance(x, ast.Name) else None for x in node.targets[0].elts]
            if "RECIPE" in names:
                require(ast.unparse(node.value.elts[names.index("RECIPE")]) == expected,
                        "Prepared recipe alias differs")
                return
    raise ValueError("Missing prepared recipe alias")


def prepared_recipe(root, sources):
    """Execute only the hash-pinned recipe/budget definitions, not the runner."""
    recipe_alias(sources["scripts/run_partial_classification_r51.py"], "r47.RECIPE")
    recipe_alias(sources["scripts/run_additional_front_pilot_r47.py"], "r45.RECIPE")
    base_id = literal(sources["scripts/rebuild_additional_front_pilot_r45.py"], "RECIPE")
    spec = importlib.util.spec_from_file_location("r123_prepared_recipe", root / "scripts/pose_checkpoint.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # This pinned module imports only the standard library.
    source = sources["scripts/run_training_labels_r113.py"]
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in {"recipe", "expected_budget"}]
    require(len(nodes) == 2, "Prepared recipe/budget definitions missing")
    namespace = {"get_recipe": module.get_recipe, "cohort": SimpleNamespace(RECIPE=base_id),
                 "PROFILE": "r121-seed47", "math": math}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "prepared-r113-definitions", "exec"), namespace)
    recipe = namespace["recipe"]()
    budget = namespace["expected_budget"](settings=recipe)
    protocol = json.loads(sources["docs/thesis/evidence/training-seed-r121/protocol.json"])
    require(protocol["profile"] == "r121-seed47" and recipe == protocol["recipe"], "Published recipe differs")
    require(budget == protocol["per_arm_budget"], "Published complete update schedule differs")
    require(module.ULTRALYTICS_VERSION == "8.4.182", "Prepared native version differs")
    return recipe, budget


def native_facts(source):
    """Locate arithmetic and state transitions in the exact pinned trainer."""
    methods = {n.name: n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef)}
    lines = source.splitlines()
    checks = {
        "initial_accumulation": ("_build_train_pipeline", "self.accumulate = max(round(self.args.nbs / self.batch_size), 1)"),
        "warmup_length": ("_get_warmup_iterations", "return round(warmup_epochs * num_batches) if warmup_epochs > 0 else 0"),
        "initial_last_optimizer_index": ("_do_train", "last_opt_step = -1"),
        "startup_gradient_clear": ("_do_train", "self.optimizer.zero_grad()  # zero any resumed gradients"),
        "global_batch_index": ("_do_train", "ni = i + nb * epoch"),
        "warmup_accumulation": ("_do_train", "self.accumulate = max(1, int(np.interp(ni, xi, [1, self.args.nbs / self.batch_size]).round()))"),
        "backward_before_update_test": ("_do_train", "self.scaler.scale(self.loss).backward()"),
        "optimizer_update_test": ("_do_train", "if ni - last_opt_step >= self.accumulate:"),
        "last_optimizer_index_update": ("_do_train", "last_opt_step = ni"),
        "post_update_gradient_clear": ("optimizer_step", "self.optimizer.zero_grad()"),
        "epoch_end_criterion_update": ("_do_train", "unwrap_model(self.model).criterion.update()"),
        "saved_online_model": ("save_model", '"model": None,'),
        "saved_ema_precision": ("save_model", "ema = deepcopy(ema).half().to(memory_format=torch.contiguous_format)"),
        "saved_optimizer_conversion": ("save_model", '"optimizer": convert_optimizer_state_dict_to_fp16(deepcopy(self.optimizer.state_dict())),'),
        "native_resume_criterion_count": ("resume_training", "model.criterion.updates = start_epoch - 1"),
        "native_resume_criterion_update": ("resume_training", "model.criterion.update()"),
        "amp_switch": ("_setup_train", 'self.amp = self.args.amp not in {False, "fp32"}'),
        "scaler_switch": ("_setup_train", 'enabled=self.amp and self.args.amp != "bf16",'),
    }
    facts = {}
    for name, (method, fragment) in checks.items():
        node = methods[method]
        matches = [i for i in range(node.lineno - 1, node.end_lineno) if fragment in lines[i]]
        require(matches, "Pinned native source fact missing: " + name)
        facts[name] = {"method": method, "line_1based": matches[0] + 1, "source": lines[matches[0]].strip()}
    require(facts["backward_before_update_test"]["line_1based"] < facts["optimizer_update_test"]["line_1based"],
            "Native update ordering differs")
    return facts


def checkpoint_and_criterion_facts(torch_utils, loss, sources, recipe):
    """Inspect only immutable source and evaluate the scalar branch-gain formula."""
    converter = next(n for n in ast.parse(torch_utils).body
                     if isinstance(n, ast.FunctionDef) and n.name == "convert_optimizer_state_dict_to_fp16")
    exclusion = next(n for n in ast.walk(converter)
                     if isinstance(n, ast.Compare) and isinstance(n.left, ast.Name) and n.left.id == "k"
                     and len(n.ops) == 1 and isinstance(n.ops[0], ast.NotIn))
    preserved = sorted(ast.literal_eval(exclusion.comparators[0]))
    require(preserved == ["exp_avg", "exp_avg_sq", "square_avg", "step"], "Native optimizer precision exclusions differ")
    criterion = next(n for n in ast.parse(loss).body if isinstance(n, ast.ClassDef) and n.name == "E2ELoss")
    methods = {n.name: n for n in criterion.body if isinstance(n, ast.FunctionDef)}
    initial = {}
    for node in methods["__init__"].body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute):
            name = node.targets[0].attr
            if name in {"updates", "total", "o2m", "final_o2m"}:
                initial[name] = ast.literal_eval(node.value)
    require(initial == {"updates": 0, "total": 1.0, "o2m": .8, "final_o2m": .1}, "Initial native branch schedule differs")
    require("self.updates += 1" in ast.unparse(methods["update"]), "Criterion update increment differs")
    expression = next(n.value for n in methods["decay"].body if isinstance(n, ast.Return))
    state = SimpleNamespace(one2one=SimpleNamespace(hyp=SimpleNamespace(epochs=recipe["epochs"])),
                            o2m_copy=initial["o2m"], final_o2m=initial["final_o2m"])
    next_o2m = eval(compile(ast.Expression(body=expression), "native-scalar-branch-decay", "eval"),
                   {"self": state, "x": 1, "max": max})
    wrapper = next(n for n in ast.parse(sources["scripts/quality_focal_r61.py"]).body
                   if isinstance(n, ast.FunctionDef) and n.name == "make_criterion")
    require("native = model.init_criterion()" in ast.unparse(wrapper), "Prepared QFL constructor differs")
    return {
        "native_checkpoint": {
            "online_model_field": None, "ema_serialized_dtype": "FP16",
            "optimizer_conversion_function": "utils/torch_utils.py:convert_optimizer_state_dict_to_fp16",
            "optimizer_conversion_function_line_1based": converter.lineno,
            "optimizer_keys_excluded_from_fp32_to_fp16_conversion": preserved,
            "qualification": "The helper preserves ordinary AdamW step/exp_avg/exp_avg_sq tensors in FP32. Its name does not show that these moments are half-rounded; other FP32 state tensors can be converted.",
            "is_inspection_of_actual_5b321ba_checkpoint": False,
        },
        "criterion_schedule": {
            "class": "utils/loss.py:E2ELoss", "class_line_1based": criterion.lineno,
            "qfl_wrapper": "scripts/quality_focal_r61.py:make_criterion", "qfl_wrapper_line_1based": wrapper.lineno,
            "fresh": {"updates": initial["updates"], "one2many_gain": initial["o2m"],
                      "one2one_gain": initial["total"] - initial["o2m"]},
            "after_completed_epoch_one": {"updates": 1, "one2many_gain": next_o2m,
                                          "one2one_gain": max(initial["total"] - next_o2m, 0)},
            "interpretation": "The native epoch-end path advances the criterion once. Native resume_training reconstructs this position. A fresh QFL criterion installed afterward must preserve that position; otherwise it restarts the branch schedule.",
            "is_observation_of_actual_5b321ba_criterion": False,
        },
    }


def accumulation(recipe, warmup, index):
    """Exact rational interpolation with round-to-nearest, ties-to-even."""
    target = Fraction(recipe["nbs"], recipe["batch"])
    value = 1 + (target - 1) * Fraction(index, warmup) if index < warmup else target
    return max(1, round(value))


def independent_schedule(recipe, budget):
    """Count batches awaiting an update, independently of ni-last_opt_step."""
    pending, updates = 0, []
    for index in range(budget["batches"]):
        pending += 1
        if pending >= accumulation(recipe, budget["warmup_batches"], index):
            updates.append(index)
            pending = 0
    return updates


def reset_schedule(recipe, budget, boundary):
    """Counterfactual: keep absolute ni but reset the native local clock once."""
    updates = [i for i in budget["optimizer_batch_indices"] if i < boundary]
    last = -1
    for index in range(boundary, budget["batches"]):
        if index - last >= accumulation(recipe, budget["warmup_batches"], index):
            updates.append(index)
            last = index
    return updates


def build(root, native_path, torch_utils_path, loss_path):
    sources = {path: checked(root / path, expected) for path, expected in INPUTS.items()}
    native = checked(native_path, NATIVE_SHA)
    torch_utils = checked(torch_utils_path, TORCH_UTILS_SHA)
    loss = checked(loss_path, LOSS_SHA)
    native_pins = literal(sources["scripts/quality_focal_r61.py"], "NATIVE_SOURCE_HASHES")
    require(native_pins["engine/trainer.py"] == NATIVE_SHA and native_pins["utils/loss.py"] == LOSS_SHA,
            "Prepared runner's native trainer/loss pins differ")
    recipe, budget = prepared_recipe(root, sources)
    facts = native_facts(native)
    extra_facts = checkpoint_and_criterion_facts(torch_utils, loss, sources, recipe)
    original = budget["optimizer_batch_indices"]
    independent = independent_schedule(recipe, budget)
    require(independent == original, "Independent rational recurrence differs from prepared complete schedule")
    require((budget["batches"], budget["steps"], budget["images"], budget["warmup_batches"]) == (7200, 463, 28400, 108),
            "Prepared fixed budget differs")
    boundary = budget["batches_per_epoch"]
    reset = reset_schedule(recipe, budget, boundary)
    epoch1 = [i for i in original if i < boundary]
    epoch2 = [i for i in original if boundary <= i < 2 * boundary]
    reset_epoch2 = [i for i in reset if boundary <= i < 2 * boundary]
    require((boundary, epoch1[-1], epoch2, reset_epoch2) == (36, 34, [41, 49, 58, 68], [36, 43, 51, 60, 71]),
            "Boundary regression fixture differs")
    require(len(original) == len(reset) == 463 and original[-1] == 7198 and reset[-1] == 7187,
            "Equal-count, different-cadence counterexample differs")
    require([accumulation(recipe, 108, i) for i in (18, 54, 90)] == [4, 8, 14], "Warmup tie rounding differs")
    require(recipe["amp"] is False and recipe["resume"] is False, "Prepared precision/start mode differs")
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["optimizer_update_ordinal_1based", "uninterrupted_batch_index_0based",
                     "reset_after_epoch1_batch_index_0based", "same_batch_index"])
    for ordinal, (left, right) in enumerate(zip(original, reset, strict=True), 1):
        writer.writerow([ordinal, left, right, int(left == right)])
    cadence = stream.getvalue().encode()
    pending = list(range(epoch1[-1] + 1, boundary))
    photos = budget["images"] // budget["epochs"]
    pending_images = sum(min(recipe["batch"], photos - i * recipe["batch"]) for i in pending)
    report = {
        "schema": "training-boundary-r123-v1", "status": "source_derived_arithmetic_checks_passed",
        "scope": "Prepared R121 recipe and pinned native control flow; hypothetical single epoch-one restart.",
        "provenance": {"prepared_repository_anchor": ANCHOR, "profile": "r121-seed47", "input_sha256": INPUTS,
                       "native_trainer_sha256": NATIVE_SHA, "native_version": "8.4.182",
                       "native_source_url": f"https://github.com/ultralytics/ultralytics/blob/{NATIVE_COMMIT}/ultralytics/engine/trainer.py",
                       "additional_native_sources": {
                           "utils/torch_utils.py": {"sha256": TORCH_UTILS_SHA,
                               "source_url": "https://github.com/ultralytics/ultralytics/blob/v8.4.182/ultralytics/utils/torch_utils.py",
                               "was_in_prepared_runner_four_file_runtime_pin_set": False},
                           "utils/loss.py": {"sha256": LOSS_SHA,
                               "source_url": f"https://github.com/ultralytics/ultralytics/blob/{NATIVE_COMMIT}/ultralytics/utils/loss.py",
                               "was_in_prepared_runner_four_file_runtime_pin_set": True}},
                       "auditor_sha256": digest(Path(__file__).read_bytes())},
        "index_contract": "Batch indices are zero-based global indices; epochs and update ordinals are one-based.",
        "prepared_recipe": recipe,
        "uninterrupted_budget": {k: v for k, v in budget.items() if k != "optimizer_batch_indices"},
        "native_source_facts": facts,
        "additional_state_facts": extra_facts,
        "precision": {"prepared_amp_setting": recipe["amp"], "native_autocast_enabled_under_recipe": False,
                      "native_grad_scaler_enabled_under_recipe": False,
                      "actual_returned_runtime_precision_verified_by_this_audit": False},
        "epoch_one_boundary": {"completed_batches": boundary, "completed_images": photos,
                               "optimizer_updates": len(epoch1), "optimizer_batch_indices": epoch1,
                               "last_optimizer_batch_index": epoch1[-1], "next_batch_index": boundary,
                               "accumulation_threshold_at_last_batch": accumulation(recipe, 108, boundary - 1),
                               "backward_batches_after_last_update": pending, "images_in_those_batches": pending_images,
                               "numerical_gradient_values_or_nonzero_gradients_measured": False,
                               "interpretation": "Batch 35 backpropagates after the last update at 34. With no epoch-end flush/clear on the ordinary path, its contribution remains pending across the epoch boundary."},
        "hypothetical_restart": {"assumption": "One restart after batch 35; preserve recipe, absolute epoch/batch indices and all other cadence rules, but reset native local last_opt_step to -1.",
                                 "is_observation_of_pr200_or_5b321ba": False,
                                 "native_startup_also_clears_pending_gradients": True,
                                 "uninterrupted_epoch_two_update_indices": epoch2,
                                 "reset_epoch_two_update_indices": reset_epoch2,
                                 "uninterrupted_total_updates": len(original), "reset_total_updates": len(reset),
                                 "uninterrupted_last_update_index": original[-1], "reset_last_update_index": reset[-1],
                                 "equal_update_ordinals": sum(a == b for a, b in zip(original, reset, strict=True)),
                                 "different_update_ordinals": sum(a != b for a, b in zip(original, reset, strict=True)),
                                 "first_different_update_ordinal": next(i for i, (a, b) in enumerate(zip(original, reset, strict=True), 1) if a != b),
                                 "conclusion": "Equal totals of 463 updates do not establish equal optimizer cadence. Preserving cadence alone also cannot establish preserved pending numerical gradients."},
        "verification": {"prepared_recipe_matches_frozen_protocol": True,
                         "all7200_batches_checked_by_independent_rational_pending_counter": True,
                         "complete463_update_sequence_matches_frozen_protocol": True,
                         "warmup_halfway_ties_checked": {"18": 4, "54": 8, "90": 14},
                         "actual_model_loads": 0, "actual_model_forwards": 0, "actual_model_backwards": 0,
                         "actual_optimizer_updates": 0, "actual_input_tensor_comparisons": 0,
                         "actual_interruption_equivalence_tested": False},
        "cadence_csv": {"file": "optimizer-cadence.csv", "sha256": digest(cadence), "rows": len(original)},
        "limits": ["Unavailable execution source 5b321ba and its repair, checkpoint payloads and restore code are not audited.",
                   "This arithmetic does not prove that the returned run reset its update clock, lost gradients or used ordinary native checkpoint restoration.",
                   "No image tensors, model/optimizer tensors, losses or RNG states are executed or compared.",
                   "AMP is disabled in the prepared recipe; this does not authenticate the missing runtime implementation.",
                   "A faithful interruption test must retain epochs=200; shortening that setting changes warmup and learning-rate schedules."],
    }
    readme = """# R123 source-derived epoch-one boundary audit

This standard-library CPU audit checks the frozen R121 recipe and the exact pinned
Ultralytics trainer bytes. It performs no training, image processing or numerical
gradient comparison. It does not diagnose PR200 or authenticate unavailable source
`5b321ba` or its checkpoint repair.

After the first 36 batches, the uninterrupted schedule has made 13 optimizer
updates, most recently at zero-based global batch 34. The two-image batch 35 has
backpropagated after that update. Its gradient contribution remains pending on the
ordinary training path; numerical gradient values/nonzero status are not measured.
The next uninterrupted updates are 41, 49, 58, 68. A hypothetical restart preserving
the absolute batch clock but resetting `last_opt_step=-1` updates at 36, 43, 51, 60, 71.
Both complete schedules have 463 updates, despite 450 differing update ordinals.
Thus the aggregate update count does not verify continuation. The prepared recipe
has `amp=False`, so its native autocast and GradScaler are disabled.

The native save path stores `model=None` and a half-precision EMA snapshot.
However, `utils/torch_utils.py:convert_optimizer_state_dict_to_fp16` expressly
excludes `step`, `exp_avg`, `exp_avg_sq` and `square_avg` from conversion. Ordinary
AdamW moments therefore stay FP32; the helper name alone does not support a claim
that they are rounded to FP16. The exact helper SHA256 and source path are in the
JSON; this helper was not in the prepared runner's four-file runtime pin set.

One additional state is the QFL criterion's native branch schedule. A fresh
`E2ELoss` starts with `updates=0` and one-to-many gain 0.8. After epoch 1 the pinned
native update makes `updates=1` and gain approximately 0.7964824121 for the configured
200 epochs. Native resume reconstructs this position. Replacing that criterion
with a fresh QFL wrapper afterward would reset it unless the count/gains are also
restored. This is a state requirement to inspect in the missing helper, not an
observed failure of that helper. No loss or tensor computation is performed.

`boundary-audit.json` records source hashes, located native statements, the recipe,
arithmetic checks and limits. `optimizer-cadence.csv` contains all 463 update
positions for both the uninterrupted schedule and the stated counterfactual.
The check uses the prepared budget function and an independent rational-arithmetic
pending-batch counter; both must reproduce the complete frozen protocol schedule.

To reproduce, obtain `ultralytics/engine/trainer.py` from the exact native commit
linked in the JSON. The script rejects any different SHA256. Run from this repository:

```bash
python scripts/audit_training_boundary_r123.py --native-trainer /path/to/ultralytics/engine/trainer.py --native-torch-utils /path/to/ultralytics/utils/torch_utils.py --native-loss /path/to/ultralytics/utils/loss.py
python scripts/audit_training_boundary_r123.py --native-trainer /path/to/ultralytics/engine/trainer.py --native-torch-utils /path/to/ultralytics/utils/torch_utils.py --native-loss /path/to/ultralytics/utils/loss.py --check
```

Keep `epochs=200` for a later short continuation rehearsal and stop through an
explicit diagnostic boundary. Setting `epochs=2` changes the training schedule.
"""
    return {"boundary-audit.json": (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(),
            "optimizer-cadence.csv": cadence, "README.md": readme.encode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--native-trainer", type=Path, required=True)
    parser.add_argument("--native-torch-utils", type=Path, required=True)
    parser.add_argument("--native-loss", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true", help="Verify deterministic bytes of existing artifacts.")
    args = parser.parse_args()
    output = args.output or args.root / OUTPUT
    artifacts = build(args.root, args.native_trainer, args.native_torch_utils, args.native_loss)
    if args.check:
        for name, data in artifacts.items():
            require((output / name).read_bytes() == data, "Generated artifact differs: " + name)
    else:
        output.mkdir(parents=True, exist_ok=True)
        for name, data in artifacts.items():
            (output / name).write_bytes(data)
    print(json.dumps({"status": "verified" if args.check else "written", "source_derived_only": True,
                      "actual_model_calls": 0, "files": sorted(artifacts)}))


if __name__ == "__main__":
    main()
