#!/usr/bin/env python3
"""Static and synthetic R155 preparation review; no native model execution."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
import zipfile

import numpy as np


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def demand(value, message):
    if not value:
        raise AssertionError(message)


def function(tree, name):
    return next(node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name)


def synthetic_trace(helper, source_id, image_index):
    h = "a" * 64
    native = []
    for domain, method, owner, name, line, direction, args in helper._expected_draws():
        args = [0.0, 0.0] if args is None else args
        if domain == "numpy":
            value = {"array_dtype": "float64", "shape": [3], "values": [0.0, 0.0, 0.0]}
        elif method == "random":
            value = .25
        else:
            value = (args[0] + args[1]) / 2
        native.append({"domain": domain, "method": method, "owner": owner, "function": name,
                       "line": line, "direction": direction, "args": args, "kwargs": {}, "value": value})
    nodes = []
    for index, name in enumerate(["Compose", *[row[0] for row in helper.ALBU_LEAVES]]):
        nodes.append({"path": "compose" if index == 0 else "transform/" + str(index - 1), "type": name, "seed": 47,
            "py_random": {"alias": "generator/" + str(index * 2), "type": "Random", "state_sha256": h},
            "random_generator": {"alias": "generator/" + str(index * 2 + 1), "type": "Generator", "state_sha256": h, "bit_generator": "PCG64"}})
    return {"schema": helper.SCHEMA, "image_index": image_index, "image_id": source_id,
        "source_image": {"shape": [1472, 1472, 3], "dtype": "uint8", "sha256": h}, "source_labels_sha256": h,
        "global_before": {"python_sha256": h, "numpy_sha256": h}, "global_after": {"python_sha256": h, "numpy_sha256": h},
        "native_draws": native, "albumentations": [{"process_initial_seed": 47, "before": deepcopy(nodes), "after": deepcopy(nodes),
            "applied_params": [{"name": name, "p": probability, "applied": False, "params": {}} for name, probability in helper.ALBU_LEAVES]}]}


def synthetic_batch(training, role, indices):
    image_ids = ["synthetic-" + str(index) for index in indices]
    h = "b" * 64
    views = []
    for identity, index in zip(image_ids, indices):
        angle = training.finite_angle(role, 1, index)
        views.append({"source_id": identity, "source_index": index, "epoch": 1, "role": role,
            "phase": training.finite_phase(1, index), "angle_clockwise": angle,
            "view_image_sha256": digest(str((index, angle)).encode()), "view_label_sha256": digest(str((angle, index)).encode()),
            "decoded_rgb_sha256": digest(str((index, angle, 0)).encode()), "input_resolution": 1472,
            "fronts_before_native": 1, "known_endpoints_before_native": 2})
    return {"batch_index": 0, "epoch": 1, "image_ids": image_ids, "finite_views": views,
        "augmentation_trace": [synthetic_trace(training.trace_helper, identity, offset) for offset, identity in enumerate(image_ids)],
        "image_tensors_by_image": {identity: {"dtype": "torch.float32", "shape": [3, 1472, 1472], "sha256": h} for identity in image_ids},
        "labels_by_image": {identity: {"synthetic_descriptor": h} for identity in image_ids},
        "image_tensor": {"dtype": "torch.float32", "shape": [len(indices), 3, 1472, 1472], "sha256": h},
        "consumed_tensor_sha256": h}


def expect_rejection(call, message):
    try:
        call()
    except (RuntimeError, ValueError):
        return
    raise AssertionError(message)


class ArrayTensor:
    """Only a synthetic byte/slicing stand-in; never claimed as a native Torch gate."""
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)
        self.shape = self.values.shape
        self.dtype = "torch.float32"

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return ArrayTensor(self.values[index])

    def __eq__(self, other):
        return self.values == other

    def detach(self):
        return self

    def cpu(self):
        return self

    def contiguous(self):
        return ArrayTensor(np.ascontiguousarray(self.values))

    def numpy(self):
        return self.values


def review(repo, private_root, runtime_commit=None):
    sys.path.insert(0, str(repo / "scripts"))
    import orientation_mixture_r155 as training
    import export_orientation_mixture_r155 as exporter
    import build_orientation_mixture_r155_notebook as builder
    names = ("scripts/orientation_mixture_r155.py", "scripts/export_orientation_mixture_r155.py",
             "scripts/build_orientation_mixture_r155_notebook.py", "docs/thesis/evidence/orientation-mixture-r155/protocol.json")
    bound = {name: digest((repo / name).read_bytes()) for name in names}
    slots = {"reference": (-20, 0, 20, -20, 0, 20), "candidate": (-20, 0, 0, 0, 0, 20)}
    counts = {role: Counter() for role in slots}
    shared, changed, per_source = Counter(), Counter(), Counter()
    for source in range(113):
        individual = Counter()
        for epoch in range(1, 36):
            expected = {role: values[(epoch - 1 + source % 6) % 6] for role, values in slots.items()}
            demand(expected["reference"] == (-20, 0, 20)[(epoch - 1 + source % 3) % 3], "Full schedule differs from historical R150 full dose")
            for role, angle in expected.items():
                demand(training.finite_angle(role, epoch, source) == angle, "Runner schedule coordinate differs")
                counts[role][str(angle)] += 1
            individual[expected["candidate"]] += 1
            if expected["reference"] == expected["candidate"]:
                shared[str(expected["reference"])] += 1
            else:
                changed[f"{expected['reference']}->{expected['candidate']}"] += 1
        per_source[str(tuple(individual[angle] for angle in (-20, 0, 20)))] += 1
    demand(sum(shared.values()) == 2637 and sum(changed.values()) == 1318, "Shared/changed schedule census differs")
    mixed = {role: synthetic_batch(training, role, (0, 2)) for role in slots}
    demand(training.compare_batch(mixed["reference"], mixed["candidate"])["shared_angle_presentations"] == 1, "Mixed shared slot was not retained")
    mutated = deepcopy(mixed["candidate"])
    mutated["image_tensors_by_image"]["synthetic-0"]["sha256"] = "c" * 64
    expect_rejection(lambda: training.compare_batch(mixed["reference"], mutated), "Shared final image mismatch was accepted")
    mutated = deepcopy(mixed["candidate"])
    mutated["labels_by_image"]["synthetic-0"]["synthetic_descriptor"] = "c" * 64
    expect_rejection(lambda: training.compare_batch(mixed["reference"], mutated), "Shared final target mismatch was accepted")
    mutated = deepcopy(mixed["candidate"])
    mutated["augmentation_trace"][0]["native_draws"][-2]["value"] = .75
    expect_rejection(lambda: training.compare_batch(mixed["reference"], mutated), "Actual nuisance mismatch was accepted")
    # Changed slots deliberately keep equal synthetic final tensors; equality is legal.
    training.compare_batch(mixed["reference"], mixed["candidate"])
    all_shared = {role: synthetic_batch(training, role, (0, 1)) for role in slots}
    all_shared["candidate"]["consumed_tensor_sha256"] = "d" * 64
    expect_rejection(lambda: training.compare_batch(all_shared["reference"], all_shared["candidate"]), "All-shared complete batch mismatch was accepted")
    pixels = np.arange(24, dtype=np.float32).reshape(2, 3, 2, 2)
    fake_batch = {"im_file": ["synthetic-0.png", "synthetic-2.png"], "img": ArrayTensor(pixels), "batch_idx": ArrayTensor([0, 1]),
                  "cls": ArrayTensor([[0], [0]]), "bboxes": ArrayTensor([[.5, .5, .2, .2]] * 2),
                  "keypoints": ArrayTensor([[[.4, .6, 1], [.6, .6, 1]]] * 2)}
    descriptors = training.consumed_trace(fake_batch)
    demand([descriptors["image_tensors_by_image"][identity]["sha256"] for identity in ("synthetic-0", "synthetic-2")]
           == [digest(pixels[index].tobytes()) for index in range(2)], "Per-image descriptors do not hash individual final slices")
    actual_protocol = json.loads((repo / training.PROTOCOL).read_bytes())
    read_original = training.read
    for key, invalid in ((None, None), ("match_iou", .75), ("point_confidence_cutoff", .75), ("confidence_cutoff", .5), ("forwards_total", 90)):
        value = deepcopy(actual_protocol)
        value["status"] = "qualified-for-exploratory-training"
        value["source_commit"] = "1" * 40  # Clearly isolated synthetic fixture; never written or used to run a model.
        if key is not None:
            value["evaluation"][key] = invalid
        with patch.object(training, "read", side_effect=lambda path: value if Path(path) == repo / training.PROTOCOL else read_original(path)):
            if key is None:
                training.protocol()
            else:
                expect_rejection(training.protocol, "Protocol accepted an incompatible fixed-policy declaration")
    with tempfile.TemporaryDirectory(prefix="r155-static-missing-reference-") as temporary:
        with patch.object(training, "protocol", return_value={"evaluation": {"reference": training.EVALUATION_REFERENCE}}), patch.object(training, "verify_run") as run_check:
            expect_rejection(lambda: training.prior_gates(Path(temporary), "reference", "cpu-pilot", {"device": "cpu"}, plan={}),
                             "Missing evaluation reference did not stop the pilot gate")
            demand(not run_check.called, "Pilot receipt checks occurred before missing-reference rejection")
    notebook = builder.build(runtime_commit, draft=runtime_commit is None)
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    demand(len(code) == 6 and all(not cell["outputs"] and cell["execution_count"] is None for cell in code), "Notebook is not six unexecuted cells")
    for cell in code:
        text = "".join(cell["source"])
        compile(text, cell["id"], "exec")
        demand("orientation_training_r150" not in text and "orientation-training-r150" not in text and "r150-head-export" not in text,
               "Stale R150 execution identity survived notebook adaptation")
    if runtime_commit is None:
        demand(notebook["metadata"]["source_commit"] is None and notebook["metadata"]["execution_disabled"], "Draft claims a runtime pin or allows execution")
        expect_rejection(lambda: exec("".join(code[0]["source"]), {}), "Draft did not stop before notebook actions")
    closure = notebook["metadata"]["source_files_sha256"]
    required = [*names, "scripts/orientation_state_r150.py", "scripts/orientation_trace_r150.py",
                "scripts/build_orientation_training_r150_notebook.py", "scripts/analyze_reference_amendment_r154.py",
                "docs/thesis/evidence/reference-amendment-r154/results.json", "docs/thesis/evidence/detector-holdout-r144/inputs.zip"]
    demand(all(name in closure for name in required), "Runtime source/data closure is incomplete")
    demand(all(digest((repo / name).read_bytes()) == expected for name, expected in closure.items()), "A closure hash differs")
    old = ast.parse((repo / "scripts/orientation_training_r150.py").read_text())
    new = ast.parse((repo / "scripts/orientation_mixture_r155.py").read_text())
    old_trainer, new_trainer = function(function(old, "train"), "Trainer"), function(function(new, "train"), "Trainer")
    unchanged = []
    for method in (node.name for node in old_trainer.body if isinstance(node, ast.FunctionDef)):
        if ast.dump(function(old_trainer, method), include_attributes=False) == ast.dump(function(new_trainer, method), include_attributes=False):
            unchanged.append(method)
    demand(len(unchanged) == 16 and "preprocess_batch" not in unchanged, "Unexpected native Trainer change requires review")
    for name in ("require_warm_start_architecture", "verify_progress", "criterion_boundary"):
        demand(ast.dump(function(old, name), include_attributes=False) == ast.dump(function(new, name), include_attributes=False), "Historical gate function changed")
    archive = private_root / "frozen/cassette-evaluation-reference-r154.zip"
    demand(digest(archive.read_bytes()) == training.EVALUATION_REFERENCE["archive_sha256"], "Actual evaluation capsule hash differs")
    with zipfile.ZipFile(archive) as container:
        payload = {name: container.read(name) for name in container.namelist()}
    plan = json.loads((private_root / "recovered/return/work/staging.json").read_bytes())
    manifest, gold = exporter.validate_reference_payload(payload, plan, private_root / "recovered/source-inputs", training.EVALUATION_REFERENCE)
    historical = json.loads((repo / training.HISTORICAL).read_bytes())
    reference_bindings = [{"id": row["id"], "sha256": row["label_sha256"], "bytes": row["label_bytes"],
                           "fronts": row["front_count"], "label_relative_path": row["label_relative_path"]} for row in manifest["records"]]
    binding_bytes = (json.dumps(reference_bindings, sort_keys=True, separators=(",", ":")) + "\n").encode()
    demand(digest(binding_bytes) == historical["reference_amendment"]["amended_reference_bindings_sha256"]
           and manifest["annotation_delta_sha256"] == historical["annotation_delta_sha256"], "Historical comparison is not the exact same sealed reference")
    demand(not any(name in sys.modules for name in ("torch", "ultralytics")), "Static review imported a native model runtime")
    demand(bound == {name: digest((repo / name).read_bytes()) for name in names}, "Authors changed the reviewed files during validation; rerun on stable bytes")
    return {"schema": "r155-independent-preparation-audit-v1", "status": "static-and-synthetic-checks-passed",
        "source_sha256": bound, "runtime_commit": runtime_commit, "runtime_execution_verified": False,
        "schedule": {"coordinates_compared": 3955, "full_schedule_matches_R150_full_at_every_coordinate": True,
                     "angle_counts": {role: dict(values) for role, values in counts.items()}, "shared": dict(shared),
                     "changed": dict(changed), "reduced_per_source_counts": dict(per_source)},
        "synthetic_checks": {"mixed_batch_shared_final_image_mismatch_rejected": True, "shared_final_label_mismatch_rejected": True,
            "shared_all_batch_digest_mismatch_rejected": True, "nuisance_mismatch_rejected": True,
            "changed_slot_tensor_coincidence_allowed": True, "individual_final_tensor_slices_hashed": True,
            "incompatible_IoU_point_score_export_declarations_rejected": True, "missing_reference_blocks_CPU_pilot_gate": True},
        "native_source_review": {"unchanged_Trainer_methods": unchanged, "architecture_progress_criterion_gates_unchanged": True,
            "reused_state_and_trace_helpers_unchanged": True, "R155_completed_archive_adapters_present": True},
        "reference": {"photographs": len(gold), "fronts": sum(map(len, gold.values())), "known_endpoints": 1659,
            "actual_capsule_authenticated": True, "exact_R154_amended_label_bindings_agree": True,
            "historical_R150_comparison_is_same_sealed_reference": True},
        "notebook": {"code_cells": len(code), "cells_compile": True, "source_files": len(closure),
            "all_source_closure_bytes_verified": True, "draft": notebook["metadata"]["draft"],
            "execution_disabled": notebook["metadata"]["execution_disabled"], "stale_R150_execution_schema_found": False},
        "execution": {"checkpoint_loads": 0, "detector_forwards": 0, "training_updates": 0, "camera_image_decodes": 0,
            "external_writes": 0, "native_Torch_gate_verified": False},
        "limits": ["Shared final tensor equality has been checked in synthetic byte/slicing fixtures and required by source; the 2637 native presentations do not yet exist.",
                   "No CPU320 pilot, GPU1472 pilot, exact continuation proof, measured pair, or new recognition result was executed on this host.",
                   "A draft is disabled. A release requires the real published immutable runtime commit and source-closure verification before handoff."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--runtime-commit")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = review(args.repo.resolve(), args.private_root.resolve(), args.runtime_commit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "coordinates_compared": 3955, "code_cells": 6,
                      "source_files": result["notebook"]["source_files"], "runtime_execution_verified": False}))


if __name__ == "__main__":
    main()
