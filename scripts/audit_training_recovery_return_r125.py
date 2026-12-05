#!/usr/bin/env python3
"""Check the fixed public PR203 CPU receipt; do not replay private execution."""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import warnings
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT / "docs/thesis/evidence/training-recovery-r124"
OUTPUT = ROOT / "docs/thesis/evidence/training-recovery-return-r125/public-audit"
HEAD = "385d5565cf814e620127f9784a79b63a89368971"
ZIP_NAME = "R124-epoch2-receipt.zip"
ZIP_SHA = "708e0cbe14a9f9286c7abdf69075a12056b2c4d130fa2058877ec6c54867057d"
ADAPTER = ROOT / "scripts/resume_augmentation_seed_r124.py"
ADAPTER_SHA = "71a03c1936c30ffea6bed59ce2cfb3312156da3b650de005c08da283becc064d"
PROTOCOL = ROOT / "docs/thesis/evidence/training-seed-r121/protocol.json"
PROTOCOL_SHA = "74281923e8f8f8ef2e64fa62c2c15594e7dcbdaf94fd9e30015d181833cd08eb"
MEMBERS = {
    "R124-epoch2-receipt.md": (5142, "0a17e0790351a712af737a77b9dabbf3caba559a767ec1a4b7b7bfe12eb6032f"),
    "R124-epoch2-receipt.json": (14579, "a06f7ba342a542568d5d23838c89ef23299832445b2df98f29837c1054c206a6"),
    "seed-marker-repair.diff": (2310, "159a5b83489947cba3e63b8e90b506abf686464c535acc2b6ed9478985db6d75"),
    "native-wrapper-compat.json": (1062, "66135d338cab8a5bc24ea09a196bb5091926579558c06956bc32ea5a8f742178"),
}
COMPONENTS = {
    "accumulate", "compose_seed", "criterion", "ema_count", "ema_tensors",
    "gradient_present", "gradients", "model_buffers", "model_parameters",
    "optimizer", "optimizer_cursor", "process_initial_seed", "rng_aliases",
    "rng_augmentation", "rng_cuda", "rng_loaders", "rng_np", "rng_py",
    "rng_torch", "scaler", "scheduler",
}
ROLES = {"continuous", "repaired"}
HASH_PATTERN = re.compile("[0-9a-f]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def strict_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "Duplicate JSON key: " + key)
            result[key] = value
        return result

    def invalid(value):
        raise ValueError("Non-finite JSON constant: " + value)
    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)


def checked_hash(value, context):
    require(isinstance(value, str) and HASH_PATTERN.fullmatch(value),
            "Invalid SHA256: " + context)


def archive_members(data):
    with ZipFile(io.BytesIO(data)) as archive:
        require(sorted(archive.namelist()) == sorted(MEMBERS),
                "ZIP membership differs, including possible duplicate names")
        require(all(not item.is_dir() and item.file_size <= 65536
                    for item in archive.infolist()), "Unexpected ZIP member type/size")
        require(archive.testzip() is None, "ZIP CRC failure")
        return {name: archive.read(name) for name in MEMBERS}


def inspect_repair(diff, adapter):
    """Parse the published added tail and adapter; never execute either."""
    added = "\n".join(line[1:] for line in diff.decode().splitlines()
                      if line.startswith("+") and not line.startswith("+++"))
    tree = ast.parse("def added_rng_write(t, r):\n" + added)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    require(set(functions) == {"added_rng_write", "training_compose"}, "Repair function inventory differs")
    tail = functions["added_rng_write"]
    callbacks = [node for node in tail.body if isinstance(node, ast.FunctionDef)
                 and node.name == "restore_positions"]
    require(len(callbacks) == 1, "Repair state callback missing")
    reacquisition = [node for node in ast.walk(callbacks[0])
                     if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                     and node.func.id == "aug_rngs"]
    require(len(reacquisition) == 1, "Generators are not reacquired inside the state callback")
    calls = [node for node in ast.walk(tail) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "restore_compose_rng"]
    require(len(calls) == 1 and len(calls[0].args) == 2
            and isinstance(calls[0].args[1], ast.Name) and calls[0].args[1].id == "restore_positions",
            "Repair does not pass the saved-position callback to the adapter")
    seeds = [node.value for node in tail.body if isinstance(node, ast.Assign)
             and any(isinstance(target, ast.Name) and target.id == "seed" for target in node.targets)]
    expected_seed = ast.parse("torch.Generator(device='cpu').set_state(r['torch']).initial_seed()", mode="eval").body
    require(len(seeds) == 1 and ast.dump(seeds[0], include_attributes=False) ==
            ast.dump(expected_seed, include_attributes=False), "Captured-state seed reader differs")
    adapter_fn = next(node for node in ast.parse(adapter).body
                      if isinstance(node, ast.FunctionDef) and node.name == "restore_compose_rng")
    direct_calls = [node.value.func.id for node in adapter_fn.body
                    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)]
    require(direct_calls.count("setter") == direct_calls.count("restore_saved_rng") == 1
            and direct_calls.index("setter") < direct_calls.index("restore_saved_rng"),
            "Adapter no longer seeds before restoring positions")
    return {
        "added_diff_tail_parses": True,
        "generators_reacquired_inside_restore_callback": True,
        "seed_read_from_saved_cpu_generator_state": True,
        "adapter_initializes_seed_before_state_callback": True,
        "scope": "Public diff and adapter syntax/content only; the private base helper is absent.",
        "patch_applied_to_private_helper": False, "private_helper_hash_recomputed": False,
    }


def validate_receipt(receipt, compatibility, protocol):
    require(receipt["schema"] == "r124-same-label-epoch2-v1", "Receipt schema differs")
    require(receipt["source_revision"] == "5b321bace510f3602e038eaf0d0717edac125ded",
            "Reported source identity differs")
    require(receipt["recipe"] == protocol["recipe"], "Reported recipe differs from frozen R121")
    require(receipt["initializer"] == protocol["initializers"]["reference"],
            "Reported initializer differs from frozen R121")
    runtime = receipt["runtime"]
    require(runtime["device"] == "cpu" and runtime["cuda"] is None
            and runtime["cudnn"] is None and runtime["gpu"] is None
            and runtime["torch"] == "2.10.0+cpu", "CPU execution scope differs")
    require(receipt["recipe"]["amp"] is False, "AMP-disabled scope differs")
    require(runtime["albumentations"] == "2.0.8" and runtime["albucore"] == "0.0.24",
            "Reported augmentation versions differ")
    for key, value in receipt["sha256"].items():
        checked_hash(value, key)
    for key in ("shared_checkpoint_sha256", "staging_sha256", "reference_label_release_sha256"):
        checked_hash(receipt[key], key)

    work = receipt["work"]
    require(set(work) == {"continuous_epoch2_batches", "prior_failed_attempt_batches",
                         "repaired_epoch2_batches", "shared_batches", "total_train_batches"}
            and all(type(value) is int for value in work.values()), "Invalid work ledger")
    require(all(work[key] == 36 for key in work if key != "total_train_batches")
            and work["total_train_batches"] == 108, "Reported work counts differ")
    require(work["shared_batches"] + work["continuous_epoch2_batches"]
            + work["repaired_epoch2_batches"] == work["total_train_batches"],
            "Comparison work sum differs")
    inputs = receipt["input"]
    require(type(inputs["records_compared"]) is int and inputs["records_compared"] == 72
            and type(inputs["independent_post_boundary_records"]) is int
            and inputs["independent_post_boundary_records"] == 36,
            "Shared and independent input counts differ")
    require(inputs["records_compared"] == work["shared_batches"]
            + inputs["independent_post_boundary_records"], "Input count decomposition differs")
    require(set(inputs["field_mismatches"]) == {"batch_index", "consumed_tensor_sha256",
            "epoch", "image_ids", "image_tensor", "labels_by_image"}
            and all(type(value) is int and value == 0 for value in inputs["field_mismatches"].values())
            and type(inputs["whole_record_mismatches"]) is int and inputs["whole_record_mismatches"] == 0
            and inputs["first_mismatch"] is None, "Reported input equality is inconsistent")
    require(set(inputs["sha256"]) == ROLES, "Trace hash roles differ")
    for role, value in inputs["sha256"].items():
        checked_hash(value, role + " trace")
    require(len(set(inputs["sha256"].values())) == 1, "Reported identical trace hashes differ")

    updates = [index for index in protocol["per_arm_budget"]["optimizer_batch_indices"] if 36 <= index < 72]
    require(updates == [41, 49, 58, 68], "Frozen epoch-2 cadence differs")
    measured = receipt["measurements"]
    require(set(measured["epoch2_optimizer_update_batches"]) == ROLES
            and all(value == updates for value in measured["epoch2_optimizer_update_batches"].values()),
            "Reported epoch-2 update indices differ")
    phases = ["epoch1-boundary", "first-resumed-batch-pre-forward"]
    for index in updates:
        phases.extend(["pre-update-" + str(index), "post-update-" + str(index)])
    phases.append("epoch2-boundary")
    matrix = measured["equal_by_comparison"]
    require(set(matrix) == set(phases) and len(matrix) == 11, "State comparison phases differ")
    for phase, fields in matrix.items():
        require(set(fields) == COMPONENTS and all(type(value) is bool and value for value in fields.values()),
                "Reported phase equality differs: " + phase)
    require(measured["first_difference"] is None and measured["difference_components_by_phase"] == {},
            "Reported first state difference contradicts equality matrix")
    require(set(measured["pending_gradient_count_epoch1"]) == ROLES and
            all(type(value) is int and value == 498
                for value in measured["pending_gradient_count_epoch1"].values()),
            "Boundary non-None gradient tensor counts differ")

    first = receipt["first_native_call"]
    for role in ROLES:
        require(first[role]["reseed_calls"] == [], "First repaired/control call reports reseeding")
        for phase in ("before", "after"):
            state = first[role][phase]
            require(state["compose_seed"] == state["process_initial_seed"] == 47,
                    "Training process/marker seed differs")
            checked_hash(state["rng_aliases"], "first native aliases")
            checked_hash(state["rng_augmentation"], "first native positions")
    for phase in ("before", "after"):
        require(first[phase + "_equal"] is True and first["continuous"][phase] == first["repaired"][phase],
                "First native call equality claim differs")
    require(receipt["seed_restore"]["order"] == ["initialize_seed_marker", "restore_saved_generator_states"]
            and receipt["seed_restore"]["compose_seed_marker"]
            == receipt["seed_restore"]["process_initial_seed"] == 47
            and receipt["seed_restore"]["full_checkpoint_continuity_certified"] is False,
            "Adapter receipt scope/order differs")

    require(compatibility == receipt["supplemental_native_wrapper_control"],
            "Separate native-wrapper control differs from receipt copy")
    roles = compatibility["role"]
    require(set(roles) == {"continuous", "legacy", "repaired"}, "Supplemental roles differ")
    seed = 530102781
    for role, row in roles.items():
        checked_hash(row["pixels_sha256"], role + " supplemental pixels")
        checked_hash(row["private_rng_sha256"], role + " supplemental private RNG")
        require(row["after_marker"] == seed and
                row["before_marker"] == (None if role == "legacy" else seed) and
                row["reseeds"] == ([seed] if role == "legacy" else []),
                "Supplemental reseeding ledger differs")
    require(len({row["pixels_sha256"] for row in roles.values()}) == 1,
            "Supplemental first-call pixels are not identical")
    require(roles["continuous"]["private_rng_sha256"] == roles["repaired"]["private_rng_sha256"]
            != roles["legacy"]["private_rng_sha256"], "Supplemental private-state comparison differs")
    return phases


def malformed_checks(receipt, compatibility, protocol, members):
    cases = []

    def rejects(name, operation):
        try:
            operation()
        except ValueError:
            cases.append(name)
        else:
            raise AssertionError("Malformed fixture accepted: " + name)

    def alter(path, value):
        changed = copy.deepcopy(receipt)
        target = changed
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        validate_receipt(changed, compatibility, protocol)

    for name, path, value in (
        ("incorrect independent-record count", ("input", "independent_post_boundary_records"), 72),
        ("incorrect total comparison work", ("work", "total_train_batches"), 144),
        ("boolean used as a batch count", ("work", "shared_batches"), True),
        ("missing state-comparison phase", ("measurements", "equal_by_comparison"),
         {key: value for key, value in receipt["measurements"]["equal_by_comparison"].items()
          if key != "epoch2-boundary"}),
        ("false reported parameter equality", ("measurements", "equal_by_comparison",
         "post-update-41", "model_parameters"), False),
        ("non-boolean equality cell", ("measurements", "equal_by_comparison",
         "post-update-41", "model_parameters"), 1),
        ("altered optimizer cadence", ("measurements", "epoch2_optimizer_update_batches",
         "repaired"), [36, 49, 58, 68]),
        ("GPU claim in CPU receipt", ("runtime", "device"), "cuda"),
        ("contradictory trace hash", ("input", "sha256", "repaired"), "0" * 64),
    ):
        rejects(name, lambda p=path, v=value: alter(p, v))
    changed = copy.deepcopy(compatibility)
    changed["role"]["legacy"]["pixels_sha256"] = "0" * 64
    changed_receipt = copy.deepcopy(receipt)
    changed_receipt["supplemental_native_wrapper_control"] = changed
    rejects("incorrect same-pixel negative-control interpretation",
            lambda: validate_receipt(changed_receipt, changed, protocol))
    buffer = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with ZipFile(buffer, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, data)
            archive.writestr("R124-epoch2-receipt.json", members["R124-epoch2-receipt.json"])
    rejects("duplicate ZIP member", lambda: archive_members(buffer.getvalue()))
    rejects("duplicate JSON key", lambda: strict_json(b'{"seed":47,"seed":47}'))
    return {"scope": "Malformed software inputs only; no model experiment.",
            "cases_rejected": len(cases), "failed": 0, "cases": cases}


def build():
    data = (HANDOFF / ZIP_NAME).read_bytes()
    require(len(data) == 7472 and sha(data) == ZIP_SHA, "Published ZIP identity differs")
    members = archive_members(data)
    for name, value in members.items():
        require((len(value), sha(value)) == MEMBERS[name], "Published member identity differs: " + name)
    require((HANDOFF / "R124-epoch2-receipt.md").read_bytes() == members["R124-epoch2-receipt.md"],
            "External Markdown differs from archive copy")
    adapter, protocol_bytes = ADAPTER.read_bytes(), PROTOCOL.read_bytes()
    require(sha(adapter) == ADAPTER_SHA, "Published PR203 adapter differs")
    require(sha(protocol_bytes) == PROTOCOL_SHA, "Frozen R121 protocol bytes differ")
    protocol = strict_json(protocol_bytes)
    receipt = strict_json(members["R124-epoch2-receipt.json"])
    compatibility = strict_json(members["native-wrapper-compat.json"])
    require(receipt["sha256"]["adapter_PR203"] == sha(adapter)
            and receipt["sha256"]["repair_diff"] == sha(members["seed-marker-repair.diff"]),
            "Receipt adapter/diff hash binding differs")
    phases = validate_receipt(receipt, compatibility, protocol)
    repair = inspect_repair(members["seed-marker-repair.diff"], adapter)
    software_checks = malformed_checks(receipt, compatibility, protocol, members)
    report = {
        "schema": "training-recovery-return-r125-public-audit-v1",
        "status": "public_receipt_consistency_passed_execution_not_independently_replayed",
        "source_handoff": {"pull_request": 203, "head_commit": HEAD,
            "zip_path": str((HANDOFF / ZIP_NAME).relative_to(ROOT)),
            "bytes": len(data), "sha256": sha(data), "crc_check_passed": True,
            "members": {name: {"bytes": len(value), "sha256": sha(value)} for name, value in members.items()},
            "external_markdown_exactly_matches_archive": True,
            "archive_contains_separate_manifest": False},
        "checked_public_bindings": {"adapter_sha256": sha(adapter),
            "repair_diff_sha256": sha(members["seed-marker-repair.diff"]),
            "frozen_r121_protocol_sha256": sha(protocol_bytes),
            "reported_recipe_and_initializer_match_frozen_protocol": True},
        "reported_execution_scope": {
            "runtime": receipt["runtime"], "recipe": receipt["recipe"],
            "capture_phase": receipt["capture_phase"],
            "reference_labels_only": True, "restored_in_fresh_process": "Reported in Markdown.",
            "input_records_compared": 72, "shared_prefix_records": 36,
            "independent_post_boundary_input_pairs": 36,
            "comparison_training_batches": 108, "separate_initial_attempt_training_batches": 36,
            "known_total_training_batches_including_initial_attempt": 144,
            "setup_and_validation_excluded_from_training_batch_counts": True,
            "inputs": receipt["input"], "first_native_call": receipt["first_native_call"],
            "state_comparison_phases": phases, "state_comparison_phase_count": 11,
            "reported_components_per_phase": len(COMPONENTS),
            "reported_state_comparisons_all_true": True,
            "components_not_exercised": {"rng_cuda": "CPU placeholders compare equal; not a CUDA RNG test.",
                                         "scaler": "AMP disabled; no AMP continuation claim."},
            "pending_non_none_gradient_tensors_at_epoch1_boundary_per_path": 498,
            "epoch2_update_indices_each_path": [41, 49, 58, 68],
            "scope_of_state_claim": "Producer reports equality at 11 observed phases, not every instruction or an independent rerun here."},
        "supplemental_native_wrapper_control": {
            "scope": "Separate one-image native-wrapper control; no model training.",
            "training_process_seed": 47, "supplemental_process_seed": 530102781,
            "legacy_first_call_reseeds": 1, "repaired_first_call_reseeds": 0,
            "all_three_first_call_pixel_hashes_equal": True,
            "legacy_private_rng_differs": True, "repaired_private_rng_matches_continuous": True,
            "source_records": compatibility,
            "interpretation": "A private-state failure control, not an observed first-call pixel failure or legacy training branch."},
        "public_repair_inspection": repair,
        "evidence_boundary": {
            "producer_hash_claims": receipt["sha256"],
            "publicly_recomputed_producer_hashes": ["adapter_PR203", "repair_diff"],
            "raw_input_trace_files_included": False,
            "per_phase_numerical_state_digest_records_included": False,
            "full_harness_driver_helper_or_checkpoint_included": False,
            "independent_input_trace_replay": False, "independent_training_state_replay": False,
            "limits": [
                "The ZIP contains four summary/diff files. Its byte integrity and internal consistency are independently checked.",
                "The reported trace hashes cannot be recomputed without the original trace payloads.",
                "The 11-phase state matrix contains booleans, not the per-phase numerical digest records or original tensors.",
                "Private source, checkpoint, staging and label hashes remain identity claims until their bytes are supplied.",
                "The CPU receipt supplies no CUDA, GPU-kernel or historical T4 continuation result.",
                "No complete seed-47 training pair, recognition result or model promotion is established.",
                "The adapter's full_checkpoint_continuity_certified=false describes adapter scope; the separate CPU state comparisons are producer-reported results."],
        },
        "software_validation": software_checks,
        "audit_execution_scope": {"model_loads": 0, "model_forwards": 0, "training_updates": 0,
            "network_calls": 0, "original_handoff_modified": False,
            "auditor_sha256": sha(Path(__file__).read_bytes())},
    }
    readme = """# R125 public CPU receipt audit

The exact 7,472-byte PR203 archive passes its pinned SHA-256, four-member
inventory, member hashes and CRC checks. Its Markdown copy matches the separate
repository receipt. The published adapter and included repair diff match the
receipt's hashes, and the reported recipe/initializer match frozen R121.

This is a public-receipt consistency audit. It does not independently repeat the
private training experiment. The archive contains aggregate JSON, Markdown, a
repair diff and a one-image native-wrapper control. It contains no original
input traces, per-phase numerical state-digest records, complete harness/helper
or checkpoint.

The producer reports 72 matching input records: 36 shared prefix records and
36 independently processed epoch-2 pairs. The comparison used 108 training
batches. A separate unsuccessful instrumentation attempt used another 36,
making 144 known training batches overall; setup and validation are excluded.
The 11-phase equality matrix and update indices 41, 49, 58 and 68 are internally
consistent. They remain reported execution results, rather than raw comparisons
reproduced by this auditor.

The runtime is CPU-only. CUDA fields marked true in the JSON represent equal
unexercised CPU placeholders; the Markdown correctly marks CUDA N/A. AMP is
disabled. No GPU, historical T4 or full-training parity follows from this receipt.

The separate native-wrapper control uses process seed 530102781, while training
uses seed 47. It reports one legacy first-call reseed and divergent private RNG
positions. All three first-call pixel hashes are identical. The repaired path
matches the uninterrupted private RNG; this is not a legacy training comparison.

The included diff reacquires generator objects inside the restoration callback
after initializing Compose. The public adapter calls its setter before that
callback. The private base helper is absent, so the patch is inspected without
applying it or authenticating the repaired full helper.

Reproduce the public audit using only Python's standard library:

    python scripts/audit_training_recovery_return_r125.py

Check all retained outputs without changing files:

    python scripts/audit_training_recovery_return_r125.py --check

The report includes bounded malformed-input checks. These are software fixtures,
not new image, model, CUDA or training experiments. The original handoff is read
without modification.
"""
    artifacts = {"report.json": encoded(report), "README.md": readme.encode()}
    artifacts["manifest.json"] = encoded({
        "schema": "training-recovery-return-r125-public-audit-manifest-v1",
        "input_zip_sha256": sha(data), "source_handoff_commit": HEAD,
        "auditor_sha256": sha(Path(__file__).read_bytes()),
        "files": {name: {"bytes": len(value), "sha256": sha(value)} for name, value in artifacts.items()},
    })
    return artifacts, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    artifacts, report = build()
    if args.check:
        for name, value in artifacts.items():
            require((args.output / name).read_bytes() == value, "Regenerated output differs: " + name)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, value in artifacts.items():
            (args.output / name).write_bytes(value)
    print(json.dumps({"status": "verified" if args.check else "written",
                      "scope": report["status"],
                      "malformed_cases_rejected": report["software_validation"]["cases_rejected"],
                      "files": sorted(artifacts)}))


if __name__ == "__main__":
    main()
