#!/usr/bin/env python3
"""Execute a pinned native seed guard against synthetic restored RNG trees.

Only the native guard AST, the authenticated R123 seed/state methods, and the
public seed-order adapter run. No image operation, private serializer or Torch
runtime is executed. NumPy is required.
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
from pathlib import Path
import platform
import sys
from types import SimpleNamespace
import urllib.request

sys.dont_write_bytecode = True
import probe_augmentation_rng_r123 as prior
from resume_augmentation_seed_r124 import restore_compose_rng


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/thesis/evidence/training-recovery-r124/seed-marker-probe"
R123_SHA = "988ba484e737f32a2ee5409a306ad710e305c053870bf1c1929712e3f82f0e7b"
NATIVE_SHA = "802333ea359def55e88f61d6726e35c29d28a6491110840a5e912ec1fafd1de3"
NATIVE_COMMIT = "ee00414e1d86e111ab17fe2aa12a29452eb4b55d"
NATIVE_URL = f"https://github.com/ultralytics/ultralytics/blob/{NATIVE_COMMIT}/ultralytics/data/augment.py"
NATIVE_RAW = f"https://raw.githubusercontent.com/ultralytics/ultralytics/{NATIVE_COMMIT}/ultralytics/data/augment.py"
require, digest, sha256, encoded = prior.require, prior.digest, prior.sha256, prior.encoded


class SeedReader:
    """Disclosed replacement for torch.initial_seed(), not a Torch generator."""

    def __init__(self, value=prior.SEED):
        self.value, self.values_read = value, []

    def initial_seed(self):
        self.values_read.append(self.value)
        return self.value


def load_guard(path, download=False):
    if download:
        require(not path.resolve().is_relative_to(ROOT.resolve()), "Download native source outside the repository")
        with urllib.request.urlopen(NATIVE_RAW, timeout=30) as response:
            data = response.read()
        require(sha256(data) == NATIVE_SHA, "Downloaded native augmentation source differs")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    data = path.read_bytes()
    require(sha256(data) == NATIVE_SHA, "Native augmentation source hash differs")
    wrapper = next(n for n in ast.parse(data).body if isinstance(n, ast.ClassDef) and n.name == "Albumentations")
    call = next(n for n in wrapper.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    guards = [n for n in call.body if isinstance(n, ast.If) and "set_random_seed" in ast.unparse(n.test)]
    require(len(guards) == 1, "Native seed guard is ambiguous")
    guard = guards[0]
    expected = ast.parse('''if hasattr(self.transform, "set_random_seed") and self.transform.seed != torch.initial_seed():
    self.transform.set_random_seed(torch.initial_seed())
''').body[0]
    require(ast.dump(guard, include_attributes=False) == ast.dump(expected, include_attributes=False),
            "Pinned native guard structure differs")
    function = ast.FunctionDef(name="native_seed_guard",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[copy.deepcopy(guard)], decorator_list=[], type_params=[])
    module = ast.Module(body=[function], type_ignores=[])
    ast.fix_missing_locations(module)
    code = compile(module, "<pinned-native-seed-guard>", "exec")
    provenance = {"source_url": NATIVE_URL, "source_sha256": NATIVE_SHA,
                  "class": "Albumentations", "method": "__call__", "first_line": guard.lineno,
                  "last_line": guard.end_lineno, "guard_ast_sha256": sha256(ast.dump(guard, include_attributes=False).encode())}
    extracted = "# Extracted from Ultralytics AGPL-3.0 source; provenance is recorded in report.json.\n"
    return code, provenance, extracted + ast.unparse(module) + "\n"


def state_only(snapshot):
    """Exclude seed metadata while retaining full private states and aliases."""
    return {key: snapshot[key] for key in ("generators", "links")}


def describe(root):
    snapshot = prior.capture(root)
    return {"complete_snapshot_sha256": digest(snapshot),
            "private_state_and_alias_sha256": digest(state_only(snapshot)),
            "seed_markers": {node["path"]: node["seed"] for node in snapshot["graph"]},
            "alias_groups": prior.alias_summary(snapshot)}


def unset_markers(root):
    """Draw-free fault injection; this is not the recovered private serializer."""
    for _, node in prior.walk(root):
        node.seed = None


def count_setter(root):
    calls, original = [], root.set_random_seed

    def counted(seed):
        calls.append(seed)
        return original(seed)
    root.set_random_seed = counted
    return calls


def guarded_draws(root, code, start, count):
    """Execute the real guard before each explicitly synthetic draw schedule."""
    reader = SeedReader()
    namespace = {"torch": reader}
    exec(code, namespace)
    native_guard = namespace["native_seed_guard"]
    setter_calls = count_setter(root)
    draws, events = [], []
    for index in range(start, start + count):
        before = describe(root)
        old_calls, old_reads = len(setter_calls), len(reader.values_read)
        native_guard(SimpleNamespace(transform=root))
        after = describe(root)
        events.append({"call": index,
                       "complete_snapshot_sha256_before": before["complete_snapshot_sha256"],
                       "complete_snapshot_sha256_after": after["complete_snapshot_sha256"],
                       "private_state_and_alias_sha256_before": before["private_state_and_alias_sha256"],
                       "private_state_and_alias_sha256_after": after["private_state_and_alias_sha256"],
                       "root_seed_marker_before": before["seed_markers"]["root"],
                       "root_seed_marker_after": after["seed_markers"]["root"],
                       "alias_pattern_sha256_before": digest(before["alias_groups"]),
                       "alias_pattern_sha256_after": digest(after["alias_groups"]),
                       "all_fixture_state_unchanged_by_guard": before == after,
                       "root_setter_seeds": setter_calls[old_calls:],
                       "stub_initial_seed_values": reader.values_read[old_reads:]})
        draws.extend(prior.draws(root, index, 1))
    return draws, events


def case_result(expected, actual, events, final, expected_final, setup=None):
    return {**prior.compare(expected, actual), "setup": setup or {}, "guard_events": events,
            "root_reseed_calls_during_guards": sum(len(row["root_setter_seeds"]) for row in events),
            "final_complete_state_equal": digest(prior.capture(final)) == digest(expected_final),
            "final_alias_pattern_equal": prior.alias_summary(prior.capture(final)) == prior.alias_summary(expected_final)}


def tree_cases(namespace, code, shared):
    reference = prior.fixture(namespace, shared=shared)
    _, prefix_events = guarded_draws(reference, code, 0, prior.PREFIX_CALLS)
    saved = json.loads(encoded(prior.capture(reference)))
    expected, reference_events = guarded_draws(reference, code, prior.PREFIX_CALLS, prior.CONTINUATION_CALLS)
    expected_final = prior.capture(reference)
    require(all(not e["root_setter_seeds"] for e in prefix_events + reference_events), "Reference unexpectedly reseeded")
    cases, trajectories = {}, {"uninterrupted": expected}

    missing = prior.fixture(namespace)
    prior.restore(missing, saved)
    unset_markers(missing)
    setup = {"fault_injection": "Set every node.seed to None after restoring its saved private state and aliases; no draws.",
             "before_guard": describe(missing),
             "private_positions_and_aliases_match_saved_before_guard": digest(state_only(prior.capture(missing))) == digest(state_only(saved))}
    require(setup["private_positions_and_aliases_match_saved_before_guard"], "Missing-marker fixture corrupted RNG restoration")
    actual, events = guarded_draws(missing, code, prior.PREFIX_CALLS, prior.CONTINUATION_CALLS)
    cases["restored_positions_missing_marker"] = case_result(expected, actual, events, missing, expected_final, setup)
    trajectories["restored_positions_missing_marker"] = actual
    require(events[0]["root_setter_seeds"] == [prior.SEED], "Missing marker did not trigger exact source guard")
    require(events[0]["private_state_and_alias_sha256_before"] != events[0]["private_state_and_alias_sha256_after"],
            "Reseeding did not overwrite restored private states")

    wrong = prior.fixture(namespace)
    prior.restore(wrong, saved)
    before = describe(wrong)
    wrong.set_random_seed(prior.SEED)  # Negative control: a setter after loading saved positions resets them.
    setup = {"operation": "Restore saved RNG positions, then call set_random_seed(47).",
             "before_setter": before, "after_setter": describe(wrong)}
    actual, events = guarded_draws(wrong, code, prior.PREFIX_CALLS, prior.CONTINUATION_CALLS)
    cases["wrong_order_state_then_seed"] = case_result(expected, actual, events, wrong, expected_final, setup)
    trajectories["wrong_order_state_then_seed"] = actual

    matching = prior.fixture(namespace)
    prior.restore(matching, saved)
    actual, events = guarded_draws(matching, code, prior.PREFIX_CALLS, prior.CONTINUATION_CALLS)
    cases["matching_marker_no_reset"] = case_result(expected, actual, events, matching, expected_final)
    trajectories["matching_marker_no_reset"] = actual

    repaired = prior.fixture(namespace)
    unset_markers(repaired)
    reader, callback_observations = SeedReader(), []

    def restore_saved():
        callback_observations.append({"phase": "before_saved_state_restore", "state": describe(repaired)})
        require(repaired.seed == prior.SEED, "Adapter called state restoration before initializing marker")
        prior.restore(repaired, saved)
        callback_observations.append({"phase": "after_saved_state_restore", "state": describe(repaired)})
    receipt = restore_compose_rng(repaired, restore_saved, saved_process_initial_seed=prior.SEED,
                                  get_process_initial_seed=reader.initial_seed)
    require(digest(prior.capture(repaired)) == digest(saved), "Adapter/callback did not restore full fixture snapshot")
    setup = {"adapter_receipt": receipt, "callback_observations": callback_observations,
             "complete_snapshot_equal_after_adapter": True, "stub_process_seed_reads": reader.values_read}
    actual, events = guarded_draws(repaired, code, prior.PREFIX_CALLS, prior.CONTINUATION_CALLS)
    cases["adapter_seed_before_state"] = case_result(expected, actual, events, repaired, expected_final, setup)
    trajectories["adapter_seed_before_state"] = actual

    for name in ("restored_positions_missing_marker", "wrong_order_state_then_seed"):
        require(not cases[name]["equal"] and not cases[name]["final_complete_state_equal"], "Negative control matched: " + name)
    for name in ("matching_marker_no_reset", "adapter_seed_before_state"):
        result = cases[name]
        require(result["equal"] and result["final_complete_state_equal"] and result["final_alias_pattern_equal"]
                and result["root_reseed_calls_during_guards"] == 0, "Continuation failed: " + name)
        require(all(e["all_fixture_state_unchanged_by_guard"] for e in result["guard_events"]), "Matching seed guard changed fixture state")
    if shared:
        require(not cases["restored_positions_missing_marker"]["final_alias_pattern_equal"],
                "Shared-generator reset control did not detect lost aliases")
    return {"shared_leaf_generators": shared, "saved_boundary": describe_snapshot(saved),
            "reference_guard_events": reference_events, "cases": cases}, trajectories, saved


def describe_snapshot(saved):
    return {"complete_snapshot_sha256": digest(saved), "private_state_and_alias_sha256": digest(state_only(saved)),
            "seed_markers": {node["path"]: node["seed"] for node in saved["graph"]},
            "alias_groups": prior.alias_summary(saved)}


def rejection_cases(namespace, saved):
    results = {}
    for name in ("wrong_process_seed_before_restore", "callback_changes_process_seed", "callback_changes_seed_marker"):
        root = prior.fixture(namespace)
        unset_markers(root)
        before, setter_calls = describe(root), count_setter(root)
        reader = SeedReader(prior.SEED + 1 if name == "wrong_process_seed_before_restore" else prior.SEED)
        callback_calls = []

        def restore_saved():
            callback_calls.append("called")
            prior.restore(root, saved)
            if name == "callback_changes_process_seed":
                reader.value = prior.SEED + 1
            elif name == "callback_changes_seed_marker":
                root.seed = None
        try:
            restore_compose_rng(root, restore_saved, saved_process_initial_seed=prior.SEED,
                                get_process_initial_seed=reader.initial_seed)
        except ValueError as error:
            results[name] = {"rejected": True, "reason": str(error), "callback_calls": len(callback_calls),
                             "root_setter_seeds": setter_calls, "fixture_unchanged": before == describe(root),
                             "native_guard_calls_after_rejection": 0}
        else:
            raise AssertionError("Adapter accepted invalid seed identity: " + name)
        if name == "wrong_process_seed_before_restore":
            require(not callback_calls and not setter_calls and results[name]["fixture_unchanged"],
                    "Wrong seed must be rejected before fixture mutation")
        else:
            require(callback_calls == ["called"], "Callback identity test did not reach callback")
    return results


def build(native_path, source_dir, download=False):
    require(sha256(Path(prior.__file__).read_bytes()) == R123_SHA, "R123 method fixture source differs")
    code, guard_provenance, extracted = load_guard(native_path, download)
    namespace, method_provenance, _ = prior.load_methods(source_dir, False)
    groups, trajectories, saved = {}, {}, None
    for name, shared in (("independent", False), ("shared_leaves", True)):
        groups[name], trajectories[name], snapshot = tree_cases(namespace, code, shared)
        if saved is None:
            saved = snapshot
    rejected = rejection_cases(namespace, saved)
    report = {
        "schema": "resume-seed-marker-r124-v1", "status": "passed_for_synthetic_guard_and_adapter_fixture",
        "scope": "Exact pinned native guard AST plus four authenticated Albumentations RNG methods and the public seed-order adapter; synthetic RNG trees/draws only.",
        "sources": {"native_guard": guard_provenance, "albumentations_methods": method_provenance,
                    "r123_fixture_script_sha256": R123_SHA,
                    "adapter_path": "scripts/resume_augmentation_seed_r124.py",
                    "adapter_sha256": sha256((ROOT / "scripts/resume_augmentation_seed_r124.py").read_bytes()),
                    "probe_sha256": sha256(Path(__file__).read_bytes())},
        "runtime": {"python": platform.python_version(), "numpy": prior.np.__version__},
        "fixture": {"process_initial_seed": prior.SEED, "torch_initial_seed_is_stubbed": True,
                    "prefix_calls": prior.PREFIX_CALLS, "continuation_calls": prior.CONTINUATION_CALLS,
                    "nodes_per_tree": 4, "snapshot_serialized_through_json": True,
                    "fault_injection_changes_seed_metadata_without_rng_draws": True},
        "groups": groups, "adapter_rejections": rejected,
        "execution_counts": {"native_seed_guard_invocations": 2 * (prior.PREFIX_CALLS + 5 * prior.CONTINUATION_CALLS),
                             "complete_native_wrapper_invocations": 0, "image_transform_calls": 0,
                             "model_calls": 0, "training_updates": 0},
        "limits": ["The Torch module is not imported: only a fixed initial_seed() fixture is supplied to the exact guard.",
                   "The outer wrapper probability, image-channel/spatial branches and image-transform operations are not executed.",
                   "The native guard is executed before each synthetic draw schedule, not before cassette images.",
                   "Neither the private R121 serializer nor its historical runtime is available to this public fixture.",
                   "This fixture does not independently reproduce or authenticate the recovered report's 7200 historical mismatch flags.",
                   "The public adapter only checks seed identity/order; the fixture separately verifies saved private states and alias relationships.",
                   "A passing fixture does not certify actual image, optimizer, pending-gradient, model or full-checkpoint continuity."],
    }
    readme = """# R124: seed metadata and the first native guard

**Passed within a synthetic generator fixture. No images, model execution, private
serializer or historical-runtime reproduction occurred.**

This probe verifies the complete pinned Ultralytics `data/augment.py` hash, extracts
the exact seed-guard `if` from `Albumentations.__call__`, and executes that guard
before each synthetic draw. A disclosed stub supplies `torch.initial_seed()=47`;
Torch and the rest of the wrapper/image pipeline are not imported or executed.
The four Albumentations 2.0.8 seed/state methods, fixed four-node trees, JSON state
round trip and generator-alias restoration come from the authenticated R123 probe.

## Controlled cases

| Case | Matches uninterrupted draws and final state? |
|---|---|
| Saved positions restored, seed metadata then set to `None` | No: the first native guard reseeds |
| Saved positions restored, then `set_random_seed(47)` called | No: the setter overwrites those positions |
| Matching marker and saved positions restored | Yes: every subsequent guard leaves state intact |
| Public adapter initializes the marker before the restore callback | Yes: all eight continuation calls and final aliases match |

Every case runs with independent generators and with a declared pair of shared
leaf generators. The missing-marker fault is explicitly injected without drawing:
private positions and aliases first match the saved checkpoint, while metadata
does not. Thus the first guard's reset is isolated. The shared-generator negative
control also detects aliases lost through recursive reseeding. Positive cases
compare all private state, metadata and aliases after eight guard/draw calls.

The adapter rejection checks cover a wrong process seed before any mutation, a
callback changing the process seed, and a callback changing the root marker.
Rejected continuations never reach the guard. After a callback failure the caller
must discard/stop the partial restoration; the adapter does not roll it back.

R123's earlier positive fixture created both trees with marker 47 and checked it
in its graph schema. It did not run this native guard or test an unset marker.
The present fixture adds that missing integration case without revising the scope
of the earlier RNG-only result.

## Reproduce

With NumPy installed and the exact native source saved outside the repository:

```bash
python scripts/probe_resume_seed_marker_r124.py --native-augment /path/to/ultralytics/data/augment.py
python scripts/probe_resume_seed_marker_r124.py --native-augment /path/to/ultralytics/data/augment.py --check
```

The default Albumentations source directory is the existing R123 `rng-probe/sources`.
Override it with `--source-dir` when needed. `--download-native-augment` explicitly
downloads the native file to the supplied external path and verifies its SHA256
before use; the ordinary command is offline. Full native source is not vendored.

`report.json` contains source pins, source line/AST identity, every before/after
guard digest, root seed marker, alias-pattern hash, comparison and rejection. Full
alias layouts are recorded at the saved boundary and restore setup. `trajectories.json`
retains every synthetic draw. `extracted-guard.py` shows the executed guard and
`manifest.json` hashes these outputs.

The adapter must run after reconstruction of the final transform graph and
restoration/verification of the captured global process RNG. Its callback must
restore every saved private generator and its aliases. Do not rebuild the graph
or reseed after that callback. These conditions still require the actual same-arm
cassette continuation test; this fixture supplies no recognition result and does
not validate the historical paired training contrast.
"""
    artifacts = {
        "report.json": (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(),
        "trajectories.json": (json.dumps(trajectories, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(),
        "extracted-guard.py": extracted.encode(), "README.md": readme.encode(),
    }
    manifest = {"schema": "seed-marker-probe-r124-output-v1",
                "files": {name: {"bytes": len(data), "sha256": sha256(data)} for name, data in artifacts.items()}}
    artifacts["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    return artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-augment", type=Path, required=True)
    parser.add_argument("--download-native-augment", action="store_true")
    parser.add_argument("--source-dir", type=Path, default=prior.DEFAULT_OUTPUT / "sources")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    artifacts = build(args.native_augment, args.source_dir, args.download_native_augment)
    if args.check:
        for name, data in artifacts.items():
            require((args.output / name).read_bytes() == data, "Regenerated artifact differs: " + name)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, data in artifacts.items():
            (args.output / name).write_bytes(data)
    print(json.dumps({"status": "verified" if args.check else "written", "scope": "synthetic native-guard fixture",
                      "image_transform_calls": 0, "historical_serializer_executed": False,
                      "files": sorted(artifacts)}))


if __name__ == "__main__":
    main()
