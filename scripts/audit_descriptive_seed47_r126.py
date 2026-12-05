#!/usr/bin/env python3
"""Audit the public descriptive seed-47 summary without images or model calls."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT / "docs/thesis/evidence/training-recovery-r124"
OUTPUT = ROOT / "docs/thesis/evidence/descriptive-seed47-r126"
HEAD = "2551912440984c02cba4e01a3711b517a323af53"
INPUTS = {
    "r121-seed47-descriptive-summary.json": (23689, "516be773cc0e3a40d6d0067eeefe75220ed5726af31d1ddcdeb2a59661bd1bc9"),
    "r121-seed47-descriptive-evaluation.md": (2964, "99bedf4b0f30b91c2e7c784c0ee017ae91f726269744d2a2e2bccf599b1b084a"),
}
PROTOCOL = "docs/thesis/evidence/training-recovery-return-r125/descriptive-evaluation-protocol.json"
PROTOCOL_SHA = "803d95eb6dad56a81b9b8b19055d5385fdb241da4d764783464f6eb80d25807f"
POINTERS = (
    ("scripts/audit_score_assignment_r65.py", "NATIVE_FILES", "340db638b96c21bbac4c1d81ed058a7d9541c6933f21099f8fad114eda41ee15"),
    ("scripts/run_current_heads_r75.py", "EXTRA_NATIVE", "94495bb7ddb9f987b643fc742a751465a966cd595722ac9eec2bdb8cd58b918f"),
    ("scripts/quality_focal_r61.py", "NATIVE_SOURCE_HASHES", "18105030962dead359ccab0aca74af050a184cd0544f1f510f0e0464343bca34"),
)
ROLES, HEADS = ("reference", "candidate"), ("one2one", "one2many")


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def read_json(data):
    def unique(items):
        result = {}
        for key, value in items:
            require(key not in result, "Duplicate JSON key: " + key)
            result[key] = value
        return result
    def invalid(value):
        raise ValueError("Non-finite JSON value: " + value)
    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid)


def checked(path, expected):
    data = path.read_bytes()
    require(sha(data) == expected, "Published bytes differ: " + path.name)
    return data


def pointer(path, variable, checksum):
    tree = ast.parse(checked(ROOT / path, checksum))
    return next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == variable for target in node.targets))


def references(summary, protocol):
    known, records = {}, {}
    for ref, specification in protocol["references"].items():
        manifest_path = ROOT / specification["manifest"]
        manifest = read_json(checked(manifest_path, specification["sha256"]))
        require(summary["reference_manifest_sha256"][ref] == specification["sha256"], "Reference hash differs")
        require(set(manifest["files"]) == set(summary["evaluation_inputs"]), "Evaluation image membership differs")
        identities = {}
        for image, entry in manifest["files"].items():
            require(summary["evaluation_inputs"][image]["image_sha256"] == entry["image_sha256"],
                    "Declared evaluation image hash differs: " + image)
            data = checked(manifest_path.parent / entry["path"], entry["sha256"])
            lines = [line for line in data.decode().splitlines() if line.strip()]
            require(len(data) == entry["bytes"] and len(lines) == entry["rows"], "Reference label size/count differs")
            for index, line in enumerate(lines):
                values = list(map(float, line.split()))
                require(len(values) == 11 and all(math.isfinite(value) for value in values)
                        and values[0] == 0 and all(values[i] in (0, 2) for i in (7, 10)),
                        "Unexpected frozen pose label")
                identities[f"{image}/R{index + 1:03d}"] = sum(values[i] == 2 for i in (7, 10))
        counts = dict(Counter(identities.values()))
        require(counts == {0: 23, 1: 60, 2: 583}, "Frozen reference group counts differ")
        known[ref] = identities
        records[ref] = {"manifest_sha256": specification["sha256"], "label_files_checked": 20,
                        "fronts": 666, "known_corner_group_fronts": counts, "known_endpoints": 1226}
    return known, records


def ids(values, known, complete=False):
    require(type(values) is list and len(values) == len(set(values)), "Repeated or invalid reference IDs")
    require(all(value in known and (not complete or known[value] == 2) for value in values),
            "Unknown or ineligible reference ID")
    return set(values)


def validate(summary, known):
    require(summary["schema"] == "r121-unpaired-seed47-descriptive-v1"
            and summary["source"] == "5b321bace510f3602e038eaf0d0717edac125ded", "Reported source/schema differs")
    require(summary["descriptive_only"] is True and summary["annotation_effect_identified"] is False
            and summary["automatic_promotion"] is False and summary["paired_training_gate_passed"] is False
            and summary["training_or_tuning_done"] is False, "Descriptive scope flags differ")
    require(summary["reference_priority"] == {"primary": "r116", "replication": "r111"}, "Reference priority differs")
    require(type(summary["actual_forward_calls"]) is int and summary["actual_forward_calls"] == 40,
            "Forward budget differs")
    require(summary["runtime"]["device"] == "cpu" and all(summary["runtime"][k] is None
            for k in ("cuda", "cudnn", "gpu")), "CPU runtime scope differs")
    require(sha(encoded(summary["runtime"])) == summary["runtime_sha256"], "Canonical runtime hash differs")
    for field in ("model_sha256", "final_receipt_sha256"):
        require(set(summary[field]) == set(ROLES) and all(isinstance(value, str)
                and re.fullmatch("[0-9a-f]{64}", value) for value in summary[field].values()),
                "Invalid private identity hashes: " + field)
    require(set(summary["evidence_sha256"]) == {"details.json.gz", "native-predictions.json.gz",
            "native-stage-arrays.npz", "traces.json"} and
            all(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)
                for value in summary["evidence_sha256"].values()), "Invalid private replay identities")
    require(len(summary["evaluation_inputs"]) == 20 and
            all(re.fullmatch("[0-9a-f]{64}", value["input_tensor_sha256"])
                for value in summary["evaluation_inputs"].values()), "Invalid declared input identities")
    require(len(set(summary["model_sha256"].values())) == 2, "Checkpoint identities are not distinct")
    require(set(summary["states"]) == set(ROLES), "Evaluation state roles differ")
    for state in summary["states"].values():
        require(state["before_sha256"] == state["after_sha256"] and
                re.fullmatch("[0-9a-f]{64}", state["before_sha256"]) and
                type(state["image_forwards"]) is int and state["image_forwards"] == 20
                and all(type(state[k]) is int and state[k] == 0 for k in
                        ("model_backwards", "optimizer_updates", "warmup_forwards")),
                "Reported frozen-evaluation state differs")
    require(set(summary["measurement"]["references"]) == set(known)
            and set(summary["measurement"]["paired_changes"]) == set(known), "Scored reference inventory differs")
    rows = []
    for ref, roles in summary["measurement"]["references"].items():
        require(set(roles) == set(ROLES), "Scored role inventory differs")
        for role, heads in roles.items():
            require(set(heads) == set(HEADS), "Scored head inventory differs")
            for head, result in heads.items():
                d, p, groups = result["detection"], result["pairs"], result["known_corner_groups"]
                integer_keys = ("fn", "fp", "tp", "duplicate_fp", "other_fp", "gold_count", "image_count",
                                "prediction_count", "visible_endpoints", "returned_endpoints", "missing_endpoints")
                require(all(type(d[k]) is int and d[k] >= 0 for k in integer_keys)
                        and all(type(v) is int and v >= 0 for v in p.values()), "Invalid score count")
                require(d["gold_count"] == d["tp"] + d["fn"] == 666 and d["image_count"] == 20
                        and d["fp"] == d["duplicate_fp"] + d["other_fp"]
                        and d["prediction_count"] == d["tp"] + d["fp"], "Detection arithmetic differs")
                require(d["returned_endpoints"] + d["missing_endpoints"] == d["visible_endpoints"] == 1226
                        and d["endpoint_coverage"] == d["returned_endpoints"] / 1226, "Endpoint arithmetic differs")
                require(0 <= d["conditional_median_error_px"] <= d["conditional_p95_error_px"]
                        and math.isfinite(d["conditional_p95_error_px"]), "Invalid conditional error statistics")
                require(set(groups) == {"0", "1", "2"} and
                        all(groups[str(n)]["fronts"] == count and type(groups[str(n)]["matched"]) is int
                            and 0 <= groups[str(n)]["matched"] <= count for n, count in ((0, 23), (1, 60), (2, 583))),
                        "Known-corner group counts differ")
                require(sum(g["matched"] for g in groups.values()) == d["tp"], "Group match total differs")
                require(p["eligible"] == 583 and p["missed_box"] == 583 - groups["2"]["matched"]
                        and p["returned_pairs"] + p["missed_box"] + p["matched_pair_unavailable"] == 583
                        and 0 <= p["within5"] <= p["within10"] <= p["returned_pairs"]
                        and p["within5"] + p["over5"] == p["returned_pairs"], "Complete-pair arithmetic differs")
                require(type(result["empty_image_outputs"]) is int and 0 <= result["empty_image_outputs"] <= d["fp"]
                        and type(result["invalid_outputs"]) is int and result["invalid_outputs"] >= 0,
                        "Invalid empty-image or invalid-output counts")
                rows.append({"reference": ref, "role": role, "head": head, "misses": d["fn"],
                    "total_extras": d["fp"], "duplicate_extras": d["duplicate_fp"], "other_extras": d["other_fp"],
                    "pair_within5": p["within5"], "pair_within10": p["within10"], "pair_denominator": 583})
        changes = summary["measurement"]["paired_changes"][ref]
        require(set(changes) == set(HEADS), "Change-head inventory differs")
        for head, change in changes.items():
            old, new = (roles[role][head] for role in ROLES)
            gained, lost = (ids(change[key], known[ref]) for key in ("gained_reference_ids", "lost_reference_ids"))
            require(not gained & lost and len(gained) - len(lost) == new["detection"]["tp"] - old["detection"]["tp"],
                    "Detection identity-change arithmetic differs")
            for n in range(3):
                require(sum(known[ref][value] == n for value in gained) - sum(known[ref][value] == n for value in lost)
                        == new["known_corner_groups"][str(n)]["matched"] - old["known_corner_groups"][str(n)]["matched"],
                        "Known-corner group transition differs")
            require(set(change["complete_pair_changes"]) == {"5", "10"}, "Pair threshold inventory differs")
            for threshold, change_pair in change["complete_pair_changes"].items():
                gained_pair, lost_pair = (ids(change_pair[key], known[ref], complete=True) for key in ("gained", "lost"))
                require(not gained_pair & lost_pair and len(gained_pair) - len(lost_pair)
                        == new["pairs"]["within" + threshold] - old["pairs"]["within" + threshold],
                        "Complete-pair identity-change arithmetic differs")
    return rows


def negative_checks(summary, known):
    cases = []
    paths = [
        ("double-counted heads as forwards", ["actual_forward_calls"], 80),
        ("incorrect miss arithmetic", ["measurement", "references", "r116", "candidate", "one2one", "detection", "fn"], 14),
        ("unknown gained reference", ["measurement", "paired_changes", "r116", "one2one", "gained_reference_ids"],
         ["new_000008/R999", "new_000009/R057"]),
        ("partial front used as complete-pair gain", ["measurement", "paired_changes", "r116", "one2many",
         "complete_pair_changes", "5", "gained"], ["new_000008/R001"]),
        ("changed frozen model state", ["states", "candidate", "after_sha256"], "0" * 64),
    ]
    for name, path, value in paths:
        changed = copy.deepcopy(summary)
        target = changed
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        try:
            validate(changed, known)
        except ValueError:
            cases.append(name)
        else:
            raise AssertionError("Malformed summary accepted: " + name)
    return {"scope": "Malformed software summaries only; no model experiment.", "rejected": cases}


def build():
    inputs = {name: checked(HANDOFF / name, pin[1]) for name, pin in INPUTS.items()}
    require(all(len(inputs[name]) == pin[0] for name, pin in INPUTS.items()), "Public file byte counts differ")
    summary = read_json(inputs["r121-seed47-descriptive-summary.json"])
    protocol = read_json(checked(ROOT / PROTOCOL, PROTOCOL_SHA))
    constants = [pointer(*entry) for entry in POINTERS]
    require(summary["native_evaluation_sources"] == {**constants[0], **constants[1]}
            and summary["runtime"]["native"] == constants[2], "Reported native hash pointers differ")
    known, reference_checks = references(summary, protocol)
    rows = validate(summary, known)
    expected_md = {(r["reference"], r["head"], r["role"], str(r["misses"]), str(r["duplicate_extras"]),
                    str(r["other_extras"]), f'{r["pair_within5"]}/583', f'{r["pair_within10"]}/583') for r in rows}
    actual_md = {tuple([parts[0].lower(), *parts[1:]]) for line in inputs["r121-seed47-descriptive-evaluation.md"].decode().splitlines()
                 if line.startswith("| R") for parts in [[value.strip() for value in line.strip("|").split("|")]]}
    require(actual_md == expected_md and len(rows) == 8, "Markdown/JSON score rows differ")
    references_equal = summary["measurement"]["references"]["r111"] == summary["measurement"]["references"]["r116"]
    changes_equal = summary["measurement"]["paired_changes"]["r111"] == summary["measurement"]["paired_changes"]["r116"]
    require(references_equal and changes_equal, "Reported cross-reference agreement differs")
    comparisons = {}
    for head in HEADS:
        old, new = (summary["measurement"]["references"]["r116"][role][head] for role in ROLES)
        change = summary["measurement"]["paired_changes"]["r116"][head]
        comparisons[head] = {
            "reference": old, "candidate": new,
            "candidate_minus_reference": {key: new["detection"][field] - old["detection"][field]
                for key, field in (("misses", "fn"), ("total_extras", "fp"), ("duplicate_extras", "duplicate_fp"),
                                   ("other_extras", "other_fp"), ("returned_endpoints", "returned_endpoints"))},
            "pair_changes": change["complete_pair_changes"],
            "gained_ids": [{"id": value, "known_corners": known["r116"][value]} for value in change["gained_reference_ids"]],
            "lost_ids": [{"id": value, "known_corners": known["r116"][value]} for value in change["lost_reference_ids"]],
        }
    complete_losses = [row["id"] for row in comparisons["one2one"]["lost_ids"] if row["known_corners"] == 2]
    require(complete_losses == ["new_000007/R050", "new_000059/R009"], "Reported complete-front losses differ")
    require(all(comparisons["one2many"][role]["known_corner_groups"]["2"]["matched"] == 583 for role in ROLES),
            "One-to-many complete-front coverage differs")
    report = {
        "schema": "descriptive-seed47-r126-public-audit-v1",
        "status": "public_summary_consistency_passed_private_evaluation_not_replayed",
        "handoff_commit": HEAD, "input_files": {name: {"bytes": len(data), "sha256": sha(data)} for name, data in inputs.items()},
        "protocol_sha256": PROTOCOL_SHA, "frozen_references_checked": reference_checks,
        "native_expected_hash_pointers": [{"file": path, "constant": variable, "sha256": checksum} for path, variable, checksum in POINTERS],
        "reported_native_hash_pointers_match": True, "native_runtime_bytes_independently_read": False,
        "declared_runtime": summary["runtime"], "canonical_runtime_sha256_verified": summary["runtime_sha256"],
        "reported_checkpoint_sha256": summary["model_sha256"], "reported_final_receipt_sha256": summary["final_receipt_sha256"],
        "reported_execution_baseline_revision": summary["source"],
        "reported_private_replay_sha256": summary["evidence_sha256"], "reported_frozen_model_states": summary["states"],
        "actual_forward_calls_reported": 40, "head_rows_checked": rows,
        "cross_reference_measurements_identical": references_equal, "cross_reference_change_ids_identical": changes_equal,
        "primary_reference_comparisons": comparisons,
        "complete_front_losses_one2one": complete_losses,
        "one2many_reports_detecting_both_complete_front_losses": True,
        "private_execution_boundary": [
            "Checkpoint, final receipt and replay-array identities are declared hashes; their original bytes are not published here.",
            "The source field identifies the original baseline revision, not a hash of the separate descriptive-evaluation entry point.",
            "Native source pins match frozen public constants; the custom evaluator/scorer integration source hash is absent.",
            "Input image hashes match both frozen reference manifests; input tensor bytes and per-role trace records cannot be replayed here.",
            "The reported full native-stage and matching replay remains a producer claim without its private arrays/predictions.",
            "No unexpected policy change is declared; actual custom-entry-point settings cannot be independently inspected.",
        ],
        "interpretation_limits": [
            "The original training-input pairing failed. These outcomes do not identify the causal effect of the label changes.",
            "R116 and R111 rescore the same predictions and are not independent experimental replications.",
            "Conditional endpoint medians decrease while endpoint availability decreases and p95 increases. Common-endpoint distances are not supplied, so this is not proof of improvement on the same endpoints.",
            "Do not transfer the accepted seed-46 8-cutoff/1-suppression/1-geometry breakdown to these 15 one-to-one misses.",
            "The two complete-front losses are identified by public change IDs; no image-stage cause is established.",
            "No GPU/T4 parity, new full paired training run, rotation treatment or model promotion is established.",
        ],
        "software_checks": negative_checks(summary, known),
        "execution_scope": {"model_loads": 0, "model_forwards": 0, "training_updates": 0, "network_calls": 0,
                            "auditor_sha256": sha(Path(__file__).read_bytes())},
    }
    markdown = """# R126 public descriptive seed-47 audit

The two exact PR203 files at commit 2551912440984c02cba4e01a3711b517a323af53
pass their pinned hashes. All eight Markdown/JSON score rows reconcile.
Both frozen reference manifests, all forty reference label files, twenty image
identities per reference, known-corner groups, native expected-hash pointers
and the canonical runtime hash are checked using Python's standard library.

| Head | Misses | Duplicate extras | Other extras | Total extras | Pairs within 5 px | Pairs within 10 px |
|---|---:|---:|---:|---:|---:|---:|
| one2one | 11 → 15 | 1 → 1 | 18 → 19 | 19 → 20 | 570 → 567 | 582 → 580 |
| one2many | 9 → 9 | 1 → 2 | 38 → 40 | 39 → 42 | 576 → 566 | 582 → 582 |

All pair denominators are 583. R116 and R111 have identical full aggregate
measurements and change-ID lists; they score the same predictions.

One-to-one gains two reference detections and loses six. Two losses have both
known corners: new_000007/R050 and new_000059/R009. One-to-many reports detecting
all 583 complete fronts in both checkpoints, including those two. Its unchanged
miss total hides two gained and two lost one-known-corner detections.
One-to-many outputs on empty images decrease from two to zero, despite its
increase in total extras.

Conditional median endpoint errors decrease for both heads, but endpoint
availability decreases and p95 errors increase. The public summary provides no
common-endpoint distance comparison. Its medians therefore cannot establish
better localization of the same endpoints.

This is a consistency audit of reported CPU evaluation results, not an
independent replay of inference or scoring. The forty reported frozen forwards
use original views and both heads. The checkpoint files, final receipts, replay
arrays, full predictions and custom evaluation entry-point source remain private.
The native hash pointers are public; a hash of the separate evaluation driver
and its scorer integration is absent from this return.

The old training-input gate remains failed. These checkpoint differences do not
identify a label-treatment effect, repair the historical run, establish rotation
benefit or support promotion. No stage-level explanation for the fifteen misses
can be reconstructed here; the earlier seed-46 8/1/1 breakdown does not transfer.

Reproduce, or check retained outputs without writes:

    python scripts/audit_descriptive_seed47_r126.py
    python scripts/audit_descriptive_seed47_r126.py --check
"""
    return {"public-audit.json": encoded(report), "public-audit.md": markdown.encode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    artifacts = build()
    if args.check:
        for name, data in artifacts.items():
            require((args.output / name).read_bytes() == data, "Regenerated output differs: " + name)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, data in artifacts.items():
            (args.output / name).write_bytes(data)
    print(json.dumps({"status": "verified" if args.check else "written", "scope": "public summary only",
                      "model_calls": 0, "files": sorted(artifacts)}))


if __name__ == "__main__":
    main()
