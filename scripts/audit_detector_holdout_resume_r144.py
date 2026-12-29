#!/usr/bin/env python3
"""Independently compare recorded R144 continuation boundaries and physical work.

Reads receipts, traces and committed ready-marker digests only. No model or FP32
state is deserialized, and no detector, optimizer or training call is made.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from audit_detector_holdout_training_r144 import audit as audit_training

ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = {"model", "ema", "ema_updates", "grads", "optimizer", "scheduler", "scaler",
              "fields", "stopper", "criterion", "last_step", "epoch", "loaders", "rng"}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def audit(root, work, device="cpu"):
    root, work = Path(root).resolve(), Path(work).resolve()
    proof = read(work / f"proof-{device}/verified.json")
    need(proof["schema"] == "detector-holdout-r144-resume-proof-v1" and proof["status"] == "passed",
         "Executed continuation proof is not complete")
    receipts, traces, subordinate = {}, {}, {}
    physical, boundaries, markers = [], [], []
    checks = []

    def check(ok, message):
        need(ok, message)
        checks.append(message)

    names = {part: f"proof-{device}-{part}" for part in ("baseline", "fork1", "fork3")}
    plan = read(work / "staging.json")
    fit_ids = Counter(plan["split"]["detector_fit"])
    for part, name in names.items():
        subordinate[part] = audit_training(root, work, name)
        out = work / "runs" / name
        receipt = read(out / "receipt.json")
        receipts[part] = receipt
        traces[part] = (out / "consumed-batches.jsonl").read_bytes().splitlines()
        check(receipt["runtime"] == proof["runtime"] and receipt["source_sha256"] == proof["source_sha256"]
              and receipt["staging_sha256"] == proof["staging_sha256"], "same source, staging and runtime: " + part)
        check(receipt["mode"] == "proof" and receipt["status"] == "proof-complete", "completed proof role: " + part)
        relative = (out / "receipt.json").relative_to(work).as_posix()
        check(proof["evidence_sha256"].get(relative) == sha(out / "receipt.json"), "proof receipt hash: " + part)
        start = receipt.get("restored_from", {}).get("epoch", 0)
        stop = len(receipt["epochs"])
        check((start, stop) == {"baseline": (0, 4), "fork1": (1, 2), "fork3": (3, 4)}[part],
              "physical execution interval: " + part)
        fresh = [json.loads(line) for line in traces[part][start * 29:stop * 29]]
        check(len(fresh) == (stop - start) * 29, "physical fresh-batch count: " + part)
        observed = Counter(identity for row in fresh for identity in row["image_ids"])
        check(observed == Counter({identity: stop - start for identity in fit_ids}), "physical F-only presentations: " + part)
        updates = [index for index in receipt["optimizer_batch_indices"] if start * 29 <= index < stop * 29]
        physical.append({"run": part, "restored_prefix_passes_excluded": start, "new_passes": stop - start,
                         "training_forwards": len(fresh), "photograph_presentations": sum(observed.values()),
                         "source_empty_presentations": (stop - start) * 10, "optimizer_updates": len(updates),
                         "optimizer_global_batch_indices": updates, "C_photograph_presentations": 0,
                         "DEV_photograph_presentations": 0, "EMA_validation_forwards": 0})
        witness = receipt["boundary_state_components_sha256"]
        check(all(set(value) == COMPONENTS for value in witness.values()), "complete state-component inventory: " + part)
        last_path = Path(receipt["last_recovery_checkpoint"]["directory"])
        check(sha(last_path / "ready.json") == receipt["last_recovery_checkpoint"]["ready_sha256"],
              "last committed marker hash: " + part)
        epochs = (1, 2, 3, 4) if part == "baseline" else (stop,)
        for epoch in epochs:
            candidates = sorted(last_path.parent.glob(f"epoch-{epoch:04d}-*/ready.json"))
            check(len(candidates) == 1, f"one committed marker for {part} pass {epoch}")
            marker_path = candidates[0]
            marker = read(marker_path)
            check(marker["schema"] == "detector-holdout-r144-exact-boundary-v1" and marker["epoch"] == epoch
                  and marker["native_fp16_checkpoint_used_for_resume"] is False,
                  f"exact-state marker contract for {part} pass {epoch}")
            check(marker["state_components_sha256"] == witness[f"boundary-{epoch}"],
                  f"committed component digests for {part} pass {epoch}")
            check(marker["identity"]["source_sha256"] == receipt["source_sha256"]
                  and marker["identity"]["staging_sha256"] == receipt["staging_sha256"]
                  and marker["identity"]["runtime"] == receipt["runtime"],
                  f"committed source/runtime binding for {part} pass {epoch}")
            markers.append({"run": part, "epoch": epoch, "ready_file": str(marker_path),
                            "ready_sha256": sha(marker_path), "state_components_sha256": marker["state_components_sha256"]})
    base = receipts["baseline"]["boundary_state_components_sha256"]
    empty_grads = hashlib.sha256()
    for token in ("dict", "0"):
        raw = token.encode()
        empty_grads.update(len(raw).to_bytes(8, "big"))
        empty_grads.update(raw)
    for start, stop in ((1, 2), (3, 4)):
        part = f"fork{start}"
        fork = receipts[part]["boundary_state_components_sha256"]
        check(base[f"boundary-{start}"] == fork[f"restored-{start}"], f"restored component equality at pass {start}")
        check(base[f"boundary-{start}"]["grads"] != empty_grads.hexdigest(),
              f"pending gradient state is nonempty at restore boundary {start}")
        check(base[f"boundary-{stop}"] == fork[f"boundary-{stop}"], f"continued component equality at pass {stop}")
        check(traces[part][start * 29:stop * 29] == traces["baseline"][start * 29:stop * 29],
              f"fresh image and label tensors after restore {start} to {stop}")
        check(traces[part][:start * 29] == traces["baseline"][:start * 29], f"preserved prefix {start}")
        baseline_marker = next(row for row in markers if row["run"] == "baseline" and row["epoch"] == start)
        check(receipts[part]["restored_from"]["ready_sha256"] == baseline_marker["ready_sha256"],
              f"authenticated originating boundary {start}")
        boundaries.append({"from_pass": start, "to_pass": stop, "restored_components_equal": True,
                           "continued_components_equal": True, "fresh_consumed_tensors_equal": True,
                           "pending_gradient_dictionary_present_at_restore": True,
                           "component_names": sorted(COMPONENTS)})
    totals = {key: sum(row[key] for row in physical) for key in
              ("new_passes", "training_forwards", "photograph_presentations", "source_empty_presentations",
               "optimizer_updates", "C_photograph_presentations", "DEV_photograph_presentations", "EMA_validation_forwards")}
    check(totals == {"new_passes": 6, "training_forwards": 174, "photograph_presentations": 678,
                    "source_empty_presentations": 60, "optimizer_updates": 24,
                    "C_photograph_presentations": 0, "DEV_photograph_presentations": 0, "EMA_validation_forwards": 0},
          "physical proof totals exclude restored prefixes")
    return {"schema": "r144-independent-resume-audit-v1", "status": "passed", "device": device,
            "audit_script_sha256": sha(Path(__file__)), "training_audit_script_sha256": sha(root / "scripts/audit_detector_holdout_training_r144.py"),
            "runtime": proof["runtime"], "source_sha256": proof["source_sha256"],
            "staging_sha256": proof["staging_sha256"], "proof_receipt_sha256": sha(work / f"proof-{device}/verified.json"),
            "training_audits": subordinate, "physical_runs": physical, "physical_totals": totals,
            "boundary_comparisons": boundaries, "committed_markers": markers,
            "check_count": len(checks), "checks": checks,
            "scope": {"models_deserialized": 0, "FP32_states_deserialized": 0, "new_model_forwards": 0,
                      "comparison": "recorded component digests and exact fresh consumed trace bytes",
                      "constructor_stride_calibration_forwards_not_in_real_photo_totals": True,
                      "recognition_improvement_established": False}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "0"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.work, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: result[key] for key in ("schema", "status", "check_count", "physical_totals")}, sort_keys=True))


if __name__ == "__main__":
    main()
