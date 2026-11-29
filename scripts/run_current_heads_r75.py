#!/usr/bin/env python3
"""Compare the two trained PR158 pose heads on fixed full-image inputs."""
import argparse
import ast
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

sys.dont_write_bytecode = True
import audit_current_assignment_r74 as inputs74
import audit_score_assignment_r65 as native65
import run_training_label_comparison_r61 as scoring
from evaluate_pose import _prediction_records, parse_pose_labels
from run_corner_average_r58 import clipped_prediction_indices

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = "docs/thesis/evidence/current-heads-r75/protocol.json"
RESEARCH_PATH = "docs/thesis/research-current-heads-r75.md"
RESULT_NAME = "baomai-current-heads-r75-results.zip"
HEADS = ("one2many", "one2one")
VIEWS = ("original", "reflected")
EXTRA_NATIVE = {
    "utils/nms.py": "386cd0e3e38fddef5d434fbcfd58264bedfa37295534e9a2b7174a3436d4db62",
    "utils/ops.py": "499672757c9463187ce2b354585a9ada28325e57178f4bc3307d9548bd552089",
    "engine/results.py": "72456e4911b4ec25e80d1ff33c42a51843f332891a8d33fa9aa0cf203ac78293",
    "models/yolo/detect/predict.py": "1711eaacf6f577d5277e0933a5437881e2c3ba833d13358d3dc4244424b5edc2",
    "models/yolo/pose/predict.py": "8f0ce1afb26df2d30c38c5e7a550377cfa23c334cb0effba6927672779335c3e",
}
need, sha, read, encoded, frozen, checked = (
    inputs74.need, inputs74.sha, inputs74.read, inputs74.encoded, inputs74.frozen, inputs74.checked)


def protocol():
    return {
        "schema": "current-heads-r75-protocol-v1",
        "question": "Does the already-trained one2one path improve the joint recognition result on the current PR158 checkpoint?",
        "historical_context": "Replication of the earlier PR121 head probe on a different checkpoint and reference; not a new duplicate-removal mechanism.",
        "checkpoint_sha256": inputs74.MODEL_SHA,
        "reference_manifest_sha256": inputs74.REFERENCE_SHA,
        "photos": 20, "fronts": 658, "known_corner_groups": [18, 57, 583],
        "training": False, "optimizer_updates": 0, "annotation_edits": False,
        "model_mode": "unfused CPU FP32 eval, all parameters frozen; both raw heads from each shared full-model forward",
        "image_forwards": 40, "warmup_image_forwards": 0,
        "views": list(VIEWS), "input_shape": [1, 3, 736, 1280],
        "preprocessing": "1280x720 original or horizontal reflection; native LetterBox(auto=True,stride=32,scaleup=False,new_shape=(1280,1280)); RGB CHW /255",
        "native_paths": {"one2many": "native decoded xywh plus NMS at IoU0.70",
                         "one2one": "native decoded xyxy and top300 postprocess, confidence filter, no ordinary NMS"},
        "evaluation": {**scoring.PROTOCOL, "primary_reference": "r73", "sensitivity_references": [],
                       "native_nms_iou": {"one2many": .7, "one2one": None},
                       "common_postclip_suppression": True,
                       "outputs": ["original", "two_view"],
                       "candidate_description": "native one2one path with unchanged downstream postclip suppression and corner averaging"},
        "no_threshold_sweep": True, "no_cross_head_ensemble": True,
        "forward_evidence": "input and full decoded tensor hashes, all above-cutoff one2many candidates, one2one native top300 rows, selected anchor IDs and preclip rows",
        "verification": "cached native-stage replay, independent fixed-geometry coordinate reconstruction, full score/association/suppression replay; no new model forwards",
        "invalid_outputs": "finite clipped nonpositive boxes retained as invalid other extras; never silently removed",
        "selection": "No automatic promotion; compare misses, all extras, duplicate subset, known corners, complete pairs, invalid outputs and empty photographs together.",
        "development_only": True,
        "native_source_hashes": {**native65.NATIVE_FILES, **EXTRA_NATIVE},
    }


def source_files(root):
    pending = {Path(__file__).name, "build_current_heads_r75_notebook.py"}
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        path = root / "scripts" / name
        need(path.is_file() and not path.is_symlink(), "Missing source: " + name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = [x.name for x in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for module in modules:
                candidate = module.split(".")[0] + ".py"
                if (root / "scripts" / candidate).is_file():
                    pending.add(candidate)
    return {"scripts/" + name: sha(root / "scripts" / name) for name in sorted(seen)}


def fixed_files(root):
    paths = [PROTOCOL_PATH, RESEARCH_PATH, inputs74.R73 + "/manifest.json",
             inputs74.R69 + "/traces.json.gz"]
    paths += [str(p.relative_to(root)) for p in sorted((root / inputs74.R73 / "labels").glob("*.txt"))]
    return {name: sha(root / name) for name in paths}


def source_check(root, commit, driver_sha):
    need(root == ROOT and re.fullmatch("[0-9a-f]{40}", commit or "") and commit != "0" * 40,
         "Complete immutable source commit required")
    need(re.fullmatch("[0-9a-f]{64}", driver_sha or ""), "Complete driver SHA256 required")
    need(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() == commit,
         "Wrong source commit")
    need(not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=root, text=True).strip(),
         "Changed source preserved; use a clean pinned checkout")
    checked(Path(__file__), driver_sha)
    need(read(root / PROTOCOL_PATH) == protocol(), "Published protocol differs")
    return {"commit": commit, "driver_sha256": driver_sha,
            "files_sha256": {**source_files(root), **fixed_files(root)}, "clean_checkout": True}


def prepare(root, work, inputs, source, download):
    prefix = f"https://raw.githubusercontent.com/Siuuuers/dl/{inputs74.RETURN_COMMIT}/{inputs74.RETURN_PATH}"
    obtain = inputs74.obtain
    archive_path = obtain(prefix + "baomai-training-label-comparison-r61-results.zip", inputs / inputs74.ARCHIVE_NAME,
                          inputs74.ARCHIVE_SHA, download)
    manifest_path = obtain(prefix + "return-manifest.json", inputs / "pr158-return-manifest.json", inputs74.MANIFEST_SHA, download)
    spec = read(manifest_path)["models"]["reviewed_labels"]
    need(spec["model_sha256"] == inputs74.MODEL_SHA and spec["model_bytes"] == inputs74.MODEL_BYTES,
         "Checkpoint inventory differs")
    model_path = inputs / inputs74.MODEL_NAME
    if not model_path.exists():
        pieces = []
        for part in spec["parts"]:
            wrapper = obtain(prefix + part["file"], inputs / part["file"], part["sha256"], download)
            with ZipFile(wrapper) as archive:
                need(archive.namelist() == [part["member"]] and archive.testzip() is None, "Model wrapper differs")
                value = archive.read(part["member"])
            need(len(value) == part["member_bytes"] and hashlib.sha256(value).hexdigest() == part["member_sha256"], "Model part differs")
            pieces.append(value)
        frozen(model_path, b"".join(pieces))
    checked(model_path, inputs74.MODEL_SHA)
    frozen(work / "models" / inputs74.MODEL_NAME, model_path.read_bytes())
    with ZipFile(archive_path) as archive:
        value = archive.read("plan.json")
    need(hashlib.sha256(value).hexdigest() == inputs74.PLAN_SHA, "PR158 plan differs")
    prior = json.loads(value)
    images = sorted((r for r in prior["roles"]["reviewed_labels"] if r["split"] == "val"), key=lambda r: r["id"])
    reference = read(checked(root / inputs74.R73 / "manifest.json", inputs74.REFERENCE_SHA))
    need(len(images) == 20 and {r["id"] for r in images} == set(reference["files"]), "Image membership differs")
    entries = []
    for row in images:
        item = reference["files"][row["id"]]
        need(row["image_sha256"] == item["image_sha256"], "Reference image differs")
        image = obtain(f"https://media.githubusercontent.com/media/Siuuuers/dl/{inputs74.IMAGE_COMMIT}/{row['image_source']}",
                       inputs / "images" / (row["id"] + ".png"), row["image_sha256"], download)
        need(native65.r61.image_size(image.read_bytes()) == (1280, 720), "Source geometry differs")
        label = checked(root / inputs74.R73 / item["path"], item["sha256"])
        entry = {"id": row["id"], "image": "images/" + row["id"] + ".png", "image_source": row["image_source"],
                 "image_sha256": row["image_sha256"], "label": "labels/" + row["id"] + ".txt", "label_sha256": item["sha256"]}
        frozen(work / "dataset" / entry["image"], image.read_bytes())
        frozen(work / "dataset" / entry["label"], label.read_bytes())
        entries.append(entry)
    plan = {"schema": "current-heads-r75-plan-v1", "source": source, "protocol": protocol(), "entries": entries,
            "checkpoint_sha256": inputs74.MODEL_SHA, "PR158_plan_sha256": inputs74.PLAN_SHA}
    frozen(work / "plan.json", encoded(plan))
    verify_stage(work, source)
    print("Prepared the exact checkpoint and 20 photographs. No model inference has run.", flush=True)


def verify_stage(work, source):
    plan = read(work / "plan.json")
    need(plan["source"] == source and plan["protocol"] == protocol(), "Plan source/protocol differs")
    checked(work / "models" / inputs74.MODEL_NAME, inputs74.MODEL_SHA)
    references = {}
    for row in plan["entries"]:
        checked(work / "dataset" / row["image"], row["image_sha256"])
        label = checked(work / "dataset" / row["label"], row["label_sha256"])
        references[row["id"]] = parse_pose_labels(label.read_text(), 1280, 720, row["id"])
    groups = Counter(sum(p[2] > 0 for p in target["keypoints"]) for rows in references.values() for target in rows)
    need(len(references) == 20 and dict(groups) == {0: 18, 1: 57, 2: 583} and sum(not rows for rows in references.values()) == 3,
         "Reference inventory differs")
    return plan, references


def mapped_records(rows):
    """Independent fixed-geometry inverse letterbox, preserving invalid boxes."""
    import numpy as np
    values = np.asarray(rows, dtype=np.float32).copy()
    need(values.ndim == 2 and values.shape[1] == 12 and np.isfinite(values).all(), "Native rows differ")
    values[:, [1, 3, 7, 10]] -= np.float32(8)
    values[:, [0, 2, 6, 9]] = np.clip(values[:, [0, 2, 6, 9]], 0, 1280)
    values[:, [1, 3, 7, 10]] = np.clip(values[:, [1, 3, 7, 10]], 0, 720)
    return [{"class_id": int(r[5]), "bbox_xyxy": r[:4].tolist(), "confidence": float(r[4]),
             "keypoints": r[6:].reshape(2, 3).tolist()} for r in values]


def stage_output(array, end2end):
    import torch
    import torchvision  # Select the same pinned native NMS operator as the previous CPU controls.
    from ultralytics.utils import nms
    rows, indices = nms.non_max_suppression(torch.as_tensor(array).clone(), conf_thres=.25, iou_thres=.7,
                                          classes=None, agnostic=False, max_det=300, nc=1,
                                          end2end=end2end, rotated=False, return_idxs=True)
    # Native ordinary NMS creates float-typed empty index tensors. Preserve all
    # rows and index values while making empty and nonempty identities indexable.
    return rows, [index.to(dtype=torch.long) for index in indices]


def collect(root, work, source):
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.models.yolo.pose import PosePredictor
    plan, references = verify_stage(work, source)
    folder = work / "results"
    need(not folder.exists(), "Existing results preserved; choose a fresh work directory")
    runtime = native65.native_contract()
    expected = {"torch": "2.10.0+cpu", "torchvision": "0.25.0+cpu", "ultralytics": "8.4.182",
                "numpy": "2.4.6", "opencv-python": "5.0.0.93", "Pillow": "13.0.0"}
    need(runtime["packages"] == expected, "Pinned CPU package versions differ")
    for name, digest in EXTRA_NATIVE.items():
        checked(Path(ultralytics.__file__).parent / name, digest)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = YOLO(str(work / "models" / inputs74.MODEL_NAME)).model.float().to("cpu").eval()
    model.requires_grad_(False)
    head = model.model[-1]
    need(type(head).__name__ == "Pose26" and head.nc == 1 and head.reg_max == 1 and list(head.kpt_shape) == [2, 3], "Wrong model contract")
    need(all(value is not None for branch in (head.one2many, head.one2one) for value in branch.values()), "Checkpoint lacks a trained head")
    head.end2end = False
    head.max_det = 300
    head.agnostic_nms = False
    predictor = PosePredictor(overrides={"task": "pose", "mode": "predict", "device": "cpu", "verbose": False})
    predictor.model = SimpleNamespace(names=model.names, kpt_shape=head.kpt_shape)
    before = native65.state_hash(model)
    counter = {"forwards": 0}
    def count_forward(module, args):
        counter["forwards"] += 1
    handle = model.register_forward_pre_hook(count_forward)
    letterbox = LetterBox(new_shape=(1280, 1280), auto=True, stride=32, scaleup=False)
    prior_traces = read(root / inputs74.R69 / "traces.json.gz")
    predictions = {branch: {view: {} for view in VIEWS} for branch in HEADS}
    arrays, traces = {}, []
    started = time.perf_counter()
    with torch.inference_mode():
        for row in plan["entries"]:
            image = cv2.imread(str(work / "dataset" / row["image"]))
            need(image is not None and image.shape == (720, 1280, 3), "Decoded photograph differs")
            for view, raster in (("original", image), ("reflected", np.ascontiguousarray(image[:, ::-1]))):
                processed = letterbox(image=raster)
                tensor = torch.from_numpy(np.ascontiguousarray(processed[:, :, ::-1].transpose(2, 0, 1))).float()[None] / 255
                need(list(tensor.shape) == [1, 3, 736, 1280], "Input tensor geometry differs")
                tensor_hash = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
                need(tensor_hash == prior_traces[view][row["id"]]["input_tensor_sha256"], "R69 input continuity differs")
                head.end2end = False
                primary, raw = model(tensor)
                need(set(raw) == set(HEADS), "Shared forward lacks either native head")
                for branch in HEADS:
                    head.end2end = branch == "one2one"
                    decoded = head._inference(raw[branch])
                    need(tuple(decoded.shape) == (1, 11, 19320) and decoded.dtype == torch.float32 and torch.isfinite(decoded).all(), "Decoded head contract differs")
                    if branch == "one2many":
                        need(torch.equal(primary, decoded), "Native default decode differs from shared-head decode")
                        full_stage = decoded.clone()
                        pool_ids = (decoded[0, 4] > .25).nonzero().flatten()
                        cached = decoded[:, :, pool_ids].cpu().numpy().copy()
                        # Native NMS recognizes a six-column final dimension as end-to-end rows.
                        # A zero-score padding candidate preserves replay when exactly six survive.
                        if cached.shape[-1] == 6:
                            cached = np.concatenate([cached, np.zeros((1, 11, 1), dtype=np.float32)], axis=2)
                        detections, selected = stage_output(full_stage, False)
                        replayed, replay_selected = stage_output(cached, False)
                        anchors = selected[0].flatten()
                        need(torch.equal(detections[0], replayed[0]) and torch.equal(anchors, pool_ids[replay_selected[0].flatten()]),
                             "Above-cutoff native-NMS replay differs")
                    else:
                        full_stage = head.postprocess(decoded.permute(0, 2, 1))
                        need(tuple(full_stage.shape) == (1, 300, 12), "Native one2one top-k contract differs")
                        _, _, pool_ids = head.get_topk_index(decoded[:, 4:5].permute(0, 2, 1), 300)
                        pool_ids = pool_ids[0]
                        reconstructed = torch.cat([decoded[0, :4, pool_ids].T, decoded[0, 4, pool_ids, None],
                                                   torch.zeros((300, 1)), decoded[0, 5:, pool_ids].T], dim=1)
                        need(torch.equal(full_stage[0], reconstructed), "Native top-k row/anchor mapping differs")
                        cached = full_stage.cpu().numpy().copy()
                        detections, selected = stage_output(cached, True)
                        anchors = pool_ids[selected[0].flatten()]
                    rows = detections[0].clone()
                    result = predictor.construct_result(rows.clone(), tensor, raster, row["id"] + ".png")
                    records = _prediction_records(result)
                    need(records == mapped_records(rows.numpy()), "Independent inverse-letterbox reconstruction differs")
                    predictions[branch][view][row["id"]] = records
                    key = branch + "/" + view + "/" + row["id"]
                    arrays[key + "/stage_input"] = cached
                    arrays[key + "/pool_anchor_ids"] = pool_ids.cpu().numpy()
                    arrays[key + "/selected_anchor_ids"] = anchors.cpu().numpy()
                    arrays[key + "/preclip_rows"] = rows.cpu().numpy()
                    traces.append({"head": branch, "view": view, "image_id": row["id"], "array_prefix": key,
                                   "image_sha256": row["image_sha256"], "input_tensor_sha256": tensor_hash,
                                   "full_decoded_sha256": hashlib.sha256(decoded.numpy().tobytes()).hexdigest(),
                                   "decoded_shape": list(decoded.shape), "above_cutoff_candidates": int((decoded[0, 4] > .25).sum()),
                                   "native_outputs": len(records), "native_output_cap_reached": len(records) == 300,
                                   "invalid_clipped_output_ids": [i + 1 for i in clipped_prediction_indices(records)],
                                   "native_anchor_indices": anchors.tolist(), "model_forward_number": counter["forwards"],
                                   "native_coordinate_reconstruction_exact": True})
                head.end2end = False
            print(f"Completed {counter['forwards']}/40 shared forwards; both native heads recorded.", flush=True)
    handle.remove()
    need(counter["forwards"] == 40 and native65.state_hash(model) == before
         and all(p.grad is None for p in model.parameters()) and all(not m.training for m in model.modules()),
         "Frozen execution invariant differs")
    runtime.update(device="cpu", cpu_threads=torch.get_num_threads(), cpu_interop_threads=torch.get_num_interop_threads(),
                   elapsed_seconds=time.perf_counter() - started, image_forwards=40, warmup_image_forwards=0,
                   state_sha256_before=before, state_sha256_after=native65.state_hash(model),
                   native_source_hashes={**native65.NATIVE_FILES, **EXTRA_NATIVE},
                   timing_interpretation="Execution receipt only; no latency comparison.")
    folder.mkdir(parents=True)
    np.savez_compressed(folder / "native-stage-arrays.npz", **arrays)
    write_json(folder / "native-predictions.json.gz", predictions)
    write_json(folder / "traces.json", traces)
    write_json(folder / "runtime.json", runtime)
    measurement, details = score(references, predictions)
    write_json(folder / "measurement.json", measurement)
    write_json(folder / "details.json.gz", details)
    summary = make_summary(measurement, details, references, runtime, source)
    write_json(folder / "summary.json", summary)
    verify(root, work, source)
    print(json.dumps(summary["rows"], indent=2), flush=True)


def write_json(path, value):
    payload = encoded(value)
    frozen(path, gzip.compress(payload, mtime=0) if str(path).endswith(".gz") else payload)


def score(references, predictions):
    measurement, details = scoring.score_native({"r73": references}, predictions, baseline="one2many")
    measurement["protocol"] = protocol()["evaluation"]
    return measurement, details


def make_summary(measurement, details, references, runtime, source):
    rows, changes = [], {}
    for branch in HEADS:
        for output in ("original", "two_view"):
            value = measurement["references"]["r73"][branch][output]
            cases = details["cases"]["r73"][branch][output]
            by_known = {}
            for known in (0, 1, 2):
                selected = [c for c in cases if sum(p[2] > 0 for p in references[c["image"]][c["reference_index"]]["keypoints"]) == known]
                by_known[str(known)] = {"fronts": len(selected), "matched": sum(c["detected"] for c in selected)}
            predictions = details["predictions"][branch][output]
            rows.append({"head": branch, "output": output, "misses": value["detection"]["fn"],
                         "extras": value["detection"]["fp"], "duplicates": value["detection"]["duplicate_fp"],
                         "pair5": value["pairs"]["within5"], "pair10": value["pairs"]["within10"], "pair_denominator": 583,
                         "invalid_outputs": sum(len(clipped_prediction_indices(p)) for p in predictions.values()),
                         "empty_image_outputs": sum(len(predictions[i]) for i, targets in references.items() if not targets),
                         "known_corner_groups": by_known})
    for output in ("original", "two_view"):
        old = details["cases"]["r73"]["one2many"][output]
        new = details["cases"]["r73"]["one2one"][output]
        changes[output] = {"gained_reference_ids": [], "lost_reference_ids": []}
        for a, b in zip(old, new):
            need((a["image"], a["reference_index"]) == (b["image"], b["reference_index"]), "Case order differs")
            identity = a["image"] + "/R" + str(a["reference_index"] + 1).zfill(3)
            if not a["detected"] and b["detected"]:
                changes[output]["gained_reference_ids"].append(identity)
            if a["detected"] and not b["detected"]:
                changes[output]["lost_reference_ids"].append(identity)
    return {"schema": "current-heads-r75-results-v1", "completed": True, "source": source,
            "protocol": protocol(), "rows": rows, "detection_changes": changes,
            "complete_pair_changes": measurement["paired_changes"]["r73"]["one2one"],
            "runtime": runtime, "automatic_promotion": False,
            "interpretation": "Fixed-cutoff development replication using the same unfused checkpoint and shared forwards; not an independent test-set or historical fused-array equivalence claim."}


def verify(root, work, source):
    import numpy as np
    import torch
    plan, references = verify_stage(work, source)
    folder = work / "results"
    predictions = read(folder / "native-predictions.json.gz")
    traces = read(folder / "traces.json")
    need(len(traces) == 80, "Native branch-view inventory differs")
    arrays = np.load(folder / "native-stage-arrays.npz", allow_pickle=False)
    reconstructed = {h: {v: {} for v in VIEWS} for h in HEADS}
    for trace in traces:
        key = trace["array_prefix"]
        rows, kept = stage_output(arrays[key + "/stage_input"], trace["head"] == "one2one")
        need(np.array_equal(rows[0].numpy(), arrays[key + "/preclip_rows"]), "Native stage rows do not replay")
        anchors = arrays[key + "/pool_anchor_ids"][kept[0].flatten().numpy()]
        need(np.array_equal(anchors, arrays[key + "/selected_anchor_ids"]) and anchors.tolist() == trace["native_anchor_indices"], "Native stage identities do not replay")
        reconstructed[trace["head"]][trace["view"]][trace["image_id"]] = mapped_records(rows[0].numpy())
    arrays.close()
    need(reconstructed == predictions, "All native coordinate records do not reconstruct")
    measurement, details = score(references, reconstructed)
    need(measurement == read(folder / "measurement.json") and details == read(folder / "details.json.gz"), "Downstream scoring replay differs")
    need(sum(len(cases) for branch in details["cases"]["r73"].values() for cases in branch.values()) == 2632,
         "Reference-case row inventory differs")
    runtime = read(folder / "runtime.json")
    need(runtime["image_forwards"] == 40 and runtime["warmup_image_forwards"] == 0 and runtime["state_sha256_before"] == runtime["state_sha256_after"], "Execution inventory differs")
    need(make_summary(measurement, details, references, runtime, source) == read(folder / "summary.json"), "Summary replay differs")
    receipt = {"schema": "current-heads-r75-verification-v1", "passed": True, "source_commit": source["commit"],
               "branch_views_replayed": 80, "scored_head_output_rows": 4, "reference_case_rows": 2632,
               "native_records_reconstructed": sum(t["native_outputs"] for t in traces),
               "additional_model_forwards": 0, "additional_optimizer_updates": 0,
               "native_stage_and_anchor_ids_exact": True, "independent_inverse_letterbox_exact": True,
               "full_association_suppression_and_scoring_replay_exact": True,
               "files_sha256": {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file() and p.name != "verification.json"}}
    write_json(folder / "verification.json", receipt)
    print("Verified all 80 native branch-views and all 4 downstream measurement rows without model inference.", flush=True)
    return receipt


def package(root, work, source):
    verify(root, work, source)
    entries = {"plan.json": (work / "plan.json").read_bytes(), "protocol.json": (root / PROTOCOL_PATH).read_bytes()}
    for path in sorted((work / "results").iterdir()):
        if path.is_file():
            entries[path.name] = path.read_bytes()
    for name, expected in source["files_sha256"].items():
        entries["source/" + name] = checked(root / name, expected).read_bytes()
    entries["package-validation.json"] = encoded({"completed": True, "source_commit": source["commit"],
        "files": {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()} for name, data in sorted(entries.items())}})
    path = work / RESULT_NAME
    need(not path.exists(), "Existing archive preserved")
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for name, data in sorted(entries.items()):
            archive.writestr(name, data)
    with ZipFile(path) as archive:
        need(archive.testzip() is None and set(archive.namelist()) == set(entries) and all(archive.read(k) == v for k, v in entries.items()), "Archive verification failed")
    frozen(work / "archive-receipt.json", encoded({"filename": path.name, "sha256": sha(path), "bytes": path.stat().st_size,
        "source_commit": source["commit"], "members": len(entries), "completed": True}))
    print(json.dumps(read(work / "archive-receipt.json"), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify", "package"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--driver-sha", required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    root, work, inputs = args.root.resolve(), args.work.resolve(), args.inputs.resolve()
    source = source_check(root, args.source_commit, args.driver_sha)
    if args.action == "prepare":
        prepare(root, work, inputs, source, args.download)
    elif args.action == "run":
        collect(root, work, source)
    elif args.action == "verify":
        verify(root, work, source)
    else:
        package(root, work, source)


if __name__ == "__main__":
    main()
