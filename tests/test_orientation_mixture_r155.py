"""Model-free R155 contracts; synthetic observations, no images or model calls."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import orientation_mixture_r155 as t


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def tensor(shape, token):
    return {"dtype": "torch.float32", "shape": shape, "sha256": digest(token)}


VISIBLE = hashlib.sha256(struct.pack("<ff", 2., 0.)).hexdigest()
FLIPPED = hashlib.sha256(struct.pack("<ff", 0., 2.)).hexdigest()


def record(index):
    source_id = f"synthetic_{index:03d}"
    return {"id": source_id, "source_index": index, "phase": index % 6,
            "front_count": 1, "known_corners": 1,
            "views": {str(angle): {
                "image_sha256": digest((source_id, angle, "image")),
                "label_sha256": digest((source_id, angle, "label")),
                "rgb_sha256": digest((source_id, angle, "rgb")),
                "visibility_sha256": VISIBLE, "hflipped_visibility_sha256": FLIPPED,
            } for angle in (-20, 0, 20)}}


def augmentation(source_id, image_index, resolution):
    draws = []
    for domain, method, owner, function, line, direction, args in t.trace_helper._expected_draws():
        args = [0., 0.] if args is None else args
        if domain == "numpy":
            value = {"array_dtype": "float64", "shape": [3], "values": [0., 0., 0.]}
        else:
            value = .75 if method == "random" else (args[0] + args[1]) / 2
        draws.append({"domain": domain, "method": method, "owner": owner, "function": function,
                      "line": line, "direction": direction, "args": args, "kwargs": {}, "value": value})

    def private_nodes(boundary):
        nodes = []
        for index, name in enumerate(["Compose", *[name for name, _ in t.trace_helper.ALBU_LEAVES]]):
            nodes.append({"path": "compose" if index == 0 else f"transform/{index-1}",
                "type": name, "seed": 47,
                "py_random": {"alias": f"generator/{2*index}", "type": "Random",
                              "state_sha256": digest((boundary, index, "py"))},
                "random_generator": {"alias": f"generator/{2*index+1}", "type": "Generator",
                                     "bit_generator": "PCG64", "state_sha256": digest((boundary, index, "np"))}})
        return nodes

    return {"schema": t.trace_helper.SCHEMA, "image_index": image_index, "image_id": source_id,
        "source_image": {"shape": [resolution, resolution, 3], "dtype": "uint8", "sha256": digest((source_id, "zero-canvas"))},
        "source_labels_sha256": digest((source_id, "zero-labels")),
        "global_before": {"python_sha256": digest("py-before"), "numpy_sha256": digest("np-before")},
        "global_after": {"python_sha256": digest("py-after"), "numpy_sha256": digest("np-after")},
        "native_draws": draws,
        "albumentations": [{"process_initial_seed": 47, "before": private_nodes("before"), "after": private_nodes("after"),
            "applied_params": [{"name": name, "p": probability, "applied": False, "params": {}}
                               for name, probability in t.trace_helper.ALBU_LEAVES]}]}


def batch(role, indices=(0, 2), *, epoch=1, batch_index=0, resolution=1472):
    records = [record(index) for index in indices]
    ids = [item["id"] for item in records]
    row = {"batch_index": batch_index, "epoch": epoch, "image_ids": ids,
           "finite_views": [], "augmentation_trace": [], "image_tensors_by_image": {},
           "labels_by_image": {}, "target_retention": {}}
    for position, item in enumerate(records):
        source_id, index = item["id"], item["source_index"]
        angle = t.finite_angle(role, epoch, index)
        view = item["views"][str(angle)]
        row["finite_views"].append({"source_id": source_id, "epoch": epoch, "role": role,
            "source_index": index, "phase": t.finite_phase(epoch, index), "angle_clockwise": angle,
            "view_image_sha256": view["image_sha256"], "view_label_sha256": view["label_sha256"],
            "decoded_rgb_sha256": view["rgb_sha256"], "input_resolution": resolution,
            "fronts_before_native": 1, "known_endpoints_before_native": 1})
        row["augmentation_trace"].append(augmentation(source_id, batch_index * 2 + position, resolution))
        row["image_tensors_by_image"][source_id] = tensor([3, resolution, resolution], (source_id, angle, "consumed-image"))
        row["labels_by_image"][source_id] = {
            "cls": tensor([1, 1], (source_id, "class")),
            "bboxes": tensor([1, 4], (source_id, angle, "box")),
            "keypoints": tensor([1, 2, 3], (source_id, angle, "points")),
        }
        row["target_retention"][source_id] = {"fronts": 1, "known_endpoints": 1, "visibility_sha256": VISIBLE}
    row["image_tensor"] = tensor([len(ids), 3, resolution, resolution], json.dumps(row["image_tensors_by_image"], sort_keys=True))
    row["consumed_tensor_sha256"] = digest(json.dumps([row["image_tensor"], row["labels_by_image"]], sort_keys=True))
    return row


class FixedSchedules(unittest.TestCase):
    def test_all_coordinates_match_declared_nested_contrast_and_old_full_schedule(self):
        full, reduced, changed, shared = Counter(), Counter(), Counter(), Counter()
        patterns = Counter()
        for index in range(113):
            local = Counter()
            for epoch in range(1, 36):
                a = t.finite_angle("reference", epoch, index)
                b = t.finite_angle("candidate", epoch, index)
                self.assertEqual(a, (-20, 0, 20)[(epoch - 1 + index % 3) % 3])
                full[a] += 1
                reduced[b] += 1
                local[b] += 1
                (shared if a == b else changed)[(a, b)] += 1
            patterns[tuple(local[a] for a in (-20, 0, 20))] += 1
        self.assertEqual(full, {-20: 1318, 0: 1319, 20: 1318})
        self.assertEqual(reduced, {-20: 659, 0: 2637, 20: 659})
        self.assertEqual(shared, {(-20, -20): 659, (0, 0): 1319, (20, 20): 659})
        self.assertEqual(changed, {(-20, 0): 659, (20, 0): 659})
        self.assertEqual(patterns, {(6, 23, 6): 75, (6, 24, 5): 19, (5, 24, 6): 19})
        self.assertEqual(t.expected_pair_exposure()["shared_angle_presentations"], 2637)
        self.assertEqual(t.expected_pair_exposure(1)["shared_angle_presentations"], 75)
        self.assertEqual(t.ANGLES, (-20, 0, 20))

    def test_fixed_budget_has_the_same_native_alignment_as_r150(self):
        import orientation_training_r150 as historical
        value = t.expected_budget()
        self.assertEqual(value, historical.expected_budget())
        self.assertEqual((value["images"], value["batches"], value["steps"]), (3955, 1995, 76))
        self.assertEqual((value["last_update_zero_based_batch"], value["pending_batches_after_final_update"]), (1994, 0))
        self.assertEqual(t.criterion_boundary(35), {"updates": 35, "o2m": .1, "o2o": .9})

    def test_rejects_unregistered_coordinates_roles_and_stage_schedule_changes(self):
        for role, epoch, index in (("third", 1, 0), ("candidate", 0, 0), ("reference", 36, 0),
                                    ("reference", 1, -1), ("reference", 1, 113), ("reference", True, 0)):
            with self.subTest(role=role, epoch=epoch, index=index), self.assertRaises(RuntimeError):
                t.finite_angle(role, epoch, index)
        plan = t.schedule_plan()
        t.verify_schedule_plan(plan)
        changes = [deepcopy(plan) for _ in range(4)]
        changes[0]["phase_count"] = 3
        changes[1]["slot_schedules"]["candidate"][2] = 20
        changes[2]["angle_occurrences"]["reference"]["0"] = 3955
        changes[3]["paired_exposure"]["shared_angle_presentations"] -= 1
        for changed in changes:
            with self.assertRaises(RuntimeError):
                t.verify_schedule_plan(changed)


class ObservedPairing(unittest.TestCase):
    def test_preprocessing_wrapper_hashes_actual_individual_synthetic_tensor_bytes(self):
        import numpy as np

        class SyntheticTensor:
            """Only the observer's tensor-read interface; no framework/model execution."""
            dtype = "torch.float32"

            def __init__(self, values):
                self.values = np.asarray(values, dtype=np.float32)
                self.shape = self.values.shape

            def __len__(self):
                return len(self.values)

            def __getitem__(self, key):
                return SyntheticTensor(self.values[key])

            def __eq__(self, value):
                return self.values == value

            def detach(self):
                return self

            def cpu(self):
                return self

            def contiguous(self):
                return self

            def numpy(self):
                return np.ascontiguousarray(self.values)

        images = np.arange(24, dtype=np.float32).reshape(2, 3, 2, 2)
        supplied = {"im_file": ["synthetic_000.png", "synthetic_002.png"],
                    "img": SyntheticTensor(images), "batch_idx": SyntheticTensor([0, 1]),
                    "cls": SyntheticTensor([[0], [0]]), "bboxes": SyntheticTensor(np.zeros((2, 4))),
                    "keypoints": SyntheticTensor(np.zeros((2, 2, 3)))}
        observed = t.consumed_trace(supplied)
        for index, source_id in enumerate(("synthetic_000", "synthetic_002")):
            self.assertEqual(observed["image_tensors_by_image"][source_id]["sha256"],
                             hashlib.sha256(images[index].tobytes()).hexdigest())
        self.assertNotEqual(observed["image_tensors_by_image"]["synthetic_000"],
                            observed["image_tensors_by_image"]["synthetic_002"])
        self.assertIn("labels_by_image", observed)
        self.assertIn("consumed_tensor_sha256", observed)

    def test_mixed_batch_checks_shared_final_pixels_and_labels(self):
        left, right = batch("reference"), batch("candidate")
        for row in (left, right):
            t.verify_consumed_input_descriptors(row, 1472)
        self.assertEqual(t.compare_batch(left, right)["shared_angle_presentations"], 1)
        source_id = right["image_ids"][0]
        wrong = deepcopy(right)
        wrong["image_tensors_by_image"][source_id]["sha256"] = digest("wrong-shared-image")
        with self.assertRaisesRegex(RuntimeError, "Shared-angle final image"):
            t.compare_batch(left, wrong)
        wrong = deepcopy(right)
        wrong["labels_by_image"][source_id]["keypoints"]["sha256"] = digest("wrong-shared-target")
        with self.assertRaisesRegex(RuntimeError, "Shared-angle final label"):
            t.compare_batch(left, wrong)

    def test_changed_slots_may_legitimately_have_equal_final_tensors(self):
        left, right = batch("reference"), batch("candidate")
        source_id = right["image_ids"][1]
        right["image_tensors_by_image"][source_id] = deepcopy(left["image_tensors_by_image"][source_id])
        right["labels_by_image"][source_id] = deepcopy(left["labels_by_image"][source_id])
        self.assertEqual(t.compare_batch(left, right)["changed_transitions"], {"20->0": 1})

    def test_shared_complete_batch_still_binds_whole_tensor_digest(self):
        left, right = batch("reference", (0, 1)), batch("candidate", (0, 1))
        self.assertEqual(t.compare_batch(left, right)["shared_angle_presentations"], 2)
        right["consumed_tensor_sha256"] = digest("wrong-batch")
        with self.assertRaisesRegex(RuntimeError, "Entire shared-angle batch"):
            t.compare_batch(left, right)

    def test_nuisance_draw_and_phase_changes_fail_even_with_matching_final_hashes(self):
        left, right = batch("reference"), batch("candidate")
        changed = deepcopy(right)
        flip = next(d for d in changed["augmentation_trace"][0]["native_draws"]
                    if d["owner"] == "RandomFlip" and d["direction"] == "horizontal")
        flip["value"] = .65
        with self.assertRaisesRegex(RuntimeError, "Realized non-treatment augmentation"):
            t.compare_batch(left, changed)
        changed = deepcopy(right)
        changed["finite_views"][0]["phase"] = 1
        with self.assertRaisesRegex(RuntimeError, "six-slot schedule"):
            t.compare_batch(left, changed)

    def test_missing_per_image_descriptor_is_not_replaced_by_batch_hash(self):
        row = batch("candidate")
        del row["image_tensors_by_image"][row["image_ids"][0]]
        with self.assertRaisesRegex(RuntimeError, "Per-image consumed tensor inventory"):
            t.verify_consumed_input_descriptors(row, 1472)

    def test_actual_target_loss_and_unpermuted_visibility_fail(self):
        row = batch("candidate", (0,))
        plan = {"records": [record(0)]}
        source_id = row["image_ids"][0]
        t.verify_consumed_targets(row, plan, full_resolution=True)
        wrong = deepcopy(row)
        wrong["target_retention"][source_id]["known_endpoints"] = 0
        with self.assertRaisesRegex(RuntimeError, "changed a target"):
            t.verify_consumed_targets(wrong, plan, full_resolution=True)
        flip = next(d for d in row["augmentation_trace"][0]["native_draws"]
                    if d["owner"] == "RandomFlip" and d["direction"] == "horizontal")
        flip["value"] = .25
        with self.assertRaisesRegex(RuntimeError, "changed a target"):
            t.verify_consumed_targets(row, plan, full_resolution=True)
        row["target_retention"][source_id]["visibility_sha256"] = FLIPPED
        t.verify_consumed_targets(row, plan, full_resolution=True)

    def test_full_source_pass_rejects_a_duplicate_replacing_the_last_source(self):
        records = [record(index) for index in range(113)]
        plan = {"records": records, "source_fit_ids": [r["id"] for r in records]}
        rows = [batch("candidate", tuple(range(start, min(start+2, 113))), batch_index=start//2)
                for start in range(0, 113, 2)]
        progress = {"role": "candidate", "recipe": {"imgsz": 1472}, "epochs": [1], "batches": 57, "images": 113}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            path.write_bytes(b"".join(t.encoded(row) for row in rows))
            self.assertEqual(t.verify_trace(path, plan, progress)["images"], 113)
            rows[-1] = batch("candidate", (111,), batch_index=56)
            path.write_bytes(b"".join(t.encoded(row) for row in rows))
            with self.assertRaisesRegex(RuntimeError, "every F source once"):
                t.verify_trace(path, plan, progress)


class VersionAndReferenceGates(unittest.TestCase):
    def configured(self):
        value = json.loads((ROOT / t.PROTOCOL).read_bytes())
        value["status"] = "qualified-for-exploratory-training"
        value["source_commit"] = "a" * 40
        value["evaluation"]["historical_saved_r150"]["source_sha256"] = digest("historical-result")
        return value

    def validate(self, value):
        qualified = {"status": "complete", "qualification": {"qualified_for_exploratory_all_F": True}}
        with patch.object(t, "read", side_effect=[value, qualified]), \
             patch.object(t, "recipe", return_value=value["recipe"]), \
             patch.object(t, "checked", side_effect=lambda path, expected: Path(path)):
            return t.protocol()

    def test_protocol_requires_ready_status_source_commit_and_exact_reference(self):
        value = self.configured()
        self.assertEqual(self.validate(value)["evaluation"]["reference"], t.EVALUATION_REFERENCE)
        changes = [deepcopy(value) for _ in range(7)]
        changes[0]["status"] = "implementation-under-review"
        changes[1]["source_commit"] = None
        changes[2]["evaluation"]["reference"]["fronts"] = 910
        changes[3]["arms"]["candidate"]["slot_angles_clockwise"][3] = -20
        changes[4]["evaluation"]["match_iou"] = .75
        changes[5]["evaluation"]["point_confidence_cutoff"] = .75
        changes[6]["evaluation"]["forwards_total"] = 90
        for changed in changes:
            with self.assertRaises(RuntimeError):
                self.validate(changed)

    def test_even_cpu_pilot_requires_authenticated_separate_reference(self):
        value = self.configured()
        verifier = Mock(side_effect=ValueError("reference not staged"))
        with patch.dict(sys.modules, {"export_orientation_mixture_r155": SimpleNamespace(verify_reference=verifier)}), \
             patch.object(t, "protocol", return_value=value):
            with self.assertRaisesRegex(ValueError, "reference not staged"):
                t.prior_gates(Path("synthetic-work"), "reference", "cpu-pilot", {"device": "cpu"})
            verifier.side_effect = None
            verifier.return_value = ({}, {})
            gates = t.prior_gates(Path("synthetic-work"), "reference", "cpu-pilot", {"device": "cpu"})
            self.assertEqual(gates, {"evaluation-reference": t.EVALUATION_REFERENCE["manifest_sha256"]})

    def test_saved_inference_toggle_does_not_replace_branch_capability(self):
        description = {"model": "PoseModel", "head": "Pose26", "scale": "s", "classes": 1,
            "keypoint_shape": [2, 3], "end2end": True, "one2one_branches_present": True,
            "reg_max": 1, "input_channels": 3, "strides": [8, 16, 32], "state_tensors": 879,
            "inference_one2one_enabled": False}
        t.require_warm_start_architecture(description)
        with self.assertRaises(RuntimeError):
            t.require_warm_start_architecture({**description, "one2one_branches_present": False})


class CompletedArchiveIsolation(unittest.TestCase):
    def make_run(self, out, schema=t.SCHEMA):
        names = ("consumed-batches.jsonl", "fit/results.csv", "fit/weights/last.pt", "fit/args.yaml")
        for name in names:
            t.recovery.write(out / name, b"Synthetic artifact, never loaded as a model.\n")
        receipt = {"schema": schema, "status": "complete", "mode": "train", "role": "reference",
            "epochs": list(range(1, 36)), "source_sha256": {"synthetic.py": digest("source")},
            "staging_sha256": digest("staging"), "artifacts": {name: t.sha(out / name) for name in names}}
        t.recovery.write(out / "receipt.json", t.encoded(receipt))

    def test_completed_r155_roundtrip_readback_and_republication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out, storage = root / "run", root / "backup"
            self.make_run(out)
            completed = t.persist_completed(storage, out)
            marker = t.verify_completed(completed)
            self.assertEqual(marker["schema"], "orientation-mixture-r155-completed-v1")
            self.assertEqual(t.persist_completed(storage, out), completed)
            restored = t.restore_completed(storage, root / "restored")
            for name in marker["files"]:
                self.assertEqual((restored / name).read_bytes(), (out / name).read_bytes())
            with self.assertRaisesRegex(RuntimeError, "Existing run preserved"):
                t.restore_completed(storage, restored)
            (completed / "fit/weights/last.pt").write_bytes(b"corrupted synthetic artifact")
            with self.assertRaisesRegex(RuntimeError, "File identity differs"):
                t.verify_completed(completed)

    def test_r150_receipt_cannot_be_published_as_r155_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_run(root / "run", schema="orientation-training-r150-training-v1")
            with self.assertRaisesRegex(RuntimeError, "not the R155"):
                t.persist_completed(root / "backup", root / "run")
            self.assertFalse((root / "backup/completed").exists())
            self.assertEqual(len(list((root / "backup").glob("completed.tmp-*"))), 1)


if __name__ == "__main__":
    unittest.main()
