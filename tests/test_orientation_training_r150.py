"""Model-free R150 contract tests; synthetic raster/tensor fixtures only."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import orientation_training_r150 as t
import orientation_state_r150 as recovery


class BudgetAndSchedule(unittest.TestCase):
    def test_saved_inference_toggle_is_distinct_from_training_branch_capability(self):
        description = {"model": "PoseModel", "head": "Pose26", "scale": "s", "classes": 1,
                       "keypoint_shape": [2, 3], "end2end": True, "one2one_branches_present": True,
                       "reg_max": 1, "input_channels": 3, "strides": [8, 16, 32], "state_tensors": 879,
                       "inference_one2one_enabled": False}
        t.require_warm_start_architecture(description)
        with self.assertRaises(RuntimeError):
            t.require_warm_start_architecture({**description, "one2one_branches_present": False})
        with self.assertRaises(RuntimeError):
            t.require_warm_start_architecture({**description, "state_tensors": 878})

    def test_native_update_alignment_and_finite_exposure(self):
        import numpy as np
        budget = t.expected_budget()
        last, observed = -1, []
        for index in range(35 * 57):
            accumulation = int(max(1, np.interp(index, [0, 171], [1, 32]).round())) if index <= 171 else 32
            if index - last >= accumulation:
                observed.append(index)
                last = index
        self.assertEqual(observed, budget["optimizer_batch_indices"])
        self.assertEqual((len(observed), last), (76, 1994))
        self.assertEqual(budget["pending_batches_after_final_update"], 0)
        self.assertEqual(t.schedule_counts(), {"-20": 1318, "0": 1319, "20": 1318})
        for source in range(113):
            dose = Counter(t.finite_angle("candidate", epoch, source) for epoch in range(1, 36))
            self.assertEqual(sorted(dose.values()), [11, 12, 12])
            self.assertTrue(all(t.finite_angle("reference", epoch, source) == 0 for epoch in range(1, 36)))
        self.assertEqual(t.criterion_boundary(35), {"updates": 35, "o2m": .1, "o2o": .9})

    def test_notebook_cells_compile_without_execution(self):
        import build_orientation_training_r150_notebook as builder
        for name in ("SETUP", "PREPARE", "GATES", "TRAIN", "EVALUATE", "DELIVER"):
            compile(getattr(builder, name), name, "exec")
        with self.assertRaises(ValueError):
            builder.build("unpublished-placeholder")


class FiniteTargetRetention(unittest.TestCase):
    def test_original_scale_raster_unknown_mask_and_actual_flip(self):
        import cv2
        import numpy as np
        from orientation_sensitivity_r146 import render_view, transform_gold
        from ultralytics.data.augment import RandomPerspective, RandomFlip, Format
        from ultralytics.utils.instance import Instances
        source = np.full((720, 1280, 3), 114, np.uint8)
        source[300:330, 510:720] = [45, 100, 220]
        gold = [{"bbox_xyxy": [500., 280., 730., 340.], "keypoints": [[510., 330., 2], [0., 0., 0.]]}]
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            record = {"id": "synthetic", "source_index": 0, "views": {}, "front_count": 1, "known_corners": 1}
            for angle in t.ANGLES:
                raster, matrix = render_view(source, angle)
                target = transform_gold(gold, matrix)[0]
                box = target["bbox_xyxy"]
                values = [0, (box[0]+box[2])/2/t.CANVAS, (box[1]+box[3])/2/t.CANVAS,
                          (box[2]-box[0])/t.CANVAS, (box[3]-box[1])/t.CANVAS]
                for x, y, visibility in target["keypoints"]:
                    values += [x/t.CANVAS, y/t.CANVAS, visibility] if visibility else [0, 0, 0]
                image, label = work / f"view{angle}.png", work / f"view{angle}.txt"
                self.assertTrue(cv2.imwrite(str(image), cv2.cvtColor(raster, cv2.COLOR_RGB2BGR)))
                label.write_text(" ".join(format(v, ".12g") for v in values) + "\n")
                visible = np.array([[2., 0.]], np.float32)
                record["views"][str(angle)] = {"image": image.name, "label": label.name,
                    "image_sha256": t.sha(image), "label_sha256": t.sha(label), "rgb_sha256": hashlib.sha256(raster.tobytes()).hexdigest(),
                    "visibility_sha256": hashlib.sha256(visible.tobytes()).hexdigest(),
                    "hflipped_visibility_sha256": hashlib.sha256(visible[:, ::-1].copy().tobytes()).hexdigest()}
            plan = {"records": [record]}
            finite = t.FiniteView(work, plan, "candidate", lambda: 1, t.CANVAS)
            result = finite({"im_file": "synthetic.png", "img": source.copy()})
            self.assertEqual(result["img"].shape, (1472, 1472, 3))
            expected_raster, _ = render_view(source, -20)
            self.assertTrue(np.array_equal(cv2.cvtColor(result["img"], cv2.COLOR_BGR2RGB), expected_raster))
            rp = RandomPerspective(degrees=0, scale=0, translate=0, shear=0, perspective=0, size=(t.CANVAS, t.CANVAS))
            parameters = {"M": np.eye(3, dtype=np.float32), "size": (1472, 1472), "orig_shape": (1472, 1472), "scale": 1.}
            result = rp.apply_instances(result, parameters)
            flip = RandomFlip(p=1., direction="horizontal", flip_idx=[1, 0])
            result = flip.apply_instances(result, {"flip": True, "h": 1472, "w": 1472, "direction": "horizontal", "flip_idx": [1, 0]})
            actual = result["instances"].keypoints[..., 2].copy()
            event = finite.take_batch(["synthetic"])[0]
            row = {"image_ids": ["synthetic"], "finite_views": [event],
                   "augmentation_trace": [{"native_draws": [{"owner": "RandomFlip", "direction": "horizontal", "value": .25}]}],
                   "labels_by_image": {"synthetic": {"cls": {"shape": [1, 1]}}},
                   "target_retention": {"synthetic": {"fronts": 1, "known_endpoints": 1,
                        "visibility_sha256": hashlib.sha256(actual.tobytes()).hexdigest()}}}
            t.verify_consumed_targets(row, plan, full_resolution=True)
            lost = deepcopy(row)
            lost["target_retention"]["synthetic"]["known_endpoints"] = 0
            with self.assertRaises(RuntimeError):
                t.verify_consumed_targets(lost, plan, full_resolution=True)
            stale_mask = deepcopy(row)
            stale_mask["target_retention"]["synthetic"]["visibility_sha256"] = record["views"]["-20"]["visibility_sha256"]
            with self.assertRaises(RuntimeError):
                t.verify_consumed_targets(stale_mask, plan, full_resolution=True)


class RecoveryGeneration(unittest.TestCase):
    def test_equal_epoch_republication_keeps_current_pointer_and_rejects_rewind(self):
        import torch
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            out, storage = work / "out", work / "durable"
            for name in recovery.PARTS[1:]:
                path = out / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"synthetic artifact\n")
            identity = {"schema": "synthetic-test-identity"}
            state = {"epoch": 2, "synthetic_tensor": torch.tensor([1., 2.])}
            progress = {"epochs": [1, 2]}
            previous = recovery.publish(storage, out, identity, {**state, "epoch": 1}, {"epochs": [1]})[0]
            destinations = [recovery.publish(storage, out, identity, state, progress)[0] for _ in range(3)]
            self.assertTrue(destinations[-1].exists())
            self.assertTrue(previous.exists())
            self.assertEqual(recovery.select_checkpoint(storage), destinations[-1])
            self.assertEqual(len(list(storage.glob("epoch-*-*"))), 2)
            marker = json.loads((storage / "latest.json").read_bytes())
            self.assertEqual(marker["directory"], destinations[-1].name)
            with self.assertRaises(RuntimeError):
                recovery.publish(storage, out, identity, {**state, "epoch": 1}, {"epochs": [1]})


if __name__ == "__main__":
    unittest.main()
