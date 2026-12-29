"""Pure replay examples for R144; no real detector output or private census."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import census_detector_holdout_r144 as census


def prediction(box, score=.6, points=None):
    return {"bbox_xyxy": list(box), "confidence": score, "class_id": 0,
            "keypoints": points if points is not None else [[0., 0., .1], [0., 0., .1]]}


def reference(box, points=None):
    return {"bbox_xyxy": list(box), "class_id": 0,
            "keypoints": points if points is not None else [[0., 0., 0], [0., 0., 0]]}


def frame(primary, alternate):
    return {"one2one": {"predictions": primary, "final_anchor_ids": list(range(100, 100 + len(primary)))},
            "one2many": {"predictions": alternate, "final_anchor_ids": list(range(200, 200 + len(alternate)))}}


class DetectorHoldoutCensus(unittest.TestCase):
    def test_boundary_recovery_counts_invalid_primary_and_records_rejections(self):
        value = frame([prediction([0, 0, 10, 10]), prediction([50, 50, 50, 60])],
            [prediction([0, 0, 20, 10]), prediction([10, 20, 10, 30]), prediction([0, 0, 10, 10])])
        original = copy.deepcopy(value)
        result = census.census_frames({"fixture": value},
            {"fixture": [reference([10, 0, 20, 10])]}, {"fixture": (100, 100)})
        row = result["proposals"][0]
        self.assertEqual(row["primary_maximum_iou"], .5)
        self.assertEqual((row["before"]["fp"], row["after"]["fp"]), (2, 2))
        self.assertEqual((row["delta_tp"], row["delta_fp"], row["usefulness_label"]), (1, 0, 1))
        self.assertEqual(result["summary"]["eligibility_counts"],
            {"residual_candidate": 1, "invalid_geometry": 1, "primary_conflict": 1})
        self.assertEqual(value, original)

    def test_ambiguity_and_multiple_proposals_do_not_inflate_unique_references(self):
        frames = {
            "ambiguous": frame([], [prediction([0, 0, 20, 10])]),
            "fragments": frame([], [prediction([0, 0, 12, 10]), prediction([8, 0, 20, 10])])}
        gold = {"ambiguous": [reference([0, 0, 10, 10]), reference([10, 0, 20, 10])],
                "fragments": [reference([0, 0, 20, 10])]}
        result = census.census_frames(frames, gold, {k: (100, 100) for k in frames})
        ambiguous = result["proposals"][0]
        self.assertTrue(ambiguous["counterfactual_useful"])
        self.assertIsNone(ambiguous["usefulness_label"])
        summary = result["summary"]
        self.assertEqual((summary["positive_proposals"], summary["distinct_recoverable_references"],
                          summary["positive_photographs"], summary["ambiguous_owner_useful_counterfactuals"]),
                         (2, 1, 1, 1))
        self.assertEqual(result["support_gate"]["status"], "sparse_single_positive_photo_diagnostic")
        self.assertFalse(result["work"]["combined_oracle_policy_constructed"])

    def test_secondary_corner_loss_is_recorded_without_becoming_an_admission_veto(self):
        value = frame([prediction([0, 0, 12, 10], .4, [[0, 10, .9], [20, 10, .9]])],
                      [prediction([8, 0, 20, 10], .8)])
        gold = [reference([0, 0, 20, 10], [[0, 10, 2], [20, 10, 2]])]
        result = census.census_frames({"fixture": value}, {"fixture": gold}, {"fixture": (100, 100)})
        row = result["proposals"][0]
        self.assertEqual(row["category"], "redundant_match_reassignment")
        self.assertEqual(row["matching_reassignments"], [{"reference_id": "fixture/R001",
            "before_prediction_id": "one2one/A100", "after_prediction_id": "one2many/A200"}])
        self.assertEqual(row["corner_changes"]["available_lost"], ["fixture/R001/K0", "fixture/R001/K1"])
        self.assertEqual(row["corner_changes"]["pair_changes"]["5"]["lost"], ["fixture/R001"])

    def test_minimum_photo_support_is_not_a_helper_or_crossfit_authorization(self):
        frames = {k: frame([], [prediction([0, 0, 10, 10]), prediction([70, 70, 80, 80])])
                  for k in ("a", "b")}
        frames["empty"] = frame([], [prediction([30, 30, 40, 40])])
        gold = {"a": [reference([0, 0, 10, 10])],
                "b": [reference([0, 0, 10, 10], [[0, 10, 2], [0, 0, 0]])], "empty": []}
        result = census.census_frames(frames, gold, {k: (100, 100) for k in frames})
        self.assertEqual(result["support_gate"]["status"], "minimal_photo_support_only")
        self.assertEqual(result["summary"]["empty_residual_negatives"], 1)
        self.assertEqual(result["summary"]["known_corner_subgroups"]["1"]["distinct_recoverable_references"], 1)
        self.assertFalse(result["support_gate"]["automatic_crossfit_launch"])
        self.assertFalse(result["support_gate"]["helper_fitting_authorized_by_gate"])
        self.assertEqual(result["work"]["helper_fits"], 0)
        json.dumps(result, allow_nan=False)

    def test_reference_loss_is_recorded_and_never_labeled_useful(self):
        # Exercise the comparison contract independently of whether today's
        # confidence-ordered matcher can produce this identity transition.
        before = {"score": {"tp": 2, "fp": 1}, "owners": {"a": "p1", "b": "p2"},
                  "endpoints": {}, "pairs": {}}
        after = {"score": {"tp": 3, "fp": 1}, "owners": {"b": "p2", "c": "p1", "d": "new"},
                 "endpoints": {}, "pairs": {}}
        result = census.compare_snapshots(before, after)
        self.assertEqual(result["lost_reference_ids"], ["a"])
        self.assertEqual(result["gained_reference_ids"], ["c", "d"])
        self.assertEqual((result["delta_tp"], result["delta_fp"]), (1, 0))
        self.assertFalse(result["counterfactual_useful"])

    def test_scope_and_fixed_postprocessing_contracts_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "inventories"):
            census.census_frames({"a": frame([], [])}, {"b": []}, {"a": (100, 100)})
        with self.assertRaisesRegex(ValueError, "strictly above"):
            census.census_frames({"a": frame([], [prediction([0, 0, 10, 10], .25)])},
                                 {"a": []}, {"a": (100, 100)})
        with self.assertRaisesRegex(ValueError, "suppression boundary"):
            census.census_frames({"a": frame([], [prediction([0, 0, 10, 10]), prediction([0, 0, 10, 10])])},
                                 {"a": []}, {"a": (100, 100)})

    def test_import_requires_no_detector_numerical_or_helper_packages(self):
        code = (f"import sys; sys.path.insert(0, {str(SCRIPTS)!r}); import census_detector_holdout_r144; "
                "assert not ({'torch','torchvision','ultralytics','numpy','sklearn','head_selector_r142',"
                "'run_head_selector_r142','run_residual_selector_r143'} & set(sys.modules))")
        result = subprocess.run([sys.executable, "-S", "-c", code], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_authenticated_boundary_rejects_an_out_of_role_frame_before_any_label_read(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fit = [f"fit_{i:03}" for i in range(113)]
            heldout = [f"held_{i:03}" for i in range(30)]
            manifest = root / "train-manifest.json"
            manifest.write_text(json.dumps({"images": [{"id": i} for i in fit + heldout]}))
            roles = root / "roles.json"
            roles.write_text(json.dumps({"schema": "r144-detector-holdout-data-v1",
                "source_manifest_sha256": census.sha(manifest),
                "split": {"detector_fit": fit, "heldout": heldout},
                "records": [{"id": i} for i in fit + heldout]}))
            binding = {"role_manifest_sha256": census.sha(roles),
                "source_manifest_sha256": census.sha(manifest), "training_receipt_sha256": "1" * 64,
                "model_sha256": "2" * 64, "model_state_sha256": "3" * 64}
            export = root / "proposals.json"
            export.write_text(json.dumps({"schema": "r144-heldout-proposals-v1", "mode": "heldout",
                "reference_labels_used": False, **binding,
                "images": {i: frame([], []) for i in heldout[:-1] + ["outside_heldout_role"]}}))
            receipt = root / "receipt.json"
            receipt.write_text(json.dumps({"status": "complete", "mode": "heldout", "failure": None,
                "labels_read": False, "actual_forward_calls": 30, "completed_images": 30,
                "model_state_unchanged": True, "final_200_pass_training_validated": True,
                **binding, "output_sha256": {export.name: census.sha(export)}}))
            args = SimpleNamespace(roles=roles, export=export, train_data=root,
                                   receipt=None, output=root / "never-created.json")
            with mock.patch.object(census, "parse_pose_labels", side_effect=AssertionError("Label read")) as parsed:
                with self.assertRaisesRegex(ValueError, "Only all thirty heldout TRAIN frames"):
                    census.authenticated_census(args)
            parsed.assert_not_called()
            self.assertFalse(args.output.exists())


if __name__ == "__main__":
    unittest.main()
