"""Independent auditor boundary fixtures; no production scoring imports."""
import ast
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_reference_amendment_r154 as audit


def reference(box, points=None):
    return {"class_id": 0, "bbox_xyxy": list(box),
            "keypoints": deepcopy(points if points is not None else [[0, 0, 0], [0, 0, 0]])}


def output(box, confidence=.9, points=None):
    return {"class_id": 0, "bbox_xyxy": list(box), "confidence": confidence,
            "keypoints": deepcopy(points if points is not None else [[0, 0, .9], [0, 0, .9]])}


def snapshot(refs, predictions, width=100, height=100):
    return audit.reconstruct_snapshot("fixture", refs, predictions,
        [f"fixture-output-{i}" for i in range(len(predictions))], width, height)


def photo(refs, predictions, subgroup="other29"):
    return {"image_id": "fixture", "subgroup": subgroup, "fronts": len(refs),
            "snapshots": {role: {head: snapshot(refs, predictions) for head in audit.HEADS} for role in audit.ROLES}}


class IndependentAuditTests(unittest.TestCase):
    def test_module_has_no_repository_or_production_scoring_imports(self):
        tree = ast.parse(Path(audit.__file__).read_text())
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module.split(".")[0])
        self.assertTrue(set(imports) <= {"__future__", "argparse", "collections", "copy", "datetime", "gzip",
            "hashlib", "itertools", "json", "math", "pathlib", "platform", "stat", "sys", "zipfile", "numpy"})

    def test_equal_scores_and_equal_iou_use_original_indices(self):
        refs = [reference([0, 0, 10, 10]), reference([0, 0, 10, 10])]
        predictions = [output([0, 0, 10, 10]), output([0, 0, 10, 10])]
        result = snapshot(refs, predictions)
        self.assertEqual([(p["prediction_index"], p["gold_index"]) for p in result["score"]["matches"]], [(0, 0), (1, 1)])
        self.assertEqual(result["owners"], {"fixture/R001": "fixture-output-0", "fixture/R002": "fixture-output-1"})

    def test_score_order_and_endpoint_slot_order_are_preserved(self):
        refs = [reference([0, 0, 10, 10], [[1, 1, 2], [8, 1, 2]]),
                reference([20, 0, 30, 10], [[21, 1, 2], [28, 1, 2]])]
        predictions = [output([0, 0, 10, 10], .7, [[2, 1, .9], [10, 1, .9]]),
                       output([20, 0, 30, 10], .9, [[24, 1, .9], [32, 1, .9]])]
        result = snapshot(refs, predictions)
        self.assertEqual([p["prediction_index"] for p in result["score"]["matches"]], [1, 0])
        self.assertEqual(result["score"]["endpoint_errors_px"], [3.0, 4.0, 1.0, 2.0])
        self.assertEqual(list(result["endpoints"]), ["fixture/R001/K0", "fixture/R001/K1", "fixture/R002/K0", "fixture/R002/K1"])

    def test_half_iou_is_inclusive_and_greedy_is_not_maximum_matching(self):
        exact_boundary = snapshot([reference([0, 0, 10, 10])], [output([0, 0, 5, 10])])
        self.assertEqual(exact_boundary["score"]["tp"], 1)
        refs = [reference([0, 0, 10, 10]), reference([4, 0, 14, 10])]
        result = snapshot(refs, [output([1, 0, 11, 10], .9), output([0, 0, 9, 10], .8)])
        self.assertEqual(result["score"]["tp"], 1)
        self.assertEqual(result["score"]["duplicate_fp"], 1)
        self.assertEqual(result["score"]["unmatched_gold_indices"], [1])

    def test_invalid_boxes_remain_other_extras_with_original_indices(self):
        predictions = [output([-1, 0, 10, 10], .99), output([0, 0, 10, 10], .9),
                       output([0, 0, 10, 10], .8), output([30, 0, 40, 10], .7)]
        result = snapshot([reference([0, 0, 10, 10])], predictions)
        score = result["score"]
        self.assertEqual((score["prediction_count"], score["tp"], score["fp"], score["duplicate_fp"], score["other_fp"]), (4, 1, 3, 1, 2))
        self.assertEqual(score["unmatched_prediction_indices"], [0, 2, 3])
        self.assertEqual(score["duplicate_prediction_indices"], [2])
        self.assertEqual(score["other_fp_prediction_indices"], [0, 3])
        self.assertEqual(score["matches"][0]["prediction_index"], 1)
        self.assertEqual(score["invalid_prediction_reasons"], {0: "outside_original_image"})

    def test_corner_threshold_is_inclusive_but_image_border_is_exclusive(self):
        refs = [reference([0, 0, 20, 20], [[1, 1, 2], [19, 1, 2]])]
        result = snapshot(refs, [output([0, 0, 20, 20], points=[[1, 1, .5], [100, 1, .9]])])
        self.assertEqual(result["score"]["returned_endpoints"], 1)
        self.assertEqual(result["score"]["endpoint_errors_px"], [0.0])
        self.assertFalse(result["pairs"]["fixture/R001"]["available"])
        result = snapshot(refs, [output([0, 0, 20, 20], points=[[None, 1, .9], [19, 1, .49999]])])
        self.assertEqual(result["score"]["returned_endpoints"], 0)

    def test_unknown_slots_do_not_gain_an_endpoint_denominator(self):
        result = snapshot([reference([0, 0, 10, 10])], [output([0, 0, 10, 10])])
        self.assertEqual(result["score"]["tp"], 1)
        self.assertEqual(result["score"]["visible_endpoints"], 0)
        self.assertIsNone(result["score"]["endpoint_coverage"])
        self.assertEqual(result["endpoints"], {})
        self.assertEqual(result["pairs"], {})

    def test_semantic_append_does_not_force_true_positive(self):
        refs = [reference([0, 0, 10, 10])]
        predictions = [output([0, 0, 10, 10]), output([30, 0, 34, 10], .8)]
        before = photo(refs, predictions)
        after = photo([*refs, reference([30, 0, 40, 10])], predictions)
        result = audit.summarize_amendment([before], [after])["all30"]["one2one"]["reference"]
        self.assertEqual(result["matched_appended_references"], 0)
        self.assertEqual(result["delta"]["tp"], 0)
        self.assertEqual(result["delta"]["fn"], 1)
        self.assertEqual(result["delta"]["fp"], 0)

    def test_append_can_reassign_owner_without_increasing_true_positives(self):
        old_refs = [reference([0, 0, 10, 10], [[1, 1, 2], [9, 1, 2]])]
        predictions = [output([1, 0, 11, 10], points=[[1, 1, .9], [9, 1, .9]])]
        before, after = photo(old_refs, predictions), photo([*old_refs, reference([1, 0, 11, 10])], predictions)
        effect = audit.summarize_amendment([before], [after])["all30"]["one2one"]["reference"]
        self.assertEqual(effect["matched_appended_references"], 1)
        self.assertEqual(effect["lost_matched_existing_references"], 1)
        self.assertEqual(effect["delta"]["tp"], 0)
        self.assertEqual(effect["delta"]["returned_endpoints"], -2)
        self.assertFalse(effect["all_previous_endpoint_records_unchanged"])

    def test_endpoint_quantiles_are_pooled_and_not_photo_averaged(self):
        first = snapshot([reference([0, 0, 10, 10], [[1, 1, 2], [9, 1, 2]])],
                         [output([0, 0, 10, 10], points=[[1, 1, .9], [9, 1, .9]])])
        second = snapshot([reference([20, 0, 30, 10], [[21, 1, 2], [0, 0, 0]])],
                          [output([20, 0, 30, 10], points=[[41, 1, .9], [0, 0, .9]])])
        result = audit.pooled_summary([first, second])["metrics"]
        self.assertEqual(result["returned_endpoints"], 3)
        self.assertEqual(result["conditional_median_error_px"], 0.0)
        self.assertEqual(result["conditional_p95_error_px"], 18.0)

    def test_label_parser_keeps_unknown_zero_and_image_x_order(self):
        valid = audit.parse_reference(b"0 .5 .5 .2 .2 0 0 0 .6 .6 2\n", 100, 100)
        self.assertEqual(valid[0]["keypoints"], [[0.0, 0.0, 0], [60.0, 60.0, 2]])
        with self.assertRaisesRegex(audit.AuditFailure, "Unknown endpoint"):
            audit.parse_reference(b"0 .5 .5 .2 .2 .1 0 0 0 0 0\n", 100, 100)
        with self.assertRaisesRegex(audit.AuditFailure, "image-X"):
            audit.parse_reference(b"0 .5 .5 .2 .2 .6 .6 2 .4 .6 2\n", 100, 100)

    def test_cartesian_uses_exact_parsed_nominal_and_peer_is_explicit(self):
        nominal = reference([10.000000001, 0, 30.000000001, 10.000000001])
        specification = {"edge_offsets_px": [-2, 0, 2], "additional_frozen_boxes": 1, "expected_variant_count": 28}
        result = audit.enumerate_sensitivity(nominal, [10, 0, 30, 10], 100, 100, specification, [[12, 0, 27, 9]])
        self.assertEqual(len(result), 28)
        self.assertEqual(sum(case["nominal"] for case in result), 1)
        self.assertTrue(all(case["reference"]["keypoints"] == [[0, 0, 0], [0, 0, 0]] for case in result))
        self.assertTrue(all(case["reference"]["bbox_xyxy"][1] == 0 for case in result))
        self.assertEqual(result[0]["reference"]["bbox_xyxy"][0], 8.000000001)
        self.assertEqual(result[-1]["reference"]["bbox_xyxy"], [12, 0, 27, 9])
        with self.assertRaisesRegex(audit.AuditFailure, "clipped bound"):
            audit.enumerate_sensitivity(nominal, [10, 0, 30, 10], 100, 100, specification, [[12, 1, 27, 9]])

    def test_accepted_score_boundary_and_final_order(self):
        frame = {"one2one": {"predictions": [output([0, 0, 10, 10], .25)], "final_anchor_ids": [7]}}
        with self.assertRaisesRegex(audit.AuditFailure, "Accepted class or score"):
            audit.accepted_outputs(frame, "reference", "one2one", 100, 100, audit.Checks())
        frame["one2one"] = {"predictions": [output([20, 0, 30, 10], .7), output([0, 0, 10, 10], .9)], "final_anchor_ids": [12, 3]}
        predictions, identities = audit.accepted_outputs(frame, "reference", "one2one", 100, 100, audit.Checks())
        self.assertEqual(identities, ["reference/one2one/A12", "reference/one2one/A3"])
        self.assertEqual([prediction["confidence"] for prediction in predictions], [.7, .9])


if __name__ == "__main__":
    unittest.main()
