"""Append integrity, ownership and frozen discrete sensitivity boundaries."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_reference_amendment_r154 import (
    DELTA_SCHEMA, HEADS, PROTOCOL_SCHEMA, REQUIRED_SOURCES, ROLES,
    amendment_effect, appended_bytes, prepare_amendment, sensitivity_variants,
    sha_bytes, validate_protocol, version_summary,
)
from census_detector_holdout_r144 import _snapshot
from evaluate_pose import parse_pose_labels


def front(box, known=0):
    points = [[box[0], box[3] - 1, 2], [box[2] - 1, box[3] - 1, 2]]
    for index in range(known, 2):
        points[index] = [0, 0, 0]
    return {"class_id": 0, "bbox_xyxy": box, "keypoints": points}


def prediction(box, score, points=None):
    return {**front(box), "confidence": score,
            "keypoints": points or [[box[0] + 1, box[3] - 2, .9], [box[2] - 1, box[3] - 2, .9]]}


def photo(gold, outputs):
    return {"image_id": "fixture", "subgroup": "other29", "fronts": len(gold),
            "snapshots": {role: {head: _snapshot("fixture", gold, outputs,
                [f"{role}/{head}/A{i}" for i in range(len(outputs))], 1280, 720)
                for head in HEADS} for role in ROLES}}


class ReferenceAmendmentTests(unittest.TestCase):
    def amendment_fixture(self, directory):
        # Different whitespace and a missing final newline expose accidental
        # whole-file normalization, reserialization or insertion at an old row.
        original = ("0  .5 .5 .1 .1 0 0 0 0 0 0\n" * 7 +
                    "0\t.5 .5 .1 .1 0 0 0 0 0 0").encode()
        source = Path(directory) / "labels/fixture.txt"
        source.parent.mkdir()
        source.write_bytes(original)
        parsed = parse_pose_labels(original.decode(), 1280, 720)
        row = "0 0.45 0.05 0.1 0.1 0 0 0 0 0 0"
        operation = {"operation": "append_front", "image_id": "fixture",
            "label_relative_path": "labels/fixture.txt", "base_label_sha256": sha_bytes(original),
            "expected_original_fronts": 8, "append_row": row,
            "amended_label_sha256": sha_bytes(appended_bytes(original, row)),
            "bbox_xyxy_px": [512, 0, 640, 72], "keypoints_xyv_px": [[0, 0, 0], [0, 0, 0]]}
        delta = {"schema": DELTA_SCHEMA, "status": "frozen-before-amended-scoring",
                 "historical_reference_version": "fixture-old", "amended_reference_version": "fixture-new",
                 "operations": [operation]}
        protocol = {"reference_versions": {"historical": {"name": "fixture-old", "fronts": 8, "known_endpoints": 0},
                      "amended": {"name": "fixture-new", "fronts": 9, "known_endpoints": 0}},
                    "amendment": {"affected_original_fronts": 8, "added_known_endpoints": 0}}
        records = [{"id": "fixture", "label_relative_path": operation["label_relative_path"],
                    "label_sha256": operation["base_label_sha256"], "front_count": 8, "width": 1280, "height": 720}]
        return protocol, delta, records, {"fixture": parsed}, source, original

    def test_one_append_preserves_eight_original_rows_and_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            protocol, delta, records, gold, source, original = self.amendment_fixture(directory)
            amended, evidence = prepare_amendment(protocol, delta, records, gold, Path(directory))
            self.assertEqual(source.read_bytes(), original)
            self.assertTrue(evidence["amended_bytes"].startswith(original))
            self.assertEqual(evidence["amended_bytes"].splitlines()[:-1], original.splitlines())
            self.assertEqual(amended["fixture"][:-1], gold["fixture"])
            self.assertEqual(len(amended["fixture"]), 9)

    def test_delta_rejects_extra_operation_source_tampering_and_hidden_endpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            protocol, delta, records, gold, source, original = self.amendment_fixture(directory)
            altered = deepcopy(delta)
            altered["operations"].append(deepcopy(altered["operations"][0]))
            with self.assertRaisesRegex(ValueError, "Exactly one"):
                prepare_amendment(protocol, altered, records, gold, Path(directory))
            altered = deepcopy(delta)
            altered["operations"][0]["keypoints_xyv_px"][0] = [512, 60, 2]
            with self.assertRaisesRegex(ValueError, "point slots differ"):
                prepare_amendment(protocol, altered, records, gold, Path(directory))
            source.write_bytes(original.replace(b".5", b".6", 1))
            with self.assertRaisesRegex(ValueError, "checksum differs"):
                prepare_amendment(protocol, delta, records, gold, Path(directory))

    def test_append_is_one_row_and_geometry_is_not_implicitly_widened(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            appended_bytes(b"", "0 0\n0 0")
        with tempfile.TemporaryDirectory() as directory:
            protocol, delta, records, gold, _, _ = self.amendment_fixture(directory)
            delta["operations"][0]["bbox_xyxy_px"][2] += 1
            with self.assertRaisesRegex(ValueError, "frozen original-pixel box differ"):
                prepare_amendment(protocol, delta, records, gold, Path(directory))

    def test_cartesian_sensitivity_fixes_clipped_edge_and_point_slots(self):
        added = front([100, 0, 400, 40], known=2)
        specification = {"enabled": True, "edge_offsets_px": [-2, 0, 2]}
        variants = sensitivity_variants(added, added["bbox_xyxy"], 1280, 720, specification)
        self.assertEqual(len(variants), 27)
        self.assertEqual(len({tuple(row["edge_offsets_px"]) for row in variants}), 27)
        self.assertTrue(all(row["edge_offsets_px"][1] == 0 for row in variants))
        self.assertTrue(all(row["reference"]["keypoints"] == added["keypoints"] for row in variants))
        self.assertEqual(next(row["reference"] for row in variants if row["nominal"]), added)
        self.assertTrue(all(row["reference"]["bbox_xyxy"][1] == 0 for row in variants))

    def test_explicit_peer_case_is_extra_and_frozen_count_or_clipping_cannot_drift(self):
        added = front([100, 0, 400, 40])
        specification = {"enabled": True, "edge_offsets_px": [-2, 0, 2],
                         "additional_frozen_boxes": 1, "expected_variant_count": 28}
        peer = [101, 0, 394, 38]
        variants = sensitivity_variants(added, added["bbox_xyxy"], 1280, 720, specification, [peer])
        self.assertEqual(len(variants), 28)
        self.assertEqual(variants[-1]["family"], "frozen_peer_box")
        self.assertEqual(variants[-1]["edge_offsets_px"], [1, 0, -6, -2])
        self.assertEqual(variants[-1]["reference"]["bbox_xyxy"], peer)
        with self.assertRaisesRegex(ValueError, "frozen protocol count"):
            sensitivity_variants(added, added["bbox_xyxy"], 1280, 720, specification)
        with self.assertRaisesRegex(ValueError, "moved a clipped bound"):
            sensitivity_variants(added, added["bbox_xyxy"], 1280, 720, specification, [[101, 1, 394, 38]])

    def test_confirmed_front_does_not_force_overlap_or_a_true_positive(self):
        old = [front([100, 0, 110, 10])]
        outputs = [prediction([0, 0, 10, 10], .9)]
        before = photo(old, outputs)
        after = photo(old + [front([0, 0, 40, 10])], outputs)
        effects, _ = amendment_effect([before], [after])
        result = effects["all30"]["one2one"]["candidate"]
        self.assertEqual(result["delta"]["tp"], 0)
        self.assertEqual(result["delta"]["fn"], 1)
        self.assertEqual(result["delta"]["fp"], 0)
        self.assertEqual(result["matched_appended_references"], 0)

    def test_append_can_steal_an_existing_owner_and_lose_old_endpoint_availability(self):
        old = [front([0, 0, 20, 10], known=2)]
        outputs = [prediction([0, 0, 10, 10], .9)]
        before, after = photo(old, outputs), photo(old + [front([0, 0, 10, 10])], outputs)
        effects, _ = amendment_effect([before], [after])
        result = effects["all30"]["one2one"]["reference"]
        self.assertEqual(result["delta"]["tp"], 0)
        self.assertEqual(result["delta"]["fn"], 1)
        self.assertEqual(result["lost_matched_existing_references"], 1)
        self.assertEqual(result["matched_appended_references"], 1)
        self.assertEqual(result["ownership_and_endpoint_changes"]["available_endpoints_lost"], 2)
        self.assertFalse(result["all_previous_endpoint_records_unchanged"])

    def test_append_can_reassign_an_existing_match_and_change_paired_corner_errors(self):
        old = [front([0, 0, 20, 10], known=2)]
        outputs = [prediction([0, 0, 10, 10], .9), prediction([10, 0, 20, 10], .8)]
        before, after = photo(old, outputs), photo(old + [front([0, 0, 10, 10])], outputs)
        effects, _ = amendment_effect([before], [after])
        result = effects["all30"]["one2one"]["candidate"]
        self.assertEqual((result["delta"]["tp"], result["delta"]["fp"]), (1, -1))
        self.assertEqual(result["ownership_and_endpoint_changes"]["matched_references_with_different_owner"], 1)
        self.assertEqual(result["ownership_and_endpoint_changes"]["common_endpoint_errors_changed"], 2)
        self.assertFalse(result["all_previous_endpoint_records_unchanged"])
        # Reference arms share these fixture predictions; their same reference
        # endpoint errors remain exactly paired despite the changed edition.
        paired = version_summary([after])["all30"]["one2one"]["endpoint_cohorts"]["common_available"]
        self.assertEqual((paired["count"], paired["unchanged"]), (2, 2))

    def test_protocol_rejects_frontier_reuse_and_unfrozen_or_changed_scoring(self):
        protocol = {"schema": PROTOCOL_SCHEMA, "status": "frozen-before-amended-replay",
            "evaluation": {"photographs": 30, "roles": list(ROLES), "heads": list(HEADS),
                           "subgroups": ["all30", "dominant", "other29"], "confidence_cutoff": .25,
                           "match_iou": .5, "keypoint_confidence_cutoff": .5},
            "reference_versions": {"historical": {"name": "old", "fronts": 910, "known_endpoints": 1659},
                                   "amended": {"name": "new", "fronts": 911, "known_endpoints": 1659}},
            "amendment": {"operation": "append_one_front", "affected_photographs": 1,
                          "affected_original_fronts": 8, "existing_rows_preserved_byte_for_byte": True,
                          "added_known_endpoints": 0}, "score_frontier": {"enabled": False},
            "box_sensitivity": {"enabled": False},
            "inputs": {"source_files_sha256": {key: "a" * 64 for key in REQUIRED_SOURCES}},
            "execution": {"new_detector_forwards": 0, "training_updates": 0, "image_decodes": 0, "threshold_search": False}}
        validate_protocol(protocol)
        for path, value, message in ((["status"], "draft", "not frozen"),
                                    (["score_frontier", "enabled"], True, "does not recompute"),
                                    (["evaluation", "confidence_cutoff"], .3, "scoring policy differs")):
            altered = deepcopy(protocol)
            target = altered
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.assertRaisesRegex(ValueError, message):
                validate_protocol(altered)


if __name__ == "__main__":
    unittest.main()
