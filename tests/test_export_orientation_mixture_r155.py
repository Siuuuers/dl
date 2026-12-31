"""Model-free reference-version, outcome and notebook integration checks."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_orientation_mixture_r155 as exporter
from evaluate_pose import parse_pose_labels


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def raw_json(value):
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()


def source_line(known):
    values = [0, 140 / 1280, 120 / 720, 80 / 1280, 40 / 720]
    values += [100 / 1280, 139 / 720, 2] if known else [0, 0, 0]
    values += [179 / 1280, 139 / 720, 2] if known == 2 else [0, 0, 0]
    return " ".join(format(value, ".17g") for value in values) + "\n"


def capsule_fixture(directory):
    work = Path(directory) / "work"
    work.mkdir()
    plan, records, payload = {"heldout_records": []}, [], {}
    global_index = 0
    append = "0 0.5 0.05 0.2 0.1 0 0 0 0 0 0"
    for index in range(30):
        identity = f"fixture_{index:02}"
        count = 8 if index == 0 else 32 if index < 4 else 31
        rows = []
        for _ in range(count):
            rows.append(source_line(2 if global_index < 772 else 1 if global_index < 887 else 0))
            global_index += 1
        original = "".join(rows).encode()
        relative = "labels/" + identity + ".txt"
        path = work / "heldout" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(original)
        source = {"id": identity, "image_sha256": sha(identity.encode()), "width": 1280, "height": 720,
                  "label_relative_path": relative, "label_sha256": sha(original), "front_count": count}
        plan["heldout_records"].append(source)
        amended = original + append.encode() + b"\n" if index == 0 else original
        parsed = parse_pose_labels(amended.decode(), 1280, 720)
        record = {key: source[key] for key in ("id", "image_sha256", "width", "height", "label_relative_path")}
        record.update(base_label_sha256=source["label_sha256"], base_front_count=count,
                      label_sha256=sha(amended), label_bytes=len(amended), front_count=len(parsed),
                      known_endpoints=sum(point[2] == 2 for row in parsed for point in row["keypoints"]),
                      complete_pairs=sum(all(point[2] == 2 for point in row["keypoints"]) for row in parsed))
        records.append(record)
        payload[relative] = amended
    assert global_index == 910
    first = records[0]
    delta = {"schema": "reference-amendment-r154-delta-v1", "status": "frozen-before-amended-scoring",
             "operations": [{"operation": "append_front", "image_id": first["id"],
                "image_sha256": first["image_sha256"], "label_relative_path": first["label_relative_path"],
                "base_label_sha256": first["base_label_sha256"], "amended_label_sha256": first["label_sha256"],
                "expected_original_fronts": 8, "append_row": append,
                "bbox_xyxy_px": [512, 0, 768, 72], "keypoints_xyv_px": [[0, 0, 0], [0, 0, 0]]}]}
    payload["annotation-delta.json"] = raw_json(delta)
    manifest = {"schema": exporter.REFERENCE_SCHEMA, "reference_version": "R154-C30-911",
                "base_reference_version": "R144-C30-910", "base_role_manifest_sha256": exporter.ROLE_AUDIT_SHA,
                "photographs": 30, "fronts": 911, "known_endpoints": 1659, "complete_pairs": 772,
                "annotation_delta_sha256": sha(payload["annotation-delta.json"]), "records": records}
    payload["manifest.json"] = raw_json(manifest)
    (work / "staging.json").write_bytes(raw_json(plan))
    capsule = Path(directory) / "capsule.zip"
    with zipfile.ZipFile(capsule, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, raw in payload.items():
            archive.writestr(name, raw)
    configuration = {"archive_filename": capsule.name, "archive_sha256": exporter.sha(capsule),
                     "manifest_sha256": sha(payload["manifest.json"]), "version": manifest["reference_version"],
                     **{key: manifest[key] for key in ("photographs", "fronts", "known_endpoints", "complete_pairs")}}
    return work, plan, configuration, payload, capsule


def groups_fixture(all_before=(10, 20), all_after=(9, 19), other_before=(5, 10), other_after=(4, 9),
                   dominant_before=(5, 10), dominant_after=(5, 10)):
    result = {}
    for name, before, after in (("all30", all_before, all_after), ("other29", other_before, other_after),
                                ("dominant", dominant_before, dominant_after)):
        result[name] = {"one2one": {"controls": {
            "reference": {"metrics": dict(zip(("fn", "fp"), before))},
            "candidate": {"metrics": dict(zip(("fn", "fp"), after))}}}}
    return result


class SeparateReferenceTests(unittest.TestCase):
    def test_capsule_stages_complete_new_reference_without_changing_original(self):
        with tempfile.TemporaryDirectory() as directory:
            work, plan, config, payload, capsule = capsule_fixture(directory)
            original = {row["id"]: (work / "heldout" / row["label_relative_path"]).read_bytes()
                        for row in plan["heldout_records"]}
            exporter.prepare_reference(work, capsule, plan, config)
            manifest, gold = exporter.verify_reference(work, plan, config)
            self.assertEqual((len(gold), sum(map(len, gold.values()))), (30, 911))
            self.assertEqual(sum(point[2] == 2 for rows in gold.values() for row in rows for point in row["keypoints"]), 1659)
            self.assertEqual(len(gold[plan["heldout_records"][0]["id"]]), 9)
            self.assertEqual(manifest["complete_pairs"], 772)
            for row in plan["heldout_records"]:
                self.assertEqual((work / "heldout" / row["label_relative_path"]).read_bytes(), original[row["id"]])
            # Idempotent restoration accepts only identical authenticated bytes.
            exporter.prepare_reference(work, capsule, plan, config)

    def test_wrong_capsule_hash_and_extra_archive_member_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            work, plan, config, _, capsule = capsule_fixture(directory)
            altered = {**config, "archive_sha256": "0" * 64}
            with self.assertRaisesRegex(ValueError, "Input identity differs"):
                exporter.prepare_reference(work, capsule, plan, altered)
            with zipfile.ZipFile(capsule, "a") as archive:
                archive.writestr("../unexpected.txt", b"invalid")
            altered = {**config, "archive_sha256": exporter.sha(capsule)}
            with self.assertRaisesRegex(ValueError, "unsafe or unexpected"):
                exporter.prepare_reference(work, capsule, plan, altered)

    def test_manifest_order_and_unrelated_label_change_fail_even_with_updated_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            work, plan, config, payload, _ = capsule_fixture(directory)
            reordered = deepcopy(payload)
            manifest = json.loads(reordered["manifest.json"])
            manifest["records"][1], manifest["records"][2] = manifest["records"][2], manifest["records"][1]
            reordered["manifest.json"] = raw_json(manifest)
            with self.assertRaisesRegex(ValueError, "membership, order"):
                exporter.validate_reference_payload(reordered, plan, work / "heldout",
                                                    {**config, "manifest_sha256": sha(reordered["manifest.json"])})
            unrelated = deepcopy(payload)
            manifest = json.loads(unrelated["manifest.json"])
            record = manifest["records"][1]
            name = record["label_relative_path"]
            unrelated[name] = unrelated[name].replace(b"0.109375", b"0.109376", 1)
            record["label_sha256"], record["label_bytes"] = sha(unrelated[name]), len(unrelated[name])
            unrelated["manifest.json"] = raw_json(manifest)
            with self.assertRaisesRegex(ValueError, "unauthorized evaluation label"):
                exporter.validate_reference_payload(unrelated, plan, work / "heldout",
                                                    {**config, "manifest_sha256": sha(unrelated["manifest.json"])})

    def test_staged_label_tamper_and_historical_census_substitution_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            work, plan, config, payload, capsule = capsule_fixture(directory)
            with self.assertRaisesRegex(ValueError, "census differs"):
                exporter.validate_reference_payload(payload, plan, work / "heldout", {**config, "fronts": 910})
            exporter.prepare_reference(work, capsule, plan, config)
            label = work / exporter.REFERENCE_DIRECTORY / plan["heldout_records"][0]["label_relative_path"]
            label.write_bytes(label.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "Input identity differs"):
                exporter.verify_reference(work, plan, config)


class ProspectiveOutcomeTests(unittest.TestCase):
    def test_joint_gate_requires_one_strict_improvement_and_preservation_is_separate(self):
        equal = exporter.joint_comparison({"fn": 3, "fp": 4}, {"fn": 3, "fp": 4})
        self.assertTrue(equal["neither_count_increases"])
        self.assertFalse(equal["joint_improvement"])
        all_better_other_worse = groups_fixture(other_after=(6, 9), dominant_after=(3, 10))
        flags = exporter.prospective_flags(all_better_other_worse)
        self.assertTrue(flags["primary"]["met_on_reused_C30"])
        self.assertFalse(flags["subgroup_preservation"]["met"])
        dominant_worse = groups_fixture(other_after=(3, 9), dominant_after=(6, 10))
        flags = exporter.prospective_flags(dominant_worse)
        self.assertTrue(flags["primary"]["met_on_reused_C30"])
        self.assertTrue(flags["subgroup_preservation"]["other29"]["joint_improvement"])
        self.assertFalse(flags["subgroup_preservation"]["dominant_misses_not_increased"])
        self.assertFalse(flags["subgroup_preservation"]["met"])

    def test_saved_r150_comparison_rejects_another_reference_edition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            historical = {"schema": "reference-amendment-r154-results-v1", "status": "complete",
                          "fixed025": {"amended": {"reference_version": "different-reference"}}}
            path = root / "historical.json"
            path.write_bytes(raw_json(historical))
            configuration = {"source_path": path.name, "source_sha256": exporter.sha(path),
                             "reference_version": "R154-C30-911"}
            with patch.object(exporter, "ROOT", root), self.assertRaisesRegex(ValueError, "another reference version"):
                exporter.historical_saved_r150(configuration, {"version": "R154-C30-911"}, groups_fixture())


class NotebookContractTests(unittest.TestCase):
    def test_six_cells_compile_and_retain_separate_reference_and_recovery_adapters(self):
        import build_orientation_mixture_r155_notebook as builder
        for name in ("SETUP", "PREPARE", "GATES", "TRAIN", "EVALUATE", "DELIVER"):
            compile(getattr(builder, name), name, "exec")
        self.assertIn('"prepare-reference"', builder.PREPARE)
        self.assertIn('reference["archive_sha256"]', builder.PREPARE)
        self.assertIn("training.restore_completed", builder.GATES)
        self.assertNotIn("recovery.restore_completed", builder.GATES)
        self.assertNotIn("historical_R144_comparison", builder.EVALUATE)
        self.assertIn("prospective_subgroup_preservation", builder.EVALUATE)
        self.assertIn("full-decoder", Path(exporter.__file__).read_text())

    def test_draft_has_no_claimed_pin_and_stops_before_any_notebook_action(self):
        import build_orientation_mixture_r155_notebook as builder
        with patch.object(builder, "source_files", return_value={}):
            notebook = builder.build(draft=True)
        code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertEqual(len(code), 6)
        self.assertIsNone(notebook["metadata"]["source_commit"])
        self.assertTrue(notebook["metadata"]["execution_disabled"])
        self.assertTrue("".join(code[0]["source"]).startswith("raise RuntimeError"))
        with self.assertRaisesRegex(ValueError, "published immutable source commit"):
            builder.build("unpublished-placeholder")
        with self.assertRaisesRegex(ValueError, "must not claim"):
            builder.build("1" * 40, draft=True)


if __name__ == "__main__":
    unittest.main()
