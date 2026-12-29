"""Data-role safeguards independent of detector execution or evaluation data."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import random
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import detector_holdout_data_r144 as data


class DetectorHoldoutDataContracts(unittest.TestCase):
    def test_checksum_failure_precedes_other_source_access(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train-manifest.json"
            path.write_bytes(b"{}\n")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                data.audit_and_split(path, Path(directory) / "missing-prior.json")

    def test_source_label_contract_rejects_guessing_and_invalid_geometry(self):
        good = b"0 .5 .5 .5 .5 .3 .7 2 0 0 0\n"
        self.assertEqual(data.label_statistics(good)["corner_counts"], {"0": 0, "1": 1, "2": 0})
        for bad in (b"0 .5 .5 .5 .5 .3 .7 2 .6 .7 0\n",
                    b"0 .1 .5 .5 .5 0 0 0 0 0 0\n",
                    b"0 .5 .5 .5 .5 nan .7 2 0 0 0\n",
                    b"0 .5 .5 .5 .5 .9 .7 2 0 0 0\n"):
            with self.subTest(label=bad), self.assertRaises(ValueError):
                data.label_statistics(bad)
        self.assertTrue(data.label_statistics(b"")["empty"])

    def test_roles_are_disjoint_complete_and_keep_empties_in_both_groups(self):
        records = [{"id": f"new_{i:06d}", "empty": i < 13} for i in range(106)]
        records += [{"id": f"old_{i:06d}", "empty": False} for i in range(31)]
        records += [{"id": f"frame_{i:04d}", "empty": False} for i in range(6)]
        before = deepcopy(records)
        first = data.assign_roles(records)
        shuffled = deepcopy(records)
        random.Random(531).shuffle(shuffled)
        self.assertEqual(data.assign_roles(shuffled), first)
        self.assertEqual(records, before)
        fit = {r["id"] for r in first if r["role"] == "detector_fit"}
        heldout = {r["id"] for r in first if r["role"] == "heldout"}
        self.assertFalse(fit & heldout)
        self.assertEqual(fit | heldout, {r["id"] for r in records})
        self.assertEqual((len(fit), len(heldout)), (113, 30))
        self.assertEqual(sum(r["empty"] for r in first if r["id"] in fit), 10)
        self.assertEqual(sum(r["empty"] for r in first if r["id"] in heldout), 3)
        for stratum, quota in data.HELDOUT_QUOTAS.items():
            group = [r for r in first if r["stratum"] == stratum]
            self.assertEqual(sum(r["role"] == "heldout" for r in group), quota)
            chosen = [r["rank_sha256"] for r in group if r["role"] == "heldout"]
            excluded = [r["rank_sha256"] for r in group if r["role"] == "detector_fit"]
            self.assertLess(max(chosen), min(excluded))
        with self.assertRaisesRegex(ValueError, "Duplicate image IDs"):
            data.assign_roles(records + [records[0]])

    def test_decoded_duplicate_detection_and_reads_preserve_source_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / "images").mkdir()
            (base / "labels").mkdir()
            image = Image.new("RGB", (8, 6), (14, 27, 39))
            records = []
            before = {}
            for index, compression in enumerate((0, 9)):
                photo_id = f"new_{index:06d}"
                buffer = BytesIO()
                image.save(buffer, format="PNG", compress_level=compression)
                raw = buffer.getvalue()
                image_name, label_name = photo_id + ".png", photo_id + ".txt"
                (base / "images" / image_name).write_bytes(raw)
                (base / "labels" / label_name).write_bytes(b"")
                entry = {"id": photo_id, "split": "train", "image_file": image_name,
                         "label_file": label_name, "image_sha256": data.sha256(raw),
                         "label_sha256": data.sha256(b""), "image_bytes": len(raw),
                         "source_kind": "fixture", "source": {"path": image_name}}
                original = deepcopy(entry)
                record = data.audit_photo(base, entry)
                self.assertEqual(entry, original)
                record["role"] = "detector_fit" if index == 0 else "heldout"
                records.append(record)
                before[base / "images" / image_name] = raw
                before[base / "labels" / label_name] = b""
            audit = data.duplicate_audit(records)
            self.assertEqual(audit["image_ids"], [])
            self.assertEqual(audit["encoded_images"], [])
            self.assertEqual(len(audit["decoded_rgb"]), 1)
            self.assertTrue(audit["decoded_rgb"][0]["cross_role"])
            self.assertEqual({path: path.read_bytes() for path in before}, before)


if __name__ == "__main__":
    unittest.main()
