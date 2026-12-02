#!/usr/bin/env python3
"""Read-only audit of the R110 amendment images against the returned R104 run."""
import argparse
import hashlib
import json
from pathlib import Path


AMENDED_IMAGE_IDS = (
    "new_000008", "new_000009", "new_000011", "new_000056",
    "new_000058", "new_000086", "new_000088", "new_000089",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--return-root", type=Path, required=True)
    p.add_argument("--atlas-json", type=Path, required=True)
    p.add_argument("--original-images", type=Path, required=True)
    p.add_argument("--amend-zip", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    s = json.loads((a.return_root / "staging.json").read_text())
    atlas = json.loads(a.atlas_json.read_text())
    atlas_ids = sorted(atlas["images"])
    assert len(atlas_ids) == 20
    assert set(AMENDED_IMAGE_IDS) <= set(atlas_ids)
    out = {
        "schema": "r110-training-membership-audit-v1",
        "audit_scope": "actual returned label files, staged split and image hashes; no model execution",
        "staging_sha256": sha(a.return_root / "staging.json"),
        "source_manifest_sha256": sha(a.return_root / "inputs/source-manifest.json"),
        "atlas_json_sha256": sha(a.atlas_json),
        "amend_zip_sha256": sha(a.amend_zip),
        "amended_image_ids": list(AMENDED_IMAGE_IDS),
        "amended_mapping_source": "independent 16-screenshot review; atlas cases 01,02,03,08,09,11,12,16,17,20,23,24,26,28,29,33",
        "atlas_image_ids": atlas_ids,
        "arms": {},
    }
    role_labels = {}
    for arm in ("reference", "candidate"):
        rows = s["roles"][arm]
        by_id = {r["id"]: r for r in rows}
        assert len(rows) == len(by_id) == 162
        actual_ids, label_hashes = {}, {}
        for split, expected in (("train", 142), ("val", 20)):
            folder = a.return_root / "datasets" / arm / "labels" / split
            actual_ids[split] = sorted(x.stem for x in folder.glob("*.txt"))
            assert len(actual_ids[split]) == expected
            assert actual_ids[split] == sorted(r["id"] for r in rows if r["split"] == split)
        for r in rows:
            label = a.return_root / "datasets" / arm / r["label"]
            got = sha(label)
            assert got == r["label_sha256"], str(label)
            label_hashes[r["id"]] = got
        role_labels[arm] = label_hashes
        tr_hashes = {r["image_sha256"] for r in rows if r["split"] == "train"}
        va_hashes = {r["image_sha256"] for r in rows if r["split"] == "val"}
        assert not (tr_hashes & va_hashes)
        atlas_rows = []
        for image_id in atlas_ids:
            r = by_id[image_id]
            image = a.original_images / atlas["images"][image_id]["image_file"]
            actual_sha = sha(image)
            assert actual_sha == atlas["images"][image_id]["image_sha256"] == r["image_sha256"]
            assert r["split"] == "val"
            assert image_id not in actual_ids["train"]
            assert actual_sha not in tr_hashes
            atlas_rows.append({
                "id": image_id, "split": r["split"], "image_sha256": actual_sha,
                "amended_screenshot_present": image_id in AMENDED_IMAGE_IDS,
                "train_id_overlap": False, "train_image_sha256_overlap": False,
                "staged_label_source": r["label_source"],
            })
        receipt_path = a.return_root / arm / "receipt.json"
        receipt = json.loads(receipt_path.read_text())
        assert receipt["epochs"] == list(range(1, 201))
        assert receipt["steps"] == 463 and receipt["status"] == "complete"
        out["arms"][arm] = {
            "actual_label_file_counts": {k: len(v) for k, v in actual_ids.items()},
            "all_staged_label_hashes_reverified": True,
            "staged_training_source_kinds": sorted({r["source_kind"] for r in rows if r["split"] == "train"}),
            "train_val_id_intersection": sorted(set(actual_ids["train"]) & set(actual_ids["val"])),
            "train_val_image_sha256_intersection": sorted(tr_hashes & va_hashes),
            "atlas_originals_rehashed": atlas_rows,
            "receipt_sha256": sha(receipt_path),
            "receipt_status": receipt["status"],
            "actual_epoch_count": len(receipt["epochs"]),
            "actual_optimizer_updates": receipt["steps"],
            "elapsed_seconds": receipt["elapsed_seconds"],
            "initializer_policy": receipt["initialization"]["policy"],
            "optimizer_state_loaded": receipt["initialization"]["optimizer_state_loaded"],
            "scheduler_state_loaded": receipt["initialization"]["scheduler_state_loaded"],
        }
    assert role_labels["reference"] == role_labels["candidate"]
    out["paired_label_bytes_equal"] = True
    out["count_fields"] = s["count_fields"]
    out["staged_counts"] = s["counts"]
    settings = s["recipe"]["settings"]
    out["selected_recipe_settings"] = {k: settings[k] for k in (
        "epochs", "patience", "resume", "pretrained", "optimizer", "lr0",
        "warmup_bias_lr", "seed", "deterministic", "save_period", "batch",
        "imgsz", "amp", "val", "close_mosaic")}
    out["checkpoint_selection"] = s["protocol"]["checkpoint_selection"]
    out["conclusion"] = "All eight amended source images, and all 20 atlas originals, are validation-only in both returned R104 arms. Altering their separate recognition reference does not alter TRAIN supervision."
    out["historical_pretraining_exposure_not_proved_absent"] = True
    out["limitations"] = [
        "The no-overlap audit concerns the current R104 train/validation split. It cannot reconstruct all historical exposure of the supplied cassette initializer.",
        "The 20 repeatedly reviewed photographs remain development evidence, not an independent test.",
        "This audit verifies membership and bytes, not correctness of an annotation or independence between near-duplicate physical scenes.",
    ]
    out["audit_passed"] = True
    a.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"audit_passed": True, "amended_photos": len(AMENDED_IMAGE_IDS),
                      "all_atlas_photos": len(atlas_ids), "rehashed_labels": 324,
                      "train_overlap": 0, "output_sha256": sha(a.output)}, indent=2))


if __name__ == "__main__":
    main()
