#!/usr/bin/env python3
"""Stage authenticated R139 TRAIN images and labels for the fixed R142 helper.

The inputs remain private, outside the repository's accepted datasets. The
143-image TRAIN union includes the complete reviewed frame_0127 only. A separate
one-image manifest serves the predeclared numerical parity gate. This program
performs no model deserialization, training, inference or label modification.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import ssl
import urllib.request
from zipfile import ZipFile
from PIL import Image

STAGING_SHA = "501bfff9171b4a4fcce34fdc274b8a0388e82841034a2bdf2650cb0cf753da19"
COMMIT = "bec1bc623b3f91f360e3eb2c011f834c781df070"
SUPPLEMENT_PATH = "results/review/front-mining-r43/review.zip"
SUPPLEMENT_SHA = "ae3d7310fd6b2d3a623bd7b8760dc9d6ffc75e6df1be28bbf0a2555fdb380d6e"
PARITY_IMAGE = "new_000007"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        need(path.read_bytes() == data, "Existing data differs and is preserved: " + path.name)
    else:
        with path.open("xb") as stream:
            stream.write(data)


def obtain(url, path, expected, context, offline):
    if path.exists():
        data = path.read_bytes()
    else:
        need(not offline, "Required offline input absent: " + path.name)
        with urllib.request.urlopen(url, context=context, timeout=45) as response:
            data = response.read()
    need(digest(data) == expected, "Downloaded/cached bytes differ: " + path.name)
    put(path, data)
    return data


def stage(native, output, ca_bundle=None, offline=False, workers=6):
    native, output = Path(native).resolve(), Path(output).resolve()
    need(native != output and native not in output.parents, "Keep staged data outside the authenticated native input")
    raw = (native / "staging.json").read_bytes()
    need(digest(raw) == STAGING_SHA, "Native R139 staging identity differs")
    manifest = json.loads(raw)
    rows = sorted([r for r in manifest["roles"]["candidate"]
                   if r["split"] == "train" or r["id"] == PARITY_IMAGE], key=lambda r: r["id"])
    need(len(rows) == 144 and len({r["id"] for r in rows}) == 144, "Source image inventory differs")
    context = ssl.create_default_context(cafile=str(ca_bundle) if ca_bundle else None)
    output.mkdir(parents=True, exist_ok=True)
    supplement = obtain(f"https://raw.githubusercontent.com/Siuuuers/dl/{COMMIT}/{SUPPLEMENT_PATH}",
        output / "r43-originals.zip", SUPPLEMENT_SHA, context, offline)
    with ZipFile(BytesIO(supplement)) as archive:
        need(len(archive.namelist()) == len(set(archive.namelist())), "Repeated supplement member")
        extras = {r["id"]: archive.read(r["image_source"]) for r in rows if r["source_kind"] == "r47_extra"}

    def get(row):
        path = output / "images" / Path(row["image"]).name
        need(path.stem == row["id"] and path.suffix.lower() in (".png", ".jpg", ".jpeg"), "Image filename differs")
        if row["source_kind"] == "original":
            origin = {"repository": "Siuuuers/dl", "commit": COMMIT, "path": row["image_source"]}
            url = f"https://media.githubusercontent.com/media/Siuuuers/dl/{COMMIT}/{row['image_source']}"
        elif row["source_kind"] == "r138_reviewed_complete":
            bank = manifest["bank_manifest"]
            need(row["id"] == "frame_0127" and len(bank["records"]) == 1, "Reviewed bank membership differs")
            entry = bank["records"][0]
            need(entry["image_sha256"] == row["image_sha256"], "Reviewed source image differs")
            origin = {"repository": bank["source_repository"], "commit": bank["source_commit"], "path": entry["source_image_path"]}
            url = f"https://media.githubusercontent.com/media/{origin['repository']}/{origin['commit']}/{origin['path']}"
        else:
            need(row["source_kind"] == "r47_extra", "Unexpected source type")
            origin = {"repository": "Siuuuers/dl", "commit": COMMIT, "archive": SUPPLEMENT_PATH,
                      "archive_sha256": SUPPLEMENT_SHA, "member": row["image_source"]}
            url = None
        if url:
            data = obtain(url, path, row["image_sha256"], context, offline)
        else:
            data = extras[row["id"]]
            need(digest(data) == row["image_sha256"], "Supplement image hash differs")
            put(path, data)
        with Image.open(BytesIO(data)) as image:
            need(image.size == (1280, 720), "Original image geometry differs")
            image.verify()
        label = native / "datasets/candidate" / row["label"]
        label_bytes = label.read_bytes()
        need(digest(label_bytes) == row["label_sha256"], "Native label hash differs: " + row["id"])
        if row["split"] == "train":
            put(output / "labels" / (row["id"] + ".txt"), label_bytes)
        return {"id": row["id"], "split": row["split"], "image_file": path.name,
            "image_sha256": row["image_sha256"], "image_bytes": len(data),
            "label_file": row["id"] + ".txt", "label_sha256": row["label_sha256"],
            "source_kind": row["source_kind"], "source": origin}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        items = list(pool.map(get, rows))
    train = [r for r in items if r["split"] == "train"]
    parity = [r for r in items if r["split"] == "val"]
    need(len(train) == 143 and [r["id"] for r in parity] == [PARITY_IMAGE], "Staged split membership differs")
    for name, selected in (("train-manifest.json", train), ("parity-manifest.json", parity)):
        value = {"schema": "r142-source-inputs-v1", "staging_sha256": STAGING_SHA,
            "images": selected, "image_count": len(selected), "no_original_bytes_modified": True,
            "detector_forwards": 0, "labels_for_fit_only": name == "train-manifest.json"}
        put(output / name, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())
    return {"train": len(train), "parity": len(parity), "image_bytes": sum(r["image_bytes"] for r in items),
            "train_manifest_sha256": digest((output / "train-manifest.json").read_bytes()),
            "parity_manifest_sha256": digest((output / "parity-manifest.json").read_bytes()),
            "originals_modified": False, "label_bytes_modified": False, "detector_forwards": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ca-bundle", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    need(args.workers > 0, "Worker count must be positive")
    print(json.dumps(stage(args.native, args.output, args.ca_bundle, args.offline, args.workers), indent=2))


if __name__ == "__main__":
    main()
