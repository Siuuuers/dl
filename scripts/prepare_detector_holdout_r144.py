#!/usr/bin/env python3
"""Materialize the fixed R144 inputs, without fetching any DEV pixels or labels."""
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

CAPSULE_SHA = "2eaa60c5cab5b1718381fc95e7fd59eaac08545c55fc73a9a0ddb3c6f3ef3693"
MANIFEST_SHA = "a9a7785b193381e0a1809bdb6d66b7ace7d810a96a993fd7b7ecab3a8ce90cd3"
SPLIT_SHA = "0dc5f5d2b59e2ede5ee9bc8fc1084efaa0285b1e1d6d2e7b6fd1e2d563837f80"
STAGING_SHA = "501bfff9171b4a4fcce34fdc274b8a0388e82841034a2bdf2650cb0cf753da19"
GENERIC_SHA = "a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646"
GENERIC_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-pose.pt"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def put(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        need(path.is_file() and not path.is_symlink() and path.read_bytes() == data,
             "Existing different input preserved: " + path.name)
    else:
        with path.open("xb") as stream:
            stream.write(data)


def obtain(url, path, expected, context, offline=False, local=None):
    if path.exists():
        data = path.read_bytes()
    elif local is not None and local.exists():
        data = local.read_bytes()
    else:
        need(not offline, "Offline input missing: " + path.name)
        with urllib.request.urlopen(url, context=context, timeout=45) as response:
            data = response.read()
    if sha(data) != expected:
        failed = path.with_name(path.name + ".rejected-" + sha(data)[:12])
        put(failed, data)
        raise ValueError("Input checksum differs; rejected bytes preserved: " + failed.name)
    put(path, data)
    return data


def prepare(capsule, output, *, ca_bundle=None, offline=False, image_cache=None,
            generic_checkpoint=None, workers=6):
    output = Path(output).resolve()
    capsule = Path(capsule).resolve()
    need(workers > 0 and sha(capsule.read_bytes()) == CAPSULE_SHA,
         "Invalid worker count or input capsule identity")
    context = ssl.create_default_context(cafile=str(ca_bundle) if ca_bundle else None)
    metadata = {"train-manifest.json": MANIFEST_SHA, "previous-split.json": SPLIT_SHA,
                "native-staging.json": STAGING_SHA}
    with ZipFile(capsule) as archive:
        names = archive.namelist()
        need(len(names) == len(set(names)), "Duplicate input archive member")
        manifest = json.loads(archive.read("train-manifest.json"))
        rows = manifest["images"]
        need(len(rows) == 143 and all(r["split"] == "train" for r in rows),
             "Expected the fixed 143-photo global TRAIN collection")
        expected_names = set(metadata) | {"labels/" + r["label_file"] for r in rows}
        need(set(names) == expected_names, "Input archive member inventory differs")
        for name, expected in metadata.items():
            data = archive.read(name)
            need(sha(data) == expected, "Metadata identity differs: " + name)
            put(output / name, data)
        for row in rows:
            name = row["label_file"]
            need(name == Path(name).name and Path(name).stem == row["id"],
                 "Invalid label member path")
            data = archive.read("labels/" + name)
            need(sha(data) == row["label_sha256"], "Label bytes differ: " + row["id"])
            put(output / "labels" / name, data)

    supplements = {}
    for row in rows:
        origin = row["source"]
        if "archive" in origin:
            key = origin["archive_sha256"]
            if key not in supplements:
                url = (f"https://raw.githubusercontent.com/{origin['repository']}/"
                       f"{origin['commit']}/{origin['archive']}")
                # A complete local image cache makes the archive download unnecessary.
                required = [r for r in rows if r["source"].get("archive_sha256") == key]
                cached = all((output / "images" / r["image_file"]).is_file() or
                             (image_cache is not None and (Path(image_cache) / r["image_file"]).is_file())
                             for r in required)
                if not cached:
                    raw = obtain(url, output / "cache" / (key + ".zip"), key, context, offline)
                    with ZipFile(BytesIO(raw)) as archive:
                        need(len(archive.namelist()) == len(set(archive.namelist())),
                             "Duplicate source archive member")
                        supplements[key] = {r["id"]: archive.read(r["source"]["member"])
                                            for r in required}

    def one(row):
        filename, identity = row["image_file"], row["id"]
        need(filename == Path(filename).name and Path(filename).stem == identity,
             "Invalid image filename")
        path = output / "images" / filename
        local = Path(image_cache) / filename if image_cache is not None else None
        origin = row["source"]
        if origin.get("archive_sha256") in supplements:
            data = supplements[origin["archive_sha256"]][identity]
            need(sha(data) == row["image_sha256"], "Archived image identity differs")
            put(path, data)
        else:
            url = (f"https://media.githubusercontent.com/media/{origin['repository']}/"
                   f"{origin['commit']}/{origin['path']}") if "path" in origin else None
            need(url is not None or path.exists() or (local is not None and local.exists()),
                 "Source archive not materialized")
            data = obtain(url, path, row["image_sha256"], context, offline, local)
        with Image.open(BytesIO(data)) as image:
            need(image.size == (1280, 720), "Source dimensions differ: " + identity)
            image.verify()
        return identity

    with ThreadPoolExecutor(max_workers=workers) as pool:
        completed = list(pool.map(one, rows))
    generic = obtain(GENERIC_URL, output / "yolo26s-pose.pt", GENERIC_SHA, context,
                     offline, Path(generic_checkpoint) if generic_checkpoint else None)
    need(len(generic) == 24151790, "Generic checkpoint byte count differs")
    receipt = {"schema": "r144-prepared-inputs-v1", "capsule_sha256": CAPSULE_SHA,
        "source_manifest_sha256": MANIFEST_SHA, "image_count": len(completed),
        "generic_checkpoint_sha256": GENERIC_SHA, "development_pixels_fetched": 0,
        "development_label_files_read": 0, "model_loads": 0, "detector_forwards": 0,
        "labels_modified": False}
    put(output / "input-receipt.json", (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode())
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capsule", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ca-bundle", type=Path)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--image-cache", type=Path)
    p.add_argument("--generic-checkpoint", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    print(json.dumps(prepare(**vars(args)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
