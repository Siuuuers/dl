#!/usr/bin/env python3
"""Recover the immutable R93 training-batch evidence for the R108 diagnostic.

This standard-library helper downloads two wrapped parts, verifies all archived
members, and preserves existing exact files. It never loads a model or tensor.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import stat
import urllib.request
import zipfile

COMMIT = "490c29a9d42ca915126baa658d0a6ad9d31ce625"
BASE = f"https://raw.githubusercontent.com/Siuuuers/dl/{COMMIT}/results/l4/baomai-training-batch-r92-l4-001/"
MANIFEST = "baomai-training-batch-r92-return-manifest.json"
MANIFEST_SHA256 = "60c690fbbf28755d8a56688a3b3ca7308a3eb9dbacbd2e0ec5421155aad45518"
ARCHIVE_SHA256 = "66a6d9221b2bfcf96e0f46c4a8ee1267c175c2b00847c703e57bd60c57e13e5a"
ARCHIVE_BYTES = 23_519_956


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def put(path, data):
    need(not path.is_symlink(), "Refusing symlink: " + str(path))
    if path.exists():
        need(path.is_file() and path.read_bytes() == data,
             "Existing different file preserved: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def fetch(folder, name, expected_sha, expected_bytes=None):
    need(PurePosixPath(name).parts == (name,) and name not in ("", ".", "..")
         and "\\" not in name and ":" not in name, "Unsafe download name")
    path = folder / name
    need(not path.is_symlink(), "Refusing download symlink")
    if path.exists():
        data = path.read_bytes()
    else:
        limit = expected_bytes if expected_bytes is not None else 1_000_000
        with urllib.request.urlopen(BASE + name, timeout=45) as response:
            data = response.read(limit + 1)
        need(len(data) <= limit, "Download exceeds fixed bound")
    need(digest(data) == expected_sha, "Download hash differs: " + name)
    if expected_bytes is not None:
        need(len(data) == expected_bytes, "Download size differs: " + name)
    put(path, data)
    return data


def recover(work):
    need(not work.is_symlink(), "Refusing output symlink")
    work.mkdir(parents=True, exist_ok=True)
    manifest_data = fetch(work, MANIFEST, MANIFEST_SHA256)
    manifest = json.loads(manifest_data)
    need(manifest["archive"]["bytes"] == ARCHIVE_BYTES
         and manifest["archive"]["sha256"] == ARCHIVE_SHA256,
         "Archive identity differs")
    need(len(manifest["parts"]) == 2, "Expected exactly two wrapped parts")
    chunks = []
    for index, item in enumerate(manifest["parts"], 1):
        need(item["index"] == index, "Part order differs")
        data = fetch(work / "wrapped", item["file"], item["sha256"], item["bytes"])
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            need(archive.namelist() == [item["member"]], "Wrapper inventory differs")
            member = archive.read(item["member"])
        need(len(member) == item["member_bytes"]
             and digest(member) == item["member_sha256"], "Wrapped member differs")
        chunks.append(member)
        print(f"Verified wrapped part {index}/2", flush=True)
    payload = b"".join(chunks)
    need(len(payload) == ARCHIVE_BYTES and digest(payload) == ARCHIVE_SHA256,
         "Assembled archive differs")
    put(work / "evidence.zip", payload)
    destination = work / "return"
    need(not destination.is_symlink(), "Refusing extraction symlink")
    extracted_bytes = 0
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        inventory_data = archive.read("inventory.json")
        inventory = json.loads(inventory_data)
        need(len(inventory) == 260 and len(archive.namelist()) == 261
             and set(archive.namelist()) == set(inventory) | {"inventory.json"},
             "Evidence member inventory differs")
        need(sum(i.file_size for i in archive.infolist()) <= 512_000_000,
             "Expanded evidence exceeds fixed bound")
        for name, identity in inventory.items():
            relative = PurePosixPath(name)
            info = archive.getinfo(name)
            kind = stat.S_IFMT(info.external_attr >> 16)
            need(not relative.is_absolute() and ".." not in relative.parts
                 and str(relative) == name and "\\" not in name
                 and ":" not in name and kind in (0, stat.S_IFREG),
                 "Unsafe evidence member")
            target = destination.joinpath(*relative.parts)
            for parent in (target, *target.parents):
                if parent == work:
                    break
                need(not parent.is_symlink(), "Refusing extraction path symlink")
            data = archive.read(name)
            need(identity == {"bytes": len(data), "sha256": digest(data)},
                 "Evidence member hash differs: " + name)
            if target.exists():
                need(target.is_file() and target.read_bytes() == data,
                     "Existing different extraction preserved")
            extracted_bytes += len(data)
        for name in inventory:
            put(destination / name, archive.read(name))
        put(destination / "inventory.json", inventory_data)
    receipt = {
        "schema": "r108-training-batches-recovery-v1", "status": "passed",
        "return_commit": COMMIT, "manifest_sha256": MANIFEST_SHA256,
        "archive_sha256": ARCHIVE_SHA256, "archive_bytes": ARCHIVE_BYTES,
        "inventoried_members": 260, "inventoried_expanded_bytes": extracted_bytes,
        "model_loads": 0, "model_forwards": 0, "optimizer_updates": 0,
    }
    put(work / "recovery-receipt.json", (json.dumps(receipt, indent=2) + "\n").encode())
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    recover(parser.parse_args().work_dir.expanduser().absolute())
