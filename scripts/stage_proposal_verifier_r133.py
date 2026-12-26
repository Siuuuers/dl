#!/usr/bin/env python3
"""Stage hash-checked R133 inputs without editing the accepted dataset.

The current 142-image TRAIN labels come from the authenticated R127 candidate
return. The 20-image DEV labels are the separate R116 evaluation reference
(666 fronts), never the R127 training-monitoring reference (664 fronts).
Original image bytes come from a pinned Git tree and its provenance-bound R43
archive. Git blobs are fetched together when absent; sparse checkout is untouched.
Git LFS pointers are resolved from the local LFS store after a pinned batch fetch.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import ssl
import subprocess
import urllib.request
import zipfile

from PIL import Image


SOURCE_COMMIT = "bec1bc623b3f91f360e3eb2c011f834c781df070"
STAGING_SHA256 = "cf426fddc85e7f37763602f60b04f08beeda69efa39663cb4fd89ccb129547d5"
SUPPLEMENT_ARCHIVE = "results/review/front-mining-r43/review.zip"
SUPPLEMENT_SHA256 = "ae3d7310fd6b2d3a623bd7b8760dc9d6ffc75e6df1be28bbf0a2555fdb380d6e"
EXPECTED = {
    "train": {"images": 142, "fronts": 3998, "known_corners": 7259,
              "unknown_corners": 737, "empty_images": 13,
              "known_corner_groups": {"0": 136, "1": 465, "2": 3397}},
    "val": {"images": 20, "fronts": 666, "known_corners": 1226,
            "unknown_corners": 106, "empty_images": 3,
            "known_corner_groups": {"0": 23, "1": 60, "2": 583}},
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(data, expected, context):
    need(digest(data) == expected, "SHA256 mismatch: " + context)
    return data


def git(repository, *args, data=None, no_lazy=False):
    environment = dict(os.environ)
    if no_lazy:
        environment["GIT_NO_LAZY_FETCH"] = "1"
    return subprocess.check_output(["git", *args], cwd=repository,
                                   input=data, env=environment)


def tree_blobs(repository, commit, paths):
    result = {}
    for entry in git(repository, "ls-tree", "-rz", commit, "--", *paths).split(b"\0"):
        if not entry:
            continue
        metadata, path = entry.split(b"\t", 1)
        _, kind, identity = metadata.split()
        need(kind == b"blob", "Unexpected Git object: " + path.decode())
        result[path.decode()] = identity.decode()
    return result


def obtain_blobs(repository, identities, remote, offline):
    identities = sorted(set(identities))
    response = git(repository, "cat-file", "--batch-check=%(objectname) %(objecttype)",
                   data=("\n".join(identities) + "\n").encode(), no_lazy=True)
    missing = [line.split()[0] for line in response.decode().splitlines()
               if line.endswith(" missing")]
    if missing:
        need(not offline, f"{len(missing)} required Git blobs are unavailable offline")
        subprocess.run(["git", "fetch", "--no-tags", "--no-write-fetch-head", remote, "--stdin"],
                       cwd=repository, input=("\n".join(missing) + "\n").encode(), check=True)
    return {identity: git(repository, "cat-file", "blob", identity, no_lazy=True)
            for identity in identities}


def lfs_images(repository, commit, originals, identities, blobs, remote, offline,
               media_cache=None, ca_bundle=None):
    pointers = {}
    for row in originals:
        data = blobs[identities[row["image_source"]]]
        if not data.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
            continue
        match = re.fullmatch(br"version https://git-lfs.github.com/spec/v1\n"
                             br"oid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n", data)
        need(match is not None, "Unsupported Git LFS pointer: " + row["id"])
        oid, size = match.group(1).decode(), int(match.group(2))
        need(oid == row["image_sha256"], "LFS pointer does not match the frozen original: " + row["id"])
        pointers[row["image_source"]] = {"oid": oid, "bytes": size}
    if not pointers:
        return {}
    if media_cache is not None:
        media_root = Path(media_cache).resolve()
        media_root.mkdir(parents=True, exist_ok=True)
    else:
        environment = git(repository, "lfs", "env").decode().splitlines()
        media = [line.split("=", 1)[1] for line in environment if line.startswith("LocalMediaDir=")]
        need(len(media) == 1, "Cannot resolve the Git LFS object store")
        media_root = Path(media[0])
    for name, pointer in pointers.items():
        oid = pointer["oid"]
        pointer["local_path"] = (media_root / Path(name).name if media_cache is not None else
                                 media_root / oid[:2] / oid[2:4] / oid)
        pointer["public_media_url"] = ("https://media.githubusercontent.com/media/Siuuuers/dl/"
                                       + commit + "/" + name)
    missing = [name for name, pointer in pointers.items() if not pointer["local_path"].is_file()]
    if missing:
        need(not offline, f"{len(missing)} required original images are unavailable in the LFS store")
        if media_cache is not None:
            context = ssl.create_default_context(cafile=str(ca_bundle) if ca_bundle else None)

            def retrieve(name):
                pointer = pointers[name]
                with urllib.request.urlopen(pointer["public_media_url"], context=context, timeout=35) as response:
                    data = response.read(pointer["bytes"] + 1)
                need(len(data) == pointer["bytes"], "Public original byte length differs: " + name)
                checked(data, pointer["oid"], "public original " + name)
                pointer["local_path"].write_bytes(data)

            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(retrieve, missing))
        else:
            subprocess.run(["git", "-c", "lfs.dialtimeout=15", "-c", "lfs.activitytimeout=30",
                            "-c", "lfs.transfer.maxretries=1", "lfs", "fetch",
                            "--include=" + ",".join(missing), "--exclude=", remote, commit],
                           cwd=repository, check=True)
    for name, pointer in pointers.items():
        data = pointer["local_path"].read_bytes()
        need(len(data) == pointer["bytes"], "LFS original byte length differs: " + name)
        checked(data, pointer["oid"], "LFS original " + name)
    return pointers


def put(destination, relative, data):
    path = destination / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        need(path.is_file() and path.read_bytes() == data,
             "Preserved incompatible existing file: " + str(path))
    else:
        path.write_bytes(data)
    need(path.read_bytes() == data, "Written bytes differ: " + str(path))
    return path


def label_counts(data, identity):
    rows = [line.split() for line in data.decode("utf-8").splitlines() if line.strip()]
    groups = Counter()
    for index, row in enumerate(rows, 1):
        context = f"{identity}:{index}"
        need(len(row) == 11, "Expected one class, box and two 3D keypoint slots: " + context)
        values = [float(token) for token in row]
        need(all(math.isfinite(value) for value in values), "Non-finite label: " + context)
        need(values[0] == 0 and values[3] > 0 and values[4] > 0,
             "Invalid front class or box: " + context)
        known = 0
        for offset in (5, 8):
            x, y, visibility = values[offset:offset + 3]
            need(visibility in (0, 2), "Unexpected corner visibility: " + context)
            if visibility == 0:
                need(x == y == 0, "Noncanonical unknown corner: " + context)
            else:
                known += 1
        groups[str(known)] += 1
    count = len(rows)
    known = groups["1"] + 2 * groups["2"]
    return {"fronts": count, "known_corners": known,
            "unknown_corners": 2 * count - known,
            "known_corner_groups": {str(k): groups[str(k)] for k in range(3)}}


def stage(repository, evidence, destination, commit=SOURCE_COMMIT, remote="origin", offline=False,
          media_cache=None, ca_bundle=None):
    repository, evidence, destination = map(lambda value: Path(value).resolve(),
                                            (repository, evidence, destination))
    need(re.fullmatch(r"[0-9a-f]{40}", commit) is not None, "Supply a full pinned Git commit")
    need(destination != repository and (repository / "data") not in (destination, *destination.parents),
         "Output must not overwrite repository data")
    need(git(repository, "rev-parse", commit + "^{commit}").decode().strip() == commit,
         "Pinned source commit is unavailable")
    staging_bytes = checked((evidence / "staging.json").read_bytes(), STAGING_SHA256, "R127 staging")
    staging = json.loads(staging_bytes)
    records = staging["roles"]["candidate"]
    need(Counter(row["split"] for row in records) == Counter(train=142, val=20),
         "Unexpected candidate split membership")
    need(len({row["id"] for row in records}) == 162, "Repeated image identity")
    need(len({row["image_sha256"] for row in records}) == 162, "Repeated original image bytes")

    reference_spec = staging["references"]["r116"]
    reference_bytes = checked((evidence / "references/r116/manifest.json").read_bytes(),
                              reference_spec["manifest_sha256"], "R116 manifest")
    reference = json.loads(reference_bytes)
    val_ids = {row["id"] for row in records if row["split"] == "val"}
    need(set(reference["files"]) == val_ids == set(reference_spec["labels"]),
         "R116 DEV membership differs from the frozen split")

    originals = [row for row in records if row["source_kind"] == "original"]
    extras = [row for row in records if row["source_kind"] == "r47_extra"]
    need(len(originals) == 157 and len(extras) == 5, "Unexpected image source kind")
    paths = [row["image_source"] for row in originals] + [SUPPLEMENT_ARCHIVE]
    identities = tree_blobs(repository, commit, paths)
    need(set(identities) == set(paths), "Pinned Git tree is missing an input")
    blobs = obtain_blobs(repository, identities.values(), remote, offline)
    pointers = lfs_images(repository, commit, originals, identities, blobs, remote, offline,
                          media_cache, ca_bundle)
    supplement_bytes = checked(blobs[identities[SUPPLEMENT_ARCHIVE]], SUPPLEMENT_SHA256,
                               "R43 original-image archive")
    supplement = zipfile.ZipFile(io.BytesIO(supplement_bytes))
    need(len(supplement.namelist()) == len(set(supplement.namelist())),
         "Repeated ZIP archive member")

    # Verify the complete input set before writing the dataset.
    verified = []
    totals = {split: {"images": 0, "fronts": 0, "known_corners": 0,
                      "unknown_corners": 0, "empty_images": 0,
                      "known_corner_groups": {"0": 0, "1": 0, "2": 0}}
              for split in ("train", "val")}
    for row in records:
        identity, split = row["id"], row["split"]
        if row["source_kind"] == "original":
            pointer = pointers.get(row["image_source"])
            image_bytes = (pointer["local_path"].read_bytes() if pointer else
                           blobs[identities[row["image_source"]]])
            image_origin = {"kind": "git_lfs" if pointer else "git_blob", "commit": commit,
                            "path": row["image_source"], "blob": identities[row["image_source"]]}
            if pointer:
                image_origin.update(lfs_oid_sha256=pointer["oid"], bytes=pointer["bytes"],
                                    public_media_url=pointer["public_media_url"])
        else:
            image_bytes = supplement.read(row["image_source"])
            image_origin = {"kind": "archive_member", "commit": commit,
                            "archive": SUPPLEMENT_ARCHIVE, "archive_sha256": SUPPLEMENT_SHA256,
                            "member": row["image_source"]}
        checked(image_bytes, row["image_sha256"], "original image " + identity)
        with Image.open(io.BytesIO(image_bytes)) as image:
            size = list(image.size)
            image.verify()
        need(size == [1280, 720], "Unexpected original image dimensions: " + identity)
        if split == "train":
            label_source = "datasets/candidate/" + row["label"]
            label_sha256 = row["label_sha256"]
            label_reference = "r127-candidate-train"
        else:
            label_source = "references/r116/labels/" + identity + ".txt"
            label_sha256 = reference["files"][identity]["sha256"]
            need(label_sha256 == reference_spec["labels"][identity]["sha256"],
                 "R116 label hash declarations differ: " + identity)
            need(reference["files"][identity]["image_sha256"] == row["image_sha256"],
                 "R116 original-image identity differs: " + identity)
            label_reference = "r116-evaluation-only"
        label_bytes = checked((evidence / label_source).read_bytes(), label_sha256,
                              "label " + identity)
        counts = label_counts(label_bytes, identity)
        totals[split]["images"] += 1
        totals[split]["empty_images"] += int(counts["fronts"] == 0)
        for name in ("fronts", "known_corners", "unknown_corners"):
            totals[split][name] += counts[name]
        for name, count in counts["known_corner_groups"].items():
            totals[split]["known_corner_groups"][name] += count
        entry = {"id": identity, "split": split, "image": row["image"],
                 "label": row["label"], "image_sha256": row["image_sha256"],
                 "label_sha256": label_sha256, "image_size": size,
                 "label_reference": label_reference, "image_source": image_origin,
                 "label_source": label_source, **counts}
        verified.append((entry, image_bytes, label_bytes))
    supplement.close()
    need(totals == EXPECTED, "Verified dataset inventory differs: " + json.dumps(totals))

    destination.mkdir(parents=True, exist_ok=True)
    for entry, image_bytes, label_bytes in verified:
        put(destination, entry["image"], image_bytes)
        put(destination, entry["label"], label_bytes)
    for split in ("train", "val"):
        need({path.name for path in (destination / "images" / split).iterdir()} ==
             {Path(entry["image"]).name for entry, _, _ in verified if entry["split"] == split},
             "Unexpected staged image file: " + split)
        need({path.name for path in (destination / "labels" / split).iterdir()} ==
             {Path(entry["label"]).name for entry, _, _ in verified if entry["split"] == split},
             "Unexpected staged label file: " + split)
    manifest = {"schema": "proposal-verifier-r133-inputs-v1", "source_commit": commit,
                "r127_staging_sha256": STAGING_SHA256,
                "r116_manifest_sha256": reference_spec["manifest_sha256"],
                "script_sha256": digest(Path(__file__).read_bytes()),
                "counts": totals, "all_original_and_label_hashes_verified": True,
                "dev_is_evaluation_only": True, "accepted_dataset_modified": False,
                "baseline_monitoring_664_not_used_as_evaluation_labels": True,
                "records": [entry for entry, _, _ in verified]}
    encoded = (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    put(destination, "input-manifest.json", encoded)
    return {"destination": str(destination), "manifest": str(destination / "input-manifest.json"),
            "manifest_sha256": digest(encoded), "counts": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--source-commit", default=SOURCE_COMMIT)
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--media-cache", type=Path,
                        help="Use or populate a hash-checked public media cache instead of the Git LFS store")
    parser.add_argument("--ca-bundle", type=Path,
                        help="Optional trusted CA bundle for public media retrieval")
    args = parser.parse_args()
    print(json.dumps(stage(args.repository, args.evidence, args.destination,
                           args.source_commit, args.remote, args.offline,
                           args.media_cache, args.ca_bundle), indent=2))


if __name__ == "__main__":
    main()
