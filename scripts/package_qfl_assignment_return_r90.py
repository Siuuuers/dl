#!/usr/bin/env python3
"""Keep a small verified result ZIP, or wrap large results for browser upload.

Packaging is lossless and executes no model. The production per-file limit is
20 MiB. Large results use ordered single-member ZIP parts and one manifest,
inside one downloadable outer ZIP. Existing different files are preserved.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZIP_STORED, ZipFile, ZipInfo, is_zipfile

PREFIX = "baomai-qfl-assignment-r90"
ARCHIVE_NAME = PREFIX + "-results.zip"
UPLOAD_NAME = PREFIX + "-upload.zip"
MANIFEST_NAME = PREFIX + "-return-manifest.json"
UPLOAD_LIMIT_BYTES = 20 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stream_sha(stream):
    value = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        value.update(block)
    return value.hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return stream_sha(stream)


def info(name):
    value = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    value.create_system = 3
    value.external_attr = 0o100644 << 16
    value.compress_type = ZIP_STORED
    return value


def wrapped(member, payload):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_STORED) as archive:
        archive.writestr(info(member), payload)
    return buffer.getvalue()


def frozen(path, payload):
    require(not path.is_symlink(), "Existing symbolic link preserved: " + str(path))
    if path.exists():
        require(path.is_file() and path.stat().st_size == len(payload) and sha(path) == digest(payload),
                "Existing different output preserved: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)


def install_file(source, destination):
    require(not destination.is_symlink(), "Existing symbolic link preserved: " + str(destination))
    if destination.exists():
        require(destination.is_file() and destination.stat().st_size == source.stat().st_size
                and sha(destination) == sha(source), "Existing different output preserved: " + str(destination))
    else:
        with source.open("rb") as incoming, destination.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing, 1024 * 1024)


def package(work, *, upload_limit_bytes=UPLOAD_LIMIT_BYTES):
    """The limit is configurable only for internal packaging fixtures."""
    work = Path(work).resolve()
    archive = work / ARCHIVE_NAME
    verification_path = work / "verification.json"
    require(archive.is_file() and not archive.is_symlink()
            and verification_path.is_file() and not verification_path.is_symlink(),
            "The verified result archive and verification.json are required")
    verification_bytes = verification_path.read_bytes()
    verification = json.loads(verification_bytes)
    archive_sha = sha(archive)
    archive_size = archive.stat().st_size
    require(verification.get("status") == "passed"
            and verification.get("archive_sha256") == archive_sha
            and verification.get("archive_bytes") == archive_size,
            "Result bytes differ from the completed verification receipt")
    require(is_zipfile(archive), "The verified result must be a ZIP archive")
    result = {"schema": "qfl-assignment-r90-return-packaging-v1", "status": "passed",
              "archive": ARCHIVE_NAME, "archive_sha256": archive_sha,
              "archive_bytes": archive_size, "verification_sha256": digest(verification_bytes),
              "upload_limit_bytes": upload_limit_bytes, "model_forwards": 0,
              "optimizer_updates": 0, "original_result_preserved": True}
    if archive_size <= upload_limit_bytes:
        result.update(mode="direct_result_zip", download=ARCHIVE_NAME, part_count=0,
                      download_sha256=archive_sha, download_bytes=archive_size)
    else:
        sample_member = ARCHIVE_NAME + ".part000001"
        capacity = upload_limit_bytes - len(wrapped(sample_member, b""))
        require(capacity > 0, "Upload limit is smaller than one part wrapper")
        count = (archive_size + capacity - 1) // capacity
        require(count <= 999999, "Part inventory exceeds the fixed six-digit naming range")
        folder = work / "return-parts"
        require(not folder.is_symlink(), "Existing symbolic-link parts folder preserved")
        expected_names = {PREFIX + f"-results.part{i:06d}.zip" for i in range(1, count + 1)}
        if folder.exists():
            require(folder.is_dir() and {p.name for p in folder.iterdir()} <= expected_names,
                    "Existing unrelated part outputs preserved")
        folder.mkdir(exist_ok=True)
        parts = []
        reconstructed = hashlib.sha256()
        reconstructed_bytes = 0
        with archive.open("rb") as incoming:
            for index in range(1, count + 1):
                payload = incoming.read(capacity)
                require(payload, "Unexpected empty result part")
                member = ARCHIVE_NAME + f".part{index:06d}"
                filename = PREFIX + f"-results.part{index:06d}.zip"
                wrapper = wrapped(member, payload)
                require(len(wrapper) <= upload_limit_bytes, "A part wrapper exceeds the upload limit")
                path = folder / filename
                frozen(path, wrapper)
                with ZipFile(path) as part:
                    require(part.namelist() == [member] and part.testzip() is None,
                            "A result part has an unexpected member or failed CRC")
                    restored = part.read(member)
                require(restored == payload, "A saved result part does not round-trip exactly")
                reconstructed.update(restored)
                reconstructed_bytes += len(restored)
                parts.append({"index": index, "file": filename, "bytes": path.stat().st_size,
                              "sha256": sha(path), "member": member,
                              "member_bytes": len(restored), "member_sha256": digest(restored)})
            require(incoming.read(1) == b"", "Result archive has unconsumed bytes")
        require(reconstructed_bytes == archive_size and reconstructed.hexdigest() == archive_sha,
                "Reassembled result identity differs")
        manifest = {"schema": "qfl-assignment-r90-return-manifest-v1",
                    "archive": {"file": ARCHIVE_NAME, "bytes": archive_size, "sha256": archive_sha},
                    "verification": {"file": "verification.json", "bytes": len(verification_bytes),
                                     "sha256": digest(verification_bytes)},
                    "part_order": "Ascending index. Read each single ZIP member and concatenate its bytes.",
                    "upload_limit_bytes": upload_limit_bytes, "parts": parts}
        manifest_bytes = encoded(manifest)
        frozen(work / MANIFEST_NAME, manifest_bytes)
        members = {item["file"]: folder / item["file"] for item in parts}
        members.update({MANIFEST_NAME: work / MANIFEST_NAME, "verification.json": verification_path})
        with tempfile.NamedTemporaryFile(prefix="r90-return-", suffix=".zip", dir=work, delete=False) as temp:
            temporary = Path(temp.name)
        try:
            with ZipFile(temporary, "w", compression=ZIP_STORED) as output:
                for name, path in sorted(members.items()):
                    entry = info(name)
                    entry.file_size = path.stat().st_size
                    with path.open("rb") as incoming, output.open(entry, "w") as outgoing:
                        shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
            upload = work / UPLOAD_NAME
            install_file(temporary, upload)
        finally:
            temporary.unlink(missing_ok=True)
        with ZipFile(upload) as output:
            require(set(output.namelist()) == set(members) and len(output.namelist()) == len(members),
                    "Upload member inventory differs")
            for name, path in members.items():
                with output.open(name) as incoming:
                    require(stream_sha(incoming) == sha(path), "Upload member differs: " + name)
        result.update(mode="wrapped_result_parts", download=UPLOAD_NAME, part_count=len(parts),
                      maximum_part_bytes=max(p["bytes"] for p in parts),
                      manifest_sha256=digest(manifest_bytes),
                      independently_reassembled_sha256=reconstructed.hexdigest(),
                      download_sha256=sha(upload), download_bytes=upload.stat().st_size)
    frozen(work / "return-packaging.json", encoded(result))
    return {**result, "download_path": str(work / result["download"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(package(args.work), sort_keys=True))


if __name__ == "__main__":
    main()
