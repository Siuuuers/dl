#!/usr/bin/env python3
"""Bounded R98 return packaging and complete-directory backups; no model loading.

Evidence and checkpoint bytes are opaque. Every extracted upload member is
bounded; the outer download ZIP may exceed that limit. Existing different or
partial outputs are preserved. Backup verification callbacks have signature
``verify(work_root: Path, name: str)`` and must raise on incompatible runs.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from zipfile import ZIP_STORED, ZipFile

import package_qfl_assignment_return_r90 as wrapping
import run_training_label_comparison_r61 as shared

PREFIX = "baomai-optimizer-observer-r98"
ROLES = ("reference", "candidate")
RETURN_SCHEMA = "optimizer-observer-r98-return-v1"
BACKUP_SCHEMA = "optimizer-observer-r98-completed-backup-v1"
need, digest, sha, encoded = wrapping.require, wrapping.digest, wrapping.sha, wrapping.encoded


def _relative(name):
    need(isinstance(name, str) and name and "\\" not in name and "\x00" not in name,
         "Unsafe relative filename")
    path = PurePosixPath(name)
    need(path.parts and not path.is_absolute() and ".." not in path.parts and "." not in path.parts
         and path.as_posix() == name and not name.endswith("/"), "Unsafe relative filename: " + name)
    return name


def _regular(path):
    path = Path(path)
    need(path.is_file() and not path.is_symlink(), "Expected regular file: " + str(path))
    return path


def _checked(path, expected, size=None):
    path = _regular(path)
    need(sha(path) == expected and (size is None or path.stat().st_size == size),
         "File hash or byte count differs: " + str(path))
    return path


def _directory(path):
    path = Path(path)
    need(not path.is_symlink(), "Symbolic-link directory preserved: " + str(path))
    path.mkdir(parents=True, exist_ok=True)
    need(path.is_dir(), "Expected directory: " + str(path))
    return path


def _verify_evidence_archive(stream):
    with ZipFile(stream) as archive:
        names = archive.namelist()
        need(len(names) == len(set(names)) and "inventory.json" in names,
             "Evidence member inventory differs")
        inventory = json.loads(archive.read("inventory.json"))
        need(isinstance(inventory, dict) and set(names) == set(inventory) | {"inventory.json"},
             "Evidence member inventory differs")
        for name, expected in inventory.items():
            _relative(name)
            need(isinstance(expected, dict) and set(expected) == {"bytes", "sha256"}
                 and type(expected["bytes"]) is int and expected["bytes"] >= 0,
                 "Evidence member descriptor differs: " + name)
            need(archive.getinfo(name).file_size == expected["bytes"],
                 "Evidence member byte count differs: " + name)
            with archive.open(name) as incoming:
                actual = wrapping.stream_sha(incoming)
            need(actual == expected["sha256"], "Evidence member hash differs: " + name)
        need(archive.testzip() is None, "Evidence CRC differs")
    return len(inventory)


def _verify_component(work, descriptor, *, model=False, upload_limit_bytes):
    """R98 owns evidence naming; no R95 PREFIX or mutable-global dependency."""
    name = descriptor["model_file"] if model else descriptor["file"]
    _relative(name)
    expected_size = descriptor["model_bytes"] if model else descriptor["bytes"]
    expected_hash = descriptor["model_sha256"] if model else descriptor["sha256"]
    need(type(expected_size) is int and expected_size > 0 and descriptor["parts"],
         "Empty component or part inventory: " + name)
    hashed, total = hashlib.sha256(), 0
    with tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b") as assembled:
        for index, part in enumerate(descriptor["parts"]):
            suffix = ".part" + (str(index).zfill(2) if model else str(index + 1).zfill(6))
            member = name + suffix
            filename = member + ".zip" if model else PREFIX + f"-results.part{index + 1:06d}.zip"
            need(part["member"] == member and part["file"] == filename
                 and (model or part["index"] == index + 1), "Component part ordering differs: " + name)
            need(type(part["bytes"]) is int and 0 < part["bytes"] <= upload_limit_bytes
                 and type(part["member_bytes"]) is int and 0 < part["member_bytes"] <= upload_limit_bytes,
                 "Component wrapper exceeds the declared bound: " + filename)
            path = _checked(Path(work) / filename, part["sha256"], part["bytes"])
            with ZipFile(path) as archive:
                need(archive.namelist() == [member]
                     and archive.getinfo(member).file_size == part["member_bytes"],
                     "Component wrapper membership or uncompressed size differs: " + filename)
                payload = archive.read(member)
                need(archive.testzip() is None, "Component wrapper CRC differs: " + filename)
            need(len(payload) == part["member_bytes"] and digest(payload) == part["member_sha256"],
                 "Component member hash or byte count differs: " + filename)
            total += len(payload)
            hashed.update(payload)
            if not model:
                assembled.write(payload)
        need(total == expected_size and hashed.hexdigest() == expected_hash,
             "Reconstructed component hash or byte count differs: " + name)
        if not model:
            assembled.seek(0)
            return _verify_evidence_archive(assembled)
    return None


def _wrap_component(work, path, name, *, model=False, upload_limit_bytes):
    path = _regular(path)
    descriptor = ({"model_file": name, "model_bytes": path.stat().st_size, "model_sha256": sha(path)}
                  if model else {"file": name, "bytes": path.stat().st_size, "sha256": sha(path)})
    descriptor["parts"] = []
    with path.open("rb") as incoming:
        index = 0
        while True:
            need(model or index < 999999, "Evidence exceeds the six-digit part naming range")
            member = name + ".part" + (str(index).zfill(2) if model else str(index + 1).zfill(6))
            capacity = min(16 * 1024 * 1024, upload_limit_bytes - len(wrapping.wrapped(member, b"")))
            need(capacity > 0, "Upload limit is smaller than one component wrapper")
            payload = incoming.read(capacity)
            if not payload:
                break
            filename = member + ".zip" if model else PREFIX + f"-results.part{index + 1:06d}.zip"
            wrapper = wrapping.wrapped(member, payload)
            need(len(wrapper) <= upload_limit_bytes, "Component wrapper exceeds upload limit")
            wrapping.frozen(work / filename, wrapper)
            part = {"file": filename, "bytes": len(wrapper), "sha256": digest(wrapper),
                    "member": member, "member_bytes": len(payload), "member_sha256": digest(payload)}
            if not model:
                part["index"] = index + 1
            descriptor["parts"].append(part)
            index += 1
    _verify_component(work, descriptor, model=model, upload_limit_bytes=upload_limit_bytes)
    return descriptor


def _return_members(manifest):
    parts = list(manifest["evidence"]["parts"])
    parts += [part for model in manifest["models"].values() for part in model["parts"]]
    names = {"return-manifest.json"} | {part["file"] for part in parts}
    need(len(names) == len(parts) + 1, "Return filenames are duplicated")
    return names


def verify_return_package(work):
    work = Path(work)
    manifest = json.loads(_regular(work / "return-manifest.json").read_bytes())
    need(manifest["schema"] == RETURN_SCHEMA and manifest["status"] == "completed"
         and set(manifest["models"]) == set(ROLES), "R98 return manifest identity differs")
    limit = manifest["upload_limit_bytes"]
    need(type(limit) is int and limit > 0
         and manifest["evidence"]["file"] == PREFIX + "-results.zip",
         "R98 evidence filename or upload limit differs")
    _verify_component(work, manifest["evidence"], upload_limit_bytes=limit)
    for role, descriptor in manifest["models"].items():
        need(descriptor["model_file"] == role + "-last.pt", "Checkpoint arm filename differs")
        _verify_component(work, descriptor, model=True, upload_limit_bytes=limit)
    names = _return_members(manifest)
    need(all(_regular(work / name).stat().st_size <= limit for name in names),
         "An extracted upload member exceeds the declared limit")
    with ZipFile(_regular(work / (PREFIX + "-upload.zip"))) as archive:
        need(len(archive.namelist()) == len(names) and set(archive.namelist()) == names,
             "Outer return ZIP membership differs")
        for name in names:
            need(archive.getinfo(name).file_size == (work / name).stat().st_size,
                 "Outer return member byte count differs: " + name)
            with archive.open(name) as incoming:
                actual = wrapping.stream_sha(incoming)
            need(actual == sha(work / name), "Outer return member differs: " + name)
        need(archive.testzip() is None, "Outer return ZIP CRC differs")
    return manifest


def package_return(work, files, checkpoints, upload_limit_bytes=20 * 1024 * 1024):
    """Package opaque evidence/checkpoints into bounded, ordered lossless ZIPs.

    ``files`` maps relative names to bytes. ``checkpoints`` contains exactly
    reference/candidate Paths. A smaller limit is useful for synthetic fixtures;
    both evidence and checkpoint components are rechunked to respect it.
    """
    need(type(upload_limit_bytes) is int and upload_limit_bytes > 0, "Invalid upload limit")
    need(isinstance(files, dict) and files and "inventory.json" not in files,
         "Evidence must be a nonempty byte mapping without a reserved inventory")
    for name, value in files.items():
        _relative(name)
        need(isinstance(value, bytes), "Evidence values must be bytes: " + name)
    need(set(checkpoints) == set(ROLES), "Both R98 checkpoint arms are required")
    for path in checkpoints.values():
        need(_regular(path).stat().st_size > 0, "Empty checkpoint payload")
    work = _directory(work)
    core = _directory(work / "return-assembly")
    for path in core.rglob("*"):
        need(not path.is_symlink(), "Existing assembly symbolic link preserved: " + str(path))
    original = shared.package_evidence(core, files, checkpoints, prefix=PREFIX)
    evidence = _checked(core / original["evidence_file"], original["evidence_sha256"], original["evidence_bytes"])
    manifest = {"schema": RETURN_SCHEMA, "status": "completed", "upload_limit_bytes": upload_limit_bytes,
                "part_order": "Use each manifest list in order; verify wrapper/member hashes, then concatenate member bytes.",
                "instructions": "Extract only the outer ZIP and return every enclosed manifest and wrapped part together.",
                "evidence": _wrap_component(work, evidence, PREFIX + "-results.zip", upload_limit_bytes=upload_limit_bytes),
                "models": {}}
    for role in ROLES:
        expected = original["models"][role]
        path = _checked(checkpoints[role], expected["model_sha256"], expected["model_bytes"])
        manifest["models"][role] = _wrap_component(work, path, role + "-last.pt", model=True,
                                                  upload_limit_bytes=upload_limit_bytes)
    manifest_bytes = encoded(manifest)
    need(len(manifest_bytes) <= upload_limit_bytes, "Return manifest exceeds the declared upload limit")
    wrapping.frozen(work / "return-manifest.json", manifest_bytes)
    names = _return_members(manifest)
    need(all((work / name).stat().st_size <= upload_limit_bytes for name in names),
         "An extracted return member exceeds the declared limit")
    with tempfile.NamedTemporaryFile(prefix="r98-upload-", suffix=".zip", dir=work, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with ZipFile(temporary, "w", compression=ZIP_STORED) as archive:
            for name in sorted(names):
                entry = wrapping.info(name)
                entry.file_size = (work / name).stat().st_size
                with (work / name).open("rb") as incoming, archive.open(entry, "w") as outgoing:
                    shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
        wrapping.install_file(temporary, work / (PREFIX + "-upload.zip"))
    finally:
        temporary.unlink(missing_ok=True)
    return verify_return_package(work)


def _tree_inventory(folder, *, backup_marker=False):
    folder = Path(folder)
    need(folder.is_dir() and not folder.is_symlink(), "Expected a completed directory: " + str(folder))
    files, directories = {}, []
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder).as_posix()
        _relative(relative)
        need(not path.is_symlink(), "Symbolic link in completed directory: " + relative)
        if path.is_dir():
            directories.append(relative)
        else:
            _regular(path)
            if relative == "backup.json":
                need(backup_marker, "Reserved backup marker found in the source run")
                continue
            files[relative] = {"bytes": path.stat().st_size, "sha256": sha(path)}
    need(files, "Empty completed-directory inventory")
    return {"files": files, "directories": directories}


def _backup_identity(name, source, staging_sha):
    need(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]+", name) is not None,
         "Invalid completed-directory name")
    need(isinstance(staging_sha, str) and re.fullmatch(r"[0-9a-f]{64}", staging_sha) is not None,
         "A complete staging SHA256 is required")
    need(source is not None, "A source identity is required")
    encoded(source)


def _verify_backup(folder, name, source, staging_sha):
    need(Path(folder).is_dir() and not Path(folder).is_symlink(), "Expected a regular backup directory")
    marker = json.loads(_regular(Path(folder) / "backup.json").read_bytes())
    need(marker.get("schema") == BACKUP_SCHEMA and marker.get("status") == "completed"
         and marker.get("name") == name and marker.get("source") == source
         and marker.get("staging_sha256") == staging_sha,
         "Completed backup source, staging or identity differs")
    inventory = _tree_inventory(folder, backup_marker=True)
    need(inventory == {key: marker[key] for key in ("files", "directories")},
         "Completed backup file/directory inventory differs")
    return marker


def _copy_inventory(source, destination, inventory):
    destination.mkdir(parents=True, exist_ok=False)
    for relative in sorted(inventory["directories"], key=lambda name: (len(PurePosixPath(name).parts), name)):
        (destination / relative).mkdir(parents=True, exist_ok=False)
    for relative, expected in inventory["files"].items():
        original = _checked(source / relative, expected["sha256"], expected["bytes"])
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with original.open("rb") as incoming, target.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
        _checked(target, expected["sha256"], expected["bytes"])


def save_completed_backup(work, backup, name, source, staging_sha, verify):
    """Back up every file of a verified completed run; write its marker last.

    The caller's ``verify(work, name)`` must enforce completion, source, runtime
    and budget compatibility. A conflict or interrupted copy is preserved and
    raises. No partially completed backup is silently overwritten.
    """
    if backup is None:
        return None
    _backup_identity(name, source, staging_sha)
    need(callable(verify), "A completed-run verification callback is required")
    work, backup = Path(work), _directory(backup)
    verify(work, name)
    folder = work / name
    inventory = _tree_inventory(folder)
    marker = {"schema": BACKUP_SCHEMA, "status": "completed", "name": name,
              "source": source, "staging_sha256": staging_sha, **inventory}
    destination = backup / name
    if destination.exists() or destination.is_symlink():
        need(_verify_backup(destination, name, source, staging_sha) == marker,
             "Different completed backup preserved: " + str(destination))
        return marker
    _copy_inventory(folder, destination, inventory)
    need(_tree_inventory(folder) == inventory and _tree_inventory(destination) == inventory,
         "Completed directory changed during backup")
    wrapping.frozen(destination / "backup.json", encoded(marker))
    return _verify_backup(destination, name, source, staging_sha)


def restore_completed_backup(work, backup, name, source, staging_sha, verify):
    """Restore a verified byte inventory, then require caller compatibility.

    ``verify(work, name)`` runs in the real work context before the restored run
    is accepted. A failed callback leaves the rejected directory intact. An
    existing local directory must already match exactly and pass verification;
    partial/conflicting directories are never replaced. Returns None if no
    backup was supplied or no backup directory exists.
    """
    if backup is None:
        return None
    _backup_identity(name, source, staging_sha)
    need(callable(verify), "A completed-run verification callback is required")
    work, backup = Path(work), Path(backup)
    need(not backup.is_symlink(), "Symbolic-link backup root preserved")
    origin = backup / name
    if not origin.exists() and not origin.is_symlink():
        return None
    marker = _verify_backup(origin, name, source, staging_sha)
    inventory = {key: marker[key] for key in ("files", "directories")}
    destination = work / name
    if destination.exists() or destination.is_symlink():
        need(_tree_inventory(destination) == inventory,
             "Partial or conflicting local run preserved: " + str(destination))
    else:
        _directory(work)
        _copy_inventory(origin, destination, inventory)
        need(_tree_inventory(destination) == inventory, "Restored byte inventory differs")
    verify(work, name)
    return marker
