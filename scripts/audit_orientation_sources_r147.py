#!/usr/bin/env python3
"""Describe authenticated existing source angles; no image/model calls or selection."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess

INTAKE = "docs/additional-frame-intake-2026-11-07.json"
R52 = "data/reviews/additional-fronts-2026-11-27-r52/manifest.json"
R132 = "docs/thesis/evidence/real-review-r132/review-ledger.json"
R138 = "docs/thesis/evidence/real-review-r138/review-ledger.json"
R145 = "docs/thesis/evidence/holdout-return-r145/orientation-posthoc.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def repo_bytes(repo, relative):
    path = repo / relative
    return path.read_bytes() if path.is_file() else subprocess.check_output(
        ["git", "show", "HEAD:" + relative], cwd=repo)


def description(values):
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, **{k: None for k in ("min", "q1", "median", "q3", "max", "iqr")}}
    def quantile(p):
        i = (len(ordered) - 1) * p
        lo, hi = math.floor(i), math.ceil(i)
        return ordered[lo] + (i - lo) * (ordered[hi] - ordered[lo])
    q1, med, q3 = (quantile(p) for p in (.25, .5, .75))
    return dict(count=len(ordered), min=ordered[0], q1=q1, median=med,
                q3=q3, max=ordered[-1], iqr=q3-q1)


def measure(raw, width, height):
    rows, groups, invalid, angles = [], Counter(), Counter(), []
    noncanonical = 0
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        row = {"row": number, "angle_deg": None}
        try:
            v = list(map(float, line.split()))
            valid = (len(v) == 11 and all(map(math.isfinite, v)) and v[0] == 0
                     and all(0 <= x <= 1 for x in v[1:5]) and v[3] > 0 and v[4] > 0
                     and v[7] in (0, 2) and v[10] in (0, 2))
        except ValueError:
            valid = False
        if not valid:
            row["invalid"] = "invalid_schema"
            invalid[row["invalid"]] += 1
            rows.append(row)
            continue
        known = int(v[7] == 2) + int(v[10] == 2)
        groups[str(known)] += 1
        row["known_corners"] = known
        noncanonical += sum(v[i+2] == 0 and (v[i] != 0 or v[i+1] != 0) for i in (5, 8))
        if known == 2:
            dx, dy = width * (v[8]-v[5]), height * (v[9]-v[6])
            if not all(0 <= v[i] <= 1 for i in (5, 6, 8, 9)):
                row["invalid"] = "known_point_outside_support"
            elif dx <= 0:
                row["invalid"] = "nonpositive_dx"
            else:
                row["angle_deg"] = math.degrees(math.atan2(dy, dx))
                angles.append(row["angle_deg"])
            if "invalid" in row:
                invalid[row["invalid"]] += 1
        rows.append(row)
    counts = {str(k): groups[str(k)] for k in range(3)}
    return {"fronts": len(rows), "known_corner_groups": counts,
            "unknown_angle_fronts": counts["0"] + counts["1"],
            "invalid_rows": sum(invalid.values()), "invalid_reasons": dict(invalid),
            "noncanonical_unknown_slots": noncanonical,
            "measurable_angles": len(angles), "angle_deg": description(angles)}, rows


def summary(records, private, bounds):
    medians = [r["angle_deg"]["median"] for r in records if r["measurable_angles"]]
    angles = [p["angle_deg"] for r in records for p in private[r["photo"]]
              if p["angle_deg"] is not None]
    return {"photographs": len(records),
            **{k: sum(r[k] for r in records) for k in
               ("fronts", "unknown_angle_fronts", "invalid_rows", "measurable_angles")},
            "known_corner_groups": {str(k): sum(r["known_corner_groups"][str(k)] for r in records)
                                    for k in range(3)},
            "photo_medians_deg": description(medians), "pooled_front_angles_deg": description(angles),
            "photo_medians_below_F": sum(x < bounds[0] for x in medians),
            "photo_medians_above_F": sum(x > bounds[1] for x in medians)}


def run(args):
    protocol_raw = args.protocol.read_bytes()
    protocol = json.loads(protocol_raw)
    require(protocol["schema"] == "r147-source-orientation-protocol-v1", "Protocol schema differs")
    inputs = {}
    for relative, expected in protocol["inputs_sha256"].items():
        raw = repo_bytes(args.repo, relative)
        require(sha(raw) == expected, "Input hash differs: " + relative)
        inputs[relative] = json.loads(raw)
    roles_raw = args.roles.read_bytes()
    require(sha(roles_raw) == protocol["roles_sha256"], "Role manifest differs")
    roles = json.loads(roles_raw)["records"]
    by_hash = {r["image_sha256"]: r for r in roles}
    require(len(by_hash) == len(roles) == 143, "Role identity inventory differs")
    status, reviewed = {}, {}
    for row in inputs[R52]["frames"]:
        ident = row["image_id"]
        status[ident] = "complete_candidate" if row["annotation_complete"] else "hold"
        rel = "proposals/" + ident + ".txt"
        reviewed[ident] = (str(Path(R52).parent / rel), inputs[R52]["files"][rel])
    for path in (R132, R138):
        for row in inputs[path]["images"]:
            ident = row["image_id"]
            status[ident] = "complete_candidate" if row["annotation_complete"] else "hold"
            reviewed[ident] = (str(Path(path).parent / "candidate-labels" / (ident+".txt")),
                               row["candidate_label_sha256"])
    inventory = sorted(inputs[INTAKE]["reviewed320_records"], key=lambda r: r["image"])
    require(len(inventory) == 320 and len({r["image_sha256"] for r in inventory}) == 320,
            "Source inventory differs")
    payloads, used = {}, set()
    for row in inventory:
        ident = Path(row["image"]).stem
        raw = (args.source_labels / (ident+".txt")).read_bytes()
        require(sha(raw) == row["label_sha256"], "Source label differs: " + ident)
        require(len(raw.decode().splitlines()) == row["object_count"], "Row count differs: " + ident)
        require((row["width"], row["height"]) == (1280, 720), "Dimensions differ")
        payloads[ident] = raw
        if row["image_sha256"] in by_hash:
            used.add(ident)
    require(len(used) == 6, "R144 pool overlap differs")
    bank = sorted(k for k, v in status.items() if v == "complete_candidate" and k not in used)
    require(len(bank) == 4, "Fixed complete-unused bank differs")
    reviewed_payloads = {}
    for ident in bank:
        relative, expected = reviewed[ident]
        raw = repo_bytes(args.repo, relative)
        require(sha(raw) == expected, "Reviewed label differs: " + ident)
        reviewed_payloads[ident] = raw
    base = inputs[R145]["roles"]["detector_fit"]["photograph_median_description"]
    bounds = [base["minimum_deg"], base["maximum_deg"]]
    output, details, private_rows = [], [], {}
    for i, source in enumerate(inventory, 1):
        ident = Path(source["image"]).stem
        measure_out, rows = measure(payloads[ident], source["width"], source["height"])
        photo = "S%03d" % i
        role = by_hash.get(source["image_sha256"], {}).get("role", "outside_R144_source_union")
        output.append(dict(photo=photo, role=role, review_status=status.get(ident, "not_previously_reviewed"),
                           **measure_out))
        private_rows[photo] = rows
        details.append(dict(photo=photo, source_id=ident, source=source, rows=rows))
    reviewed_output = []
    for i, ident in enumerate(bank, 1):
        measured, rows = measure(reviewed_payloads[ident], 1280, 720)
        photo = "C%02d" % i
        reviewed_output.append(dict(photo=photo, **measured))
        private_rows[photo] = rows
        details.append(dict(photo=photo, source_id=ident, reviewed_path=reviewed[ident][0],
                            reviewed_sha256=reviewed[ident][1], rows=rows))
    subsets = {"all_raw_source": output}
    for role in ("detector_fit", "heldout", "outside_R144_source_union"):
        subsets[role] = [r for r in output if r["role"] == role]
    for state in ("complete_candidate", "hold", "not_previously_reviewed"):
        subsets["outside_R144_"+state] = [r for r in subsets["outside_R144_source_union"]
                                          if r["review_status"] == state]
    subsets["reviewed_four"] = reviewed_output
    public = dict(schema="r147-source-orientation-results-v1", protocol_sha256=sha(protocol_raw),
                  protocol_source_commit_scope="Local preparation provenance only; not required for replay.",
                  input_reader="Read checkout files or HEAD Git objects; exact protocol/manifest file hashes are authoritative.",
                  script_sha256=sha(Path(__file__).read_bytes()), inputs_sha256=protocol["inputs_sha256"],
                  roles_sha256=sha(roles_raw), F_photo_median_interval_deg=bounds,
                  prior_dominant_C_photo_median_deg=inputs[R145]["dominant_scene"]["orientation"]["median_deg"],
                  all_320_source_label_hashes_verified=True, raw_photographs=output,
                  reviewed_four_photographs=reviewed_output,
                  summaries={k: summary(v, private_rows, bounds) for k, v in subsets.items()},
                  work=dict(raw_label_files=320, reviewed_label_files=4, image_reads=0,
                            detector_forwards=0, label_edits=0, training_admissions=0, training_batch_selection=False),
                  limits=protocol["limits"])
    private = dict(schema="r147-private-source-orientation-v1", protocol_sha256=sha(protocol_raw), records=details)
    for path, result in ((args.output, public), (args.private_output, private)):
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = encoded(result)
        require(not path.exists() or path.read_bytes() == raw, "Refusing differing output: " + str(path))
        path.write_bytes(raw)
    print(json.dumps({"source_coverage": public["summaries"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "protocol", "source-labels", "roles", "output", "private-output"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(parser.parse_args())
