#!/usr/bin/env python3
"""Independent, read-only R150 diagnostic archive audit. Never imports a model runtime."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import stat
import subprocess
import tempfile
import zipfile

import numpy as np


COUNTS = Counter()


def check(condition, category, detail):
    COUNTS[category] += 1
    if not condition:
        raise AssertionError(f"{category}: {detail}")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def safe_member(name):
    path = PurePosixPath(name)
    return bool(name) and not path.is_absolute() and ".." not in path.parts and "\\" not in name


def update_indices(epochs):
    last, result = -1, []
    for index in range(epochs * 57):
        accumulation = max(1, round(1 + 31 * index / 171)) if index < 171 else 32
        if index - last >= accumulation:
            result.append(index)
            last = index
    return result


def audit_public(public, protocol):
    """The same 87 independently specified checks used before archive access."""
    def equal(a, b, label):
        check(a == b, "public_arithmetic", label)
    for role in ("reference", "candidate"):
        arm = public["arms"][role]
        equal(arm["epochs"], list(range(1,36)), "Public epoch sequence")
        for key in ("batches", "images", "steps"):
            equal(arm[key], protocol["budget"][key], "Public budget")
        equal(arm["export_forward_calls"], protocol["evaluation"]["forwards_per_arm"], "Public export forwards")
        equal(arm["training_receipt_sha256"], public["training_pair"]["receipts_sha256"][role], "Public receipt binding")
        equal(sum(arm["exposure"]["angles"].values()), arm["images"], "Public angle count")
        for head in ("one2one", "one2many"):
            v = public["evaluation"]["controls"][role][head]
            m, c, groups = v["metrics"], v["complete_corner_pairs"], v["known_corner_groups"]
            equal(m["tp"]+m["fn"], m["gold_count"], "Public reference partition")
            equal(m["tp"]+m["fp"], m["prediction_count"], "Public output partition")
            equal(m["duplicate_fp"]+m["other_fp"], m["fp"], "Public extra partition")
            equal(m["returned_endpoints"]+m["missing_endpoints"], m["visible_endpoints"], "Public endpoint partition")
            equal(m["returned_endpoints"]/m["visible_endpoints"], m["endpoint_coverage"], "Public endpoint coverage")
            for key, metric in (("fronts","gold_count"),("matched","tp"),("missed","fn")):
                equal(sum(g[key] for g in groups.values()), m[metric], "Public known-corner groups")
            for key, metric in (("fronts","gold_count"),("misses","fn"),("total_extras","fp")):
                equal(sum(g["counts"][role][head][key] for g in public["subgroups"].values()), m[metric], "Public subgroup sums")
            equal(c["eligible"], groups["2"]["fronts"], "Public eligible complete pairs")
            equal(c["available"], groups["2"]["matched"], "Recorded complete-pair availability")
    for head in ("one2one", "one2many"):
        a,b = (public["evaluation"]["controls"][role][head] for role in ("reference","candidate"))
        c = public["evaluation"]["changes"][head]
        equal(b["metrics"]["tp"]-a["metrics"]["tp"], c["newly_matched_references"]-c["lost_matched_references"], "Public matched identity change")
        equal(b["metrics"]["returned_endpoints"]-a["metrics"]["returned_endpoints"], c["available_endpoints_gained"]-c["available_endpoints_lost"], "Public endpoint identity change")
        equal(a["metrics"]["returned_endpoints"]-c["available_endpoints_lost"], c["common_endpoint_errors_changed"], "Recorded reference common-endpoint population")
        equal(b["metrics"]["returned_endpoints"]-c["available_endpoints_gained"], c["common_endpoint_errors_changed"], "Recorded candidate common-endpoint population")
        equal(c["common_endpoint_errors_improved"]+c["common_endpoint_errors_worsened"], c["common_endpoint_errors_changed"], "Public shared error direction partition")
        for key in ("available","within5","within10"):
            equal(b["complete_corner_pairs"][key]-a["complete_corner_pairs"][key], c["pair_changes"][key]["gained"]-c["pair_changes"][key]["lost"], "Public pair identity change")
    angles = Counter(str([-20,0,20][(epoch-1+index%3)%3]) for epoch in range(1,36) for index in range(113))
    for angle in ("-20","0","20"):
        equal(angles[angle], public["arms"]["candidate"]["exposure"]["angles"][angle], "Independent public finite-angle count")
    equal(update_indices(35), protocol["budget"]["optimizer_batch_indices"], "Independent public optimizer indices")
    equal(len(update_indices(35)), protocol["budget"]["steps"], "Independent public optimizer count")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--extracted", type=Path, help="Optional existing extraction; all bytes are verified against ZIP.")
    parser.add_argument("--public-receipt", type=Path, help="Defaults to the returned R150 receipt within the repository.")
    parser.add_argument("--protocol", type=Path, help="Defaults to the frozen R150 protocol within the repository.")
    parser.add_argument("--repo", "--repository", dest="repository", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    temporary = tempfile.TemporaryDirectory(prefix="r151-return-audit-")
    if args.extracted is None:
        root = Path(temporary.name) / "return"
        root.mkdir()
        with zipfile.ZipFile(args.archive) as z:
            check(len(z.namelist()) == len(set(z.namelist())), "archive", "Unique extraction names")
            for info in z.infolist():
                check(safe_member(info.filename) and not stat.S_ISLNK(info.external_attr >> 16)
                      and not info.is_dir(), "archive", "Safe extraction member")
                path = root / info.filename
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    stream.write(z.read(info.filename))
    else:
        root = args.extracted.resolve()
    args.public_receipt = args.public_receipt or args.repository / "docs/thesis/evidence/orientation-training-r150/colab-result-receipt.json"
    args.protocol = args.protocol or args.repository / "docs/thesis/evidence/orientation-training-r150/protocol.json"
    public, protocol = read(args.public_receipt), read(args.protocol)
    audit_public(public, protocol)
    expected_archive = public["diagnostics_archive"]
    check(args.archive.stat().st_size == expected_archive["bytes"] == 102406090,
          "archive", "Archive byte length")
    check(sha(args.archive) == expected_archive["sha256"], "archive", "Archive SHA256")
    inventory = read(root / "inventory.json")
    check(len(inventory) == expected_archive["inventory_members_hash_verified"] == 143,
          "archive", "Inventory member count")
    check(sha(root / "inventory.json") == expected_archive["inventory_sha256"],
          "archive", "Inventory SHA256")
    with zipfile.ZipFile(args.archive) as z:
        infos = z.infolist()
        names = [i.filename for i in infos]
        check(len(names) == len(set(names)) == expected_archive["members"] == 144,
              "archive", "Unique ZIP member count")
        check(set(names) == set(inventory) | {"inventory.json"}, "archive", "Exact inventory membership")
        check(all(safe_member(i.filename) and not stat.S_ISLNK(i.external_attr >> 16) for i in infos),
              "archive", "Safe ordinary ZIP members")
        check(z.testzip() is None, "archive", "ZIP CRC")
        for name, record in inventory.items():
            path = root / name
            check(path.is_file() and not path.is_symlink(), "inventory", "Extracted ordinary file")
            check(path.stat().st_size == record["bytes"], "inventory", "Member byte length")
            check(sha(path) == record["sha256"], "inventory", "Member SHA256")
            check(digest(z.read(name)) == record["sha256"], "inventory", "ZIP-to-extraction identity")

    source, stage = read(root / "source.json"), read(root / "work/staging.json")
    mapping = source["files_sha256"]
    check(source["source_commit"] == public["source_commit"], "bindings", "Immutable source commit")
    check(sha(root / "source.json") == public["source_manifest_sha256"], "bindings", "Source manifest bytes")
    check(sha(args.protocol) == stage["protocol_sha256"] == public["protocol_sha256"],
          "bindings", "Frozen protocol bytes")
    check(len(mapping) == 141 and mapping == stage["source_files_sha256"],
          "bindings", "Complete source closure")
    check(mapping["docs/thesis/evidence/orientation-training-r150/protocol.json"] == sha(args.protocol),
          "bindings", "Source closure binds protocol")
    check(sha(root / "work/staging.json") == public["staging_sha256"], "bindings", "Staging receipt")
    check(stage["initializer_sha256"] == public["initializer_sha256"] == protocol["initializer"]["checkpoint_sha256"]
          and stage["initializer_bytes"] == protocol["initializer"]["checkpoint_bytes"], "bindings", "Initializer declaration")
    source_files_verified = 0
    source_git_fallbacks = 0
    for name, expected in mapping.items():
        check(safe_member(name), "source_files", "Safe repository source path")
        path = args.repository / name
        raw = path.read_bytes() if path.is_file() and not path.is_symlink() else b""
        if digest(raw) != expected:
            raw = subprocess.run(["git", "-C", str(args.repository), "show", source["source_commit"] + ":" + name],
                                 check=True, capture_output=True, timeout=60).stdout
            source_git_fallbacks += 1
        check(digest(raw) == expected, "source_files", "Bytes agree with immutable source manifest")
        source_files_verified += 1
    roles = read(root / "work/inputs/audit.json")
    check(sha(root / "work/inputs/audit.json") == stage["role_manifest_sha256"] == protocol["data"]["roles_sha256"],
          "bindings", "Role manifest bytes")
    fit = sorted((r for r in roles["records"] if r["role"] == "detector_fit"), key=lambda r: r["id"])
    heldout = [r for r in roles["records"] if r["role"] == "heldout"]
    check(len(fit) == 113 and sum(r["front_count"] for r in fit) == 3131
          and sum(r["known_corners"] for r in fit) == 5676 and sum(r["empty"] for r in fit) == 10,
          "membership", "F113 source census")
    check(len(heldout) == 30 and sum(r["front_count"] for r in heldout) == 910,
          "membership", "C30 source census")
    check(stage["source_fit_ids"] == [r["id"] for r in fit] and stage["heldout_records"] == heldout,
          "membership", "Staged source roles")
    check(stage["budget"] == protocol["budget"] and stage["recipe"] == protocol["recipe"],
          "bindings", "Staged recipe and budget")
    records = {r["id"]: r for r in stage["records"]}
    check(len(records) == 113 and stage["prepared_views"] == 339, "membership", "Finite view inventory")
    for i, raw in enumerate(fit):
        r = records[raw["id"]]
        check({k:v for k,v in r.items() if k not in ("source_index", "phase", "views")} == raw,
              "membership", "Staged source metadata")
        check(r["source_index"] == i and r["phase"] == i % 3 and set(r["views"]) == {"-20", "0", "20"},
              "membership", "Finite phase and angle inventory")

    runs, trace_summaries = {}, {}
    run_dirs = sorted((root / "work/runs").iterdir())
    check(len(run_dirs) == 12, "training", "Two measured, four pilot and six proof receipts")
    missing_native_models = 0
    for directory in run_dirs:
        value = read(directory / "receipt.json")
        runs[directory.name] = value
        mode, role = value["mode"], value["role"]
        epoch_count = len(value["epochs"])
        check(value["epochs"] == list(range(1, epoch_count + 1)), "training", "Contiguous committed epoch ledger")
        check(epoch_count == 35 if mode == "train" else epoch_count in (2,4) if mode == "proof" else epoch_count == 1,
              "training", "Declared stopping boundary")
        check(value["status"] == {"train":"complete", "proof":"proof-complete", "gpu-pilot":"pilot-complete", "cpu-pilot":"pilot-complete"}[mode],
              "training", "Completion status")
        indices = update_indices(epoch_count)
        check((value["batches"], value["images"], value["steps"]) == (57*epoch_count,113*epoch_count,len(indices))
              and value["optimizer_batch_indices"] == indices, "training", "Consumed batch, image and update schedule")
        check(value["source_sha256"] == mapping and value["staging_sha256"] == public["staging_sha256"],
              "bindings", "Run source/staging identity")
        check(value["initializer_sha256"] == public["initializer_sha256"]
              and value["construction_state_sha256"] == protocol["initializer"]["loaded_FP32_state_sha256"],
              "bindings", "Run initializer and loaded tensor digest")
        check(value["role_manifest_sha256"] == stage["role_manifest_sha256"], "bindings", "Run role identity")
        wanted_recipe = dict(protocol["recipe"])
        if mode == "cpu-pilot":
            wanted_recipe["imgsz"] = 320
        check(value["recipe"] == wanted_recipe, "training", "Actual declared recipe")
        check(value["C_detector_exposure"] == value["DEV_detector_exposure"] == 0
              and value["model_forward_calls"] == {"train_model":57*epoch_count,"ema_validation_model":0}
              and value["constructor_calibration_forwards"] == 0
              and value["training_dual_head_forwards"] == 57*epoch_count
              and value["both_native_head_branches_trainable"] is True
              and value["source_empty_presentations"] == 10*epoch_count,
              "training", "Training and heldout forward ledger")
        boundaries=[]
        for e in range(1,epoch_count+1):
            o2m=max(1-e/34,0)*(.8-.1)+.1
            boundaries.append({"updates":e,"o2m":o2m,"o2o":max(1-o2m,0)})
        check(value["criterion_boundaries"] == boundaries, "training", "Criterion schedule")
        check(value["native_fp16_resume"] is False and value["fresh_optimizer_and_criterion"] is True,
              "training", "Warm-start and exact-resume distinction")
        for name, expected in value["artifacts"].items():
            path=directory/name
            if path.exists():
                check(sha(path)==expected,"run_artifacts","Available training artifact digest")
            else:
                check(name=="fit/weights/last.pt","run_artifacts","Only declared model omitted")
                missing_native_models+=1
        csv_rows=list(csv.DictReader((directory/"fit/results.csv").open()))
        check([int(r["epoch"]) for r in csv_rows]==list(range(1,epoch_count+1)),"training","CSV committed epoch sequence")
        check(all(math.isfinite(float(v)) for r in csv_rows for v in r.values()),"training","Finite saved CSV values")
        seen, angles, signed, flips, fronts, known, batches, images = Counter(),Counter(),Counter(),0,0,0,0,0
        for row in rows(directory/"consumed-batches.jsonl"):
            epoch=batches//57+1
            ids=row["image_ids"]
            check(row["batch_index"]==batches and row["epoch"]==epoch
                  and len(ids)==(1 if batches%57==56 else 2),"trace","Batch order and size")
            check(row["image_tensor"]["shape"]==[len(ids),3,wanted_recipe["imgsz"],wanted_recipe["imgsz"]]
                  and row["image_tensor"]["dtype"]=="torch.float32", "trace", "Consumed tensor shape and dtype")
            check(set(row["target_retention"])==set(ids) and set(row["labels_by_image"])==set(ids)
                  and len(row["finite_views"])==len(row["augmentation_trace"])==len(ids),"trace","Per-source trace coverage")
            for identifier,finite,aug in zip(ids,row["finite_views"],row["augmentation_trace"],strict=True):
                r=records[identifier]
                angle=0 if role=="reference" else [-20,0,20][(epoch-1+r["source_index"]%3)%3]
                view=r["views"][str(angle)]
                check(finite["source_id"]==aug["image_id"]==identifier and finite["epoch"]==epoch
                      and finite["role"]==role and finite["source_index"]==r["source_index"]
                      and finite["angle_clockwise"]==angle,"trace","Finite-source schedule")
                check(finite["view_image_sha256"]==view["image_sha256"]
                      and finite["view_label_sha256"]==view["label_sha256"]
                      and finite["decoded_rgb_sha256"]==view["rgb_sha256"],"trace","Selected finite-view identity")
                check(finite["fronts_before_native"]==r["front_count"]
                      and finite["known_endpoints_before_native"]==r["known_corners"],"trace","Pre-native target census")
                flip=[d for d in aug["native_draws"] if d["owner"]=="RandomFlip" and d["direction"]=="horizontal"]
                check(len(flip)==1 and 0<=flip[0]["value"]<=1,"trace","Observed horizontal flip")
                flipped=flip[0]["value"]<.5
                flips+=int(flipped)
                angles[str(angle)]+=1
                signed[str(-angle if flipped else angle)]+=1
                actual=row["target_retention"][identifier]
                check(actual["fronts"]==row["labels_by_image"][identifier]["cls"]["shape"][0],"trace","Target tensor row census")
                if wanted_recipe["imgsz"]==1472:
                    slot="hflipped_visibility_sha256" if flipped else "visibility_sha256"
                    check(actual["fronts"]==r["front_count"] and actual["known_endpoints"]==r["known_corners"]
                          and actual["visibility_sha256"]==view[slot],"target_retention","Post-native target and visible-slot identity")
                fronts+=actual["fronts"]
                known+=actual["known_endpoints"]
            seen.update(ids)
            images+=len(ids)
            batches+=1
            if batches%57==0:
                check(seen==Counter(records.keys()),"trace","Every F source exactly once per epoch")
                seen.clear()
        check(not seen and (batches,images)==(value["batches"],value["images"]),"trace","Complete committed trace")
        check(value["exposure"]=={"batches":batches,"images":images,"angles":dict(angles)},"trace","Receipt exposure reproduction")
        trace_summaries[directory.name]={"epochs":epoch_count,"batches":batches,"images":images,
            "updates":len(indices),"angles_before_flip":dict(angles),"signed_angles_after_flip":dict(signed),
            "horizontal_flips":flips,"consumed_front_targets":fronts,"consumed_known_endpoints":known,
            "restored_epoch":(value.get("restored_from") or {}).get("epoch"),
            "boundary_digest_records":len(value["boundary_state_components_sha256"])}

    paired_modes={}
    for mode in ("cpu-pilot","gpu-pilot","train"):
        names=[role if mode=="train" else mode+"-"+role for role in ("reference","candidate")]
        left,right=(runs[name] for name in names)
        check(left["runtime"]==right["runtime"] and left["construction_state_sha256"]==right["construction_state_sha256"],
              "pairing","Full runtime and loaded initialization")
        count=0
        for a,b in zip(rows(root/"work/runs"/names[0]/"consumed-batches.jsonl"),
                       rows(root/"work/runs"/names[1]/"consumed-batches.jsonl"),strict=True):
            check(all(a[k]==b[k] for k in ("batch_index","epoch","image_ids","augmentation_trace")),
                  "pairing","Realized nuisance observations and source order")
            count+=1
        paired_modes[mode]=count
    pair=read(root/"work/pair.json")
    check(pair==public["training_pair"] and sha(root/"work/pair.json")==public["pair_sha256"],"bindings","Public pair receipt")
    proof_summary={}
    state_component_names=set()
    for role in ("reference","candidate"):
        measured=runs[role]
        proofpath=root/f"work/proof-0-{role}/verified.json"
        proof=read(proofpath)
        check(sha(proofpath)==public["arms"][role]["continuation_proof"]["sha256"]
              and proof["status"]=="passed" and proof["boundaries"]==[[1,2],[3,4]],"proof","Proof identity and boundaries")
        check(proof["runtime"]==measured["runtime"]==runs["gpu-pilot-"+role]["runtime"]
              and proof["source_sha256"]==mapping and proof["staging_sha256"]==public["staging_sha256"],
              "proof","Same-runtime proof and measured run")
        for relative,expected in proof["evidence_sha256"].items():
            check(sha(root/"work"/relative)==expected,"proof","Proof evidence receipt hash")
        baseline=runs[f"proof-0-{role}-baseline"]
        report=[]
        for boundary,stop in ((1,2),(3,4)):
            fork=runs[f"proof-0-{role}-fork{boundary}"]
            before,after=baseline["boundary_state_components_sha256"],fork["boundary_state_components_sha256"]
            check(before[f"boundary-{boundary}"]==after[f"restored-{boundary}"]
                  and before[f"boundary-{stop}"]==after[f"boundary-{stop}"],"proof","Exact restored and continued component digests")
            state_component_names.update(before[f"boundary-{boundary}"])
            basepath=root/f"work/runs/proof-0-{role}-baseline/consumed-batches.jsonl"
            forkpath=root/f"work/runs/proof-0-{role}-fork{boundary}/consumed-batches.jsonl"
            with basepath.open("rb") as base, forkpath.open("rb") as branch:
                n=0
                for line in branch:
                    check(line==base.readline(),"proof","Byte-identical resumed trace prefix")
                    n+=1
            check(n==stop*57,"proof","Complete resumed trace prefix")
            report.append({"restore_epoch":boundary,"compare_epoch":stop,"component_digests_compared_each_boundary":14,
                           "continued_physical_batches":57,"continued_physical_images":113,
                           "continued_physical_updates":len(update_indices(stop))-len(update_indices(boundary)),
                           "byte_identical_prefix_rows":n})
        proof_summary[role]=report
        check(measured["gates"]["exact-resume-proof"]==sha(proofpath)
              and measured["gates"]["gpu-pilot"]==sha(root/f"work/runs/gpu-pilot-{role}/receipt.json")
              and measured["gates"]["cpu-pilot"]==sha(root/f"work/runs/cpu-pilot-{role}/receipt.json"),
              "proof","Measured run gate receipt bindings")
        arm=public["arms"][role]
        check(sha(root/f"work/runs/{role}/receipt.json")==arm["training_receipt_sha256"]
              and sha(root/f"work/runs/{role}/consumed-batches.jsonl")==arm["consumed_batches_sha256"],
              "bindings","Public measured run and trace bindings")
        check(all(measured[k]==arm[k] for k in ("status","epochs","batches","images","steps","exposure","native_fp16_resume","C_detector_exposure","DEV_detector_exposure")),
              "bindings","Compact receipt training field projection")
        check(measured["fixed_output"]=={"epoch":35,"kind":"native-half-EMA","path":"fit/weights/last.pt","selection":"fixed-final-pass"},
              "training","Fixed final native EMA inference artifact")
    check(len(state_component_names)==14,"proof","Fourteen state component categories")

    export_receipts={}
    decoder_count=0
    decoder_bytes=0
    input_hashes={}
    for role in ("reference","candidate"):
        folder=root/f"work/exports/{role}"
        value=read(folder/"receipt.json")
        export_receipts[role]=value
        check(sha(folder/"receipt.json")==public["arms"][role]["export_receipt_sha256"],"exports","Public export receipt digest")
        check(value["actual_forward_calls"]==value["completed_images"]==value["requested_images"]==30
              and value["status"]=="complete" and value["failure"] is None and value["optimizer_updates"]==0
              and value["labels_read"] is False and value["both_full_numeric_decoders_saved"] is True
              and value["model_state_unchanged"] is True
              and value["model_state_sha256"]==value["model_state_after_sha256"],"exports","Frozen complete export contract")
        check(value["model_sha256"]==public["arms"][role]["model_sha256"]==runs[role]["artifacts"]["fit/weights/last.pt"]
              and value["training_receipt_sha256"]==public["arms"][role]["training_receipt_sha256"],
              "exports","Export model and run bindings")
        for name,expected in value["output_sha256"].items():
            check(Path(name).name==name and sha(folder/name)==expected,"exports","Export artifact hash")
        traces=read(folder/"traces.json")
        check([r["image_id"] for r in traces]==[r["id"] for r in heldout]
              and [r["forward_number"] for r in traces]==list(range(1,31)),"exports","Exact original C30 order and forward ledger")
        input_hashes[role]=[t["input_tensor_sha256"] for t in traces]
        for trace in traces:
            with np.load(folder/("full-decoder-"+trace["image_id"]+".npz"),allow_pickle=False) as arrays:
                check(set(arrays.files)=={"one2one","one2many"},"decoders","Both decoder branches")
                for head in ("one2one","one2many"):
                    a=arrays[head]
                    check(a.shape==(1,11,19320) and a.dtype==np.float32 and bool(np.isfinite(a).all()),"decoders","Complete finite FP32 decoder")
                    check(digest(a.tobytes())==trace["heads"][head]["decoded_sha256"]
                          and list(a.shape)==trace["heads"][head]["decoded_shape"],"decoders","Numeric decoder-to-forward digest")
                    decoder_count+=1
                    decoder_bytes+=a.nbytes
        proposals=read(folder/"proposals.json.gz")
        check(set(proposals["images"])=={r["id"] for r in heldout} and proposals["reference_labels_used"] is False,
              "exports","Saved prediction membership")
    check(export_receipts["reference"]["runtime"]==export_receipts["candidate"]["runtime"],"exports","Exact full paired export runtime")
    check(input_hashes["reference"]==input_hashes["candidate"],"exports","Identical C30 input tensors across arms")
    check(decoder_count==120,"decoders","Both heads on all sixty completed forwards")

    result=read(root/"work/evaluation/results.json")
    private=read(root/"work/evaluation/private-results.json.gz")
    check(sha(root/"work/evaluation/results.json")==public["evaluation_results_sha256"]
          and sha(root/"work/evaluation/private-results.json.gz")==public["private_results_sha256"],"evaluation","Public evaluation artifact bindings")
    check(private["public"]==result and len(private["per_image"])==30,"evaluation","Private/public evaluation identity")
    check(all(result[k]==v for k,v in public["evaluation"].items()),"evaluation","Compact receipt evaluation projection")
    check(result["source_sha256"]==mapping and result["protocol_sha256"]==public["protocol_sha256"],"evaluation","Scoring source/protocol identity")
    for name,block in public["subgroups"].items():
        recorded=result["predeclared_subgroups"][name]
        check(recorded["photographs"]==block["photographs"],"evaluation","Subgroup photograph totals")
        for role in ("reference","candidate"):
            for head in ("one2one","one2many"):
                m=recorded["arms"][role][head]["metrics"]
                check(block["counts"][role][head]=={"fronts":m["gold_count"],"misses":m["fn"],"total_extras":m["fp"]},
                      "evaluation","Public subgroup metric projection")

    summary={"schema":"r151-independent-return-audit-v1","status":"complete",
      "audited_source_commit":source["source_commit"],"public_receipt_sha256":sha(args.public_receipt),
      "archive":{"sha256":sha(args.archive),"bytes":args.archive.stat().st_size,"members":144,
                 "inventory_members_independently_verified":143,"zip_crc_verified":True,"inventory_sha256":sha(root/"inventory.json")},
      "source":{"closure_members":141,"files_independently_verified":source_files_verified,"pinned_git_fallbacks":source_git_fallbacks,
                "protocol_sha256":sha(args.protocol),"manifest_sha256":sha(root/"source.json")},
      "training":{"measured_pair_passes":70,"batches":3990,"presentations":7910,"optimizer_updates":152,
                  "pairing_batches":paired_modes,"full_runtime_equal":True,"all_recorded_full_resolution_consumed_targets_retained":True,
                  "run_summaries":trace_summaries,
                  "main_receipt_wall_seconds_scope":"Last process segment only; reference resumed after epoch27 and candidate after25.",
                  "total_physical_work_scope":"84 full-resolution pass equivalents is the planned fresh successful work; failed/discarded attempts are not reconstructed from this diagnostic subset."},
      "continuation":{"proofs":proof_summary,"component_categories":sorted(state_component_names),
                      "compared_recorded_component_digests":True,"raw_optimization_states_present":False,
                      "measured_ready_state_blobs_present":False},
      "exports":{"completed_forwards":60,"model_loads_in_this_audit":0,"new_detector_forwards":0,
                 "decoded_arrays":decoder_count,"decoded_numeric_bytes":decoder_bytes,"shape":[1,11,19320],
                 "dtype":"float32","all_finite":True,"all_forward_hashes_match":True,"full_runtime_equal":True,
                 "input_tensor_hashes_equal":True,"runtime":export_receipts["reference"]["runtime"]},
      "evaluation":{"public_projection_exact":True,"private_public_copy_exact":True,
                    "independent_public_arithmetic_checks":COUNTS["public_arithmetic"],
                    "full_scorer_replay_performed_by_this_audit":False,
                    "joint_improvement":result["joint_improvement"]},
      "omissions":{"native_model_files":missing_native_models,"original_source_pixels":True,
                   "staged_rasters_and_labels":True,"raw_checkpoint_and_optimizer_tensors":True},
      "privacy":{"scene_identifiers_coordinates_and_storage_ids_in_report":False},
      "checks_by_category":dict(sorted(COUNTS.items())),"checks_total":sum(COUNTS.values()),
      "audit_script_sha256":sha(Path(__file__))}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({"status":"complete","checks":sum(COUNTS.values()),"inventory_members":143,
                      "source_files":source_files_verified,"decoded_arrays":decoder_count,
                      "model_loads":0,"detector_forwards":0},sort_keys=True))
    temporary.cleanup()


if __name__ == "__main__":
    main()
