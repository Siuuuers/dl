#!/usr/bin/env python3
"""Render finished R133 evidence as one offline, original-pixel HTML report.

This renderer reads saved results. It never extracts verifier features, fits a
model, runs a detector, selects thresholds, or recomputes recognition scores.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import html
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from evaluate_pose import parse_pose_labels


ARMS = ("baseline", "lower", "admission", "rejection")
LABELS = {"baseline": "Baseline detector", "lower": "Lower-floor control",
          "admission": "Helper: weak admission", "rejection": "Helper: output rejection"}
esc = html.escape


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, expected=None):
    raw = path.read_bytes()
    need(expected is None or sha(raw) == expected, "Evidence hash differs: " + path.name)
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def member(root, name):
    path = root / name
    need(path.resolve().is_relative_to(root.resolve()), "Evidence path escapes its directory")
    return path


def number(value):
    need(math.isfinite(float(value)), "Nonfinite displayed geometry")
    return repr(float(value))


def short(value):
    return "Unavailable" if value is None else f"{value:.6g}"


def table(headers, rows, caption=None):
    head = "".join(f"<th scope=\"col\">{esc(str(v))}</th>" for v in headers)
    body = "".join("<tr>" + "".join(f"<td>{esc(str(v))}</td>" for v in row) + "</tr>" for row in rows)
    return ('<div class="table-scroll"><table>'
            + (f"<caption>{esc(caption)}</caption>" if caption else "")
            + f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>")


def load(evidence, data):
    protocol_path = evidence / "protocol.json"
    protocol = read(protocol_path)
    protocol_sha = sha(protocol_path.read_bytes())
    fit, dev = evidence / "fit", evidence / "dev"
    seal = read(fit / "sealed-fit.json")
    need(seal["protocol_sha256"] == protocol_sha, "Fit/protocol binding differs")
    for name, expected in seal["files"].items():
        need(sha(member(fit, name).read_bytes()) == expected, "Sealed fit member differs: " + name)
    results = read(dev / "results.json")
    need(results["schema"] == "r133-development-results-v1" and results["protocol_sha256"] == protocol_sha,
         "Completed development-result identity differs")
    need(results["sealed_fit_sha256"] == sha((fit / "sealed-fit.json").read_bytes())
         and results["model_sha256"] == sha((fit / "model.json").read_bytes()), "Result/fit binding differs")
    details = read(dev / "details.json.gz", results["outputs_sha256"]["details.json.gz"])
    scores = read(dev / "scores.json", results["outputs_sha256"]["scores.json"])
    need(scores["model_sha256"] == results["model_sha256"], "Displayed score/model binding differs")
    summary, calibration, model = (read(fit / name) for name in
                                    ("fit-summary.json", "calibration.json.gz", "model.json"))
    need(model["converged"] is True, "Only a completed fitted model may be reported")
    manifest = read(data / "input-manifest.json", seal["input_sha256"]["data_manifest"])
    need(manifest["r116_manifest_sha256"] == protocol["inputs"]["R116_manifest_sha256"],
         "Reference release differs")
    entries = {r["id"]: r for r in manifest["records"] if r["split"] == "val"}
    need(len(entries) == protocol["inputs"]["development_photos"], "DEV image count differs")
    gold = {}
    for image, entry in sorted(entries.items()):
        raw = member(data, entry["label"]).read_bytes()
        need(sha(raw) == entry["label_sha256"], "Reference label differs: " + image)
        gold[image] = parse_pose_labels(raw.decode(), 1280, 720, image)
    need(sum(map(len, gold.values())) == protocol["inputs"]["development_fronts"], "Reference census differs")
    need(set(details) == set(ARMS) and set(results["measurements"]) == set(ARMS), "Missing fixed output arm")
    for arm in ARMS:
        need(details[arm]["measurement"] == results["measurements"][arm], "Summary/detail measurement differs")
        need(set(details[arm]["images"]) == set(entries), "Incomplete per-image output arm")
        need(len(details[arm]["evaluation"]["cases"]) == sum(map(len, gold.values())), "Incomplete reference case ledger")
    hashes = {str(p.relative_to(evidence)): sha(p.read_bytes()) for p in
              (protocol_path, fit / "sealed-fit.json", fit / "model.json", fit / "fit-summary.json",
               fit / "calibration.json.gz", dev / "results.json", dev / "details.json.gz", dev / "scores.json")}
    return {"protocol": protocol, "summary": summary, "calibration": calibration, "model": model,
            "results": results, "details": details, "scores": scores, "gold": gold,
            "entries": entries, "hashes": hashes, "data_manifest_sha256": sha((data / "input-manifest.json").read_bytes())}


def indexes(bundle):
    cases, outputs, outcomes = {}, {}, {}
    for arm in ARMS:
        detail = bundle["details"][arm]
        cases[arm] = {r["reference_id"]: r for r in detail["evaluation"]["cases"]}
        outputs[arm] = {(image, anchor): prediction for image, stage in detail["images"].items()
                        for anchor, prediction in zip(stage["final_anchor_ids"], stage["predictions"])}
        outcomes[arm] = {(r["image"], r["anchor"]): "Matches " + r["reference_id"]
                         for r in detail["evaluation"]["cases"] if r["detected"]}
        outcomes[arm].update({(r["image"], r["anchor"]):
                             "Duplicate extra" if r["category"] == "duplicate" else "Other extra"
                             for r in detail["evaluation"]["unmatched"]})
    score_rows = {(r["image"], r["anchor"]): r for r in bundle["scores"]["rows"]}
    return cases, outputs, outcomes, score_rows


def reference_object(bundle, identity):
    image, row = identity.split("/")
    return bundle["gold"][image][int(row[1:]) - 1]


def crop(objects):
    boxes = [obj["bbox_xyxy"] for obj in objects if obj is not None]
    need(boxes, "Case has no displayed geometry")
    left, top = min(b[0] for b in boxes), min(b[1] for b in boxes)
    right, bottom = max(b[2] for b in boxes), max(b[3] for b in boxes)
    width, height = min(1280, max(240, math.ceil(right-left+64))), min(720, max(144, math.ceil(bottom-top+64)))
    x = max(0, min(1280-width, math.floor((left+right-width)/2)))
    y = max(0, min(720-height, math.floor((top+bottom-height)/2)))
    return [x, y, width, height]


def case_inventory(bundle, cases, outputs):
    records, counts = [], {}
    for arm in ("admission", "rejection"):
        old, new = cases["baseline"], cases[arm]
        def semantic_state(case, source):
            # Removing an earlier output renumbers later list positions without
            # changing their physical prediction, anchor, match or corner result.
            state = {key: value for key, value in case.items() if key != "prediction_index"}
            state["matched_prediction"] = outputs[source].get((case["image"], case["anchor"]))
            return state
        reference_ids = sorted(identity for identity in old
                               if semantic_state(old[identity], "baseline") != semantic_state(new[identity], arm))
        expected = bundle["results"]["changes"][arm]
        need(sorted(i for i in old if not old[i]["detected"] and new[i]["detected"]) == expected["gained"]
             and sorted(i for i in old if old[i]["detected"] and not new[i]["detected"]) == expected["lost"],
             "Published gain/loss ledger differs")
        for identity in reference_ids:
            before, after = old[identity], new[identity]
            image = before["image"]
            status = ("Recovered front" if not before["detected"] and after["detected"] else
                      "Newly missed front" if before["detected"] and not after["detected"] else "Changed matched/corner outcome")
            objects = [reference_object(bundle, identity), outputs["baseline"].get((image, before["anchor"])),
                       outputs[arm].get((image, after["anchor"]))]
            records.append({"section": "changes", "kind": "reference", "arm": arm, "image": image,
                            "identity": identity, "status": status, "crop": crop(objects),
                            "reference_id": identity, "before_anchor": before["anchor"], "after_anchor": after["anchor"]})
        added, removed = sorted(set(outputs[arm])-set(outputs["baseline"])), sorted(set(outputs["baseline"])-set(outputs[arm]))
        for direction, keys, source in (("added", added, arm), ("removed", removed, "baseline")):
            for image, anchor in keys:
                records.append({"section": "changes", "kind": "output", "arm": arm, "image": image,
                                "identity": f"{image}/A{anchor}", "status": "Added output" if direction == "added" else "Removed output",
                                "direction": direction, "anchor": anchor, "crop": crop([outputs[source][image, anchor]])})
        counts[arm] = {"changed_references": len(reference_ids), "added_outputs": len(added), "removed_outputs": len(removed)}
    potential = sorted(i for i in cases["baseline"] if not cases["baseline"][i]["detected"] and cases["lower"][i]["detected"])
    for identity in potential:
        item = cases["lower"][identity]
        image, anchor = item["image"], item["anchor"]
        records.append({"section": "potential", "kind": "potential", "arm": "admission", "image": image,
                        "identity": identity, "status": "Lower-floor recovery opportunity", "reference_id": identity,
                        "anchor": anchor, "crop": crop([reference_object(bundle, identity), outputs["lower"][image, anchor]])})
    return records, counts, potential


def box_svg(obj, label, reference=False):
    x0, y0, x1, y1 = obj["bbox_xyxy"]
    need(x1 >= x0 and y1 >= y0, "Inverted overlay box")
    parts = [f'<rect class="box" vector-effect="non-scaling-stroke" x="{number(x0)}" y="{number(y0)}" '
             f'width="{number(x1-x0)}" height="{number(y1-y0)}"/>',
             f'<text class="overlay-label" x="{number(x0+2)}" y="{number(y0+12 if y0 < 15 else y0-3)}">{esc(label)}</text>']
    for slot, (x, y, availability) in enumerate(obj["keypoints"]):
        if reference and availability != 2:
            continue
        accepted = reference or availability >= .50
        parts.append(f'<circle class="point-{slot} {"accepted" if accepted else "unavailable"}" '
                     f'vector-effect="non-scaling-stroke" cx="{number(x)}" cy="{number(y)}" r="2.7"/>')
    return "".join(parts)


def definitions(bundle, data, selected, outputs):
    parts, images = ['<svg class="definitions" aria-hidden="true"><defs>'], []
    for image in sorted(selected):
        entry = bundle["entries"][image]
        path = member(data, entry["image"])
        raw = path.read_bytes()
        need(sha(raw) == entry["image_sha256"], "Original photo differs: " + image)
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        parts.append(f'<image id="photo-{image}" width="1280" height="720" '
                     f'href="data:{mime};base64,{base64.b64encode(raw).decode()}"/>')
        parts.append(f'<g id="reference-{image}">')
        for index, obj in enumerate(bundle["gold"][image]):
            parts.append(box_svg(obj, f"R{index+1:03d}", True))
        parts.append('</g>')
        for arm in ARMS:
            parts.append(f'<g id="{arm}-{image}">')
            stage = bundle["details"][arm]["images"][image]
            for anchor, obj in zip(stage["final_anchor_ids"], stage["predictions"]):
                parts.append(box_svg(obj, f"A{anchor} · {obj['confidence']:.3f}"))
            parts.append('</g>')
        images.append({"image": image, "original_bytes": len(raw), "sha256": sha(raw), "embeddings": 1})
    parts.append('</defs></svg>')
    return "".join(parts), images


def figure(bundle, record, full=False):
    image, arm = record["image"], record["arm"]
    bounds = [0, 0, 1280, 720] if full else record["crop"]
    title = f"{record['identity']}: original photograph with {LABELS[arm].lower()} layers"
    focus = ""
    if not full and record.get("reference_id"):
        obj = reference_object(bundle, record["reference_id"])
        focus = '<g class="focus reference-layer">' + box_svg(obj, record["reference_id"].split("/")[1], True) + '</g>'
    return (f'<svg class="photo" viewBox="{" ".join(map(str, bounds))}" role="img" aria-label="{esc(title)}">'
            f'<title>{esc(title)}</title><use href="#photo-{image}"/>'
            f'<g class="reference-layer"><use href="#reference-{image}"/></g>'
            f'<g class="baseline-layer"><use href="#baseline-{image}"/></g>'
            f'<g class="helper-layer"><use href="#{arm}-{image}"/></g>{focus}</svg>')


def measurement_table(measurements):
    rows = []
    for arm in ARMS:
        m, d = measurements[arm], measurements[arm]["detection"]
        rows.append([LABELS[arm], d["tp"], d["fn"], d["fp"], d["duplicate_fp"], d["other_fp"],
                     m["empty_image_outputs"], f"{m['pairs']['within5']}/{m['pairs']['eligible']}",
                     f"{m['pairs']['within10']}/{m['pairs']['eligible']}"])
    return table(["Fixed output policy", "Detected", "Missed", "Extras: total", "Duplicate subset", "Other extras",
                  "Empty-scene outputs", "Pairs ≤5 px", "Pairs ≤10 px"], rows,
                 "All 20 reused development photographs; the same 666 visible-front references")


def outcome_sentence(results, arm):
    a, b = results["measurements"][arm]["detection"], results["measurements"]["baseline"]["detection"]
    phrase = ("leaves both primary totals unchanged" if (a["fn"], a["fp"]) == (b["fn"], b["fp"]) else
              "improves at least one primary total without worsening the other" if a["fn"] <= b["fn"] and a["fp"] <= b["fp"] else
              "trades fewer misses for more extras" if a["fn"] < b["fn"] and a["fp"] > b["fp"] else
              "trades fewer extras for more misses" if a["fp"] < b["fp"] and a["fn"] > b["fn"] else
              "does not improve the primary miss/extra comparison")
    return f"{LABELS[arm]} {phrase}: {a['fn']} missed fronts and {a['fp']} total extras, against {b['fn']} and {b['fp']} for the baseline."


def card(bundle, record, cases, outputs, outcomes, score_rows, ordinal):
    image, arm = record["image"], record["arm"]
    lines = []
    if record["kind"] in ("reference", "potential"):
        identity = record["reference_id"]
        obj = reference_object(bundle, identity)
        known = sum(p[2] == 2 for p in obj["keypoints"])
        lines.append(f'<p>{known} known lower corner{ "s" if known != 1 else ""}. The reference describes currently visible material.</p>')
        rows = []
        for name in ARMS:
            case = cases[name][identity]
            prediction = outputs[name].get((image, case["anchor"]))
            rows.append([LABELS[name], "Detected" if case["detected"] else "Missed",
                         "—" if case["anchor"] is None else "A" + str(case["anchor"]),
                         "—" if prediction is None else short(prediction["confidence"])])
        lines.append(table(["Policy", "Reference outcome", "Matched anchor", "Detector score"], rows))
        if record["kind"] == "potential":
            lines.append('<p class="notice">This is a recovery made possible by the unverified lower-floor control. '
                         'The table shows whether the separately fixed helper actually recovered it.</p>')
        anchors = sorted({cases[name][identity]["anchor"] for name in ARMS if cases[name][identity]["anchor"] is not None})
    else:
        anchor = record["anchor"]
        source = arm if record["direction"] == "added" else "baseline"
        prediction = outputs[source][image, anchor]
        lines.append(f'<p>{esc(outcomes[source][image, anchor])}. Original detector score: {short(prediction["confidence"])}.</p>')
        lines.append('<p class="quiet">An unmatched output is an evaluation category. It does not by itself identify the physical surface.</p>')
        anchors = [anchor]
    score_text = []
    for anchor in anchors:
        row = score_rows.get((image, anchor))
        if row is not None:
            score_text.append(f"A{anchor}: {short(row.get('logit'))}" if row["status"] == "scored" else f"A{anchor}: verifier abstained ({row['status']})")
    if score_text:
        lines.append('<p class="quiet">Verifier decision score: ' + esc(" · ".join(score_text)) + '. This is an uncalibrated ranking score.</p>')
    bounds = record["crop"]
    return (f'<article class="case" id="case-{ordinal}"><div class="case-top"><span class="tag">{esc(record["status"])}</span>'
            f'<span class="quiet">{esc(LABELS[arm])}</span></div><h3>{esc(record["identity"])}</h3>'
            + "".join(lines) + '<figure>' + figure(bundle, record)
            + f'<figcaption>Original coordinates: crop x={bounds[0]}, y={bounds[1]}, width={bounds[2]}, height={bounds[3]}. '
              'Every intersecting label or output remains available in the overlay; neighbouring rectangles are not removed.</figcaption></figure>'
            + '<details><summary>See the whole original photograph</summary><figure>' + figure(bundle, record, True)
            + '</figure></details></article>')


STYLE = """
:root{color-scheme:light;--ink:#172d3a;--muted:#506574;--line:#dce5e9;--gold:#f4cc53;--cyan:#29d5f2;--purple:#e978ff}*{box-sizing:border-box}
body{margin:0;background:#f2f5f6;color:var(--ink);font:16px/1.6 system-ui,-apple-system,sans-serif}main{max-width:1130px;margin:auto;padding:26px}
header,section,.case{background:#fff;border:1px solid var(--line);border-radius:14px;padding:25px;margin:0 0 22px}h1,h2,h3{line-height:1.2;margin:0 0 16px}
h1{font-size:clamp(30px,5vw,46px);letter-spacing:-.025em}h2{font-size:27px}h3{font-size:20px;overflow-wrap:anywhere}p{margin:12px 0}a{color:#176284}
.eyebrow{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.1em}.lead{font-size:19px}.quiet,figcaption{font-size:13px;color:var(--muted)}
.notice{padding:12px 15px;background:#fdf5df;border-left:3px solid #c58d14;border-radius:5px}.tag{background:#eaf1f5;color:#244456;border-radius:20px;padding:4px 10px;font-size:12px;font-weight:650}
.case-top{display:flex;flex-wrap:wrap;justify-content:space-between;gap:10px;margin-bottom:13px}nav{display:flex;flex-wrap:wrap;gap:8px 18px;margin-top:18px}
.table-scroll{overflow-x:auto;margin:15px 0}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;border-bottom:1px solid var(--line);padding:10px 11px;vertical-align:top}
th{white-space:nowrap;background:#f7f9fa}caption{text-align:left;color:var(--muted);font-size:13px;margin-bottom:9px}td:first-child{font-weight:600}code{font-size:12px;overflow-wrap:anywhere}
.toolbar{position:sticky;top:8px;z-index:10;display:flex;flex-wrap:wrap;align-items:center;gap:8px;background:#fffef5f5;border:1px solid #c9d5dc;border-radius:10px;padding:13px;box-shadow:0 3px 14px #18343e12;margin-bottom:22px}
.toolbar button{font:inherit;font-size:14px;min-height:42px;border:1px solid #bdcdd5;border-radius:7px;background:#fff;padding:7px 11px;color:var(--ink);cursor:pointer}
.toolbar button[aria-pressed=true]{background:#173c52;border-color:#173c52;color:#fff}.toolbar label{font-size:13px;display:flex;gap:7px;align-items:center;min-height:38px}.toolbar input{width:18px;height:18px}
.legend{display:flex;flex-wrap:wrap;gap:8px 18px;font-size:13px}.swatch{display:inline-block;width:16px;height:4px;vertical-align:middle;margin-right:6px}.gold{background:#bf8e15}.cyan{background:#0795b2}.purple{background:#9a43b3}
.photo{display:block;width:100%;height:auto;background:#20323a;border:1px solid #cbd7dd;border-radius:6px}.definitions{position:absolute;width:0;height:0;overflow:hidden}figure{margin:15px 0}figcaption{margin-top:7px}
.reference-layer,.baseline-layer,.helper-layer{fill:none;stroke-width:1.3}.reference-layer{stroke:var(--gold);color:var(--gold)}.baseline-layer{stroke:var(--cyan);color:var(--cyan)}.helper-layer{stroke:var(--purple);color:var(--purple)}
.overlay-label{fill:currentColor;stroke:#101a20;stroke-width:2.3;paint-order:stroke;font:10px system-ui,sans-serif}
.point-0.accepted{fill:#46f2a8;stroke:#173b32;stroke-width:.6}.point-1.accepted{fill:#75baff;stroke:#152e4a;stroke-width:.6}.unavailable{fill:none;stroke-width:1}
.focus rect{stroke:#fff;stroke-width:2;stroke-dasharray:5 3}.focus circle{display:none}.focus text{fill:white}.reference-layer{opacity:.9}
body[data-view=original] .reference-layer,body[data-view=original] .baseline-layer,body[data-view=original] .helper-layer,
body[data-view=reference] .baseline-layer,body[data-view=reference] .helper-layer,body[data-view=baseline] .helper-layer,
body[data-view=helper] .baseline-layer{display:none}body[data-context=no]:is([data-view=baseline],[data-view=helper]) .reference-layer{display:none}
details{margin:15px 0}summary{cursor:pointer;font-weight:650;padding:7px 0}.case-grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}.case-grid .case{margin:0}.method-grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}
.method-grid>div{border:1px solid var(--line);border-radius:10px;padding:18px}.method-grid h3{font-size:18px}.hashes{font-size:12px;overflow-wrap:anywhere}footer{padding:10px 4px 30px;color:var(--muted);font-size:13px}
@media(max-width:780px){main{padding:12px}header,section,.case{padding:17px}.case-grid,.method-grid{grid-template-columns:1fr}.toolbar{top:4px;padding:9px;gap:6px}.toolbar button{padding:6px 8px;font-size:13px}h2{font-size:23px}.lead{font-size:17px}th,td{padding:8px}}
@media print{body{background:#fff}main{max-width:none;padding:0}.toolbar,nav{display:none}.case-grid{display:block}.case-grid .case{margin-bottom:20px}.case,figure{break-inside:avoid}section{break-before:auto}}
"""


def render(bundle, data):
    cases, outputs, outcomes, score_rows = indexes(bundle)
    records, counts, potential = case_inventory(bundle, cases, outputs)
    defs, images = definitions(bundle, data, {r["image"] for r in records}, outputs)
    result, fit, cal, model = bundle["results"], bundle["summary"], bundle["calibration"], bundle["model"]
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
             '<title>Cassette recognition: appearance helper experiment</title><style>', STYLE,
             '</style></head><body data-view="helper" data-context="yes">', defs, '<main><header>',
             f'<p class="eyebrow">Research result · {esc(bundle["protocol"]["date"])} · Hong Kong</p>',
             '<h1>Can an appearance helper resolve weak cassette detections?</h1>',
             '<p class="lead">' + esc(outcome_sentence(result, "admission")) + '</p>',
             '<p>' + esc(outcome_sentence(result, "rejection")) + '</p>',
             '<p class="quiet">A fixed HOG descriptor and a small linear classifier inspect existing detector proposals. '
             'The detector, its boxes and its corner coordinates remain unchanged. These are research outputs; live inference defaults were not changed.</p>',
             '<nav aria-label="Report sections"><a href="#results">Measured results</a><a href="#method">Fixed policies</a>'
             '<a href="#calibration">Training and calibration</a><a href="#changes">Actual changes</a>'
             '<a href="#potential">Recovery opportunities</a><a href="#limits">Scope and evidence</a></nav></header>',
             '<section id="results"><h2>Measured results on every development photograph</h2>', measurement_table(result["measurements"]),
             '<p class="quiet">Duplicate extras are already included in total extras. Corner-pair denominators include every eligible reference, '
             'including missed or unavailable pairs. The lower-floor control is a separate recall/cost comparison, not the helper policy.</p>']
    group_rows = []
    for known in ("0", "1", "2"):
        group_rows.append([known] + [f"{result['measurements'][arm]['known_corner_groups'][known]['matched']}/"
                                   f"{result['measurements'][arm]['known_corner_groups'][known]['fronts']}" for arm in ARMS])
    parts.append(table(["Known lower corners"] + [LABELS[a] for a in ARMS], group_rows,
                       "Detection coverage by annotation availability; this is not a measured occlusion percentage"))
    parts.append(table(["Policy", "Returned known endpoints", "Available complete pairs", "Invalid outputs"],
                       [[LABELS[a], f"{result['measurements'][a]['detection']['returned_endpoints']}/"
                                    f"{result['measurements'][a]['detection']['visible_endpoints']}",
                         f"{result['measurements'][a]['pairs']['returned_pairs']}/{result['measurements'][a]['pairs']['eligible']}",
                         result["measurements"][a]["invalid_outputs"]] for a in ARMS]))
    parts.append('</section><section id="method"><h2>Two fixed uses of the same helper</h2><div class="method-grid">')
    for arm in ("admission", "rejection"):
        policy = result["policies"][arm]
        behavior = ("Keep every baseline output. A weak, positive-area candidate from the fixed lower-floor pool may be added only if its helper score passes the training-calibrated threshold."
                    if arm == "admission" else
                    "Inspect existing baseline outputs only. Remove a valid proposal only if its helper score falls below the training-calibrated threshold. This arm adds no weak proposals.")
        selected = (f"Selected decision-score threshold: {short(policy['threshold_logit'])}."
                    if policy["threshold_logit"] is not None else
                    "Calibration selected abstention: admit none." if arm == "admission" else
                    "Calibration selected abstention: keep all baseline outputs.")
        parts.append(f'<div><h3>{esc(LABELS[arm])}</h3><p>{esc(behavior)}</p><p><strong>{esc(selected)}</strong></p></div>')
    parts.append('</div><p>Helper thresholds were selected using the 30 calibration photographs before helper scores were computed on development images. '
                 'Original detector scores still determine suppression order. Neither policy invents a box, expands visible material or fills an unknown corner.</p>'
                 '<p class="quiet">The helper sees a clipped proposal crop, converts it to grayscale, resizes it to 128 × 32 and extracts 1,620 HOG values. '
                 'Standardization and an L2-regularized logistic classifier were fitted once. Its linear decision score is not an established probability of a correct cassette.</p></section>')
    parts.append('<section id="calibration"><h2>What the helper learned from</h2>')
    parts.append(table(["Quantity", "Recorded value"], [
        ["Whole photographs used to fit the verifier", fit["fit_images"]],
        ["Separate photographs used to set its thresholds", fit["calibration_images"]],
        ["Selected positive proposals", fit["fit_class_counts"].get("1", 0)],
        ["Selected annotation-empty proposals", fit["fit_class_counts"].get("0", 0)],
        ["Optimization iterations", fit["fit_iterations"]],
        ["Fit and calibration elapsed time", f"{fit['fit_and_calibration_seconds']:.2f} s"],
        ["Detector parameter updates", fit["detector_updates"]],
        ["Verifier fitting calls", fit["verifier_fit_calls"]],
        ["Development data used during fitting/calibration", "No" if fit["development_features_or_labels_read"] is False else "Yes"]]))
    parts.append(table(["Known corners in a selected positive", "Selected examples"],
                       [[k, fit["positive_known_corner_counts"].get(k, 0)] for k in ("0", "1", "2")]))
    calibration_rows = []
    for arm in ("admission", "rejection"):
        policy = cal["policies"][arm]
        before, after = policy["baseline_measurement"]["detection"], policy["selected_measurement"]["detection"]
        calibration_rows.append([LABELS[arm], policy["candidate_thresholds"], short(policy["threshold_logit"]),
                                 f"{before['fn']} → {after['fn']}", f"{before['fp']} → {after['fp']}",
                                 len(policy["changes"]["gained"]), len(policy["changes"]["lost"])])
    parts.append(table(["Policy", "Threshold candidates", "Chosen decision score", "Calibration misses", "Calibration extras",
                        "Recovered", "Lost"], calibration_rows, f"Calibration only: {len(cal['images'])} photographs and {cal['fronts']} annotated fronts"))
    parts.append('<p class="notice">Calibration photographs were held out from verifier fitting, but the detector had already trained on them. '
                 'A no-error condition in this calibration set is an empirical selection rule, not a guarantee for later images.</p>'
                 '<details><summary>Training-example selection details</summary>')
    parts.append(table(["Selection status", "Proposals"], sorted(fit["example_status_counts"].items())))
    parts.append('<p class="quiet">Positives require an adequate box for one reference, with one representative per reference. Negatives have zero rectangle intersection '
                 'with every annotated front. Ambiguous overlaps, duplicate representatives and invalid crops are ignored. Annotation-empty rectangles are not independently certified physical background.</p>'
                 '</details></section>')
    parts.append('<div class="toolbar" role="group" aria-label="Photograph overlay controls"><strong>View</strong>'
                 '<button type="button" data-view="original" aria-pressed="false">Original</button>'
                 '<button type="button" data-view="reference" aria-pressed="false">Reference labels</button>'
                 '<button type="button" data-view="baseline" aria-pressed="false">Baseline</button>'
                 '<button type="button" data-view="helper" aria-pressed="true">Helper</button>'
                 '<label><input id="show-reference" type="checkbox" checked>Reference context with model</label></div>')
    parts.append('<section id="changes"><h2>Every actual reference and output change</h2><div class="legend">'
                 '<span><i class="swatch gold"></i>Reviewed visible-front reference</span><span><i class="swatch cyan"></i>Baseline detector</span>'
                 '<span><i class="swatch purple"></i>Helper output for the card’s policy</span></div>'
                 '<p class="quiet">Reference IDs begin with R; prediction anchor IDs begin with A. Text beside prediction boxes is the original detector score. '
                 'Filled green/blue points are accepted left/right lower corners; hollow prediction points are below the fixed corner-score requirement. '
                 'Unknown reference corners are not drawn. A white dashed outline highlights the card’s reference.</p>')
    parts.append(table(["Policy", "Changed reference records", "Added output records", "Removed output records"],
                       [[LABELS[a], counts[a]["changed_references"], counts[a]["added_outputs"], counts[a]["removed_outputs"]]
                        for a in ("admission", "rejection")]))
    parts.append('<p class="quiet">A region can appear in both a reference-change card and an output-change card. These are separate records, not independent physical events. '
                 'Original image bytes are embedded once per photograph. Only the SVG viewport and overlay visibility change.</p></section><div class="case-grid">')
    changed = [r for r in records if r["section"] == "changes"]
    if not changed:
        parts.append('<article class="case"><h3>No changed reference or output records</h3><p>Both fixed helper arms returned the baseline records unchanged.</p></article>')
    for ordinal, record in enumerate(changed, 1):
        parts.append(card(bundle, record, cases, outputs, outcomes, score_rows, ordinal))
    parts.append('</div><section id="potential"><h2>What the lower floor could recover</h2>'
                 f'<p>The lower-floor control recovers {len(potential)} baseline misses. These cards retain every one of those opportunities, '
                 'including any rejected by the helper. They are not automatically counted as helper recoveries.</p>'
                 '<p class="quiet">The overlay selector’s Helper view shows the admission policy on these cards. The four-row table separately records the lower-floor result.</p>'
                 '</section><div class="case-grid">')
    for ordinal, record in enumerate((r for r in records if r["section"] == "potential"), len(changed)+1):
        parts.append(card(bundle, record, cases, outputs, outcomes, score_rows, ordinal))
    parts.append('</div><section id="limits"><h2>What this result establishes</h2>'
                 '<p>The first fixed development comparison is retained, including adverse outcomes and abstentions. This report does not select a new feature recipe or '
                 'retune thresholds from the displayed cases. The same detector proposals and reference labels are used for every output arm.</p>'
                 '<p>These development photographs have been repeatedly inspected, and they share a known source video with part of TRAIN. '
                 'This experiment measures behavior on this collection. It does not establish performance on an independent recording or the probability that an arbitrary output is correct.</p>')
    work = result["work"]
    parts.append(table(["Recorded evaluation work", "Count"], [
        ["Development images scored by the verifier", work["development_images_scored"]],
        ["Valid proposals scored", work["valid_proposals_scored"]],
        ["Invalid-ROI abstentions", work["invalid_roi_abstentions"]],
        ["New detector forwards for development scoring", work["development_detector_forwards"]],
        ["Verifier fitting calls during development evaluation", work["verifier_fit_calls"]]]))
    timing = [r["seconds_image_load_hash_crop_hog_and_score"] for r in result["timings"]]
    if timing:
        parts.append(f'<p class="quiet">Recorded CPU image loading, hash checking, crop extraction and verifier scoring: {sum(timing):.3f} s in total, '
                     f'{sum(timing)/len(timing):.3f} s per development photograph on average. This includes file work and is not a deployed-camera frame rate.</p>')
    parts.append('<details><summary>Exact evidence identities</summary><p class="quiet">These hashes bind the report to the completed artifacts and original photographs.</p>')
    parts.append(table(["Evidence file", "SHA-256"], [[name, value] for name, value in sorted(bundle["hashes"].items())]))
    parts.append('</details></section><footer>Offline report. No external image, font, script or model is needed. '
                 'Original pixels are displayed without enhancement; browser scaling is only for viewing.</footer></main>')
    audit = {"schema": "r133-offline-report-audit-v1", "generator_sha256": sha(Path(__file__).read_bytes()),
             "evidence_sha256": bundle["hashes"], "data_manifest_sha256": bundle["data_manifest_sha256"],
             "embedded_photographs": images, "case_counts": counts, "lower_floor_potential_reference_ids": potential,
             "cases": records, "model_forwards": 0, "verifier_fits": 0, "recognition_rescoring": False}
    parts.append('<script type="application/json" id="report-audit">' + json.dumps(audit, sort_keys=True, allow_nan=False).replace('<', '\\u003c') + '</script>')
    parts.append("""<script>
document.querySelectorAll('button[data-view]').forEach(button=>button.addEventListener('click',()=>{
  document.body.dataset.view=button.dataset.view;
  document.querySelectorAll('button[data-view]').forEach(other=>other.setAttribute('aria-pressed',String(other===button)));
}));
document.getElementById('show-reference').addEventListener('change',event=>{
  document.body.dataset.context=event.target.checked?'yes':'no';
});
</script></body></html>""")
    return "".join(parts), audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True, help="Completed public evidence directory containing fit/ and dev/")
    parser.add_argument("--data", type=Path, required=True, help="Original staged images, labels and input-manifest.json")
    parser.add_argument("--output", type=Path, required=True, help="New absolute HTML output path")
    args = parser.parse_args()
    need(args.output.is_absolute() and args.output.suffix.lower() == ".html", "Output must be an absolute .html path")
    need(not args.output.exists(), "Existing report preserved; choose a new output filename")
    bundle = load(args.evidence, args.data)
    document, audit = render(bundle, args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw = document.encode()
    with args.output.open("xb") as stream:
        stream.write(raw)
    print(json.dumps({"output": str(args.output), "bytes": len(raw), "sha256": sha(raw),
                      "embedded_original_photographs": len(audit["embedded_photographs"]),
                      "case_cards": len(audit["cases"]), "case_counts": audit["case_counts"],
                      "lower_floor_potential_references": audit["lower_floor_potential_reference_ids"]}, indent=2))


if __name__ == "__main__":
    main()
