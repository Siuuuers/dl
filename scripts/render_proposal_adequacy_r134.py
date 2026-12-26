#!/usr/bin/env python3
"""Render completed R134 evidence without fitting, inference or rescoring."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import render_proposal_verifier_r133 as display
from evaluate_pose import parse_pose_labels

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "docs/thesis/evidence/proposal-verifier-r133"
PROTOCOL_SHA = "65996a361565273c8776b06806d5bce7039b060463d93ea32bdea0fe4c7532e7"
DISPLAY_SHA = "674ce71016e4e9bbc3e7e0377b5baaa1a369649f371be06557c9b9599d056538"
ARMS = ("baseline", "lower", "r133_admission", "r133_rejection", "admission", "rejection")
NEW = ("admission", "rejection")
REFERENCE = "r133_rejection"
VIEWS = ("original", "reference", REFERENCE, *NEW)
LABELS = {"original": "Original", "reference": "Reference", "baseline": "R127 baseline",
          "lower": "Lower-floor control", "r133_admission": "R133 admission",
          "r133_rejection": "R133 rejection", "admission": "R134 admission", "rejection": "R134 rejection"}
need, read, sha, member = display.need, display.read, display.sha, display.member
esc, table, short, crop, box_svg = display.esc, display.table, display.short, display.crop, display.box_svg


def load(evidence, data):
    need(sha(Path(display.__file__).read_bytes()) == DISPLAY_SHA, "Parent display helpers changed")
    protocol = read(evidence / "protocol.json", PROTOCOL_SHA)
    need(protocol["schema"] == "proposal-adequacy-r134-protocol-v1", "Wrong experiment protocol")
    fit, dev = evidence / "fit", evidence / "dev"
    seal = read(fit / "sealed-fit.json")
    need(seal["schema"] == "r134-sealed-fit-v1" and seal["protocol_sha256"] == PROTOCOL_SHA
         and seal["parent_sha256"] == protocol["parent"],
         "Wrong sealed fit")
    for name, expected in seal["files"].items():
        read(member(fit, name), expected)
    for name, expected in seal["source_sha256"].items():
        need(sha(member(ROOT, name).read_bytes()) == expected, "Sealed source differs: " + name)
    results = read(dev / "results.json")
    need(results["schema"] == "r134-development-results-v1" and results["protocol_sha256"] == PROTOCOL_SHA,
         "Wrong completed result")
    need(results["sealed_fit_sha256"] == sha((fit / "sealed-fit.json").read_bytes())
         and results["model_sha256"] == sha((fit / "model.json").read_bytes())
         and results["source_sha256"] == seal["source_sha256"]
         and results["parent_sha256"] == protocol["parent"], "Result/fit/source binding differs")
    details = read(dev / "details.json.gz", results["outputs_sha256"]["details.json.gz"])
    scores = read(dev / "scores.json", results["outputs_sha256"]["scores.json"])
    need(scores["model_sha256"] == results["model_sha256"], "Score/model binding differs")
    start = read(dev / "evaluation-start.json")
    need(start["protocol_sha256"] == PROTOCOL_SHA and start["sealed_fit_sha256"] == results["sealed_fit_sha256"],
         "Evaluation-start binding differs")
    need(datetime.fromisoformat(seal["sealed_at_utc"]) < datetime.fromisoformat(start["started_at_utc"]),
         "Fit seal must precede development scoring")
    parent = protocol["parent"]
    old = read(PARENT / "dev/details.json.gz", parent["dev_details_sha256"])
    read(PARENT / "dev/results.json", parent["dev_results_sha256"])
    read(PARENT / "fit/sealed-fit.json", parent["fit_seal_sha256"])
    for name, old_name in (("baseline", "baseline"), ("lower", "lower"),
                           ("r133_admission", "admission"), ("r133_rejection", "rejection")):
        need(details[name] == old[old_name], "Frozen parent control differs: " + name)
    manifest = read(data / "input-manifest.json", parent["input_manifest_sha256"])
    need(seal["input_sha256"]["data_manifest"] == parent["input_manifest_sha256"]
         and manifest["r116_manifest_sha256"] == protocol["inputs"]["R116_manifest_sha256"],
         "Original/reference release differs")
    entries = {r["id"]: r for r in manifest["records"] if r["split"] == "val"}
    gold = {}
    for image, entry in sorted(entries.items()):
        need(sha(member(data, entry["image"]).read_bytes()) == entry["image_sha256"], "Original differs: " + image)
        raw = member(data, entry["label"]).read_bytes()
        need(sha(raw) == entry["label_sha256"], "Reference label differs: " + image)
        gold[image] = parse_pose_labels(raw.decode(), 1280, 720, image)
    need(len(entries) == protocol["inputs"]["dev_images"]
         and sum(map(len, gold.values())) == protocol["inputs"]["dev_fronts"], "Reference census differs")
    need(set(details) == set(ARMS) == set(results["measurements"]), "Missing output arm")
    for arm in ARMS:
        need(details[arm]["measurement"] == results["measurements"][arm]
             and set(details[arm]["images"]) == set(entries), "Arm summary/membership differs: " + arm)
        need(len(details[arm]["evaluation"]["cases"]) == protocol["inputs"]["dev_fronts"],
             "Incomplete case ledger: " + arm)
    model, summary, calibration = (read(fit / name) for name in
                                   ("model.json", "fit-summary.json", "calibration.json.gz"))
    need(model["protocol_sha256"] == PROTOCOL_SHA and model["converged"], "Expected completed R134 model")
    need(summary["schema"] == "r134-fit-summary-v1" and calibration["schema"] == "r134-training-calibration-v1"
         and summary["protocol_sha256"] == calibration["protocol_sha256"] == PROTOCOL_SHA,
         "Fit/calibration identities differ")
    for arm in NEW:
        need(results["policies"][arm]["threshold_logit"] == calibration["policies"][arm]["threshold_logit"],
             "Displayed threshold differs")
    names = ("protocol.json", "fit/sealed-fit.json", "fit/model.json", "fit/fit-summary.json",
             "fit/calibration.json.gz", "dev/evaluation-start.json", "dev/results.json",
             "dev/details.json.gz", "dev/scores.json")
    hashes = {name: sha(member(evidence, name).read_bytes()) for name in names}
    return {"protocol": protocol, "results": results, "details": details, "scores": scores,
            "summary": summary, "calibration": calibration, "gold": gold, "entries": entries,
            "hashes": hashes, "data_manifest_sha256": parent["input_manifest_sha256"]}


def indexes(bundle):
    cases, outputs, outcomes = {}, {}, {}
    for arm in ARMS:
        detail = bundle["details"][arm]
        cases[arm] = {r["reference_id"]: r for r in detail["evaluation"]["cases"]}
        need(len(cases[arm]) == bundle["protocol"]["inputs"]["dev_fronts"], "Duplicate reference identity")
        outputs[arm] = {}
        for image, stage in detail["images"].items():
            need(len(stage["final_anchor_ids"]) == len(stage["predictions"]), "Output/anchor count differs")
            need(len(set(stage["final_anchor_ids"])) == len(stage["final_anchor_ids"]), "Repeated native anchor")
            outputs[arm].update({(image, a): p for a, p in zip(stage["final_anchor_ids"], stage["predictions"])})
        outcomes[arm] = {(r["image"], r["anchor"]): "Matches " + r["reference_id"]
                         for r in cases[arm].values() if r["detected"]}
        outcomes[arm].update({(r["image"], r["anchor"]): r["category"].capitalize() + " extra"
                             for r in detail["evaluation"]["unmatched"]})
    need(all(set(cases[a]) == set(cases[REFERENCE]) for a in ARMS), "Reference identity mismatch")
    return cases, outputs, outcomes


def inventory(bundle, cases, outputs):
    records, counts = [], {}
    def state(case, arm):
        return ({k: v for k, v in case.items() if k != "prediction_index"},
                outputs[arm].get((case["image"], case["anchor"])))
    for arm in NEW:
        old, new = cases[REFERENCE], cases[arm]
        changed = sorted(k for k in old if state(old[k], REFERENCE) != state(new[k], arm))
        for identity in changed:
            before, after = old[identity], new[identity]
            image = before["image"]
            status = ("Recovered front" if not before["detected"] and after["detected"] else
                      "Newly missed front" if before["detected"] and not after["detected"] else
                      "Changed match or corner outcome")
            objects = [display.reference_object(bundle, identity),
                       outputs[REFERENCE].get((image, before["anchor"])), outputs[arm].get((image, after["anchor"]))]
            records.append({"kind": "reference", "arm": arm, "image": image, "identity": identity,
                            "status": status, "crop": crop(objects)})
        old_keys, new_keys = set(outputs[REFERENCE]), set(outputs[arm])
        groups = {"Added output": sorted(new_keys-old_keys), "Removed output": sorted(old_keys-new_keys),
                  "Changed output": sorted(k for k in old_keys & new_keys if outputs[REFERENCE][k] != outputs[arm][k])}
        for status, keys in groups.items():
            for image, anchor in keys:
                objects = [outputs[REFERENCE].get((image, anchor)), outputs[arm].get((image, anchor))]
                records.append({"kind": "output", "arm": arm, "image": image, "identity": f"{image}/A{anchor}",
                                "anchor": anchor, "status": status, "crop": crop(objects)})
        counts[arm] = {"changed_references": len(changed), **{k: len(v) for k, v in groups.items()}}
    potential = sorted(k for k in cases[REFERENCE] if not cases[REFERENCE][k]["detected"] and cases["lower"][k]["detected"])
    for identity in potential:
        case = cases["lower"][identity]
        records.append({"kind": "potential", "arm": "admission", "image": case["image"], "identity": identity,
                        "status": "Lower-floor opportunity, not automatically a helper recovery",
                        "crop": crop([display.reference_object(bundle, identity),
                                      outputs["lower"][(case["image"], case["anchor"])]])})
    return records, counts, potential


def definitions(bundle, data, selected):
    parts, originals = ['<svg class="definitions" aria-hidden="true"><defs>'], []
    for image in sorted(selected):
        entry = bundle["entries"][image]
        path = member(data, entry["image"])
        raw = path.read_bytes()
        need(sha(raw) == entry["image_sha256"], "Original changed before embedding")
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        parts.append(f'<image id="photo-{image}" width="1280" height="720" href="data:{mime};base64,{base64.b64encode(raw).decode()}"/>')
        parts.append(f'<g id="reference-{image}">')
        parts.extend(box_svg(obj, f"R{i+1:03d}", True) for i, obj in enumerate(bundle["gold"][image]))
        parts.append("</g>")
        for arm in (REFERENCE, *NEW):
            stage = bundle["details"][arm]["images"][image]
            parts.append(f'<g id="{arm}-{image}">')
            parts.extend(box_svg(p, f"A{a} · {p['confidence']:.3f}")
                         for a, p in zip(stage["final_anchor_ids"], stage["predictions"]))
            parts.append("</g>")
        originals.append({"image": image, "bytes": len(raw), "sha256": sha(raw), "embeddings": 1})
    return "".join(parts)+"</defs></svg>", originals


def figure(record, full=False):
    image = record["image"]
    bounds = [0, 0, 1280, 720] if full else record["crop"]
    layers = "".join(f'<g class="layer layer-{arm}"><use href="#{arm}-{image}"/></g>'
                     for arm in ("reference", REFERENCE, *NEW))
    return (f'<svg class="photo" viewBox="{" ".join(map(str, bounds))}" role="img" aria-label="{esc(record["identity"])}">'
            f'<title>{esc(record["identity"])}</title><use href="#photo-{image}"/>{layers}</svg>')


def card(bundle, record, cases, outputs, outcomes, ordinal):
    image = record["image"]
    if record["kind"] in ("reference", "potential"):
        rows = []
        for arm in ARMS:
            c = cases[arm][record["identity"]]
            rows.append([LABELS[arm], "Detected" if c["detected"] else "Missed",
                         "—" if c["anchor"] is None else f"A{c['anchor']}",
                         short(c.get("maximum_corner_error_px"))])
        details = table(["Policy", "Reference outcome", "Anchor", "Maximum known-corner error / px"], rows)
    else:
        key = (image, record["anchor"])
        details = table(["Policy", "Output outcome", "Native score"],
                        [[LABELS[a], outcomes[a].get(key, "Not returned"),
                          short(outputs[a][key]["confidence"]) if key in outputs[a] else "—"] for a in ARMS])
    note = ("This card is a possible recovery in the unverified lower-floor control. Read each policy's outcome above; it is not a claimed R134 recovery."
            if record["kind"] == "potential" else
            "Changes are relative to the frozen R133 rejection policy. An extra is an evaluation category, not a physical-surface label.")
    return (f'<article class="case" id="case-{ordinal}"><span class="tag">{esc(record["status"])}</span>'
            f'<h3>{esc(record["identity"])}</h3><p>{esc(LABELS[record["arm"]])}</p>{details}<p class="quiet">{note}</p>'
            f'<figure>{figure(record)}<figcaption>Original-pixel crop {record["crop"]}. All neighboring overlays remain available.</figcaption></figure>'
            f'<details><summary>Whole original photograph</summary>{figure(record, True)}</details></article>')


STYLE = display.STYLE + """
.layer{display:none;fill:none;stroke-width:1.3}.layer-reference{stroke:#f4cc53;color:#f4cc53}
.layer-r133_rejection{stroke:#29d5f2;color:#29d5f2}.layer-admission{stroke:#6ef1c2;color:#6ef1c2}.layer-rejection{stroke:#e978ff;color:#e978ff}
body[data-view=reference] .layer-reference,body[data-view=r133_rejection] .layer-r133_rejection,
body[data-view=admission] .layer-admission,body[data-view=rejection] .layer-rejection{display:inline}
body[data-context=yes]:is([data-view=r133_rejection],[data-view=admission],[data-view=rejection]) .layer-reference{display:inline}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}.hashes td{overflow-wrap:anywhere}
"""
INTERACTION = """
document.querySelectorAll('button[data-view]').forEach(button=>button.addEventListener('click',()=>{
 document.body.dataset.view=button.dataset.view;
 document.querySelectorAll('button[data-view]').forEach(other=>other.setAttribute('aria-pressed',String(other===button)));
}));
document.getElementById('show-reference').addEventListener('change',event=>{
 document.body.dataset.context=event.target.checked?'yes':'no';
});
"""


def render(bundle, data):
    cases, outputs, outcomes = indexes(bundle)
    records, counts, potential = inventory(bundle, cases, outputs)
    defs, originals = definitions(bundle, data, {r["image"] for r in records})
    result, fit, calibration = bundle["results"], bundle["summary"], bundle["calibration"]
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
             '<title>Cassette proposal adequacy · R134</title><style>', STYLE,
             '</style></head><body data-view="r133_rejection" data-context="yes">', defs,
             '<main><header><p class="eyebrow">R134 · Fixed supervision ablation · Hong Kong</p><h1>Can better proposal supervision help?</h1>',
             '<p>The same small appearance verifier now learns from overlapping inadequate TRAIN boxes. All six recorded output arms remain below.</p>',
             '<p class="notice">The reference for further improvement is R133 rejection. This is reused development evidence; no live default changed.</p></header>',
             '<section><h2>Every measured output arm</h2>']
    rows = []
    for arm in ARMS:
        m = result["measurements"][arm]
        d, p = m["detection"], m["pairs"]
        rows.append([LABELS[arm], d["tp"], d["fn"], d["fp"], d["duplicate_fp"], d["other_fp"],
                     m["empty_image_outputs"], f"{p['within5']}/{p['eligible']}", f"{p['within10']}/{p['eligible']}"])
    parts.append(table(["Policy", "Detected", "Misses", "Total extras", "Duplicates", "Other extras", "Empty-scene outputs", "Pairs ≤5px", "Pairs ≤10px"],
                       rows, "All 20 development photographs / 666 visible-front references. Duplicate extras are included in total extras."))
    parts.append(table(["Known reference corners"] + [LABELS[a] for a in ARMS],
                       [[k] + [f"{result['measurements'][a]['known_corner_groups'][k]['matched']}/"
                                f"{result['measurements'][a]['known_corner_groups'][k]['fronts']}" for a in ARMS]
                        for k in ("0", "1", "2")], "Detection coverage by corner availability, not an occlusion percentage"))
    parts.append(table(["Policy", "Available known endpoints", "Available complete pairs", "Invalid outputs"],
                       [[LABELS[a], f"{result['measurements'][a]['detection']['returned_endpoints']}/"
                                    f"{result['measurements'][a]['detection']['visible_endpoints']}",
                         f"{result['measurements'][a]['pairs']['returned_pairs']}/{result['measurements'][a]['pairs']['eligible']}",
                         result["measurements"][a]["invalid_outputs"]] for a in ARMS]))
    parts.append('<details><summary>Recorded preservation conditions and changes versus R133 rejection</summary><pre>'
                 + esc(json.dumps(result["comparisons_to_r133_rejection"], indent=2, sort_keys=True)) + '</pre></details></section>')
    parts.append('<section><h2>Fixed training and calibration</h2>'
                 + table(["Quantity", "Value"], [[k.replace("_", " "), fit[k]] for k in
                   ("fit_images", "calibration_images", "fit_class_counts", "fit_iterations", "verifier_fit_calls")])
                 + '<p>Positives retain genuine visible fragments, including unknown corners. Added negatives mean inadequate boxes under the existing visible-front criterion; cassette pixels may still be present. Adequate duplicate representatives remain ignored.</p>')
    policy_rows = []
    for arm in NEW:
        p = calibration["policies"][arm]
        before, after = p["baseline_measurement"]["detection"], p["selected_measurement"]["detection"]
        policy_rows.append([LABELS[arm], p["status"], short(p["threshold_logit"]), p["candidate_thresholds"],
                            f"{before['fn']} → {after['fn']}", f"{before['fp']} → {after['fp']}"])
    parts.append(table(["Policy", "Calibration decision", "Fixed margin cutoff", "Candidates", "Calibration misses", "Calibration extras"], policy_rows)
                 + '<p class="quiet">A null cutoff means the recorded abstention policy. Admission and rejection are separate alternatives; they are not combined with R133. Margins are not calibrated correctness probabilities.</p></section>')
    parts.append('<div class="toolbar" role="group" aria-label="Photograph overlay controls"><strong>View</strong>')
    parts.extend(f'<button type="button" data-view="{v}" aria-pressed="{str(v == REFERENCE).lower()}">{LABELS[v]}</button>' for v in VIEWS)
    parts.append('<label><input id="show-reference" type="checkbox" checked>Reference context</label></div><section><h2>All actual changes versus R133 rejection</h2>'
                 + table(["New policy", "Changed references", "Added outputs", "Removed outputs", "Changed output geometry/record"],
                         [[LABELS[a], counts[a]["changed_references"], counts[a]["Added output"], counts[a]["Removed output"], counts[a]["Changed output"]] for a in NEW])
                 + '<p class="quiet">R denotes a reference row; A is a native prediction anchor. Gold is reference, cyan R133, mint new admission, purple new rejection. Filled green/blue points are available left/right corners. Unknown reference corners are not drawn. Local output-list index shifts alone are not semantic changes. One physical event can produce both reference and output cards.</p></section><div class="case-grid">')
    changed = [r for r in records if r["kind"] != "potential"]
    if not changed:
        parts.append('<article class="case"><h3>No semantic output or reference changes</h3><p>Both new policies reproduce the R133 rejection records.</p></article>')
    parts.extend(card(bundle, r, cases, outputs, outcomes, i) for i, r in enumerate(changed, 1))
    parts.append('</div><section><h2>Lower-floor recovery opportunities</h2>'
                 f'<p>{len(potential)} R133-missed references are detected by the lower-floor control. Every opportunity is retained here, independently of whether either new policy recovers it.</p></section><div class="case-grid">')
    parts.extend(card(bundle, r, cases, outputs, outcomes, i) for i, r in
                 enumerate((r for r in records if r["kind"] == "potential"), len(changed)+1))
    parts.append('</div><section><h2>Scope and exact evidence</h2><p>The detector trained on the helper-calibration photographs. TRAIN and DEV share a known recording, and DEV has been repeatedly inspected. This continuation does not establish independent-recording generalization or a future no-loss guarantee.</p>'
                 '<p>Original photograph bytes are embedded once per image. Only SVG viewports and overlays change. Rendering this report performs no model inference, fitting, feature extraction or recognition rescoring.</p>'
                 '<details class="hashes"><summary>Authenticated evidence identities</summary>'
                 + table(["File", "SHA-256"], sorted(bundle["hashes"].items())) + '</details></section></main>')
    audit = {"schema": "r134-offline-report-audit-v1", "generator_sha256": sha(Path(__file__).read_bytes()),
             "display_helper_sha256": DISPLAY_SHA, "protocol_sha256": PROTOCOL_SHA, "evidence_sha256": bundle["hashes"],
             "data_manifest_sha256": bundle["data_manifest_sha256"], "comparison_reference": REFERENCE,
             "embedded_photographs": originals, "case_counts": counts, "cases": records,
             "lower_floor_potential_reference_ids": potential, "model_forwards": 0, "verifier_fits": 0, "recognition_rescoring": False}
    parts.append('<script type="application/json" id="report-audit">' + json.dumps(audit, sort_keys=True, allow_nan=False).replace("<", "\\u003c")
                 + '</script><script>' + INTERACTION + '</script></body></html>')
    return "".join(parts), audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    need(args.output.is_absolute() and args.output.suffix.lower() == ".html", "Use an absolute .html output path")
    need(not args.output.exists(), "Existing report preserved; choose a new output filename")
    document, audit = render(load(args.evidence, args.data), args.data)
    raw = document.encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(raw)
    print(json.dumps({"output": str(args.output), "bytes": len(raw), "sha256": sha(raw),
                      "embedded_photographs": len(audit["embedded_photographs"]), "case_cards": len(audit["cases"]),
                      "case_counts": audit["case_counts"], "comparison_reference": REFERENCE}, indent=2))


if __name__ == "__main__":
    main()
