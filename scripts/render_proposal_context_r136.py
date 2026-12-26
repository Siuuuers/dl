#!/usr/bin/env python3
"""Render completed R136 evidence; no model fitting, scoring or image enhancement."""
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
PARENTS = {"r134": ROOT / "docs/thesis/evidence/proposal-adequacy-r134",
           "r135": ROOT / "docs/thesis/evidence/proposal-rbf-r135"}
PROTOCOL_SHA = "448daad4a1e13209f88809190736132c2ad8b3aa0e47efd9408bddb99b4f5f03"
DISPLAY_SHA = "674ce71016e4e9bbc3e7e0377b5baaa1a369649f371be06557c9b9599d056538"
ARMS = ("baseline", "lower", "r133_admission", "r133_rejection", "r134_admission", "r134_rejection",
        "r135_admission", "r135_rejection", "r135_combined", "admission", "rejection", "combined")
PRIMARY = ("admission", "rejection")
NEW = (*PRIMARY, "combined")
REFERENCE = "r133_rejection"
VIEWS = ("original", "reference", REFERENCE, *NEW)
LABELS = {"original": "Original", "reference": "Reference", "baseline": "R127 baseline",
          "lower": "Lower-floor control", "r133_admission": "R133 admission", "r133_rejection": "R133 rejection",
          "r134_admission": "R134 admission", "r134_rejection": "R134 rejection",
          "r135_admission": "R135 admission", "r135_rejection": "R135 rejection", "r135_combined": "R135 combined",
          "admission": "R136 admission", "rejection": "R136 rejection", "combined": "R136 combined (secondary)"}
need, read, sha, member = display.need, display.read, display.sha, display.member
esc, table, short, crop, box_svg = display.esc, display.table, display.short, display.crop, display.box_svg


def load(evidence, data):
    need(sha(Path(display.__file__).read_bytes()) == DISPLAY_SHA, "Parent display helpers changed")
    protocol = read(evidence / "protocol.json", PROTOCOL_SHA)
    need(protocol["schema"] == "proposal-context-r136-protocol-v1", "Wrong experiment protocol")
    fit, dev = evidence / "fit", evidence / "dev"
    seal = read(fit / "sealed-fit.json")
    need(seal["schema"] == "r136-sealed-fit-v1" and seal["protocol_sha256"] == PROTOCOL_SHA
         and seal["DEV_verifier_evaluation_started"] is False, "Wrong sealed fit")
    need(set(seal["files"]) == {"run-start.json", "split.json", "fit-input-summary.json", "model.json",
                                "calibration.json.gz", "fit-summary.json"}, "Wrong sealed fit inventory")
    for name, expected in seal["files"].items():
        need(sha(member(fit, name).read_bytes()) == expected, "Sealed fit member differs: " + name)
    for name, expected in seal["source_sha256"].items():
        need(sha(member(ROOT, name).read_bytes()) == expected, "Sealed source differs: " + name)
    parents = {}
    for version, folder in PARENTS.items():
        bound = protocol["parent_" + version]
        need(seal["parent_" + version + "_sha256"] == bound, "Parent seal binding differs")
        parents[version] = {}
        for name, expected in bound.items():
            path = member(folder, name)
            need(sha(path.read_bytes()) == expected, "Frozen parent differs: " + version + "/" + name)
            if path.suffix != ".npz":
                parents[version][name] = read(path)
    old_protocol = parents["r134"]["protocol.json"]
    results = read(dev / "results.json")
    need(results["schema"] == "r136-development-results-v1" and results["protocol_sha256"] == PROTOCOL_SHA,
         "Wrong completed result")
    need(results["sealed_fit_sha256"] == sha((fit / "sealed-fit.json").read_bytes())
         and results["model_sha256"] == sha((fit / "model.json").read_bytes())
         and results["source_sha256"] == seal["source_sha256"], "Result/fit/source binding differs")
    need(all(results["parent_" + v + "_sha256"] == protocol["parent_" + v] for v in PARENTS),
         "Result/parent binding differs")
    details = read(dev / "details.json.gz", results["outputs_sha256"]["details.json.gz"])
    scores = read(dev / "scores.json", results["outputs_sha256"]["scores.json"])
    need(scores["schema"] == "r136-proposal-scores-v1" and scores["model_sha256"] == results["model_sha256"]
         and scores["score_kind"] == "linear_decision_logit", "Score/model binding differs")
    start = read(dev / "evaluation-start.json")
    need(start["protocol_sha256"] == PROTOCOL_SHA and start["sealed_fit_sha256"] == results["sealed_fit_sha256"],
         "Evaluation-start binding differs")
    need(datetime.fromisoformat(seal["sealed_at_utc"]) < datetime.fromisoformat(start["started_at_utc"]),
         "Fit seal must precede development scoring")
    old = parents["r135"]["dev/details.json.gz"]
    for name in ARMS[:-3]:
        old_name = name.removeprefix("r135_") if name.startswith("r135_") else name
        need(details[name] == old[old_name], "Frozen parent control differs: " + name)
    need(details["r134_rejection"] == details[REFERENCE], "R134/R133 rejection identity differs")
    manifest_sha = old_protocol["parent"]["input_manifest_sha256"]
    manifest = read(data / "input-manifest.json", manifest_sha)
    need(seal["input_sha256"]["data_manifest"] == manifest_sha
         and manifest["r116_manifest_sha256"] == old_protocol["inputs"]["R116_manifest_sha256"],
         "Original/reference release differs")
    entries = {r["id"]: r for r in manifest["records"] if r["split"] == "val"}
    gold = {}
    for image, entry in sorted(entries.items()):
        need(sha(member(data, entry["image"]).read_bytes()) == entry["image_sha256"], "Original differs: " + image)
        raw = member(data, entry["label"]).read_bytes()
        need(sha(raw) == entry["label_sha256"], "Reference label differs: " + image)
        gold[image] = parse_pose_labels(raw.decode(), 1280, 720, image)
    fixed = protocol["fixed_inputs"]
    need(len(entries) == fixed["dev_images"] and sum(map(len, gold.values())) == fixed["dev_fronts"],
         "Reference census differs")
    need(set(details) == set(ARMS) == set(results["measurements"]), "Missing output arm")
    for arm in ARMS:
        need(details[arm]["measurement"] == results["measurements"][arm]
             and set(details[arm]["images"]) == set(entries), "Arm summary/membership differs: " + arm)
        need(len(details[arm]["evaluation"]["cases"]) == fixed["dev_fronts"], "Incomplete case ledger: " + arm)
    model, summary, calibration = (read(fit / name) for name in
                                   ("model.json", "fit-summary.json", "calibration.json.gz"))
    need(model["schema"] == "proposal-context-r136-v1" and model["protocol_sha256"] == PROTOCOL_SHA
         and model["score_kind"] == "linear_decision_logit" and model["converged"], "Expected completed R136 model")
    need(summary["schema"] == "r136-fit-summary-v1" and calibration["schema"] == "r136-training-calibration-v1"
         and summary["protocol_sha256"] == calibration["protocol_sha256"] == PROTOCOL_SHA,
         "Fit/calibration identities differ")
    spec, prior_model = model["feature_spec"], parents["r134"]["fit/model.json"]
    need(spec["feature_count"] == summary["feature_count"] == protocol["features"]["count"] == 3240
         and spec["order"] == ["inside", "context"] and spec["inside"] == prior_model["feature_spec"]
         and model["fit_spec"] == prior_model["fit_spec"]
         and all(len(model[k]) == 3240 for k in ("mean", "scale", "coef")), "Representation/fit metadata differs")
    ctx = spec["context"]
    need(ctx["minimum_pixels"] == protocol["features"]["context_minimum_pixels"]
         and ctx["fraction"] == protocol["features"]["context_fraction"]
         and ctx["includes_inside"] is True and ctx["synthetic_padding"] is False, "Context recipe differs")
    need(model["inside_feature_array_sha256_f64_le"] == summary["inside_feature_array_sha256_f64_le"]
         == fixed["inside_feature_array_sha256_f64_le"] == prior_model["feature_array_sha256_f64_le"]
         and model["label_array_sha256_i8"] == fixed["label_array_sha256_i8"]
         and model["feature_array_sha256_f64_le"] == summary["feature_array_sha256_f64_le"]
         and model["fit_rows"] == fixed["fit_rows"] and model["class_counts"] == fixed["fit_class_counts"],
         "Fixed FIT inputs differ")
    for arm in NEW:
        need(all(value == calibration["policies"][arm][key] for key, value in results["policies"][arm].items()),
             "Displayed policy differs from sealed calibration")
    names = ("protocol.json", "fit/sealed-fit.json", "fit/model.json", "fit/fit-summary.json",
             "fit/calibration.json.gz", "dev/evaluation-start.json", "dev/results.json", "dev/details.json.gz", "dev/scores.json")
    hashes = {name: sha(member(evidence, name).read_bytes()) for name in names}
    return {"protocol": protocol, "results": results, "details": details, "scores": scores, "model": model,
            "summary": summary, "calibration": calibration, "gold": gold, "entries": entries,
            "hashes": hashes, "data_manifest_sha256": manifest_sha}


def indexes(bundle):
    cases, outputs, outcomes = {}, {}, {}
    for arm in ARMS:
        detail = bundle["details"][arm]
        cases[arm] = {r["reference_id"]: r for r in detail["evaluation"]["cases"]}
        need(len(cases[arm]) == bundle["protocol"]["fixed_inputs"]["dev_fronts"], "Duplicate reference identity")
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
    note = ("This card is a possible recovery in the unverified lower-floor control. Read each policy's outcome above; it is not a claimed R136 recovery."
            if record["kind"] == "potential" else
            "Changes are relative to the frozen R133 rejection policy. An extra is an evaluation category, not a physical-surface label.")
    return (f'<article class="case" id="case-{ordinal}"><span class="tag">{esc(record["status"])}</span>'
            f'<h3>{esc(record["identity"])}</h3><p>{esc(LABELS[record["arm"]])}</p>{details}<p class="quiet">{note}</p>'
            f'<figure>{figure(record)}<figcaption>Original-pixel crop {record["crop"]}. All neighboring overlays remain available.</figcaption></figure>'
            f'<details><summary>Whole original photograph</summary>{figure(record, True)}</details></article>')


STYLE = display.STYLE + """
.layer{display:none;fill:none;stroke-width:1.3}.layer-reference{stroke:#f4cc53;color:#f4cc53}
.layer-r133_rejection{stroke:#29d5f2;color:#29d5f2}.layer-admission{stroke:#6ef1c2;color:#6ef1c2}.layer-rejection{stroke:#e978ff;color:#e978ff}.layer-combined{stroke:#ff9064;color:#ff9064}
body[data-view=reference] .layer-reference,body[data-view=r133_rejection] .layer-r133_rejection,
body[data-view=admission] .layer-admission,body[data-view=rejection] .layer-rejection,body[data-view=combined] .layer-combined{display:inline}
body[data-context=yes]:is([data-view=r133_rejection],[data-view=admission],[data-view=rejection],[data-view=combined]) .layer-reference{display:inline}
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
    native = {**outputs["baseline"], **outputs["lower"]}
    native_unchanged = all(native.get(key) == value for arm in NEW for key, value in outputs[arm].items())
    defs, originals = definitions(bundle, data, {r["image"] for r in records})
    result, fit, calibration = bundle["results"], bundle["summary"], bundle["calibration"]
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
             '<title>Cassette context verifier · R136</title><style>', STYLE,
             '</style></head><body data-view="r133_rejection" data-context="yes">', defs,
             '<main><header><p class="eyebrow">R136 · Fixed representation ablation · Hong Kong</p><h1>Can surrounding image context improve proposal selection?</h1>',
             '<p>A linear verifier uses inside HOG plus HOG from an expanded crop of the same original photograph: 1,620 + 1,620 = 3,240 features. The same 4,005 labeled proposals and all twelve recorded output arms are retained.</p>',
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
                 + '<p>The R134 fit rows, labels, split and linear L2 logistic recipe are retained. The inside feature matrix matches its saved hash. Adding the expanded descriptor doubles the feature and coefficient counts, and fits a new scaler. This fixed representation experiment cannot isolate contextual information from capacity and regularization consequences.</p>')
    policy_rows = []
    for arm in PRIMARY:
        p = calibration["policies"][arm]
        before, after = p["baseline_measurement"]["detection"], p["selected_measurement"]["detection"]
        policy_rows.append([LABELS[arm], p["status"], short(p["threshold_logit"]), p["candidate_thresholds"],
                            f"{before['fn']} → {after['fn']}", f"{before['fp']} → {after['fp']}"])
    parts.append(table(["Policy", "Calibration decision", "Fixed logit cutoff", "Candidates", "Calibration misses", "Calibration extras"], policy_rows)
                 + '<p class="quiet">A null cutoff means the recorded abstention policy. The two primary arms remain separate alternatives. Their linear decision logits rank proposal adequacy; neither logits nor their sigmoid are established correctness probabilities.</p></section>')
    combined = calibration["policies"]["combined"]
    parts.append('<section><h2>Secondary integration declared before fitting</h2>'
                 '<p>The combined arm uses this same linear verifier’s two independently TRAIN-calibrated thresholds. It rejects baseline outputs, then considers the original weak candidates using unchanged native-score suppression. Rejected strong baseline boxes cannot return. It does not cascade the old models or search a new threshold grid.</p>'
                 '<p>A single TRAIN-calibration guard requires no baseline front lost and no newly unmatched output. If that guard fails, the combined arm returns the original baseline unchanged. The attempted and selected outcomes are retained below.</p>'
                 '<details><summary>Combined TRAIN guard and both recorded outcomes</summary><pre>'
                 + esc(json.dumps(combined, indent=2, sort_keys=True)) + '</pre></details></section>')
    parts.append('<section><h2>Expanded input and recorded computation</h2>'
                 '<p>For original proposal width w and height h, horizontal padding is max(8 px, 0.25w) per side and vertical padding is max(8 px, 0.25h) per side. The expanded rectangle is clipped to the original photograph, with minima floored and maxima ceiled by the existing crop code. The inside descriptor comes first.</p>'
                 '<p>The expanded crop includes the proposal interior as well as nearby pixels; it is not outside-only context. Both crops use the existing grayscale, 128 × 32 resize and HOG recipe. There is no mask, synthetic border, enhancement or size-based box correction. Expansion applies to the feature input. The panels show saved prediction coordinates and corners; a context window is never drawn as a detection.</p>'
                 + table(["Quantity", "Recorded value"], [
                     ["Feature dimensions", fit["feature_count"]], ["Linear coefficients", len(bundle["model"]["coef"])],
                     ["Returned native prediction records unchanged", native_unchanged],
                     ["Model JSON bytes", fit["model_json_bytes"]],
                     ["Fit and calibration seconds", short(fit["fit_and_calibration_seconds"])],
                     ["Native/portable FIT logit maximum absolute difference", short(fit["native_portable_max_absolute_logit_delta"])]])
                 + '<details><summary>Recorded development work and per-frame timings</summary><pre>'
                 + esc(json.dumps({"work": result["work"], "timings": result["timings"]}, indent=2, sort_keys=True))
                 + '</pre></details><p class="quiet">Timings include the operations named in each saved field. They are workspace measurements, not a production frame-rate guarantee. Rendering adds no model work.</p></section>')
    parts.append('<div class="toolbar" role="group" aria-label="Photograph overlay controls"><strong>View</strong>')
    parts.extend(f'<button type="button" data-view="{v}" aria-pressed="{str(v == REFERENCE).lower()}">{LABELS[v]}</button>' for v in VIEWS)
    parts.append('<label><input id="show-reference" type="checkbox" checked>Reference context</label></div><section><h2>All actual changes versus R133 rejection</h2>'
                 + table(["New policy", "Changed references", "Added outputs", "Removed outputs", "Changed output geometry/record"],
                         [[LABELS[a], counts[a]["changed_references"], counts[a]["Added output"], counts[a]["Removed output"], counts[a]["Changed output"]] for a in NEW])
                 + '<p class="quiet">R denotes a reference row; A is a native prediction anchor. Gold is reference, cyan R133, mint new admission, purple new rejection, orange the separately declared combined arm. Filled green/blue points are available left/right corners. Unknown reference corners are not drawn. Local output-list index shifts alone are not semantic changes. One physical event can produce both reference and output cards.</p></section><div class="case-grid">')
    changed = [r for r in records if r["kind"] != "potential"]
    if not changed:
        parts.append('<article class="case"><h3>No semantic output or reference changes</h3><p>All three new policies reproduce the R133 rejection records.</p></article>')
    parts.extend(card(bundle, r, cases, outputs, outcomes, i) for i, r in enumerate(changed, 1))
    parts.append('</div><section><h2>Lower-floor recovery opportunities</h2>'
                 f'<p>{len(potential)} R133-missed references are detected by the lower-floor control. Every opportunity is retained here, independently of whether any new policy recovers it.</p></section><div class="case-grid">')
    parts.extend(card(bundle, r, cases, outputs, outcomes, i) for i, r in
                 enumerate((r for r in records if r["kind"] == "potential"), len(changed)+1))
    parts.append('</div><section><h2>Scope and exact evidence</h2><p>The detector trained on the helper-calibration photographs. TRAIN and DEV share a known recording, and DEV has been repeatedly inspected. This continuation does not establish independent-recording generalization or a future no-loss guarantee.</p>'
                 '<p>Original photograph bytes are embedded once per image. Only SVG viewports and overlays change. Rendering this report performs no model inference, fitting, feature extraction or recognition rescoring.</p>'
                 '<details class="hashes"><summary>Authenticated evidence identities</summary>'
                 + table(["File", "SHA-256"], sorted(bundle["hashes"].items())) + '</details></section></main>')
    audit = {"schema": "r136-offline-report-audit-v1", "generator_sha256": sha(Path(__file__).read_bytes()),
             "display_helper_sha256": DISPLAY_SHA, "protocol_sha256": PROTOCOL_SHA, "evidence_sha256": bundle["hashes"],
             "data_manifest_sha256": bundle["data_manifest_sha256"], "comparison_reference": REFERENCE,
             "feature_count": 3240, "score_kind": "linear_decision_logit", "returned_native_records_unchanged": native_unchanged,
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
