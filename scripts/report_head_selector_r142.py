#!/usr/bin/env python3
"""Build a compact standalone R142 report from sealed numerical evidence.

The interactive controls browse already recorded TRAIN-calibration trials and
development case tables. They never execute a model or tune the DEV policy.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import html
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith('.gz') else raw)


def need(value, message):
    if not value:
        raise ValueError(message)


def build_payload(args):
    fit, dev = args.fit, args.dev
    seal = read(fit / 'sealed-fit.json')
    for name, expected in seal['files'].items():
        need(sha(fit / name) == expected, 'Sealed fit file differs: ' + name)
    result = read(dev / 'results.json')
    for name, expected in result['output_sha256'].items():
        need(sha(dev / name) == expected, 'Development file differs: ' + name)
    need(result['sealed_fit_sha256'] == sha(fit / 'sealed-fit.json'), 'Fit/development binding differs')
    model, policy, summary, calibration = [read(fit / name) for name in
        ('model.json', 'policy.json', 'fit-summary.json', 'calibration.json.gz')]
    need(result['model_sha256'] == policy['model_sha256'] == sha(fit / 'model.json'), 'Model binding differs')
    need(result['policy_sha256'] == sha(fit / 'policy.json') and result['policy'] == policy, 'Policy binding differs')
    need(policy['calibration_sha256'] == sha(fit / 'calibration.json.gz'), 'Calibration binding differs')
    details = read(dev / 'details.json.gz')
    predictions = read(dev / 'predictions.json.gz')['images']
    scores = read(dev / 'scores.json.gz')['rows']
    by_score = {(r['image'], r['prediction_id']): r for r in scores}
    current = details['r116']['selector']['evaluation']
    baseline = details['r116']['one2one']['evaluation']
    cases = {r['reference_id']: r for r in current['cases']}
    owners = {(r['image'], r['anchor']): r['reference_id'] for r in current['cases'] if r['detected']}
    extras = {(r['image'], r['anchor']): r for r in current['unmatched']}
    gains = set(result['changes']['r116']['gained'])
    additions = []
    for image, output in sorted(predictions.items()):
        for row in output['added']:
            key = (image, row['prediction_id'])
            owner = owners.get(key)
            status = 'recovery' if owner in gains else 'reassigned_match' if owner is not None else 'unmatched_alternate'
            score = by_score[key]
            additions.append({'image': image, 'prediction_id': row['prediction_id'], 'reference_id': owner,
                'status': status, 'margin': row['margin'], 'detector_confidence': score['detector_confidence'],
                'support_anchor': score['support_anchor'], 'features': score['features'],
                'extra_category': extras[key]['category'] if key in extras else None})
    need(len(additions) == result['added_outputs'], 'Added-output census differs')
    misses = []
    for opportunity in result['opportunity_audit']['rows']:
        identity = opportunity['reference_id']
        image = identity.split('/')[0]
        candidate_actions = []
        for prediction_id in opportunity['adequate_alternate_prediction_ids']:
            anchor = int(prediction_id.split('/A')[1])
            added = next((r for r in predictions[image]['added'] if r['anchor'] == anchor), None)
            blocked = next((r for r in predictions[image]['blocked'] if r['anchor'] == anchor), None)
            candidate_actions.append({'prediction_id': prediction_id, 'margin': by_score[(image,prediction_id)]['margin'],
                'action': 'admitted' if added is not None else blocked['reason'] if blocked is not None else 'not recorded'})
        misses.append({'reference_id': identity, 'image': image, 'recovered': cases[identity]['detected'],
            'selected_prediction_id': cases[identity]['anchor'], 'opportunity': opportunity['status'],
            'candidate_actions': candidate_actions})
    need(len(misses) == result['measurements']['r116']['one2one']['detection']['fn'], 'Baseline-miss census differs')
    new_extras = []
    for image, prediction_id in result['changes']['r116']['new_extra_prediction_ids']:
        entry = extras[(image, prediction_id)]
        new_extras.append({'image': image, 'prediction_id': prediction_id, 'category': entry['category'],
            'source': 'retained primary record; matching owner changed' if prediction_id.startswith('one2one/') else 'new alternate output'})
    per_image = []
    for image in sorted(baseline['per_image']):
        before, after = baseline['per_image'][image], current['per_image'][image]
        per_image.append({'image': image, 'fronts': before['gold_count'],
            'before_fn': before['fn'], 'after_fn': after['fn'], 'before_fp': before['fp'], 'after_fp': after['fp'],
            'added': len(predictions[image]['added'])})
    trials = [{'threshold_logit': None, 'eligible': False, 'added_outputs': 0,
        'measurement': calibration['baseline']['measurement'], 'changes': {'gained': [], 'lost': [],
        'new_extra_prediction_ids': [], 'matching_reassignments': []}, 'abstention': True}]
    for trial in calibration['trials']:
        trials.append({'threshold_logit': trial['threshold_logit'], 'eligible': trial['eligible'],
            'added_outputs': trial['added_outputs'], 'measurement': trial['measurement'],
            'changes': {key: trial['changes'][key] for key in
                ('gained', 'lost', 'new_extra_prediction_ids', 'matching_reassignments')}, 'abstention': False})
    chosen = next(i for i, r in enumerate(trials) if r['threshold_logit'] == policy['threshold_logit'])
    historical = read(args.historical)
    need(historical['schema'] == 'r133-development-results-v1', 'Historical comparator schema differs')
    historical_rows = [
        {'label': 'Historical R127', 'measurement': historical['measurements']['baseline']},
        {'label': 'Optional R133 helper', 'measurement': historical['measurements']['rejection']},
    ]
    export = read(args.train_export / 'receipt.json')
    parity = read(args.parity / 'receipt.json')
    need(export['status'] == 'complete' and export['actual_forward_calls'] == 143,
         'Complete TRAIN export receipt required')
    need(parity['status'] == 'parity_completed' and parity['actual_forward_calls'] == 1,
         'Completed fixed parity receipt required')
    independent = read(args.independent_audit)
    need(independent['status'] == 'passed' and independent['sealed_fit_sha256'] == sha(fit / 'sealed-fit.json'),
         'Independent audit binding differs')
    incremental = read(args.incremental_census) if args.incremental_census is not None else None
    if incremental is not None:
        need(incremental['schema'] == 'r142-post-outcome-incremental-admission-census-v1'
             and incremental['status'] == 'completed'
             and incremental['input_sha256']['sealed_fit'] == sha(fit / 'sealed-fit.json')
             and incremental['work']['detector_forwards'] == incremental['work']['helper_fits'] == 0
             and incremental['work']['development_images_or_labels_read'] is False
             and incremental['work']['threshold_selection'] is False
             and incremental['learned_selector_for_this_target_tested'] is False,
             'Incremental census scope or fit binding differs')
        incremental = {key: incremental[key] for key in ('schema','summary_by_partition',
            'original_label_cross_table','unique_recoverable_references','interpretation','limits','work',
            'target_is_reference_aware','target_is_available_at_inference','learned_selector_for_this_target_tested')}
    sources = {f'fit/{name}': sha(fit / name) for name in
        ('sealed-fit.json','fit-summary.json','model.json','policy.json','calibration.json.gz')}
    sources.update({f'dev/{name}': sha(dev / name) for name in
        ('results.json','details.json.gz','predictions.json.gz','scores.json.gz','evaluation-start.json')})
    sources.update({'historical-r133-results.json': sha(args.historical),
                    'train-export-receipt.json': sha(args.train_export / 'receipt.json'),
                    'parity-receipt.json': sha(args.parity / 'receipt.json')})
    sources['independent-audit.json'] = sha(args.independent_audit)
    if args.incremental_census is not None:
        sources['incremental-admission-census.json'] = sha(args.incremental_census)
    return {'schema': 'r142-compact-report-v1', 'study_date': '30 December 2026 · Asia/Hong_Kong',
        'publication_url': args.publication_url, 'measurements': result['measurements'],
        'changes': result['changes'], 'added_outputs': result['added_outputs'], 'additions': additions,
        'baseline_misses': misses, 'new_extras': new_extras, 'per_image': per_image,
        'policy': policy, 'historical': historical_rows,
        'calibration': {'trials': trials, 'chosen_index': chosen,
            'baseline': calibration['baseline']['measurement'], 'selected': calibration['selected']['measurement'],
            'opportunities': calibration['opportunity_audit']},
        'development_opportunities': result['opportunity_audit'],
        'fit': {key: summary[key] for key in ('fit_photographs','calibration_photographs','fit_examples',
            'class_counts','selection_counts','feature_count','fit_calls','fit_iterations')},
        'independent_audit': {'assertions': independent['total_assertions'],
            'fit_admission_census': independent['fit_and_calibration']['fit_admission_census'],
            'fit_admission_census_scope': independent['fit_and_calibration']['fit_admission_census_scope']},
        'incremental': incremental,
        'model': {key: model[key] for key in ('coef','intercept','mean','scale','feature_spec','fit_spec','score_meaning')},
        'work': {'train_forwards': export['actual_forward_calls'], 'parity_forwards': parity['actual_forward_calls'],
            'development_forwards': result['work']['detector_forwards'], 'detector_updates': 0,
            'fit_calls': summary['fit_calls']},
        'all_primary_prefixes_preserved': result['all_primary_prefixes_preserved'],
        'sources': sources, 'generator_sha256': sha(__file__),
        'limits': result['limits'],
        'historical_source_url': 'https://github.com/Siuuuers/dl/blob/d5f744cd76596840eeaf2bb8c532dd486d47128f/docs/thesis/evidence/proposal-verifier-r133/dev/results.json'}


TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>R142 · Alternate-head selection</title>
<style>
:root{color-scheme:light;--paper:#f8f7f3;--card:#fff;--ink:#233033;--soft:#626d6e;--line:#dce2df;--green:#247263;--greenpale:#eef7f2;--red:#a34f43;--redpale:#fff2ed;--violet:#6b5b80;--violetpale:#f2edf7}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.58 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:1060px;margin:auto;padding:40px 28px 72px}h1,h2,h3,p{margin:0}h1{font-size:clamp(30px,5vw,48px);line-height:1.16;letter-spacing:-.035em;max-width:760px;margin:12px 0 20px}h2{font-size:25px;letter-spacing:-.025em;line-height:1.25}h3{font-size:17px}p+p{margin-top:12px}.eyebrow{color:var(--soft);font-size:12px;font-weight:650;letter-spacing:.13em;text-transform:uppercase}.lead{font-size:18px;max-width:840px}.muted{color:var(--soft)}.small{font-size:13px}.mono,code{font:13px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;font-variant-numeric:tabular-nums}.mono{overflow-wrap:anywhere}a{color:var(--green);text-underline-offset:3px}section{margin-top:34px;padding-top:28px;border-top:1px solid var(--line)}.sectionhead{display:flex;gap:18px;align-items:center;justify-content:space-between;margin-bottom:14px}.sectionhead p{max-width:640px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:24px 0}.card{background:var(--card);border:1px solid var(--line);border-radius:13px;padding:18px}.card .number{font-size:33px;font-weight:650;letter-spacing:-.035em;margin:4px 0}.good{color:var(--green)}.bad{color:var(--red)}.badge{display:inline-block;border-radius:5px;padding:3px 8px;font-size:12px;font-weight:650;background:var(--violetpale);color:var(--violet)}.badge.good{background:var(--greenpale);color:var(--green)}.badge.bad{background:var(--redpale);color:var(--red)}.callout{border-left:3px solid var(--violet);padding:12px 16px;background:var(--violetpale);border-radius:0 8px 8px 0;margin:18px 0}.scroll{overflow:auto;margin-top:14px}table{width:100%;border-collapse:collapse;font-size:14px;text-align:left}th{font-size:12px;color:var(--soft);font-weight:650;white-space:nowrap}th,td{padding:11px 12px;border-bottom:1px solid var(--line);vertical-align:top}th:first-child,td:first-child{padding-left:0}tr.selected{background:var(--greenpale)}tr.selected td:first-child{padding-left:10px}.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}.controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:16px 0}button,select{border:1px solid #c9d3cf;border-radius:8px;background:#fff;color:var(--ink);padding:9px 12px;font:inherit;font-size:14px;min-height:42px}button{cursor:pointer}button:disabled{opacity:.4;cursor:default}button:hover:not(:disabled){background:var(--greenpale)}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #94b6d9;outline-offset:3px}select{max-width:100%}input[type=range]{width:100%;accent-color:var(--green);margin:10px 0}.twocol{display:grid;grid-template-columns:1.1fr 1fr;gap:24px;align-items:start}.trialmetrics{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}.trialmetric{padding:10px;background:var(--card);border:1px solid var(--line);border-radius:8px}.trialmetric strong{font-size:23px;display:block}.gates{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}.plot{border:1px solid var(--line);border-radius:12px;background:#fff;padding:12px;margin-top:14px}.plot svg{display:block;width:100%;height:auto}.plot circle[data-trial]{cursor:pointer}.formula{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:14px;background:#fff;border:1px solid var(--line);padding:16px;border-radius:10px;overflow:auto;margin:16px 0}.featuretable td:first-child{white-space:nowrap}.twocol .scroll{margin-top:0}details{border:1px solid var(--line);padding:12px 15px;border-radius:10px;background:#fff;margin-top:16px}summary{cursor:pointer;font-weight:600}.hashes{margin:12px 0 0;display:grid;grid-template-columns:minmax(130px,.8fr) 2fr;gap:8px 14px}.hashes dt{font-size:12px;color:var(--soft)}.hashes dd{margin:0;font-size:11px;overflow-wrap:anywhere}.foot{margin-top:32px;color:var(--soft);font-size:12px}.nowrap{white-space:nowrap}label{font-size:13px;color:var(--soft)}.sr{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}ul{padding-left:22px}li+li{margin-top:6px}noscript{display:block;background:var(--redpale);padding:16px;margin:16px 0}
@media(max-width:700px){main{padding:25px 18px 50px}.cards{grid-template-columns:1fr 1fr}.cards .card:last-child{grid-column:1/-1}.card{padding:14px}.twocol{grid-template-columns:1fr}.sectionhead{display:block}.sectionhead select{margin-top:12px}.trialmetrics{grid-template-columns:1fr 1fr}th,td{padding:9px 10px}.hashes{grid-template-columns:1fr;gap:3px}.hashes dd{margin-bottom:7px}.lead{font-size:16px}.controls select{width:100%}}
@media print{body{background:#fff}main{max-width:none;padding:12px}.controls,input[type=range],#download{display:none}section{break-inside:avoid}.scroll{overflow:visible}details{break-inside:avoid}h1{font-size:32px}}
</style></head><body><main>
<header><div class="eyebrow">Cassette vision · R142 · <span id="date"></span></div>
<h1 id="headline">Alternate-head selection</h1><p id="lead" class="lead"></p>
<div class="cards"><div class="card"><div class="small muted">Missed fronts · development</div><div class="number good" id="misses"></div><div class="small" id="gainNote"></div></div>
<div class="card"><div class="small muted">Total extras · development</div><div class="number bad" id="extras"></div><div class="small" id="extraNote"></div></div>
<div class="card"><div class="small muted">Decision</div><div class="number" style="font-size:25px">Keep as evidence</div><div class="small">The fixed selector is not promoted to the application.</div></div></div>
<p class="small muted">20 development photographs · 666 annotated fronts · unchanged detector weights, input geometry and native head thresholds. R116 and R111 score the same predictions.</p>
</header>
<noscript>This report needs JavaScript to display its embedded measured tables. The evidence remains available in the linked repository. No model is run in the page.</noscript>
<section><div class="sectionhead"><h2>The measured comparison</h2><div><label for="reference">Reference edition</label> <select id="reference"><option value="r116">R116 · primary</option><option value="r111">R111 · sensitivity</option></select></div></div>
<p>The selector adds candidates to the R139 primary output. Historical R127 and R133 use a different trained checkpoint and provide context; they are not the paired R139 training control.</p>
<div class="scroll"><table><thead><tr><th>Output policy</th><th class="num">Matched</th><th class="num">Misses</th><th class="num">Extras</th><th class="num">Duplicate subset</th><th class="num">Pairs ≤5 px</th></tr></thead><tbody id="comparisonRows"></tbody></table></div>
<p class="small muted" style="margin-top:10px"><a id="historicalLink" target="_blank" rel="noopener">Historical result source</a>. The duplicate column is included within total extras. Complete-pair denominator: 583.</p>
<div class="callout"><strong>Recognition tradeoff, not joint improvement.</strong> <span id="decisionNote"></span></div>
</section>
<section><h2>What changed in the seven additions</h2><p style="margin-top:12px" id="additionSummary"></p>
<div class="formula" id="countFormula"></div>
<details><summary>What append-only matching guarantees</summary><p class="small" style="margin-top:12px">Under the unchanged confidence-ordered greedy matcher, fixed box overlaps, and pure append-only outputs, previously matched reference identities cannot be lost. Each single addition gives either zero or one net new match. Therefore an add-only helper cannot reduce total extras: every addition must yield a net new match for extras to remain constant.</p><p class="small muted">This statement depends on preserving the existing prediction order, scores, boxes, reference labels and matching rule, with no truncation or removal. The prediction that owns a reference can still change, as can its corner measurements. The observed duplicate below demonstrates that distinction.</p></details>
<div class="controls"><label for="caseView">Inspect measured records</label><select id="caseView"><option value="additions">Added alternate outputs</option><option value="misses">Original missed fronts</option><option value="extras">New extra identities</option><option value="images">All development photographs</option></select></div>
<p id="caseNote" class="small muted" aria-live="polite"></p><div class="scroll"><table><thead id="caseHead"></thead><tbody id="caseRows"></tbody></table></div>
<p class="small muted" style="margin-top:12px">The case tables describe fixed recorded outputs. “No accepted alternate” concerns this fixed candidate pool; it does not prove that the full dense detector contains no useful proposal.</p>
</section>
<section><h2>Why this threshold was chosen</h2><p style="margin-top:12px" id="calibrationIntro"></p>
<div class="callout small">These controls browse recorded TRAIN-calibration trials. They do not run the detector, change the sealed policy, or tune development results.</div>
<div class="controls"><button id="previous" type="button" aria-label="Previous recorded calibration trial">← Previous</button><select id="trialSelect" aria-label="Recorded calibration threshold"></select><button id="next" type="button" aria-label="Next recorded calibration trial">Next →</button><button id="chosen" type="button">Show sealed choice</button></div>
<label class="sr" for="trialSlider">Recorded calibration trial</label><input id="trialSlider" type="range" min="0" step="1" value="0">
<div class="twocol"><div><div class="trialmetrics"><div class="trialmetric"><span class="small muted">Recoveries</span><strong id="trialGains"></strong></div><div class="trialmetric"><span class="small muted">Lost fronts</span><strong id="trialLost"></strong></div><div class="trialmetric"><span class="small muted">Misses</span><strong id="trialMisses"></strong></div><div class="trialmetric"><span class="small muted">Extras</span><strong id="trialExtras"></strong></div></div>
<div id="trialGates" class="gates"></div><p id="trialDescription" class="small" aria-live="polite"></p><p id="trialCases" class="small mono" style="margin-top:10px"></p>
<p class="small muted" style="margin-top:14px">Among eligible thresholds, selection maximizes recoveries, then minimizes total extras, then uses the highest threshold. Abstention is explicit when no rule qualifies.</p></div>
<div><div class="plot" id="calPlot" aria-label="Recorded calibration tradeoff plot"></div><p class="small muted" style="margin-top:8px">Horizontal: recovered calibration fronts. Vertical: extra outputs above calibration baseline. Green passes all three conditions. The larger ring marks the displayed trial; the small square marks the sealed choice.</p></div></div>
<details><summary>All recorded calibration thresholds</summary><div class="scroll"><table><thead><tr><th>Margin threshold</th><th class="num">Added</th><th class="num">Recoveries</th><th class="num">Losses</th><th class="num">Extras</th><th>Eligible</th></tr></thead><tbody id="trialRows"></tbody></table></div></details>
</section>
<section><h2>The small mathematical hypothesis</h2><p style="margin-top:12px">The second head can suggest a visible-front box that the primary head did not accept. The selector tests whether its score and geometric agreement with primary proposals help distinguish adequate boxes from confusers.</p>
<div class="formula">j* = arg max<sub>j in primary native top300</sub> s<sub>j</sub> · IoU(b, b<sub>j</sub>)<br>a(b) = s<sub>j*</sub> · IoU(b, b<sub>j*</sub>)<br>z(b) = β₀ + Σ β<sub>k</sub> · (φ<sub>k</sub>(b) − μ<sub>k</sub>) / σ<sub>k</sub><br>admit b when z(b) ≥ τ and IoU(b, every protected or earlier admitted box) ≤ 0.50</div>
<p class="small muted">The learned margin z is not a validated probability. Native detector confidence remains unchanged in the returned record. Only already accepted alternate outputs above 0.25 can be added.</p>
<div class="scroll"><table class="featuretable"><thead><tr><th>Feature</th><th>What it measures</th><th class="num">Standardized coefficient</th></tr></thead><tbody id="featureRows"></tbody></table></div>
<p class="small muted" style="margin-top:10px">Coefficients act jointly on correlated features; their signs are not causal explanations. Logit scores are clipped to [10⁻⁶, 1−10⁻⁶]. Dimension floors are numerical only. No minimum-size or corner-visibility filter is used. With no positive cross-head support, support score is zero before clipping and overlap, product and ratios are zero.</p>
<div class="cards"><div class="card"><div class="small muted">Fitting photographs</div><div class="number" id="fitCount"></div><div class="small" id="fitExamples"></div></div><div class="card"><div class="small muted">Calibration photographs</div><div class="number" id="calCount"></div><div class="small">Existing whole-photo split; separate from helper fitting.</div></div><div class="card"><div class="small muted">Detector work</div><div class="number" id="forwards"></div><div class="small" id="forwardNote"></div></div></div>
<p id="fitNote"></p><div class="callout"><strong>A useful data limitation.</strong> <span id="residualFitNote"></span></div>
<div id="usefulnessBlock" hidden><h3>Adequate geometry and useful admission are different targets</h3><p id="usefulnessIntro" class="small" style="margin-top:10px"></p><div class="formula">u(b | P) = TP(P ∪ {b}) − TP(P) ∈ {0, 1}<br>Single-addition extra change = 1 − u(b | P)</div><div class="scroll"><table><thead><tr><th>TRAIN partition</th><th class="num">Free alternate proposals</th><th class="num">u = 1</th><th class="num">u = 0</th><th class="num">Distinct recovered references</th></tr></thead><tbody id="usefulnessRows"></tbody></table></div><p id="usefulnessQualification" class="small muted" style="margin-top:10px"></p></div>
</section>
<section><h2>Available proposals and preserved corners</h2><div class="twocol" style="margin-top:15px"><div><h3>Development recovery opportunities</h3><p id="opportunityText" style="margin-top:10px"></p><p class="small muted" style="margin-top:12px">This reference-aware count is a diagnostic ceiling. It is not a runnable zero-extra fusion policy and was not used as a feature or to retune the sealed threshold.</p><p id="calOpportunityText" class="small muted" style="margin-top:12px"></p></div>
<div><h3>Primary → selected policy</h3><div class="scroll"><table><tbody id="cornerRows"></tbody></table></div><p id="cornerNote" class="small muted" style="margin-top:10px"></p></div></div></section>
<section><h2>What this establishes</h2><p>The fixed selector can recover some missed fronts, but its calibration constraint did not transfer as a zero-extra guarantee to the reused development collection. The useful outcome is a bounded negative result for this particular eight-feature selector.</p>
<p>Keep the simple existing pipeline while retaining this experiment as evidence. The next data treatment should be separately reviewed and source-bound. Repeated new feature families chosen after observing these development failures would weaken the claim.</p>
<ul id="limits"></ul><p class="small muted">Software checks support implementation and measurement correctness. They do not establish performance on an unseen recording.</p>
<div class="controls"><button id="download" type="button">Download report data</button><a id="publicationLink" target="_blank" rel="noopener">Repository / published study</a><span class="muted">·</span><a href="https://github.com/Siuuuers/dl/pull/219" target="_blank" rel="noopener">R139 return · PR219</a><span class="muted">·</span><a href="https://github.com/Siuuuers/dl/pull/220" target="_blank" rel="noopener">R141 diagnosis · PR220</a></div>
<details><summary>Evidence identity and scope</summary><p class="small muted" style="margin-top:12px">This report contains derived numerical records. It embeds no camera images, checkpoint payloads or private download links. Native browser layout has not been independently verified; the separate report audit executes the actual inline JavaScript controls.</p><dl class="hashes" id="hashes"></dl></details>
</section><footer class="foot">One frozen detector · one helper fit · one sealed development evaluation. Interactive views change presentation only.</footer>
<script id="report-data" type="application/json">__DATA__</script>
<script id="report-code">
'use strict';
const D = JSON.parse(document.getElementById('report-data').textContent);
const $ = id => document.getElementById(id);
const esc = value => String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = (value,digits=3) => value === null || value === undefined ? '—' : Number(value).toFixed(digits);
const list = values => values.length ? values.map(esc).join(', ') : 'None';
const signed = value => value>0 ? '+'+value : String(value);
let reference = 'r116', trialIndex = D.calibration.chosen_index;
const baseline = D.measurements.r116.one2one, selected = D.measurements.r116.selector;
const delta = D.changes.r116;
$('date').textContent = D.study_date;
$('headline').textContent = `${delta.gained.length} recoveries, ${selected.detection.fp-baseline.detection.fp} more extras`;
$('lead').textContent = `The fixed alternate-head selector changes ${baseline.detection.fn} misses / ${baseline.detection.fp} extras to ${selected.detection.fn} / ${selected.detection.fp}. It preserves every existing detected front, but does not satisfy the joint improvement criterion.`;
$('misses').textContent = `${baseline.detection.fn} → ${selected.detection.fn}`;
$('extras').textContent = `${baseline.detection.fp} → ${selected.detection.fp}`;
$('gainNote').textContent = `${delta.gained.length} recovered · ${delta.lost.length} previously detected fronts lost`;
$('extraNote').textContent = `${selected.detection.duplicate_fp} duplicate within ${selected.detection.fp} total extras`;
$('decisionNote').textContent = `Calibration found a rule with one recovery and unchanged extras. Development adds ${D.added_outputs} outputs, recovers ${delta.gained.length} fronts and increases extras by ${selected.detection.fp-baseline.detection.fp}. The optional historical R133 helper has fewer misses at the same extra count in this collection.`;
$('historicalLink').href = D.historical_source_url;
$('publicationLink').href = D.publication_url;
function comparisonTable(){
 const arms=D.measurements[reference];
 const rows=[['R139 primary · comparator',arms.one2one,false],['R142 sealed selector',arms.selector,true],['R139 alternate head alone',arms.one2many,false],...D.historical.map(r=>[r.label,r.measurement,false])];
 $('comparisonRows').innerHTML=rows.map(([label,m,chosen])=>`<tr${chosen?' class="selected"':''}><td>${esc(label)}</td><td class="num">${m.detection.tp}</td><td class="num">${m.detection.fn}</td><td class="num">${m.detection.fp}</td><td class="num">${m.detection.duplicate_fp}</td><td class="num">${m.pairs.within5}/${m.pairs.eligible}</td></tr>`).join('');
}
const statuses={recovery:'Recovered front',reassigned_match:'Changed existing owner',unmatched_alternate:'Unmatched alternate'};
const nRecovery=D.additions.filter(r=>r.status==='recovery').length, nReassign=D.additions.filter(r=>r.status==='reassigned_match').length, nUnmatched=D.additions.filter(r=>r.status==='unmatched_alternate').length;
$('additionSummary').textContent=`${nRecovery} additions recover previously missed fronts; ${nUnmatched} are unmatched; ${nReassign} changes the matching owner of an already detected front. That owner change leaves a retained primary record classified as a duplicate. Thus the four new extra identities are not four unmatched added records.`;
$('countFormula').textContent=`ΔFP = added outputs − recoveries + losses = ${D.added_outputs} − ${delta.gained.length} + ${delta.lost.length} = ${selected.detection.fp-baseline.detection.fp}`;
function caseTable(){
 const view=$('caseView').value;let headers,rows,note;
 if(view==='additions'){
  headers=['Image / output','Measured outcome','Reference owner','Margin'];
  rows=D.additions.map(r=>[`<span class="mono">${esc(r.image)}<br>${esc(r.prediction_id)}</span>`,`<span class="badge ${r.status==='recovery'?'good':r.status==='unmatched_alternate'?'bad':''}">${statuses[r.status]}</span>`,r.reference_id?`<span class="mono">${esc(r.reference_id)}</span>`:'—',fmt(r.margin)]);
  note=`All ${D.additions.length} appended records, with their actual confidence-ordered matching outcome.`;
 }else if(view==='misses'){
  headers=['Original missed reference','Fixed-policy outcome','Candidate disposition','Margin'];
  rows=D.baseline_misses.map(r=>[`<span class="mono">${esc(r.reference_id)}</span>`,`<span class="badge ${r.recovered?'good':''}">${r.recovered?'Recovered':'Still missed'}</span>`,r.candidate_actions.length?r.candidate_actions.map(a=>`${esc(a.prediction_id)} · ${esc(a.action.replaceAll('_',' '))}`).join('<br>'):'No adequate accepted alternate',r.candidate_actions.length?r.candidate_actions.map(a=>fmt(a.margin)).join('<br>'):'—']);
  note=`Every one of the ${D.baseline_misses.length} baseline misses is retained in this table, including unavailable and rejected proposals.`;
 }else if(view==='extras'){
  headers=['Image / output','Extra category','Source of this identity',''];
  rows=D.new_extras.map(r=>[`<span class="mono">${esc(r.image)}<br>${esc(r.prediction_id)}</span>`,`<span class="badge bad">${esc(r.category)}</span>`,esc(r.source),'']);
  note=`All ${D.new_extras.length} extra identities introduced under fresh matching. One is an unchanged primary output whose reference owner moved to an added alternate.`;
 }else{
  headers=['Development photograph','Annotated fronts','Misses · before → after','Extras · before → after'];
  rows=D.per_image.map(r=>[`<span class="mono">${esc(r.image)}</span>`,r.fronts,`${r.before_fn} → ${r.after_fn}`,`${r.before_fp} → ${r.after_fp}`]);
  note=`All ${D.per_image.length} photographs, including empty scenes. No image is omitted from aggregate scoring.`;
 }
 $('caseHead').innerHTML='<tr>'+headers.map(h=>`<th>${esc(h)}</th>`).join('')+'</tr>';
 $('caseRows').innerHTML=rows.map(row=>'<tr>'+row.map(value=>`<td>${value}</td>`).join('')+'</tr>').join('');
 $('caseNote').textContent=note;
}
const cb=D.calibration.baseline.detection, cs=D.calibration.selected.detection;
$('calibrationIntro').textContent=`The unchanged ${D.fit.calibration_photographs}-photo calibration split contains ${cb.gold_count} fronts. The selected rule changes ${cb.fn} misses / ${cb.fp} extras to ${cs.fn} / ${cs.fp}. All ${D.calibration.trials.length-1} distinct candidate thresholds are retained below.`;
const thresholdName=(r,i)=>r.abstention?'Abstain · unchanged primary':`τ = ${fmt(r.threshold_logit,6)}${i===D.calibration.chosen_index?' · sealed choice':''}`;
$('trialSelect').innerHTML=D.calibration.trials.map((r,i)=>`<option value="${i}">${esc(thresholdName(r,i))}</option>`).join('');
$('trialSlider').max=String(D.calibration.trials.length-1);
function plot(){
 const trials=D.calibration.trials, W=440,H=260,l=49,r=20,t=22,b=43;
 const xmax=Math.max(1,...trials.map(a=>a.changes.gained.length)), ymax=Math.max(1,...trials.map(a=>a.measurement.detection.fp-cb.fp));
 const x=v=>l+v*(W-l-r)/xmax,y=v=>H-b-v*(H-t-b)/ymax;
 let svg=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Recorded calibration recoveries and extra increases"><rect x="${l}" y="${H-b-5}" width="${W-l-r}" height="10" fill="#eef7f2"/>`;
 for(let j=0;j<=ymax;j+=Math.max(1,Math.ceil(ymax/5)))svg+=`<line x1="${l}" x2="${W-r}" y1="${y(j)}" y2="${y(j)}" stroke="#e8ece9"/><text x="${l-9}" y="${y(j)+4}" text-anchor="end" font-size="12" fill="#626d6e">${j}</text>`;
 for(let j=0;j<=xmax;j++)svg+=`<text x="${x(j)}" y="${H-b+22}" text-anchor="middle" font-size="12" fill="#626d6e">${j}</text>`;
 svg+=`<path d="M${l} ${t}V${H-b}H${W-r}" fill="none" stroke="#879690"/><text x="${(l+W-r)/2}" y="${H-5}" text-anchor="middle" font-size="12" fill="#626d6e">Recovered calibration fronts</text><text x="10" y="14" font-size="12" fill="#626d6e">Extra increase</text>`;
 trials.forEach((a,i)=>{const px=x(a.changes.gained.length),py=y(a.measurement.detection.fp-cb.fp),color=a.eligible?'#247263':a.abstention?'#6b5b80':'#a34f43';
  if(i===trialIndex)svg+=`<circle cx="${px}" cy="${py}" r="10" fill="none" stroke="${color}" stroke-width="2"/>`;
  if(i===D.calibration.chosen_index)svg+=`<rect x="${px-8}" y="${py-8}" width="16" height="16" fill="none" stroke="#247263" stroke-width="1"/>`;
  svg+=`<circle data-trial="${i}" cx="${px}" cy="${py}" r="5" fill="${color}"><title>${esc(thresholdName(a,i))}: ${a.changes.gained.length} recoveries; ${a.measurement.detection.fp-cb.fp} extra increase</title></circle>`;
 });$('calPlot').innerHTML=svg+'</svg>';
}
function trialTable(){
 $('trialRows').innerHTML=D.calibration.trials.map((r,i)=>`<tr${i===trialIndex?' class="selected"':''}><td class="mono">${esc(thresholdName(r,i))}</td><td class="num">${r.added_outputs}</td><td class="num">${r.changes.gained.length}</td><td class="num">${r.changes.lost.length}</td><td class="num">${r.measurement.detection.fp}</td><td>${r.abstention?'Baseline':r.eligible?'Yes':'No'}</td></tr>`).join('');
}
function showTrial(index){
 trialIndex=Math.max(0,Math.min(D.calibration.trials.length-1,Number(index)));
 const row=D.calibration.trials[trialIndex],gain=row.changes.gained.length,lost=row.changes.lost.length,extra=row.measurement.detection.fp-cb.fp;
 $('trialSelect').value=String(trialIndex);$('trialSlider').value=String(trialIndex);
 $('previous').disabled=trialIndex===0;$('next').disabled=trialIndex===D.calibration.trials.length-1;
 $('trialGains').textContent=String(gain);$('trialLost').textContent=String(lost);$('trialMisses').textContent=String(row.measurement.detection.fn);$('trialExtras').textContent=String(row.measurement.detection.fp);
 const gates=[[gain>0,'Recovery ≥1'],[lost===0,'No lost fronts'],[extra<=0,'No extra increase']];
 $('trialGates').innerHTML=gates.map(([pass,label])=>`<span class="badge ${pass?'good':'bad'}">${pass?'✓':'×'} ${label}</span>`).join('');
 $('trialDescription').textContent=`${thresholdName(row,trialIndex)}. ${row.added_outputs} added outputs; extra change ${signed(extra)}. ${row.abstention?'Explicit baseline fallback.':row.eligible?'All predeclared calibration conditions pass.':'This recorded threshold fails the predeclared calibration conditions.'}`;
 $('trialCases').textContent='Recovered: '+(row.changes.gained.join(', ')||'none')+'. Lost: '+(row.changes.lost.join(', ')||'none')+'.';
 plot();trialTable();
}
const featureLabels=[['Alternate logit','The alternate head’s own box score'],['Support logit','Confidence of the primary pool box with strongest score × overlap'],['Support IoU','Agreement in rectangle location and extent'],['Score × IoU','Joint primary confidence and geometric agreement'],['Log width ratio','Alternate width relative to its selected primary support'],['Log height ratio','Alternate height relative to its selected primary support'],['Normalized edge distance','Nearest rectangle boundary to an image edge'],['Max primary-output IoU','Overlap with the accepted primary output set']];
$('featureRows').innerHTML=featureLabels.map(([name,meaning],i)=>`<tr><td>${esc(name)}</td><td>${esc(meaning)}</td><td class="num">${fmt(D.model.coef[i],5)}</td></tr>`).join('');
$('fitCount').textContent=String(D.fit.fit_photographs);$('calCount').textContent=String(D.fit.calibration_photographs);
$('fitExamples').textContent=`${D.fit.fit_examples.toLocaleString()} selected proposal examples`;
$('forwards').textContent=String(D.work.train_forwards+D.work.parity_forwards);
$('forwardNote').textContent=`${D.work.train_forwards} TRAIN exports + ${D.work.parity_forwards} parity check; ${D.work.development_forwards} new DEV forwards; ${D.work.detector_updates} detector updates.`;
$('fitNote').textContent=`The fit uses ${D.fit.class_counts['1'].toLocaleString()} adequate positives and ${D.fit.class_counts['0']} inadequate proposals (${D.fit.selection_counts.inadequate_overlap} with partial overlap, ${D.fit.selection_counts.zero_intersection} with zero reference intersection). ${D.fit.selection_counts.duplicate_adequate_proposal} adequate duplicates and ${D.fit.selection_counts.multiple_eligible_references} ambiguous owners are recorded separately. There is one balanced, L2-regularized linear fit; no feature-family or hyperparameter search.`;
const residualPositive=D.independent_audit.fit_admission_census.filter(r=>!r.primary_conflict&&r.label===1).reduce((n,r)=>n+r.examples,0),residualNegative=D.independent_audit.fit_admission_census.filter(r=>!r.primary_conflict&&r.label===0).reduce((n,r)=>n+r.examples,0);
$('residualFitNote').textContent=`Only ${residualPositive} of the ${D.fit.class_counts['1'].toLocaleString()} positive fitting proposals pass the primary-conflict gate, compared with ${residualNegative} of ${D.fit.class_counts['0']} negatives. These are proposal counts, not recovered-reference counts. This descriptive check was made after fitting; it did not change the model or threshold. It identifies a limited residual-positive sample without proving that sample shortage caused the development tradeoff.`;
if(D.incremental){
 $('usefulnessBlock').hidden=false;
 const inc=D.incremental,fit=inc.summary_by_partition.fit,cal=inc.summary_by_partition.calibration;
 $('usefulnessIntro').textContent=`After observing the completed outcome, a separate TRAIN-only diagnostic appended each of ${inc.work.single_proposal_counterfactuals} conflict-free alternate proposals individually to the unchanged primary output. It asks whether an adequate-looking box actually adds a new match. No detector forward, helper fit, threshold selection or development-data read occurs in this census.`;
 $('usefulnessRows').innerHTML=[['Fitting',fit],['Calibration',cal]].map(([label,row])=>{const useful=row['category:incremental_recovery']||0;return `<tr><td>${label} · ${row.photographs} photos</td><td class="num">${row.eligible_isolated_additions}</td><td class="num">${useful}</td><td class="num">${row.eligible_isolated_additions-useful}</td><td class="num">${row.unique_recoverable_reference_ids}</td></tr>`;}).join('');
 const previousAmbiguous=inc.original_label_cross_table.filter(r=>r.partition==='fit'&&r.original_r142_fit_category==='multiple_eligible_references'&&r.proposed_incremental_usefulness_label===1).reduce((n,r)=>n+r.proposals,0);
 const previousDuplicates=inc.original_label_cross_table.filter(r=>r.partition==='fit'&&r.original_r142_fit_category==='duplicate_adequate_proposal'&&r.proposed_incremental_usefulness_label===0).reduce((n,r)=>n+r.proposals,0);
 const originalUseful=inc.original_label_cross_table.filter(r=>r.partition==='fit'&&r.original_r142_fit_category==='positive'&&r.proposed_incremental_usefulness_label===1).reduce((n,r)=>n+r.proposals,0);
 $('usefulnessQualification').textContent=`All ${originalUseful} original conflict-free positive fitting proposals are useful when tested alone. The fuller census also includes proposals originally excluded from fitting: ${previousAmbiguous} ambiguous proposal is incrementally useful in this isolated metric test; ${previousDuplicates} adequate duplicates add no net match. The ambiguous proposal's ownership remains unresolved and it remains excluded; metric usefulness does not automatically make it an accepted future positive. Useful fitting proposals occur in ${fit.photographs_with_incrementally_useful_proposals} photographs. This is a post-outcome, reference-aware supervision diagnostic—not a second trained selector, a measured improvement or an inference-time rule. Several proposals useful in isolation may still compete when combined; these counts do not establish a successful multi-addition policy or a cause of the development tradeoff.`;
}
const opportunities=D.development_opportunities.counts;
$('opportunityText').textContent=`Of the ${D.baseline_misses.length} primary misses, ${opportunities.available_before_addition_conflicts||0} have a geometrically adequate accepted alternate that passes the primary-conflict check. The fixed selector recovers ${delta.gained.length}. The remaining ${opportunities.no_adequate_accepted_alternate||0} have no adequate proposal in this already accepted alternate pool.`;
const co=D.calibration.opportunities.counts;
$('calOpportunityText').textContent=`Calibration also had genuine opportunities: ${co.available_before_addition_conflicts||0} unblocked missed fronts, ${co.all_adequate_alternates_conflict_with_primary||0} with only primary-conflicting alternatives, and ${co.no_adequate_accepted_alternate||0} without an adequate accepted alternative.`;
const cornerRows=[['Available known endpoints',`${baseline.detection.returned_endpoints} → ${selected.detection.returned_endpoints}`],['Complete pairs within 5 px',`${baseline.pairs.within5}/${baseline.pairs.eligible} → ${selected.pairs.within5}/${selected.pairs.eligible}`],['Complete pairs within 10 px',`${baseline.pairs.within10}/${baseline.pairs.eligible} → ${selected.pairs.within10}/${selected.pairs.eligible}`],['Outputs on empty images',`${baseline.empty_image_outputs} → ${selected.empty_image_outputs}`],['Invalid outputs',`${baseline.invalid_outputs} → ${selected.invalid_outputs}`]];
$('cornerRows').innerHTML=cornerRows.map(([a,b])=>`<tr><td>${esc(a)}</td><td class="num">${b}</td></tr>`).join('');
$('cornerNote').textContent=`All ${delta.common_endpoints.common_available} previously available endpoint errors remain identical. ${delta.common_endpoints.availability_gained.length} endpoint measurements become available; ${delta.common_endpoints.availability_lost.length} are lost. Keeping output records did not prevent one matching-owner reassignment.`;
$('limits').innerHTML=D.limits.map(value=>'<li>'+esc(value)+'.</li>').join('');
$('hashes').innerHTML=Object.entries({...D.sources,'report-generator.py':D.generator_sha256}).map(([name,value])=>`<dt>${esc(name)}</dt><dd class="mono">${esc(value)}</dd>`).join('');
$('reference').addEventListener('change',()=>{reference=$('reference').value;comparisonTable();});
$('caseView').addEventListener('change',caseTable);
$('trialSelect').addEventListener('change',()=>showTrial($('trialSelect').value));
$('trialSlider').addEventListener('input',()=>showTrial($('trialSlider').value));
$('previous').addEventListener('click',()=>showTrial(trialIndex-1));
$('next').addEventListener('click',()=>showTrial(trialIndex+1));
$('chosen').addEventListener('click',()=>showTrial(D.calibration.chosen_index));
$('calPlot').addEventListener('click',event=>{const target=event.target.closest('[data-trial]');if(target)showTrial(target.getAttribute('data-trial'));});
$('download').addEventListener('click',()=>{const blob=new Blob([JSON.stringify(D,null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const link=document.createElement('a');link.href=url;link.download='cassette-head-selector-r142-data.json';link.click();URL.revokeObjectURL(url);});
comparisonTable();caseTable();showTrial(D.calibration.chosen_index);
window.R142Report={data:D,showTrial,caseTable,comparisonTable,getState:()=>({reference,trialIndex,caseView:$('caseView').value})};
</script></main></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--dev', type=Path, required=True)
    parser.add_argument('--historical', type=Path, required=True)
    parser.add_argument('--train-export', type=Path, required=True)
    parser.add_argument('--parity', type=Path, required=True)
    parser.add_argument('--independent-audit', type=Path, required=True)
    parser.add_argument('--incremental-census', type=Path)
    parser.add_argument('--publication-url', default='https://github.com/Siuuuers/dl')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    need(not args.output.exists(), 'Existing report preserved; choose a new output path')
    need(args.publication_url.startswith('https://github.com/Siuuuers/dl'), 'Unexpected publication URL')
    data = build_payload(args)
    embedded = json.dumps(data, separators=(',', ':'), ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    need(json.loads(embedded) == data, 'Embedded JSON roundtrip differs')
    rendered = TEMPLATE.replace('__DATA__', embedded)
    need('__DATA__' not in rendered, 'Report payload was not embedded')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered)
    manifest = {'schema': 'r142-report-manifest-v1', 'report': args.output.name,
        'report_sha256': sha(args.output), 'bytes': args.output.stat().st_size,
        'generator_sha256': sha(__file__), 'sources': data['sources'],
        'measurements': data['measurements'], 'added_records': len(data['additions']),
        'baseline_missed_references': len(data['baseline_misses']), 'new_extra_identities': len(data['new_extras']),
        'development_images': len(data['per_image']), 'recorded_calibration_thresholds': len(data['calibration']['trials'])-1,
        'includes_abstention_display': True, 'images_embedded': 0, 'model_execution': False,
        'controls_scope': 'browse stored calibration trials and case tables only; fixed development result',
        'native_browser_rendering_verified': False}
    args.output.with_suffix('.manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True)+'\n')
    print(json.dumps({k: manifest[k] for k in ('report','report_sha256','bytes','added_records','baseline_missed_references','new_extra_identities')}, indent=2))


if __name__ == '__main__':
    main()
