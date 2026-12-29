#!/usr/bin/env python3
"""Create a compact offline R143 report from sealed, completed evidence.

Controls browse recorded calibration trials; no classifier, native detector
array, label parser, threshold search or inference implementation is imported.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path


ARMS = ('residual_original', 'residual_usefulness')
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    value = Path(path).read_bytes()
    return json.loads(gzip.decompress(value) if str(path).endswith('.gz') else value)


def need(value, message):
    if not value:
        raise ValueError(message)


def verify_files(root, files):
    for relative, digest in files.items():
        need(sha(root / relative) == digest, 'Evidence identity differs: ' + relative)


def compact_measurement(value):
    d, pairs = value['detection'], value['pairs']
    return {'tp': d['tp'], 'fn': d['fn'], 'fp': d['fp'], 'duplicates': d['duplicate_fp'],
        'fronts': d['gold_count'], 'images': d['image_count'], 'endpoints': d['returned_endpoints'],
        'known_endpoints': d['visible_endpoints'], 'pair5': pairs['within5'], 'pair10': pairs['within10'],
        'pair_total': pairs['eligible'], 'empty_outputs': value['empty_image_outputs'],
        'invalid_outputs': value['invalid_outputs']}


def build_payload(args):
    protocol, seal = read(args.protocol), read(args.fit / 'sealed-fit.json')
    need(seal['protocol_sha256'] == sha(args.protocol), 'Fit/protocol binding differs')
    verify_files(args.fit, seal['files'])
    need(seal['work']['actual_helper_fit_calls'] == seal['work']['completed_helper_fits'] == 2,
         'The completed two-arm fit is required')
    cohort = read(args.fit / 'cohort.json.gz')
    result = read(args.dev / 'results.json')
    need(result['sealed_fit_sha256'] == sha(args.fit / 'sealed-fit.json')
         and result['protocol_sha256'] == sha(args.protocol), 'Fit/development binding differs')
    verify_files(args.dev, result['output_sha256'])
    historical = read(args.r142 / 'dev/results.json')
    historical_fit = read(args.r142 / 'fit/sealed-fit.json')
    need(sha(args.r142 / 'fit/sealed-fit.json') == protocol['inputs']['r142_sealed_fit_sha256']
         and historical['sealed_fit_sha256'] == sha(args.r142 / 'fit/sealed-fit.json'),
         'Historical R142 comparator identity differs')
    verify_files(args.r142 / 'fit', historical_fit['files'])
    arms = {}
    for arm in ARMS:
        directory = args.fit / arm
        summary, model, policy, calibration = [read(directory / name) for name in
            ('fit-summary.json', 'model.json', 'policy.json', 'calibration.json.gz')]
        need(policy['model_sha256'] == sha(directory / 'model.json')
             and policy['calibration_sha256'] == sha(directory / 'calibration.json.gz')
             and result['arms'][arm]['policy'] == policy, 'Arm evidence binding differs')
        baseline = compact_measurement(calibration['baseline']['measurement'])
        trials = [{'threshold': None, 'abstention': True, 'eligible': False, 'added': 0,
            'measurement': baseline, 'gained': [], 'lost': [], 'new_extras': []}]
        for row in calibration['trials']:
            trials.append({'threshold': row['threshold_logit'], 'abstention': False,
                'eligible': row['eligible'], 'added': row['added_outputs'],
                'measurement': compact_measurement(row['measurement']),
                'gained': row['changes']['gained'], 'lost': row['changes']['lost'],
                'new_extras': row['changes']['new_extra_prediction_ids']})
        chosen = next(i for i, t in enumerate(trials) if t['threshold'] == policy['threshold_logit'])
        need(len(trials) == summary['calibration_thresholds'] + 1, 'Calibration trials missing')
        candidates = {(r['image'], r['anchor']): r for r in calibration['candidate_rows'] if not r['primary_conflict']}
        scored = {(r['image'], r['anchor']): r for r in read(directory / 'calibration-scores.json.gz')['rows']}
        diagnostic = {(r['image'], r['anchor']): r for r in cohort['proposals'] if r['partition'] == 'calibration'}
        need(set(candidates) == set(diagnostic) and len(candidates) == 12, 'Residual calibration population differs')
        ranking = [{'image': image, 'prediction_id': f'one2many/A{anchor}', 'margin': row['margin'],
            'detector_score': scored[(image, anchor)]['detector_confidence'],
            'isolated_usefulness': diagnostic[(image, anchor)]['proposed_incremental_usefulness_label'],
            'gained_in_isolation': diagnostic[(image, anchor)]['gained_reference_ids']}
            for (image, anchor), row in sorted(candidates.items(), key=lambda pair: (-pair[1]['margin'], pair[0]))]
        dev = result['arms'][arm]
        development = {'status': dev['status'], 'new_measurement': dev['new_development_measurement'],
            'images_scored': result['work']['development_images_scored_by_arm'][arm]}
        if dev['new_development_measurement']:
            development.update(measurement=compact_measurement(dev['measurements']['r116']),
                reference_views_identical=dev['measurements']['r116'] == dev['measurements']['r111'],
                changes=dev['changes']['r116'], added_outputs=dev['added_outputs'])
        else:
            need(development['images_scored'] == 0 and policy['threshold_logit'] is None,
                 'Abstention must remain unevaluated on development')
        arms[arm] = {'label': 'A · Residual original' if arm == ARMS[0] else 'B · Residual usefulness',
            'role': summary['role'], 'fit_examples': summary['fit_examples'], 'class_counts': summary['class_counts'],
            'fit_photo_inventory': summary['fit_photo_inventory'],
            'contributing_photographs': summary['contributing_fit_photographs'],
            'positive_photographs': summary['positive_fit_photographs'], 'iterations': summary['fit_iterations'],
            'calibration_status': policy['status'], 'fixed_threshold': policy['threshold_logit'],
            'baseline': baseline, 'trials': trials, 'chosen_index': chosen, 'ranking': ranking,
            'features': model['feature_spec']['names'], 'coefficients': model['coef'],
            'score_meaning': model['score_meaning'], 'development': development}
    additions, extras, misses, historical_comparison = [], [], [], None
    primary = result['arms']['residual_usefulness']
    if primary['new_development_measurement']:
        old_delta, new_delta = historical['changes']['r116'], primary['changes']['r116']
        need(not old_delta['lost'] and not new_delta['lost'], 'Historical identity comparison needs preserved primary references')
        old_m = historical['measurements']['r116']['selector']['detection']
        new_m = primary['measurements']['r116']['detection']
        historical_comparison = {'additional_misses': new_m['fn'] - old_m['fn'],
            'additional_extras': new_m['fp'] - old_m['fp'],
            'endpoint_availability_change': new_m['returned_endpoints'] - old_m['returned_endpoints'],
            'gained_relative_to_r142': sorted(set(new_delta['gained']) - set(old_delta['gained'])),
            'lost_relative_to_r142': sorted(set(old_delta['gained']) - set(new_delta['gained'])),
            'shared_recoveries': sorted(set(old_delta['gained']) & set(new_delta['gained']))}
        dev_dir = args.dev / 'residual_usefulness'
        details = read(dev_dir / 'details.json.gz')['r116']['evaluation']
        predictions = read(dev_dir / 'predictions.json.gz')['images']
        scores = {(r['image'], r['prediction_id']): r for r in read(dev_dir / 'scores.json.gz')['rows']}
        owners = {(r['image'], r['anchor']): r['reference_id'] for r in details['cases'] if r['detected']}
        unmatched = {(r['image'], r['anchor']): r for r in details['unmatched']}
        gained = set(primary['changes']['r116']['gained'])
        for image, frame in sorted(predictions.items()):
            for row in frame['added']:
                key = (image, row['prediction_id'])
                owner = owners.get(key)
                additions.append({'image': image, 'prediction_id': row['prediction_id'],
                    'reference_id': owner, 'margin': row['margin'],
                    'detector_score': scores[key]['detector_confidence'],
                    'outcome': 'Recovered front' if owner in gained else
                        'Existing match reassigned' if owner is not None else 'Unmatched extra'})
        for image, identity in primary['changes']['r116']['new_extra_prediction_ids']:
            record = unmatched[(image, identity)]
            extras.append({'image': image, 'prediction_id': identity, 'category': record['category'],
                'source': 'Preserved primary; match owner changed' if identity.startswith('one2one/') else 'Added alternate'})
        misses = [{'reference_id': r['reference_id'], 'image': r['image']} for r in details['cases'] if not r['detected']]
        need(len(additions) == primary['added_outputs'] and
             len(misses) == primary['measurements']['r116']['detection']['fn'], 'Development case census differs')
    extension = [{'image': r['image'], 'prediction_id': r['prediction_id'],
                  'category': r['incremental_category'], 'reference_ids': r['eligible_reference_ids']}
                 for r in cohort['additional_B_negatives']]
    return {'schema': 'r143-compact-report-v1', 'primary_arm': 'residual_usefulness', 'arms': arms,
        'work': {'helper_fits': seal['work']['actual_helper_fit_calls'], 'new_detector_forwards': 0,
                 'development_images_scored_by_arm': result['work']['development_images_scored_by_arm']},
        'historical': {'r139_primary': compact_measurement(historical['measurements']['r116']['one2one']),
                       'r142_selector': compact_measurement(historical['measurements']['r116']['selector'])},
        'additions': additions, 'new_extras': extras, 'remaining_misses': misses, 'extension_negatives': extension,
        'r142_comparison': historical_comparison,
        'limits': protocol['development']['limits'],
        'repository_url': 'https://github.com/Siuuuers/dl', 'parent_pr_url': 'https://github.com/Siuuuers/dl/pull/221',
        'sources': {'protocol': sha(args.protocol), 'implementation': seal['implementation_sha256'],
            'sealed_fit': sha(args.fit / 'sealed-fit.json'), 'cohort': sha(args.fit / 'cohort.json.gz'),
            'development_results': sha(args.dev / 'results.json'),
            'historical_r142_results': sha(args.r142 / 'dev/results.json')},
        'validation_scope': 'Interactive controls and displayed values can be checked with Node; native browser layout is not verified.'}


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>R143 · What makes an addition useful?</title><style>
:root{color-scheme:light;--paper:#f6f8f7;--ink:#19332f;--muted:#60706b;--line:#d9e2de;--accent:#176b57;--soft:#e7f3ed;--warn:#9c5630;--warm:#fff0e5}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.6 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:1010px;margin:auto;padding:42px 24px 70px}header{padding:0 0 25px;border-bottom:1px solid var(--line)}h1{font:normal clamp(2.1rem,5vw,3.6rem)/1.12 Georgia,serif;letter-spacing:-.035em;max-width:760px;margin:15px 0 20px}h2{font:normal 1.8rem/1.25 Georgia,serif;margin:0 0 14px}h3{font-size:1rem;margin:18px 0 8px}p{margin:10px 0 15px}.eyebrow{font-size:.74rem;font-weight:700;letter-spacing:.15em;text-transform:uppercase;color:var(--muted)}.lead{font-size:1.1rem;max-width:820px}.muted,.note,small{color:var(--muted)}.note{font-size:.88rem}.section{margin-top:34px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:22px 0}.card{background:white;border:1px solid var(--line);padding:17px 20px;border-radius:14px}.card strong{display:block;font-size:1.9rem;font-weight:500;line-height:1.3}.card span{font-size:.8rem;color:var(--muted)}.panel{background:white;border:1px solid var(--line);border-radius:16px;padding:22px}.callout{border-left:3px solid var(--accent);padding:2px 0 2px 17px}.warm{background:var(--warm);border-color:#edc5ab}.controls{display:flex;gap:9px;align-items:center;flex-wrap:wrap;margin:16px 0}label{font-size:.86rem;color:var(--muted)}select,button{font:inherit;border:1px solid var(--line);border-radius:9px;background:white;color:var(--ink);padding:10px 12px;min-height:44px;cursor:pointer}select{max-width:100%}button:hover,button:focus-visible,select:focus-visible{outline:2px solid #9bcdb7;outline-offset:2px}button:disabled{opacity:.4;cursor:default}.chosen{background:var(--accent);color:white;border-color:var(--accent)}.grid{display:grid;grid-template-columns:1.1fr 1fr;gap:20px}.table-wrap{overflow-x:auto;-webkit-overflow-scrolling:touch}table{width:100%;border-collapse:collapse;font-size:.86rem}th{font-size:.72rem;letter-spacing:.035em;color:var(--muted);font-weight:600;text-align:left}th,td{border-bottom:1px solid var(--line);padding:10px 9px;vertical-align:top}th:first-child,td:first-child{padding-left:0}.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}.active{background:var(--soft)}.tag{display:inline-block;font-size:.72rem;padding:3px 8px;border-radius:20px;background:#eef1ef;color:var(--muted);white-space:nowrap}.tag.good{background:var(--soft);color:var(--accent)}.tag.warn{background:var(--warm);color:var(--warn)}.formula{font:1.1rem/1.7 Georgia,serif;overflow-wrap:anywhere;padding:15px;background:var(--paper);border-radius:10px}.mono{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:.77rem;overflow-wrap:anywhere}.tight{margin:6px 0}.hidden{display:none}details{margin-top:16px}summary{cursor:pointer;padding:9px 0;color:var(--accent)}a{color:var(--accent);text-underline-offset:3px}ul{padding-left:21px}li{margin:7px 0}svg{width:100%;height:auto;background:var(--paper);border-radius:12px}svg text{font:12px system-ui,sans-serif;fill:var(--muted)}svg [data-trial]{cursor:pointer}.metric{font-size:1.35rem;font-variant-numeric:tabular-nums;color:var(--ink)}.trialbutton{font-size:.8rem;border:0;background:transparent;padding:4px;min-height:30px;text-decoration:underline;text-underline-offset:3px}.footer{margin-top:34px;padding-top:20px;border-top:1px solid var(--line);font-size:.85rem}.value-line{display:flex;gap:20px;flex-wrap:wrap}.value-line>div{min-width:90px}#trialCases{overflow-wrap:anywhere}.hashes{font-size:.75rem;word-break:break-all}.hashes div{margin:9px 0}@media(max-width:680px){main{padding:25px 16px 45px}.panel{padding:17px}.cards{gap:8px}.card{padding:13px 11px}.card strong{font-size:1.55rem}.grid{grid-template-columns:1fr}.controls select{flex:1;min-width:170px}.table-wrap{margin-right:-6px}.section{margin-top:29px}h2{font-size:1.6rem}th,td{padding:9px 7px}}
</style></head><body><main>
<header><div class="eyebrow">Cassette recognition · R143 · December 2026</div><h1>What makes an addition useful?</h1>
<p class="lead" id="headline"></p><p class="note" id="decision"></p>
<div class="cards"><div class="card"><span>Development misses · primary → B</span><strong id="misses"></strong></div><div class="card"><span>Development extras · primary → B</span><strong id="extras"></strong></div><div class="card"><span>New fits / detector forwards</span><strong id="work"></strong></div></div>
<p class="note">Fixed R139 checkpoint, eight unchanged features, two declared fitting cohorts. Primary treatment: B. A is an ablation. The development results did not choose a winner or a new threshold.</p></header>

<section class="section"><h2>A small change in supervision</h2><div class="grid"><div class="panel"><div class="table-wrap"><table><thead><tr><th>Fitting cohort</th><th class="num">Useful / positive</th><th class="num">Negative</th><th class="num">Total</th></tr></thead><tbody id="cohortRows"></tbody></table></div><p class="note">Both arms use 62 contributing photographs from the same 113-photo fitting inventory. The 14 positive examples occur in ten photographs. The 30 calibration photographs remain separate from helper fitting.</p></div><div class="panel"><p class="tight"><strong>A</strong> retains the original R142 labels after removing proposals that conflict with the protected primary output.</p><p class="tight"><strong>B</strong> retains all 115 A examples and adds six unambiguous, adequate duplicate proposals as negatives for <em>unnecessary admission</em>.</p><p class="note">These six negatives do not mean “no cassette is visible.” One metric-useful proposal with multiple eligible owners remains excluded from both fits.</p></div></div>
<details><summary>Inspect the six added negative examples</summary><div class="table-wrap"><table><thead><tr><th>Photograph / proposal</th><th>Isolated outcome</th><th>Eligible reference</th></tr></thead><tbody id="extensionRows"></tbody></table></div></details></section>

<section class="section"><h2>Calibration: inspect every recorded threshold</h2><p class="note">These controls browse saved measurements on 30 TRAIN calibration photographs. They do not run a model, change a deployment setting, or select a threshold using development outcomes.</p><div class="panel">
<div class="controls"><label for="armSelect">Arm</label><select id="armSelect"><option value="residual_usefulness">B · Residual usefulness</option><option value="residual_original">A · Residual original</option></select><span class="tag" id="fixedStatus"></span></div>
<p id="armSummary" class="note"></p><div class="controls"><label for="trialSelect">Recorded trial</label><select id="trialSelect"></select><button id="previous" aria-label="Previous recorded trial">←</button><button id="next" aria-label="Next recorded trial">→</button><button id="chosen" class="chosen">Show fixed choice</button></div>
<div class="grid"><div><svg id="calPlot" viewBox="0 0 440 290" role="img" aria-label="Recorded calibration trials: extra outputs versus newly recovered fronts"></svg><p class="note">Each point is a recorded threshold, including abstention. Overlapping points can be selected individually in the menu or table.</p></div><div><div class="value-line"><div><label>Misses</label><div class="metric" id="trialMisses"></div></div><div><label>Total extras</label><div class="metric" id="trialExtras"></div></div><div><label>Recoveries</label><div class="metric" id="trialGains"></div></div></div><p class="mono" id="trialThreshold"></p><div id="trialGate"></div><p class="note" id="trialCases"></p><p class="note">A qualifying rule must recover at least one front, lose no previously detected reference, and add no extras. Rank qualifying thresholds by most recoveries, fewest extras, then highest threshold.</p></div></div>
<details><summary>Complete threshold ledger</summary><div class="table-wrap"><table><thead><tr><th>Trial / margin threshold</th><th class="num">Added</th><th class="num">Recovered</th><th class="num">Misses</th><th class="num">Extras</th><th>Gate</th></tr></thead><tbody id="trialRows"></tbody></table></div></details>
<details><summary>Ranking of all twelve eligible calibration proposals</summary><p class="note">“Useful alone” uses the calibration reference labels for diagnosis. It is not an input to the runtime selector and does not guarantee usefulness when several proposals are combined.</p><div class="table-wrap"><table><thead><tr><th>Photograph / proposal</th><th class="num">Helper margin</th><th class="num">Detector score</th><th>Useful alone</th></tr></thead><tbody id="rankingRows"></tbody></table></div></details></div></section>

<section class="section"><h2>Development: the fixed outcome</h2><div class="table-wrap"><table><thead><tr><th>Output policy</th><th>Evidence</th><th class="num">Misses</th><th class="num">Extras</th><th class="num">Pairs ≤ 5 px</th></tr></thead><tbody id="comparisonRows"></tbody></table></div><p class="note">Historical rows come from the published R142 evidence. A abstained on calibration and has no new development measurement. Its null policy returns the primary records by construction; those counts are not displayed as an executed A result.</p><div class="callout"><p id="countIdentity"></p><p class="note" id="cornerSummary"></p></div>
<div class="controls"><label for="caseView">B development cases</label><select id="caseView"><option value="additions">All added proposals</option><option value="extras">All new extra identities</option><option value="misses">All remaining misses</option></select></div><div class="table-wrap"><table><thead id="caseHead"></thead><tbody id="caseRows"></tbody></table></div><p class="note">A retained primary prediction can become an extra when an added prediction takes ownership of the same reference. The “new extra” table therefore distinguishes added alternate records from preserved primary records.</p></section>

<section class="section"><h2>The formula stays small</h2><div class="grid"><div class="panel"><p class="formula">u(b | P) = TP(P ∪ {b}) − TP(P)<br>g(b) = β₀ + Σⱼ βⱼ (xⱼ(b) − μⱼ) / σⱼ</p><p class="note">The isolated usefulness target uses TRAIN reference labels. The runtime margin uses eight label-free confidence and geometry features. Each arm fits its own scaler and coefficients with the same balanced, L2-regularized linear recipe. The margin is not an established probability.</p></div><div class="panel"><p><strong>Why admission cannot remove existing extras</strong></p><p class="formula">ΔFP = added predictions − ΔTP</p><p class="note">Under fixed old prediction records, scores, relative order and reference preferences, pure insertion cannot reduce the total extra count. The result excludes later removal, rescoring, fusion, suppression of old outputs or truncation. Matching ownership and corner outcomes can still change.</p></div></div><details><summary>Eight fitted coefficients for the selected arm</summary><div class="table-wrap"><table><thead><tr><th>Feature</th><th class="num">Standardized coefficient</th></tr></thead><tbody id="featureRows"></tbody></table></div></details></section>

<section class="section"><h2>What this result supports</h2><p id="interpretation"></p><ul id="limits"></ul><p class="note">R116 and R111 are two label views of the same predictions, not independent replications. Software audits establish reproducibility of the recorded calculation; recognition evidence still comes from the same reused photographs.</p></section>
<footer class="footer"><div class="controls"><a id="repositoryLink" href="https://github.com/Siuuuers/dl">Repository</a><a id="parentLink" href="https://github.com/Siuuuers/dl/pull/221">Previous study · PR #221</a><button id="download">Save report data</button></div><p class="note">Offline report. No image payloads or external scripts. Controls and values are audited separately; native browser layout is not verified.</p><details><summary>Evidence identities</summary><div id="hashes" class="hashes"></div></details></footer>
<noscript><p>This report uses JavaScript to display the embedded numerical evidence and recorded-trial controls.</p></noscript>
</main><script id="report-data" type="application/json">__PAYLOAD__</script><script id="report-code">
'use strict';
const D=JSON.parse(document.getElementById('report-data').textContent),$=id=>document.getElementById(id);
const esc=x=>String(x??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;').replaceAll("'",'&#39;');
const fmt=x=>x===null?'Abstention':Number(x).toFixed(6),state={arm:D.primary_arm,trialIndex:0,caseView:'additions'};
function paintPlot(a,index){
 const xMax=Math.max(1,...a.trials.map(t=>t.measurement.fp-a.baseline.fp)),yMax=Math.max(1,...a.trials.map(t=>t.gained.length)),x=v=>55+350*v/xMax,y=v=>235-180*v/yMax;
 let s='<line x1="55" y1="235" x2="405" y2="235" stroke="#b6c5bd"/><line x1="55" y1="55" x2="55" y2="235" stroke="#b6c5bd"/>';
 for(let v=0;v<=yMax;v++)s+=`<line x1="55" y1="${y(v)}" x2="405" y2="${y(v)}" stroke="#e0e7e2"/><text x="43" y="${y(v)+4}" text-anchor="end">${v}</text>`;
 for(let v=0;v<=xMax;v++)s+=`<text x="${x(v)}" y="255" text-anchor="middle">${v}</text>`;
 s+='<text x="230" y="280" text-anchor="middle">Additional extras</text><text x="55" y="30">Newly recovered fronts</text>';
 a.trials.forEach((t,i)=>{const cx=x(t.measurement.fp-a.baseline.fp),cy=y(t.gained.length);s+=`<g data-trial="${i}"><circle cx="${cx}" cy="${cy}" r="${i===index?8:5}" fill="${i===index?'#176b57':t.eligible?'#81b59f':'#b1bdb7'}" stroke="white" stroke-width="2"><title>${esc(fmt(t.threshold))}: ${t.gained.length} recoveries, ${t.measurement.fp-a.baseline.fp} added extras</title></circle></g>`;});
 $('calPlot').innerHTML=s;
}
function renderTrial(){
 const a=D.arms[state.arm],t=a.trials[state.trialIndex];
 $('trialSelect').value=String(state.trialIndex);$('trialMisses').textContent=String(t.measurement.fn);$('trialExtras').textContent=String(t.measurement.fp);$('trialGains').textContent=String(t.gained.length);
 $('trialThreshold').textContent=t.abstention?'No additions: null threshold':`Margin ≥ ${t.threshold}`;
 const passes=t.gained.length>0&&t.lost.length===0&&t.measurement.fp<=a.baseline.fp;
 $('trialGate').innerHTML=`<span class="tag ${passes?'good':t.abstention?'':'warn'}">${t.abstention?'Abstain · keep primary':passes?'Qualifies on calibration':'Fails calibration gate'}</span> ${state.trialIndex===a.chosen_index?'<span class="tag good">Fixed choice</span>':''}`;
 $('trialCases').textContent=`${t.added} added records · ${t.lost.length} lost references. Recovered: ${t.gained.length?t.gained.join(', '):'none'}.`;
 $('previous').disabled=state.trialIndex===0;$('next').disabled=state.trialIndex===a.trials.length-1;
 $('trialRows').innerHTML=a.trials.map((r,i)=>`<tr class="${i===state.trialIndex?'active':''}"><td><button class="trialbutton" data-trial="${i}">${i}: ${esc(fmt(r.threshold))}</button>${i===a.chosen_index?' <span class="tag">Fixed</span>':''}</td><td class="num">${r.added}</td><td class="num">${r.gained.length}</td><td class="num">${r.measurement.fn}</td><td class="num">${r.measurement.fp}</td><td>${r.abstention?'Abstain':r.eligible?'Pass':'Fail'}</td></tr>`).join('');
 paintPlot(a,state.trialIndex);
}
function showTrial(index){const a=D.arms[state.arm];state.trialIndex=Math.max(0,Math.min(a.trials.length-1,Number(index)));renderTrial();}
function showArm(arm){
 if(!Object.hasOwn(D.arms,arm))throw Error('Unknown report arm');state.arm=arm;const a=D.arms[arm];$('armSelect').value=arm;
 $('fixedStatus').textContent=a.calibration_status==='selected'?'One fixed calibration rule selected':'Calibration abstention';$('fixedStatus').className=`tag ${a.calibration_status==='selected'?'good':''}`;
 $('armSummary').textContent=`${a.label}: ${a.fit_examples} fitting examples (${a.class_counts['1']} positive, ${a.class_counts['0']} negative). ${a.iterations.join(', ')} optimizer iterations. Fixed threshold: ${fmt(a.fixed_threshold)}.`;
 $('trialSelect').innerHTML=a.trials.map((t,i)=>`<option value="${i}">${i}: ${esc(fmt(t.threshold))}${i===a.chosen_index?' · fixed choice':''}</option>`).join('');
 $('rankingRows').innerHTML=a.ranking.map(r=>`<tr><td><span class="mono">${esc(r.image)}<br>${esc(r.prediction_id)}</span></td><td class="num">${fmt(r.margin)}</td><td class="num">${r.detector_score.toFixed(4)}</td><td>${r.isolated_usefulness?'Yes':'No'}${r.gained_in_isolation.length?`<br><small>${esc(r.gained_in_isolation.join(', '))}</small>`:''}</td></tr>`).join('');
 $('featureRows').innerHTML=a.features.map((name,i)=>`<tr><td class="mono">${esc(name)}</td><td class="num">${a.coefficients[i].toFixed(6)}</td></tr>`).join('');
 showTrial(a.chosen_index);
}
function renderCases(){
 const view=state.caseView;$('caseView').value=view;
 if(view==='additions'){$('caseHead').innerHTML='<tr><th>Photograph / proposal</th><th>Outcome</th><th class="num">Margin</th></tr>';$('caseRows').innerHTML=D.additions.map(r=>`<tr><td class="mono">${esc(r.image)}<br>${esc(r.prediction_id)}</td><td>${esc(r.outcome)}${r.reference_id?`<br><small>${esc(r.reference_id)}</small>`:''}</td><td class="num">${fmt(r.margin)}</td></tr>`).join('');}
 else if(view==='extras'){$('caseHead').innerHTML='<tr><th>Photograph / prediction</th><th>Category</th><th>Source</th></tr>';$('caseRows').innerHTML=D.new_extras.map(r=>`<tr><td class="mono">${esc(r.image)}<br>${esc(r.prediction_id)}</td><td>${esc(r.category)}</td><td>${esc(r.source)}</td></tr>`).join('');}
 else{$('caseHead').innerHTML='<tr><th>Remaining missed reference</th><th>Status</th></tr>';$('caseRows').innerHTML=D.remaining_misses.map(r=>`<tr><td class="mono">${esc(r.reference_id)}</td><td>Still missed by fixed B policy</td></tr>`).join('');}
}
function initialize(){
 const base=D.historical.r139_primary,b=D.arms.residual_usefulness.development;
 $('work').textContent=`${D.work.helper_fits} / ${D.work.new_detector_forwards}`;
 if(b.new_measurement){const gain=b.changes.gained.length,extra=b.measurement.fp-base.fp;$('headline').textContent=`${gain} recoveries, ${extra} additional extras. The fixed B policy did not meet the joint improvement criterion.`;$('misses').textContent=`${base.fn} → ${b.measurement.fn}`;$('extras').textContent=`${base.fp} → ${b.measurement.fp}`;$('decision').textContent='Research result retained. Existing application settings remain in place.';$('countIdentity').textContent=`${b.added_outputs} added predictions − ${gain} new matches = ${extra} additional extras. No detected reference was lost relative to the R139 primary output.`;const c=b.changes.common_endpoints;$('cornerSummary').textContent=`All ${c.common_available.toLocaleString('en-US')} common endpoint errors are unchanged; ${c.availability_gained.length} endpoints gained and ${c.availability_lost.length} lost. Complete pairs: ${b.measurement.pair5}/${b.measurement.pair_total} within 5 px and ${b.measurement.pair10}/${b.measurement.pair_total} within 10 px. Empty-image outputs: ${b.measurement.empty_outputs}; invalid outputs: ${b.measurement.invalid_outputs}.`;const h=D.r142_comparison;$('interpretation').textContent=`Adding six duplicate negatives changes the calibration ranking enough for B to qualify where A abstains. That benefit does not carry into development. Relative to R142, B loses ${h.lost_relative_to_r142.join(', ')}, gains ${h.gained_relative_to_r142.join(', ')}, and retains ${h.shared_recoveries.join(', ')}. It has ${h.additional_misses} more miss and ${h.additional_extras} more extra, with ${Math.abs(h.endpoint_availability_change)} fewer available endpoints. These two fits do not establish that a larger classifier or further tuning will solve the problem.`;}
 else{$('headline').textContent='Both fixed calibration rules abstained. Development scoring was skipped.';$('misses').textContent='Not evaluated';$('extras').textContent='Not evaluated';$('decision').textContent='The null policy preserves primary output by construction.';$('countIdentity').textContent='No new development measurement was performed.';$('cornerSummary').textContent='No new corner measurement was performed.';$('interpretation').textContent='The declared calibration requirement was not met. This study stops without development threshold tuning.';}
 $('cohortRows').innerHTML=Object.values(D.arms).map(a=>`<tr><td>${esc(a.label)}</td><td class="num">${a.class_counts['1']}</td><td class="num">${a.class_counts['0']}</td><td class="num">${a.fit_examples}</td></tr>`).join('');
 $('extensionRows').innerHTML=D.extension_negatives.map(r=>`<tr><td class="mono">${esc(r.image)}<br>${esc(r.prediction_id)}</td><td>${r.category==='redundant_match_reassignment'?'Existing match owner changes':'Adequate, unmatched duplicate'}</td><td class="mono">${esc(r.reference_ids.join(', '))}</td></tr>`).join('');
 let comparison='';for(const [label,value] of [['R139 primary',D.historical.r139_primary],['R142 selector',D.historical.r142_selector]])comparison+=`<tr><td>${label}</td><td><span class="tag">Previously measured</span></td><td class="num">${value.fn}</td><td class="num">${value.fp}</td><td class="num">${value.pair5}/${value.pair_total}</td></tr>`;
 for(const arm of ['residual_original','residual_usefulness']){const a=D.arms[arm],d=a.development;comparison+=`<tr><td>${esc(a.label)}</td><td><span class="tag ${d.new_measurement?'good':''}">${d.new_measurement?'New fixed evaluation':'Skipped · abstention'}</span></td><td class="num">${d.new_measurement?d.measurement.fn:'—'}</td><td class="num">${d.new_measurement?d.measurement.fp:'—'}</td><td class="num">${d.new_measurement?`${d.measurement.pair5}/${d.measurement.pair_total}`:'—'}</td></tr>`;}$('comparisonRows').innerHTML=comparison;
 $('limits').innerHTML=D.limits.map(v=>`<li>${esc(v)}</li>`).join('');$('repositoryLink').href=D.repository_url;$('parentLink').href=D.parent_pr_url;$('hashes').innerHTML=Object.entries(D.sources).map(([k,v])=>`<div><strong>${esc(k)}</strong><br>${esc(v)}</div>`).join('');
 showArm(D.primary_arm);renderCases();
}
$('armSelect').addEventListener('change',()=>showArm($('armSelect').value));$('trialSelect').addEventListener('change',()=>showTrial($('trialSelect').value));$('previous').addEventListener('click',()=>showTrial(state.trialIndex-1));$('next').addEventListener('click',()=>showTrial(state.trialIndex+1));$('chosen').addEventListener('click',()=>showTrial(D.arms[state.arm].chosen_index));
for(const id of ['calPlot','trialRows'])$(id).addEventListener('click',event=>{const item=event.target.closest('[data-trial]');if(item)showTrial(item.getAttribute('data-trial'));});
$('caseView').addEventListener('change',()=>{state.caseView=$('caseView').value;renderCases();});
$('download').addEventListener('click',()=>{const blob=new Blob([JSON.stringify(D,null,2)+'\n'],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='cassette-residual-selector-r143-data.json';a.click();URL.revokeObjectURL(url);});
window.R143Report={getState:()=>({...state}),showArm,showTrial};initialize();
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--dev', type=Path, required=True)
    parser.add_argument('--r142', type=Path, default=ROOT / 'docs/thesis/evidence/head-selector-r142')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    need(not args.output.exists(), 'Existing report preserved; choose a fresh output path')
    data = build_payload(args)
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    rendered = HTML.replace('__PAYLOAD__', payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered)
    manifest = {'schema': 'r143-compact-report-manifest-v1', 'report': args.output.name,
        'bytes': args.output.stat().st_size, 'sha256': sha(args.output), 'generator_sha256': sha(__file__),
        'input_sha256': data['sources'], 'arms': list(ARMS),
        'calibration_trials_including_abstention': {a: len(data['arms'][a]['trials']) for a in ARMS},
        'case_counts': {'additions': len(data['additions']), 'new_extras': len(data['new_extras']),
                        'remaining_misses': len(data['remaining_misses'])},
        'new_model_fit_or_inference_calls': 0, 'native_browser_rendering_verified': False}
    manifest_path = args.output.with_suffix('.manifest.json')
    need(not manifest_path.exists(), 'Existing report manifest preserved')
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
