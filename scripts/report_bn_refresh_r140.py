#!/usr/bin/env python3
"""Build a standalone R140 report from completed measured evidence; stdlib only.

Original PNG bytes are embedded unchanged. SVG viewports and overlays are display
layers, never newly rasterized source images. No project/model imports are used.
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
import struct

PIN = '88ff5f2c3df5a8a236be558d48700dcacebc3c60'
SOURCE_COMMIT = 'bec1bc623b3f91f360e3eb2c011f834c781df070'
INPUT_MANIFEST_SHA = 'cab626ddb7aae40f79e4b5273de433a37200a9b56a36b7f055af5c46e852d7de'
REQUIRED = ('results.json', 'details.json.gz', 'common-corners.json.gz',
            'baseline-predictions.json.gz', 'candidate-predictions.json.gz',
            'plan.json', 'candidate-seal.json', 'baseline-parity.json')


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def esc(value):
    return html.escape(str(value), quote=True)


def num(value, places=3):
    return 'Unavailable' if value is None else f'{value:,.{places}f}'


def delta(value):
    return f'{value:+,}' if value else '0'


def table(headers, rows, caption=None):
    head = ''.join('<th scope="col">' + esc(v) + '</th>' for v in headers)
    body = ''.join('<tr>' + ''.join('<td>' + esc(v) + '</td>' for v in row) + '</tr>' for row in rows)
    cap = '<caption>' + esc(caption) + '</caption>' if caption else ''
    return '<div class="table-wrap"><table>' + cap + '<thead><tr>' + head + '</tr></thead><tbody>' + body + '</tbody></table></div>'


def ids_table(ids, heading):
    if not ids:
        return '<p class="muted">' + esc(heading) + ': none.</p>'
    return '<details><summary>' + esc(heading) + ' (' + str(len(ids)) + ')</summary>' + table(['Endpoint identity'], [[i] for i in ids]) + '</details>'


def parse_reference(data, image):
    result = []
    for index, line in enumerate(data.decode('utf-8').splitlines()):
        if not line.strip():
            continue
        row = [float(x) for x in line.split()]
        need(len(row) == 11 and all(math.isfinite(x) for x in row), 'Invalid reference row: ' + image)
        _, cx, cy, width, height, x1, y1, v1, x2, y2, v2 = row
        result.append({'id': f'{image}/R{len(result)+1:03}',
                       'bbox_xyxy': [(cx-width/2)*1280, (cy-height/2)*720, (cx+width/2)*1280, (cy+height/2)*720],
                       'keypoints': [[x1*1280, y1*720, int(v1)], [x2*1280, y2*720, int(v2)]]})
    return result


def case_state(case, role_predictions):
    if not case['detected']:
        return 'Missed'
    p = role_predictions[case['image']]['predictions'][case['prediction_index']]
    return f"Matched A{case['anchor']} · score {p['confidence']:.4f}"


def render(args):
    execution, staged = args.execution.resolve(), args.staged.resolve()
    need(not args.output.exists(), 'Output already exists; preserve the earlier report.')
    receipt = read(execution / 'receipt.json')
    need(receipt['status'] == 'completed' and receipt['failure'] is None, 'Execution has not completed successfully.')
    need(receipt['optimizer_updates'] == receipt['backward_calls'] == 0, 'Unexpected optimization.')
    for name in REQUIRED:
        need(sha((execution / name).read_bytes()) == receipt['output_sha256'][name], 'Receipt mismatch: ' + name)
    source = {name: read(execution / name) for name in REQUIRED}
    result, details, plan = source['results.json'], source['details.json.gz'], source['plan.json']
    seal = source['candidate-seal.json']
    need(plan['parent_commit'] == PIN, 'Unexpected frozen source commit.')
    need(seal['candidate_dev_forwards_so_far'] == 0 and not seal['reference_labels_read_by_runner'], 'Candidate seal differs.')
    need(source['baseline-parity.json']['passed'], 'Baseline parity did not pass.')
    need(len(source['baseline-parity.json']['images']) == 20, 'Incomplete baseline parity.')
    need(result['images'] == 20 and result['fronts'] == 666, 'Unexpected evaluation population.')
    need(result['application_promotion'] is False and result['reused_development_only'], 'Unexpected reporting scope.')
    need(sha((staged / 'input-manifest.json').read_bytes()) == INPUT_MANIFEST_SHA, 'Staged input manifest differs.')
    manifest = read(staged / 'input-manifest.json')
    need(manifest['source_commit'] == SOURCE_COMMIT, 'Image source tree differs.')
    records = {r['id']: r for r in manifest['records'] if r['split'] == 'val'}
    need(len(records) == 20, 'Incomplete staged DEV inventory.')
    predictions = {role: source[role + '-predictions.json.gz'] for role in ('baseline', 'candidate')}
    cases = {role: {c['reference_id']: c for c in details[role]['cases']} for role in ('baseline', 'candidate')}
    need(len(cases['baseline']) == len(cases['candidate']) == 666 and cases['baseline'].keys() == cases['candidate'].keys(), 'Reference case membership differs.')
    gold = {}
    for image, row in sorted(records.items()):
        label = (staged / row['label']).read_bytes()
        need(sha(label) == row['label_sha256'], 'Reference label differs: ' + image)
        gold[image] = parse_reference(label, image)
        for role in predictions:
            need(image in predictions[role], 'Image missing from predictions: ' + image)
            p = predictions[role][image]
            need(len(p['predictions']) == len(p['final_anchor_ids']), 'Prediction-anchor alignment differs.')
    need(sum(map(len, gold.values())) == 666, 'Reference census differs.')
    derived = {'gained': sorted(k for k in cases['baseline'] if not cases['baseline'][k]['detected'] and cases['candidate'][k]['detected']),
               'lost': sorted(k for k in cases['baseline'] if cases['baseline'][k]['detected'] and not cases['candidate'][k]['detected'])}
    for name in ('gained', 'lost'):
        need(derived[name] == result['changes'][name], 'Detection-change ledger differs: ' + name)
    for threshold in (5, 10):
        k = 'within' + str(threshold)
        for name, old_value, new_value in (('gained', False, True), ('lost', True, False)):
            derived_pairs = sorted(i for i in cases['baseline'] if cases['baseline'][i][k] == old_value and cases['candidate'][i][k] == new_value)
            need(derived_pairs == result['changes']['pair_changes'][str(threshold)][name], 'Pair-change ledger differs.')
    measurements = result['measurements']
    for role in ('baseline', 'candidate'):
        need(sum(c['detected'] for c in cases[role].values()) == measurements[role]['detection']['tp'], 'Matched-front count differs.')
        need(sum(not c['detected'] for c in cases[role].values()) == measurements[role]['detection']['fn'], 'Miss count differs.')
        need(len(details[role]['unmatched']) == measurements[role]['detection']['fp'], 'Extra-output count differs.')
        need(measurements[role]['pairs']['eligible'] == 583, 'Complete-pair denominator differs.')
    baseline, candidate = (measurements[r]['detection'] for r in ('baseline', 'candidate'))
    df, de = candidate['fn'] - baseline['fn'], candidate['fp'] - baseline['fp']
    success = df <= 0 and de <= 0 and (df < 0 or de < 0)
    if success:
        tone, headline = 'positive', 'Fewer errors in this development comparison'
        conclusion = 'The fixed refresh met the declared miss-and-extra improvement rule. The corner results below remain separate tradeoffs; the model was not automatically promoted.'
    elif df >= 0 and de >= 0 and (df > 0 or de > 0):
        tone, headline = 'adverse', 'The statistics refresh worsened the error counts'
        conclusion = 'This candidate did not improve the joint miss-and-extra result. Keep the unchanged baseline and retain this adverse result as evidence.'
    elif df == 0 and de == 0:
        tone, headline = 'neutral', 'No change in the miss and extra totals'
        conclusion = 'The fixed refresh did not meet the declared improvement rule. The full gained-and-lost identity ledger below shows any changes hidden by equal totals.'
    else:
        tone, headline = 'mixed', 'The refresh traded misses against extras'
        conclusion = 'One error count improved while the other worsened. This candidate did not meet the declared joint improvement rule. Keep the existing baseline.'

    count_rows = []
    for label, key in [('Correctly matched fronts', 'tp'), ('Missed fronts', 'fn'), ('Total extras', 'fp'),
                       ('Duplicate extras', 'duplicate_fp'), ('Other extras', 'other_fp')]:
        count_rows.append([label, baseline[key], candidate[key], delta(candidate[key]-baseline[key])])
    count_rows.append(['Outputs on the 3 empty images', measurements['baseline']['empty_image_outputs'], measurements['candidate']['empty_image_outputs'],
                       delta(measurements['candidate']['empty_image_outputs']-measurements['baseline']['empty_image_outputs'])])

    change_rows = []
    for name, title in (('gained', 'Recovered front'), ('lost', 'Lost detection')):
        for identity in derived[name]:
            old, new = cases['baseline'][identity], cases['candidate'][identity]
            target = gold[old['image']][old['reference_index']]
            change_rows.append([title, identity, sum(p[2] == 2 for p in target['keypoints']),
                                case_state(old, predictions['baseline']), case_state(new, predictions['candidate'])])
    change_markup = table(['Change', 'Reference identity', 'Known corners', 'Baseline', 'Refreshed statistics'], change_rows) if change_rows else '<p>No detection identities were gained or lost.</p>'
    groups = []
    for n in (2, 1, 0):
        a, b = (measurements[r]['known_corner_groups'][str(n)] for r in ('baseline', 'candidate'))
        groups.append([f'{n} known corners', a['fronts'], a['matched'], b['matched'], delta(b['matched']-a['matched'])])
    corner_rows = []
    for label, key in [('Complete reference opportunities', 'eligible'),
                       ('Complete pairs within 5 px', 'within5'), ('Complete pairs within 10 px', 'within10')]:
        a, b = (measurements[r]['pairs'][key] for r in ('baseline', 'candidate'))
        corner_rows.append([label, a, b, delta(b-a)])
    common = result['common_corners']
    need(len(source['common-corners.json.gz']) == common['common_available'], 'Common-endpoint row count differs.')
    endpoint_rows = [['Available annotated corners', common['baseline_available'], common['candidate_available']],
                     ['Corners available in both outputs', common['common_available'], common['common_available']]]
    for label, key in [('Median error on the same corners (px)', 'median_px'), ('Mean error on the same corners (px)', 'mean_px'), ('95th percentile on the same corners (px)', 'p95_px')]:
        endpoint_rows.append([label, num(common['baseline_common'][key]), num(common['candidate_common'][key])])
    pair_markup = ''
    for threshold in (5, 10):
        pair = result['changes']['pair_changes'][str(threshold)]
        rows = [[f'Gained {threshold}-px pair', i] for i in pair['gained']] + [[f'Lost {threshold}-px pair', i] for i in pair['lost']]
        pair_markup += '<details><summary>' + f'All {threshold}-pixel pair changes · {len(pair["gained"])} gained, {len(pair["lost"])} lost' + '</summary>'
        pair_markup += table(['Change', 'Reference identity'], rows) if rows else '<p>No pair membership changed.</p>'
        pair_markup += '</details>'

    image_rows = []
    for image in sorted(records):
        a, b = (details[r]['per_image'][image] for r in ('baseline', 'candidate'))
        image_rows.append([image, a['gold_count'], a['fn'], b['fn'], a['fp'], b['fp']])
    extra_rows = []
    for role in ('baseline', 'candidate'):
        for row in sorted(details[role]['unmatched'], key=lambda r: (r['image'], r['anchor'])):
            p = row['prediction']
            extra_rows.append(['Baseline' if role == 'baseline' else 'Refreshed', row['image'], 'A'+str(row['anchor']),
                               row['category'], num(p['confidence'], 4), ', '.join(num(v, 2) for v in p['bbox_xyxy'])])
    persistent = sorted(k for k in cases['baseline'] if not cases['baseline'][k]['detected'] and not cases['candidate'][k]['detected'])
    candidate_misses = sorted(k for k in cases['candidate'] if not cases['candidate'][k]['detected'])
    selected = [(k, 'Recovered front') for k in derived['gained'][:3]] + [(k, 'Lost detection') for k in derived['lost'][:3]] + [(k, 'Missed by both') for k in persistent[:2]]
    embedded, examples = {}, []
    for identity, kind in selected:
        old, new = cases['baseline'][identity], cases['candidate'][identity]
        image = old['image']
        if image not in embedded:
            source_bytes = (staged / records[image]['image']).read_bytes()
            need(sha(source_bytes) == records[image]['image_sha256'], 'Original PNG differs: ' + image)
            need(source_bytes[:8] == b'\x89PNG\r\n\x1a\n' and struct.unpack('>II', source_bytes[16:24]) == (1280, 720), 'PNG dimensions differ.')
            embedded[image] = {'png': 'data:image/png;base64,' + base64.b64encode(source_bytes).decode(),
                               'sha256': sha(source_bytes), 'reference': gold[image],
                               'predictions': {r: predictions[r][image]['predictions'] for r in predictions},
                               'anchors': {r: predictions[r][image]['final_anchor_ids'] for r in predictions},
                               'extras': {r: sorted(x['prediction_index'] for x in details[r]['unmatched'] if x['image'] == image) for r in predictions}}
        target = gold[image][old['reference_index']]
        examples.append({'id': identity, 'image': image, 'kind': kind, 'target': target,
                         'baseline': {'status': case_state(old, predictions['baseline']), 'prediction_index': old['prediction_index']},
                         'candidate': {'status': case_state(new, predictions['candidate']), 'prediction_index': new['prediction_index']}})
    example_markup = ''.join('<article class="case" data-case="'+str(i)+'"><header><span class="tag">'+esc(x['kind'])+'</span><h3>'+esc(x['id'])+'</h3></header><p class="case-status"><b>Baseline:</b> '+esc(x['baseline']['status'])+'<br><b>Refreshed:</b> '+esc(x['candidate']['status'])+'</p><div class="view-controls" role="group" aria-label="Image overlay"><button data-mode="original">Original</button><button data-mode="reference">Reference</button><button data-mode="baseline">Baseline</button><button data-mode="candidate" aria-pressed="true">Candidate</button><button class="context" data-context="true">Full image</button></div><div class="viewer"></div><p class="view-note" aria-live="polite"></p></article>' for i,x in enumerate(examples))
    if not examples:
        example_markup = '<p>No cases meet the fixed illustration rule. All measured outcomes remain in the tables.</p>'
    public_sources = {name: receipt['output_sha256'][name] for name in REQUIRED}
    provenance = {'frozen_protocol_commit': PIN, 'image_source_commit': SOURCE_COMMIT,
                  'staged_manifest_sha256': INPUT_MANIFEST_SHA, 'source_files_sha256': public_sources,
                  'selected_case_rule': 'First 3 sorted gains, first 3 sorted losses, first 2 sorted fronts missed by both; no substitutions.',
                  'selected_cases': [x['id'] for x in examples],
                  'embedded_original_png_sha256': {k: v['sha256'] for k,v in embedded.items()},
                  'original_png_bytes_unchanged': True, 'svg_overlay_coordinates': 'original 1280-by-720 pixels'}
    payload = {'images': embedded, 'examples': examples, 'download': {'results': result, 'common_endpoint_rows': source['common-corners.json.gz'], 'provenance': provenance}}
    json_payload = json.dumps(payload, ensure_ascii=True, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    phase_counts = {phase: sum(c['phase'] == phase for c in receipt['forward_calls']) for phase in ('baseline', 'calibration', 'candidate')}
    need(phase_counts == {'baseline': 20, 'calibration': 36, 'candidate': 20}, 'Execution work ledger differs.')
    source_url = 'https://github.com/Siuuuers/dl/blob/' + PIN + '/docs/thesis/evidence/normalization-refresh-r140/protocol.json'
    content = TEMPLATE
    substitutions = {'TITLE': esc(headline), 'TONE': esc(tone), 'CONCLUSION': esc(conclusion),
                     'DATE': esc(plan['protocol']['date']), 'MISS_BEFORE': str(baseline['fn']), 'MISS_AFTER': str(candidate['fn']),
                     'EXTRA_BEFORE': str(baseline['fp']), 'EXTRA_AFTER': str(candidate['fp']),
                     'GAIN_COUNT': str(len(derived['gained'])), 'LOSS_COUNT': str(len(derived['lost'])),
                     'GAIN_NOUN': 'front' if len(derived['gained']) == 1 else 'fronts',
                     'LOSS_NOUN': 'detection' if len(derived['lost']) == 1 else 'detections',
                     'PRIMARY_TABLE': table(['Measurement', 'Baseline', 'Refreshed statistics', 'Change'], count_rows),
                     'CHANGE_TABLE': change_markup, 'GROUP_TABLE': table(['Reference group', 'Fronts', 'Baseline matched', 'Refreshed matched', 'Change'], groups),
                     'CORNER_TABLE': table(['Measurement', 'Baseline', 'Refreshed statistics', 'Change'], corner_rows),
                     'ENDPOINT_TABLE': table(['Measurement', 'Baseline', 'Refreshed statistics'], endpoint_rows),
                     'COMMON_COUNT': str(common['common_available']), 'PAIR_CHANGES': pair_markup,
                     'ENDPOINT_CHANGES': ids_table(common['availability_gained'], 'Newly available annotated corners') + ids_table(common['availability_lost'], 'No longer available annotated corners'),
                     'IMAGE_TABLE': table(['Image', 'Fronts', 'Baseline misses', 'Refreshed misses', 'Baseline extras', 'Refreshed extras'], image_rows),
                     'EXTRA_TABLE': table(['Output', 'Image', 'Anchor', 'Category', 'Score', 'Box x1, y1, x2, y2'], extra_rows),
                     'MISS_TABLE': table(['Reference identity', 'Status'], [[i, 'Newly lost' if i in derived['lost'] else 'Missed by both'] for i in candidate_misses]),
                     'EXAMPLES': example_markup, 'PAYLOAD': json_payload, 'PROTOCOL_URL': esc(source_url),
                     'PROVENANCE_TABLE': table(['Evidence file', 'SHA-256'], [[k,v] for k,v in public_sources.items()]),
                     'ELAPSED': num(receipt['elapsed_seconds']/60, 2), 'BASELINE_PAIR5': str(measurements['baseline']['pairs']['within5']),
                     'CANDIDATE_PAIR5': str(measurements['candidate']['pairs']['within5']),
                     'PAIR5_DELTA': delta(measurements['candidate']['pairs']['within5']-measurements['baseline']['pairs']['within5'])}
    for key, value in substitutions.items():
        content = content.replace('@@'+key+'@@', value)
    need('@@' not in content, 'Unresolved report template marker.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        handle.write(content)
    record = {**provenance, 'report_sha256': sha(args.output.read_bytes()), 'report_bytes': args.output.stat().st_size,
              'generator_sha256': sha(Path(__file__).read_bytes()), 'primary_success': success,
              'changes': derived, 'case_count': len(examples), 'original_image_count': len(embedded),
              'native_browser_rendering_verified': False}
    audit_path = args.output.with_suffix('.manifest.json')
    with audit_path.open('x', encoding='utf-8') as handle:
        json.dump(record, handle, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'report': str(args.output), 'manifest': str(audit_path), 'bytes': record['report_bytes'], 'sha256': record['report_sha256'], 'case_count':len(examples), 'primary_success': success}))


TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; connect-src 'none'">
<title>R140 · A fixed BatchNorm statistics experiment</title>
<style>
:root{color-scheme:light;--ink:#172a32;--muted:#53656d;--line:#dce3e5;--paper:#fff;--bg:#f5f7f6;--accent:#286c77;--red:#9e3744;--green:#216751}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:1080px;margin:auto;padding:48px 28px 80px}h1,h2,h3,p{margin-top:0}h1{font-size:clamp(28px,4.4vw,46px);line-height:1.16;letter-spacing:-.035em;max-width:850px;margin-bottom:20px}h2{font-size:25px;line-height:1.25;margin-bottom:15px;letter-spacing:-.02em}h3{font-size:19px;line-height:1.4;margin:8px 0 12px}p{margin-bottom:16px}.eyebrow{font-size:14px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--accent);margin-bottom:14px}.lead{font-size:18px;max-width:850px;color:var(--muted)}a{color:#185a74;text-underline-offset:3px;overflow-wrap:anywhere}a:focus-visible,button:focus-visible,summary:focus-visible{outline:3px solid #c28425;outline-offset:3px}section{margin-top:36px;padding:28px;background:var(--paper);border:1px solid var(--line);border-radius:16px}.hero{padding:0;background:transparent;border:none;margin-top:0}.decision{padding:18px 22px;border-left:4px solid var(--accent);background:#e9f0f1;border-radius:0 9px 9px 0}.decision.adverse{border-color:var(--red);background:#faecec}.decision.positive{border-color:var(--green);background:#eaf4ef}.decision.mixed{border-color:#906416;background:#f8f1e4}.decision p{margin:0}.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:24px 0}.stat{border:1px solid var(--line);border-radius:12px;background:white;padding:17px 18px}.stat span{display:block;color:var(--muted);font-size:14px}.stat strong{font-size:30px;letter-spacing:-.03em;font-weight:650;line-height:1.3}.stat small{display:block;font-size:14px;color:var(--muted)}.table-wrap{max-width:100%;overflow-x:auto;border:1px solid var(--line);border-radius:9px;margin:16px 0}table{border-collapse:collapse;width:100%;font-size:15px;line-height:1.5}th,td{text-align:left;padding:11px 13px;border-bottom:1px solid var(--line);vertical-align:top}th{background:#edf2f2;color:#354f58;font-weight:650;white-space:nowrap}tbody tr:last-child td{border-bottom:0}tbody tr:nth-child(even){background:#fafbfb}td{font-variant-numeric:tabular-nums}caption{text-align:left;padding:12px;font-weight:600}.muted,.note{color:var(--muted)}.note{font-size:14px}.section-intro{max-width:880px}details{border-top:1px solid var(--line);padding:14px 0}summary{cursor:pointer;font-size:15px;font-weight:650}details .table-wrap{margin-bottom:4px}.case{border:1px solid var(--line);border-radius:12px;padding:20px;margin:22px 0;background:#fbfcfc;overflow:hidden}.case:last-child{margin-bottom:0}.tag{font-size:14px;font-weight:650;color:var(--accent)}.case-status{font-size:15px;color:var(--muted)}.view-controls{display:flex;gap:7px;flex-wrap:wrap;margin:14px 0}button{appearance:none;border:1px solid #b9c9cf;background:#fff;color:#23434f;font:600 14px/1.25 system-ui,sans-serif;border-radius:7px;padding:10px 12px;min-height:40px;cursor:pointer}button[aria-pressed="true"]{background:#244e5b;color:white;border-color:#244e5b}.context{margin-left:auto}.viewer{background:#152026;border-radius:8px;overflow:hidden;aspect-ratio:16/9}.viewer svg{display:block;width:100%;height:100%}.view-note{font-size:14px;color:var(--muted);margin:10px 0 0}.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:14px;margin:12px 0}.legend i{width:12px;height:12px;display:inline-block;border:1px solid #59676b;margin-right:5px;border-radius:2px}.formula{overflow-x:auto;background:#f1f5f5;padding:15px;border-radius:8px;font:15px/1.7 ui-monospace,SFMono-Regular,Consolas,monospace}footer{margin-top:32px;color:var(--muted);font-size:14px}.provenance td:last-child{word-break:break-all;font:14px/1.5 ui-monospace,monospace}.sources{padding-left:22px}.sources li{margin-bottom:9px}.download{margin-top:12px}.method-list{padding-left:24px}.method-list li{margin-bottom:9px}noscript{display:block;padding:16px;border:1px solid #bd7b20;background:#fff6e4}
@media(max-width:650px){main{padding:26px 16px 48px}section{padding:20px 16px;margin-top:24px;border-radius:12px}.stats{grid-template-columns:1fr;gap:9px}.stat{display:grid;grid-template-columns:1fr auto;align-items:center;padding:13px 16px}.stat small{grid-column:1/-1}.stat strong{font-size:27px}.case{padding:14px;margin:18px -3px}.context{margin-left:0}button{padding:10px}h2{font-size:23px}td,th{padding:10px 11px}.lead{font-size:17px}}
@media print{body{background:white}main{max-width:none;padding:0}section,.case{break-inside:avoid}.view-controls,.download{display:none}details{display:block}.table-wrap{overflow:visible}a{color:inherit}.stats{grid-template-columns:repeat(3,1fr)}}
</style></head><body><main>
<section class="hero"><div class="eyebrow">R140 · Measured development experiment · @@DATE@@</div>
<h1>@@TITLE@@</h1><p class="lead">One fixed pass over the 142 accepted training photographs refreshed the detector’s BatchNorm statistics. The learned weights, labels, detection threshold and output rules stayed fixed.</p>
<div class="decision @@TONE@@"><p>@@CONCLUSION@@</p></div>
<div class="stats"><div class="stat"><span>Missed fronts</span><strong>@@MISS_BEFORE@@ → @@MISS_AFTER@@</strong><small>Baseline → refreshed statistics</small></div><div class="stat"><span>Total extra outputs</span><strong>@@EXTRA_BEFORE@@ → @@EXTRA_AFTER@@</strong><small>Same 20 photographs and 666 fronts</small></div><div class="stat"><span>Complete pairs within 5 px</span><strong>@@BASELINE_PAIR5@@ → @@CANDIDATE_PAIR5@@</strong><small>Fixed denominator: 583 · change @@PAIR5_DELTA@@</small></div></div>
<p class="note">This is a separate experiment on the existing R127 zero-rotation checkpoint. <a href="https://github.com/Siuuuers/dl/pull/217" target="_blank" rel="noopener noreferrer">PR217</a> returned the CPU and GPU preparation pilots for R139; it did not contain the completed 200-pass real-photo training comparison. This report does not change either R139 arm.</p></section>
<section id="results"><h2>The complete result</h2><p class="section-intro">The fixed rule requires fewer misses or fewer extras, with neither count increasing. A negative change in either error count is favorable. Corner measurements are reported separately.</p>@@PRIMARY_TABLE@@<p><b>@@GAIN_COUNT@@ recovered @@GAIN_NOUN@@ and @@LOSS_COUNT@@ lost @@LOSS_NOUN@@.</b> Both directions are retained below.</p>@@GROUP_TABLE@@<p class="note">A corner group describes annotation availability. It does not measure an occlusion percentage.</p></section>
<section id="changes"><h2>Every changed detection</h2><p>These are all gained and lost reference identities, including changes that cancel in the total.</p>@@CHANGE_TABLE@@<details><summary>All fronts missed by the refreshed model</summary>@@MISS_TABLE@@</details></section>
<section id="corners"><h2>Corners, with the denominators preserved</h2><p>Complete-pair success requires both lower-corner predictions to meet the unchanged pair rule and fall within the stated pixel error. The opportunity count stays at 583. Individual endpoint availability is measured separately below.</p>@@CORNER_TABLE@@<h3>The same @@COMMON_COUNT@@ available corners in both outputs</h3><p>The error summaries below compare the identical endpoint identities. The separate availability counts prevent lost difficult endpoints from disappearing into an apparently improved average.</p>@@ENDPOINT_TABLE@@@@ENDPOINT_CHANGES@@@@PAIR_CHANGES@@</section>
<section id="examples"><h2>Original photographs, switchable overlays</h2><p>Cases follow a fixed display rule: the first three recovered fronts, first three lost detections and first two fronts missed by both, sorted by identity. The tables above retain every change.</p><div class="legend"><span><i style="background:#ffe36b"></i>Focused reference</span><span><i style="background:#40e1da"></i>Other references</span><span><i style="background:#47baff"></i>Matched output</span><span><i style="background:#ff6b79"></i>Extra output</span></div><p class="note">Reference dots mark known physical corners. Prediction dots require confidence at least 0.50 and an in-image coordinate. “Original” hides all overlays. “Full image” restores the full photograph; the PNG bytes are unchanged in every view.</p><noscript>The numerical tables are complete. Enable JavaScript to use the photograph viewers and download the embedded measured tables.</noscript>@@EXAMPLES@@</section>
<section><h2>All images and all extras</h2><p>No photograph is omitted from this table. “Extra” means an output unmatched by the fixed reference rule; it does not establish that every pixel inside the box is background.</p>@@IMAGE_TABLE@@<details><summary>Complete extra-output ledger for both models</summary><p class="note">Anchor identifiers identify outputs within each model. Equal anchor numbers across the models do not establish unchanged boxes or physical ownership.</p>@@EXTRA_TABLE@@</details></section>
<section><h2>What changed inside the model</h2><p>BatchNorm uses stored means and variances to scale internal features during ordinary inference. This experiment estimated those statistics once from clean TRAIN images, then froze them. It did not train the model’s learned weights.</p><ol class="method-list"><li>All 20 baseline exports passed their existing numerical and input-identity checks.</li><li>One TRAIN pass used 35 batches of four images and one batch of two. The final smaller batch received its correct weight.</li><li>Only the running means and variances were retained. The fixed candidate was sealed before its development scoring.</li><li>All 20 development photographs were evaluated with the unchanged score cutoff above 0.25, IoU matching at 0.50 and native output processing.</li></ol><p class="note">Recorded work: 20 baseline forwards + 36 calibration forwards + 20 candidate forwards; zero optimizer or backward updates. Recorded elapsed execution: @@ELAPSED@@ minutes.</p><p><b>Limits:</b> later-layer statistics were measured while earlier layers used their calibration mini-batches. This single pass is an approximation, and its batch size was not selected by the result. The development photographs have been reused and share recording content with part of TRAIN. This result does not establish performance on an independent recording.</p></section>
<section class="provenance"><h2>Sources and reproducibility</h2><p>The candidate’s procedure was fixed at commit <a href="@@PROTOCOL_URL@@" target="_blank" rel="noopener noreferrer">88ff5f2c3df5a8a236be558d48700dcacebc3c60</a>. This report reads the completed saved measurements; it does not rerun the model.</p><ul class="sources"><li><a href="https://arxiv.org/html/2105.07576v1" target="_blank" rel="noopener noreferrer">Wu and Johnson, Rethinking “Batch” in BatchNorm</a>: population statistics and the deeper-layer mini-batch limitation.</li><li><a href="https://detectron2.readthedocs.io/en/v0.6/_modules/fvcore/nn/precise_bn.html" target="_blank" rel="noopener noreferrer">Official fvcore PreciseBN implementation</a>: weighted population-moment estimation.</li></ul><details><summary>Measurement-file hashes</summary>@@PROVENANCE_TABLE@@</details><button class="download" id="download">Save measured tables as JSON</button><p class="note">The download contains the full result object, common-endpoint rows and provenance. It does not require a network connection.</p></section>
<footer>Visible cassette fronts · Fixed development comparison · No automatic model promotion</footer></main>
<script type="application/json" id="report-data">@@PAYLOAD@@</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('report-data').textContent);
const NS='http://www.w3.org/2000/svg';
function svgNode(name,attrs={},text){const n=document.createElementNS(NS,name);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,String(v));if(text!==undefined)n.textContent=text;return n;}
function box(g,b,color,width,label,dash){const r=svgNode('rect',{x:b[0],y:b[1],width:Math.max(0,b[2]-b[0]),height:Math.max(0,b[3]-b[1]),fill:'none',stroke:color,'stroke-width':width,'vector-effect':'non-scaling-stroke'});if(dash)r.setAttribute('stroke-dasharray','5 4');r.appendChild(svgNode('title',{},label));g.appendChild(r);}
function corner(g,p,color){g.appendChild(svgNode('circle',{cx:p[0],cy:p[1],r:2.6,fill:color,stroke:'#102128','stroke-width':.8}));}
function focusedView(b){const cx=(b[0]+b[2])/2,cy=(b[1]+b[3])/2;let w=Math.min(1280,Math.max(320,(b[2]-b[0])*3.4,(b[3]-b[1])*3.4*16/9));let h=w*9/16;return [Math.min(1280-w,Math.max(0,cx-w/2)),Math.min(720-h,Math.max(0,cy-h/2)),w,h].join(' ');}
for(const article of document.querySelectorAll('[data-case]')){
 const c=data.examples[Number(article.dataset.case)],im=data.images[c.image];let mode='candidate',full=false;
 function draw(){const viewer=article.querySelector('.viewer');viewer.replaceChildren();const svg=svgNode('svg',{viewBox:full?'0 0 1280 720':focusedView(c.target.bbox_xyxy),role:'img','aria-label':c.id+' · '+mode+(full?' · full photograph':' · local context')});svg.appendChild(svgNode('title',{},c.id+' · '+mode));svg.appendChild(svgNode('image',{href:im.png,x:0,y:0,width:1280,height:720,preserveAspectRatio:'none'}));const g=svgNode('g');
  if(mode==='reference'){for(const ref of im.reference){box(g,ref.bbox_xyxy,'#40e1da',1.4,ref.id);for(const p of ref.keypoints)if(p[2]===2)corner(g,p,'#40e1da');}}
  if(mode==='baseline'||mode==='candidate'){const extras=new Set(im.extras[mode]);im.predictions[mode].forEach((p,i)=>{const color=extras.has(i)?'#ff6b79':'#47baff';box(g,p.bbox_xyxy,color,i===c[mode].prediction_index?2.6:1.3,'A'+im.anchors[mode][i]+' · score '+p.confidence.toFixed(4)+(extras.has(i)?' · extra':' · matched'));for(const point of p.keypoints)if(point[2]>=.5&&Number.isFinite(point[0])&&Number.isFinite(point[1])&&point[0]>=0&&point[0]<1280&&point[1]>=0&&point[1]<720)corner(g,point,color);});}
  if(mode!=='original'){box(g,c.target.bbox_xyxy,'#102128',4.5,c.id);box(g,c.target.bbox_xyxy,'#ffe36b',2.5,c.id);for(const p of c.target.keypoints)if(p[2]===2)corner(g,p,'#ffe36b');}
  svg.appendChild(g);viewer.appendChild(svg);for(const b of article.querySelectorAll('[data-mode]'))b.setAttribute('aria-pressed',String(b.dataset.mode===mode));article.querySelector('[data-context]').textContent=full?'Focus on front':'Full image';article.querySelector('.view-note').textContent=(full?'Full original photograph. ':'Local context around the focused reference. ')+(mode==='original'?'All overlays hidden.':mode==='reference'?'Reference boxes and known physical corners.':(mode==='baseline'?'Baseline: ':'Refreshed statistics: ')+c[mode].status+'. Yellow is the same focused reference.');}
 for(const b of article.querySelectorAll('[data-mode]'))b.addEventListener('click',()=>{mode=b.dataset.mode;draw();});article.querySelector('[data-context]').addEventListener('click',()=>{full=!full;draw();});draw();
}
document.getElementById('download').addEventListener('click',()=>{const blob=new Blob([JSON.stringify(data.download,null,2)+'\n'],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='r140-measured-tables.json';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),2000);});
</script></body></html>'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execution', type=Path, required=True)
    parser.add_argument('--staged', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    render(parser.parse_args())
