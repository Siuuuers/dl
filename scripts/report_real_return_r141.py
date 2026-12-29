#!/usr/bin/env python3
"""Build an offline R141 report from authenticated R139 saved evidence.

No model imports, inference, image resampling or scientific policy changes.
Original PNG files are embedded byte-for-byte and SVG supplies overlays.
"""
import argparse
import base64
import gzip
import hashlib
import html
import json
import math
import struct
import zipfile
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as f:
        return json.load(f)


def reference_records(native, staging):
    result = {}
    manifest = staging['references']['r116']
    for image, rec in sorted(manifest['labels'].items()):
        data = (native / 'source' / rec['path']).read_bytes()
        assert digest(data) == rec['sha256'], ('reference label hash', image)
        rows = []
        for i, line in enumerate(data.decode().splitlines()):
            c, x, y, w, h, lx, ly, lv, rx, ry, rv = map(float, line.split())
            rows.append({'id': f'{image}/R{i + 1:03}', 'class_id': int(c),
                'bbox_xyxy': [(x-w/2)*1280, (y-h/2)*720, (x+w/2)*1280, (y+h/2)*720],
                'keypoints': [[lx*1280, ly*720, int(lv)], [rx*1280, ry*720, int(rv)]]})
        result[image] = rows
    assert len(result) == 20 and sum(map(len, result.values())) == 666
    return result


def focus_box(box):
    x1, y1, x2, y2 = box
    width, height = max(220, (x2-x1)*2.1), max(155, (y2-y1)*2.1)
    width, height = min(1280, width), min(720, height)
    cx, cy = (x1+x2)/2, (y1+y2)/2
    x = max(0, min(1280-width, cx-width/2))
    y = max(0, min(720-height, cy-height/2))
    return [x, y, width, height]


def json_script(data):
    return json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')


def assemble(native, images_dir, public_zip, diagnostic, training_audit):
    staging, traces = load(native/'staging.json'), load(native/'evaluation/traces.json')
    details, summary = load(native/'evaluation/details.json.gz'), load(native/'evaluation/summary.json')
    with zipfile.ZipFile(public_zip) as z:
        public = json.loads(z.read('evaluation-summary.json'))
    assert digest((native/'evaluation/summary.json').read_bytes()) == public['native_summary_sha256']
    assert summary['measurement'] == public['measurement']
    refs = reference_records(native, staging)
    metrics = summary['measurement']['references']['r116']
    changes = summary['measurement']['paired_changes']['r116']
    for role, counts in [('reference', (656, 10, 19)), ('candidate', (654, 12, 14))]:
        m = metrics[role]['one2one']['detection']
        assert (m['tp'], m['fn'], m['fp']) == counts
    raw = details['references']['r116']
    by_ref = {role: {c['reference_id']: c for c in raw[role]['one2one']['cases']}
              for role in ('reference', 'candidate')}
    missed = {role: {k for k, c in by_ref[role].items() if not c['detected']}
              for role in ('reference', 'candidate')}
    gains = missed['reference'] - missed['candidate']
    losses = missed['candidate'] - missed['reference']
    assert sorted(gains) == changes['one2one']['gained_reference_ids']
    assert sorted(losses) == changes['one2one']['lost_reference_ids']
    cases = []
    for rid in sorted(missed['reference'] | missed['candidate']):
        image, row = rid.split('/')
        target = refs[image][int(row[1:])-1]
        status = 'Lost front' if rid in losses else 'Recovered front' if rid in gains else 'Persistent miss'
        categories = []
        if rid in gains or rid in losses:
            categories.append('changed')
        if rid in missed['candidate']:
            categories.append('candidate-misses')
        cases.append({'key': rid, 'kind': 'front', 'image': image, 'title': status+' · '+rid,
                      'status': status, 'categories': categories, 'reference_id': rid,
                      'target': target, 'focus': focus_box(target['bbox_xyxy']),
                      'known_corners': sum(p[2] == 2 for p in target['keypoints']),
                      'outcomes': {role: by_ref[role][rid] for role in by_ref}})
    for role in ('candidate', 'reference'):
        for extra in raw[role]['one2one']['unmatched']:
            key = f"{role}:{extra['image']}/A{extra['anchor']}"
            cases.append({'key': key, 'kind': 'extra', 'image': extra['image'],
                'title': f"{role.title()} extra · {extra['image']}/A{extra['anchor']}",
                'status': role.title()+' extra', 'categories': [role+'-extras'],
                'role': role, 'anchor': extra['anchor'], 'prediction': extra['prediction'],
                'extra_category': extra['category'], 'focus': focus_box(extra['prediction']['bbox_xyxy'])})
    assert len(cases) == 47
    required = sorted({c['image'] for c in cases})
    original_records = {r['id']: r for r in staging['roles']['reference'] if r['split'] == 'val'}
    other_records = {r['id']: r for r in staging['roles']['candidate'] if r['split'] == 'val'}
    images = {}
    for image in required:
        data = (images_dir/(image+'.png')).read_bytes()
        sha = digest(data)
        assert sha == original_records[image]['image_sha256'] == other_records[image]['image_sha256']
        trace_rows = [t for t in traces if t['image_id'] == image]
        assert len(trace_rows) == 4 and all(t['image_sha256'] == sha for t in trace_rows)
        assert data[:8] == b'\x89PNG\r\n\x1a\n'
        size = list(struct.unpack('>II', data[16:24]))
        assert size == [1280, 720]
        images[image] = {'size': size, 'sha256': sha, 'bytes': len(data),
                         'data': 'data:image/png;base64,'+base64.b64encode(data).decode()}
    image_table = []
    for image in sorted(refs):
        row = {'image': image, 'fronts': len(refs[image]), 'has_figure': image in images}
        for role in ('reference', 'candidate'):
            p = raw[role]['one2one']['per_image'][image]
            row[role] = {k: p[k] for k in ('tp','fn','fp','duplicate_fp','prediction_count','returned_endpoints','missing_endpoints')}
            row[role]['within5'] = sum(c['within5'] for c in by_ref[role].values() if c['image'] == image)
            row[role]['within10'] = sum(c['within10'] for c in by_ref[role].values() if c['image'] == image)
        row['gained'] = [r for r in sorted(gains) if r.startswith(image+'/')]
        row['lost'] = [r for r in sorted(losses) if r.startswith(image+'/')]
        image_table.append(row)
    predictions = {}
    for role in ('reference', 'candidate'):
        predictions[role] = {}
        for image in sorted(refs):
            extra_ids = {x['anchor'] for x in raw[role]['one2one']['unmatched'] if x['image'] == image}
            values = details['predictions'][role]['one2one'][image]
            anchors = details['final_anchor_ids'][role]['one2one'][image]
            assert len(values) == len(anchors)
            predictions[role][image] = [dict(rec, anchor=anchor, is_extra=anchor in extra_ids)
                                        for rec, anchor in zip(values, anchors)]
    data = {'schema': 'r141-visual-report-v1', 'date': '2026-12-30', 'timezone': 'Asia/Hong_Kong',
        'primary_reference': 'r116', 'primary_head': 'one2one', 'metrics': metrics,
        'paired_changes': changes, 'per_image': image_table, 'cases': cases,
        'references': refs, 'predictions': predictions, 'images': images,
        'historical_r127': {'tp':659,'fn':7,'fp':19,'within5':570,'scope':'historical contextual comparator, not paired R139 control'},
        'source_hashes': {str(p.relative_to(native)): digest(p.read_bytes()) for p in
             [native/'staging.json', native/'evaluation/summary.json', native/'evaluation/details.json.gz', native/'evaluation/traces.json']},
        'public_zip_sha256': digest(public_zip.read_bytes()), 'report_model_calls': 0,
        'native_rendering_verified': False}
    if diagnostic:
        data['failure_diagnostic'] = load(diagnostic)
        data['failure_diagnostic_sha256'] = digest(diagnostic.read_bytes())
        diag = data['failure_diagnostic']
        for c in cases:
            if c['kind'] == 'front':
                c['diagnosis'] = {}
                for role in ('reference', 'candidate'):
                    records = list(diag['misses'][role]['one2one'])
                    records += [r[role] for kind in ('gained', 'lost') for r in diag['primary_detection_changes'][kind]]
                    c['diagnosis'][role] = next(r for r in records if r['reference_id'] == c['reference_id'])
            else:
                c['diagnosis'] = next(r for r in diag['extras'][c['role']]['one2one']
                                      if r['image'] == c['image'] and r['anchor'] == c['anchor'])
    audit = load(training_audit)
    assert audit['passed'] and audit['new_model_calls'] == 0
    assert audit['public_zip_sha256'] == data['public_zip_sha256']
    train = audit['native']['modes']['train']
    retained = sum(train['new_bank_retained_row_exposures_zero_based'].values())
    thin = sum(r['shorter_side_at_most_12_px'] for r in train['new_bank_per_source_row_zero_based'].values())
    assert retained == 8572 and train['substitutions_checked'] == 200 and thin == 25
    assert train['new_bank_final_known_corner_groups'] == {'0':93,'1':1879,'2':6600}
    data['new_bank_consumed_targets'] = {'source_presentations':8600,'retained_presentations':retained,
        'final_known_corner_groups':train['new_bank_final_known_corner_groups'],
        'shorter_side_at_most_12_px':thin,'thin_final_corner_group':0,
        'coordinate_basis':train['new_bank_extent_coordinate_basis'],
        'repeated_transformed_targets_not_independent_scenes':True}
    data['training_audit_sha256'] = digest(training_audit.read_bytes())
    return data


STYLE = r'''
:root{--paper:#f7f6f1;--ink:#222b29;--muted:#64716c;--line:#d9ded7;--accent:#306e5a;--loss:#a34b36;--gold:#e9bd47}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.65 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:1160px;margin:auto;padding:52px 28px 64px}h1{font-weight:550;font-size:clamp(34px,5vw,61px);line-height:1.12;letter-spacing:-.045em;max-width:870px;margin:18px 0 22px}h2{font-size:26px;line-height:1.25;font-weight:550;letter-spacing:-.02em;margin:0 0 18px}h3{font-size:18px;font-weight:600;margin:0 0 10px}p{margin:0 0 16px}.eyebrow{letter-spacing:.15em;text-transform:uppercase;font-size:11px;font-weight:650;color:var(--muted)}.lede{font-size:19px;max-width:850px}.muted,.note,figcaption{color:var(--muted)}.note,figcaption{font-size:13px}.verdict{border-left:3px solid var(--loss);padding:12px 18px;background:#eeeae2;margin:24px 0}.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:22px;margin:30px 0 38px}.metric{border-top:1px solid var(--line);padding-top:14px}.metric strong{display:block;font-size:38px;line-height:1.3;font-weight:550;letter-spacing:-.04em}.metric .bad{color:var(--loss)}.metric .good{color:var(--accent)}section{margin-top:48px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{text-align:left;border-bottom:1px solid var(--line);padding:11px 12px;vertical-align:top}th{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);font-weight:650}td:first-child,th:first-child{padding-left:0}td:last-child,th:last-child{padding-right:0}.table-wrap{overflow:auto}.paired td{background:#edf0e9}.paired td:first-child{padding-left:12px}.historical{border-top:2px solid var(--line)}.pill{font-size:11px;padding:3px 8px;border:1px solid var(--line);border-radius:20px;white-space:nowrap}.toolbar{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:12px 0}button,select{font:inherit;font-size:13px;border:1px solid #bcc6bd;border-radius:6px;padding:9px 12px;color:var(--ink);background:#fff;cursor:pointer}button:hover{background:#e9eee7}button:focus-visible,select:focus-visible{outline:3px solid #85b8a3;outline-offset:2px}button[aria-pressed="true"]{background:var(--ink);color:white;border-color:var(--ink)}button:disabled{opacity:.4;cursor:default}select{min-width:0;max-width:100%}#case-select{flex:1;min-width:220px}.case-panel{background:#fff;border:1px solid var(--line);border-radius:10px;padding:20px}#case-title{margin:8px 0 12px;font-size:19px}.case-meta{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin:12px 0 18px}.case-meta p{font-size:13px;margin:3px 0}.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:12px;margin:12px 0;color:var(--muted)}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}.image-shell{background:#262f2c;border-radius:5px;overflow:hidden}#scene{display:block;width:100%;height:auto;max-height:680px}#view-caption{margin:10px 0 0}.case-count{font-size:12px;color:var(--muted);margin-left:auto}.two-columns{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:32px}.two-columns ul{padding-left:20px}.small-table td,.small-table th{padding-top:8px;padding-bottom:8px}.inline-code{font-family:ui-monospace,monospace;font-size:.9em}a{color:var(--accent);text-underline-offset:3px}.equation{font-size:23px;padding:18px 0;font-family:Georgia,serif}.foot{font-size:12px;color:var(--muted);margin-top:40px;padding-top:20px;border-top:1px solid var(--line)}details{border-top:1px solid var(--line);padding:15px 0}summary{cursor:pointer;font-size:14px;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.5 ui-monospace,monospace;background:#f0f2ed;padding:14px}.row-button{padding:1px 0;border:0;background:none;border-radius:0;color:var(--accent);text-decoration:underline;text-underline-offset:3px;font:inherit}.change-list{margin:0;padding-left:18px;font-size:14px}.download{margin-top:14px}.status-note{border-top:1px solid var(--line);padding-top:12px}.nowrap{white-space:nowrap}.counter{font-variant-numeric:tabular-nums}@media(max-width:650px){main{padding:30px 16px 44px}.lede{font-size:17px}.metrics{gap:12px}.metric strong{font-size:29px}.metric span{font-size:12px}h2{font-size:23px}.case-panel{padding:12px}.case-meta,.two-columns{grid-template-columns:1fr;gap:12px}.toolbar{gap:6px}.toolbar button{padding:8px 9px;font-size:12px}#case-select{flex-basis:100%;order:2}.case-count{margin-left:0}.table-wrap{margin-right:-4px}th,td{padding:9px;font-size:12px}section{margin-top:36px}#scene{max-height:560px}}
'''


JS = r'''
const D=JSON.parse(document.getElementById('report-data').textContent);
const el=id=>document.getElementById(id),NS='http://www.w3.org/2000/svg';
let filter='changed',selected='',mode='candidate',full=false;
const available=p=>p.length===3&&p.every(Number.isFinite)&&p[0]>=0&&p[0]<1280&&p[1]>=0&&p[1]<720&&p[2]>=.5;
function filtered(){return D.cases.filter(c=>c.categories.includes(filter));}
function setOptions(){const list=filtered(),sel=el('case-select');sel.replaceChildren();for(const c of list){const o=document.createElement('option');o.value=c.key;o.textContent=c.title;sel.appendChild(o);}if(!list.some(c=>c.key===selected))selected=list[0].key;sel.value=selected;}
function svg(tag,attrs,parent){const n=document.createElementNS(NS,tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,String(v));(parent||el('overlays')).appendChild(n);return n;}
function draw(rec,kind,color,highlight,viewWidth){const b=rec.bbox_xyxy,id=rec.id||('A'+rec.anchor);const g=svg('g',{'data-record':id,'data-kind':kind});const attrs={x:b[0],y:b[1],width:b[2]-b[0],height:b[3]-b[1],fill:'none',stroke:color,'stroke-width':highlight?3:1.6,'vector-effect':'non-scaling-stroke','data-box':id};if(kind==='reference')attrs['stroke-dasharray']='5 3';svg('rect',attrs,g);const tt=svg('title',{},g);tt.textContent=kind==='reference'?id:id+' · confidence '+rec.confidence.toFixed(6);rec.keypoints.forEach((p,i)=>{if(kind==='reference'?p[2]===2:available(p)){svg('circle',{cx:p[0],cy:p[1],r:viewWidth/(Math.max(300,el('image-shell').clientWidth||900))*3,fill:color,stroke:'#15231b','stroke-width':.6,'vector-effect':'non-scaling-stroke','data-slot':i,'data-point':id},g);}});if(highlight){const fs=viewWidth/Math.max(300,el('image-shell').clientWidth||900)*12;const label=svg('text',{x:b[0]+2,y:Math.max(b[1]-fs*.35,fs),fill:color,'font-size':fs,'font-family':'system-ui,sans-serif','paint-order':'stroke',stroke:'#15231b','stroke-width':fs*.18,'stroke-linejoin':'round'},g);label.textContent=id;}}
function outcome(c,role){if(c.kind==='extra'){const matched=D.predictions[role][c.image].find(p=>p.anchor===c.anchor);return (role===c.role?'Selected output':'Same anchor in this model')+': '+(matched?'A'+matched.anchor+' · score '+matched.confidence.toFixed(6)+(matched.is_extra?' · extra':' · matched output'):'not in final output')+'.';}const q=c.outcomes[role];if(!q.detected)return 'Missed at the fixed operating point.';const pred=D.predictions[role][c.image].find(p=>p.anchor===q.anchor);const corners=q.known_corner_outcomes.map(k=>'corner '+(k.slot===0?'L':'R')+': '+(k.available?k.error_px.toFixed(2)+' px':'unavailable')).join('; ');return 'Detected by A'+q.anchor+' · score '+pred.confidence.toFixed(6)+(corners?' · '+corners:' · no known reference corners')+'.';}
function diagnosis(c){if(!c.diagnosis)return 'Stage diagnosis not supplied.';if(c.kind==='extra'){const d=c.diagnosis;return 'Maximum reference IoU: '+d.maximum_reference_iou.toFixed(6)+(d.maximum_overlap_reference_id?' with '+d.maximum_overlap_reference_id:'')+'. Geometry category: '+d.geometry_category.replaceAll('_',' ')+'. This does not determine physical ownership.';}return ['reference','candidate'].map(role=>{const d=c.diagnosis[role];if(d.detected)return role[0].toUpperCase()+role.slice(1)+': detected.';const best=d.best_eligible;return role[0].toUpperCase()+role.slice(1)+': first failure = '+d.earliest_failure.replaceAll('_',' ')+'. '+(best?'Best IoU-eligible score '+best.score.toFixed(6)+' (IoU '+best.iou.toFixed(6)+').':'Maximum dense IoU '+d.maximum_dense_iou.toFixed(6)+'; no box reaches 0.50.')+' Other head '+(d.other_head_detected?'detects':'also misses')+' this front.';}).join(' ');}
function render(){const c=D.cases.find(c=>c.key===selected),list=filtered(),i=list.findIndex(v=>v.key===selected);el('case-select').value=selected;el('case-title').textContent=c.title;el('case-index').textContent=(i+1)+' / '+list.length;el('previous').disabled=i===0;el('next').disabled=i===list.length-1;el('reference-outcome').textContent=outcome(c,'reference');el('candidate-outcome').textContent=outcome(c,'candidate');el('case-description').textContent=c.kind==='front'?c.known_corners+' of 2 physical lower corners are known in the reference. Corner availability is not an occlusion percentage.':c.extra_category+' extra in the '+c.role+' model. An unmatched rectangle may contain cassette material; it is not automatically background. Anchor IDs are bookkeeping, not physical identities.';const vb=full?[0,0,1280,720]:c.focus;el('scene').setAttribute('viewBox',vb.join(' '));el('scene').setAttribute('width',vb[2]);el('scene').setAttribute('height',vb[3]);el('original-image').setAttribute('href',D.images[c.image].data);el('original-image').setAttribute('data-image-id',c.image);el('overlays').replaceChildren();if(mode==='labels'){for(const r of D.references[c.image])draw(r,'reference','#f2ca55',r.id===c.reference_id,vb[2]);}else if(mode==='reference'||mode==='candidate'){for(const p of D.predictions[mode][c.image]){const highlight=c.kind==='extra'&&c.role===mode&&c.anchor===p.anchor||c.kind==='front'&&c.outcomes[mode].anchor===p.anchor;draw(p,'prediction',p.is_extra?'#ff8067':'#68e2c5',highlight,vb[2]);}if(c.kind==='front')draw(c.target,'reference','#f2ca55',true,vb[2]);}for(const name of ['original','labels','reference','candidate'])el('mode-'+name).setAttribute('aria-pressed',String(mode===name));el('full-image').setAttribute('aria-pressed',String(full));el('full-image').textContent=full?'Show focused region':'Show full image';el('view-caption').textContent=c.image+' · '+(full?'Original full image':'Focused view of the unchanged original image')+' · '+({original:'no overlays',labels:'R116 reference labels; unknown corners omitted',reference:'R139 reference-model final outputs',candidate:'R139 candidate-model final outputs'}[mode])+'. '+((mode==='reference'||mode==='candidate')?'Predicted corners appear only at confidence ≥0.50 and valid original-image coordinates.':'');el('case-diagnosis').textContent=diagnosis(c);el('selected-record').textContent=JSON.stringify(c,null,2);}
el('category-select').addEventListener('change',()=>{filter=el('category-select').value;selected='';setOptions();render();});
el('case-select').addEventListener('change',()=>{selected=el('case-select').value;render();});
el('previous').addEventListener('click',()=>{const a=filtered(),i=a.findIndex(c=>c.key===selected);if(i>0){selected=a[i-1].key;render();}});
el('next').addEventListener('click',()=>{const a=filtered(),i=a.findIndex(c=>c.key===selected);if(i<a.length-1){selected=a[i+1].key;render();}});
for(const name of ['original','labels','reference','candidate'])el('mode-'+name).addEventListener('click',()=>{mode=name;render();});
el('full-image').addEventListener('click',()=>{full=!full;render();});
document.querySelectorAll('[data-image-link]').forEach(button=>button.addEventListener('click',()=>{const image=button.getAttribute('data-image-link'),c=D.cases.find(x=>x.image===image);filter=c.categories[0];selected=c.key;el('category-select').value=filter;setOptions();render();el('case-browser').scrollIntoView({behavior:'smooth',block:'start'});}));
el('download-data').addEventListener('click',()=>{const copy={...D,images:Object.fromEntries(Object.entries(D.images).map(([id,{data,...meta}])=>[id,meta]))};const blob=new Blob([JSON.stringify(copy,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='cassette-real-data-r141-measured.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
window.addEventListener('resize',render);setOptions();render();
window.r141Audit={data:D,render,available,state:()=>({filter,selected,mode,full}),select:(key,category)=>{filter=category;selected=key;el('category-select').value=filter;setOptions();render();}};
'''


def make_html(d):
    rows = []
    for r in d['per_image']:
        label = ('<button class="row-button" data-image-link="'+r['image']+'">'+r['image']+'</button>') if r['has_figure'] else r['image']
        a,b=r['reference'],r['candidate']
        rows.append('<tr><td>'+label+'</td><td>'+str(r['fronts'])+'</td><td>'+str(a['fn'])+' → '+str(b['fn'])+'</td><td>'+str(a['fp'])+' → '+str(b['fp'])+'</td><td>'+str(a['duplicate_fp'])+' → '+str(b['duplicate_fp'])+'</td><td>'+str(a['within5'])+' → '+str(b['within5'])+'</td></tr>')
    change = d['paired_changes']['one2one']
    def bullets(values):
        return '<ul class="change-list">'+''.join('<li><span class="inline-code">'+html.escape(x)+'</span></li>' for x in values)+'</ul>'
    head_rows = []
    for role in ['reference','candidate']:
        m=d['metrics'][role]['one2many'];a=m['detection'];p=m['pairs']
        head_rows.append(f'<tr><td>{role.title()} model</td><td>{a["fn"]}</td><td>{a["fp"]}</td><td>{a["duplicate_fp"]}</td><td>{p["within5"]}/583</td></tr>')
    text = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light"><title>R141 · One real photograph, a measured tradeoff</title><style>__STYLE__</style></head><body><main>
<header><div class="eyebrow">Cassette vision · R141 review · 30 December 2026</div><h1>One real photograph.<br>A measured tradeoff.</h1><p class="lede">The completed R139 candidate returns fewer extras, while missing more visible fronts. It is useful evidence about the data treatment, with no model promotion.</p><div class="verdict"><strong>Paired result: 10 misses / 19 extras → 12 / 14.</strong><br>The original requirement was to improve at least one of misses and extras without increasing the other. This result does not pass that requirement.</div><div class="metrics"><div class="metric"><strong class="bad">+2</strong><span>net misses · 2 gains, 4 losses</span></div><div class="metric"><strong class="good">−5</strong><span>extras · 19 → 14</span></div><div class="metric"><strong class="good">+5</strong><span>complete pairs within 5 px</span></div></div></header>
<section><h2>Keep the comparisons separate</h2><div class="table-wrap"><table><thead><tr><th>One-to-one output</th><th>Detected</th><th>Misses</th><th>Extras</th><th>Duplicates</th><th>Pairs ≤5 px</th></tr></thead><tbody><tr class="paired"><td>R139 paired reference</td><td>656</td><td>10</td><td>19</td><td>1</td><td>564/583</td></tr><tr class="paired"><td>R139 candidate</td><td>654</td><td>12</td><td>14</td><td>0</td><td>569/583</td></tr><tr class="historical"><td>R127 historical context</td><td>659</td><td>7</td><td>19</td><td>1</td><td>570/583</td></tr></tbody></table></div><p class="note" style="margin-top:12px">The matched R139 comparison isolates one fixed data-sampling treatment. Historical R127 is a different trained checkpoint and is not the paired control. Relative to it, the candidate has five more misses and five fewer extras. Extras include duplicates throughout.</p><p>Both R139 arms completed 200 epochs, 7,200 minibatches, 28,400 image slots and 463 optimizer updates. Candidate training substituted one reviewed photograph per pass. The model, initialization contract, loss, optimization budget and final evaluation rules were held fixed.</p></section>
<section id="case-browser"><h2>Inspect every changed or incorrect output</h2><p class="note">The browser includes all 12 candidate misses, all 14 candidate extras, all 19 reference-model extras and both recovered fronts. Original PNG bytes are embedded once per photograph; SVG overlays are separate. Choose “Original” to inspect the pixels without annotations.</p><div class="case-panel"><div class="toolbar"><label for="category-select" class="eyebrow">Cases</label><select id="category-select"><option value="changed">Changed fronts · 6</option><option value="candidate-misses">Candidate misses · 12</option><option value="candidate-extras">Candidate extras · 14</option><option value="reference-extras">Reference extras · 19</option></select><span id="case-index" class="case-count"></span></div><div class="toolbar"><button id="previous" aria-label="Previous case">← Previous</button><select id="case-select" aria-label="Select case"></select><button id="next" aria-label="Next case">Next →</button></div><h3 id="case-title"></h3><p id="case-description" class="note"></p><p id="case-diagnosis" class="note status-note"></p><div class="case-meta"><div><div class="eyebrow">Reference model</div><p id="reference-outcome"></p></div><div><div class="eyebrow">Candidate model</div><p id="candidate-outcome"></p></div></div><div class="toolbar" aria-label="Image overlay"><button id="mode-original" aria-pressed="false">Original</button><button id="mode-labels" aria-pressed="false">Reference labels</button><button id="mode-reference" aria-pressed="false">Reference model</button><button id="mode-candidate" aria-pressed="true">Candidate model</button><button id="full-image" aria-pressed="false">Show full image</button></div><div class="legend"><span><span class="dot" style="background:#d2a931"></span>Reference · dashed</span><span><span class="dot" style="background:#279a7f"></span>Matched output</span><span><span class="dot" style="background:#d65a40"></span>Extra output</span><span>Dots: available physical-corner estimates</span></div><div id="image-shell" class="image-shell"><svg id="scene" viewBox="0 0 1280 720" width="1280" height="720" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Original cassette photograph with selected annotation layer"><image id="original-image" x="0" y="0" width="1280" height="720" preserveAspectRatio="none"></image><g id="overlays"></g></svg></div><p id="view-caption" class="note"></p><details style="margin-top:12px"><summary>Exact selected record</summary><pre id="selected-record"></pre></details></div></section>
<section><h2>The two recoveries and four losses</h2><div class="two-columns"><div><h3>Recovered by the candidate</h3>__GAINS__</div><div><h3>Lost by the candidate</h3>__LOSSES__</div></div><p class="note" style="margin-top:18px">These are changes in matched reference identities at the unchanged operating point. A different anchor ID is not evidence of a different physical cassette.</p></section>
<section><h2>Where the remaining misses concentrate</h2><div class="table-wrap"><table><thead><tr><th>Known reference corners</th><th>Fronts</th><th>Reference matched</th><th>Candidate matched</th></tr></thead><tbody><tr><td>Both</td><td>583</td><td>583</td><td>583</td></tr><tr><td>One</td><td>60</td><td>56</td><td>54</td></tr><tr><td>Neither</td><td>23</td><td>17</td><td>17</td></tr></tbody></table></div><p class="note" style="margin-top:12px">All 12 candidate misses are among the 83 fronts with incomplete reference-corner availability. These groups do not measure occlusion severity. The new training photograph contains 33 two-known and 10 one-known fronts, no zero-known fronts, and no one-known box with a shorter source side at most 12 pixels. That describes source labels, not all consumed training targets.</p><p class="note">The full training trace records 8,600 source-front presentations from the new photograph and 8,572 retained targets. Native augmentation produces 93 retained zero-known-corner targets, including 25 with a shorter side at most 12 pixels on the 1280 × 736 input canvas. These are repeated transformed targets, not independent new scenes. We cannot claim the treatment supplied no small or zero-known training examples, or that missing data caused the tradeoff.</p></section>
<section><h2>Corner accuracy also has a tradeoff</h2><div class="table-wrap"><table><thead><tr><th>Primary head · fixed references</th><th>Reference</th><th>Candidate</th></tr></thead><tbody><tr><td>Complete pairs within 5 px</td><td>564/583</td><td>569/583</td></tr><tr><td>Complete pairs within 10 px</td><td>583/583</td><td>582/583</td></tr><tr><td>Available known endpoints</td><td>1,215/1,226</td><td>1,217/1,226</td></tr><tr><td>Mean error, same 1,211 endpoints</td><td>1.83582 px</td><td>1.91226 px</td></tr><tr><td>Median error, same 1,211 endpoints</td><td>1.62984 px</td><td>1.75965 px</td></tr></tbody></table></div><p class="note" style="margin-top:12px">The 5 px gain contains eight improved pair outcomes and three losses. Among common endpoints, 536 errors decrease and 675 increase. Six endpoints become available and four are lost. More pairs within one tolerance does not establish uniformly better localization.</p><details><summary>All changed complete-pair identities</summary><div class="two-columns" style="margin-top:15px"><div><h3>Newly within 5 px</h3>__PAIRGAINS__</div><div><h3>No longer within 5 px</h3>__PAIRLOSSES__<h3 style="margin-top:16px">No longer within 10 px</h3>__PAIR10LOSSES__</div></div></details></section>
<section><h2>All 20 development photographs</h2><p class="note">Reference → candidate, primary one-to-one head. Click an image with a recorded case to open its original photograph. All three empty images remain empty.</p><div class="table-wrap"><table class="small-table"><thead><tr><th>Image</th><th>Fronts</th><th>Misses</th><th>Extras</th><th>Duplicates</th><th>Pairs ≤5 px</th></tr></thead><tbody id="image-counts">__IMAGEROWS__</tbody></table></div></section>
<section><h2>The second head is a diagnostic clue</h2><div class="table-wrap"><table><thead><tr><th>One-to-many output</th><th>Misses</th><th>Extras</th><th>Duplicates</th><th>Pairs ≤5 px</th></tr></thead><tbody>__HEADROWS__</tbody></table></div><p class="note" style="margin-top:12px">Five → five misses hides one recovery, <span class="inline-code">new_000010/R034</span>, and one loss, <span class="inline-code">new_000011/R055</span>. The saved-output audit finds that the candidate’s second head contains all 654 primary matched identities and seven more. Even reference-aware maximum matching of both final output sets reaches only 661/666 fronts. This is a diagnostic ceiling for those output sets, not a deployable fusion result or a guarantee of precision.</p></section>
<section><h2>What would make this tradeoff worthwhile?</h2><p>Let λ represent the cost of one missed front relative to one extra, and consider the illustrative count-based objective:</p><div class="equation">J = λ · misses + extras</div><p>Candidate minus paired reference gives <strong>ΔJ = 2λ − 5</strong>. The candidate is preferable under this limited objective only if λ &lt; 2.5. Relative to historical R127, <strong>ΔJ = 5λ − 5</strong>, so it is preferable only if λ &lt; 1.</p><p class="note">The formula omits corner errors and downstream consequences. Choose costs from the application, not from a desire to favor a result. Without that decision, the existing joint miss/extra requirement remains the promotion rule.</p></section>
<section><h2>A focused next investigation</h2><div class="two-columns"><div><h3>The saved-output diagnosis</h3><p>Eleven candidate misses have adequate dense geometry but no qualifying score above 0.25. The remaining miss, <span class="inline-code">new_000088/R057</span>, has maximum dense IoU 0.466845. All four newly lost fronts touch an image boundary: R007 in image 8 touches the top and right, R033/R034 touch the right, and R016 in image 56 touches the bottom. None has a shorter source side at most 12 pixels. Thirteen candidate extras overlap a reference below the matching requirement, while one has zero overlap.</p></div><div><h3>Next: one selector feasibility study</h3><p>Use the candidate’s two existing heads to ask whether a small proposal-quality selector can retain useful alternate-head detections while rejecting extras. Obtain new TRAIN outputs, separate fitting from calibration, and freeze the rule and conflict handling before DEV scoring. The selector has not been fitted or tested here. A blind union is not the proposed solution.</p></div></div><p class="note">Do not tune thresholds, merge boxes or change annotations to rescue this development result. No new model execution is needed to inspect the saved outputs. The completed paired run and the adverse outcomes belong in the thesis.</p></section>
<section><h2>Evidence and scope</h2><p>This report reads the completed R139 native return and its public derivative from <a href="https://github.com/Siuuuers/dl/pull/219">PR #219</a>. The fixed evaluation used 40 original-image FP32 forwards, both existing heads, strict box confidence &gt;0.25, match IoU ≥0.50 and the unchanged suppression rules. R116 is primary. R111 gives identical aggregates on the same predictions.</p><p class="note">This report performs zero model calls. All original-image hashes agree with both role staging manifests and all four evaluation traces per image. The original bytes are unchanged. The current development set was reused and shares a recording with part of TRAIN; a new report does not create unseen-recording evidence. Native browser rendering has not been verified in this environment.</p><button id="download-data" class="download">Download measured data · JSON</button><p class="note" style="margin-top:10px">The download contains exact records, aggregate outcomes and image hashes. Embedded photograph bytes are omitted from the JSON.</p></section>
<footer class="foot">R141 · Development evidence · No model promotion · Exact original pixels, separate SVG overlays</footer></main><script id="report-data" type="application/json">__DATA__</script><script>__JS__</script></body></html>'''
    replacements={'__STYLE__':STYLE,'__JS__':JS,'__DATA__':json_script(d),'__IMAGEROWS__':''.join(rows),
      '__GAINS__':bullets(change['gained_reference_ids']),'__LOSSES__':bullets(change['lost_reference_ids']),
      '__PAIRGAINS__':bullets(change['complete_pair_changes']['5']['gained']),
      '__PAIRLOSSES__':bullets(change['complete_pair_changes']['5']['lost']),
      '__PAIR10LOSSES__':bullets(change['complete_pair_changes']['10']['lost']), '__HEADROWS__':''.join(head_rows)}
    for k,v in replacements.items():
        text=text.replace(k,v)
    return text


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native',type=Path,required=True)
    p.add_argument('--images',type=Path,required=True)
    p.add_argument('--public-zip',type=Path,required=True)
    p.add_argument('--diagnostic',type=Path)
    p.add_argument('--training-audit',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise SystemExit('Output already exists; choose a fresh review path.')
    data=assemble(args.native,args.images,args.public_zip,args.diagnostic,args.training_audit)
    out=make_html(data).encode()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_bytes(out)
    manifest={'schema':'r141-report-build-v1','filename':args.output.name,'bytes':len(out),'sha256':digest(out),
        'source_generator_sha256':digest(Path(__file__).read_bytes()),'images':{k:{a:b for a,b in v.items() if a!='data'} for k,v in data['images'].items()},
        'source_hashes':data['source_hashes'],'cases':len(data['cases']),'candidate_misses':12,'candidate_extras':14,
        'reference_extras':19,'all_image_rows':20,'model_forwards':0,'native_browser_rendering_verified':False}
    args.output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'file':args.output.name,'bytes':len(out),'sha256':digest(out),'images':len(data['images']),'cases':len(data['cases'])}))


if __name__=='__main__':
    main()
