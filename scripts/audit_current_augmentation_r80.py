#!/usr/bin/env python3
"""Measure the current training cohort in the verified cached augmentation draws.

Standard library only. No fresh image transforms, model calls or training occur.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'baomai-current-augmentation-r80'
PROTOCOL_PATH = 'docs/thesis/evidence/current-augmentation-r80/protocol.json'
INPUTS = {
    'docs/thesis/evidence/augmentation-audit/plan.json': '7a100194e1bc18516d13371f57e286918ca161bfc0a215e555c424d4cb3c4438',
    'docs/thesis/evidence/augmentation-audit/results/details.json.gz': '9b53a5724bc64e3bbbd7f5a182765aae3047d8a8f5cd6444dca2f070258a17cc',
    'docs/thesis/evidence/augmentation-audit/results/summary.json': '6803268fcdb58c439939a323674423dab070fd0712a39d57a4b63b3474ee23e1',
    'docs/thesis/evidence/branch-schedule-r76-return/plan.json': 'fbd84b7e461644afbf31198ee1e6ad964984f81afa4c2b6496232c14cad0aabc',
}
PROTOCOL = {
    'schema': 'current-cohort-cached-augmentation-r80-protocol-v1',
    'scope': 'Exact current 137-photo training cohort within three previously executed R63 diagnostic passes',
    'current_source_counts': {'photographs': 137, 'fronts': 3784, 'known_corner_strata': [137, 457, 3190], 'empty_photographs': 13},
    'membership': 'Current R76 native_decay training entries must match cached image and label hashes and full recipe',
    'seed_policy': 'Preserve recorded 46 + (pass-1)*142 + original_native_dataset_index. Do not resample or relabel as 137-based seeds.',
    'expected_presentations': {'photographs': 411, 'fronts': 11352},
    'short_side_bands_px': [0, 8, 16, 32],
    'band_rule': 'Literal source short-side floats, left-inclusive right-exclusive. No physical size cutoff is inferred.',
    'band_boundary_nearness_px': 0.0001,
    'geometry': 'Transform all four corners of each source rectangle through the recorded affine matrix. Compare its polygon area with its unclipped axis-aligned envelope.',
    'size_normalization': 'Unclipped width, height and short side divided by source size times sqrt(abs(det(M[:2,:2]))).',
    'geometry_tolerances': {'cached_aabb_absolute_px': 0.0003, 'similarity_relative': 0.000001},
    'metrics': ['source and final size', 'known-corner transitions', 'native removal and clipping', 'per-photo exposure', 'rectangle envelope area ratio'],
    'review_selection': 'Largest envelope-area ratio for each of zero-, one- and two-known-corner groups among retained unclipped rows; deterministic sample/row tie break.',
    'annotation_edits': False, 'fresh_transform_calls': 0, 'model_forwards': 0, 'optimizer_updates': 0,
    'historical_training_rng_reproduced': False, 'model_accuracy_measured': False,
    'envelope_ratio_measures_physical_material': False,
    'inputs_sha256': INPUTS,
}


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith('.gz') else data)


def frozen(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    need(not path.exists() or path.read_bytes() == data, 'Different existing output preserved: ' + str(path))
    if not path.exists():
        path.write_bytes(data)


def source_check(root, revision, driver_sha):
    need(root == ROOT and re.fullmatch('[0-9a-f]{40}', revision or '') and re.fullmatch('[0-9a-f]{64}', driver_sha or ''), 'Complete source identities required')
    need(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip() == revision, 'Wrong source revision')
    need(not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=root, text=True).strip(), 'Changed source preserved; use a clean pinned checkout')
    need(sha(Path(__file__)) == driver_sha and read(root / PROTOCOL_PATH) == PROTOCOL, 'Driver or predeclared protocol differs')
    return {'commit': revision, 'driver_sha256': driver_sha, 'protocol_sha256': sha(root / PROTOCOL_PATH), 'inputs_sha256': INPUTS, 'clean_checkout': True}


def dimensions(box):
    w, h = box[2] - box[0], box[3] - box[1]
    return {'width_px': w, 'height_px': h, 'short_side_px': min(w, h), 'area_px2': w * h,
            'aspect_ratio': max(w, h) / min(w, h) if min(w, h) > 0 else None}


def band(short):
    return '0_to_lt8' if short < 8 else '8_to_lt16' if short < 16 else '16_to_lt32' if short < 32 else '32_plus'


def stats(values):
    values = sorted(values)
    if not values:
        return {'n': 0}
    def quantile(p):
        at = (len(values) - 1) * p
        lower = int(at)
        return values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (at - lower)
    return {'n': len(values), 'minimum': values[0], 'q25': quantile(.25), 'median': statistics.median(values), 'q75': quantile(.75), 'maximum': values[-1]}


def geometry(row, image):
    matrix = image['matrix']
    a, b, tx = matrix[0]
    c, d, ty = matrix[1]
    need(matrix[2] == [0, 0, 1], 'Perspective transform is outside this protocol')
    det = a * d - b * c
    need(det > 0, 'Unexpected affine reflection or degeneracy before native flip')
    scale = math.sqrt(det)
    tolerance = PROTOCOL['geometry_tolerances']['similarity_relative']
    need(max(abs(a*a+c*c-det), abs(b*b+d*d-det), abs(a*b+c*d), abs(scale-image['scale'])) <= tolerance * max(1, det), 'Recorded transform is not the expected uniform rotation and scale')
    x0, y0, x1, y1 = row['source_box_xyxy']
    points = [(a*x+b*y+tx, c*x+d*y+ty) for x, y in [(x0,y0),(x1,y0),(x1,y1),(x0,y1)]]
    envelope = [min(x for x,y in points), min(y for x,y in points), max(x for x,y in points), max(y for x,y in points)]
    discrepancy = max(abs(x-y) for x,y in zip(envelope, row['affine_unclipped_box_xyxy']))
    need(discrepancy <= PROTOCOL['geometry_tolerances']['cached_aabb_absolute_px'], 'Recorded affine box differs from transformed source rectangle')
    polygon_area = abs(sum(points[i][0]*points[(i+1)%4][1] - points[i][1]*points[(i+1)%4][0] for i in range(4))) / 2
    source, target = dimensions(row['source_box_xyxy']), dimensions(envelope)
    need(source['area_px2'] > 0 and abs(polygon_area - source['area_px2']*det) < max(1e-7, polygon_area*1e-9), 'Affine polygon-area identity failed')
    area_ratio = target['area_px2'] / polygon_area
    formula = 1 + (source['width_px']/source['height_px'] + source['height_px']/source['width_px']) * abs(a*b) / det
    need(abs(area_ratio-formula) < 1e-7, 'Rotation-envelope formula differs')
    canvas = image['canvas_wh']
    clipped = [max(0,min(canvas[i%2],value)) for i,value in enumerate(row['affine_unclipped_box_xyxy'])]
    need(max(abs(x-y) for x,y in zip(clipped,row['affine_clipped_box_xyxy'])) < .0003, 'Clipped cached geometry differs')
    final = row['final_box_xyxy']
    if row['retained']:
        expected = clipped if row['slot_order'] == [0,1] else [canvas[0]-clipped[2],clipped[1],canvas[0]-clipped[0],clipped[3]]
        need(max(abs(x-y) for x,y in zip(final,expected)) < .0003, 'Final box differs from clipping and recorded flip')
    return {'source': source, 'affine_unclipped': target, 'final': dimensions(final) if final else None,
            'source_short_side_band': band(source['short_side_px']), 'rotation_degrees': math.degrees(math.atan2(c,a)),
            'matrix_scale': scale, 'transformed_source_rectangle_area_px2': polygon_area,
            'envelope_area_ratio': area_ratio, 'envelope_surplus_fraction': 1-1/area_ratio,
            'width_factor_after_removing_scale': target['width_px']/(source['width_px']*scale),
            'height_factor_after_removing_scale': target['height_px']/(source['height_px']*scale),
            'short_side_factor_after_removing_scale': target['short_side_px']/(source['short_side_px']*scale),
            'cached_aabb_max_discrepancy_px': discrepancy}


def inputs(root):
    for name, identity in INPUTS.items():
        need(sha(root/name) == identity, 'Cached input differs: ' + name)
    old, detail, old_summary, current = [read(root/name) for name in INPUTS]
    need(old_summary['status'] == 'complete' and old_summary['plan_sha256'] == INPUTS[next(iter(INPUTS))], 'Previous completed audit identity differs')
    entries = [r for r in current['roles']['native_decay'] if r['split'] == 'train']
    need(current['roles']['native_decay'] == current['roles']['constant_many'], 'Current paired training inputs differ')
    need(len(entries) == 137 and len({r['id'] for r in entries}) == 137, 'Current training membership differs')
    need(old['recipe'] == current['recipe'] and old['recipe_settings'] == current['recipe_settings'], 'Augmentation recipe differs')
    old_by_id = {r['id']:r for r in old['entries']}
    fields = ['image','image_source','image_sha256','label','label_sha256','split']
    nominal = {}
    for row in entries:
        need(row['id'] in old_by_id and all(row[k] == old_by_id[row['id']][k] for k in fields), 'Current photograph or annotation differs from cached audit: ' + row['id'])
        label = root / row['label_source']
        need(sha(label)==row['label_sha256'], 'Actual current label bytes differ: '+row['id'])
        for number,line in enumerate(label.read_text().splitlines(),1):
            values=list(map(float,line.split()))
            need(len(values)==11 and values[0]==0, 'Unexpected source label format')
            _,cx,cy,w,h,*points=values
            box=[(cx-w/2)*1280,(cy-h/2)*720,(cx+w/2)*1280,(cy+h/2)*720]
            xyv=[[points[3*k]*1280,points[3*k+1]*720,points[3*k+2]] for k in range(2)]
            nominal[row['id'],number]=(box,xyv)
    first = [r for r in detail['images'] if r['pass'] == 1]
    native_index = {r['image_id']:i for i,r in enumerate(first)}
    need(len(first) == 142 and len(native_index) == 142, 'Original native traversal differs')
    for row in detail['images']:
        need(row['seed'] == 46+(row['pass']-1)*142+native_index[row['image_id']], 'Original diagnostic seed differs')
    selected = {r['id']:r for r in entries}
    images = [r for r in detail['images'] if r['image_id'] in selected]
    rows = [r for r in detail['rows'] if r['image_id'] in selected]
    controls = [r for r in detail['controls'] if r['image_id'] in selected]
    need(len(rows)==11352 and len(images)==411 and len(controls)==137, 'Current cached cohort budget differs')
    seen = set()
    for row in rows:
        key = row['sample_id'], row['source_row']
        need(key not in seen and row['label_sha256']==selected[row['image_id']]['label_sha256'], 'Repeated row or label identity mismatch')
        seen.add(key)
        box,points=nominal[row['image_id'],row['source_row']]
        difference=max([abs(a-b) for a,b in zip(box,row['source_box_xyxy'])]+[abs(a-b) for p,q in zip(points,row['source_keypoints_xyv']) for a,b in zip(p[:2],q[:2])])
        need(difference<.0003 and [p[2] for p in points]==row['source_corner_flags'], 'Cached source geometry or visibility differs from current label')
        need(row['source_known_corners']==sum(p[2]>0 for p in points), 'Known-corner source count differs')
        row['current_label_max_coordinate_discrepancy_px']=difference
    need(len(nominal)==3784 and len({(r['image_id'],r['source_row']) for r in rows})==3784, 'Distinct current-front inventory differs')
    need(sum(r['source_rows']==0 for r in images)==39, 'Empty-photo inventory differs')
    return old, old_summary, entries, rows, images, controls


def summarize(rows, images):
    source_rows = [r for r in rows if r['pass']==1]
    strata = Counter(r['source_known_corners'] for r in source_rows)
    need([strata[k] for k in range(3)] == [137,457,3190], 'Current source corner strata differ')
    transitions = Counter()
    for r in rows:
        dest = str(sum(v>0 for v in r['final_corner_flags'])) if r['retained'] else 'removed'
        transitions[f"{r['source_known_corners']}->{dest}"] += 1
        need(r['unavailable_corners_restored']==0, 'Source-unavailable corner became known')
    removed = [r for r in rows if not r['retained']]
    positive = [r for r in removed if dimensions(r['affine_clipped_box_xyxy'])['area_px2'] > 0]
    def grouped(selected):
        return {'presentations':len(selected), 'distinct_source_rows':len({(r['image_id'],r['source_row']) for r in selected}),
                'retained':sum(r['retained'] for r in selected),'removed':sum(not r['retained'] for r in selected),
                'retained_clipped':sum(r['retained'] and r['box_clipped'] for r in selected),
                'known_corners_outside_canvas':sum(r['known_corners_made_unavailable'] for r in selected),
                'envelope_area_ratio':stats([r['geometry']['envelope_area_ratio'] for r in selected]),
                'short_side_factor_after_removing_scale':stats([r['geometry']['short_side_factor_after_removing_scale'] for r in selected]),
                'source_short_side_px':stats([r['geometry']['source']['short_side_px'] for r in selected])}
    groups = {str(k):grouped([r for r in rows if r['source_known_corners']==k]) for k in range(3)}
    bands = {name:grouped([r for r in rows if r['geometry']['source_short_side_band']==name]) for name in ['0_to_lt8','8_to_lt16','16_to_lt32','32_plus']}
    joint = {f'{k}/{name}':grouped([r for r in rows if r['source_known_corners']==k and r['geometry']['source_short_side_band']==name]) for k in range(3) for name in bands}
    selected_cases = []
    for k in range(3):
        eligible = [r for r in rows if r['source_known_corners']==k and r['retained'] and not r['box_clipped']]
        selected_cases.append(sorted(eligible,key=lambda r:(-r['geometry']['envelope_area_ratio'],r['sample_id'],r['source_row']))[0])
    return {'source_fronts':len(source_rows),'source_known_corner_strata':dict(sorted(strata.items())),
            'image_presentations':len(images),'object_presentations':len(rows),'retained':len(rows)-len(removed),'removed':len(removed),
            'removed_zero_clipped_box_area':len(removed)-len(positive),'removed_positive_clipped_box_area':len(positive),
            'removed_positive_area_largest_short_side_px':max((dimensions(r['affine_clipped_box_xyxy'])['short_side_px'] for r in positive),default=0),
            'retained_clipped':sum(r['retained'] and r['box_clipped'] for r in rows),
            'empty_image_presentations':sum(r['source_rows']==0 for r in images),
            'empty_images_remain_empty':all(r['final_rows']==0 for r in images if r['source_rows']==0),
            'known_corner_transitions':dict(sorted(transitions.items())),
            'source_unavailable_corners_restored':sum(r['unavailable_corners_restored'] for r in rows),
            'maximum_cached_aabb_discrepancy_px':max(r['geometry']['cached_aabb_max_discrepancy_px'] for r in rows),
            'maximum_current_label_coordinate_discrepancy_px':max(r['current_label_max_coordinate_discrepancy_px'] for r in rows),
            'source_rows_near_short_side_band_boundary':sum(any(abs(r['geometry']['source']['short_side_px']-cut)<=.0001 for cut in [8,16,32]) for r in source_rows),
            'by_source_known_corners':groups,'by_source_short_side':bands,'by_known_corners_and_short_side':joint,
            'review_cases':selected_cases}


def markdown(summary):
    c = summary['counts']
    lines = ['# Current training cohort in cached augmentation draws','',
        f"Exact image and label hashes identify all 137 current training photographs inside the earlier 142-photograph audit. The full training recipe also matches. The selected records contain {c['source_fronts']} distinct source fronts, {c['object_presentations']} object presentations and {c['image_presentations']} image presentations.",'',
        'These are the original three diagnostic draws. Their seeds retain the original 142-image indexing. No new image transform, model inference, training or historical-training replay is performed. Repeated presentations are not independent photographs.','',
        '| Source known corners | Retained with 0 | Retained with 1 | Retained with 2 | Removed |','| --- | ---: | ---: | ---: | ---: |']
    for k in range(3):
        lines.append('| '+str(k)+' | '+' | '.join(str(c['known_corner_transitions'].get(f'{k}->{j}',0)) for j in ['0','1','2','removed'])+' |')
    lines += ['',f"The native pipeline removes {c['removed']} presentations: {c['removed_zero_clipped_box_area']} have zero clipped rectangle area and {c['removed_positive_clipped_box_area']} retain positive area. The latter have a largest short side of {c['removed_positive_area_largest_short_side_px']:.3f} pixels. There are {c['retained_clipped']} retained clipped boxes. No previously unavailable corner becomes available, and all {c['empty_image_presentations']} empty-image presentations remain empty.",'',
        '## Rotation and rectangle envelopes','',
        'Each recorded matrix transforms the four corners of the original annotation rectangle. The ratio below compares its axis-aligned enclosing rectangle with that transformed rectangle polygon. It does not measure cassette material, background, occlusion or annotation correctness. Correct rotation of a true rectangular target can require a larger axis-aligned box.','',
        '| Source known corners | Median envelope area ratio | Maximum ratio | Median short-side factor after removing scale |','| --- | ---: | ---: | ---: |']
    for k,g in c['by_source_known_corners'].items():
        lines.append(f"| {k} | {g['envelope_area_ratio']['median']:.3f} | {g['envelope_area_ratio']['maximum']:.3f} | {g['short_side_factor_after_removing_scale']['median']:.3f} |")
    lines += ['',f"The source short-side bands are descriptive, with {c['source_rows_near_short_side_band_boundary']} distinct source rows within 0.0001 pixel of a band boundary. Continuous geometry is retained for every row. No physical size cutoff is claimed.",'',
        'The fixed review cases are the largest envelope ratio in each known-corner group among retained, unclipped records. They identify geometric inspection cases, not confirmed bad labels or evidence that rotation harmed training.','',
        '| Source known corners | Cached case | Source width × height px | Envelope area ratio |','| --- | --- | ---: | ---: |']
    for r in c['review_cases']:
        g=r['geometry'];d=g['source']
        lines.append(f"| {r['source_known_corners']} | {r['sample_id']} / row {r['source_row']} | {d['width_px']:.3f} × {d['height_px']:.3f} | {g['envelope_area_ratio']:.3f} |")
    return '\n'.join(lines)+'\n'


def calculate(root, source):
    old, old_summary, entries, rows, images, controls = inputs(root)
    by_sample = {r['sample_id']:r for r in images}
    need(len(by_sample)==411, 'Repeated image draw')
    for row in rows:
        image=by_sample[row['sample_id']]
        need(row['seed']==image['seed'] and row['pass']==image['pass'], 'Row/image lineage differs')
        row['geometry']=geometry(row,image)
    counts=summarize(rows,images)
    per_image=[]
    for image in images:
        selected=[r for r in rows if r['sample_id']==image['sample_id']]
        need(len(selected)==image['source_rows'] and sum(r['retained'] for r in selected)==image['final_rows'], 'Cached image counts disagree with rows')
        per_image.append({**image,'removed':sum(not r['retained'] for r in selected),
                          'envelope_area_ratio':stats([r['geometry']['envelope_area_ratio'] for r in selected])})
    summary={'schema':'current-cohort-cached-augmentation-r80-result-v1','status':'complete','source':source,
        'protocol':PROTOCOL,'current_training_entries':entries,'cached_native_runtime':old_summary['runtime'],
        'cohort_identity':{'matching_fields':['image','image_source','image_sha256','label','label_sha256','split'],
            'all_137_actual_current_label_files_hash_checked':True,
            'label_source_paths_may_differ_with_identical_bytes':True,
            'cached_label_provenance':{r['id']:r['label_source'] for r in old['entries'] if r['id'] in {x['id'] for x in entries}}},
        'recipe':old['recipe'],'counts':counts,
        'interpretation':'Exact current-cohort subset of old diagnostic draws. Rotation-envelope geometry is measured, not physical visible material or trained accuracy. No augmentation setting is selected by these calculations.'}
    detail={'rows':rows,'images':per_image,'controls':controls}
    return {'summary.json':encoded(summary),'details.json.gz':gzip.compress(encoded(detail),mtime=0),'results.md':markdown(summary).encode()}


def analyze(root, work, source):
    payload=calculate(root,source)
    for name,data in payload.items():
        frozen(work/name,data)
    inventory={name:{'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)} for name,data in payload.items()}
    frozen(work/'validation.json',encoded({'status':'passed','source':source,'files':inventory,
        'checks':['exact current-cohort image/label membership','identical full recipe','retained original seeds','unique row lineage','affine similarity and transformed polygon','cached and final geometry agreement','corner availability and empty scenes','row/image aggregate agreement']}))
    return read(work/'summary.json')


def verify(root, work, source):
    expected=calculate(root,source)
    for name,data in expected.items():
        need((work/name).read_bytes()==data,'Saved result replay differs: '+name)
    receipt=read(work/'validation.json')
    need(receipt['status']=='passed' and receipt['source']==source,'Missing validation receipt or source mismatch')
    need(receipt['files']=={name:{'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)} for name,data in expected.items()},'Validation artifact identities differ')
    return read(work/'summary.json')


def package(root, work, source):
    verify(root,work,source)
    names=['summary.json','details.json.gz','results.md','validation.json']
    target=work/(PREFIX+'-results.zip')
    if not target.exists():
        with ZipFile(target,'w',compression=ZIP_DEFLATED) as archive:
            for name in names:archive.write(work/name,name)
    with ZipFile(target) as archive:
        need(set(archive.namelist())==set(names) and archive.testzip() is None,'Return archive differs')
        need(all(archive.read(name)==(work/name).read_bytes() for name in names),'Return archive bytes differ')
    return target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['source-check','analyze','verify','package'])
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--source-revision',required=True)
    parser.add_argument('--script-sha256',required=True)
    args=parser.parse_args()
    root,work=args.root.resolve(),args.work.resolve()
    source=source_check(root,args.source_revision,args.script_sha256)
    need(root!=work and not work.is_relative_to(root) and not root.is_relative_to(work),'Source and outputs must be separate')
    if args.command=='source-check':print(json.dumps(source,indent=2))
    elif args.command=='package':print(package(root,work,source))
    else:
        result=(analyze if args.command=='analyze' else verify)(root,work,source)
        print(json.dumps({k:result['counts'][k] for k in ['source_fronts','image_presentations','object_presentations','retained','removed','retained_clipped','known_corner_transitions']},indent=2))


if __name__=='__main__':
    main()
