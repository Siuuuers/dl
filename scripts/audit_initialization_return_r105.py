#!/usr/bin/env python3
"""Audit the returned R104 files and replay saved detections without a model call."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

sys.dont_write_bytecode = True
import run_initialization_r104 as executed
from run_current_heads_r75 import mapped_records

SOURCE = '007cecb6e3918b1a1299c31a647648915aa2f0e0'
RESULT = 'e6a08a907bf674f25ede7ee793621e5311230297'
ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def packed(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def overlap(first, second):
    w = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    h = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = w * h
    union = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    union += max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1]) - intersection
    return intersection / union if union > 0 else 0.0


def independent_image(gold, predictions):
    """Independent confidence-ordered matching and complete-pair counting."""
    remaining = set(range(len(gold)))
    matched, pairs = {}, []
    for pi in sorted(range(len(predictions)), key=lambda i: (-predictions[i]['confidence'], i)):
        box = predictions[pi]['bbox_xyxy']
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        eligible = [(overlap(box, gold[gi]['bbox_xyxy']), gi) for gi in remaining
                    if predictions[pi]['class_id'] == gold[gi]['class_id']]
        eligible = [item for item in eligible if item[0] >= .5]
        if eligible:
            _, gi = min(eligible, key=lambda item: (-item[0], item[1]))
            remaining.remove(gi)
            matched[gi] = pi
    unpaired = [pi for pi in range(len(predictions)) if pi not in matched.values()]
    duplicates = [pi for pi in unpaired if any(
        predictions[pi]['class_id'] == gold[gi]['class_id'] and
        overlap(predictions[pi]['bbox_xyxy'], gold[gi]['bbox_xyxy']) >= .5 for gi in matched)]
    for gi, target in enumerate(gold):
        if not all(point[2] == 2 for point in target['keypoints']):
            continue
        prediction = predictions[matched[gi]] if gi in matched else None
        points = prediction['keypoints'] if prediction is not None else None
        usable = points is not None and all(
            all(math.isfinite(float(v)) for v in point) and point[2] >= .5 and
            0 <= point[0] < 1280 and 0 <= point[1] < 720 for point in points)
        error = max(math.hypot(point[0] - g[0], point[1] - g[1])
                    for point, g in zip(points, target['keypoints'])) if usable else None
        pairs.append({'gold_index': gi, 'detected': gi in matched, 'usable': usable,
                      'within5': error is not None and error <= 5,
                      'within10': error is not None and error <= 10})
    return {'matches': matched, 'unmatched_gold': sorted(remaining),
            'duplicates': duplicates, 'unmatched_predictions': unpaired, 'pairs': pairs}


def numpy_native(decoded, head, pool):
    """Replay the recorded single-class native filtering in float32 NumPy.

    This is not a rerun of the pinned Torchvision operator. Exact agreement of
    the returned above-cutoff rows is checked separately for every image.
    """
    if head == 'one2one':
        ids = pool[decoded[0, 4, pool] > .25]
        rows = np.concatenate((decoded[0, :4, :][:, ids].T,
            decoded[0, 4, ids, None], np.zeros((len(ids), 1), np.float32),
            decoded[0, 5:, :][:, ids].T), axis=1)
        return rows, ids, len(ids)
    ids = np.flatnonzero(decoded[0, 4] > np.float32(.001))
    boxes = decoded[0, :4, :][:, ids].T.copy()
    centres, half = boxes[:, :2].copy(), boxes[:, 2:] / np.float32(2)
    boxes[:, :2], boxes[:, 2:] = centres - half, centres + half
    scores = decoded[0, 4, ids]
    order = np.argsort(-scores, kind='stable')
    selected = []
    while len(order) and len(selected) < 300:
        first, rest = int(order[0]), order[1:]
        selected.append(first)
        if not len(rest):
            break
        lo = np.maximum(boxes[first, :2], boxes[rest, :2])
        hi = np.minimum(boxes[first, 2:], boxes[rest, 2:])
        wh = np.maximum(hi - lo, np.float32(0))
        inter = wh[:, 0] * wh[:, 1]
        area_first = (boxes[first, 2] - boxes[first, 0]) * (boxes[first, 3] - boxes[first, 1])
        area_rest = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        union = area_first + area_rest - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[iou <= np.float32(.70)]
    low_count = len(selected)
    chosen = np.asarray([i for i in selected if scores[i] > np.float32(.25)], np.int64)
    selected_ids = ids[chosen]
    rows = np.concatenate((boxes[chosen], scores[chosen, None],
        np.zeros((len(chosen), 1), np.float32), decoded[0, 5:, :][:, selected_ids].T), axis=1)
    return rows, selected_ids, low_count


def audit(root, returned, models, reassembly):
    staging, summary = read(returned / 'staging.json'), read(returned / 'evaluation/summary.json')
    require(staging['source'] == summary['source'] == SOURCE, 'Source differs')
    require(summary['staging_sha256'] == digest((returned / 'staging.json').read_bytes()), 'Staging hash differs')
    require(staging['protocol'] == summary['protocol'] == executed.protocol(), 'Protocol differs')
    require(read(returned / 'protocol.json') == executed.protocol(), 'Packaged protocol differs')
    require(digest((returned / 'protocol.json').read_bytes()) == staging['protocol_sha256'], 'Protocol bytes differ')
    checked_sources = {}
    for relative, expected in staging['source_files_sha256'].items():
        supplied = (returned / 'source' / relative).read_bytes()
        published = subprocess.check_output(['git', 'show', SOURCE + ':' + relative], cwd=root)
        require(digest(supplied) == digest(published) == expected, 'Source file differs: ' + relative)
        require(digest((root / relative).read_bytes()) == expected, 'Local executable dependency differs: ' + relative)
        checked_sources[relative] = expected
    for relative, expected in staging['provenance_sha256'].items():
        require(digest((returned / 'inputs' / relative).read_bytes()) == expected, 'Provenance differs: ' + relative)
    for name, expected in summary['evidence_sha256'].items():
        require(digest((returned / 'evaluation' / name).read_bytes()) == expected, 'Evaluation file differs: ' + name)
    require(summary['actual_forward_calls'] == 40, 'Recorded evaluation forward count differs')
    for role in ('reference', 'candidate'):
        receipt = read(returned / role / 'receipt.json')
        model_hash = digest((models / (role + '-last.pt')).read_bytes())
        require(model_hash == receipt['artifacts']['fit/weights/last.pt'] == summary['model_sha256'][role], 'Model binding differs')
        require(summary['runtime'] == receipt['runtime'], 'Evaluation/training runtime differs')
        state = summary['states'][role]
        require(state['before_sha256'] == state['after_sha256'] and state['image_forwards'] == 20
                and state['warmup_forwards'] == state['optimizer_updates'] == state['model_backwards'] == 0,
                'Recorded frozen inference scope differs')
    refs, ref_sources = executed.references_and_sources(root)
    for name, reference in ref_sources.items():
        require(digest((returned / 'references' / name / 'manifest.json').read_bytes()) == reference['manifest_sha256'], 'Reference manifest differs')
        for identity, entry in reference['labels'].items():
            require(digest((returned / 'references' / name / 'labels' / (identity + '.txt')).read_bytes()) == entry['sha256'], 'Reference label differs')

    native = packed(returned / 'evaluation/native-predictions.json.gz')
    saved = packed(returned / 'evaluation/details.json.gz')
    measurement, details = executed.score_outputs(root, native['predictions'], native['anchor_ids'])
    require(measurement == summary['measurement'] and details == saved, 'Full saved scoring replay differs')
    independent_rows = []
    for role in ('reference', 'candidate'):
        for head in ('one2one', 'one2many'):
            totals = {'fronts': 0, 'matches': 0, 'misses': 0, 'duplicates': 0, 'other_extras': 0,
                      'complete_pairs': 0, 'within5': 0, 'within10': 0}
            cases = saved['references']['r102'][role][head]
            for image, gold in refs['r102'].items():
                result = independent_image(gold, saved['predictions'][role][head][image])
                actual = cases['per_image'][image]
                require(result['matches'] == {r['gold_index']:r['prediction_index'] for r in actual['matches']}, 'Independent match identities differ')
                require(result['unmatched_gold'] == actual['unmatched_gold_indices'], 'Independent misses differ')
                require(result['duplicates'] == actual['duplicate_prediction_indices'], 'Independent duplicates differ')
                totals['fronts'] += len(gold)
                totals['matches'] += len(result['matches'])
                totals['misses'] += len(result['unmatched_gold'])
                totals['duplicates'] += len(result['duplicates'])
                totals['other_extras'] += len(result['unmatched_predictions']) - len(result['duplicates'])
                totals['complete_pairs'] += len(result['pairs'])
                for threshold in (5, 10):
                    totals['within' + str(threshold)] += sum(p['within' + str(threshold)] for p in result['pairs'])
            expected = measurement['references']['r102'][role][head]
            require([totals[k] for k in ('misses','duplicates','other_extras')] ==
                    [expected['detection'][k] for k in ('fn','duplicate_fp','other_fp')], 'Independent detection totals differ')
            require(all(totals['within'+str(n)] == expected['pairs']['within'+str(n)] for n in (5,10)), 'Independent pair totals differ')
            independent_rows.append({'role':role,'head':head,**totals})

    traces = read(returned / 'evaluation/traces.json')
    require(len(traces) == 80 and len({(t['role'],t['head'],t['image_id']) for t in traces}) == 80, 'Trace inventory differs')
    stage_results, input_hashes = [], {}
    with np.load(returned / 'evaluation/native-stage-arrays.npz', allow_pickle=False) as raw:
        require(len(raw.files) == 400, 'Array inventory differs')
        for trace in traces:
            key, role, head, image = trace['array_prefix'], trace['role'], trace['head'], trace['image_id']
            decoded, stage, pool = [raw[key+'/'+k] for k in ('decoded','stage_input','pool_anchor_ids')]
            require(decoded.shape == (1,11,19320) and decoded.dtype == np.float32 and np.isfinite(decoded).all(), 'Dense tensor contract differs')
            require(digest(decoded.tobytes()) == trace['full_decoded_sha256'], 'Dense tensor hash differs')
            if head == 'one2one':
                reconstruction = np.concatenate((decoded[0,:4,:][:,pool].T,decoded[0,4,pool,None],
                    np.zeros((300,1),np.float32),decoded[0,5:,:][:,pool].T),axis=1)
                require(stage.shape == (1,300,12) and len(set(pool.tolist())) == 300 and np.array_equal(stage[0], reconstruction), 'Top300 mapping differs')
                require(decoded[0,4,pool].min() >= np.delete(decoded[0,4],pool).max(), 'Top300 larger score omitted')
            else:
                require(np.array_equal(stage,decoded) and np.array_equal(pool,np.arange(19320)), 'One-to-many pool differs')
            rows, ids, low_count = numpy_native(decoded,head,pool)
            exact_rows = np.array_equal(rows,raw[key+'/preclip_rows'])
            exact_ids = ids.tolist() == raw[key+'/selected_anchor_ids'].tolist() == native['anchor_ids'][role][head][image]
            require(exact_rows and exact_ids, 'Independent above-cutoff native stage differs: '+key)
            require(low_count == trace['native_low_floor_outputs'], 'Native low-floor count differs: '+key)
            require(mapped_records(rows) == native['predictions'][role][head][image], 'Inverse letterbox differs')
            input_hashes.setdefault(image,set()).add(trace['input_tensor_sha256'])
            stage_results.append({'role':role,'head':head,'image':image,'above_cutoff_rows':len(rows),
                'low_floor_count':low_count,'exact_preclip_rows':exact_rows,'exact_selected_anchor_ids':exact_ids})
    require(len(input_hashes) == 20 and all(len(v)==1 for v in input_hashes.values()), 'Evaluation input pairing differs')
    return {'schema':'r105-initialization-return-audit-v1','status':'passed','source_commit':SOURCE,
        'result_commit':RESULT,'reassembly':read(reassembly),'source_files_verified':checked_sources,
        'source_file_count':len(checked_sources),'evaluation_file_hashes':summary['evidence_sha256'],
        'exact_original_scorer_replay':True,'independent_matching_and_pair_counting':True,
        'rows':independent_rows,'stage_replays':stage_results,'all_80_stage_rows_and_selected_anchors_exact':True,
        'native_replay_scope':'Independent NumPy single-class score/top300/NMS arithmetic agrees with all saved above-cutoff rows and anchors. The native Torchvision operator was not executed.',
        'paired_input_hashes':{k:next(iter(v)) for k,v in sorted(input_hashes.items())},
        'runtime':{'python':platform.python_version(),'numpy':np.__version__},
        'audit_model_forwards':0,'audit_optimizer_updates':0,'audit_model_deserialization':False,
        'producer_inference_claim':'Receipts record 40 model image forwards and unchanged evaluation model state. Audit replays saved arrays rather than re-executing models.',
        'reference':'R102, 658 fronts and 583 complete pairs on 20 reused development images'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--return-root',type=Path,required=True)
    parser.add_argument('--models-dir',type=Path,required=True)
    parser.add_argument('--reassembly-receipt',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=audit(ROOT,args.return_root.resolve(),args.models_dir.resolve(),args.reassembly_receipt.resolve())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':result['status'],'rows':result['rows'],'stage_replays':len(result['stage_replays'])},indent=2))


if __name__ == '__main__':
    main()
