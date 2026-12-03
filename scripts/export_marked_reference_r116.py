#!/usr/bin/env python3
"""Export the pre-scoring R116 marked-boundary amendments without model code.

Only four bbox edges in three existing rows may change. Input image identity,
all other row bytes and every corner token are checked before the export.
The two reviewed photographs must remain outside the actual R113 TRAIN cohort.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

PARENT = 'data/reviews/fronts-2026-12-03-r111'
REFERENCE = 'data/reviews/fronts-2026-12-03-r116'
BASE_COMMIT = '61070af53b768fdc22325a7b978dce2f73429702'
PARENT_SHA = '1a1d4860d74a32317a5ad0dc3c849ea3a0bacac807059cd3640ce49960a236c9'
EDGES = {('new_000053', 1): {2: 752.},
         ('new_000088', 50): {3: 455.5},
         ('new_000088', 51): {0: 808., 1: 455.5}}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert not path.exists(), 'Preserve prior export: ' + str(path)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+'\n')

def parse(line):
    a = list(map(float, line.split()))
    assert len(a) == 11 and a[0] == 0 and a[7] in (0, 2) and a[10] in (0, 2)
    _, x, y, w, h, lx, ly, lv, rx, ry, rv = a
    return {'class_id': 0,
            'bbox_xyxy': [(x-w/2)*1280, (y-h/2)*720, (x+w/2)*1280, (y+h/2)*720],
            'keypoints': [[lx*1280, ly*720, int(lv)], [rx*1280, ry*720, int(rv)]]}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--mapping', type=Path, required=True)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--train-labels', type=Path, required=True)
    p.add_argument('--evidence', type=Path, required=True)
    a = p.parse_args()
    parent_path = a.repo/PARENT/'manifest.json'
    assert sha(parent_path) == PARENT_SHA
    parent = json.loads(parent_path.read_text())
    mapping = json.loads(a.mapping.read_text())
    assert mapping['parent_reference'] == PARENT
    assert mapping['edits'] == [
        {'image': im, 'reference_id': f'R{r:03d}', 'edges': {str(k):v for k,v in edges.items()}}
        for (im,r),edges in EDGES.items()]
    train_names = sorted(x.stem for x in a.train_labels.glob('*.txt'))
    assert len(train_names) == 142 and len(set(train_names)) == 142
    assert not set(parent['files']) & set(train_names), 'Development/TRAIN filename overlap'
    destination = a.repo/REFERENCE
    assert not destination.exists(), 'Do not overwrite an existing reference release'
    files, amendments, counts = {}, [], Counter()
    maximum_serialization_error = 0.
    for im, old in sorted(parent['files'].items()):
        original = a.repo/PARENT/old['path']
        assert sha(original) == old['sha256']
        image = a.images/(im+'.png')
        assert sha(image) == old['image_sha256']
        lines = original.read_text().splitlines(keepends=True)
        changed = []
        for r, line in enumerate(lines, 1):
            before = parse(line)
            n = sum(k[2] > 0 for k in before['keypoints'])
            counts[str(n)] += 1
            if (im,r) not in EDGES:
                continue
            edges = EDGES[im,r]
            requested = before['bbox_xyxy'].copy()
            for j,v in edges.items():
                requested[j] = v
            assert 0 <= requested[0] < requested[2] <= 1280
            assert 0 <= requested[1] < requested[3] <= 720
            tokens = line.split()
            indices = []
            if any(j in edges for j in (0,2)):
                tokens[1] = f'{(requested[0]+requested[2])/2/1280:.15f}'
                tokens[3] = f'{(requested[2]-requested[0])/1280:.15f}'
                indices += [1,3]
            if any(j in edges for j in (1,3)):
                tokens[2] = f'{(requested[1]+requested[3])/2/720:.15f}'
                tokens[4] = f'{(requested[3]-requested[1])/720:.15f}'
                indices += [2,4]
            new = ' '.join(tokens)+'\n'
            after = parse(new)
            for j,(x,y) in enumerate(zip(line.split(),new.split())):
                assert j in indices or x == y
            for x,y,v in after['keypoints']:
                if v:
                    assert requested[0] <= x <= requested[2] and requested[1] <= y <= requested[3]
            maximum_serialization_error = max(maximum_serialization_error,
                max(abs(x-y) for x,y in zip(after['bbox_xyxy'],requested)))
            amendments.append({'image':im,'reference_id':f'R{r:03d}',
                'before':before,'after':after,'after_requested_bbox_xyxy':requested,
                'edge_changes':{str(k):v for k,v in edges.items()},
                'serialized_token_indices':sorted(indices),
                'corner_policy':'All original corner tokens unchanged',
                'reason':mapping['reasons'][im+'/'+f'R{r:03d}']})
            lines[r-1] = new
            changed.append(r)
        output = destination/old['path']
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(''.join(lines).encode())
        originals = original.read_bytes().splitlines(keepends=True)
        result = output.read_bytes().splitlines(keepends=True)
        assert len(result) == len(originals)
        for r,(x,y) in enumerate(zip(originals,result),1):
            assert r in changed or x == y
            assert x.split()[5:] == y.split()[5:]
        files[im] = {'path':old['path'],'rows':len(lines),'bytes':output.stat().st_size,
                     'sha256':sha(output),'parent_sha256':sha(original),
                     'image_sha256':old['image_sha256'],'changed_rows':changed,'added_rows':[]}
    assert counts == Counter({'0':23,'1':60,'2':583})
    assert len(amendments) == 3 and maximum_serialization_error < 1e-8
    manifest = {'schema':'visible-front-reference-r116-v1','reference':'r116',
        'parent':PARENT,'parent_commit':BASE_COMMIT,'parent_manifest_sha256':PARENT_SHA,
        'mapping_sha256':sha(a.mapping),'export_script_sha256':sha(Path(__file__)),
        'clarification_source':'User green/cyan and purple marks in 478284.jpg and 478285.jpg',
        'evaluation_only':True,'development_only':True,'training_labels_modified':False,
        'expected_counts':{'images':20,'fronts':666,'known_corners':1226,'complete_pairs':583,
            'known_corner_groups':dict(sorted(counts.items())),'changed_images':2,
            'changed_existing_fronts':3,'added_fronts':0,'deleted_fronts':0},
        'amendments':amendments,'files':files,
        'serialization_max_absolute_error_px':maximum_serialization_error,
        'reviewed_without_edit':mapping['reviewed_without_edit'],
        'limits':['R022 and R051 already existed; no instance is appended or removed.',
                  'Thick screenshot strokes do not establish subpixel physical boundaries.',
                  'All existing row IDs, corner tokens and unamended row bytes are preserved.',
                  'Reference-only changes cannot demonstrate a trained detector improvement.',
                  'Filename disjointness is established; capture-session independence is not.']}
    dump(destination/'manifest.json',manifest)
    dump(a.evidence/'reference-freeze.json',{
        'schema':'reference-freeze-r116-v1','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'reference':REFERENCE,'manifest_sha256':sha(destination/'manifest.json'),
        'mapping_sha256':sha(a.mapping),'export_script_sha256':sha(Path(__file__)),
        'train_label_count':142,'train_names_sha256':hashlib.sha256(('\n'.join(train_names)+'\n').encode()).hexdigest(),
        'development_train_filename_overlap':[],
        'new_reference_scoring_calls_before_freeze':0,
        'nominal_replay':{'roles':['reference','candidate'],'heads':['one2one','one2many'],
            'images':20,'score_gate':'strict p > 0.25','match_iou':0.5,
            'prediction_changes':False,'require_exact_frozen_R111_baseline':True},
        'sensitivity':{'rule':'Each adopted edge separately at nominal minus 1 and plus 1 native pixel',
            'edges':[{'image':im,'reference_id':f'R{r:03d}','edge_index':j,'nominal':v}
                     for (im,r),ed in EDGES.items() for j,v in ed.items()],
            'variant_count':8,'heads':['one2one','one2many'],'roles':['reference','candidate'],
            'full_competition':True,'selection_by_metric':False,
            'annotation_precision_claim':'Descriptive sensitivity only, not a confidence interval',
            'known_corners':'Unchanged; a hypothetical perturbed box may fail to contain a fixed known corner'}})
    print(json.dumps({'manifest_sha256':sha(destination/'manifest.json'),
                      'counts':manifest['expected_counts'],'serialization_max_error_px':maximum_serialization_error}))

if __name__ == '__main__':
    main()
