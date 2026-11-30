#!/usr/bin/env python3
"""Current one-to-one ownership on eight fixed PR168 photographs; no training.

The R73 reference conditions assignment, while fixed-output matching remains a
separate operation. CPU outputs are compared explicitly with the saved T4
return; numerical correspondence is not called bitwise historical replay.
"""
import argparse
import ast
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
import numpy as np
import audit_score_assignment_r65 as native
import current_assignment_measurements_r74 as observer
from analyze_qfl_assignment_r90 import complete_state_hash, matrices, terms
from evaluate_pose import parse_pose_labels
from pose_checkpoint import get_recipe, recipe_identity
from run_corner_average_r58 import score_image_counting_clipped
from run_current_heads_r75 import mapped_records
from run_one2one_background_r94 import fixed_suppression, native_stage

ROOT = Path(__file__).resolve().parents[1]
INVENTORY_SHA = 'b2076c48cdb9d97cf99c2ad510b4a279e3ae0d07798778305394be45d6d1a513'
RETURN_COMMIT = '42a109b87e1d0f1c45855a00b17a714227ea35f2'
MODELS = {'reference': 'd4cba433d2089e87b002a31025285bde1d167bf0848db8711d6f7244cd4567a0',
          'candidate': '6b9924247aa911ee667a9795ac173dbc242d3f872aeac8be3fbd8c313807ab3d'}
NEW_LOSSES = ('new_000008/R007', 'new_000008/R035', 'new_000010/R014',
              'new_000010/R033', 'new_000011/R058', 'new_000056/R016',
              'new_000087/R048', 'new_000089/R042', 'new_000090/R040')
SPECIAL = ('new_000009/R056', 'new_000011/R057', 'new_000011/R060')
TARGETS = (*NEW_LOSSES, *SPECIAL)
COORDINATE_ATOL, PROBABILITY_ATOL = .01, 1e-5


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    payload = Path(path).read_bytes()
    return json.loads(gzip.decompress(payload) if str(path).endswith('.gz') else payload)


def save(path, value):
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    path.write_bytes(gzip.compress(payload, mtime=0) if path.suffix == '.gz' else payload)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def source_files():
    pending, seen = {Path(__file__).name}, set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        for node in ast.walk(ast.parse((ROOT / 'scripts' / name).read_text())):
            modules = [x.name for x in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            pending.update(m.split('.')[0] + '.py' for m in modules
                           if (ROOT / 'scripts' / (m.split('.')[0] + '.py')).is_file())
    return {'scripts/' + name: sha(ROOT / 'scripts' / name) for name in sorted(seen)}


def ious(boxes, gold):
    intersection = np.maximum(0, np.minimum(boxes[:, 2:], gold[2:]) -
                              np.maximum(boxes[:, :2], gold[:2])).prod(1)
    area = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(1)
    return intersection / np.maximum(area + np.prod(gold[2:] - gold[:2]) - intersection, 1e-12)


def run(args):
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    need(not args.output.exists(), 'Existing diagnostic preserved; choose a fresh output directory')
    args.output.mkdir(parents=True)
    args.work.mkdir(parents=True, exist_ok=True)
    evidence = args.evidence
    need(sha(evidence / 'inventory.json') == INVENTORY_SHA, 'PR168 inventory identity differs')
    inventory = read(evidence / 'inventory.json')
    for name, bound in inventory.items():
        path = evidence / name
        need(path.stat().st_size == bound['bytes'] and sha(path) == bound['sha256'],
             'Bound PR168 input differs: ' + name)
    plan, archived = read(evidence / 'staging.json'), read(evidence / 'evaluation/details.json.gz')
    returned_summary = read(evidence / 'evaluation/summary.json')
    need(returned_summary['model_sha256'] == MODELS, 'Model identities differ')
    recipe = get_recipe(plan['recipe']['recipe_id'])
    need(recipe_identity(plan['recipe']['recipe_id']) == plan['recipe'], 'Recipe identity differs')
    package = Path(ultralytics.__file__).parent
    for name, expected in returned_summary['native_evaluation_sources'].items():
        need(sha(package / name) == expected, 'Native source differs: ' + name)
    preflight = {'native_contract': native.native_contract(),
                 'observer_synthetic': observer.synthetic_preflight()}
    source = source_files()
    selectors = {role: {c['reference_id']: c for c in archived['references']['r73'][role]['one2one']['cases']}
                 for role in MODELS}
    misses = read(ROOT / 'docs/thesis/evidence/r94-return-misses/misses.json.gz')['r73']
    candidate_misses = {r['reference_id']: r for r in misses['candidate']}
    need(all(selectors['reference'][t]['detected'] and not selectors['candidate'][t]['detected']
             for t in NEW_LOSSES), 'New-loss selector membership differs')
    fixed_anchors = {}
    for target in TARGETS:
        roles = {}
        old = selectors['reference'][target]['anchor']
        if old is not None:
            roles.setdefault(old, []).append('archived_control_match')
        case = candidate_misses[target]
        for key in ('best_raw_iou', 'highest_score_eligible'):
            if case[key] is not None:
                roles.setdefault(case[key]['anchor'], []).append('archived_candidate_' + key)
        if target == 'new_000009/R056':
            roles.setdefault(10156, []).append('archived_candidate_suppressor')
        fixed_anchors[target] = roles
    image_ids = sorted({t.split('/')[0] for t in TARGETS})
    need(len(image_ids) == 8, 'Fixed photograph inventory differs')
    entries = {row['id']: row for row in plan['roles']['reference'] if row['id'] in image_ids}
    inputs, labels, gold = {}, {}, {}
    for identity in image_ids:
        row = entries[identity]
        image = args.assets / row['image_source']
        label = evidence / 'references/r73/labels' / (identity + '.txt')
        need(sha(image) == row['image_sha256'] and sha(label) == plan['references']['r73']['labels'][identity]['sha256'],
             'Photo/reference identity differs')
        image_out, label_out = args.work / 'dataset' / row['image'], args.work / 'dataset/labels/r73' / label.name
        image_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image, image_out)
        shutil.copyfile(label, label_out)
        inputs[identity] = {'image_sha256': sha(image), 'reference_sha256': sha(label)}
        labels[identity] = {**row, 'label': 'labels/r73/' + label.name}
        gold[identity] = parse_pose_labels(label.read_text(), 1280, 720, identity)
    trace = {(r['role'], r['image_id']): r for r in read(evidence / 'evaluation/traces.json') if r['head'] == 'one2one'}
    saved_arrays = np.load(evidence / 'evaluation/native-stage-arrays.npz')
    arrays, cases, observations, states = {}, {}, [], {}
    for role in MODELS:
        checkpoint = args.models / (role + '-last.pt')
        need(sha(checkpoint) == MODELS[role], 'Complete checkpoint hash differs')
        model = YOLO(str(checkpoint)).model.float().to('cpu').eval().requires_grad_(False)
        model.args = get_cfg(overrides={**recipe, 'task': 'pose', 'mode': 'train'})
        head = model.model[-1]
        need(type(head).__name__ == 'Pose26' and head.reg_max == 1 and head.nc == 1
             and list(head.kpt_shape) == [2, 3], 'Head contract differs')
        before = complete_state_hash(model)
        criterion = model.init_criterion()
        need(type(criterion).__name__ == 'E2ELoss', 'Native two-head criterion required')
        branch = criterion.one2one
        head.max_det, head.agnostic_nms = 300, False
        calls = []
        hook = model.register_forward_pre_hook(lambda module, arguments: calls.append(list(arguments[0].shape)))
        cases[role] = {}
        with torch.inference_mode():
            for identity in image_ids:
                batch = native.input_batch(args.work, labels[identity], 'cpu')
                input_sha = hashlib.sha256(batch['img'].numpy().tobytes()).hexdigest()
                need(input_sha == trace[role, identity]['input_tensor_sha256'], 'Input tensor differs from return')
                head.end2end = False
                _, raw = model(batch['img'])
                data = observer.observe(branch, raw['one2one'], batch)
                head.end2end = True
                decoded = head._inference(raw['one2one'])
                current = decoded.detach().cpu().numpy()
                prior = saved_arrays[role + '/one2one/' + identity + '/decoded']
                delta = np.abs(current - prior)
                coordinate = float(delta[:, [0, 1, 2, 3, 5, 6, 8, 9]].max())
                probability = float(delta[:, [4, 7, 10]].max())
                within_bounds = coordinate <= COORDINATE_ATOL and probability <= PROBABILITY_ATOL
                input_matrix, original_matrix = matrices(data)
                need(np.max(np.abs(input_matrix - current[0].T)) <= 1e-4,
                     'Observer and native decoded predictions differ')
                stage = head.postprocess(decoded.permute(0, 2, 1))
                _, _, pool = head.get_topk_index(decoded[:, 4:5].permute(0, 2, 1), 300)
                rows, selected, _ = native_stage(stage.detach().cpu().numpy(), 'one2one')
                native_ids = pool[0, selected].tolist()
                predictions, suppression = fixed_suppression(mapped_records(rows.numpy()), 'one2one')
                final_ids = [native_ids[i] for i in suppression['retained_native_prediction_indices']]
                score = score_image_counting_clipped(gold[identity], predictions, 1280, 720, .5, .5)
                matched = {p['gold_index']: final_ids[p['prediction_index']] for p in score['matches']}
                old_matches = {r['reference_index']: r['anchor'] for r in selectors[role].values()
                               if r['image'] == identity and r['detected']}
                nominal = observer.nominal_targets((args.work / 'dataset' / labels[identity]['label']).read_text(), identity)
                obs = observer.image_record(data, 'development', identity, 'one2one', branch, input_sha)
                obs.update(checkpoint=role, correspondence={'coordinate_max_abs_px': coordinate,
                    'probability_max_abs': probability, 'bitwise_equal': bool(np.array_equal(current, prior)),
                    'all_19320_anchors_within_declared_bounds': within_bounds},
                    final_anchor_ids_equal_to_return=final_ids == archived['final_anchor_ids'][role]['one2one'][identity],
                    matched_reference_ids_equal_to_return=set(matched) == set(old_matches),
                    fresh_score_counts={k: score[k] for k in ('tp', 'fn', 'fp', 'duplicate_fp', 'other_fp')})
                observations.append(obs)
                common = role + '/' + identity + '/'
                owner = data['gt'].numpy().astype(np.int32)
                owner[~data['fg'].numpy().astype(bool)] = -1
                for key, value in {'original_predictions': original_matrix, 'q': data['q'].numpy(),
                        'foreground': data['fg'].numpy().astype(bool), 'owner': owner}.items():
                    arrays[common + key] = value
                for target in (t for t in TARGETS if t.startswith(identity + '/')):
                    gi = int(target.rsplit('R', 1)[1]) - 1
                    overlap = ious(original_matrix[:, :4], np.asarray(gold[identity][gi]['bbox_xyxy']))
                    eligible = np.flatnonzero(overlap >= .50)
                    highest = int(eligible[np.argmax(original_matrix[eligible, 4])]) if len(eligible) else None
                    best = int(np.argmax(overlap))
                    assigned = np.flatnonzero((owner == gi) & data['fg'].numpy().astype(bool)).tolist()
                    need(len(assigned) <= 1, 'Final native one-to-one owner has multiple anchors')
                    selected_roles = {int(a): list(v) for a, v in fixed_anchors[target].items()}
                    for a, name in [(a, 'current_assigned_positive') for a in assigned] + [(best, 'current_best_iou')] + ([(highest, 'current_highest_score_eligible')] if highest is not None else []):
                        selected_roles.setdefault(a, []).append(name)
                    records = []
                    for a, names in sorted(selected_roles.items()):
                        record = observer.case_record(data, {'anchor_index': a,
                            'descriptive_reference_id': target, 'selection_roles': names}, 'development', identity, nominal)
                        _, _, gradients = terms([record['logit']], [record['q']], [record['foreground']])
                        objective = 'qfl_beta2' if role == 'reference' else 'background_half_bce_qfl'
                        record.update(reference_iou=float(overlap[a]), in_native_top300=a in pool[0].tolist(),
                            above_025=bool(original_matrix[a, 4] > .25), in_final=a in final_ids,
                            saved_return_same_lattice_anchor_correspondence={
                                'coordinate_max_abs_px': float(delta[0, [0, 1, 2, 3, 5, 6, 8, 9], a].max()),
                                'probability_max_abs': float(delta[0, [4, 7, 10], a].max()),
                                'within_declared_bounds': bool(
                                    delta[0, [0, 1, 2, 3, 5, 6, 8, 9], a].max() <= COORDINATE_ATOL
                                    and delta[0, [4, 7, 10], a].max() <= PROBABILITY_ATOL)},
                            snapshot_classification_objective=objective,
                            conditional_objective_logit_gradient_before_branch_weight=float(gradients[objective][0] * data['native_class_gain'] / data['normalizer']))
                        records.append(record)
                    cases[role][target] = {'group': 'nine_new_losses' if target in NEW_LOSSES else 'residual_case',
                        'known_corners': nominal[gi]['known_corners'], 'archived_detected': selectors[role][target]['detected'],
                        'current_detected': gi in matched, 'current_matched_anchor': matched.get(gi),
                        'current_native_assigned_anchors': assigned, 'current_best_iou': float(overlap[best]),
                        'current_highest_score_eligible_anchor': highest, 'eligible_raw_count': len(eligible),
                        'eligible_raw_foreground_same_owner': int(np.sum(owner[eligible] == gi)),
                        'eligible_raw_foreground_other_owner': int(np.sum((owner[eligible] >= 0) & (owner[eligible] != gi))),
                        'eligible_raw_background': int(np.sum(owner[eligible] < 0)), 'anchors': records}
                print(role, identity, 'assignment observed', flush=True)
        hook.remove()
        after = complete_state_hash(model)
        need(before == after and calls == [[1, 3, 736, 1280]] * 8 and
             all(not p.requires_grad and p.grad is None for p in model.parameters()) and
             all(not module.training for module in model.modules()), 'Frozen state or forward scope changed')
        states[role] = {'before': before, 'after': after, 'image_forwards': len(calls),
                        'optimizer_updates': 0, 'model_backwards': 0}
        del model, criterion
    need(source_files() == source, 'Source changed during diagnostic')
    np.savez_compressed(args.output / 'assignment-arrays.npz', **arrays)
    save(args.output / 'cases.json.gz', cases)
    save(args.output / 'images.json', observations)
    source_bindings = {'inventory.json': INVENTORY_SHA,
        **{name: sha(evidence / name) for name in ('staging.json', 'evaluation/summary.json',
           'evaluation/details.json.gz', 'evaluation/native-stage-arrays.npz', 'evaluation/traces.json')}}
    summary = {'schema': 'returned-assignments-r96-v1', 'status': 'completed',
        'scope': 'Current frozen PR168-checkpoint one-to-one assignment under R73 on eight fixed development photographs. Not historical training replay, R95 results, calibration or a model improvement.',
        'return_commit': RETURN_COMMIT, 'checkpoint_sha256': MODELS, 'verified_inventory_members': len(inventory),
        'input_bindings': source_bindings, 'photographs': inputs, 'target_ids': list(TARGETS),
        'preflight': preflight, 'source_files_sha256': source, 'states': states,
        'image_forwards': 16, 'native_assignment_records': 16, 'optimizer_updates': 0, 'model_backwards': 0,
        'coordinate_correspondence_bound_px': COORDINATE_ATOL,
        'probability_correspondence_bound': PROBABILITY_ATOL,
        'maximum_coordinate_delta_px': max(r['correspondence']['coordinate_max_abs_px'] for r in observations),
        'maximum_probability_delta': max(r['correspondence']['probability_max_abs'] for r in observations),
        'all_final_anchor_ids_equal': all(r['final_anchor_ids_equal_to_return'] for r in observations),
        'all_matched_reference_ids_equal': all(r['matched_reference_ids_equal_to_return'] for r in observations),
        'all_raw_values_within_declared_correspondence_bounds': all(
            r['correspondence']['all_19320_anchors_within_declared_bounds'] for r in observations),
        'bitwise_return_replay': all(r['correspondence']['bitwise_equal'] for r in observations),
        'evidence_sha256': {name: sha(args.output / name) for name in ('cases.json.gz', 'images.json', 'assignment-arrays.npz')}}
    summary['new_loss_highest_eligible_assignment'] = {}
    for role in MODELS:
        result = []
        for target in NEW_LOSSES:
            case = cases[role][target]
            highest = next(r for r in case['anchors'] if 'current_highest_score_eligible' in r['selection_roles'])
            assigned = next((r for r in case['anchors'] if 'current_assigned_positive' in r['selection_roles']), None)
            result.append({'reference': target, 'highest_eligible_anchor': highest['anchor_index'],
                'p': highest['p'], 'q': highest['q'], 'foreground': highest['foreground'],
                'owner': highest['owner_target_id'], 'reference_iou': highest['reference_iou'],
                'assigned_positive': {k: assigned[k] for k in ('anchor_index', 'p', 'q', 'reference_iou')}
                    if assigned else None})
        summary['new_loss_highest_eligible_assignment'][role] = result
    save(args.output / 'summary.json', summary)
    print(json.dumps({k: summary[k] for k in ('status', 'image_forwards', 'maximum_coordinate_delta_px',
        'maximum_probability_delta', 'all_final_anchor_ids_equal', 'all_matched_reference_ids_equal')}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('evidence', 'assets', 'models', 'work', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
