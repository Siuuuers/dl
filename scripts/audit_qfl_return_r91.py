#!/usr/bin/env python3
"""Read-only independent NumPy audit of the PR165 cached result.

Only the two requested audit deliverables are written. No model is loaded.
"""
import argparse
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--return-dir',required=True,type=Path,help='Directory containing the extracted PR165 inner archive')
parser.add_argument('--output',type=Path,default=ROOT/'docs/thesis/evidence/qfl-assignment-r91',help='Directory for audit.json and audit.md')
args=parser.parse_args()
WORK=args.return_dir.resolve()
OUT=args.output.resolve()
if not __debug__:
    raise RuntimeError('Do not run this evidence audit with Python optimization enabled.')
if OUT==WORK or OUT.is_relative_to(WORK):
    raise ValueError('Keep generated audit artifacts outside the extracted return directory.')
sys.path.insert(0, str(ROOT / 'scripts'))
from evaluate_pose import parse_pose_labels
from run_corner_average_r58 import score_image_counting_clipped
from analyze_duplicate_audit_r66 import matching_bound, select_outputs


def read(name):
    payload = (WORK / name).read_bytes()
    return json.loads(gzip.decompress(payload) if name.endswith('.gz') else payload)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a, b, atol=1e-12, rtol=1e-10):
    assert math.isclose(float(a), float(b), abs_tol=atol, rel_tol=rtol), (a, b)


def terms(z, q, fg, scale):
    # Independently stated derivative, without calling the r90 implementation.
    p = math.exp(-float(np.logaddexp(0., -z)))
    ce = float(np.logaddexp(0., z)) - q*z
    r = p-q
    lq = r*r*ce
    gq = r*r*r + 2*r*p*(1-p)*ce
    ls = {'native_bce': ce, 'qfl_beta2': lq,
          'global_half_bce_qfl': (ce+lq)/2,
          'background_half_bce_qfl': lq if fg else (ce+lq)/2}
    gs = {'native_bce': r, 'qfl_beta2': gq,
          'global_half_bce_qfl': (r+gq)/2,
          'background_half_bce_qfl': gq if fg else (r+gq)/2}
    return p, {k: {'loss': ls[k]*scale, 'logit_derivative': gs[k]*scale} for k in ls}


def group_key(row, rule, category):
    return row['checkpoint'], row['reference'], category, rule


def add_group(groups, key, row, objectives):
    if key not in groups:
        groups[key] = dict(zip(('checkpoint', 'reference', 'category', 'rule'), key))
        groups[key].update(cases=0, mapped=0, unavailable=0, native_foreground=0,
                           native_background=0, foreground_zero_q=0, positive_q=0,
                           q_above025=0, objectives={})
    g=groups[key]; a=row['current_anchor']
    g['cases'] += 1
    if a is None:
        g['unavailable'] += 1
        return
    g['mapped'] += 1
    g['native_foreground'] += int(a['native_foreground'])
    g['native_background'] += int(not a['native_foreground'])
    g['foreground_zero_q'] += int(a['native_foreground'] and a['q']==0)
    g['positive_q'] += int(a['q']>0)
    g['q_above025'] += int(a['q']>.25)
    for name, obj in objectives.items():
        x=g['objectives'].setdefault(name, dict(normalized_loss_sum=0.,gradient_signed_sum=0.,
                                               increase_score_mass=0.,decrease_score_mass=0.))
        x['normalized_loss_sum'] += obj['loss']
        x['gradient_signed_sum'] += obj['logit_derivative']
        x['increase_score_mass'] += max(-obj['logit_derivative'],0.)
        x['decrease_score_mass'] += max(obj['logit_derivative'],0.)


summary=read('summary.json'); cases=read('output-cases.json.gz'); plan=read('plan.json')
assert summary['schema']=='qfl-assignment-r90-results-v1' and summary['status']=='completed'
assert summary['source']['commit']=='9f8c710fb2f14f14c9508c3206af905088e1a239'
assert summary['source']['script_sha256']=='dd31cbe8bafec5fe866d7f6e5ec2cea20a82886ca091990694f28db82dce356a'
assert summary['protocol']['checkpoints']=={
    'native':'15d7c97d5c58f16e40462807231c7bb01a5ee9a719225cb756493e1b41714d67',
    'qfl':'8760602df814f47685dde25a2e389a554f623a7280473c90d5e94a0f30fe519f'}
helper_paths=sorted({Path(m.__file__).resolve() for m in list(sys.modules.values())
    if getattr(m,'__file__',None) and Path(m.__file__).resolve().parent==ROOT/'scripts'
    and Path(m.__file__).resolve()!=Path(__file__).resolve()})
helper_hashes={str(p.relative_to(ROOT)):sha(p) for p in helper_paths}
assert helper_hashes and all(summary['source']['files_sha256'].get(p)==h for p,h in helper_hashes.items())
images=read('images.json'); selectors=read('selectors.json'); calls=read('calls.json')
miss_roles=read('miss-recovery-roles.json.gz'); support=read('archived-support-cases.json.gz')
raw=read('raw-files.json'); states=read('states.json'); replay=read('operating-replay.json.gz')
entries=plan['entries']; names=[e['id'] for e in entries]
refs=('r50','r73'); roles=('native','qfl'); branches=('one2many','one2one')
assert len(entries)==20 and len(set(names))==20
assert calls==[[r,i] for r in roles for i in names]
expected_obs=[(r,i,b,f) for r in roles for i in names for b in branches for f in refs]
assert [(x['checkpoint'],x['image_id'],x['branch'],x['reference']) for x in images]==expected_obs
obs={(x['checkpoint'],x['image_id'],x['branch'],x['reference']):x for x in images}
case_by={(x['checkpoint'],x['reference'],x['image_id'],x['prediction_index']):x for x in cases}
assert len(case_by)==2820
rows_by=collections.defaultdict(list)
for c in cases: rows_by[c['checkpoint'],c['reference'],c['image_id']].append(c)
case_objectives={}; raw_checks=[]; correspondence=[]; gradients_max_error=0.
counterfactual_targets={}; mechanism_case_checks=0; support_correspondence=[]
native_quality_max_abs=0.; native_alignment_max_abs=0.
q_reconstruction_max_abs=0.; norm_max_abs=0.; native_p_max_abs=0.

for role in roles:
    assert (WORK/raw[role]['filename']).stat().st_size==raw[role]['bytes']
    assert sha(WORK/raw[role]['filename'])==raw[role]['sha256']
    with np.load(WORK/raw[role]['filename'],allow_pickle=False) as cache:
        for image in names:
            # Reconstruct the whole-record, bounded correspondence independently.
            original=cache[f'{image}/one2many/original_predictions']
            all_selected=[]
            for c in rows_by[role,'r50',image]:
                p=c['saved_prediction']
                target=np.array(p['bbox_xyxy']+[p['confidence']]+sum(p['keypoints'],[]),dtype=np.float64)
                atol=np.array([.01]*4+[1e-5]+[.01,.01,1e-5]*2)
                delta=np.abs(original-target)
                chosen=np.flatnonzero(np.all(delta<=atol,axis=1))
                assert len(chosen)==1
                a=int(chosen[0]); all_selected.append(a)
                assert a==c['correspondence']['anchor_index']
                coords=[0,1,2,3,5,6,8,9]; probs=[4,7,10]
                correspondence.append(dict(checkpoint=role,image_id=image,
                    anchor_index=a,coordinates=float(delta[a,coords].max()),
                    probabilities=float(delta[a,probs].max()),
                    bitwise=bool(np.array_equal(original[a],target))))
            assert len(all_selected)==len(set(all_selected))
            support_selected=[]
            for c in (s for s in support if s['checkpoint']==role and s['reference']=='r50' and s['image_id']==image):
                p=c['saved_prediction']
                if p is None:
                    assert c['correspondence']['status']=='unavailable_no_archived_support'
                    support_correspondence.append('unavailable_no_archived_support')
                    continue
                target=np.array(p['bbox_xyxy']+[p['confidence']]+sum(p['keypoints'],[]),dtype=np.float64)
                atol=np.array([.01]*4+[1e-5]+[.01,.01,1e-5]*2)
                chosen=np.flatnonzero(np.all(np.abs(original-target)<=atol,axis=1))
                assert len(chosen)==1 and int(chosen[0])==c['correspondence']['anchor_index']
                support_correspondence.append('unique_within_fixed_bounds')
                support_selected.append((int(chosen[0]),p['native_record_index']))
            assert all(len({old for aa,old in support_selected if aa==a})==1 for a,_ in support_selected)
            for branch in branches:
                common=f'{image}/{branch}/'; z=cache[common+'logits']
                assert z.dtype==np.float32 and z.shape==(19320,) and np.isfinite(z).all()
                nativep=cache[common+'native_probabilities']
                p64=np.exp(-np.logaddexp(0.,-z.astype(np.float64)))
                native_p_max_abs=max(native_p_max_abs,float(np.abs(p64-nativep).max()))
                assert np.allclose(p64,nativep,rtol=3e-6,atol=1e-7)
                for ref in refs:
                    prefix=common+ref+'/'; record=obs[role,image,branch,ref]
                    q=cache[prefix+'q']; fg=cache[prefix+'foreground']; owners=cache[prefix+'owner']
                    assert q.shape==fg.shape==owners.shape==z.shape
                    assert q.dtype==np.float32 and fg.dtype==np.bool_ and owners.dtype==np.int32
                    assert np.isfinite(q).all() and ((q>=0)&(q<=1)).all()
                    assert np.array_equal(owners==-1,~fg) and np.all(q[~fg]==0)
                    assert int(fg.sum())==record['native_foreground']
                    assert record['native_class_gain']==.5 and not record['branch_schedule_weight_applied']
                    norm=max(float(q.sum(dtype=np.float32)),1.)
                    norm_max_abs=max(norm_max_abs,abs(norm-record['normalizer']))
                    close(norm,record['normalizer'],atol=1e-4,rtol=2e-6)
                    pg=cache[prefix+'pair_gt']; pa=cache[prefix+'pair_anchor']
                    alignment=cache[prefix+'pair_alignment']; quality=cache[prefix+'pair_quality']
                    ciou=cache[prefix+'pair_ciou']; oks=cache[prefix+'pair_oks']
                    known=(cache[prefix+'gt_points'][...,2]>0).sum(axis=1)
                    assert len(pg)==len(pa)==len(alignment)==len(quality)
                    independently_mixed=np.where(known[pg]>0,(ciou+oks)/2,ciou)
                    native_quality_max_abs=max(native_quality_max_abs,float(np.abs(independently_mixed-quality).max(initial=0)))
                    assert np.allclose(independently_mixed,quality,rtol=3e-6,atol=3e-7)
                    alpha=record['assigner_parameters']['alpha']; beta=record['assigner_parameters']['beta']
                    independently_aligned=nativep[pa].astype(np.float64)**alpha * quality.astype(np.float64)**beta
                    native_alignment_max_abs=max(native_alignment_max_abs,float(np.abs(independently_aligned-alignment).max(initial=0)))
                    assert np.allclose(independently_aligned,alignment,rtol=3e-6,atol=3e-7)
                    reconstructed=np.zeros_like(q)
                    cfq=np.zeros(len(q),dtype=np.float64)
                    for gi in range(len(cache[prefix+'gt_boxes'])):
                        positions=np.flatnonzero((pg==gi)&fg[pa]&(owners[pa]==gi))
                        if len(positions):
                            aa=alignment[positions]; qq=quality[positions]
                            reconstructed[pa[positions]]=aa*qq.max()/(aa.max()+record['assigner_parameters']['eps'])
                            cq=ciou[positions].astype(np.float64)
                            ca=nativep[pa[positions]].astype(np.float64)**alpha * cq**beta
                            cfq[pa[positions]]=ca*cq.max()/(ca.max()+record['assigner_parameters']['eps'])
                    err=float(np.abs(reconstructed-q).max())
                    q_reconstruction_max_abs=max(q_reconstruction_max_abs,err)
                    assert np.allclose(reconstructed,q,rtol=3e-6,atol=3e-7)
                    raw_checks.append(dict(checkpoint=role,image_id=image,branch=branch,reference=ref,
                        anchors=len(z),foreground=int(fg.sum()),positive_q=int((q>0).sum()),
                        foreground_zero_q=int((fg&(q==0)).sum()),
                        normalizer_float32_numpy_abs_error=abs(norm-record['normalizer']),
                        q_reconstruction_max_abs=err))
                    if branch!='one2many':continue
                    pair_lookup={(int(g),int(a)):i for i,(g,a) in enumerate(zip(pg,pa))}
                    for c in rows_by[role,ref,image]:
                        a=c['current_anchor']; ix=a['anchor_index']
                        assert a['logit']==float(z[ix]) and a['q']==float(q[ix])
                        assert a['native_foreground']==bool(fg[ix])
                        owner=f'{ref}/{image}/R{int(owners[ix])+1:03d}' if fg[ix] else None
                        assert a['native_owner_reference_id']==owner
                        if fg[ix]:
                            pair=pair_lookup.get((int(owners[ix]),ix)); comp=a['owner_components']
                            assert comp['known_corners']==int(known[owners[ix]])
                            if pair is not None:
                                assert comp['pair_evaluated_for_assignment']
                                assert comp['ciou_clamped']==float(ciou[pair])
                                assert comp['combined_assignment_quality']==float(quality[pair])
                                assert comp['alignment']==float(alignment[pair])
                                assert comp['oks_known_only']==(float(oks[pair]) if known[owners[ix]] else None)
                            else:assert not comp['pair_evaluated_for_assignment'] and a['q']==0
                        p,objectives=terms(float(z[ix]),float(q[ix]),bool(fg[ix]),.5/record['normalizer'])
                        close(p,a['probability_float64_from_logit'])
                        for name,metrics in objectives.items():
                            for metric,value in metrics.items():
                                gradients_max_error=max(gradients_max_error,abs(value-a['objectives'][name][metric]))
                                close(value,a['objectives'][name][metric])
                        case_objectives[role,ref,image,c['prediction_index']]=objectives
                        counterfactual_targets[role,ref,image,ix]=float(cfq[ix])
                    mechanism_rows=[c for c in miss_roles+support if c['checkpoint']==role and c['reference']==ref and c['image_id']==image]
                    for c in mechanism_rows:
                        a=c['current_anchor']
                        if a is None:continue
                        ix=a['anchor_index']
                        assert a['logit']==float(z[ix]) and a['q']==float(q[ix])
                        assert a['native_foreground']==bool(fg[ix])
                        assert a['native_owner_reference_id']==(f'{ref}/{image}/R{int(owners[ix])+1:03d}' if fg[ix] else None)
                        counterfactual_targets[role,ref,image,ix]=float(cfq[ix])
                        mechanism_case_checks+=1
    print('Independent raw/case audit:',role,flush=True)

original_groups={}
for c in cases:
    for rule in ('unchanged','existing_additional_nms_050') if c['retained_by_existing_additional_nms_050'] else ('unchanged',):
        key=group_key(c,rule,c['saved_output_evaluation_under_current_reference']['category'])
        add_group(original_groups,key,c,case_objectives[c['checkpoint'],c['reference'],c['image_id'],c['prediction_index']])
assert len(original_groups)==len(summary['case_groups'])
for declared in summary['case_groups']:
    key=(declared['checkpoint'],declared['reference'],declared['archived_output_category'],declared['rule_subset'])
    calculated=original_groups[key]
    for field in ('cases','mapped','unavailable','native_foreground','native_background','foreground_zero_q','positive_q','q_above025'):
        assert calculated[field]==declared[field]
    for name,obj in declared['objectives'].items():
        for field,value in obj.items():close(calculated['objectives'][name][field],value)

labels={}
for ref in refs:
    assert all(sha(WORK/'dataset'/e['reference_labels'][ref])==e['reference_sha256'][ref] for e in entries)
    labels[ref]={e['id']:parse_pose_labels((WORK/'dataset'/e['reference_labels'][ref]).read_text(),1280,720,e['id']) for e in entries}
assert {r:sum(len(x) for x in labels[r].values()) for r in refs}=={'r50':654,'r73':658}
fresh_groups={}; matrices=[]; transitions=[]; losses=[]; changes=[]; final_cases=[]; cardinalities=[]
matched_sets={}; evaluated={}; suppressions={}
for role in roles:
    for ref in refs:
        for rule in ('unchanged','additional_nms_050'):
            totals=collections.Counter(); bound_totals=collections.Counter(); matched=set()
            for image in names:
                rows=sorted(rows_by[role,ref,image],key=lambda x:x['prediction_index'])
                assert [r['prediction_index'] for r in rows]==list(range(len(rows)))
                pred=[r['saved_prediction'] for r in rows]
                kept,removed=select_outputs(pred,[{'original_index':i} for i in range(len(pred))],rule)
                if rule=='additional_nms_050':
                    assert kept==[r['prediction_index'] for r in rows if r['retained_by_existing_additional_nms_050']]
                    suppressions[role,ref,image]={r['original_index']:r for r in removed}
                filtered=[pred[i] for i in kept]
                scored=score_image_counting_clipped(labels[ref][image],filtered,1280,720,.5,.5)
                bound=matching_bound(labels[ref][image],filtered)
                assert bound['maximum_one_to_one_matches']==scored['tp']
                assert bound['predictions_eligible_for_multiple_references']==0
                totals.update({k:scored[k] for k in ('tp','fn','fp','duplicate_fp','other_fp')})
                bound_totals.update(bound)
                bypred={kept[m['prediction_index']]:m['gold_index'] for m in scored['matches']}
                byref={gi:pi for pi,gi in bypred.items()}
                evaluated[role,ref,rule,image]=(scored,bypred,byref)
                matched.update(f'{image}/R{gi+1:03d}' for gi in byref)
                duplicates={kept[i] for i in scored['duplicate_prediction_indices']}
                for ix in kept:
                    c=rows[ix]; a=c['current_anchor']; oldcat=c['saved_output_evaluation_under_current_reference']['category']
                    cat='matched' if ix in bypred else 'duplicate' if ix in duplicates else 'other_extra'
                    objs=case_objectives[role,ref,image,ix]
                    add_group(fresh_groups,(role,ref,cat,rule),c,objs)
                    if rule=='unchanged':assert cat==oldcat
                    elif cat!=oldcat:
                        transitions.append(dict(checkpoint=role,reference=ref,image_id=image,
                            original_prediction_index=ix,case_id=c['case_id'],from_category=oldcat,to_category=cat,
                            matched_reference_id=f'{ref}/{image}/R{bypred[ix]+1:03d}' if ix in bypred else None,
                            native_owner_reference_id=a['native_owner_reference_id'],q=a['q'],p=a['probability_native_float32']))
                    if role=='qfl' and ref=='r73' and rule=='additional_nms_050':
                        relation=c['saved_output_evaluation_under_current_reference']
                        final_cases.append(dict(case_id=c['case_id'],image_id=image,original_prediction_index=ix,
                            final_category=cat,original_category=oldcat,native_foreground=a['native_foreground'],q=a['q'],
                            p=a['probability_native_float32'],native_owner_reference_id=a['native_owner_reference_id'],
                            matched_reference_id=f'{ref}/{image}/R{bypred[ix]+1:03d}' if ix in bypred else None,
                            greatest_overlap_reference_id=relation['greatest_positive_overlap_reference_id'],
                            greatest_reference_iou=relation['greatest_reference_iou'],owner_components=a['owner_components'],
                            fixed_owner_box_quality_q=counterfactual_targets[role,ref,image,a['anchor_index']],
                            objectives=objs))
            matched_sets[role,ref,rule]=matched
            matrices.append(dict(checkpoint=role,reference=ref,rule=rule,**dict(totals)))
            cardinalities.append(dict(checkpoint=role,reference=ref,rule=rule,**dict(bound_totals),
                                      identical_to_official_matching_in_every_image=True))
        for image in names:
            a=evaluated[role,ref,'unchanged',image][2];b=evaluated[role,ref,'additional_nms_050',image][2]
            for gi,pi in a.items():
                if gi not in b:
                    losses.append(dict(checkpoint=role,reference=ref,reference_id=f'{ref}/{image}/R{gi+1:03d}',
                        image_id=image,old_original_prediction_index=pi,
                        suppression=suppressions[role,ref,image].get(pi)))
                elif pi!=b[gi]:
                    changes.append(dict(checkpoint=role,reference=ref,reference_id=f'{ref}/{image}/R{gi+1:03d}',
                        image_id=image,old_original_prediction_index=pi,new_original_prediction_index=b[gi],
                        suppression=suppressions[role,ref,image].get(pi)))

owner_audit=collections.Counter()
for c in cases:
    if c['reference']!='r73':continue
    a=c['current_anchor']; e=c['saved_output_evaluation_under_current_reference']
    category=e['category']; relation='background'
    if a['native_foreground']:
        if e['matched_reference_id'] is not None:
            relation='same_as_matched_reference' if a['native_owner_reference_id']==e['matched_reference_id'] else 'different_from_matched_reference'
        elif e['greatest_positive_overlap_reference_id'] is not None:
            relation='same_as_greatest_overlap_reference' if a['native_owner_reference_id']==e['greatest_positive_overlap_reference_id'] else 'different_from_greatest_overlap_reference'
        else:relation='foreground_without_positive_reference_overlap'
    owner_audit[c['checkpoint'],category,relation]+=1

extras=[c for c in final_cases if c['final_category']=='other_extra']
background_matches=[c for c in final_cases if c['final_category']=='matched' and not c['native_foreground']]
above_target=[c for c in extras if c['q']>.25]
assert len(extras)==41 and len(background_matches)==4 and len(above_target)==11
for c in above_target:
    c['owner_matches_greatest_overlap_reference']=c['native_owner_reference_id']==c['greatest_overlap_reference_id']

recovery_rows=[]
for identity in selectors['recovered_ids']:
    relevant=[x for x in miss_roles if x['reference']=='r50' and x['reference_id']=='r50/'+identity]
    image,refid=identity.split('/'); gi=int(refid[1:])-1
    pi=evaluated['qfl','r50','unchanged',image][2][gi]
    matched_case=case_by['qfl','r50',image,pi]; ma=matched_case['current_anchor']
    recovery_rows.append(dict(reference_id='r50/'+identity,
        retained_by_qfl_additional050=identity in matched_sets['qfl','r50','additional_nms_050'],
        qfl_unchanged_matched_output=dict(case_id=matched_case['case_id'],prediction_index=pi,
            p=ma['probability_native_float32'],native_q=ma['q'],
            fixed_owner_box_quality_q=counterfactual_targets['qfl','r50',image,ma['anchor_index']],
            native_direct_direction='increase_score' if ma['probability_float64_from_logit']<ma['q'] else 'decrease_score',
            fixed_owner_box_quality_direct_direction='increase_score' if ma['probability_float64_from_logit']<counterfactual_targets['qfl','r50',image,ma['anchor_index']] else 'decrease_score',
            native_foreground=ma['native_foreground'],owner_components=ma['owner_components']),
        roles=[dict(checkpoint=x['checkpoint'],role=x['role'],eligible_raw_anchors=x['eligible_raw_anchors'],
                    reference_iou=x['reference_iou'],archived_missed=x['archived_missed'],
                    anchor_index=x['current_anchor']['anchor_index'] if x['current_anchor'] else None,
                    native_foreground=x['current_anchor']['native_foreground'] if x['current_anchor'] else None,
                    native_owner_reference_id=x['current_anchor']['native_owner_reference_id'] if x['current_anchor'] else None,
                    probability=x['current_anchor']['probability_native_float32'] if x['current_anchor'] else None,
                    fixed_owner_box_quality_q=counterfactual_targets[x['checkpoint'],'r50',x['image_id'],x['current_anchor']['anchor_index']] if x['current_anchor'] else None,
                    q=x['current_anchor']['q'] if x['current_anchor'] else None) for x in relevant]))

cross=[]
for ref in refs:
    a=matched_sets['native',ref,'unchanged'];b=matched_sets['qfl',ref,'additional_nms_050']
    cross.append(dict(reference=ref,gained=sorted(b-a),lost=sorted(a-b)))

support_counts=collections.Counter(x['correspondence']['status'] for x in support)
assert support_counts=={'unique_within_fixed_bounds':132,'unavailable_no_archived_support':12}
assert collections.Counter(support_correspondence)=={'unique_within_fixed_bounds':66,'unavailable_no_archived_support':6}
assert all(x['same_detection_counts'] and not x['lost_reference_ids'] and not x['gained_reference_ids'] and
           not x['rematched_reference_ids_with_available_correspondence'] for x in replay)
assert all(s['before_sha256']==s['after_sha256'] and
           s['all_named_parameters_and_buffers_before_sha256']==s['all_named_parameters_and_buffers_after_sha256']
           and s['image_forwards']==20 and s['setup_forwards']==s['optimizer_updates']==s['model_backwards']==0
           for s in states.values())

for c in background_matches+[x for x in extras if not x['native_foreground']]:
    p=c['p'];r=p*p-2*p*(1-p)*math.log1p(-p)
    c['background_mixture_to_qfl_direct_derivative_ratio']=(1+r)/(2*r)
    c['background_mixture_direction']='stronger_downward' if r<1 else 'weaker_downward' if r>1 else 'unchanged'
matched_one_corner=[x for x in final_cases if x['final_category']=='matched' and x['owner_components'] and x['owner_components']['known_corners']==1]
cf_summary=dict(
    rule='Fixed native owners/foreground and eligible pair membership. Replace mixed CIoU/OKS quality with clamped CIoU; recompute alignment=p^alpha*CIoU^beta and q=alignment*max_owned_CIoU/(max_owned_alignment+eps), in float64. Background stays zero. No top-k selection or ownership conflict resolution is rerun.',
    not_native_box_only_assignment=True,not_calibrated_score=True,predictions_changed=False,
    normalizer_for_training_not_applied='This is a target-only diagnostic. A real objective would need the changed target-sum denominator and full native assignment.',
    eleven_other_extras=dict(cases=len(above_target),all_one_known_corner=all(x['owner_components']['known_corners']==1 for x in above_target),
        all_owner_matches_greatest_overlap=all(x['owner_matches_greatest_overlap_reference'] for x in above_target),
        native_q_above025=sum(x['q']>.25 for x in above_target),
        fixed_owner_box_q_above025=sum(x['fixed_owner_box_quality_q']>.25 for x in above_target),
        native_q_mean=sum(x['q'] for x in above_target)/len(above_target),
        fixed_owner_box_q_mean=sum(x['fixed_owner_box_quality_q'] for x in above_target)/len(above_target)),
    current_matched_one_corner=dict(cases=len(matched_one_corner),
        native_q_above025=sum(x['q']>.25 for x in matched_one_corner),
        fixed_owner_box_q_above025=sum(x['fixed_owner_box_quality_q']>.25 for x in matched_one_corner),
        native_q_mean=sum(x['q'] for x in matched_one_corner)/len(matched_one_corner),
        fixed_owner_box_q_mean=sum(x['fixed_owner_box_quality_q'] for x in matched_one_corner)/len(matched_one_corner)),
    background_mixture=dict(other_extra_stronger=sum(x.get('background_mixture_direction')=='stronger_downward' for x in extras),
        other_extra_weaker=sum(x.get('background_mixture_direction')=='weaker_downward' for x in extras),
        matched_stronger=sum(x['background_mixture_direction']=='stronger_downward' for x in background_matches),
        matched_weaker=sum(x['background_mixture_direction']=='weaker_downward' for x in background_matches)))

artifact_names=['summary.json','plan.json','selectors.json','output-cases.json.gz','miss-recovery-roles.json.gz',
                'archived-support-cases.json.gz','operating-replay.json.gz','images.json','calls.json','states.json','raw-files.json']
receipt=dict(schema='qfl-assignment-r91-independent-audit-v1',status='passed',
    scope='Independent local NumPy and saved-output replay of the exact PR165 cached bytes; no new model forward, training, optimizer, or claimed historical-gradient reconstruction.',
    pr=165,return_commit='49a46bbc1d41c6a7e7c4c8cb64124079e70878e1',
    archive_sha256='83e215e7a8ec349de9283bf7d118902e00e20efe96980cf4abac11ecb0578966',
    source_commit=summary['source']['commit'],driver_sha256=summary['source']['script_sha256'],
    independent_audit_driver_sha256=sha(Path(__file__)),
    executed_repository_helper_sha256=helper_hashes,
    independent_audit_runtime=dict(python=sys.version.split()[0],numpy=np.__version__),
    source_artifact_sha256={n:sha(WORK/n) for n in artifact_names},
    independently_checked=dict(recorded_forward_membership=40,unique_forward_membership=40,
        branch_images=80,assignment_records=160,all_anchor_assignment_entries=160*19320,
        output_cases=2820,operating_output_correspondences=1410,
        correspondence_all_unique_and_collision_free=True,
        raw_npz_sha256_and_sizes_checked=True,all_forty_reference_label_sha256_checked=True,
        executed_repository_helpers_match_frozen_source=len(helper_hashes),
        correspondence_max_coordinate_delta_px=max(x['coordinates'] for x in correspondence),
        correspondence_max_probability_delta=max(x['probabilities'] for x in correspondence),
        correspondence_bitwise_equal_records=sum(x['bitwise'] for x in correspondence),
        q_reconstruction_numpy_max_abs=q_reconstruction_max_abs,
        mixed_quality_reconstruction_max_abs=native_quality_max_abs,
        alignment_reconstruction_float64_max_abs=native_alignment_max_abs,
        raw_owner_components_of_all_operating_cases_checked=True,
        miss_recovery_support_anchor_cases_checked=mechanism_case_checks,
        support_correspondences_independently_reconstructed=dict(collections.Counter(support_correspondence)),
        native_probability_float64_sigmoid_max_abs=native_p_max_abs,
        normalizer_numpy_fp32_max_abs=norm_max_abs,
        scalar_objective_or_derivative_max_abs=gradients_max_error,
        recomputed_original_category_groups=len(original_groups),
        case_groups_all_counts_and_scalar_sums_reproduced=True,
        frozen_state_receipts_consistent=True,
        producer_replay_rows_consistent=80,
        saved_output_recipes_recomputed=8,
        exact_native_torch_fp32_replay_rerun=False,
        reason_torch_replay_not_rerun='Torch is not installed in this audit runtime. Independent float64 sigmoid, NumPy float32 target sums, normalized q reconstruction and scalar-case objectives are tolerance checked; these are not relabeled as exact Torch FP32 replay.',
        new_model_forwards=0,optimizer_updates=0,model_backwards=0),
    original_category_case_groups=[original_groups[k] for k in sorted(original_groups)],
    fresh_filtered_case_groups=[fresh_groups[k] for k in sorted(fresh_groups)],
    detection_matrix=matrices,maximum_cardinality_checks=cardinalities,
    original_category_to_fresh_category_transitions=transitions,
    matched_output_replacements=changes,additional050_losses=losses,
    cross_recipe_qfl050_vs_native_unchanged=cross,
    r73_original_owner_vs_evaluation_relation=[dict(checkpoint=k[0],category=k[1],relation=k[2],cases=v)
        for k,v in sorted(owner_audit.items())],
    r73_qfl050_other_extras=extras,r73_qfl050_above025_target_other_extras=above_target,
    r73_qfl050_matched_outputs_with_background_assignment=background_matches,
    fixed_owner_box_quality_counterfactual=cf_summary,
    r73_qfl050_matched_one_corner_outputs=matched_one_corner,
    r73_qfl050_matched_one_corner_outputs_with_fixed_owner_box_q_at_most025=[x for x in matched_one_corner if x['fixed_owner_box_quality_q']<=.25],
    six_original_r50_recovery_protections=recovery_rows,
    archived_support_case_status_under_both_references=dict(support_counts),
    raw_assignment_checks=raw_checks,
    limitations=[
        'Package wrapper/member/source-file hashes are handled by the companion package receipt. This script independently verifies both raw NPZ hashes and all forty staged reference-label hashes.',
        'Recorded forward membership and frozen-state hash equality are verified from capture receipts. The past execution was not observed directly or repeated.',
        'Native output replay declarations are checked for internal consistency; this independent audit does not rerun Torch native low-floor NMS. It independently rematches and suppresses the saved operating pool.',
        'Foreground and q describe current frozen, label-conditioned native assignment; they do not identify historical training causes or physical truth.',
        'Direct logit derivatives are not shared-parameter gradients, optimizer steps, calibration probabilities, or measured future performance.',
        'Additional0.50 original-category groups retain original identities and categories; only fresh matching supplies final filtered duplicate and miss counts.',
        'Maximum-cardinality matching is an upper-bound diagnostic, not a changed production metric.',
        'The same twenty development photographs remain the only image sample; r50 and r73 are two label versions on those pixels.'
    ])
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'audit.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')

def metric(role,ref,rule):
    return next(x for x in matrices if (x['checkpoint'],x['reference'],x['rule'])==(role,ref,rule))

lines=['# Independent audit of the PR165 frozen-assignment return','',
       'This audit recomputes saved-output evaluation and case-level scalar mechanisms from the returned raw cache. It makes zero new model forwards and makes no recognition-improvement claim. The machine-readable record is [`audit.json`](audit.json).','',
       '## What was independently checked','',
       f'- Exact recorded membership: 40 distinct checkpoint/image calls, 80 branch-images, and 160 assignments, each with 19,320 anchors ({160*19320:,} assignment entries).',
       f'- All 1,410 archived operating outputs map uniquely and without collisions inside the fixed 0.01 pixel / 1e-5 probability bounds. Maximum observed coordinate difference is {receipt["independently_checked"]["correspondence_max_coordinate_delta_px"]:.12g} px and probability difference {receipt["independently_checked"]["correspondence_max_probability_delta"]:.12g}. Only {receipt["independently_checked"]["correspondence_bitwise_equal_records"]} records are bitwise equal; bounded correspondence must not be described as bitwise equivalence.',
       f'- Native foreground/owner constraints, all raw array dimensions, q ranges, and normalized native q were independently checked. NumPy q reconstruction maximum absolute error: {q_reconstruction_max_abs:.12g}.',
       f'- All 2,820 case rows reproduce their four scalar losses and direct logit derivatives; maximum numerical difference {gradients_max_error:.12g}. Every original-category case-group count and scalar sum reproduces.',
       '- All eight reference/checkpoint/output-rule evaluations were rerun. Maximum-cardinality matching agrees with official matching in every image, with zero multiply eligible outputs at reference IoU >= 0.50.',
       '- Frozen parameter/buffer hash receipts, support-case statuses, and the 80 producer replay rows are internally consistent. This does not amount to observing or repeating the past model execution.','',
       '**Numerical scope:** Torch is absent locally. Exact native Torch FP32 sigmoid/BCE/NMS replay was not rerun here. Independent NumPy/float64 scalar calculations and NumPy normalized-target calculations were tolerance checked; package and raw-byte integrity are handled by the companion package audit.','',
       '## Fresh detection counts','',
       '| Reference | Checkpoint | Output rule | Missed | All extras | Duplicate extras | Other extras |',
       '|---|---|---|---:|---:|---:|---:|']
for ref in refs:
    for role in roles:
        for rule in ('unchanged','additional_nms_050'):
            m=metric(role,ref,rule)
            lines.append(f'| {ref} | {role} | {rule} | {m["fn"]} | {m["fp"]} | {m["duplicate_fp"]} | {m["other_fp"]} |')
lines+=['','Duplicates are a subset of all extras. These are reference-conditioned box-counting results on the same 20 development photographs.','',
        '## Two original duplicates become necessary matches','',
        'The retained original-category QFL subgroup contains two rows called `duplicate`, but fresh additional0.50 matching gives **zero final duplicates**. Both rows replace an original matched output that additional suppression removed:','',
        '| Image / reference | Suppressed original index | Suppressor index | Pair IoU | Replacement original index |',
        '|---|---:|---:|---:|---:|']
for x in changes:
    if x['checkpoint']=='qfl' and x['reference']=='r73':
        s=x['suppression'];lines.append(f'| {x["reference_id"]} | {x["old_original_prediction_index"]} | {s["suppressor_original_index"]} | {s["prediction_pair_iou"]:.6f} | {x["new_original_prediction_index"]} |')
lines+=['','Prediction indices here are zero based and match the raw case IDs. Removing these two retained identities because of their **old category** would remove useful final matches.','',
        '## Four suppression losses deserve local competition analysis','',
        'Relative to QFL unchanged, additional0.50 loses these four fronts under both references. They are not a greedy-evaluator artifact: maximum-cardinality matching cannot recover them from the remaining boxes.','',
        '| r73 reference | Removed original index | Suppressor original index | Prediction-pair IoU |',
        '|---|---:|---:|---:|']
for x in losses:
    if x['checkpoint']=='qfl' and x['reference']=='r73':
        s=x['suppression'];lines.append(f'| {x["reference_id"]} | {x["old_original_prediction_index"]} | {s["suppressor_original_index"]} | {s["prediction_pair_iou"]:.6f} |')
lines+=['','The full QFL0.50 recipe nevertheless gains four fronts and loses two relative to unchanged native. The two additional losses above (new_000010/R030 and new_000089/R043) are original QFL recoveries that the additional filter removes. All six original recoveries remain explicit protection cases in the JSON.','',
        '## Fresh remaining extras and useful-output protections','',
        'The r73 QFL0.50 final pool contains 41 other extras: 22 native foreground assignments and 19 native background assignments. Eleven of the 22 foreground extras have q > 0.25. These labels describe frozen native supervision, not verified physical identity. A background-only loss change cannot directly change the fixed positive target of those eleven cases.','',
        'Four final matched outputs are native background assignments. They must be retained as explicit risk/protection cases when studying a background BCE/QFL mixture:','',
        '| Case ID | Matched r73 reference | Score | q |',
        '|---|---|---:|---:|']
for x in background_matches:
    lines.append(f'| {x["case_id"]} | {x["matched_reference_id"]} | {x["p"]:.6f} | {x["q"]:.6f} |')
lines+=['','All eleven above-cutoff-target extras have exactly one known corner; their native owners match their greatest-overlap references. Their known-only OKS lies between 0.9758 and 0.9989 while clamped CIoU lies between 0.2078 and 0.4610. This is a concrete box/pose target mismatch in frozen supervision, with no owner-association confusion in this subgroup. Neither native ownership nor evaluator association establishes physical cassette identity.','',
        '## Fixed-owner box-quality target calculation','',
        'This limited calculation preserves the current native foreground set, owners and eligible pair membership. It replaces mixed CIoU/OKS quality with cached clamped CIoU, recomputes alignment `p^alpha * CIoU^beta`, and recomputes each owner\'s normalized q. It does **not** rerun native top-k selection or conflict resolution, is not native box-only assignment, and changes no predictions. It also does not apply a changed training target-sum denominator.','',
        '| r73 retained other-extra case | Score p | Native q | Fixed-owner box-quality q | Box CIoU | Known-only OKS |',
        '|---|---:|---:|---:|---:|---:|']
for x in above_target:
    c=x['owner_components'];lines.append(f'| {x["case_id"]} | {x["p"]:.6f} | {x["q"]:.6f} | {x["fixed_owner_box_quality_q"]:.6f} | {c["ciou_clamped"]:.6f} | {c["oks_known_only"]:.6f} |')
cf=cf_summary['eleven_other_extras'];mc=cf_summary['current_matched_one_corner']
lines+=['',f'In this fixed-owner calculation, {cf["fixed_owner_box_q_above025"]} of the eleven extra targets remain above 0.25 (native: eleven). Their mean q changes from {cf["native_q_mean"]:.6f} to {cf["fixed_owner_box_q_mean"]:.6f}. Among {mc["cases"]} current final matched one-corner foreground outputs, the count above 0.25 changes from {mc["native_q_above025"]} to {mc["fixed_owner_box_q_above025"]}, and mean q from {mc["native_q_mean"]:.6f} to {mc["fixed_owner_box_q_mean"]:.6f}. This is a target response, not a predicted detection change.','',
        '| Currently matched one-corner protection | Score p | Native q | Fixed-owner box-quality q |',
        '|---|---:|---:|---:|']
for x in matched_one_corner:
    if x['fixed_owner_box_quality_q']<=.25:
        lines.append(f'| {x["matched_reference_id"]} | {x["p"]:.6f} | {x["q"]:.6f} | {x["fixed_owner_box_quality_q"]:.6f} |')
lines+=['',
        '| Original r50 recovery | Matched QFL score | Native q | Fixed-owner box-quality q | Survives additional0.50 |',
        '|---|---:|---:|---:|---|']
for x in recovery_rows:
    a=x['qfl_unchanged_matched_output'];lines.append(f'| {x["reference_id"]} | {a["p"]:.6f} | {a["native_q"]:.6f} | {a["fixed_owner_box_quality_q"]:.6f} | {x["retained_by_qfl_additional050"]} |')
lines+=['','All six original recovery matches retain fixed-owner box-quality q > 0.25. However, new_000008/R001 changes from native q > p to box-quality q < p, reversing the direct score derivative from increasing to decreasing its score. A threshold-only target count would miss this risk. Neither this reversal nor the three matched targets below 0.25 proves a future missed detection; they are prospective protection cases.','',
        '## Mechanism and causal boundaries','',
        'For q = 0, the QFL/BCE direct logit-gradient ratio is `p² - 2p(1-p) ln(1-p)`. It crosses one at p approximately 0.702363445. A 50:50 background mixture strengthens moderate-score downward pressure but weakens it for higher scores where QFL already has the larger derivative. It does not strengthen every background example.','',
        'In the current r73 QFL0.50 pool, this mixture increases downward direct-logit pressure for 17 of the 19 background extras and decreases it for two. All four matched/background cases lie above the crossover and receive weaker downward pressure. This separation supports a prospective ablation, but frozen scalar derivatives do not establish its eventual recognition effect.','',
        'For fixed soft target q, BCE and beta2 QFL have the same derivative sign, determined by p-q. Mixing them changes magnitude, not the current target or the one-to-many assignment rule. Aggregate direct derivatives cannot predict shared-parameter cancellation or an optimizer update.','',
        'Recommended next analysis is the small, explicit set of competition neighborhoods, the eleven above-cutoff-target other extras, the four matched/background cases, and the six recovered fronts. Candidate training or suppression changes can be tested in a prospective paired experiment using the existing data. Results remain development evidence; an independent capture set would be needed to support broader generalization claims, not to authorize these experiments. Five-pixel corner accuracy remains a secondary description, not an additional selection veto.','',
        '## Reproduction','',
        'From the repository root, after reconstructing and checking the returned archive with the companion package verifier:','',
        '```bash',
        'python scripts/audit_qfl_return_r91.py --return-dir /path/to/extracted --output /path/to/audit-output',
        '```','',
        'The script requires NumPy and the existing repository evaluation helpers, uses no Torch/model weights, and records its own SHA256 and numerical runtime in the JSON. It verifies raw NPZ and reference-label hashes and binds every imported repository helper to the frozen source hash map before analysis.','']
(OUT/'audit.md').write_text('\n'.join(lines))
print(json.dumps({'status':'passed','audit':str(OUT/'audit.json'),'report':str(OUT/'audit.md'),
                  'raw_records':len(raw_checks),'case_groups':len(original_groups),
                  'q_reconstruction_max_abs':q_reconstruction_max_abs,
                  'objective_max_abs':gradients_max_error,
                  'fixed_owner_box_quality_summary':cf_summary},indent=2))
