#!/usr/bin/env python3
"""Independent R108 saved-vector check; no project imports and no model runtime."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--evidence',type=Path,required=True)
parser.add_argument('--repo',type=Path)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
E=args.evidence.resolve()
ROOT=args.repo.resolve() if args.repo else E.parents[3]
OUT=args.out
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dot(a,b):
    # Wider accumulator independent of production binary64 product/sum path.
    return float(np.sum(np.asarray(a,dtype=np.longdouble)*np.asarray(b,dtype=np.longdouble),dtype=np.longdouble))
def check(a,b,atol=1e-10,rtol=1e-12):
    assert abs(a-b)<=atol+rtol*abs(b),(a,b)
    return abs(a-b)

manifest_checks=[]
for fn in ('classifier-validation.json','edge-validation.json'):
    for name,want in read(E/fn)['artifacts'].items():
        p=E/name
        got={'bytes':p.stat().st_size,'sha256':sha(p)}
        assert got==want,(fn,name,got,want)
        manifest_checks.append(name)

initial=(E/'classifier-initial-runner.py').read_text()
current=(ROOT/'scripts/probe_classifier_balance_r108.py').read_text()
old='direction[name]["sign_exceeds_closure_envelope"] = abs(direction[name]["value"]) > propagated + direction[name]["reduction_bound"]'
new='direction[name]["sign_exceeds_closure_envelope"] = bool(abs(direction[name]["value"]) > propagated + direction[name]["reduction_bound"])'
assert initial.count(old)==1 and initial.replace(old,new)==current
for fn,pname,runner in (
 ('classifier-initial-protocol-freeze.json','classifier-initial-protocol.json',E/'classifier-initial-runner.py'),
 ('classifier-continuation-freeze.json','classifier-continuation-protocol.json',ROOT/'scripts/continue_classifier_balance_r108.py'),
 ('edge-freeze.json','edge-protocol.json',ROOT/'scripts/attribute_edge_terms_r108.py')):
    freeze=read(E/fn)
    assert sha(E/pname)==freeze['protocol_sha256']
    assert sha(runner)==freeze['runner_sha256']
edge_results=read(E/'edge-results.json')
protocol=read(E/'classifier-protocol.json')
report={'status':'passed','review_type':'independent saved-array wider-precision dot recomputation','model_loads':0,'model_forwards':0,'autograd_calls':0,'optimizer_updates':0,'unique_manifest_artifacts_verified':len(set(manifest_checks)),'manifest_identity_checks':len(manifest_checks),'single_boolean_source_repair_verified':True,'frozen_protocol_runner_hashes_verified':True,'batches':[]}
metadata=read(E/'classifier-nonempty.json')
level_ranges=[];offset=0
for name,shape in zip(metadata['parameter_names'],metadata['parameter_shapes']):
    size=math.prod(shape);level_ranges.append((int(name.split('.')[3]),offset,offset+size));offset+=size
assert offset==179843
allprobes=[]; all_errors=[]; edge_errors=[]
for kind in ('mixed','nonempty'):
    saved=read(E/f'classifier-{kind}.json')
    edge_saved=next(x for x in edge_results['batches'] if x['batch']==kind)
    with np.load(E/f'classifier-{kind}.npz',allow_pickle=False) as arch:
        r={k:arch[k] for k in arch.files}
    assert all(np.isfinite(x).all() for x in r.values())
    assert r['component_gradients'].shape==(3,179843)
    assert r['selected_logit_jacobians'].shape==(6,179843)
    g=r['component_gradients'].astype(np.float64)
    native=r['native_classification_gradient'].astype(np.float64)
    baseline=g[0]+g[1]+g[2]
    candidate=2*g[0]+g[1]+g[2]
    closure=np.abs(native-baseline)
    env=2e-6+5e-5*np.sum(np.abs(g),axis=0)
    assert np.all(closure<=env)
    fg=r['foreground']; pk=r['partial_foreground']; ck=r['complete_foreground']; kc=r['owner_known_corners']
    assert np.array_equal(pk,fg&(kc<2)) and np.array_equal(ck,fg&(kc==2))
    assert not np.any(pk&ck) and np.array_equal(pk|ck,fg)
    assert np.all(r['quality_targets'][~fg]==0)
    z=r['logits'].astype(np.float64);q=r['quality_targets'].astype(np.float64)
    p=np.exp(-np.logaddexp(0.,-z))
    scale=saved.get('scaling',saved.get('reconstructed_numpy_scaling'))['scale']
    bce=np.logaddexp(0.,z)-q*z
    derivative=scale*(p-q)*((p-q)**2+2*p*(1-p)*bce)
    derr=np.abs(derivative-r['direct_native_logit_gradient'])
    denv=2e-8+1e-5*np.abs(derivative)
    assert np.all(derr<=denv)
    probes=[]
    for row in saved['selected_target_directions']:
        idx=row['jacobian_array_row'];bi=row['batch_image_index'];an=row['anchor']
        j=r['selected_logit_jacobians'][idx].astype(np.float64)
        a=float(r['direct_native_logit_gradient'][bi,an,0]);own=a*j
        assert r['foreground'][bi,an] and r['owner'][bi,an]==row['retained_image_target_row']
        request=-int(np.sign(a)); assert request==row['own_requested_logit_direction']
        v0=-dot(j,baseline);v2=-dot(j,candidate)
        for label,vec in (('baseline',baseline),('partial_factor2',candidate),('native_direct_baseline',native)):
            want=row['negative_gradient_logit_directions'][label]
            value=-dot(j,vec);all_errors.append(check(value,want['value']))
            all_errors.append(check(value/math.sqrt(dot(vec,vec)),want['value_over_right_norm']))
            all_errors.append(check(value/math.sqrt(dot(j,j)*dot(vec,vec)),want['cosine']))
        parts=[own,g[0]-own if row['group']=='partial' else g[0],g[1] if row['group']=='partial' else g[1]-own,g[2]]
        names=['own','other_partial_foreground','other_complete_foreground','background']
        pvalues=[]
        for name,vec in zip(names,parts):
            value=-dot(j,vec);pvalues.append(value)
            all_errors.append(check(value,row['baseline_own_and_other_directions'][name]['value']))
        all_errors.append(check(math.fsum(pvalues),v0))
        probe={'group':row['group'],'image_id':row['image_id'],'row':row['retained_image_target_row'],'request':request,'baseline':v0,'candidate':v2,'baseline_sign':int(np.sign(v0)),'candidate_sign':int(np.sign(v2)),'own_plus_other_closure_error':abs(math.fsum(pvalues)-v0)}
        probes.append(probe);allprobes.append(probe)
    edge_spec=edge_saved['selected_existing_edge_term']; ei=edge_spec['jacobian_array_row'];ebi=edge_spec['batch_image_index'];ean=edge_spec['anchor']
    ea=float(r['direct_native_logit_gradient'][ebi,ean,0]);ev=ea*r['selected_logit_jacobians'][ei].astype(np.float64);rem=g[0]-ev
    edge_vector_closure=float(np.max(np.abs(ev+rem-g[0])))
    edge_nonzero_per_level=[sum(int(np.count_nonzero(ev[s:e])) for k,s,e in level_ranges if k==level) for level in range(3)]
    complete_nonzero_per_level=[sum(int(np.count_nonzero(g[1,s:e])) for k,s,e in level_ranges if k==level) for level in range(3)]
    assert edge_nonzero_per_level==[36225,0,0]
    assert complete_nonzero_per_level[0]==0
    for row,edge_row in zip(saved['selected_target_directions'],edge_saved['probes']):
        j=r['selected_logit_jacobians'][row['jacobian_array_row']]
        for name,v in (('edge',ev),('remaining_partial',rem),('all_partial',g[0])):
            edge_errors.append(check(-dot(j,v),edge_row['partial_gradient_logit_projection'][name]['value']))
    interactions={}
    for name,vec in (('background',g[2]),('complete_foreground',g[1])):
        vals={k:dot(vec,v) for k,v in (('edge',ev),('remaining_partial',rem),('all_partial',g[0]))}
        for k,v in vals.items():edge_errors.append(check(v,edge_saved['aggregate_interactions'][name][k]['value']))
        edge_errors.append(check(vals['edge']+vals['remaining_partial'],vals['all_partial']))
        vals['edge_fraction']=vals['edge']/vals['all_partial']
        interactions[name]=vals
    bg0=dot(g[2],baseline);bg2=dot(g[2],candidate)
    record={'batch':kind,'probe_count':len(probes),'gradient_closure_max_abs':float(closure.max()),'gradient_closure_max_fraction_of_bound':float((closure/env).max()),'analytic_derivative_max_abs':float(derr.max()),'analytic_derivative_max_fraction_of_bound':float((derr/denv).max()),'edge_vector_closure_max_abs':edge_vector_closure,'edge_height_px':edge_spec['geometry']['height_pixels'],'edge_background_and_complete_interactions':interactions,'edge_gradient_nonzero_per_level':edge_nonzero_per_level,'complete_gradient_nonzero_per_level':complete_nonzero_per_level,'background_dot_baseline':bg0,'background_dot_candidate':bg2,'background_descent_per_unit_norm_baseline':bg0/math.sqrt(dot(baseline,baseline)),'background_descent_per_unit_norm_candidate':bg2/math.sqrt(dot(candidate,candidate)),'probes':probes}
    report['batches'].append(record)
report.update(probes_verified=len(allprobes),direction_sign_changes=sum(x['baseline_sign']!=x['candidate_sign'] for x in allprobes),under_target_partial_count=sum(x['group']=='partial' and x['request']==1 for x in allprobes),under_target_partial_baseline_up=sum(x['group']=='partial' and x['request']==1 and x['baseline_sign']==1 for x in allprobes),under_target_adverse_complete_count=sum(x['group']=='complete' and x['request']==1 and x['baseline_sign']==-1 for x in allprobes),classifier_scalar_comparisons=len(all_errors),classifier_scalar_max_abs_discrepancy=max(all_errors),edge_scalar_comparisons=len(edge_errors),edge_scalar_max_abs_discrepancy=max(edge_errors),torch_imported='torch' in sys.modules)
assert not report['torch_imported']
report['limitations']=['Directions are ordinary-gradient classifier partial derivatives, not AdamW or finite training responses.','Edge residual is algebraic subtraction from saved partial vector; no independent remaining-loss backward or removal intervention.','Exact unaugmented source-row identity and whether each strip was newly created by augmentation are not established.','Partial grouping uses unavailable corner count, not independently measured occlusion or visible area.','Two familiar training batches and selected probes are not independent-capture generalization evidence.','A harmful background-objective direction is not a measured increase in duplicate outputs.']
report['verifier_sha256']=sha(Path(__file__))
OUT.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='batches'},indent=2))
