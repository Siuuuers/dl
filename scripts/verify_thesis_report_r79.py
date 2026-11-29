#!/usr/bin/env python3
"""Validate the completed R78 intensity result and updated FYP report.

This standalone validator checks the immutable R78 predecessor and all 553
inherited scientific bindings, the returned intensity archive and its independent
reconstruction receipt, current manuscript claims/tables, and final Word/PDF/PNG
artifacts. It never imports a historical validator or reruns a model.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import zipfile
import fitz
from lxml import etree
from PIL import Image, ImageChops

PRIOR_RECEIPT_SHA256="876e1fe4c2ac9efbea6d0e693eebe7378d4568df1a34de573282c5b0751e8735"
SOURCE_COMMIT="b5e4ab659c66a6632acf7d7ff1b7fece14e3c289"
RETURN_COMMIT="2750a53ba24023fee2067fca7d98767a64f7c488"
ARCHIVE_SHA256="c58e484b114f1792b4c5cbde19523d9c0043ac7461de73d60997c8436ee23038"
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
      "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
      "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


def read(path):
    return json.loads(Path(path).read_bytes())


def binding(path, base=None):
    path = Path(path).resolve()
    return {"path": os.path.relpath(path, base) if base else str(path),
            "bytes": path.stat().st_size, "sha256": sha(path)}


def tables(text):
    return [m.group(0).strip() for m in
            re.finditer(r"(?m)^\|[^\n]*\n(?:\|[^\n]*(?:\n|$))+", text)]


def table_cells(table):
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in table.splitlines()]
    check(all(re.fullmatch(r":?-+:?", cell) for cell in rows[1]), "Invalid table separator")
    return rows[:1] + rows[2:]


def references(text):
    section = text.split("## 10 References\n", 1)[1].split("## 11 Appendices", 1)[0]
    return {int(number): entry.strip() for number, entry in
            re.findall(r"^\[(\d+)\] (.+)$", section, re.M)}


def chapter(text, number):
    return re.search(rf"(?ms)^## {number} [^\n]+\n(.*?)(?=^## \d+ |\Z)", text).group(1)



def verify_history(args):
    base=args.repo/'docs/thesis';prior=read(args.previous_validation)
    check(sha(args.previous_validation)==PRIOR_RECEIPT_SHA256,'R78 predecessor receipt changed')
    check(prior['status']=='passed' and len(prior['evidence_sha256'])==553,'Expected 553 preserved R78 scientific bindings')
    check(sha(args.previous_source)==prior['report_source_sha256'],'R78 source snapshot differs')
    for relative,expected in prior['evidence_sha256'].items():
        check(sha(base/relative)==expected,'Historical scientific evidence changed: '+relative)
    child=prior;ancestors=[]
    for expected_count in (483,421,335):
        path=base/child['previous_validation'];ancestor=read(path)
        check(sha(path)==child['previous_validation_sha256'],'Predecessor receipt link differs: '+str(path))
        check(ancestor['status']=='passed' and len(ancestor['evidence_sha256'])==expected_count,'Ancestor binding count differs')
        check(all(prior['evidence_sha256'].get(k)==v for k,v in ancestor['evidence_sha256'].items()),'Ancestor evidence not preserved transitively')
        ancestors.append({'receipt':binding(path,base),'scientific_bindings':expected_count});child=ancestor
    return prior,{'receipt':binding(args.previous_validation,base),'source_snapshot':binding(args.previous_source,base),'repository_evidence_files_rehashed':553,'ancestor_receipts':ancestors,'historical_document_artifacts_reopened':False,'historical_raw_archives_revalidated':False,'historical_experiments_reexecuted':False,'scope':'Current repository scientific bytes and immediate R78/R77/R76/R73 receipt links were rechecked. Historical document/artifact claims retain their prior receipt provenance.'}


def verify_intensity(args):
    folder=args.return_evidence;receipt=read(folder/'independent-validation.json');independent=read(folder/'independent-outcome-summary.json');saved=read(folder/'summary.json')
    check(args.r78_archive is not None,'Provide --r78-archive')
    check(sha(args.r78_archive)==ARCHIVE_SHA256==receipt['archive']['sha256'],'R78 archive identity differs')
    check(args.r78_archive.stat().st_size==receipt['archive']['bytes']==9736438,'R78 archive size differs')
    check(receipt['status']==independent['status']=='passed','Independent R78 audit did not pass')
    check(receipt['return_commit']==independent['return_commit']==RETURN_COMMIT and receipt['source_commit']==independent['source_commit']==SOURCE_COMMIT,'Return/source pin differs')
    check(receipt['verifier_sha256']==sha(args.repo/'scripts/verify_intensity_return_r79.py'),'Independent R78 verifier changed')
    check(receipt['model_forwards']==receipt['optimizer_updates']==0 and not receipt['producer_or_project_scorer_imported'] and not receipt['torch_ultralytics_cv2_imported'],'Independent audit execution scope differs')
    wanted={'archive_members_verified':193,'published_source_files_verified':94,'source_scripts_in_closure':93,'reference_label_files_verified':80,'exact_identity_checkpoint_controls':4,'ordered_inference_call_records':480,'identity_calls_before_treatment':160,'original_image_hashes_verified':20,'pixel_transforms_reconstructed':60,'native_records_reconstructed':16675,'reference_output_comparisons':96,'reference_image_scores':1920,'reference_case_rows':63408}
    check(all(receipt['checks'][k]==v for k,v in wanted.items()),'Independent R78 audit coverage differs')
    for relative,expected in receipt['outputs_sha256'].items():check(sha(folder/relative)==expected,'Independent result changed: '+relative)
    with zipfile.ZipFile(args.r78_archive) as archive:
        check(archive.testzip() is None,'Returned ZIP CRC error')
        names=archive.namelist();payload={n:archive.read(n) for n in names};inventory=json.loads(payload['inventory.json'])
        check(len(names)==len(set(names))==193 and set(names)==set(inventory)|{'inventory.json'},'Returned inventory is not exhaustive')
    for name,desc in inventory.items():check(len(payload[name])==desc['bytes'] and digest(payload[name])==desc['sha256'],'Returned archive member changed: '+name)
    for name,expected in receipt['returned_evidence_sha256'].items():
        check(digest(payload[name])==expected,'Independent returned-byte binding differs: '+name)
        if (folder/name).is_file():check((folder/name).read_bytes()==payload[name],'Compact evidence differs from returned member: '+name)
    for name,expected in receipt['input_files_sha256'].items():check(digest(payload[name])==expected,'Independent original input differs: '+name)
    for identity,expected in receipt['original_images_sha256'].items():check(sha(args.image_cache/(identity+'.png'))==expected,'Original image changed: '+identity)
    source=json.loads(payload['source.json']);protocol=json.loads(payload['protocol.json'])
    check(source['commit']==SOURCE_COMMIT and source['files_sha256']==receipt['source_files_sha256'],'Executed source metadata differs')
    for relative,expected in source['files_sha256'].items():
        check(digest(payload['source/'+relative])==expected==sha(args.repo/relative),'Frozen source differs: '+relative)
        git_bytes=subprocess.check_output(['git','show',SOURCE_COMMIT+':'+relative],cwd=args.repo)
        check(digest(git_bytes)==expected,'Published source differs: '+relative)
    check(protocol==json.loads(payload['source/docs/thesis/evidence/intensity-probe-r78/protocol.json']),'Executed protocol differs')
    check(saved['measurement']==json.loads(payload['summary.json'])['measurement'],'Returned measurement copy differs')
    check(saved['status']=='completed' and saved['fresh_inference'] is True and saved['interpretation_allowed'] is True and saved['training'] is False,'R78 must be a completed inference-only result')
    check(saved['inference_calls']==480 and not saved['automatic_promotion'] and saved['development_only'],'R78 execution or promotion scope differs')
    models={n+'_'+a:h for n,d in protocol['returns'].items() for a,h in d['models'].items()}
    check(saved['model_sha256']==models,'Checkpoint roles differ')
    gates=json.loads(payload['baseline-gates.json']);check(set(gates)==set(models),'Identity checkpoint set differs')
    check(all(g['passed'] and g['exact_json_equal'] and not g['failures'] and all(x==0 for x in g['maximum_drift'].values()) for g in gates.values()),'Expected four exact identity controls')
    calls=json.loads(payload['calls.json']);check(len(calls)==len({tuple(r) for r in calls})==480 and all(r[1]=='1.0' for r in calls[:160]) and all(r[1]!='1.0' for r in calls[160:]),'Call ordering differs')
    template=args.repo/'notebooks/baomai_intensity_probe_r78.ipynb'
    check(sha(template)==receipt['notebook_sha256'],'Published template differs from completed return attribution')
    rows=independent['rows'];check(len(rows)==96,'All original and averaged reference outcomes must be retained')
    identities=set()
    for row in rows:
        identity=(row['model'],row['reference'],row['gain'],row['view']);check(identity not in identities,'Duplicated independent result row');identities.add(identity)
        m=saved['measurement'][row['model']]['references'][row['reference']][row['gain']][row['view']];d,q=m['detection'],m['pairs']
        expected={'fronts':d['gold_count'],'matches':d['tp'],'misses':d['fn'],'extras':d['fp'],'duplicates':d['duplicate_fp'],'other_extras':d['other_fp'],'pair5':q['within5'],'pair10':q['within10'],'pair_denominator':q['eligible'],'returned_pairs':q['returned_pairs'],'known_corner_groups':m['known_corner_groups']}
        check(all(row[k]==v for k,v in expected.items()),'Independent/producer result mismatch: '+str(identity))
        check(row['extras']==row['duplicates']+row['other_extras'],'Extras partition differs')
        check(m['mean_maximum_corner_error_denominator']==q['returned_pairs'],'Conditional pair mean denominator differs')
        check(abs(row['mean_pair_max_error_px']-m['mean_maximum_corner_error_px'])<=2e-11,'Conditional pair mean differs')
    check(identities=={(model,ref,gain,view) for model in models for ref in protocol['references']['counts'] for gain in ('0.8','1.0','1.2') for view in ('original','two_view')},'Reference/model/gain/output coverage differs')
    return independent,{'status':'completed_and_independently_verified','archive':binding(args.r78_archive),'return_commit':RETURN_COMMIT,'source_commit':SOURCE_COMMIT,'independent_audit':binding(folder/'independent-validation.json'),'notebook_template':binding(template),'notebook_template_cells_executed_here':0,'recorded_fresh_inference_calls':480,'identity_calls':160,'exact_identity_controls':4,'all_reference_rows':rows,'paired_changes':{m:r['paired_changes'] for m,r in saved['measurement'].items()},'detection_changes':{m:r['detection_changes'] for m,r in saved['measurement'].items()},'clipping_summary':independent['clipping_summary'],'mean_error_denominators_retained':True,'score_arithmetic_recomputed_by_document_validator':False,'model_forwards_by_document_validator':0,'scope':'Current archive/source/reference/pixel hashes and separate independent reconstruction dependencies are checked. No model or training run is repeated.'}


def resolved_dependency(name, args, receipt_path):
    candidate=Path(name)
    if candidate.is_absolute() and candidate.is_file():return candidate
    for p in (args.repo/candidate,receipt_path.parent/candidate,args.repo/'docs/thesis'/candidate):
        if p.is_file():return p
    if '/dl/' in str(name):
        p=args.repo/str(name).split('/dl/',1)[1]
        if p.is_file():return p
    raise ValueError('Missing mechanism evidence dependency: '+str(name))


def verify_mechanism(args):
    if args.mechanism_receipt is None:return None
    folder=args.mechanism_receipt.parent
    check(args.expected_mechanism and sha(args.mechanism_receipt)==args.expected_mechanism,'Supply exact --expected-mechanism receipt hash')
    check(args.mechanism_script is not None and args.mechanism_archive is not None,'Provide --mechanism-script and --mechanism-archive')
    receipt=read(args.mechanism_receipt)
    independent_path=args.mechanism_independent_receipt or folder/'independent-validation.json'
    independent=read(independent_path)
    check(receipt['schema']=='occlusion-intrusion-r79-validation-v1' and receipt['status']=='passed','Mechanism producer audit incomplete')
    check(independent['schema']=='occlusion-intrusion-r79-independent-validation-v1' and independent['status']=='passed' and independent['stable_during_validation'],'Independent mechanism audit incomplete')
    check(receipt['script_sha256']==sha(args.mechanism_script),'Mechanism script identity differs')
    rebound={}
    for name,desc in independent['checked_artifacts'].items():
        path=args.mechanism_script if name=='producer_script' else folder/name
        check(path.stat().st_size==desc['bytes'] and sha(path)==desc['sha256'],'Independent mechanism artifact changed: '+name)
        rebound[os.path.relpath(path,args.repo/'docs/thesis')]=desc['sha256']
    check(set(independent['checked_artifacts'])==set(receipt['outputs'])|{'producer_script','validation.json'},'Independent mechanism artifact coverage differs')
    for name,desc in receipt['outputs'].items():
        check(desc==independent['checked_artifacts'][name],'Producer/independent mechanism binding differs: '+name)
    verifier=folder/independent['verifier']['filename']
    check(verifier.stat().st_size==independent['verifier']['bytes'] and sha(verifier)==independent['verifier']['sha256'],'Independent mechanism verifier changed')
    protocol=read(folder/'protocol.json');manifest=read(folder/'input-manifest.json');summary=read(folder/'summary.json')
    archive_desc=independent['source_archive']
    check(archive_desc['bytes']==args.mechanism_archive.stat().st_size==114172522 and archive_desc['sha256']==sha(args.mechanism_archive)==protocol['source_archive_sha256']=='25d109b853718a17c94131d66bb0254b4d2a790e7ab483a608c43c5a58aa206a','Mechanism source archive identity differs')
    check(all(manifest['archive'][k]==archive_desc[k] for k in ('bytes','sha256')),'Mechanism source manifest differs')
    check(independent['source_members']==receipt['inputs']==manifest['members'],'Mechanism source-member coverage differs')
    with zipfile.ZipFile(args.mechanism_archive) as archive:
        for name,desc in independent['source_members'].items():
            data=archive.read(name)
            check(len(data)==desc['bytes'] and digest(data)==desc['sha256'],'Mechanism source member changed: '+name)
    check(sha(folder/'protocol.json')==receipt['protocol_sha256']==summary['protocol_sha256'],'Mechanism protocol changed')
    check(not protocol['training'] and not summary['training'] and not summary['automatic_promotion'],'Mechanism must remain a cached diagnostic')
    check(all(protocol[k]==summary[k]==0 for k in ('model_forwards','optimizer_updates','model_parameter_backward_calls')),'Mechanism execution scope differs')
    check(independent['independence']['no_model_inference_or_training'] and not independent['independence']['producer_imported_or_executed'],'Mechanism verifier independence differs')
    counts={'assigned_records':44086,'target_records':4442,'image_records':157,'case_records':81}
    check(independent['counts']==summary['counts']==counts,'Mechanism record coverage differs')
    check(independent['owner_validation']['all_assigned_owners_exact']==receipt['owner_exact_checks']==44086 and independent['owner_validation']['assigned_case_selectors']==receipt['case_cache_exact_checks']==63,'Mechanism owner/case checks differ')
    check(independent['owner_validation']['all_case_selectors']==81 and independent['owner_validation']['unassigned_case_selectors_excluded']==18,'Mechanism selector eligibility differs')
    check(independent['finite_difference']['rows']==receipt['finite_difference_rows']==44066 and independent['finite_difference']['excluded_near_kinks']==receipt['finite_difference_skipped_kinks']==20,'Mechanism finite-difference coverage differs')
    check(independent['scientific_scope_checks']['sign_classification_tolerance']==protocol['geometry']['classification_tolerance']==1e-12,'Mechanism derivative category tolerance differs')
    exact=independent['opposite_edge_exact_zero_audit']
    check((exact['training_overwide_one_known']['records'],exact['training_overwide_one_known']['weighted_correction_zero_at_1e-12'],exact['training_overwide_one_known']['exact_zero_unweighted_opposite_gradient'])==(455,336,335),'Training opposite-edge zero distinction differs')
    check((exact['selected_one_known_other_extras']['records'],exact['selected_one_known_other_extras']['exact_zero_unweighted_opposite_gradient'])==(25,19),'Selected other-extra zero distinction differs')
    check((exact['assigned_one_known_geometry_misses']['records'],exact['assigned_one_known_geometry_misses']['exact_zero_unweighted_opposite_gradient'])==(3,3),'Selected geometry-miss zero distinction differs')
    return {'status':'passed','receipt':binding(args.mechanism_receipt),'independent_receipt':binding(independent_path),'script':binding(args.mechanism_script),'independent_verifier':binding(verifier),'archive':binding(args.mechanism_archive),'source_members_rehashed':independent['source_members'],'dependencies_rehashed':rebound,'counts':counts,'opposite_edge_exact_zero_audit':exact,'scientific_scope_checks':independent['scientific_scope_checks'],'model_or_training_execution_repeated':False,'scope':'Both mechanism receipts, their exact source archive/members, both scripts and all output dependencies are rebound. The independent audit reconstructs the numeric mechanism; this document validator does not repeat it.'}


def verify_case_panels(args):
    folder=args.case_evidence
    data=read(folder/'case-data.json');photometry=read(args.return_evidence/'photometry.json')
    audit=read(args.return_evidence/'independent-validation.json')
    check(data['display_only'] and not data['annotation_changes'] and data['model_forwards']==0 and data['view']=='two_view' and data['reference']=='r73','Case-display scope differs')
    check(data['builder_sha256']==sha(folder/'build_panels.py'),'Case display builder changed')
    sources={'changed_cases':'independent-primary-changed-cases.json','independent_cases':'independent-reference-cases.json.gz','photometry':'photometry.json','independent_validation':'independent-validation.json'}
    check(set(data['input_sha256'])==set(sources)|{'replay_details'},'Case input coverage differs')
    for role,name in sources.items():check(data['input_sha256'][role]==sha(args.return_evidence/name),'Case input changed: '+role)
    with zipfile.ZipFile(args.r78_archive) as archive:check(digest(archive.read('replay-details.json.gz'))==data['input_sha256']['replay_details'],'Case replay input changed')
    rows=[];identities=set()
    for case in data['cases']:
        identity=case['id'];image_id=identity.split('/')[0];identities.add(identity)
        image_path=args.image_cache/(image_id+'.png')
        check(sha(image_path)==case['image_sha256']==audit['original_images_sha256'][image_id],'Case original image changed')
        check(sha(folder/case['panel'])==case['panel_sha256'],'Case display image changed')
        with Image.open(image_path) as original:rgb=original.convert('RGB')
        check(rgb.size==(1280,720),'Case original dimensions differ')
        bands=rgb.split();maximum=ImageChops.lighter(ImageChops.lighter(bands[0],bands[1]),bands[2])
        whole_histogram=maximum.histogram();check(len(whole_histogram)==256,'Unexpected image histogram')
        check({r['gain'] for r in case['gains']}=={'0.8','1.0','1.2'},'Case gain coverage differs')
        for row in case['gains']:
            gain=float(row['gain']);x0,y0,x1,y1=row['reference']['bbox_xyxy']
            # A pixel centre lies in [a,b) exactly when its integer index is in
            # [ceil(a-0.5), ceil(b-0.5)). This independently avoids the builder's masks.
            bounds=(max(0,math.ceil(x0-.5)),max(0,math.ceil(y0-.5)),min(1280,math.ceil(x1-.5)),min(720,math.ceil(y1-.5)))
            count=(bounds[2]-bounds[0])*(bounds[3]-bounds[1]);check(count>0,'Empty case reference rectangle')
            local_histogram=maximum.crop(bounds).histogram()
            clipping=lambda hist:sum(n for value,n in enumerate(hist) if value*gain>255 or value*gain<0)
            local,whole=clipping(local_histogram),clipping(whole_histogram)
            check(row['reference_region_pixels']==count and row['reference_region_newly_clipped_any_pixels']==local,'Case local clipping count differs')
            check(abs(row['reference_region_newly_clipped_any_pixel_fraction']-local/count)<1e-15 and abs(row['full_image_newly_clipped_any_pixel_fraction']-whole/(1280*720))<1e-15,'Case clipping fraction differs')
            lookup=[min(255,max(0,round(value*gain))) for value in range(256)]
            transformed=rgb.point(lookup*3).tobytes('raw','BGR')
            check(digest(transformed)==row['transformed_bgr_sha256']==photometry[row['gain']][image_id]['transformed_bgr_sha256'],'Case transformed pixels differ')
            rows.append({'id':identity,'gain':row['gain'],'reference_region_pixels':count,'clipped_reference_pixels':local,'clipped_full_image_pixels':whole,'reference_clipping_fraction':local/count,'full_image_clipping_fraction':whole/(1280*720)})
    check(identities=={'new_000008/R011','new_000007/R013','new_000011/R059'} and len(rows)==9,'Case evidence coverage differs')
    return {'status':'passed','case_data':binding(folder/'case-data.json'),'builder':binding(folder/'build_panels.py'),'original_images_rehashed':3,'transformed_pixels_reconstructed':9,'local_clipping_method':'Pillow maximum-channel histograms over independently calculated integer pixel-centre bounds','rows':rows,'model_forwards':0,'annotation_edits':False}


def verify_manuscript(args, prior, independent):
    text=args.source.read_text();old=args.previous_source.read_text();requirements=(args.repo/'docs/thesis/requirements.md').read_text()
    prior_tables,current=tables(old),tables(text);check(len(prior_tables)==16 and len(current)>=17,'Expected 16 preserved tables and a new completed intensity table')
    mapping={};next_index=0
    for number,body in enumerate(prior_tables,1):
        candidates=[i for i in range(next_index,len(current)) if current[i]==body]
        check(bool(candidates),'Preserved table body changed: '+str(number));idx=candidates[0];mapping[number]=idx+1;next_index=idx+1
    prior_eq=re.findall(r'\$\$[\s\S]*?\$\$',old);current_eq=re.findall(r'\$\$[\s\S]*?\$\$',text)
    check(prior_eq==current_eq and len(current_eq)==6,'Six preserved equations changed')
    captions=list(map(int,re.findall(r'^Table (\d+)\.',text,re.M)));check(captions==list(range(1,len(current)+1)),'Table captions are not consecutive')
    intensity=[(i+1,table_cells(t)) for i,t in enumerate(current) if len(table_cells(t))==13 and any(x.lower()=='gain' for x in table_cells(t)[0])]
    check(len(intensity)==1,'Expected one 12-row intensity result table')
    intensity_number,intensity_rows=intensity[0];check(len(intensity_rows[0])==8,'Intensity table needs checkpoint,gain and six outcome columns')
    check([x.lower() for x in intensity_rows[0][2:6]]==['misses','extras','duplicates','other extras'],'Intensity table must distinguish total,duplicate and other extras')
    caption=re.search(rf'^Table {intensity_number}\. (.+)$',text,re.M).group(1)
    check('two-view' in caption and re.search(r'\b583\b',caption) and 'denominator' in caption and 'Duplicates are included in extras' in caption,'Intensity caption must state averaged corners, the complete-pair denominator and the extras partition')
    observed=set()
    for actual in intensity_rows[1:]:
        label=actual[0].lower();seed=46 if re.search(r'\b46\b',label) else 47 if re.search(r'\b47\b',label) else None
        schedule='native_decay' if 'native' in label else 'constant_many' if 'constant' in label else None
        check(seed is not None and schedule is not None,'Intensity checkpoint label ambiguous: '+actual[0]);model=f'r{76 if seed==46 else 77}_{schedule}';gain=f'{float(actual[1]):.1f}'
        check((model,gain) not in observed,'Duplicate intensity table row');observed.add((model,gain))
        row=next(r for r in independent['rows'] if r['model']==model and r['gain']==gain and r['reference']=='r73' and r['view']=='two_view')
        values=[int(v.split('/')[0].strip()) for v in actual[2:]]
        check(values==[row[k] for k in ('misses','extras','duplicates','other_extras','pair5','pair10')],'Intensity table differs from independent outcome: '+str((model,gain)))
        for value in actual[-2:]:
            if '/' in value:check(int(value.split('/')[1])==row['pair_denominator'],'Pair success denominator differs')
    check(len(observed)==12,'All 12 model/gain combinations are required')
    refs,prior_refs=references(text),references(old)
    check(len(prior_refs)==26 and all(refs.get(k)==v for k,v in prior_refs.items()),'Prior 26 bibliography entries changed')
    check(sorted(refs)==list(range(1,len(refs)+1)),'Bibliography numbering has gaps')
    bibliography=read(args.repo/'docs/thesis/bibliography-fyp-i.json')['entries']
    check(refs=={r['reference_number']:r['ieee_entry'] for r in bibliography},'Bibliography/catalog mismatch')
    first=list(dict.fromkeys(map(int,re.findall(r'\[(\d+)\]',text.split('## 10 References\n',1)[0]))))
    check(first==list(range(1,len(refs)+1)),'IEEE first-citation order differs')
    check(';' not in text and ';' not in requirements,'Semicolons are forbidden')
    visible=re.sub(r'!?\[([^\]]*)\]\([^)]*\)',r'\1',text)
    check(not re.search(r'github|PR\s*#?\d+|\br\d{2}\b',visible,re.I),'Project codes/links belong outside manuscript')
    check(not re.search(r'^#+ .*acknowledg',text,re.M|re.I),'Acknowledgements should be omitted')
    headings=re.findall(r'^#{2,3} (\d+(?:\.\d+)*) (.+)$',text,re.M)
    check(len(set(n for n,t in headings))==len(headings),'Duplicate decimal heading')
    check(any(n=='7.13' for n,t in headings),'Completed intensity result section 7.13 missing')
    if 'cached diagnostic' in text and 'Repulsion Loss' in text:check(args.mechanism_receipt is not None,'Cached Repulsion Loss claims require explicit mechanism evidence')
    abstract_words=len(chapter(text,1).split());check(150<=abstract_words<=300,'Abstract must have 150–300 words')
    figs=list(map(int,re.findall(r'^Figure (\d+)\.',text,re.M)));check(figs==list(range(1,len(figs)+1)) and figs,'Figure numbering differs')
    return {'table_map':mapping,'source_tables':current,'intensity_table_number':intensity_number,'new_table_numbers':[n for n in range(1,len(current)+1) if n not in mapping.values()],'references':refs,'first_citations':first,'headings':headings,'abstract_words':abstract_words,'figures':len(figs),'whitespace_words':len(text.split()),'source_sha256':sha(args.source)}

def pdf_heading_pages(pdf, headings):
    """Adapt the builder's bold-heading finder without importing its CLI."""
    normalize = lambda value: re.sub(r"[^\w]+", "", value, flags=re.UNICODE).casefold()
    wanted = {normalize(row["search_text"]): row for row in headings}
    titles = {normalize(row["title"]): row for row in headings}
    candidates = {row["id"]: [] for row in headings}
    for page_number, page in enumerate(pdf, 1):
        for block in page.get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            spans = [span for line in block["lines"] for span in line["spans"] if span["text"].strip()]
            if not spans or max(span["size"] for span in spans) < 11.8:
                continue
            if not all((span["flags"] & 16) or "bold" in span["font"].lower() for span in spans):
                continue
            text = normalize(" ".join(span["text"] for span in spans))
            found = wanted.get(text) or titles.get(text)
            if found:
                candidates[found["id"]].append(page_number)
    check(all(len(pages) == 1 for pages in candidates.values()), "PDF heading detection incomplete or ambiguous")
    return {name: pages[0] for name, pages in candidates.items()}


def verify_document(args, manuscript):
    for field in ["docx", "pdf", "qa_dir", "headings_manifest", "page_map", "equation_review", "technical_review"]:
        check(getattr(args, field) is not None, f"Final validation requires --{field.replace('_', '-')}")
    source_sha, docx_sha, pdf_sha = sha(args.source), sha(args.docx), sha(args.pdf)
    check(source_sha == args.expected_source and docx_sha == args.expected_docx and pdf_sha == args.expected_pdf,
          "Final source/DOCX/PDF hashes differ from the requested review")
    manifest = read(args.headings_manifest)
    equation = read(args.equation_review)
    editorial = read(args.technical_review)
    check(manifest["source_sha256"] == equation["source_sha256"] == source_sha, "Build/equation source mismatch")
    check(equation["status"] == "passed" and equation["docx_sha256"] == docx_sha and
          equation["rendered_pdf_sha256"] == pdf_sha, "Equation review does not bind the final artifacts")
    check(len(manifest["headings"]) == len(manuscript["headings"]) and manifest["toc_has_page_numbers"], "Final contents manifest incomplete")
    check(equation["structure"]["data_tables"] == len(manuscript["source_tables"]) and equation["structure"]["equation_layout_rows"] == 6,
          "Equation review has stale document counts")
    required_topics = {"benchmark_and_method_identity", "completed_intensity_protocol",
                       "identity_controls_and_execution_scope", "intensity_rows_and_denominators",
                       "separate_misses_duplicates_other_extras", "changed_cases_and_retained_output_limits",
                       "photometric_clipping_and_physical_scope", "visibility_and_small_fragment_scope",
                       "development_and_seed_limits", "citations_and_source_scope",
                       "preserved_equations_and_tables", "physical_scope_and_units"}
    if args.mechanism_receipt:
        required_topics.add("repgt_mechanism_and_limits")
    check(editorial["status"] in {"pass", "passed"} and editorial["report_source_sha256"] == source_sha,
          "Technical review is not for the final source")
    check(not editorial["material_corrections_remaining"] and required_topics <= set(editorial["checks"]),
          "Technical review incomplete")
    check(all(editorial["checks"][topic]["status"] in {"pass", "passed"} for topic in required_topics),
          "Technical review has a failing topic")
    check(editorial.get('inputs_sha256'), 'Technical review must bind reviewed scientific inputs')
    for name, expected in editorial['inputs_sha256'].items():
        check(sha(args.repo/name)==expected, 'Technical-review evidence changed: '+name)
    with zipfile.ZipFile(args.docx) as archive:
        check(archive.testzip() is None, "DOCX ZIP integrity failure")
        xml = etree.fromstring(archive.read("word/document.xml"))
        styles = etree.fromstring(archive.read("word/styles.xml"))
    check(len(xml.xpath("//m:oMathPara", namespaces=NS)) == 6, "Expected six editable native equations")
    check(len(xml.xpath("//w:tbl", namespaces=NS)) == len(manuscript["source_tables"])+6, "Native data/equation table count differs")
    check(len(xml.xpath("//wp:inline", namespaces=NS)) == manuscript["figures"], "Native figure count differs from manuscript")
    data_tables = [table for table in xml.xpath("//w:body/w:tbl", namespaces=NS)
                   if not table.xpath(".//m:oMath", namespaces=NS)]
    check(len(data_tables) == len(manuscript["source_tables"]), "Native data table count mismatch")
    for number, (native, source_table) in enumerate(zip(data_tables, manuscript["source_tables"]), 1):
        native_rows = [["".join(cell.xpath(".//w:t/text()", namespaces=NS))
                        for cell in row.xpath("./w:tc", namespaces=NS)]
                       for row in native.xpath("./w:tr", namespaces=NS)]
        check(native_rows == table_cells(source_table), f"Native table {number} differs from source")
    ref_paragraphs = [paragraph for paragraph in xml.xpath("//w:p", namespaces=NS)
                      if re.match(r"^\[\d+\]", "".join(paragraph.xpath(".//w:t/text()", namespaces=NS)))]
    check(len(ref_paragraphs) == len(manuscript["references"]), "Native bibliography entry count mismatch")
    for number, paragraph in enumerate(ref_paragraphs, 1):
        check(len(paragraph.xpath(".//w:tab", namespaces=NS)) == 1, "Bibliography number tab missing")
        value = "".join(paragraph.xpath(".//w:t/text()", namespaces=NS)).replace("\u200b", "")
        check(value == f"[{number}]" + manuscript["references"][number], "Native bibliography differs from source")
    normal = styles.xpath('//w:style[@w:styleId="Normal"]', namespaces=NS)[0]
    check(normal.xpath("./w:rPr/w:sz/@w:val", namespaces=NS) == ["24"] and
          normal.xpath("./w:rPr/w:rFonts/@w:ascii", namespaces=NS) == ["Times New Roman"] and
          normal.xpath("./w:pPr/w:spacing/@w:line", namespaces=NS) == ["276"], "Body typography changed")
    bibliography_style = styles.xpath('//w:style[@w:styleId="Bibliography"]', namespaces=NS)[0]
    check(bibliography_style.xpath("./w:rPr/w:sz/@w:val", namespaces=NS) == ["20"] and
          bibliography_style.xpath("./w:pPr/w:ind/@w:hanging", namespaces=NS) == ["454"],
          "Bibliography font or hanging indent changed")
    for section in xml.xpath("//w:sectPr", namespaces=NS):
        for side in ["top", "bottom", "left", "right"]:
            check(section.xpath(f"./w:pgMar/@w:{side}", namespaces=NS) == ["1417"],
                  "Expected 25 mm document margins")
    check(not xml.xpath('//w:tr/w:trPr/w:trHeight[@w:hRule="exact"]', namespaces=NS), "Fixed-height table rows risk clipping")
    with fitz.open(args.pdf) as pdf:
        page_count = len(pdf)
        check({(page.rect.width, page.rect.height) for page in pdf} == {(612.0, 792.0)}, "Expected Letter portrait")
        check(all("\ufffd" not in page.get_text() for page in pdf), "PDF contains replacement characters")
        pages = pdf_heading_pages(pdf, manifest["headings"])
        check(pages == read(args.page_map)["pages"], "Final heading pages differ from the supplied page map")
        check(all(row["page"] == pages[row["id"]] for row in manifest["headings"]), "Contents page numbers are stale")
        links = xml.xpath("//w:hyperlink[@w:anchor]", namespaces=NS)
        anchors = [link.get("{" + NS["w"] + "}anchor") for link in links]
        check(len(links) == len(manuscript["headings"]) and set(anchors) == set(pages), "Native contents links mismatch")
        check(set(anchors) <= set(xml.xpath("//w:bookmarkStart/@w:name", namespaces=NS)), "Missing heading bookmark")
        reference_text = "\n".join(pdf[i].get_text() for i in range(pages["hdg_10"] - 1, pages["hdg_11"] - 1))
        check(list(map(int, re.findall(r"\[(\d+)\]", reference_text))) == list(range(1, len(manuscript["references"])+1)), "Rendered bibliography incomplete")
        header_checks = []
        for number, table in enumerate(data_tables,1):
            cells=table.xpath("./w:tr[1]/w:tc",namespaces=NS)
            headers=["".join(cell.xpath(".//w:t/text()",namespaces=NS)) for cell in cells]
            for header in headers:
                if header not in {"Photographs","Duplicates","Other extras"}:
                    continue
                found=[i+1 for i,page in enumerate(pdf)
                       if f"Table {number}." in page.get_text() and header in re.sub(r"\s+"," ",page.get_text())]
                check(len(found)==1,f"Complete rendered header missing for table {number}: {header}")
                header_checks.append({"table":number,"header":header,"page":found[0]})
    reviews = args.page_review or sorted(args.qa_dir.glob("visual-pages-*.json"))
    check(bool(reviews), "No current visual page receipts supplied")
    inspected, review_bindings = [], []
    for path in reviews:
        review = read(path)
        check(review["status"] in {"pass", "passed"} and not review.get("issues"), "Visual review has open issues")
        if "artifacts" in review:
            check(review["artifacts"]["pdf"]["sha256"] == pdf_sha and
                  review["artifacts"]["docx"]["sha256"] == docx_sha and
                  review["artifacts"]["report"]["sha256"] == source_sha, "Visual receipt artifact mismatch")
        else:
            check(review.get("pdf_sha256", review.get("pdf", {}).get("sha256")) == pdf_sha, "Visual receipt PDF mismatch")
            for key in ["source_sha256", "report_source_sha256"]:
                check(key not in review or review[key] == source_sha, "Visual receipt source mismatch")
            check("docx_sha256" not in review or review["docx_sha256"] == docx_sha, "Visual receipt DOCX mismatch")
        for item in review["pages"]:
            check(item["status"] in {"pass", "passed"} and not item.get("issues") and item.get("observations"),
                  "Every page needs a passed actual inspection and observations")
            image_path = args.qa_dir / f"page-{item['page']}.png"
            check(sha(image_path) == item["sha256"], "Reviewed PNG changed")
            with Image.open(image_path) as image:
                check(image.format == "PNG" and min(image.size) >= 1000, "Expected full-page native-resolution PNG")
                dimensions = list(image.size)
            inspected.append({**item, "pixel_dimensions": dimensions})
        for item in review.get("supplemental_files", []):
            supplemental_path = Path(item["path"])
            if not supplemental_path.is_absolute():
                supplemental_path = path.parent / supplemental_path
            check(sha(supplemental_path) == item["sha256"], "Supplemental visual-review evidence changed")
            if "pdf_sha256" in item:
                check(item["pdf_sha256"] == pdf_sha, "Supplemental visual-review PDF binding differs")
        review_bindings.append(binding(path))
    check(sorted(row["page"] for row in inspected) == list(range(1, page_count + 1)),
          "Every final page must be inspected exactly once")
    check(len(list(args.qa_dir.glob("page-*.png"))) == page_count, "Unexpected final page-image inventory")
    return {"pages": page_count, "heading_page_map": pages, "header_checks": header_checks,
            "source_sha256": source_sha, "docx": binding(args.docx), "pdf": binding(args.pdf),
            "headings_manifest": binding(args.headings_manifest), "page_map": binding(args.page_map),
            "equation_review": binding(args.equation_review), "technical_review": binding(args.technical_review),
            "visual_review": {"receipts": review_bindings, "pages": sorted(inspected, key=lambda row: row["page"]),
                              "defects_found": 0, "all_final_pages_individually_reviewed": True}}



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    for name in ('source','previous-validation','previous-source','return-evidence','r78-archive','image-cache','case-evidence','mechanism-receipt','mechanism-independent-receipt','mechanism-script','mechanism-archive','docx','pdf','qa-dir','headings-manifest','page-map','equation-review','technical-review','output'):
        parser.add_argument('--'+name,type=Path)
    for name in ('expected-source','expected-docx','expected-pdf','expected-mechanism'):parser.add_argument('--'+name)
    parser.add_argument('--page-review',type=Path,action='append',default=[])
    parser.add_argument('--extra-evidence-dir',type=Path,action='append',default=[])
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args();args.repo=args.repo.resolve();base=args.repo/'docs/thesis'
    defaults={'source':base/'report.md','previous_validation':base/'history/report-validation-r78.json','previous_source':base/'history/report-r78.md','return_evidence':base/'evidence/intensity-probe-r78-return','image_cache':args.repo.parent/'r78-original-images','case_evidence':base/'evidence/intensity-response-r79/case-review','technical_review':base/'evidence/report-r79/technical-review.json','output':base/'report-validation-fyp-i.json'}
    for k,v in defaults.items():
        if getattr(args,k) is None:setattr(args,k,v)
    prior,history=verify_history(args);independent,current=verify_intensity(args);cases=verify_case_panels(args);mechanism=verify_mechanism(args);manuscript=verify_manuscript(args,prior,independent)
    if args.prepare_only:
        print(json.dumps({'status':'preflight_passed','source_sha256':manuscript['source_sha256'],'historical_bindings_rehashed':553,'tables':len(manuscript['source_tables']),'references':len(manuscript['references']),'headings':len(manuscript['headings']),'figures':manuscript['figures'],'equations':6,'intensity_status':current['status'],'case_pixels':cases['status'],'mechanism':mechanism['status'] if mechanism else None,'final_document_validation_performed':False,'output_written':False},indent=2));return
    document=verify_document(args,manuscript)
    evidence=dict(prior['evidence_sha256'])
    folders=[args.return_evidence,args.case_evidence,base/'evidence/report-r79',*args.extra_evidence_dir]
    if args.mechanism_receipt:folders.append(args.mechanism_receipt.parent)
    extra=[args.previous_validation,args.previous_source,Path(__file__),args.repo/'scripts/verify_intensity_return_r79.py',args.equation_review,args.technical_review]
    if args.mechanism_script:extra.append(args.mechanism_script)
    extra.extend(p for folder in folders for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for path in sorted(set(extra)):
        relative=os.path.relpath(path,base);expected=sha(path);check(relative not in evidence or evidence[relative]==expected,'Prior binding would be overwritten: '+relative);evidence[relative]=expected
    support=[base/name for name in ('requirements.md','README.md','report-source-map.md','bibliography-fyp-i.json','intensity-probe-r78.md','intensity-probe-results-r78.md','research-next-errors-r79.md','research-enhancement-duplicates-r79.md','research-thin-occluded-r79.md','experiments.md')]
    result={'schema':'fyp-i-report-validation-v21','status':'passed','validated_at':datetime.now(timezone.utc).isoformat(),'timezone':'UTC','title':read(args.headings_manifest)['title'],'audience':prior['audience'],'report_source_sha256':document['source_sha256'],'docx_filename':args.docx.name,'docx_sha256':document['docx']['sha256'],'docx_bytes':document['docx']['bytes'],'rendered_pdf_sha256':document['pdf']['sha256'],'rendered_pdf_bytes':document['pdf']['bytes'],'validator_sha256':sha(Path(__file__)),'source_builder_sha256':sha(args.repo/'scripts/build_thesis_docx_r56.py'),'bibliography_sha256':sha(base/'bibliography-fyp-i.json'),'requirements_sha256':sha(base/'requirements.md'),'support_file_sha256':{p.name:sha(p) for p in support if p.is_file()},'pages':document['pages'],'abstract_words':manuscript['abstract_words'],'complete_markdown_whitespace_words':manuscript['whitespace_words'],'decimal_headings_in_contents':len(manuscript['headings']),'first_citation_numbers':manuscript['first_citations'],'bibliography_reference_numbers':sorted(manuscript['references']),'numbered_major_equations':6,'equation_layout_rows':6,'figures':manuscript['figures'],'tables':len(manuscript['source_tables']),'acknowledgements_included':False,'heading_page_map':document['heading_page_map'],'document_validation':document,'validation':{'historical_553_scientific_bindings':'unchanged and rechecked','prior_16_table_bodies':'unchanged, mapped by content and order','prior_six_equations':'unchanged','prior_26_references':'unchanged','completed_intensity_return':'193 archive members and independent 96-output reconstruction receipt rebound','intensity_table':'all 12 primary averaged rows match independent results including other extras','complete_outcome_evidence':'all 96 original/averaged/reference rows and conditional mean denominators retained','native_word_contents_equations_tables_and_bibliography':'passed','all_final_page_visual_receipts':'passed','no_semicolons':'passed'},'previous_validation':os.path.relpath(args.previous_validation,base),'previous_validation_sha256':sha(args.previous_validation),'previous_evidence_files_rechecked':553,'historical_evidence':history,'completed_r78_intensity_probe':current,'intensity_case_pixel_audit':cases,'mechanism_audit':mechanism,'editorial_revision':{'prior_tables_preserved':16,'prior_table_number_map':manuscript['table_map'],'new_table_numbers':manuscript['new_table_numbers'],'intensity_table_number':manuscript['intensity_table_number'],'prior_equations_preserved':6,'prior_bibliography_entries_preserved':26,'new_reference_numbers':list(range(27,len(manuscript['references'])+1))},'evidence_sha256':evidence,'model_forwards':0,'optimizer_updates':0,'document_runtime':{'python':platform.python_version(),'pymupdf':fitz.VersionBind,'native_microsoft_word_available':False},'limits':['This validation checks current document structure, actual all-page receipts and evidence bytes. It does not repeat model inference or training.','Historical document/artifact results retain their predecessor provenance. Immediate R78/R77/R76/R73 receipt links are checked, not all older snapshot links.','The completed intensity intervention reuses 20 development photographs and four related checkpoints. Its digital gains are not physical illumination measurements.','Conditional mean errors use returned complete pairs, whereas threshold-success counts retain all eligible reference pairs.','Native Word XML and rendered PDF/PNG review do not constitute a Microsoft Word device test.']}
    check(sha(args.source)==args.expected_source and sha(args.docx)==args.expected_docx and sha(args.pdf)==args.expected_pdf,'Document artifacts changed during validation')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'status':'passed','receipt':str(args.output),'receipt_sha256':sha(args.output),'pages':document['pages'],'headings':len(manuscript['headings']),'references':len(manuscript['references']),'tables':len(manuscript['source_tables']),'equations':6,'historical_bindings_preserved':553,'total_evidence_bindings':len(evidence),'intensity_status':'completed_and_independently_verified'},indent=2))


if __name__=='__main__':main()
