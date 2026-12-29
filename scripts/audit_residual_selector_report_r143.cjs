#!/usr/bin/env node
/* Execute the report's actual inline JavaScript using its source DOM IDs.
 * This checks controls and evidence display, not native browser rendering. */
'use strict';
const fs=require('node:fs'),vm=require('node:vm'),crypto=require('node:crypto');
const file=process.argv[2],output=process.argv[3];
if(!file||!output)throw Error('Usage: node audit_residual_selector_report_r143.cjs report.html audit.json');
const raw=fs.readFileSync(file,'utf8'),nodes=new Map();let assertions=0,states=0,createdBlob,downloaded,revoked=false;
function check(value,message){assertions++;if(!value)throw Error(message);}
function element(tag,id=''){return{tagName:tag.toUpperCase(),id,textContent:'',innerHTML:'',value:'',disabled:false,handlers:{},
 addEventListener(event,handler){this.handlers[event]=handler;},click(){downloaded={href:this.href,download:this.download};},
 getAttribute(name){return this[name]??null;}};}
for(const match of raw.matchAll(/<([A-Za-z][\w:-]*)\b([^>]*)>/g)){
 const id=match[2].match(/\bid="([^"]+)"/);if(!id)continue;
 check(!nodes.has(id[1]),'Duplicate source DOM ID');const node=element(match[1],id[1]),tail=raw.slice(match.index+match[0].length);
 if(match[1]==='script')node.textContent=tail.split('</script>')[0];
 if(match[1]==='select')node.value=tail.split('</select>')[0].match(/<option\b[^>]*value="([^"]+)"/)?.[1]||'';
 nodes.set(id[1],node);
}
const n=id=>{if(!nodes.has(id))throw Error('Unknown source DOM node '+id);return nodes.get(id);};
const data=JSON.parse(n('report-data').textContent),rows=id=>(n(id).innerHTML.match(/<tr\b/g)||[]).length;
check(data.schema==='r143-compact-report-v1','Unexpected payload schema');
check(!raw.includes('<img')&&!raw.includes('data:image')&&!/<script[^>]+src=/.test(raw),'Report has external or image payload');
const context={document:{getElementById:n,createElement:element},window:{},Blob,URL:{createObjectURL(blob){createdBlob=blob;return'blob:r143-audit';},
 revokeObjectURL(url){check(url==='blob:r143-audit','Unexpected URL');revoked=true;}},console};
vm.createContext(context);vm.runInContext(n('report-code').textContent,context,{filename:'actual-inline-r143-report.js'});
const api=context.window.R143Report,b=data.arms.residual_usefulness.development,base=data.historical.r139_primary;
check(!!api,'Report API missing');
check(n('misses').textContent===`${base.fn} → ${b.measurement.fn}`&&n('extras').textContent===`${base.fp} → ${b.measurement.fp}`,'Headline counts differ');
check(n('work').textContent===`${data.work.helper_fits} / ${data.work.new_detector_forwards}`,'Work counters differ');
check(n('headline').textContent.includes(`${b.changes.gained.length} recoveries, ${b.measurement.fp-base.fp} additional extras`),'Headline result differs');
check(n('countIdentity').textContent.includes(`${b.added_outputs} added predictions − ${b.changes.gained.length} new matches = ${b.measurement.fp-base.fp}`)
 &&n('countIdentity').textContent.includes('relative to the R139 primary output'),'Count identity or comparator missing');
check(rows('comparisonRows')===4&&rows('cohortRows')===2&&rows('extensionRows')===6,'Main evidence tables incomplete');
check(data.arms.residual_original.development.new_measurement===false&&data.arms.residual_original.development.images_scored===0,'A must remain unevaluated');
check(n('comparisonRows').innerHTML.includes('Skipped · abstention')&&(n('comparisonRows').innerHTML.match(/>—<\/td>/g)||[]).length===3,'A was assigned unmeasured metrics');
for(const ref of data.r142_comparison.lost_relative_to_r142)check(n('interpretation').textContent.includes(ref),'R142 loss omitted');
for(const ref of data.r142_comparison.gained_relative_to_r142)check(n('interpretation').textContent.includes(ref),'R142 gain omitted');
function checkTrial(index){
 const state=api.getState(),a=data.arms[state.arm],t=a.trials[index];states++;
 check(state.trialIndex===index&&n('trialSelect').value===String(index),'Trial selection state differs');
 check(n('trialMisses').textContent===String(t.measurement.fn)&&n('trialExtras').textContent===String(t.measurement.fp)
  &&n('trialGains').textContent===String(t.gained.length),'Trial metrics differ');
 check(rows('trialRows')===a.trials.length&&(n('calPlot').innerHTML.match(/data-trial="/g)||[]).length===a.trials.length,'Trial table or plot omits a threshold');
 check(!/NaN|undefined|Infinity/.test(n('calPlot').innerHTML),'Nonfinite plot value');
 check(n('previous').disabled===(index===0)&&n('next').disabled===(index===a.trials.length-1),'Navigation boundary differs');
 const pass=t.gained.length>0&&t.lost.length===0&&t.measurement.fp<=a.baseline.fp;
 check(t.abstention||pass===t.eligible,'Recorded gate and arithmetic differ');
 check(n('trialGate').innerHTML.includes(t.abstention?'Abstain · keep primary':pass?'Qualifies on calibration':'Fails calibration gate'),'Displayed gate differs');
 for(const ref of t.gained)check(n('trialCases').textContent.includes(ref),'Recovered reference omitted');
}
for(const arm of ['residual_original','residual_usefulness']){
 n('armSelect').value=arm;n('armSelect').handlers.change();const a=data.arms[arm];
 check(api.getState().arm===arm&&api.getState().trialIndex===a.chosen_index,'Arm control failed to select its fixed rule');
 check(rows('rankingRows')===12&&rows('featureRows')===8,'Candidate or feature rows incomplete');
 for(const coefficient of a.coefficients)check(n('featureRows').innerHTML.includes(coefficient.toFixed(6)),'Coefficient display differs');
 for(const candidate of a.ranking)check(n('rankingRows').innerHTML.includes(candidate.prediction_id),'Ranked candidate missing');
 for(let i=0;i<a.trials.length;i++){
  n('trialSelect').value=String(i);n('trialSelect').handlers.change();checkTrial(i);
  for(const target of ['calPlot','trialRows']){n(target).handlers.click({target:{closest(selector){if(selector!=='[data-trial]')throw Error('Wrong delegated selector');return{getAttribute(name){if(name!=='data-trial')throw Error('Wrong trial attribute');return String(i);}};}}});check(api.getState().trialIndex===i,'Delegated click handler failed');states++;}
 }
 api.showTrial(0);n('previous').handlers.click();checkTrial(0);n('next').handlers.click();checkTrial(1);
 api.showTrial(a.trials.length-1);n('next').handlers.click();checkTrial(a.trials.length-1);
 n('chosen').handlers.click();checkTrial(a.chosen_index);
 n('calPlot').handlers.click({target:{closest(){return null;}}});check(api.getState().trialIndex===a.chosen_index,'Background click changed threshold');
}
const cases={additions:data.additions,extras:data.new_extras,misses:data.remaining_misses};
for(const[view,values]of Object.entries(cases)){n('caseView').value=view;n('caseView').handlers.change();states++;
 check(api.getState().caseView===view&&rows('caseRows')===values.length,'Case view row count differs');
 for(const record of values)check(n('caseRows').innerHTML.includes(record.prediction_id||record.reference_id),'Case identity omitted');
}
check(n('repositoryLink').href===data.repository_url&&n('parentLink').href===data.parent_pr_url,'Source links differ');
for(const digest of Object.values(data.sources))check(n('hashes').innerHTML.includes(digest),'Evidence hash missing');
for(const limit of data.limits)check(n('limits').innerHTML.includes(limit),'Study limitation missing');
check(raw.includes('not an established probability')&&raw.includes('native browser layout is not verified'),'Scope qualification missing');
n('download').handlers.click();
(async()=>{
 check(downloaded.download==='cassette-residual-selector-r143-data.json'&&revoked,'Data download lifecycle failed');
 check(JSON.stringify(JSON.parse(await createdBlob.text()))===JSON.stringify(data),'Downloaded data differs');
 const audit={schema:'r143-report-control-audit-v1',status:'passed',assertions,exercised_view_states:states,
  arms:Object.keys(data.arms),calibration_trials_including_abstention:Object.fromEntries(Object.entries(data.arms).map(([k,a])=>[k,a.trials.length])),
  case_views:Object.keys(cases),actual_inline_javascript_executed:true,source_dom_ids:nodes.size,
  downloaded_data_verified:true,native_browser_rendering_verified:false,
  report_sha256:crypto.createHash('sha256').update(raw).digest('hex'),
  inline_script_sha256:crypto.createHash('sha256').update(n('report-code').textContent).digest('hex'),
  audit_source_sha256:crypto.createHash('sha256').update(fs.readFileSync(__filename)).digest('hex'),
  limits:'Source DOM/control/content execution, not native browser typography, layout or mobile rendering'};
 fs.writeFileSync(output,JSON.stringify(audit,null,2)+'\n');console.log(JSON.stringify(audit,null,2));
})().catch(error=>{console.error(error);process.exitCode=1;});
