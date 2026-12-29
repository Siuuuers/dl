#!/usr/bin/env node
/* Execute the actual R142 report JavaScript against DOM nodes parsed from HTML.
 * This checks content and handlers; it does not claim native browser rendering.
 */
'use strict';
const fs=require('node:fs'),vm=require('node:vm'),crypto=require('node:crypto');
const path=process.argv[2],out=process.argv[3];
if(!path||!out)throw new Error('Usage: node audit_head_selector_report_r142.cjs report.html audit.json');
const raw=fs.readFileSync(path,'utf8'),nodes=new Map();
let checks=0,states=0,downloaded=null,createdBlob=null,revoked=false;
function check(value,message){checks++;if(!value)throw new Error(message);}
function decode(value){return value.replaceAll('&amp;','&').replaceAll('&quot;','"').replaceAll('&#39;',"'").replaceAll('&lt;','<').replaceAll('&gt;','>');}
function element(tag,id=''){
 return {tagName:tag.toUpperCase(),id,textContent:'',innerHTML:'',value:'',disabled:false,href:'',download:'',handlers:{},
  addEventListener(event,handler){check(typeof handler==='function','Handler must be callable');this.handlers[event]=handler;},
  click(){downloaded={href:this.href,download:this.download};},getAttribute(name){return this[name]??null;}};
}
for(const match of raw.matchAll(/<([A-Za-z][\w:-]*)\b([^>]*)>/g)){
 const id=match[2].match(/\bid="([^"]+)"/);if(!id)continue;
 check(!nodes.has(id[1]),'Duplicate source DOM ID '+id[1]);
 const node=element(match[1],id[1]);
 for(const name of ['value','min','max','step']){const attr=match[2].match(new RegExp('\\b'+name+'="([^"]*)"'));if(attr)node[name]=decode(attr[1]);}
 const remaining=raw.slice(match.index+match[0].length);
 if(match[1]==='select'){
  const body=remaining.split('</select>')[0],option=body.match(/<option\b[^>]*value="([^"]+)"/);
  node.value=option?decode(option[1]):'';
 }
 if(match[1]==='script')node.textContent=remaining.split('</script>')[0];
 nodes.set(id[1],node);
}
check(nodes.has('report-data')&&nodes.has('report-code'),'Actual source scripts required');
const data=JSON.parse(nodes.get('report-data').textContent);
check(data.schema==='r142-compact-report-v1','Unexpected data schema');
check(!raw.includes('<img')&&!raw.includes('data:image'),'Report must not silently duplicate image payloads');
const context={document:{getElementById(id){check(nodes.has(id),'Missing source DOM node '+id);return nodes.get(id);},
  createElement(tag){return element(tag);}},window:{},Blob,URL:{createObjectURL(blob){createdBlob=blob;return 'blob:report-audit';},
  revokeObjectURL(url){check(url==='blob:report-audit','Unexpected blob revocation');revoked=true;}},console};
vm.createContext(context);vm.runInContext(nodes.get('report-code').textContent,context,{filename:'actual-inline-r142-report.js'});
const api=context.window.R142Report,n=id=>nodes.get(id),rowCount=id=>(n(id).innerHTML.match(/<tr\b/g)||[]).length;
check(!!api,'Actual report API missing');
check(n('misses').textContent===`${data.measurements.r116.one2one.detection.fn} → ${data.measurements.r116.selector.detection.fn}`,'Miss counts differ');
check(n('extras').textContent===`${data.measurements.r116.one2one.detection.fp} → ${data.measurements.r116.selector.detection.fp}`,'Extra counts differ');
check(n('headline').textContent===`${data.changes.r116.gained.length} recoveries, ${data.measurements.r116.selector.detection.fp-data.measurements.r116.one2one.detection.fp} more extras`,'Headline differs');
check(n('countFormula').textContent.includes(`${data.added_outputs} − ${data.changes.r116.gained.length} + ${data.changes.r116.lost.length}`),'Exact count identity not shown');
check(n('publicationLink').href===data.publication_url,'Publication link differs');
check(n('historicalLink').href===data.historical_source_url,'Historical source link differs');
for(const ref of ['r116','r111']){
 n('reference').value=ref;n('reference').handlers.change();states++;
 check(api.getState().reference===ref,'Reference change handler failed');
 check(rowCount('comparisonRows')===5,'Comparator table row count differs');
 const chosen=data.measurements[ref].selector.detection;
 check(n('comparisonRows').innerHTML.includes(`>${chosen.tp}</td><td class="num">${chosen.fn}</td><td class="num">${chosen.fp}</td>`),'Selected comparator numbers differ');
}
const cases={additions:data.additions.length,misses:data.baseline_misses.length,extras:data.new_extras.length,images:data.per_image.length};
for(const [view,count] of Object.entries(cases)){
 n('caseView').value=view;n('caseView').handlers.change();states++;
 check(api.getState().caseView===view,'Case view state differs');
 check(rowCount('caseRows')===count,'Case row count differs '+view);
 const identities=view==='additions'?data.additions.map(r=>r.prediction_id):view==='misses'?data.baseline_misses.map(r=>r.reference_id):view==='extras'?data.new_extras.map(r=>r.prediction_id):data.per_image.map(r=>r.image);
 for(const id of identities)check(n('caseRows').innerHTML.includes(id),'Case identity omitted: '+id);
}
function validateTrial(index){
 const row=data.calibration.trials[index],base=data.calibration.baseline.detection;
 check(api.getState().trialIndex===index,'Trial state differs');
 check(n('trialSelect').value===String(index)&&n('trialSlider').value===String(index),'Trial controls out of sync');
 check(n('trialGains').textContent===String(row.changes.gained.length),'Displayed recoveries differ');
 check(n('trialLost').textContent===String(row.changes.lost.length),'Displayed losses differ');
 check(n('trialMisses').textContent===String(row.measurement.detection.fn),'Displayed trial misses differ');
 check(n('trialExtras').textContent===String(row.measurement.detection.fp),'Displayed trial extras differ');
 check(n('previous').disabled===(index===0),'Previous disabled state differs');
 check(n('next').disabled===(index===data.calibration.trials.length-1),'Next disabled state differs');
 check(rowCount('trialRows')===data.calibration.trials.length,'Recorded threshold table is incomplete');
 check((n('calPlot').innerHTML.match(/data-trial="/g)||[]).length===data.calibration.trials.length,'Plot omits a trial');
 check(!/NaN|undefined|Infinity/.test(n('calPlot').innerHTML),'Nonfinite plot content');
 const good=Number(row.changes.gained.length>0)+Number(row.changes.lost.length===0)+Number(row.measurement.detection.fp<=base.fp);
 check((n('trialGates').innerHTML.match(/class="badge good"/g)||[]).length===good,'Gate status differs');
 check(row.abstention||row.eligible===(good===3),'Recorded eligibility inconsistent');
 for(const identity of row.changes.gained)check(n('trialCases').textContent.includes(identity),'Recovered calibration identity omitted');
 states++;
}
for(let i=0;i<data.calibration.trials.length;i++){
 n('trialSelect').value=String(i);n('trialSelect').handlers.change();validateTrial(i);
 n('trialSlider').value=String(i);n('trialSlider').handlers.input();validateTrial(i);
 n('calPlot').handlers.click({target:{closest(selector){check(selector==='[data-trial]','Unexpected plot event selector');return{getAttribute(name){check(name==='data-trial','Unexpected plot attribute');return String(i);}};}}});validateTrial(i);
}
api.showTrial(0);n('previous').handlers.click();validateTrial(0);
for(let i=1;i<data.calibration.trials.length;i++){n('next').handlers.click();validateTrial(i);}
n('next').handlers.click();validateTrial(data.calibration.trials.length-1);
n('chosen').handlers.click();validateTrial(data.calibration.chosen_index);
n('calPlot').handlers.click({target:{closest(){return null;}}});validateTrial(data.calibration.chosen_index);
check(rowCount('featureRows')===8,'Feature table must contain exactly eight features');
for(const coefficient of data.model.coef)check(n('featureRows').innerHTML.includes(coefficient.toFixed(5)),'Displayed coefficient differs');
const freePositive=data.independent_audit.fit_admission_census.filter(r=>!r.primary_conflict&&r.label===1).reduce((a,r)=>a+r.examples,0);
check(n('residualFitNote').textContent.includes(`Only ${freePositive} of`),'Residual-positive limitation differs');
check(n('residualFitNote').textContent.includes('proposal counts, not recovered-reference counts'),'Residual counts misqualified');
if(data.incremental){
 check(n('usefulnessBlock').hidden===false,'Incremental census block not shown');
 check(rowCount('usefulnessRows')===2,'Incremental census partition rows differ');
 for(const [partition,row] of Object.entries(data.incremental.summary_by_partition)){
  const useful=row['category:incremental_recovery']||0;
  check(n('usefulnessRows').innerHTML.includes(`>${row.eligible_isolated_additions}</td><td class="num">${useful}</td><td class="num">${row.eligible_isolated_additions-useful}</td><td class="num">${row.unique_recoverable_reference_ids}</td>`),'Incremental census numbers differ '+partition);
 }
 check(n('usefulnessQualification').textContent.includes('post-outcome, reference-aware supervision diagnostic'),'Post-outcome scope missing');
 check(n('usefulnessQualification').textContent.includes('not a second trained selector'),'Untested target qualification missing');
 check(n('usefulnessQualification').textContent.includes('useful in isolation may still compete'),'Single-addition caveat missing');
 check(n('usefulnessQualification').textContent.includes('ownership remains unresolved'),'Ambiguous ownership caveat missing');
 check(n('usefulnessQualification').textContent.includes(`All ${freePositive} original conflict-free positive fitting proposals are useful when tested alone`),'Original positive examples incorrectly characterized');
}
check(raw.includes('previously matched reference identities cannot be lost')&&raw.includes('prediction that owns a reference can still change'),'Conditional append-only matching distinction missing');
check(rowCount('cornerRows')===5,'Corner/empty/invalid table incomplete');
for(const digest of Object.values(data.sources))check(n('hashes').innerHTML.includes(digest),'Provenance digest omitted');
n('download').handlers.click();
(async()=>{
 check(downloaded.download==='cassette-head-selector-r142-data.json'&&revoked,'Download lifecycle failed');
 const payload=JSON.parse(await createdBlob.text());
 check(JSON.stringify(payload)===JSON.stringify(data),'Downloaded JSON differs from embedded data');
 const manifest={schema:'r142-report-control-audit-v1',status:'passed',assertions:checks,
  exercised_view_states:states,calibration_trials_including_abstention:data.calibration.trials.length,
  case_views:Object.keys(cases),reference_views:['r116','r111'],
  inline_script_sha256:crypto.createHash('sha256').update(nodes.get('report-code').textContent).digest('hex'),
  report_sha256:crypto.createHash('sha256').update(raw).digest('hex'),
  audit_source_sha256:crypto.createHash('sha256').update(fs.readFileSync(__filename)).digest('hex'),
  actual_inline_javascript_executed:true,source_dom_ids:nodes.size,download_bytes_verified:true,
  native_browser_rendering_verified:false,limits:'DOM/control/content execution only; not native browser layout, typography or mobile rendering'};
 fs.writeFileSync(out,JSON.stringify(manifest,null,2)+'\n');console.log(JSON.stringify(manifest,null,2));
})().catch(error=>{console.error(error);process.exitCode=1;});
