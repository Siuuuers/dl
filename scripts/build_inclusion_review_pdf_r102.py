#!/usr/bin/env python3
"""Build the R102 boundary and inclusion review from frozen evidence.

No model forward pass, training, annotation mutation or automatic deletion.
Original photographs are embedded with exact vector geometry. The final PDF
requires separate page-render visual validation before delivery.
"""
from __future__ import annotations
import argparse
import copy
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from xml.sax.saxutils import escape
from zipfile import ZipFile
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'docs/thesis/evidence/annotation-inclusion-r102'
R101 = ROOT / 'docs/thesis/evidence/annotation-review-r101/review-input.json.gz'
PW, PH = A4
M = 36.; CW = PW - 2*M
FONT, BOLD = 'InclusionSans', 'InclusionSansBold'
INK = colors.HexColor('#171717'); GREY = colors.HexColor('#666666'); LIGHT = colors.HexColor('#C8C8C8')
ORANGE = colors.HexColor('#D96800'); PURPLE = colors.HexColor('#8F37AC'); BLUE = colors.HexColor('#007FAD'); RED = colors.HexColor('#B92B28')
PRIMARY = ['main_qfl','fresh_reference','fresh_candidate']
ALL_MODELS = ['supplied','adapted','adapted_average','main_qfl','fresh_reference','fresh_candidate','fresh_reference_many','fresh_candidate_many']
LABELS = {'supplied':'Supplied detector','adapted':'Adapted detector','adapted_average':'Adapted + corner average','main_qfl':'Main QFL','fresh_reference':'Fresh reference, one-to-one','fresh_candidate':'Fresh candidate, one-to-one','fresh_reference_many':'Fresh reference, one-to-many','fresh_candidate_many':'Fresh candidate, one-to-many'}
SHORT = {'main_qfl':'Main QFL','fresh_reference':'Fresh reference','fresh_candidate':'Fresh candidate'}

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
    p=Path(path);b=p.read_bytes();return json.loads(gzip.decompress(b) if p.suffix=='.gz' else b)
def iou(a,b):
    z=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    u=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-z
    return z/u if u>0 else 0.
def boxtext(b):return '['+', '.join(f'{0 if abs(v)<1e-4 else v:.1f}' for v in b)+']'
def scoretext(x):return f'{x:.6f}' if abs(x-.25)<.0005 else f'{x:.3f}' if x>=.001 else f'{x:.2g}'
def state(r):return 'Matched '+str(r['prediction_id']) if r['detected'] else 'Missed'
def triplet(c):return f"{c['missed']} / {c['duplicates']} / {c['other_extras']}"

def supplied_prediction():
    from compare_main_recipes_r97 import BASE_ARCHIVE, BASE_SHA, source_bytes
    from run_original_comparison_r59 import assemble
    b=source_bytes(BASE_ARCHIVE);assert hashlib.sha256(b).hexdigest()==BASE_SHA
    with ZipFile(io.BytesIO(b)) as z: n=json.loads(gzip.decompress(z.read('native-predictions.json.gz')))
    arms,_,_=assemble(n)
    return copy.deepcopy(arms['original']['new_000056'][20]), {'path':BASE_ARCHIVE,'sha256':BASE_SHA}

class Document:
    def __init__(self,args,inputs):
        self.args=args;self.inputs=inputs;self.r101=inputs['r101'];self.summary=inputs['summary'];self.pages=[];self.panels=[]
        self.c=canvas.Canvas(str(args.output),pagesize=A4,pageCompression=1,invariant=1)
        self.c.setTitle('Embedding cassette boundary and inclusion review - R102')
        self.c.setAuthor('Embedding cassette project')
        self.c.setSubject('Three visible-boundary corrections, physical inclusion review and frozen-output counterfactuals')
        self.styles={k:ParagraphStyle(k,fontName=FONT,fontSize=s,leading=l,textColor=INK) for k,s,l in [('body',10,14),('small',9.2,12.6),('note',8.2,11),('tiny',7.8,10.2)]}
    def text(self,x,y,s,size=10,bold=False,color=INK):
        self.c.setFillColor(color);self.c.setFont(BOLD if bold else FONT,size);self.c.drawString(x,y,str(s))
    def para(self,s,x,top,w,style='body'):
        p=Paragraph(s,self.styles[style]);_,h=p.wrap(w,PH);assert top-h>=36,(s,top,h);p.drawOn(self.c,x,top-h);return top-h
    def start(self,title,subtitle='',case=None):
        n=len(self.pages)+1;key='page_'+str(n);self.c.bookmarkPage(key);self.c.addOutlineEntry(title,key,level=0,closed=False)
        self.text(M,PH-36,title,16,True)
        if subtitle:self.text(M,PH-55,subtitle,9.2,color=GREY)
        self.pages.append({'page':n,'title':title,'case':case})
    def end(self):
        self.c.setStrokeColor(LIGHT);self.c.setLineWidth(.5);self.c.line(M,29,PW-M,29)
        self.text(M,16,'Original pixels | Versioned references | No new inference or training',7.8,color=GREY)
        self.c.setFont(FONT,8);self.c.drawRightString(PW-M,16,f'{len(self.pages)} / 10');self.c.showPage()
    def table(self,headers,rows,top,widths,rowheight=23,size=9,headerheight=31):
        x=M;self.c.setFillColor(colors.HexColor('#EEEEEE'));self.c.rect(M,top-headerheight,sum(widths),headerheight,fill=1,stroke=0)
        for label,w in zip(headers,widths):
            self.para('<b>'+escape(str(label))+'</b>',x+6,top-5,w-12,'tiny' if size<8.5 else 'small');x+=w
        y=top-headerheight
        for j,row in enumerate(rows):
            self.c.setStrokeColor(LIGHT);self.c.setLineWidth(.4);self.c.line(M,y,sum(widths)+M,y)
            x=M
            for label,w in zip(row,widths):self.text(x+6,y-rowheight+7,label,size);x+=w
            y-=rowheight
        self.c.line(M,y,sum(widths)+M,y);return y
    def image(self,image_id,crop,rect,refs=(),prediction=None,predcolor=BLUE,focus=None,caption=True,reference_keypoints=True):
        x,y,w,h=rect;scale=min(w/(crop[2]-crop[0]),h/(crop[3]-crop[1]));iw=(crop[2]-crop[0])*scale;ih=(crop[3]-crop[1])*scale;ox=x+(w-iw)/2;oy=y+(h-ih)/2
        self.c.saveState();path=self.c.beginPath();path.rect(ox,oy,iw,ih);self.c.clipPath(path,stroke=0,fill=0)
        self.c.drawImage(str(self.args.image_root/f'{image_id}.png'),ox-crop[0]*scale,oy-(720-crop[3])*scale,width=1280*scale,height=720*scale)
        def pt(a,b):return ox+(a-crop[0])*scale,oy+(crop[3]-b)*scale
        tag=None
        for r in refs:
            b=r['bbox_xyxy'];xx,yy=pt(b[0],b[3]);isfocus=r.get('id')==focus or len(refs)==1
            self.c.setStrokeColor(ORANGE if isfocus else colors.HexColor('#A5A5A5'));self.c.setLineWidth(1.4 if isfocus else .7);self.c.setDash()
            self.c.rect(xx,yy,(b[2]-b[0])*scale,(b[3]-b[1])*scale,stroke=1,fill=0)
            for k in r['keypoints'] if reference_keypoints else ():
                if k[2]==2:
                    px,py=pt(k[0],k[1]);self.c.setFillColor(PURPLE);self.c.setStrokeColor(colors.white);self.c.setLineWidth(.5);self.c.circle(px,py,2.8,fill=1,stroke=1)
            if isfocus and r.get('id'):
                lx=max(ox+2,min(ox+iw-31,pt(b[0],b[1])[0]+2));above=pt(b[0],b[1])[1]+4;below=pt(b[0],b[3])[1]-12;ly=above if above+9<=oy+ih else max(oy+4,below);tag=(lx,ly,r['id'])
        if prediction:
            b=prediction['bbox_xyxy'];xx,yy=pt(b[0],b[3]);self.c.setStrokeColor(predcolor);self.c.setLineWidth(1.4);self.c.setDash(4,2.5)
            if b[3]==b[1] or b[2]==b[0]:self.c.line(*pt(b[0],b[1]),*pt(b[2],b[3]))
            else:self.c.rect(xx,yy,(b[2]-b[0])*scale,(b[3]-b[1])*scale,stroke=1,fill=0)
            self.c.setDash()
        if tag:
            lx,ly,label=tag;self.c.setFillColor(colors.white);self.c.rect(lx-1,ly-2,32,11,fill=1,stroke=0);self.text(lx,ly,label,7.5,True,ORANGE)
        self.c.restoreState();self.c.setStrokeColor(GREY);self.c.setLineWidth(.4);self.c.rect(ox,oy,iw,ih,stroke=1,fill=0)
        if caption:self.text(x,y-12,f'x {crop[0]} to {crop[2]} | y {crop[1]} to {crop[3]}',8.1,color=GREY)
        self.panels.append({'page':len(self.pages),'image':image_id,'crop_xyxy':crop,'rect_pdf_points':[ox,oy,iw,ih],'reference_ids':[r.get('id') for r in refs],'reference_boxes':[r['bbox_xyxy'] for r in refs],'reference_keypoints_displayed':reference_keypoints,'prediction':prediction,'unmarked_original_pixels':not refs and not prediction})
    def raw_candidate(self,image,rid,model='main_qfl'):
        arm=self.r101['images'][image]['models'][model];case=arm['reference_cases'][rid]
        if case['detected']:
            p=next(p for p in arm['predictions'] if p['id']==case['matched_prediction_id']);return p,True
        return case['display_candidate'],False
    def overview(self):
        self.start('Boundary corrections and inclusion','R102 | Embedding cassettes | 1 December 2026')
        y=self.para('<b>Three supported x-boundary corrections; no reference deletions.</b> The same 20 development photographs retain 658 fronts, 1,224 known individual corners and 583 complete pairs. All model outputs are frozen.',M,PH-82,CW)
        self.text(M,y-25,'Recognition counts: R101 to R102',11,True)
        rows=[]
        for model in ALL_MODELS:
            a=self.summary['counts']['r101'][model];b=self.summary['counts']['r102'][model]
            rows.append([LABELS[model]]+[f'{a[k]} to {b[k]}' for k in ['missed','duplicates','other_extras']])
        y=self.table(['Saved model / head','Missed fronts','Duplicate extras','Other extras'],rows,y-38,[202,101,109,CW-412],rowheight=22,size=8.7)
        y=self.para('<b>The adverse comparison is retained:</b> the supplied detector loses its previous match to new_000056/R015 when the visible box is narrowed; its unchanged P021 output becomes an other extra. The other seven output sets have unchanged counts.',M,y-17,CW,'small')
        self.text(M,y-26,'Inclusion decisions from the original images',11,True)
        rows=[['08 / R001','Keep identifiable top strip','5'],['10 / R034','Unresolved; retain existing row','6'],['53 / R022','Keep identifiable top wedge','7'],['55 / R023','Keep identifiable top strip','8']]
        y=self.table(['Image / reference','Review recommendation','Page'],rows,y-38,[126,334,CW-460],rowheight=22,size=9)
        y=self.para('<b>Read the evidence:</b> pages 2-4 show each boundary amendment with original pixels and the user mark; pages 5-8 show the four distinct inclusion candidates; page 9 resolves identifier confusion; page 10 reports all 16 exclusion scenarios.',M,y-18,CW,'small')
        y=self.para('Main QFL is the historical main detection candidate. The supplied detector is the unchanged benchmark. Fresh reference and fresh candidate are checkpoints from a later controlled experiment. One-to-many heads are additional saved comparisons. Re-scoring changes measurement; no model has learned from these edits.',M,y-13,CW,'small')
        self.para('<b>Overlay key:</b> solid orange = reference box; purple = available reference corner; dashed blue = stored model box. Model corner predictions are omitted for clarity. The screenshot transfer has a declared +/-2 px sensitivity; it is not a confidence interval.',M,y-13,CW,'small')
        self.end()
    def user_thumbnail(self,case,rect):
        p=EVIDENCE/f"user-marked-{case['image']}-{case['reference_id'].split('/')[1]}.jpg";assert digest(p)==case['attachment_sha256']
        r=case['registration_and_stroke_evidence'];f=r['source_120dpi_frame_xyxy'];a=r['registration'];bb=[math.floor(a['x_scale']*f[0]+a['x_offset']),math.floor(a['y_scale']*f[1]+a['y_offset']),math.ceil(a['x_scale']*f[2]+a['x_offset']),math.ceil(a['y_scale']*f[3]+a['y_offset'])]
        im=Image.open(p);bb=[max(0,bb[0]),max(0,bb[1]),min(im.width,bb[2]),min(im.height,bb[3])];detail=im.crop(bb);x,y,w,h=rect;s=min(w/detail.width,h/detail.height);iw,ih=detail.width*s,detail.height*s
        self.c.drawImage(ImageReader(detail),x+(w-iw)/2,y+(h-ih)/2,width=iw,height=ih)
        return {'source_path':str(p.relative_to(ROOT)),'sha256':digest(p),'crop_xyxy_attachment':bb,'pixel_processing':'crop only, no enhancement or generative modification'}
    def amendment(self,case,number,supplied):
        image=case['image'];rid=case['reference_id'].split('/')[1];old=case['old'];new=case['proposed'];crop=case['registration_and_stroke_evidence']['crop_xyxy']
        is_supplied=image=='new_000056';pred,returned=(supplied,True) if is_supplied else self.raw_candidate(image,rid)
        self.start(f'Boundary {number}: {image} / {rid}','One marked x edge changes; all y edges and corner labels are retained.',case['reference_id'])
        self.text(M,PH-91,'1  Original pixels, without overlays',10.5,True);self.text(M+323,PH-91,'User-marked screenshot crop',9.2,True)
        self.image(image,crop,(M,PH-285,305,178),caption=True)
        thumb=self.user_thumbnail(case,(M+323,PH-285,CW-323,178));self.pages[-1]['user_thumbnail']=thumb
        self.text(M,PH-326,'2  R101 reference',10.5,True);self.text(M+270,PH-326,'3  R102 corrected boundary',10.5,True)
        self.image(image,crop,(M,PH-499,253,158),[old],pred,focus=rid)
        self.image(image,crop,(M+270,PH-499,CW-270,158),[new],pred,focus=rid)
        self.text(M,PH-531,boxtext(old['bbox_xyxy']),9.1);self.text(M+270,PH-531,boxtext(new['bbox_xyxy']),9.1)
        if is_supplied:
            label='Supplied detector final output P021';intro=f'<b>{label}</b>, score {scoretext(pred["confidence"])}. Its fixed box has IoU {iou(pred["bbox_xyxy"],old["bbox_xyxy"]):.3f} before and {iou(pred["bbox_xyxy"],new["bbox_xyxy"]):.3f} after. The fixed matching threshold is IoU >= 0.50, so the old match becomes a miss plus an other extra.'
        else:
            label=f'Main QFL historical raw candidate A{pred["anchor"]}';intro=f'<b>{label}</b>, score {scoretext(pred["confidence"])}: not a returned final detection. The same box is shown in both panels; IoU changes from {iou(pred["bbox_xyxy"],old["bbox_xyxy"]):.3f} to {iou(pred["bbox_xyxy"],new["bbox_xyxy"]):.3f}. This displayed historical candidate does not establish the new best dense candidate.'
        y=self.para(intro,M,PH-553,CW,'small')
        y=self.para(escape(case['physical_interpretation']),M,y-13,CW,'small')
        field=next(iter(case['fields']));nom=next(iter(case['fields'].values()));oldvalue=old['bbox_xyxy'][int(field.split('.')[1])]
        self.text(M,y-24,f'Marked field: {field}   {oldvalue:g} to {nom:g} px   |   Sensitivity: {nom-2:g}, {nom:g}, {nom+2:g} px',9.2,True)
        rows=[]
        for model in PRIMARY:
            o=self.summary['focus_cases'][case['reference_id']]['outcomes'][model]
            rows.append([SHORT[model],state(o['r101']),state(o['r102'])])
        y=self.table(['Model','R101 outcome','R102 outcome'],rows,y-39,[183,170,CW-353],rowheight=20,size=8.8,headerheight=27)
        self.pages[-1]['display_prediction_source']=label;self.pages[-1]['prediction_unchanged']=True
        self.end()
    def inclusion(self,case):
        image=case['image_id'];rid=case['reference_id'];key=case['requested_id'];crop=case['crop_record']['crop_xyxy'];raw=next(r for r in self.r101['images'][image]['references'] if r['id']==rid);pred,returned=self.raw_candidate(image,rid)
        keep=case['recommendation']=='keep';decision='KEEP: identifiable visible front' if keep else 'UNRESOLVED: retain existing reference pending adjudication'
        self.start(f'Inclusion: {image} / {rid}',decision,key)
        self.text(M,PH-91,'1  Inspect the original pixels first',10.5,True)
        self.image(image,crop,(M,PH-286,CW,180))
        self.text(M,PH-325,'2  Existing reference only',10.5,True)
        self.text(M+270,PH-325,'3  Main QFL stored box',10.5,True)
        self.image(image,crop,(M,PH-491,253,150),[raw],focus=rid)
        self.image(image,crop,(M+270,PH-491,CW-270,150),[raw],pred,focus=rid)
        kind=f"Returned {pred['id']}" if returned else f"Historical raw A{pred['anchor']}; not returned"
        self.text(M,PH-521,f"Reference: {case['box_width_px']:.1f} x {case['box_height_px']:.1f} px; {case['known_corner_count']} known corner(s).",9)
        self.text(M+270,PH-521,f"Score {scoretext(pred['confidence'])}; IoU {iou(pred['bbox_xyxy'],raw['bbox_xyxy']):.3f}",9)
        self.text(M+270,PH-535,kind,8.1,color=GREY)
        rows=[]
        for model in PRIMARY:
            o=self.summary['focus_cases'][key]['outcomes'][model]['r102'];p,ret=self.raw_candidate(image,rid,model)
            rows.append([SHORT[model],state(o),scoretext(p['confidence']),f"{iou(p['bbox_xyxy'],raw['bbox_xyxy']):.3f}"])
        y=self.table(['Frozen output set','R102 outcome','Shown score','Shown IoU'],rows,PH-551,[183,135,100,CW-418],rowheight=21,size=8.7,headerheight=28)
        y=self.para('<b>Original-image assessment.</b> '+escape(case['physical_observation']),M,y-17,CW,'small')
        self.para('<b>Coordinate caution.</b> '+escape(case['coordinate_caution']),M,y-12,CW,'small')
        self.pages[-1]['recommendation']=case['recommendation'];self.pages[-1]['physical_review_is_blind']=False
        self.end()
    def identifiers(self):
        q=self.inputs['inclusion']['identifier_questions'];p036=q[0]['candidate_mapping'];degenerate=q[1];self.start('Resolve identifiers before deleting a row','R = reference row | P = model-specific final prediction | A = network anchor')
        self.para('<b>new_000010/R036 does not exist in the current 34-row reference.</b> If the intended ID was P036, the main and fresh-reference outputs both match R032. That possible interpretation needs user confirmation; it is not a silent replacement of the requested ID.',M,PH-83,CW,'small')
        self.text(M,PH-150,'Original gripper-gap crop',10,True);self.text(M+270,PH-150,'Fresh-reference P036 and R032',10,True)
        crop=q[0]['crop_record']['crop_xyxy'];ref=p036['reference'];pred=p036['prediction_example']
        self.image('new_000010',crop,(M,PH-330,253,165))
        self.image('new_000010',crop,(M+270,PH-330,CW-270,165),[ref],pred,focus='R032')
        self.para(f'P036 / A10648: score {scoretext(pred["confidence"])}, IoU {iou(pred["bbox_xyxy"],ref["bbox_xyxy"]):.3f}. The visible patch remains included. Both actual lower corners are unavailable.',M,PH-355,CW,'small')
        self.text(M,PH-412,'A14606 is an output in the R034 neighbourhood',11,True)
        self.para('In the fresh-reference checkpoint, A14606 is final prediction P035. Its clipped box has y1 = y2 = 720: zero height, zero area and IoU 0. It does not establish a second cassette or a second reference row to delete.',M,PH-431,CW,'small')
        crop=[240,570,560,720];self.text(M,PH-494,'Original bottom-edge crop',10,True);self.text(M+270,PH-494,'R029 / R034 and zero-height P035',10,True)
        refs=[degenerate['reference_R029'],degenerate['reference_R034']]
        self.image('new_000010',crop,(M,PH-660,253,151))
        self.image('new_000010',crop,(M+270,PH-660,CW-270,151),refs,degenerate['prediction'],predcolor=RED,focus='R034',reference_keypoints=False)
        self.text(M+270,PH-684,'Neighbour R029 in grey; no R034 corner is available.',8.0,color=GREY)
        self.para('<b>Keep the questions separate.</b> The R034 inclusion decision is unresolved and its existing row is retained. A validity filter for zero-area model outputs is a separate saved-output probe; it changes no annotation and recovers no front.',M,PH-707,CW,'small')
        self.end()
    def experiments(self):
        data=self.inputs['exclusions'];self.start('What the exclusion experiment measures','All 16 subsets are diagnostic counterfactuals; none is exported as a deletion.')
        self.para('A = 08/R001; B = 10/R034; C = 53/R022; D = 55/R023.<br/><b>M / D / O</b> means missed fronts / duplicate extras / other extras. Every row uses the same frozen model predictions. Complete-pair denominator: 583 throughout.',M,PH-82,CW,'small')
        mapping={f'new_000008/R001':'A',f'new_000010/R034':'B',f'new_000053/R022':'C',f'new_000055/R023':'D'}
        rows=[]
        for s in data['scenarios']:
            subset=','.join(mapping[k] for k in s['excluded_reference_ids']) or 'None'
            rows.append([subset,str(s['fronts']),str(s['known_corners'])]+[triplet(s['counts'][m]) for m in PRIMARY])
        y=self.table(['Excluded','Fronts','Known corners','Main QFL M/D/O','Fresh ref M/D/O','Fresh cand M/D/O'],rows,PH-143,[70,49,76,108,110,CW-413],rowheight=18,size=8.4,headerheight=34)
        y=self.para('<b>Why 20 misses can become 17 without a better detector.</b> Removing A, C and D removes three missed targets from the main-model denominator. Removing B removes a matched target and turns its former matched prediction into an other extra. With all four omitted, the main count is 17 / 1 / 27 on 654 fronts.',M,y-16,CW,'small')
        y=self.para('All outcomes on the same 654 common retained references are identical across all 16 subsets. No retained front is newly detected. This separates a changed scored population from improved recognition.',M,y-12,CW,'small')
        y=self.para('<b>Boundary-transfer check.</b> The three new x coordinates were tested at -2, 0 and +2 px. All 72 model/image replays preserve the nominal counts and assignment identities. This covers the stated discrete transfer check, not every possible continuous boundary.',M,y-12,CW,'small')
        fresh=self.inputs['area']['models']['fresh_reference'];c=fresh['counts'];before=self.summary['counts']['r102']['fresh_reference']
        self.para(f'<b>Separate output-validity probe.</b> Dropping the fresh-reference zero-height P035 changes other extras from {before["other_extras"]} to {c["other_extras"]}; misses stay {c["missed"]}. No reference is deleted and no front is recovered. The filter is not promoted to the default pipeline.',M,y-12,CW,'small')
        self.end()
    def save(self):assert len(self.pages)==10;self.c.save()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--image-root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--manifest',type=Path,default=EVIDENCE/'pdf-manifest.json');args=parser.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
    fontroot=Path('/usr/share/fonts/truetype/dejavu');pdfmetrics.registerFont(TTFont(FONT,str(fontroot/'DejaVuSans.ttf')));pdfmetrics.registerFont(TTFont(BOLD,str(fontroot/'DejaVuSans-Bold.ttf')))
    paths={'mapping':EVIDENCE/'mark-mapping.json','inclusion':EVIDENCE/'inclusion-review.json','summary':EVIDENCE/'summary.json','exclusions':EVIDENCE/'exclusion-scenarios.json','sensitivity':EVIDENCE/'sensitivity.json','area':EVIDENCE/'positive-area-probe.json','r101':R101};inputs={k:read(v) for k,v in paths.items()}
    assert len(inputs['mapping']['cases'])==3;assert len(inputs['inclusion']['current_cases'])==4;assert inputs['summary']['exported_reference_deletions']==0;assert inputs['exclusions']['scenario_count']==16;assert inputs['exclusions']['all_common_retained_outcomes_identical'];assert inputs['sensitivity']['model_image_replays']==72;assert inputs['sensitivity']['all_assignment_identities_stable'] and inputs['sensitivity']['all_count_vectors_stable']
    image_ids={c['image'] for c in inputs['mapping']['cases']}|{c['image_id'] for c in inputs['inclusion']['current_cases']};hashes={}
    for im in sorted(image_ids):
        p=args.image_root/f'{im}.png';expected=inputs['r101']['image_sha256'][im];assert digest(p)==expected,im;assert Image.open(p).size==(1280,720);hashes[im]=expected
    supplied,archive=supplied_prediction();assert abs(iou(supplied['bbox_xyxy'],inputs['summary']['focus_cases']['new_000056/R015']['before']['bbox_xyxy'])-.5141320011857562)<1e-12
    doc=Document(args,inputs);doc.overview()
    for i,c in enumerate(inputs['mapping']['cases'],1):doc.amendment(c,i,supplied)
    for c in inputs['inclusion']['current_cases']:doc.inclusion(c)
    doc.identifiers();doc.experiments();doc.save()
    record={'schema':'cassette-boundary-inclusion-pdf-r102-v1','pdf':{'name':args.output.name,'bytes':args.output.stat().st_size,'sha256':digest(args.output),'pages':10},'builder_sha256':digest(__file__),'inputs':{k:{'path':str(p.relative_to(ROOT)),'sha256':digest(p)} for k,p in paths.items()},'supplied_prediction_source':archive,'image_sha256':hashes,'pages':doc.pages,'panels':doc.panels,'coverage':{'boundary_amendments':[c['reference_id'] for c in inputs['mapping']['cases']],'inclusion_candidates':[c['requested_id'] for c in inputs['inclusion']['current_cases']],'exclusion_scenarios':16,'identifier_questions':['new_000010/R036','new_000010/P036','new_000010/A14606'],'original_unmarked_crop_precedes_overlay_for_each_case':True,'supplied_regression_explicit':True},'reference_deletions':0,'model_forwards':0,'training_updates':0,'label_mutations_by_builder':0,'limits':['Directed physical review is not a blinded annotation experiment.','Historical raw candidates are explicitly distinguished from returned final outputs.','Counterfactual exclusions are diagnostic and not promoted.','Visual inspection of all final page renders is recorded separately.']}
    args.manifest.parent.mkdir(parents=True,exist_ok=True);args.manifest.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps({'pdf':str(args.output),'pages':10,'bytes':args.output.stat().st_size,'sha256':digest(args.output)},indent=2))

if __name__=='__main__':main()
