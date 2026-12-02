#!/usr/bin/env python3
"""Build the R110 original-pixel annotation amendment companion.

Sixteen uploaded marks receive one page each. The script only displays saved
review decisions and saved replay results; it does not run detector matching,
inference, training, or image enhancement. All overlays are PDF vectors.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

PAGE_W, PAGE_H, MARGIN = 595., 1050., 34.
CONTENT_W = PAGE_W - 2*MARGIN
INK = colors.HexColor('#182b3b')
MUTED = colors.HexColor('#526579')
TEAL = colors.HexColor('#087b72')
BLUE = colors.HexColor('#0066b8')
OLD = colors.HexColor('#c07025')
PURPLE = colors.HexColor('#8d359b')
RED = colors.HexColor('#b62c41')
PALE = colors.HexColor('#eff3f5')
CASE_NUMBERS = (1, 2, 3, 8, 9, 11, 12, 16, 17, 20, 23, 24, 26, 28, 29, 33)
DEFAULT_FOCUS = ('R003', 'R007', 'R033', 'R048', 'R041', None, None, None,
                 'R054', 'R060', 'R014', 'R018', None, 'R043', None, 'R047')


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith('.gz') else data)


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')


def clean(value):
    value = str(value).replace('\u2013', '-').replace('\u2014', '-').replace('\u2011', '-')
    value = re.sub(r'\b(from|to|near|xmin|xmax|ymin|ymax|corner)(?=[\d\[])', r'\1 ', value)
    return re.sub(r',(?=[a-zA-Z])', ', ', value)


def fonts():
    base = Path('/usr/share/fonts/truetype/dejavu')
    pdfmetrics.registerFont(TTFont('Review', str(base/'DejaVuSans.ttf')))
    pdfmetrics.registerFont(TTFont('ReviewBold', str(base/'DejaVuSans-Bold.ttf')))
    pdfmetrics.registerFontFamily('Review', normal='Review', bold='ReviewBold')


def text(pdf, x, y, value, size=10., color=INK, bold=False):
    value = clean(value)
    need(x >= 0 and y >= 0 and x + pdfmetrics.stringWidth(value, 'ReviewBold' if bold else 'Review', size) <= PAGE_W+0.1,
         'Text exceeds page: '+value[:100])
    pdf.setFillColor(color)
    pdf.setFont('ReviewBold' if bold else 'Review', size)
    pdf.drawString(x, y, value)


def para(pdf, value, x, top, width, max_height, size=10., leading=14., color=INK):
    style = ParagraphStyle('review', fontName='Review', fontSize=size, leading=leading, textColor=color)
    paragraph = Paragraph(clean(value), style)
    _, height = paragraph.wrap(width, 2000)
    need(height <= max_height + .1 and top-height >= 36, f'Paragraph overflow {height:.1f}/{max_height}: '+value[:160])
    paragraph.drawOn(pdf, x, top-height)
    return top-height


def rule(pdf, y):
    pdf.setStrokeColor(PALE)
    pdf.setLineWidth(.8)
    pdf.line(MARGIN, y, PAGE_W-MARGIN, y)


def footer(pdf, page, draft=False):
    rule(pdf, 43)
    text(pdf, MARGIN, 26, 'R110 annotation review | reused development photographs'+(' | LAYOUT DRAFT' if draft else ''), 8., MUTED)
    text(pdf, PAGE_W-MARGIN-22, 26, str(page), 8., MUTED)
    pdf.showPage()


def header(pdf, title, subtitle=None, tag='R110 / ANNOTATION AMENDMENT REVIEW'):
    text(pdf, MARGIN, 1016, tag, 9., TEAL, True)
    para(pdf, escape(title), MARGIN, 991, CONTENT_W, 48, 19., 23.)
    if subtitle:
        text(pdf, MARGIN, 952, subtitle, 9.1, MUTED)
    rule(pdf, 939)


def box_text(box):
    return '['+', '.join(f'{v:.2f}' for v in box)+']'


def local_id(value):
    return value.rsplit('/', 1)[-1]


def full_id(image, value):
    return value if '/' in value else image+'/'+value


def intersects(box, crop):
    return box[2] >= crop[0] and box[0] <= crop[2] and box[3] >= crop[1] and box[1] <= crop[3]


def label(pdf, value, x, y, color, bounds, size=8., occupied=None):
    width = pdfmetrics.stringWidth(value, 'ReviewBold', size)+5
    height = size+4
    candidates=[]
    for horizontal in (0, width+5, -width-5):
        for vertical in (0, -height-3, height+3, -2*(height+3), 2*(height+3)):
            xx=min(max(x+horizontal,bounds[0]+1),bounds[2]-width-1)
            yy=min(max(y+vertical,bounds[1]+1),bounds[3]-height-1)
            candidates.append((xx,yy))
    def clear(xx,yy):
        return not any(xx < b[2]+1 and xx+width > b[0]-1 and yy < b[3]+1 and yy+height > b[1]-1
                       for b in (r['box_pt'] for r in (occupied or [])))
    chosen=next(((xx,yy) for xx,yy in candidates if clear(xx,yy)),None)
    need(chosen is not None,'No nonoverlapping annotation-label position: '+value)
    x,y=chosen
    pdf.setFillColor(colors.Color(1, 1, 1, alpha=.92))
    pdf.rect(x, y, width, height, fill=1, stroke=0)
    text(pdf, x+2.5, y+2, value, size, color, True)
    if occupied is not None:
        occupied.append({'text':value,'box_pt':[x,y,x+width,y+height]})


def view(pdf, image, crop, rect, before=(), after=(), focus=(), predictions=()):
    x, y, w, h = rect
    sw, sh = crop[2]-crop[0], crop[3]-crop[1]
    need(sw > 0 and sh > 0, 'Invalid display crop')
    scale = min(w/sw, h/sh)
    dw, dh = sw*scale, sh*scale
    dx, dy = x+(w-dw)/2, y+(h-dh)/2
    pixels = image.crop(tuple(crop))
    pdf.setFillColor(colors.HexColor('#f5f7f8'))
    pdf.roundRect(x, y, w, h, 3, fill=1, stroke=0)
    pdf.drawImage(ImageReader(pixels), dx, dy, dw, dh, mask='auto')
    bounds = (dx, dy, dx+dw, dy+dh)
    pdf.saveState()
    clip = pdf.beginPath(); clip.rect(dx, dy, dw, dh)
    pdf.clipPath(clip, stroke=0, fill=0)
    def xy(px, py):
        return dx+(px-crop[0])*scale, dy+(crop[3]-py)*scale
    def rectangle(target, color, linewidth, dash):
        a,b,c,d = target['bbox_xyxy']
        bx,by = xy(a,d)
        pdf.setStrokeColor(color); pdf.setLineWidth(linewidth); pdf.setDash(*dash)
        pdf.rect(bx, by, (c-a)*scale, (d-b)*scale, fill=0, stroke=1)
        pdf.setDash()
        return bx,by,(d-b)*scale
    old = {r['id']:r for r in before}
    new = {r['id']:r for r in after}
    occupied=[]
    prediction_labels=[]
    for target in after:
        if target['id'] not in focus and intersects(target['bbox_xyxy'],crop):
            rectangle(target, colors.HexColor('#a9b0b4'), .5, ())
    for identity in focus:
        target = old.get(identity)
        if target and intersects(target['bbox_xyxy'],crop) and (identity not in new or target['bbox_xyxy'] != new[identity]['bbox_xyxy']):
            rectangle(target, OLD, 1.2, (3,2))
    for j,pred in enumerate(predictions):
        if not intersects(pred['bbox_xyxy'],crop):
            continue
        bx,by,height = rectangle(pred, BLUE, 1.15, (5,2))
        prediction_labels.append(('A'+str(pred['anchor']),bx+2,by-13-(j%2)*11))
    for identity in focus:
        target = new.get(identity)
        if not target or not intersects(target['bbox_xyxy'],crop):
            continue
        bx,by,height = rectangle(target, TEAL, 1.65, ())
        shown_width=(target['bbox_xyxy'][2]-target['bbox_xyxy'][0])*scale
        lx=bx+shown_width/2-15 if shown_width>80 else bx+1
        label(pdf, local_id(identity), lx, by+height-12, TEAL, bounds, 8.5,occupied)
        for slot,(px,py,visible) in enumerate(target['keypoints'],1):
            if visible != 2 or not (crop[0] <= px <= crop[2] and crop[1] <= py <= crop[3]):
                continue
            qx,qy = xy(px,py)
            pdf.setFillColor(PURPLE);pdf.setStrokeColor(colors.white);pdf.setLineWidth(.65)
            pdf.circle(qx,qy,3.0,fill=1,stroke=1)
            label(pdf, 'k'+str(slot), qx+4,qy+5,PURPLE,bounds,7.1,occupied)
    for value,lx,ly in prediction_labels:
        label(pdf,value,lx,ly,BLUE,bounds,7.7,occupied)
    pdf.restoreState()
    return {'crop_xyxy':list(crop),'native_width':sw,'native_height':sh,'pdf_points_per_source_pixel':scale,
            'raw_rgb_sha256':hashlib.sha256(pixels.convert('RGB').tobytes()).hexdigest(),
            'display_rect_pt':list(rect),'fitted_rect_pt':[dx,dy,dw,dh],'annotation_labels':occupied}


def locator(pdf,image,crop,rect):
    x,y,w,h = rect
    scale = min(w/1280,h/720)
    dw,dh = 1280*scale,720*scale
    dx,dy = x+(w-dw)/2,y+(h-dh)/2
    pdf.drawImage(ImageReader(image),dx,dy,dw,dh,mask='auto')
    pdf.setStrokeColor(colors.white);pdf.setLineWidth(3.)
    a,b,c,d = crop
    pdf.rect(dx+a*scale,dy+(720-d)*scale,(c-a)*scale,(d-b)*scale,fill=0,stroke=1)
    pdf.setStrokeColor(RED);pdf.setLineWidth(1.1)
    pdf.rect(dx+a*scale,dy+(720-d)*scale,(c-a)*scale,(d-b)*scale,fill=0,stroke=1)
    return {'image_rect_pt':[dx,dy,dw,dh],'crop_xyxy':list(crop)}


def marked_excerpt(image, supplied=None):
    if supplied:
        return list(supplied)
    # Purple detection frames the supplied screenshot for illustration only.
    # These screenshot coordinates are never used to infer native label values.
    a=np.asarray(image.convert('RGB'),dtype=np.int16)
    r,g,b=a[:,:,0],a[:,:,1],a[:,:,2]
    mask=(r>45)&(r<180)&(g<150)&(b>100)&(b>1.15*r)&(b>1.3*g)
    mask[:int(image.height*.30)]=False
    mask[int(image.height*.70):]=False
    mask[mask.sum(axis=1)<3,:]=False
    mask[:,mask.sum(axis=0)<3]=False
    ys,xs=np.nonzero(mask)
    if not len(xs):
        return [0,0,image.width,image.height]
    x0,x1=int(xs.min()),int(xs.max())+1
    y0,y1=int(ys.min()),int(ys.max())+1
    padx,pady=max(90,(x1-x0)//3),max(80,(y1-y0)//3)
    return [max(0,x0-padx),max(0,y0-pady),min(image.width,x1+padx),min(image.height,y1+pady)]


def as_refs(gold,image):
    return [{**r,'id':f'{image}/R{i+1:03d}'} for i,r in enumerate(gold[image])]


def prediction_state(details,reference,image,pi):
    record=details['references'][reference]['reference']['one2one']
    score=record['per_image'][image]
    matched={m['prediction_index']:m['gold_index'] for m in score['matches']}
    if pi in matched:
        return 'matched '+f'R{matched[pi]+1:03d}'
    return 'duplicate' if pi in score['duplicate_prediction_indices'] else 'other extra'


def reviews_for(mapping,inventory,independent):
    given={r.get('mark_id',r.get('attachment_id')):r for r in mapping.get('reviews',[])}
    read_only={r['attachment_id']:r for r in independent.get('rows',[])}
    output=[]
    edits=mapping.get('amendments',[])+mapping.get('additions',[])
    for index,case_number in enumerate(CASE_NUMBERS,1):
        mark=f'U{index:02d}'
        case=inventory['cases'][case_number-1]
        review=given.get(mark,{})
        proposed=read_only.get(mark,{})
        need(review.get('case_number',case_number)==case_number,'Upload-to-atlas case mapping differs')
        image=review.get('image',case['image'])
        need(image==case['image'],'Upload image mapping differs')
        edits_here=[e for e in edits if mark in e.get('source_marks',[])]
        focus=review.get('focus_reference_ids')
        if focus is None:
            focus=[e['reference_id'] for e in edits_here]
            if not focus and DEFAULT_FOCUS[index-1]:focus=[DEFAULT_FOCUS[index-1]]
        focus=[full_id(image,r) for r in focus]
        crop=review.get('crop_xyxy',[740,0,990,60] if mark=='U01' else case['crop_xyxy'])
        decision=review.get('decision','Added' if any('target' in e for e in edits_here) else 'Amended' if edits_here else 'Retained pending review')
        explanation=review.get('explanation',' '.join(e.get('reason','') for e in edits_here) or proposed.get('action','No accepted annotation change for this mark.'))
        output.append({**review,'mark_id':mark,'case_number':case_number,'case_key':case['key'],
            'image':image,'focus_reference_ids':focus,'crop_xyxy':crop,'decision':decision,
            'title':review.get('title',f'{decision}: '+(', '.join(local_id(r) for r in focus) if focus else 'visible material review')),
            'explanation':explanation,'footnote':review.get('footnote',''),
            'source_case':case,'marked_crop_xyxy':review.get('marked_crop_xyxy')})
    need(len(output)==16 and len({r['mark_id'] for r in output})==16,'Every uploaded mark must appear once')
    return output


def count_string(m):
    d=m['detection'];return f"{d['fn']} / {d['duplicate_fp']} / {d['other_fp']}"


def table(pdf, rows, widths, x, top, row_h=33, font=9.2):
    height=len(rows)*row_h
    need(top-height>=55,'Table exceeds page')
    for row_index,row in enumerate(rows):
        y=top-(row_index+1)*row_h
        pdf.setFillColor(PALE if row_index==0 else colors.white)
        pdf.rect(x,y,sum(widths),row_h,fill=1,stroke=0)
        xx=x
        for item,width in zip(row,widths):
            para(pdf,escape(str(item)),xx+6,y+row_h-7,width-12,row_h-10,font,font+3,INK)
            xx+=width
        pdf.setStrokeColor(colors.HexColor('#d9e0e4'));pdf.setLineWidth(.4)
        pdf.line(x,y,x+sum(widths),y)
    return top-height


def cover(pdf,summary,mapping,draft):
    header(pdf,'Correct the reference, then reassess the detector',
           'Sixteen marked screenshots | original source pixels | 2 December 2026')
    para(pdf,'<b>R110 annotation amendment companion</b>',MARGIN,912,CONTENT_W,38,15,20,TEAL)
    if summary:
        counts=summary['new_reference_counts']
        lead=f"The reviewed reference now contains <b>{counts['fronts']} fronts</b> in 20 development photographs. "\
             f"{counts['changed_existing_fronts']} existing rows are amended and {counts['added_fronts']} fronts are added. "\
             'The model outputs are unchanged.'
    else:
        lead='Layout draft. Final accepted coordinates and before/after measurements will be supplied by the frozen R110 review.'
    para(pdf,lead,MARGIN,868,CONTENT_W,76,11,16)
    rows=[['Initialization / output head','R102: misses / duplicates / other','R110: misses / duplicates / other']]
    for role,label0 in (('reference','Supplied cassette'),('candidate','Generic pose')):
        for head,label1 in (('one2one','one-to-one'),('one2many','one-to-many')):
            if summary:
                old=summary['measurement']['references']['r102'][role][head]
                new=summary['measurement']['references']['r110'][role][head]
                rows.append([label0+' / '+label1,count_string(old),count_string(new)])
            else:rows.append([label0+' / '+label1,'Saved R102 result','Awaiting replay'])
    table(pdf,rows,[195,166,166],MARGIN,775,47,9.2)
    if summary:
        old_pairs=summary['measurement']['references']['r102']['reference']['one2one']['pairs']
        new_pairs=summary['measurement']['references']['r110']['reference']['one2one']['pairs']
        pair_line=f"Primary complete pairs within 5 / 10 px: {old_pairs['within5']} / {old_pairs['within10']} "\
                  f"to {new_pairs['within5']} / {new_pairs['within10']}, out of {new_pairs['eligible']}."
        para(pdf,pair_line,MARGIN,526,CONTENT_W,21,9.,12.)
    para(pdf,'<b>Training decision</b>',MARGIN,500,CONTENT_W,25,13,18,TEAL)
    para(pdf,'These marked photographs belong to the development set. Correcting their reference labels changes evaluation; '
         'it does not change the 142-image training cohort or teach the saved models anything new. Use the saved-output replay '
         'first. A fresh 200-epoch run needs a separate change to training supervision or a clearly defined method experiment.',
         MARGIN,470,CONTENT_W,112,11,16)
    para(pdf,'<b>What this PDF lets you inspect</b>',MARGIN,333,CONTENT_W,24,13,18,TEAL)
    para(pdf,'Each marked case includes an original-image locator, an excerpt of your purple mark, untouched native pixels, '
         'the old and reviewed visible-front boxes, known corners, and the relevant unchanged returned predictions. '
         'Unknown lower corners remain unknown. U07 and U08 show the same physical front in two crops.',
         MARGIN,302,CONTENT_W,104,10.8,15.5)
    para(pdf,'<b>Interpretation:</b> fewer apparent extras after adding a missed label represent a correction in measurement. '
         'They are not a new training gain. New labels can also expose additional misses; those outcomes remain in the report.',
         MARGIN,173,CONTENT_W,70,10.4,15)
    return {'kind':'overview','measurement_source':'saved R104 outputs replayed against R102 and R110','draft':draft}


def guide(pdf,mapping,summary,hashes):
    header(pdf,'How to read the annotated pages','A visible-front target, with explicit corner availability')
    sections=[
        ('1. The target is visible material','A box encloses the identifiable visible material of one cassette front, including its owned rim or lip. '
         'Rack, gripper, hand, neighbouring fronts and a receding upper plane are excluded from that front\'s extrema. '
         'A rectangle can contain intervening occluder pixels when separate visible pieces have established common ownership.'),
        ('2. Small does not automatically mean invalid','A tiny fragment can be a valid target when its identity and visible extent are supported. '
         'Size alone is not a reason to delete it. An uncertain piece remains an explicit review question. In the current training schema, '
         'deleting a real object label does not create an ignored region.'),
        ('3. Three kinds of mark','Teal solid boxes show R110 references. Orange dashed boxes show changed R102 extents. '
         'Blue dashed boxes show unchanged returned predictions; labels beginning A are native anchor IDs. '
         'Purple circles labelled k1/k2 are known reference corners. Unknown corners are not drawn. Thin grey boxes provide neighbouring reference context.'),
        ('4. Geometry and output identity are different','An R identifier names a reviewed front in one original photo. An A identifier names a model anchor. '
         'Two anchor boxes can refer to one front. A diagnostic candidate from the earlier atlas is not a returned detection unless it actually survived the fixed output pipeline.'),
        ('5. Coordinates and uncertainty','All printed box coordinates use original 1280 x 720 pixel coordinates as [left, top, right, bottom]. '
         'Unknown points retain 0 0 0 in the labels. Decimal digits document serialization, not exact physical boundaries. '
         'The declared -2/0/+2-pixel check changes one reviewed box coordinate at a time; its frequencies are not probabilities.'),
        ('6. Scope and provenance','These are repeatedly used development photographs. Prediction scores, selection, suppression and model parameters remain fixed. '
         'The complete saved replay preserves both favorable and adverse results, all four model/head combinations and the historical nonpositive-output policy.')]
    top=911
    for title,body in sections:
        text(pdf,MARGIN,top,title,11.5,TEAL,True)
        top=para(pdf,escape(body),MARGIN,top-13,CONTENT_W,112,10.2,14.3)-24
    para(pdf,'<b>Bound inputs:</b> mapping '+hashes['mapping'][:16]+'...; source inventory '+hashes['inventory'][:16]+
         '...; attachment manifest '+hashes['attachment_manifest'][:16]+'.... Full hashes and per-page crop coverage accompany this PDF.',
         MARGIN,105,CONTENT_W,51,8.8,12.1,MUTED)
    return {'kind':'notation_and_provenance','bound_sha256':hashes}


def mark_page(pdf,review,inventory,mapping,details,images,marks,attachments,draft,sensitivity_data=None):
    mark,image_name=review['mark_id'],review['image']
    image=images[image_name]
    if details:
        before=as_refs(details['gold']['r102'],image_name)
        after=as_refs(details['gold']['r110'],image_name)
    else:
        before=inventory['images'][image_name]['references']
        after=deepcopy(before)
    focus=review['focus_reference_ids'];crop=review['crop_xyxy']
    old={r['id']:r for r in before};new={r['id']:r for r in after}
    case=review['source_case']
    preds=[]
    if details:
        requested=set()
        for ref in ('r102','r110'):
            requested.update(c['anchor'] for c in details['references'][ref]['reference']['one2one']['cases']
                if c['reference_id'] in focus and c['anchor'] is not None)
        requested.update(p['anchor'] for p in [case['primary'],*case.get('related_primary',[])] if p and p.get('returned'))
        all_preds=details['predictions']['reference']['one2one'][image_name]
        all_anchors=details['final_anchor_ids']['reference']['one2one'][image_name]
        for pi,(pred,anchor) in enumerate(zip(all_preds,all_anchors)):
            if anchor in requested and intersects(pred['bbox_xyxy'],crop):
                preds.append({**pred,'anchor':anchor,'prediction_index':pi,
                    'before_category':prediction_state(details,'r102',image_name,pi),
                    'after_category':prediction_state(details,'r110',image_name,pi)})
    header(pdf,mark+' | '+review['title'],image_name+' | R109 case '+str(review['case_number']).zfill(2)+' | '+review['decision'])
    text(pdf,MARGIN,919,'Original image locator',9.1,MUTED,True)
    text(pdf,207,919,'Your purple mark - screenshot excerpt',9.1,MUTED,True)
    loc=locator(pdf,image,crop,(MARGIN,817,154,91))
    screenshot=marks[mark]
    excerpt=marked_excerpt(screenshot,review.get('marked_crop_xyxy'))
    excerpt_record=view(pdf,screenshot,excerpt,(207,817,354,91))
    text(pdf,MARGIN,791,'Original pixels',11.2,INK,True)
    text(pdf,265,791,'Crop '+str(crop)+' | no enhancement',8.3,MUTED)
    raw=view(pdf,image,crop,(MARGIN,573,CONTENT_W,202))
    text(pdf,MARGIN,549,'Reviewed references and unchanged returned outputs',10.5,INK,True)
    overlay=view(pdf,image,crop,(MARGIN,331,CONTENT_W,202),before,after,focus,preds)
    text(pdf,MARGIN,316,'Teal: R110  |  Orange dashed: changed R102  |  Blue dashed: returned output  |  Purple: known corner',7.7,MUTED)
    coords=[]
    for identity in focus:
        a,b=old.get(identity),new.get(identity)
        if b is None:continue
        visible=sum(p[2]==2 for p in b['keypoints'])
        if a is None:
            coords.append(f"<b>{local_id(identity)}</b> added: {box_text(b['bbox_xyxy'])}; {visible}/2 known lower corners.")
        elif a['bbox_xyxy']==b['bbox_xyxy']:
            coords.append(f"<b>{local_id(identity)}</b> unchanged: {box_text(b['bbox_xyxy'])}; {visible}/2 known lower corners.")
        else:
            coords.append(f"<b>{local_id(identity)}</b> R102 {box_text(a['bbox_xyxy'])} to R110 {box_text(b['bbox_xyxy'])}; {visible}/2 known corners.")
    if not coords:coords=['No accepted reference is assigned to the marked material; ownership remains a review question.']
    para(pdf,'<br/>'.join(coords),MARGIN,293,CONTENT_W,55,8.9,12.5)
    outcomes=[f"A{p['anchor']} ({p['confidence']:.4f}): {p['before_category']} to {p['after_category']}" for p in preds]
    if not outcomes:
        outcomes=['No relevant returned primary output is shown in this crop.']
    if not case['primary'].get('returned') and mark != 'U01':
        outcomes.append(f"Earlier atlas A{case['primary']['anchor']} was a diagnostic candidate, not a returned detection.")
    para(pdf,'<b>Saved outputs:</b> '+escape('; '.join(outcomes)),MARGIN,229,CONTENT_W,52,9.,12.5)
    sensitivity_losses=[]
    note=review['explanation']
    if sensitivity_data and mark in ('U13','U15'):
        for variant in sensitivity_data['records']:
            if variant['full_reference_id'] not in focus or variant['offset_px']==0 or not variant['valid']:
                continue
            current=next(c for c in variant['models']['reference']['one2one']['cases']
                         if c['reference_id']==variant['full_reference_id'])
            if not current['detected']:
                sensitivity_losses.append({'field':variant['field'],'offset_px':variant['offset_px']})
        if sensitivity_losses:
            names={'bbox.0':'left','bbox.1':'top','bbox.2':'right','bbox.3':'bottom'}
            values=', '.join(names[v['field']]+f" {v['offset_px']:+d} px" for v in sensitivity_losses)
            note+=' Single-coordinate sensitivity: the primary match is lost at '+values+'. These are hypothetical checks.'
    para(pdf,'<b>Review:</b> '+escape(note),MARGIN,165,CONTENT_W,91,9.6,13.)
    if review.get('footnote'):
        para(pdf,escape(review['footnote']),MARGIN,71,CONTENT_W,28,8.,10.5,MUTED)
    return {'kind':'user_mark','mark_id':mark,'source_image':image_name,'case_number':review['case_number'],
        'source_case_key':case['key'],'decision':review['decision'],'focus_reference_ids':focus,
        'source_image_sha256':inventory['images'][image_name]['image_sha256'],
        'attachment_sha256':attachments[mark]['sha256'],'crop_xyxy':crop,'locator':loc,
        'marked_excerpt':excerpt_record,'original_pixels':raw,'overlay':overlay,
        'references_before':[old[r] for r in focus if r in old],'references_after':[new[r] for r in focus if r in new],
        'shown_prediction_anchors':[p['anchor'] for p in preds],'shown_predictions':preds,
        'explanation':review['explanation'],'footnote':review.get('footnote',''),
        'displayed_sensitivity_losses':sensitivity_losses}


def unresolved_page(pdf,mapping,reviews):
    header(pdf,'What remains uncertain','Keep explicit questions separate from accepted coordinate corrections')
    unresolved=mapping.get('unresolved',[])
    top=910
    if not unresolved:
        para(pdf,'No unresolved item was supplied in the accepted mapping. This does not establish that all unmarked material in every photograph has been adjudicated.',MARGIN,top,CONTENT_W,78,11,16)
        top-=110
    for index,item in enumerate(unresolved,1):
        if isinstance(item,str):title='Review question '+str(index);body=item
        else:
            title=item.get('title') or item.get('mark_id') or ', '.join(item.get('source_marks',[])) or 'Review question '+str(index)
            body=item.get('question') or item.get('reason') or item.get('explanation') or json.dumps(item)
        text(pdf,MARGIN,top,clean(title),11.4,TEAL,True)
        top=para(pdf,escape(body),MARGIN,top-14,CONTENT_W,140,10.3,14.8)-27
    if top>300:
        para(pdf,'<b>The next decision should follow the evidence</b>',MARGIN,top,CONTENT_W,25,12,17,TEAL)
        top-=32
        para(pdf,'Resolve whether a marked surface is one cassette front, part of a neighbouring front, or another object. '
             'Then check whether the same error exists in training annotations. A development-reference correction alone does not justify repeating unchanged training. '
             'If a method experiment follows, keep the reference fixed and report misses, duplicate outputs, other extras and corner outcomes together.',
             MARGIN,top,CONTENT_W,125,10.8,15.5)
    return {'kind':'unresolved_questions','unresolved':unresolved}


def residual_misses(pdf,details,inventory,reviews,residual_stage=None):
    header(pdf,'Residual missed fronts','Supplied cassette initialization | one-to-one head | R110 reference')
    if not details:
        para(pdf,'Residual measurements await the frozen replay.',MARGIN,906,CONTENT_W,60,11,16)
        return {'kind':'residual_misses','pending':True}
    cases=[c for c in details['references']['r110']['reference']['one2one']['cases'] if not c['detected']]
    mark_map={r:[v['mark_id'] for v in reviews if r in v['focus_reference_ids']] for r in {f for v in reviews for f in v['focus_reference_ids']}}
    old_ids={c['reference_id'] for c in details['references']['r102']['reference']['one2one']['cases']}
    rows=[['Reference','Box width x height (px)','Known corners','Review / origin']]
    records=[]
    for c in cases:
        target=details['gold']['r110'][c['image']][c['reference_index']]
        b=target['bbox_xyxy'];known=sum(p[2]==2 for p in target['keypoints'])
        marks=', '.join(mark_map.get(c['reference_id'],[])) or 'Unmarked in this upload'
        origin='existing' if c['reference_id'] in old_ids else 'newly added'
        rows.append([c['reference_id'],f'{b[2]-b[0]:.2f} x {b[3]-b[1]:.2f}',str(known)+'/2',marks+'; '+origin])
        records.append({**c,'target':target,'mark_ids':mark_map.get(c['reference_id'],[]),'origin':origin})
    bottom=table(pdf,rows,[158,136,75,158],MARGIN,909,40,8.9)
    para(pdf,'These are missed under the corrected reference and the unchanged saved output pipeline. '
         'A newly added reference can create a newly measured miss without any prediction disappearing. '
         'Known-corner count is annotation availability, not a measured occlusion percentage.',
         MARGIN,bottom-29,CONTENT_W,90,10.2,14.5)
    if residual_stage:
        stage_rows=residual_stage['rows']
        need({r['reference_id'] for r in stage_rows}=={c['reference_id'] for c in cases},'Residual stage cohort differs')
        need(all(r['eligible_dense_count']>0 and r['eligible_above_score_gate_count']==0
                 and r['eligible_native_selected_count']==0 for r in stage_rows),'Residual stage statement differs')
        pool_absent=[r['reference_id'] for r in stage_rows if r['eligible_in_top300_including_below_gate_count']==0]
        text(pdf,MARGIN,bottom-135,'Where the unchanged output pipeline rejects them',11.1,TEAL,True)
        body=f"All {len(cases)} missed fronts have dense predicted boxes with reference IoU >= 0.50, but no eligible box exceeds the fixed score gate of 0.25. "\
             'No eligible native output reaches the later post-clipping suppression step. '
        if pool_absent:body+=', '.join(pool_absent)+' also has no eligible box in the native top-300 pool. '
        body+='This identifies a rejection stage; it does not establish why the scores are low or justify lowering the cutoff.'
        para(pdf,escape(body),MARGIN,bottom-151,CONTENT_W,112,10.3,14.7)
    return {'kind':'residual_misses','case_count':len(cases),'cases':records,
            'residual_stage_source_used':residual_stage is not None}


def residual_extras(pdf,details,reviews):
    header(pdf,'Residual unmatched outputs','Supplied cassette initialization | one-to-one head | R110 reference')
    if not details:
        para(pdf,'Residual measurements await the frozen replay.',MARGIN,906,CONTENT_W,60,11,16)
        return {'kind':'residual_extras','pending':True}
    extras=details['references']['r110']['reference']['one2one']['unmatched']
    mark_map={}
    for r in reviews:
        p=r['source_case']['primary']
        if p.get('returned'):mark_map.setdefault((r['image'],p['anchor']),[]).append(r['mark_id'])
    rows=[['Image / native anchor','Category','Score','Box width x height','Upload']]
    for c in extras:
        b=c['prediction']['bbox_xyxy']
        rows.append([c['image']+' / A'+str(c['anchor']),c['category'],f"{c['prediction']['confidence']:.4f}",
                     f'{b[2]-b[0]:.1f} x {b[3]-b[1]:.1f}',', '.join(mark_map.get((c['image'],c['anchor']),[])) or '-'])
    bottom=table(pdf,rows,[196,72,58,124,77],MARGIN,909,25,8.2)
    para(pdf,'"Duplicate" is the fixed evaluation category: an unmatched output overlaps a matched reference at IoU >= 0.50. '
         '"Other" does not certify physical background. Some outputs may cover uncertain, omitted or differently bounded material. '
         'These outputs are preserved for review; no new suppression threshold is selected from this table.',
         MARGIN,bottom-28,CONTENT_W,100,10.,14.)
    return {'kind':'residual_extras','case_count':len(extras),'cases':extras}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mapping',type=Path,required=True)
    p.add_argument('--summary',type=Path)
    p.add_argument('--details',type=Path)
    p.add_argument('--inventory',type=Path,required=True)
    p.add_argument('--images',type=Path,required=True)
    p.add_argument('--marks',type=Path,required=True)
    p.add_argument('--attachment-manifest',type=Path,required=True)
    p.add_argument('--independent-review',type=Path)
    p.add_argument('--sensitivity',type=Path)
    p.add_argument('--residual-stage',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--draft',action='store_true')
    args=p.parse_args()
    need(args.draft or (args.summary and args.details),'Final delivery requires saved replay results')
    fonts()
    mapping,inventory,attachments=read(args.mapping),read(args.inventory),read(args.attachment_manifest)
    summary,details=read(args.summary) if args.summary else None,read(args.details) if args.details else None
    independent=read(args.independent_review) if args.independent_review else {}
    sensitivity_data=read(args.sensitivity) if args.sensitivity else None
    residual_stage=read(args.residual_stage) if args.residual_stage else None
    if not args.draft:
        need(summary['mapping_sha256']==sha(args.mapping),'PDF mapping differs from scored mapping')
        need(summary['artifact_sha256']['replay-details.json.gz']==sha(args.details),'Replay detail hash differs')
        if args.sensitivity:
            need(summary['artifact_sha256']['sensitivity.json.gz']==sha(args.sensitivity),'Sensitivity hash differs')
        need(all(summary['work'][k]==0 for k in ('model_loads','model_forwards','backwards','optimizer_updates','training_label_changes','prediction_changes')),
             'Unexpected new model or prediction work')
    reviews=reviews_for(mapping,inventory,independent)
    attachment_map={r['id']:r for r in attachments['members']}
    need(set(attachment_map)=={f'U{i:02d}' for i in range(1,17)},'Attachment set differs')
    images={}
    for image_name in sorted({r['image'] for r in reviews}):
        path=args.images/(image_name+'.png')
        need(sha(path)==inventory['images'][image_name]['image_sha256'],'Original source hash differs: '+image_name)
        image=Image.open(path).convert('RGB');need(image.size==(1280,720),'Native source shape differs')
        images[image_name]=image
    marks={}
    for identity,record in attachment_map.items():
        path=args.marks/record['file']
        need(sha(path)==record['sha256'],'Uploaded screenshot bytes differ: '+identity)
        marks[identity]=Image.open(path).convert('RGB')
    hashes={name:sha(getattr(args,name)) for name in ('mapping','inventory','attachment_manifest')}
    if args.summary:hashes['summary']=sha(args.summary)
    if args.details:hashes['details']=sha(args.details)
    if args.independent_review:hashes['independent_review']=sha(args.independent_review)
    if args.sensitivity:hashes['sensitivity']=sha(args.sensitivity)
    if args.residual_stage:hashes['residual_stage']=sha(args.residual_stage)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pdf=canvas.Canvas(str(args.output),pagesize=(PAGE_W,PAGE_H),pageCompression=1)
    pdf.setTitle('Cassette annotation amendments - R110')
    pdf.setAuthor('Siuuuers/dl research review')
    pages=[]
    def finish(record):
        number=len(pages)+1;record['page']=number;pages.append(record);footer(pdf,number,args.draft)
    finish(cover(pdf,summary,mapping,args.draft))
    finish(guide(pdf,mapping,summary,hashes))
    for review in reviews:
        finish(mark_page(pdf,review,inventory,mapping,details,images,marks,attachment_map,args.draft,sensitivity_data))
    finish(unresolved_page(pdf,mapping,reviews))
    finish(residual_misses(pdf,details,inventory,reviews,residual_stage))
    finish(residual_extras(pdf,details,reviews))
    pdf.save()
    need(len(pages)==21,'Expected 21-page companion')
    coverage={'schema':'r110-annotation-pdf-coverage-v1','pdf_sha256':sha(args.output),
        'pdf_bytes':args.output.stat().st_size,'page_count':len(pages),'page_size_pt':[PAGE_W,PAGE_H],
        'builder_sha256':sha(__file__),'input_sha256':hashes,'draft':args.draft,'pages':pages,
        'checks':{'all_16_uploads_once':True,'original_image_hashes_verified':len(images),
            'uploaded_screenshot_hashes_verified':len(marks),'text_overflow_assertions_passed':True,
            'model_calls':0,'matching_replays':0,'image_enhancements':0,
            'visual_review_status':'pending rendered-page inspection'}}
    coverage_path=args.output.with_suffix('.coverage.json');save(coverage_path,coverage)
    print(json.dumps({'pdf':str(args.output),'coverage':str(coverage_path),'pages':len(pages),'sha256':coverage['pdf_sha256'],'draft':args.draft}))


if __name__=='__main__':
    main()
