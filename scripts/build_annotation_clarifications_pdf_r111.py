#!/usr/bin/env python3
"""Build the thirteen-page R111 blue/green annotation clarification companion.

This displays frozen labels and saved replay results. It performs no inference,
training, matching, coordinate selection, or image enhancement. Original pixels
are embedded losslessly and all reference/prediction overlays are PDF vectors.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.pdfgen import canvas

import build_annotation_amendment_pdf_r110 as drawing


PAGE_W, PAGE_H, MARGIN, CONTENT_W = drawing.PAGE_W, drawing.PAGE_H, drawing.MARGIN, drawing.CONTENT_W
INK, MUTED, TEAL = drawing.INK, drawing.MUTED, drawing.TEAL
need, sha, read, save = drawing.need, drawing.sha, drawing.read, drawing.save
text, para, table, view, locator = drawing.text, drawing.para, drawing.table, drawing.view, drawing.locator
as_refs, intersects, local_id = drawing.as_refs, drawing.intersects, drawing.local_id
box_text, prediction_state = drawing.box_text, drawing.prediction_state
HELPER_SHA256 = '00e50caab6f1ad8c81c4263cbf395ba929e40a5a1a3374e46e554de893291737'

SPECS = [
    ('V01', 3, 'One front, including its upper visible material', [1200,380,1280,475], [820,695,1150,1050]),
    ('V02', 8, 'Refine the rim and right-hand body', [750,425,855,487], [610,725,1120,1035]),
    ('V03', 9, 'Refine one front across the gripper', [565,425,680,475], [535,795,1150,1005]),
    ('V04', 11, 'Tighten the triangular visible front', [915,620,985,680], [700,750,990,1060]),
    ('V05', 17, 'Two boxes identify two visible fronts', [672,452,734,519], [690,715,1010,1070]),
    ('V06', 24, 'Upper green and lower blue are separate targets', [670,427,734,491], [695,660,1020,1000]),
    ('V07', 26, 'Tighten the first narrow rack-side front', [490,585,525,630], [705,775,870,995]),
    ('V08', 29, 'Tighten the second narrow rack-side front', [495,582,527,627], [735,790,885,1000]),
]
MODEL_COLUMNS = [
    ('reference', 'one2one', 'Supplied 1:1'),
    ('reference', 'one2many', 'Supplied 1:M'),
    ('candidate', 'one2one', 'Generic 1:1'),
    ('candidate', 'one2many', 'Generic 1:M'),
]


def header(pdf, title, subtitle):
    drawing.header(pdf, title, subtitle, tag='R111 / BLUE AND GREEN ANNOTATION CLARIFICATIONS')


def footer(pdf, number):
    drawing.rule(pdf, 43)
    text(pdf, MARGIN, 26, 'R111 annotation review | reused development photographs', 8., MUTED)
    text(pdf, PAGE_W-MARGIN-22, 26, str(number), 8., MUTED)
    pdf.showPage()


def build_reviews(mapping, inventory):
    edits=mapping['amendments']+mapping['additions']
    rows=[]
    for mark, number, title, crop, excerpt in SPECS:
        selected=[r for r in edits if mark in r['source_marks']]
        need(selected, 'No accepted mapping for '+mark)
        images={r['image'] for r in selected}
        need(len(images)==1, 'One mark spans unexpected images')
        image=next(iter(images))
        case=inventory['cases'][number-1]
        need(case['image']==image, 'R109 case identity differs for '+mark)
        rows.append({'mark_id':mark,'case_number':number,'source_case':case,'image':image,
                     'title':title,'crop_xyxy':crop,'marked_crop_xyxy':excerpt,
                     'focus_reference_ids':[image+'/'+r['reference_id'] for r in selected],
                     'mapping_rows':selected,
                     'source_colors':{image+'/'+r['reference_id']:r['source_color'] for r in selected}})
    need({m for r in edits for m in r['source_marks']}=={x[0] for x in SPECS}, 'Mark coverage differs')
    return rows


def count_string(record):
    return f"{record['fn']} / {record['duplicate_fp']} / {record['other_fp']}"


def cover(pdf, summary):
    header(pdf, 'Clearer labels reveal the remaining errors',
           'Eight marked screenshots | seven box refinements | three added fronts | 3 December 2026')
    para(pdf, '<b>R111 annotation clarification companion</b>', MARGIN, 911, CONTENT_W, 35, 15, 20, TEAL)
    para(pdf, 'Your blue and green rectangles resolve the three questions left open in R110. '
         'The common reference now contains <b>666 fronts, 1226 known corners and 583 complete pairs</b>. '
         'The saved model outputs are unchanged.', MARGIN, 866, CONTENT_W, 82, 11.2, 16)
    rows=[['Initialization / output head','R110: misses / duplicates / other','R111: misses / duplicates / other']]
    for role, head, label in MODEL_COLUMNS:
        label=('Supplied cassette' if role=='reference' else 'Generic pose')+' / '+('one-to-one' if head=='one2one' else 'one-to-many')
        rows.append([label,count_string(summary['counts']['r110'][role][head]),
                     count_string(summary['counts']['r111'][role][head])])
    table(pdf, rows, [195,166,166], MARGIN, 768, 47, 9.1)
    para(pdf, '<b>The primary result changes from 6 / 2 / 19 to 11 / 1 / 22.</b> '
         'Two narrower existing references lose their old matches, and all three added fronts are missed. '
         'The lower duplicate count reflects one output becoming an other extra; that output is still present.',
         MARGIN, 512, CONTENT_W, 105, 11, 16)
    para(pdf, '<b>Complete-front results remain stable</b>', MARGIN, 382, CONTENT_W, 25, 12.5, 17, TEAL)
    para(pdf, 'All 583 complete fronts remain detected by all four saved output sets. Primary complete pairs within '
         '5 / 10 pixels remain 573 / 582, out of 583. All existing corner tokens are preserved. '
         'The three new targets have both lower corners unknown.', MARGIN, 351, CONTENT_W, 82, 10.7, 15.3)
    para(pdf, '<b>What this result means for training</b>', MARGIN, 247, CONTENT_W, 25, 12.5, 17, TEAL)
    para(pdf, 'These photographs belong to the development reference, outside the 142-image R104 training cohort. '
         'The amendment changes what we measure. It does not teach the saved models anything new or justify repeating '
         'unchanged training for 200 epochs. A later learning experiment needs a specific training-label or method change.',
         MARGIN, 216, CONTENT_W, 108, 10.7, 15.3)
    return {'kind':'overview','counts':summary['counts'], 'reference_counts':summary['new_reference_counts']}


def guide(pdf, hashes):
    header(pdf, 'How to read the case pages', 'Original coordinates, explicit ownership and preserved corner availability')
    sections=[
        ('The uploaded colors are user instructions', 'Blue and green solid rectangles in the screenshot excerpts are your requested reference boxes. '
         'They are not detector confidence colors. V05 has an upper blue front and a separate lower green strip. V06 has an upper green target and a lower blue target.'),
        ('The overlay uses a separate consistent key', 'Teal solid boxes are the reviewed R111 references. Orange dashed boxes are changed R110 extents. '
         'Blue dashed boxes are unchanged returned primary predictions. Purple circles k1/k2 are known reference corners. Unknown corners are not drawn. '
         'Thin grey boxes provide neighbouring reference context. On the two suppression pages, blue solid boxes show returned outputs and a red dotted box shows the saved removed candidate.'),
        ('One box is one annotated front', 'The visible extent includes the front\'s owned rim or lip. A rectangular box may include intervening occluder pixels '
         'when the visible pieces belong to one target. A hand, rack or neighbouring cassette does not supply an extra extent. The V05/V06 object count follows '
         'your explicit ownership clarification; brightness alone is not physical proof of count.'),
        ('Coordinates retain their original meaning', 'Boxes are [left, top, right, bottom] in the original 1280 x 720 image. '
         'Decimal digits preserve serialization and do not imply subpixel physical certainty. The image-edge x = 1280 is retained for R033; '
         'R041 keeps its existing x = 664.14 right boundary. Existing known corners remain unchanged.'),
        ('Case effects use all four saved output sets', 'The compact case table shows before-to-after detection under the same saved predictions. '
         'Supplied and generic identify the two pretrained initializers; 1:1 and 1:M mean the one-to-one and one-to-many output heads. '
         'An R ID belongs to one image; an A ID identifies a native model anchor in that image.'),
        ('The reference changed; the model did not', 'The saved replay retains favorable and adverse outcomes, representative changes and extra subtypes. '
         'A new reference can reveal a miss without a prediction disappearing. A duplicate becoming another extra is not the removal of a box. '
         'These photographs have been repeatedly reviewed and are not an independent test set.')]
    top=911
    for title, body in sections:
        text(pdf, MARGIN, top, title, 11.3, TEAL, True)
        top=para(pdf, escape(body), MARGIN, top-14, CONTENT_W, 112, 10.2, 14.4)-24
    para(pdf, '<b>Bound inputs:</b> mapping '+hashes['mapping'][:16]+'...; saved replay '+hashes['details'][:16]+
         '...; original-image inventory '+hashes['inventory'][:16]+'.... Full hashes and crop identities accompany this PDF.',
         MARGIN, 104, CONTENT_W, 48, 8.8, 12., MUTED)
    return {'kind':'reading_key','input_sha256':hashes}


def cases_by_id(details, reference, role, head):
    return {c['reference_id']:c for c in details['references'][reference][role][head]['cases']}


def chosen_predictions(details, review):
    image, focus = review['image'], review['focus_reference_ids']
    wanted=set()
    for ref in ('r110','r111'):
        wanted.update(c['anchor'] for c in details['references'][ref]['reference']['one2one']['cases']
                      if c['reference_id'] in focus and c['anchor'] is not None)
    case=review['source_case']
    wanted.update(p['anchor'] for p in [case['primary'],*case.get('related_primary',[])] if p and p.get('returned'))
    rows=[]
    for i,(pred,anchor) in enumerate(zip(details['predictions']['reference']['one2one'][image],
                                       details['final_anchor_ids']['reference']['one2one'][image])):
        if anchor in wanted and intersects(pred['bbox_xyxy'], review['crop_xyxy']):
            rows.append({**pred,'anchor':anchor,'prediction_index':i,
                         'before_category':prediction_state(details,'r110',image,i),
                         'after_category':prediction_state(details,'r111',image,i)})
    return rows


def saved_suppression_overlay(pdf, image, crop, rect, before, after, focus, predictions, suppression_row):
    """Display recorded suppression competitors; never reapply suppression."""
    result=view(pdf,image,crop,rect,before,after,focus,())
    selected=next(r for r in suppression_row['all_eligible_above_gate_native_records'] if r['is_frozen_selected_probe'])
    need(selected['removed']['final_fate']=='suppressed','Expected a saved removed candidate')
    need(selected['suppressor']['final_fate']=='other','Expected the recorded surviving other output')
    need(selected['suppressor']['anchor'] in {p['anchor'] for p in predictions},'Surviving suppressor is absent from returned outputs')
    dx,dy,dw,dh=result['fitted_rect_pt'];scale=result['pdf_points_per_source_pixel']
    bounds=(dx,dy,dx+dw,dy+dh)
    occupied=result['annotation_labels']
    pdf.saveState();clip=pdf.beginPath();clip.rect(dx,dy,dw,dh);pdf.clipPath(clip,stroke=0,fill=0)
    plotted=[]
    items=[(p,'returned',drawing.BLUE,()) for p in predictions]
    removed={**selected['removed']['prediction'],'anchor':selected['removed']['anchor']}
    items.append((removed,'removed',drawing.RED,(1,2)))
    for j,(pred,fate,color,dash) in enumerate(items):
        a,b,c,d=pred['bbox_xyxy'];bx=dx+(a-crop[0])*scale;by=dy+(crop[3]-d)*scale
        pdf.setStrokeColor(color);pdf.setLineWidth(1.25);pdf.setDash(*dash)
        pdf.rect(bx,by,(c-a)*scale,(d-b)*scale,fill=0,stroke=1);pdf.setDash()
        drawing.label(pdf,'A'+str(pred['anchor'])+' '+fate,bx+2,by-13-(j%2)*11,color,bounds,7.2,occupied)
        plotted.append({'anchor':pred['anchor'],'fate':fate,'prediction':pred})
    pdf.restoreState()
    result['saved_suppression_row']=suppression_row
    result['suppression_overlay_predictions']=plotted
    result['suppression_overlay_note']='Only the frozen selected removed probe is drawn; all eligible removed native records are retained in the source row.'
    return result


def mark_page(pdf, review, details, images, marks, attachments, inventory, stages, suppression):
    mark, image_name = review['mark_id'], review['image']
    image=images[image_name];crop=review['crop_xyxy'];focus=review['focus_reference_ids']
    before=as_refs(details['gold']['r110'],image_name);after=as_refs(details['gold']['r111'],image_name)
    old={r['id']:r for r in before};new={r['id']:r for r in after}
    predictions=chosen_predictions(details,review)
    header(pdf, mark+' | '+review['title'], image_name+' | source atlas case '+str(review['case_number']).zfill(2))
    text(pdf,MARGIN,919,'Original image locator',9.1,MUTED,True)
    text(pdf,207,919,'Your blue / green boxes - screenshot excerpt',9.1,MUTED,True)
    loc=locator(pdf,image,crop,(MARGIN,817,154,91))
    excerpt=view(pdf,marks[mark],review['marked_crop_xyxy'],(207,817,354,91))
    text(pdf,MARGIN,791,'Original pixels',11.2,INK,True)
    text(pdf,265,791,'Crop '+str(crop)+' | no enhancement',8.3,MUTED)
    raw=view(pdf,image,crop,(MARGIN,573,CONTENT_W,202))
    suppression_rows=[suppression[r] for r in focus if r in suppression]
    if suppression_rows:
        need(len(suppression_rows)==1,'Expected one suppressed reference per marked case')
        text(pdf,MARGIN,549,'Reviewed references, returned outputs and saved removed candidate',10.1,INK,True)
        overlay=saved_suppression_overlay(pdf,image,crop,(MARGIN,331,CONTENT_W,202),before,after,focus,predictions,suppression_rows[0])
        text(pdf,MARGIN,316,'Teal: R111  |  Orange dashed: R110  |  Blue solid: returned  |  Red dotted: removed  |  Purple: corner',7.4,MUTED)
    else:
        text(pdf,MARGIN,549,'Reviewed references and unchanged returned outputs',10.5,INK,True)
        overlay=view(pdf,image,crop,(MARGIN,331,CONTENT_W,202),before,after,focus,predictions)
        text(pdf,MARGIN,316,'Teal: R111  |  Orange dashed: R110  |  Blue dashed: returned output  |  Purple: known corner',7.7,MUTED)
    coords=[]
    for identity in focus:
        a,b=old.get(identity),new[identity];known=sum(p[2]==2 for p in b['keypoints'])
        color=review['source_colors'][identity]
        if a is None:
            coords.append(f"<b>{local_id(identity)}</b> added ({color} mark): {box_text(b['bbox_xyxy'])}; {known}/2 known corners.")
        else:
            coords.append(f"<b>{local_id(identity)}</b>: R110 {box_text(a['bbox_xyxy'])} to R111 {box_text(b['bbox_xyxy'])}; {known}/2 known corners.")
    y=para(pdf,'<br/>'.join(coords),MARGIN,293,CONTENT_W,53,8.7,12.)-9
    effect_rows=[['Reference',*[r[2] for r in MODEL_COLUMNS]]]
    transitions=[]
    for identity in focus:
        effects=[]
        for role,head,_ in MODEL_COLUMNS:
            a=cases_by_id(details,'r110',role,head).get(identity)
            b=cases_by_id(details,'r111',role,head)[identity]
            state_a='new' if a is None else 'match' if a['detected'] else 'missed'
            state_b='match' if b['detected'] else 'missed'
            effects.append(state_a+' -> '+state_b)
            transitions.append({'reference_id':identity,'role':role,'head':head,'before':state_a,'after':state_b})
        effect_rows.append([local_id(identity),*effects])
    y=table(pdf,effect_rows,[71,114,114,114,114],MARGIN,y,24,7.9)-10
    output_lines=[f"A{r['anchor']} ({r['confidence']:.4f}): {r['before_category']} -> {r['after_category']}" for r in predictions]
    if not output_lines:output_lines=['No relevant returned primary output is shown. The earlier atlas candidate was not a returned detection.']
    y=para(pdf,'<b>Primary saved outputs:</b> '+escape('; '.join(output_lines)),MARGIN,y,CONTENT_W,53,8.8,12.2)-10
    notes={
        'V01':'Your single blue box includes the upper material and R033 body. Keep one existing reference and its known corner. The highest-scoring eligible dense proposal remains below the fixed score gate.',
        'V02':'Your box narrows the left extent from 759 to 777 pixels and moves the top to 439. The right body and owned rim remain one reference. The existing right corner stays fixed.',
        'V03':'The vertical extent changes while both horizontal boundaries and the known left corner stay fixed. A9195 changes from duplicate to other extra; the output remains present.',
        'V04':'The tighter box follows the triangular visible material. Finger intersections do not establish either semantic lower corner, so both remain unknown.',
        'V05':'Blue mark = R054; green mark = R057. Saved A10328 (score 0.267135, reference IoU 0.539398) is removed by returned A10168 (0.298968, IoU 0.458044), which is an other extra. The same survivor also removes A10169 (0.258141, IoU 0.533219; not drawn). The two shown competitors overlap at IoU 0.721381.',
        'V06':'Upper green = R019; lower blue = R020. These are user-identified separate targets, not a count inferred from shading. Both corners of each remain unknown. Eligible dense geometry exists for both, but their highest eligible scores are 0.1149 and 0.1824.',
        'V07':'The known left corner stays fixed. Saved A12383 (score 0.259714, reference IoU 0.541166) is removed by returned A12384 (0.272277, IoU 0.328669), which is an other extra. The two competitors overlap at IoU 0.555928. Their scores and boxes are unchanged; this page does not rerun suppression.',
        'V08':'The known left corner stays fixed. No dense proposal reaches IoU 0.50 to this narrower reference; maximum IoU is 0.3585. A12384 remains returned but is not a match under the current criterion.',
    }
    note=notes[mark]
    y=para(pdf,'<b>Review:</b> '+escape(note),MARGIN,y,CONTENT_W,y-52,9.,12.6)
    need(y>=52,'Case notes reach footer')
    return {'kind':'user_mark','mark_id':mark,'source_image':image_name,'source_case_key':review['source_case']['key'],
            'case_number':review['case_number'],'focus_reference_ids':focus,'source_colors':review['source_colors'],
            'source_image_sha256':inventory['images'][image_name]['image_sha256'],'attachment_sha256':attachments[mark]['sha256'],
            'locator':loc,'marked_excerpt':excerpt,'original_pixels':raw,'overlay':overlay,
            'references_before':[old[r] for r in focus if r in old],'references_after':[new[r] for r in focus],
            'shown_predictions':predictions,'detection_transitions':transitions,'note':note,
            'saved_stage_rows':[stages[r] for r in focus if r in stages]}


def ownership_page(pdf, mapping, summary):
    header(pdf,'The three earlier questions are resolved','Explicit user ownership, with the remaining physical limits preserved')
    sections=[
        ('V01 / earlier U03: one existing front','The blue rectangle includes the upper material and R033 body in new_000008. '
         'Amend that existing front; do not add a second object. Its right edge remains the frame boundary.'),
        ('V05 / earlier U09: upper and lower are separate','The blue rectangle refines new_000009/R054. The separate lower green rectangle adds '
         'R057. The lower strip is not absorbed into a taller R054 box. Both lower corners of the new strip remain unknown.'),
        ('V06 / earlier U12: green above, blue below','The upper green rectangle adds new_000058/R019; the lower blue rectangle adds R020. '
         'The dark triangular sliver below the blue rectangle is outside both requested boxes. No third front is introduced from that sliver.'),
        ('What the photographs establish','All six relevant source photographs and eight native crop panels were inspected. '
         'The coordinates follow your explicit boxes and visible material. A single RGB view does not independently prove surface orientation '
         'or object count from brightness. Those ownership decisions remain attributed to your clarification.'),
        ('What is preserved','All existing row identities and corner tokens stay fixed. The three appended fronts have no newly established lower corner. '
         'The reference contains 666 fronts, 1226 known corners and 583 complete pairs. The 83 partial references have fewer than two known corners; '
         'this is not a measured percentage of physical occlusion.'),
        ('What should happen next','Use the corrected reference to diagnose the current eleven primary misses and the remaining formal duplicate. '
         'Keep score, geometry, candidate selection and suppression effects distinct. A later training change must be compared with a paired control '
         'using the same reference, and must retain lost detections, extra outputs and corner outcomes.')]
    top=910
    for title,body in sections:
        text(pdf,MARGIN,top,title,11.4,TEAL,True)
        top=para(pdf,escape(body),MARGIN,top-15,CONTENT_W,120,10.6,15.)-27
    para(pdf,'No ownership question from these eight screenshots remains open in the accepted mapping. This does not establish '
         'that every unmarked region in every development photograph has been adjudicated.',MARGIN,116,CONTENT_W,60,9.7,13.7,MUTED)
    return {'kind':'resolved_ownership','unresolved':mapping['unresolved'],'reference_counts':summary['new_reference_counts']}


def misses_page(pdf, details, reviews, stages):
    header(pdf,'Current primary missed fronts','Supplied cassette initialization | one-to-one output | R111 reference')
    current=[c for c in details['references']['r111']['reference']['one2one']['cases'] if not c['detected']]
    previous=cases_by_id(details,'r110','reference','one2one')
    marks={identity:r['mark_id'] for r in reviews for identity in r['focus_reference_ids']}
    rows=[['Reference','Size (px)','Known corners','Max dense IoU','Top eligible score','Saved stage']]
    records=[]
    for c in current:
        target=details['gold']['r111'][c['image']][c['reference_index']];b=target['bbox_xyxy']
        known=sum(p[2]==2 for p in target['keypoints']);old=previous.get(c['reference_id'])
        origin='new -> missed' if old is None else 'match -> missed' if old['detected'] else 'missed -> missed'
        s=stages[c['reference_id']]
        score='none' if s['saved_score'] is None else f"{s['saved_score']:.6g}"
        names={'eligible_geometry_at_or_below_score_gate':'score gate','postclip_suppression':'later NMS',
               'no_eligible_dense_geometry':'IoU < 0.50'}
        rows.append([c['reference_id'],f'{b[2]-b[0]:.1f} x {b[3]-b[1]:.1f}',f'{known}/2',
                     f"{s['maximum_dense_iou']:.4f}",score,names[s['stage']]])
        records.append({**c,'target':target,'transition':origin,'mark_id':marks.get(c['reference_id']),'saved_stage':s})
    bottom=table(pdf,rows,[151,88,48,69,78,93],MARGIN,909,37,8.2)
    para(pdf,'<b>Why six becomes eleven</b>',MARGIN,bottom-30,CONTENT_W,25,12.5,17,TEAL)
    para(pdf,'The six previous misses remain. The tighter image-86/R057 and image-88/R057 boxes lose their old matches, '
         'and all three appended fronts are missed by the supplied primary. The boxes and scores produced by the model have not changed.',
         MARGIN,bottom-62,CONTENT_W,90,10.8,15.5)
    para(pdf,'<b>Eight score-limited, two suppressed, one without eligible geometry</b>',MARGIN,bottom-173,CONTENT_W,25,11.7,16,TEAL)
    para(pdf,'An eligible proposal has box IoU at least 0.50. Eight misses have eligible geometry, but no eligible score above 0.25. '
         'Image 53/R022 also lacks an eligible native top-300 proposal. Image 9/R057 and image 86/R057 have above-gate eligible native '
         'outputs that are removed by the later post-clipping suppression. Image 88/R057 has no eligible dense box at all.',
         MARGIN,bottom-205,CONTENT_W,110,10.4,14.7)
    para(pdf,'Maximum dense IoU and highest eligible score generally describe different anchors. These are saved-state stage '
         'findings, with no new model call; they do not by themselves identify a training cause or select a new threshold.',
         MARGIN,bottom-330,CONTENT_W,62,9.6,13.5,MUTED)
    return {'kind':'residual_misses','case_count':len(current),'cases':records,'stage_counts':{
        'score_gate':8,'later_suppression':2,'no_eligible_dense_geometry':1}}


def extras_page(pdf, details, reviews):
    header(pdf,'Current primary unmatched outputs','One formal duplicate and twenty-two other extras; all outputs are retained')
    extras=details['references']['r111']['reference']['one2one']['unmatched']
    mark_map={}
    for r in reviews:
        for pred in chosen_predictions(details,r):mark_map.setdefault((r['image'],pred['anchor']),[]).append(r['mark_id'])
    rows=[['Image / native anchor','Category','Score','Width x height','Mark']]
    for c in extras:
        b=c['prediction']['bbox_xyxy']
        rows.append([c['image']+' / A'+str(c['anchor']),c['category'],f"{c['prediction']['confidence']:.4f}",
                     f'{b[2]-b[0]:.1f} x {b[3]-b[1]:.1f}',', '.join(mark_map.get((c['image'],c['anchor']),[])) or '-'])
    bottom=table(pdf,rows,[196,72,58,124,77],MARGIN,909,25,8.2)
    para(pdf,'<b>The duplicate count fell without removing an output.</b> In image 89, A9195 changes from duplicate to other '
         'after the R041 boundary correction. A9861 remains the formal duplicate associated with R049, whose matched output is A9863.',
         MARGIN,bottom-27,CONTENT_W,85,10.,14.3)
    para(pdf,'Other extras are unmatched outputs under this reference; the category is not a physical certification of background. '
         'This report changes no suppression threshold. Any later filter must be judged together with retained and lost fronts, total extras and corner outcomes.',
         MARGIN,bottom-126,CONTENT_W,85,10.,14.3)
    return {'kind':'residual_extras','case_count':len(extras),'cases':extras}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('mapping','summary','details','inventory','images','marks','attachment-manifest','stage-cohort','suppression-competitors','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    need(sha(drawing.__file__)==HELPER_SHA256,'Pinned R110 drawing helper differs')
    mapping,summary,details,inventory,attachments=[read(getattr(args,n)) for n in ('mapping','summary','details','inventory','attachment_manifest')]
    need(summary['mapping_sha256']==sha(args.mapping),'Scored mapping hash differs')
    need(summary['artifact_sha256']['replay-details.json.gz']==sha(args.details),'Saved replay hash differs')
    need(all(summary['work'][k]==0 for k in ('model_loads','model_forwards','backwards','optimizer_updates','training_label_changes','prediction_changes')),
         'Unexpected model work in the amendment replay')
    cohort=read(args.stage_cohort);stages={r['reference_id']:r for r in cohort['residual_stages']}
    misses={r['reference_id'] for r in details['references']['r111']['reference']['one2one']['cases'] if not r['detected']}
    need(set(stages)==misses,'Saved-stage cohort differs from current missed references')
    expected={'eligible_geometry_at_or_below_score_gate':8,'postclip_suppression':2,'no_eligible_dense_geometry':1}
    need({k:sum(r['stage']==k for r in stages.values()) for k in expected}==expected,'Saved-stage split differs')
    ledger=read(args.suppression_competitors)
    need(all(ledger[k]==0 for k in ('model_loads','model_forwards','new_suppression_applications','threshold_sweeps')),
         'Suppression overlay must use saved records only')
    suppression={r['reference_id']:r for r in ledger['rows']}
    need(set(suppression)=={r['reference_id'] for r in stages.values() if r['stage']=='postclip_suppression'},
         'Suppression competitors differ from the two saved-stage cases')
    need(ledger['sources']['r111_replay']['sha256']==sha(args.details),'Suppression ledger replay differs')
    reviews=build_reviews(mapping,inventory)
    attachment_map={r['mark_id']:r for r in attachments['members']}
    need(set(attachment_map)=={s[0] for s in SPECS},'The eight uploaded marks differ')
    images={}
    for name in sorted({r['image'] for r in reviews}):
        path=args.images/(name+'.png');need(sha(path)==inventory['images'][name]['image_sha256'],'Original image hash differs')
        images[name]=Image.open(path).convert('RGB');need(images[name].size==(1280,720),'Original image dimensions differ')
    marks={}
    for mark,record in attachment_map.items():
        path=args.marks/record['saved_name'];need(sha(path)==record['sha256'],'Uploaded mark hash differs')
        marks[mark]=Image.open(path).convert('RGB')
    hashes={k:sha(getattr(args,k)) for k in ('mapping','summary','details','inventory','attachment_manifest','stage_cohort','suppression_competitors')}
    hashes['drawing_helper']=sha(drawing.__file__)
    drawing.fonts();args.output.parent.mkdir(parents=True,exist_ok=True)
    pdf=canvas.Canvas(str(args.output),pagesize=(PAGE_W,PAGE_H),pageCompression=1)
    pdf.setTitle('Cassette annotation clarifications - R111');pdf.setAuthor('Siuuuers/dl research review')
    pages=[]
    def finish(record):
        number=len(pages)+1;record['page']=number;pages.append(record);footer(pdf,number)
    finish(cover(pdf,summary));finish(guide(pdf,hashes))
    for review in reviews:finish(mark_page(pdf,review,details,images,marks,attachment_map,inventory,stages,suppression))
    finish(ownership_page(pdf,mapping,summary));finish(misses_page(pdf,details,reviews,stages));finish(extras_page(pdf,details,reviews))
    pdf.save();need(len(pages)==13,'Expected thirteen pages')
    coverage={'schema':'r111-annotation-clarification-pdf-coverage-v1','pdf_sha256':sha(args.output),
              'pdf_bytes':args.output.stat().st_size,'page_count':len(pages),'page_size_pt':[PAGE_W,PAGE_H],
              'builder_sha256':sha(__file__),'input_sha256':hashes,'pages':pages,
              'checks':{'all_8_uploads_once':True,'original_image_hashes_verified':len(images),
                        'uploaded_screenshot_hashes_verified':len(marks),'text_overflow_assertions_passed':True,
                        'model_calls':0,'matching_replays':0,'image_enhancements':0,
                        'visual_review_status':'pending rendered-page inspection'}}
    save(args.output.with_suffix('.coverage.json'),coverage)
    print({'pdf':str(args.output),'pages':len(pages),'sha256':coverage['pdf_sha256']})


if __name__=='__main__':
    main()
