#!/usr/bin/env python3
"""Render one predeclared R81 diagnostic panel before any model inference."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path('/workspace/scratch/2f9af1ce5501/r81-notebook-run')
OUT = Path('/workspace/scratch/2f9af1ce5501/dl-work/docs/thesis/evidence/spatial-value-probe-r81-return')
sys.path.insert(0, str(BASE / 'source/scripts'))
import run_spatial_value_probe_r81 as study

assert not (BASE / 'work' / (study.PREFIX + '-results.zip')).exists()
identity = 'new_000090'
inputs = study.prior.load_inputs(study.prior.prepared_inputs(BASE / 'work'))
row = next(row for row in inputs['images'] if row['id'] == identity)
original = cv2.imread(str(study.checked(BASE / 'work/images' / (identity + '.png'), row['image_sha256'])), cv2.IMREAD_COLOR)
outputs, receipts = {}, {}
for treatment in study.TREATMENTS:
    outputs[treatment], receipts[treatment] = study.transform(original, treatment)
value = original.astype(np.float64).max(axis=2) / 255.
illumination = cv2.GaussianBlur(value, study.KERNEL, sigmaX=study.SIGMA, sigmaY=study.SIGMA, borderType=cv2.BORDER_REFLECT_101)
u = np.clip((study.MASK_HIGH-illumination)/(study.MASK_HIGH-study.MASK_LOW),0.,1.)
mask = 3.*u**2-2.*u**3
assert study.digest(np.ascontiguousarray(mask,dtype='<f8').tobytes()) == receipts['local_curve']['float64_little_endian_sha256']['mask']
canvas = Image.new('RGB',(1320,880),'#f5f5f2')
draw = ImageDraw.Draw(canvas)
font_path='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
font=ImageFont.truetype(font_path,19)
small=ImageFont.truetype(font_path,14)
draw.text((20,12),'R81 fixed value-curve check | new_000090 | before model inference',fill='#172332',font=font)
draw.text((20,40),'Original coordinates and image-only mask; display thumbnails only (inference remains 1280 x 720).',fill='#455361',font=small)
tiles = [(outputs['identity'],'Identity: original pixels'),(outputs['global_curve'],'Global curve: common-channel gain'),(outputs['local_curve'],'Local curve: same gain, softened by mask'),(np.repeat(np.rint(mask*255.).astype(np.uint8)[...,None],3,axis=2),'Local mask: black = 0, white = 1')]
for index,(raster,title) in enumerate(tiles):
    x=20+(index%2)*660; y=75+(index//2)*395
    draw.text((x,y),title,fill='#172332',font=font)
    display=Image.fromarray(cv2.cvtColor(raster,cv2.COLOR_BGR2RGB)).resize((640,360),Image.Resampling.LANCZOS)
    canvas.paste(display,(x,y+28))
draw.text((20,861),'Parameters frozen: alpha 0.5 | Gaussian sigma 32 px, kernel 193 x 193 | no treatment outcome measured.',fill='#455361',font=small)
panel=OUT/(identity+'-fixed-treatment-panel.png')
canvas.save(panel)
receipt={'schema':'spatial-value-probe-r81-preinference-panel-v1','status':'pending_visual_review','image':identity,
    'source_commit':json.loads((BASE/'work/source.json').read_text())['commit'],
    'original_file_sha256':row['image_sha256'],'panel_sha256':hashlib.sha256(panel.read_bytes()).hexdigest(),
    'panel_path':str(panel),'photometry':receipts,'fresh_inference_before_review':False,
    'display_only_resize':[640,360],'inference_image_geometry':[1280,720],
    'mask_render':'rint(255*m) grayscale for display; original float64 mask SHA verified against the frozen producer'}
(OUT/'preinference-panel.json').write_bytes(study.encoded(receipt))
print(json.dumps({'panel':str(panel),'mask_range':[float(mask.min()),float(mask.max())],'changed_pixels':{key:value['changed_pixels'] for key,value in receipts.items()}}))
