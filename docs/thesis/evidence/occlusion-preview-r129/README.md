# R129 gripper-material preview

24 December 2026, Asia/Hong_Kong. **Review only. No training-ready labels are exported.**

The [protocol](protocol.json) and [script](../../../../scripts/prepare_occlusion_preview_r129.py) create three deterministic composites from authenticated TRAIN image `new_000040`. A proposed hand-traced gripper-material polygon is copied upward by 16, 32 and 48 pixels. There is no scaling, relighting, generated texture or inpainting. The original gripper remains, so these are additional-material composites rather than a physical movement simulation.

The mask and scene plausibility are proposed, not human-adjudicated. All three cases intersect source rows 14, 15, 16, 34 and 35. Those five fronts already have one known lower corner, and no known corner centre becomes covered. Consequently the preview illustrates visible-extent review but does not test newly hidden-corner handling. An additional reviewed TRAIN case is needed for that condition.

The [preview manifest](preview-manifest.json) lists every intersected source row, its unchanged original coordinates, covered-centre checks and output hashes. Mask-box intersection is only a review cue. It is not a material mask or a new visible-box decision. Do not train on the original labels over these composites.

The separate four-page `R129-Size-and-Occlusion-Review.pdf` contains the original crop and all three variants at identical scale, alongside the completed local-size measurements. The [delivery manifest](delivery.json) binds that PDF. Source images and intermediate composites remain separate from this small public evidence directory and are reproduced from the authenticated inputs.

Before training, review the silhouette, possible seams, mechanical plausibility, each remaining visible front, any disconnected material and the availability of actual lower corners. A small still-identifiable front must not be silently deleted or expanded to a neighbour's size. No dataset amendment, model inference, optimizer update or accuracy gain is claimed.

```bash
python scripts/prepare_occlusion_preview_r129.py --evidence /path/to/r127-return --image /path/to/new_000040.png --output /path/to/new-preview
python scripts/render_size_occlusion_r129.py --preview /path/to/new-preview --output /path/to/R129-Size-and-Occlusion-Review.pdf
```
