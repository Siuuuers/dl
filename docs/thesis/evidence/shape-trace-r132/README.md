# R132: traced cyan labels in the user-marked screenshot

The screenshot matches **TRAIN `new_000080`, source row 8**, displayed in the existing **R130 `C01-proposed-review.png`**. These cyan rectangles and numbers were drawn by our review program from saved annotations; they are not detector predictions or confidence estimates. The source TXT is the frozen R113 TRAIN label file. R113's two-file amendment did not edit this image.

## Corrected interpretation

The large outer cyan rectangle is **one row-8 box**. Its original-pixel bounds are approximately `[709.37, 312.72, 852.84, 370.04]`, with known lower corners `(710.37,345.43)` and `(852.84,365.14)`. The horizontal cyan line crossing the face is **row 12's top edge**, at y349.99. The adjacent sloping fronts have overlapping axis-aligned rectangles. That line does not split row 8 into two targets.

The user's orange marks can therefore be understood as an illustration of this existing cassette front without asking them to explain whether the visible rectangles should be merged. The R131 pending-source/possible-split discussion is superseded by this source trace. This corrects the review interpretation, not an accepted annotation file.

## Evidence

[discovery.json](discovery.json) retains an exploratory masked template search over seventeen available originals. The best source was `new_000080` (NCC approximately 0.967; next best approximately 0.788). These are descriptive similarity values, not calibrated probabilities or a search over every dataset image.

[trace.json](trace.json) authenticates the screenshot, saved source labels and both existing R130 review assets. A fixed post-hoc scale/translation maps the screenshot back to the 4x nearest-neighbour review crop. In 8578 non-orange pixels where the original and proposed assets differ, normalized RGB mean absolute error is approximately **0.0198 for C01-proposed** versus **0.1750 for C01-original**. That small region identifies the synthetic proposed asset rather than the otherwise nearly identical original review. The rest of row 8 is mostly unchanged photographed material.

The [verifier](../../../../scripts/trace_shape_reference_r132.py) reproduces this bounded comparison and exact source-box overlap. Its registration and orange exclusion are analysis settings, not a detector or an inference policy. The user screenshot is a resized, marked JPEG; it is not used for pixel-precise annotation edits.

The review renderer is [build_occlusion_fixture_r130.py](../../../../scripts/build_occlusion_fixture_r130.py): cyan RGB `(0,225,250)`, known-corner green `(0,255,100)`, and affected source rows 8/11/12. C01 changes only rows 11/12; **row 8's box and corner labels are unchanged**. C01 remains excluded from recognition training.

The precise container is unproven: the screenshot could have been cropped from the PNG, the published R130 PDF or another export of those same pixels. Do not claim a verified PDF page or screenshot chain. The original-image and annotation identities are established by the matched asset and its source bindings.

```bash
python scripts/trace_shape_reference_r132.py \
  --fixture /path/to/fixture-r130 \
  --labels /path/to/r113/train/new_000080.txt \
  --output /path/to/trace.json
```

No model forward, optimizer update, accepted label edit or new target identity occurs. The remaining independent real-photo ownership questions are unchanged; this particular screenshot's source and cyan-box interpretation are now resolved.
