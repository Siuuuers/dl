# R78: a fixed-checkpoint image-intensity probe

**Status: completed in PR161 and independently verified.** The [returned result](evidence/intensity-probe-r78-return/README.md) records all 480 inference calls and four exact unchanged-image controls. Neither altered global gain provides a joint improvement. No gain, checkpoint or deployed preprocessing stage is selected. The [four-cell notebook](../../notebooks/baomai_intensity_probe_r78.ipynb) remains the published template pinned to source `b5e4ab659c66a6632acf7d7ff1b7fece14e3c289`. The separate returned archive is the execution evidence.

R76 and its seed-47 replication R77 both reduced duplicates by three when the
one-to-many training weight remained at 0.8. The detection benefit did not repeat:
R76 missed 18→16 fronts, whereas R77 missed 15→16. Corner changes also differed.
The probe retains all four final checkpoints instead of selecting a winner.

## One intervention

Use the same 20 original photographs, four unchanged references and existing
1280-pixel full-image inference. Multiply encoded BGR pixel values by the fixed
gains 0.8,1.0 and1.2. Identity returns an exact copy. Other gains use float64
multiplication, NumPy nearest-even rounding, clipping to 0–255 and uint8 conversion.
Transformed copies retain the original image geometry; original files remain unchanged. Report clipping before rounding,
both as channel-value fractions and fractions of pixels with any clipped channel.
Existing and resulting zero/255 channel fractions are separate measurements.

All four checkpoints first run the original and reflected identity views on all
20 photographs: 160 calls. Only after every identity gate passes do the two
nonidentity gains run: 320 further calls. The fixed total is 480 prediction calls.
There is no crop, new architecture, training run, threshold search, per-image
gain selection or production preprocessing change.

The inference path remains ordinary one-to-many FP32 with confidence strictly
above 0.25, native/postclip NMS 0.70 and matching IoU at least 0.50. The frozen scorer
retains original-view boxes and the existing box-associated reflected-corner
average. It reports misses, all extras, duplicate extras, known-corner groups,
complete pairs within 5/10 original pixels, continuous maximum-pair error and
paired reference identities gained or lost. R73's 658 fronts and 583 complete
pairs are primary; supplied664, frozen666 and R50 remain separate sensitivities.

## Why this does not repeat the earlier enhancement claim

[R53](r53-results.md) already returned both fixed Lab-L CLAHE and 1280→1600
inference-size experiments. Neither passed its joint quality screen on the
older PR137 checkpoint. Their results must not be presented as unexecuted work
or automatically transferred to the later checkpoints.

R78 measures the response to a simple specified pixel intervention. It does not
assume that dark fronts caused natural misses, that lighter images are better,
or that an enhancement stage belongs in the application. Size, endpoint
availability, material color, local contrast and photograph-level exposure can
be associated in the same images. Encoded pixel brightness is not physical
illumination. A transform changes the input pixels; it does not reveal new
camera detail or a hidden physical corner.

The existing detector training recipe already includes `hsv_v=0.2`, alongside
`hsv_h=0.01` and `hsv_s=0.2`. A later augmentation comparison would therefore
change an existing treatment. No such training change is selected by R78.

## Reproduction and interpretation

Pinned PR159/160 manifests identify four checkpoint hashes and their wrapped
parts. Preparation verifies each wrapper and member, reconstructs the complete
model hashes, stages only the 20 development images, and replays the archived
scores without model code. Reference labels and original prediction bytes are
bound to their existing hashes. No training images or initializer are needed.

Fresh identity outputs must stay within the inherited R53 limits: 0.05 pixel per
coordinate, 0.00001 per confidence and 0.075 pixel per eligible endpoint error.
Filtering, associations, matching identities and every eligible endpoint's
5/10-pixel success state must remain exactly unchanged across all four
references. A numerical tolerance never permits a changed discrete conclusion.
Any failed identity gate blocks all nonidentity inference and produces a
diagnostic return with `interpretation_allowed=false`.

The compact return contains native outputs, independently replayable filtering,
associations and scores, fixed input evidence, runtime and source closure,
decoded/transformed pixel hashes, clipping fractions and complete call identities.
It omits redundant weights and photographs. All four identity controls precede
the nonidentity calls. The scorer is reused without modifying prior experiments.

The same 20 photographs have guided repeated development decisions. These
observations cannot establish new-capture generalization or a causal explanation
of the original failures. Report every gain/checkpoint tradeoff; do not promote
an apparent winner automatically.

## Primary sources used for the design

- Hoiem, Chodpathumwan and Dai, *Diagnosing Error in Object Detectors*, ECCV 2012,
  pp 340–353, [author paper](https://dhoiem.cs.illinois.edu/publications/eccv2012_detanalysis_derek.pdf).
  Supports examining error strata and object attributes; it does not establish
  the causes of cassette errors.
- Michaelis et al., *Benchmarking Robustness in Object Detection: Autonomous
  Driving when Winter is Coming*, arXiv 1907.07484v2,
  [paper](https://arxiv.org/html/1907.07484v2). Supports controlled clean-versus-
  corrupted comparisons. Their benchmark corruptions are reserved for testing;
  this probe is a separate development experiment, not a benchmark reproduction.
- W3C, [relative luminance](https://www.w3.org/WAI/WCAG21/Understanding/relative-luminance.html).
  Distinguishes linearized sRGB-relative luminance from encoded channel values.
- Ultralytics, [augmentation guide](https://docs.ultralytics.com/guides/yolo-data-augmentation/).
  Documents native HSV controls. The repository's pinned 8.4.182 source and saved
  recipe determine this project's behavior, rather than changing online defaults.

## Reproducing the completed notebook

The completed result needs no rerun. To reproduce it, open the notebook in a GPU runtime and run all four cells: fixed source, CPU
input audit, identity controls plus inference, and replay/download. An existing
mounted persistent folder can be selected with `BAOMAI_INTENSITY_BASE` before
the first cell. Keep the resulting `baomai-intensity-probe-r78-results.zip` for
return and review. If an identity gate blocks the experiment, return its
diagnostic archive; no nonidentity inference will have run.

The published source is fixed at
[`b5e4ab659c66a6632acf7d7ff1b7fece14e3c289`](https://github.com/Siuuuers/dl/commit/b5e4ab659c66a6632acf7d7ff1b7fece14e3c289).
The notebook was generated by its source-pinned builder and matches that
builder's output exactly. All four code cells have empty outputs and null
execution counts. The initial local compile check used a syntactic placeholder;
the ready notebook contains the actual published commit and driver hash.

`scripts/validate_intensity_probe_r78.py` checks exact identity pixels, declared
rounding/clipping, reflection commutation, source closure, all four archived
score replays, checkpoint metadata and regression rejection. These CPU checks
do not execute or predict the outcome of the 480-call experiment.

The [published-notebook validation receipt](evidence/intensity-probe-r78/published-notebook-validation.json)
binds the notebook, protocol, source closure, earlier CPU checks and independent
review. A clean isolated sparse checkout passed the actual source-identity gate
and the published driver's full `prepare` command: four reconstructed checkpoint
hashes, all 20 original-image hashes, four references and archived-score replay.
The preparation used preseeded local caches. Those local preparation checks did not execute live GitHub fetching, the Colab
cells or GPU inference. The subsequent PR161 archive records the completed
GPU experiment, independently checked in the returned-result folder. No checkpoint
was loaded or unpickled during the local numerical audit.
