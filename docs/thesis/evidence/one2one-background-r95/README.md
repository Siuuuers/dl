# Prepared R95 background-exponent-one comparison

This experiment compares the existing beta-two Quality Focal Loss with the same objective except that actual native one-to-one background uses `p * BCE(p, 0)`. The modulation remains differentiated. All assigned foreground, including zero-target foreground, and the complete one-to-many branch retain beta-two QFL. Native assignment masks supply the routing; unknown corners and zero soft targets are not background classifiers.

The [research rationale](../../research-one2one-background-r95.md) connects the change to the nine newly lost fronts in PR168 and explains why exponent one is gentler than the half-BCE mixture at very low scores but not at every score. The [quality-ranking research](../../research-quality-followups-r95.md) and its completed offline probe are separate from this training intervention.

## Fixed comparison

| Item | Prespecified choice |
|---|---|
| Baseline | QFL beta two in both branches |
| Candidate | Same, except actual one-to-one background uses focal exponent one |
| Data | 142 original training photographs, 3,999 fronts, thirteen empty photographs |
| Initialization | Same verified epoch173 checkpoint, fresh for each full arm |
| Schedule | Seed 46, thirty epochs, batch four, input size 1280, native FP32 AdamW |
| Paired evidence | Identical initial state, image order and consumed augmented image/target tensors |
| Per-arm budget | 1,080 batches, eighty actual optimizer updates, 4,260 presentations |
| Checkpoint | Final epoch 30 native EMA `last.pt` |
| Main inference | One-to-one native top300, strict score>0.25, postclip mutual-IoU>0.50 suppression |
| Comparator | Native one-to-many IoU 0.70 NMS, existing postclip 0.70 then 0.50 sequence |
| Evaluation | Twenty original development images; R73 primary, R50 sensitivity |
| Decision | Separate misses, duplicates and other extras; identity changes; no automatic promotion |

The [protocol](protocol.json) is checked by the runner. The [protection identities](protection-identities.json) preserve the historical useful-background/miss/recovery cases and add the nine PR168 new losses, three lower-cutoff gains and the residual mechanism cases. They are evaluation groups, not training filters or assignment labels. New predictions are freshly matched.

Photographs, labels, normalization, native assignment and geometry-loss algorithms, classification gain, branch schedule, optimizer accumulation, global gradient clipping and EMA remain as before. Different learned parameters can still change realized assignments and the shared global clipping factor. The complete arms start from the original initializer; the disposable GPU trial and previous trained candidates are not initializers.

## Run

Open [the R95 notebook in Colab](https://colab.research.google.com/github/Siuuuers/dl/blob/codex/r95-background-exponent-one-20261130/notebooks/baomai_one2one_background_r95.ipynb), select one GPU runtime, and choose **Run all**. Allow its Google Drive mount prompt. The notebook mounts Drive before training and uses a separate R95 folder for verified completed-arm backups. It downloads and hash-checks existing inputs automatically.

An interrupted partial arm is preserved, not silently continued as a fresh paired run. A completed backup can be reused only after source, runtime, protocol, artifact and budget checks. Changing the GPU or runtime can make that backup incompatible. Choose a fresh `BAOMAI_ONE2ONE_BACKGROUND_R95_BASE` if the notebook reports a changed or incompatible source directory.

The last cell checks native-output replay, matching and packaging before downloading `baomai-one2one-background-r95-upload.zip`. Extract it and upload its contents together to the results PR. It contains verified evidence/modelpart wrappers of at most 20 MiB and both complete checkpoints. The return carries the raw decoded outputs, native selection inputs, source/data hashes, training receipts, gained/lost identities and fresh matching records needed for the next audit.

## Implementation

- [Objective and controller](../../../../scripts/one2one_background_r95.py): mask routing, differentiated modulation, native loss guards and consumed-batch receipts.
- [Paired driver](../../../../scripts/run_one2one_background_r95.py): source/data checks, trial, two fresh arms, backup compatibility, dual-head scoring and replay/return verification.
- [Notebook builder](../../../../scripts/build_one2one_background_r95_notebook.py): four code cells pinned to an immutable implementation commit.
- [Focused tests](../../../../tests/test_one2one_background_r95.py): scalar gradients, actual-mask routing and rejection of the old mixture or altered foreground objective.

The receipt's generic `focal_beta` remains two because it describes the preserved foreground/QFL comparison. `selected_background_focal_beta` identifies the actual background route. Inherited `modulation_min/max/mean` describe the QFL comparison, not the selected candidate exponent-one background factor; use the explicitly named selected/exponent-one numerators for that objective.

## Validation scope

Prepublication local preparation used Python 3.12.14, Torch 2.15.0+cpu, TorchVision 0.29.2+cpu, Ultralytics 8.4.182, NumPy 2.4.6, OpenCV 5.0.0.93 and Pillow 13.0.0. The pinned native source hashes matched. Three focused tests passed. Full input staging and both real loaders passed, and a bounded native CPU guard checked mixed real photographs, an empty batch, class weights, missing-corner invariance and the changed classification derivatives. The new baseline matched existing QFL gradients for 498 parameter tensors. These checks made zero optimizer updates and do not estimate accuracy.

The local loader receipt's `source` records the PR169 parent commit because the R95 files were still uncommitted at preparation time. Its staging and source-file hashes bind that local run. Published-source validation will be recorded separately in `notebook-delivery-validation.json`; prepublication work is not presented as execution of the final notebook or the Colab Drive cell.

The [package fixture](package-fixture-check.json) roundtripped six evidence parts under a synthetic 8 KiB limit, accepted a compatible rerun, and rejected missing/reordered/corrupt parts and a wrong reconstructed model hash. The production limit remains 20 MiB. Saved PR168 predictions also replayed through the R95 scorer without changing previous results; the new protection groups add identity reporting only.

**GPU trial, paired training and final-candidate recognition evaluation remain unexecuted.** These are required gates in the delivered notebook. CPU correctness, source checks and packaging checks cannot establish a recognition benefit.
