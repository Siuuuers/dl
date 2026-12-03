# R115 evidence: model diagnostics and cropped error review

3 December 2026, Asia/Hong_Kong. Read the [research synthesis](../../research-model-diagnostics-r115.md) for the decisions and their limits.

## Review the current errors

The [five-page PDF](cropped-review/missed-extras-cropped-review-r115.pdf) covers every current candidate miss and extra, with matching original-pixel reference/prediction crops. Its [reading guide](cropped-review/README.md), [case manifest](cropped-review/case-manifest.json), [generator checks](cropped-review/quality-review.json) and [root all-page review](cropped-review/root-review.json) retain content and layout verification. The PDF describes the current hard-NMS candidate, not either experimental suppression variant.

## Completed fixed suppression comparisons

The [protocol](postprocess-protocol.json) fixes Gaussian Soft-NMS sigma 0.5 and DIoU-NMS epsilon 0.50 before outcome calculation. The original pools, score gate, images, labels, matching and corner rules remain fixed. Baseline reproduction is exact for both returned checkpoints.

| Checkpoint | Current misses/duplicates/other extras | Gaussian Soft-NMS | DIoU-NMS |
| --- | ---: | ---: | ---: |
| Fresh paired control | 11/3/18 | 13/0/13 | 11/4/18 |
| Corrected-label candidate | 10/0/15 | 12/0/10 | 10/2/16 |

Neither condition recovers a front. Soft-NMS trades fewer extras for more misses. DIoU adds extras without reducing misses. Complete-pair counts at 5 and 10 pixels remain unchanged, while endpoint availability changes under Soft-NMS. No rule is promoted.

- [Full summary](postprocess-summary.json) retains measurements, gained/lost references and the image-8 suppression pair.
- [Compressed details](postprocess-details.json.gz) retain all predictions, native anchor IDs, score updates, suppressed-by records and reference-level cases.
- [Independent review](postprocess-independent-review.md) and its [machine-readable receipt](postprocess-independent-review.json) verify every output and event with a separately implemented scalar algorithm and prior independent matching arithmetic.
- [Production replay](../../../../scripts/probe_postprocessing_r115.py) and [independent checker](../../../../scripts/review_postprocessing_r115.py) are the executed sources.

The root execution uses 40 baseline and 80 alternative image scores. Independent verification uses another 40 and 80, with no additional settings. Both use zero detector loads, model forwards, gradients or training updates. Counting each verification execution separately avoids presenting a repeat as the original runtime.

## Completed native assignment comparison

The [assignment guide](assignment/README.md) explains the separately frozen native-pose versus exactly-one-known-corner CIoU comparison. It uses all 19,320 saved anchors in each image, all 666 references and both checkpoints. The full budget is 80 native plus 80 NumPy assignment calls, with zero detector loads, forwards, autograd calls or optimizer updates. Native source/input conversion, foreground identities, owners and final masks pass the declared gates.

- [Protocol](assignment/protocol.json), [cohort](assignment/cohort.json), [freeze record](assignment/freeze.json) and [baseline gate](assignment/baseline-parity.json) precede execution.
- [Results](assignment/results.json), [native arrays](assignment/assignment-arrays.npz), [all 2,664 reference/role/condition rows](assignment/all-reference-assignments.json.gz) and [fixed highlights](assignment/highlighted-probes.json.gz) retain the measurements.
- [Static source review](assignment/static-review.md), [independent retained-array review](assignment/saved-array-review.md) and [review receipt](assignment/saved-array-review.json) preserve separate review scope.
- [Native runner](../../../../scripts/run_assignment_quality_r115.py), [NumPy assignment](../../../../scripts/numpy_quality_r115.py) and [saved-array checker](../../../../scripts/review_saved_assignment_r115.py) are the reviewed sources.

Every reference receives one positive. The candidate's thirteen changed one-corner assignments all have better box IoU, including one eligibility gain, but eleven are already detected fronts and the newly selected proposals have lower existing scores. No prediction changes or recognition gain occurs. The image-8 suppression competitors are both unassigned while another below-cutoff proposal receives the positive. All fifteen final extras are unassigned, as are 25 correct final matches. Assignment background cannot be treated as physical background or a safe output filter.

## Primary literature and prior experiments

The [literature note](literature-note.md) separates the original recommendations from the subsequent suppression outcome. Its [source ledger](sources.json) identifies the checked primary papers and their bounded roles. The [prior-work table](prior-work.md) includes the project's older linear Soft-NMS tests, crops, resolution, contrast, loss, assignment and normalization experiments. No historical checkpoint is silently substituted for the current fresh control.

## Optional reproduction

Recover the R113 evidence archive from [PR191](https://github.com/Siuuuers/dl/pull/191) at `b8afadf45667d936866471ad812a8bdc502f7b69`, using the [R114 recovery and verification instructions](../training-label-return-r114/README.md). Run from the repository root with explicit paths and a fresh output directory:

```bash
python scripts/probe_postprocessing_r115.py \
  --repo /absolute/path/to/repository \
  --evidence /absolute/path/to/recovered-r113-evidence \
  --output /absolute/path/to/new-postprocess-output

python scripts/review_postprocessing_r115.py \
  --repo /absolute/path/to/repository \
  --evidence /absolute/path/to/recovered-r113-evidence \
  --analysis /absolute/path/to/new-postprocess-output \
  --output /absolute/path/to/new-independent-review
```

The replay uses the hash-pinned existing scorer and returned native predictions. The independent checker uses Python's standard library. See the separate [PDF reproduction guide](cropped-review/README.md) for original photograph and rendering requirements. Reproduction is optional, not another required GPU experiment.

No trained model, annotation, application default or source-bound R100 manuscript changes in this evidence package.
