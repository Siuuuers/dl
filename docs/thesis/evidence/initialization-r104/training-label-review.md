# R104 bounded review of the current training labels

**Follow-up, 3 December 2026:** the user has now adjudicated both held cases. R009 in image 41 is a separate front with a tighter right extent at the gripper's inner aperture. R007 in image 114 is the retained R008 cassette's cap. The [R113 review and export](../../research-training-labels-r113.md) apply the supported nominal boundaries and preserve all retained corners. The [new paired experiment](../training-labels-r113/README.md) compares these two corrected TRAIN files with the exact historical labels. The original 1 December review below is preserved as the pre-adjudication record, and the completed R104 initialization pair remains unchanged.

Completed 1 December 2026, Asia/Hong_Kong. **Ten training rows in six photographs were reviewed against the original pixels. Eight have no supported amendment from this pass. Two need instance-ownership adjudication. No label is changed or exported.** The initialization comparison should use the same current labels in both arms.

This is a directed agent review, not independent human consensus, an exhaustive audit of 3999 fronts or a label-error prevalence estimate. Its purpose is to identify a concrete next annotation question without mixing a supervision change into the initialization experiment.

## Source and selection

The actual PR175 staging manifest, SHA-256 `e99320d759cebea32d7be25b5efe07fb3b4c9b91012dbbec72cc10272d00f959`, binds the reviewed **142-photo, 3999-front training cohort**. It has 137 rows with zero known corners, 465 with one and 3397 with two. All 142 training-label files were read and hash-verified for geometric selection. Six selected original PNGs were retrieved from immutable input commit `ea4ac955f2dfaf1add24c243599715f802eb41a7` and verified against their staged image hashes. These are training photographs, separate from the 20 development photographs amended in R101/R102.

Selection was fixed before opening the photographs, without model predictions, confidence scores or recognition outcomes:

1. The shortest partial box, followed by the next-shortest partial box in a different photograph.
2. The largest-area interior partial box and the largest-area zero-corner box.
3. The nearest complete-corner box in the same photograph for each of those four targets, using box-centre distance. These are geometric comparison cases, not verified model hits.
4. Two complete-corner interior boxes with shorter side above 16 pixels, selected by deterministic SHA-256 ordering under the literal seed text `r104-unflagged-104`, in two additional photographs.

The [selection record](training-review-selection.json) includes exact source rows, boxes, points, image/label hashes and crop coordinates. Six full originals and the ten [raw crops](training-review-originals.png) were inspected first. Original-pixel observations were recorded before generating the [current-label overlays](training-review-labels.png). The five supplementary photographs were included in the geometry inventory but were not selected for visual review. Viewing full photographs for context is not a claim of exhaustive reannotation.

## Two priority questions

![Unmarked crops beside current labels for the two ownership questions](training-label-review-priorities.png)

**Figure R104.L1.** Current training labels only. Orange identifies the questioned row and blue the nearby complete-corner row. Both panels in each pair use the same source pixels. No predicted boxes or proposed amendments appear. A rectangular overlap alone does not establish a duplicate.

### `new_000041/R009`: establish the independently owned front first

The current box is approximately **[618, 419, 781, 474]** in original pixels, with both corners unavailable. Its upper region overlaps material near the slanted lower edge of R008. Much of the remainder is covered by the gripper. The original crop does not securely establish a second front with its own visible extent in this region. The gripper aperture and narrow side fragments require an explicit ownership judgment.

This is the highest-priority **instance-level correction candidate**. The adjudication question is whether visible material independently supports R009, and, if it does, which extrema belong to that front. This pass does not certify the row as background, a duplicate, or wholly hidden. Accordingly, it proposes no deletion and invents no corrected coordinates. The supported R008 front remains unchanged.

### `new_000114/R007`: determine whether the top strip is a separate front

This approximately **177.76 by 4.43 pixel** box lies at the top image boundary and has no known lower corners. The separation and right termination of a distinct upper front are not securely established in the original crop. The neighbouring broad R008 front has a slanted lower contour and two visible lower junctions.

The unresolved issue is ownership, not a minimum size rule. A thin identifiable front can be a valid target. Conversely, an uncertain strip should not acquire invented extent simply to make its box larger. Preserve the existing row in the controlled initializer pair while holding any deletion or boundary change for adjudication.

## All ten case decisions

| Training row | Observation and bounded decision |
| --- | --- |
| `new_000114/R007` | Hold ownership question described above. No deletion or padding. |
| `new_000114/R008` | Visible broad front and two lower points broadly agree with the current row. No supported amendment. |
| `new_000023/R032` | A left-side step and narrow band below the previous front support a distinct bottom-clipped front. Keep it despite its approximately 5.2-pixel height. Both lower corners remain unavailable. |
| `new_000023/R009` | Broad visible front above exposed rack, with two locatable lower junctions. Soft edge/shadow detail does not establish a defensible new nominal boundary in this pass. |
| `new_000014/R012` | Its stepped frontal rim supports the upper extent. The left lower junction is visible and the right lower junction is interrupted by the gripper. Preserve one known corner and one unavailable corner. |
| `new_000014/R017` | Both points follow the slanted lower contour. Different corner heights are physically plausible and do not need horizontal snapping. |
| `new_000041/R009` | Hold ownership question described above. No certified false-label conclusion or deletion. |
| `new_000041/R008` | The visible central front and two lower junctions support this row. Do not count the same material twice merely because rectangles overlap. |
| `new_000075/R008` | The darker frontal ledge is continuous with the cassette front. Brightness alone would risk excluding shaded cassette material. No supported edit. |
| `new_000024/R002` | The stepped frontal lip, lower contour and two corner junctions are visible. The nearby rack remains outside the frontal extent. No supported edit. |

The [machine-readable review](training-label-review.json) preserves original and after-overlay observations separately, with the immutable row text. No numerical improvement is inferred from this review.

## Which annotation changes would be useful?

The existing [visible-front definition](../../../annotation-definition.md) already covers the useful correction types: confirmed wrong object ownership, a box extending beyond visible material, a box cutting off the object's own frontal rim, a point placed on a shadow or gripper rather than the actual corner, and an unavailable corner assigned an invented coordinate. Such errors should be corrected when the original image supports the decision. Small size, a detector miss, rectangle overlap or a dark pixel value is insufficient on its own.

These two held cases should first receive independent instance-level adjudication using the originals. If a corrected label set is accepted, preserve a versioned change manifest and compare that supervision separately under one fixed initializer. Do not combine the label amendments with the supplied-versus-generic initialization treatment, because the resulting difference would have two causes.

The current parser has no per-instance ignore field. Deleting an uncertain row does not encode ignore. A later policy change would need its own explicit training/evaluation implementation. For the present controlled experiment, preserving the shared legacy labels and disclosing the two open judgments is consistent with the existing policy.

## Reproduction and limits

From the repository root, use the verified extracted PR175 return and a directory containing the six original PNGs:

```bash
python docs/thesis/evidence/initialization-r104/review_training_labels_r104.py \
  --return-root /path/to/pr175-return \
  --image-root /path/to/training-images \
  --phase raw
```

Inspect the raw image evidence, then run the same command with `--phase overlay` or `--phase priorities`. The helper verifies the 142 label hashes and selected image hashes, reproduces the geometry-only sample and renders coordinate overlays. It does not write annotation files or run a model. The visual judgments remain reviewer assessments, not outputs of a geometry classifier. All three final PNGs were individually inspected for legible, unclipped axes/captions and correct source-coordinate overlays.

The review's outcome is **zero accepted field edits, zero additions, zero deletions and two ownership questions**. It does not certify the other 3989 unreviewed rows or estimate how common either issue is. It supplies a focused review queue while allowing the separately controlled training experiment to proceed.
