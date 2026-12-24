# R132: traced annotations and reviewed real-front working copies

24 December 2026, Asia/Hong_Kong.

## Outcome

The user's cyan example is now source-bound: it is **our saved-annotation review of TRAIN `new_000080`, row 8**, in the R130 C01 proposed asset. The crossing cyan line belongs to the neighbouring row 12 box. Row 8 is one front, and its annotation is unchanged. The R131 pending-source/possible-split interpretation is superseded; no further explanation of the physical cassette shape is required.

The fixed six-photo R131 batch now has a complete first review of **225 source rows** and concrete working label files. The proposal retains **224 rows**, including unresolved rows, with **169 retained rows amended** and one duplicate row removed. Three falsely visible corners on the gripper become unknown. These are assistant-reviewed proposals under the adopted visible-front policy, not human-adjudicated ground truth or a measured model improvement. The current TRAIN and DEV datasets are unchanged.

The existing annotation editor now accepts the actual JPEG originals and an explicit `review` workspace. A standalone original/source/working-copy report and a review ZIP make the corrections inspectable and editable. The source images and labels remain authenticated to the fixed upstream revision; the ZIP assigns no training split.

## 1. Resolve the cyan example from its source

The [trace and verifier](evidence/shape-trace-r132/README.md) match the marked JPEG to `C01-proposed-review.png`. The original photograph is `new_000080`; its saved R113 row-8 box is approximately `[709.37, 312.72, 852.84, 370.04]` in original pixels. Its physical lower corners are approximately `(710.37,345.43)` and `(852.84,365.14)`. Row 12's upper rectangle edge is at y349.99, so it crosses the lower part of row 8's envelope.

The renderer draws saved boxes in cyan and known points in green. These marks are not detector predictions or confidence estimates. C01 changes only rows 11 and 12; row 8 is unchanged. A fixed post-hoc registration distinguishes the proposed asset from the original review in 8,578 non-orange pixels where their contents differ: normalized RGB mean absolute error is 0.0198 versus 0.1750. These descriptive values are not identification probabilities. The exact screenshot container or PDF page remains unverified.

The example illustrates the existing target contract: a sloping physical face, its axis-aligned envelope, and its two lower physical junctions are different geometric objects. Adjacent envelopes can overlap. A box can contain some rack, neighbour or gripper internally while its extrema are still supported by the target. Disconnected visible pieces of one front must not be split just to remove an occluder from the rectangle.

C01 remains excluded from recognition training. This trace corrects the interpretation of the review image; it changes no accepted annotation and establishes no synthetic-training benefit.

## 2. The six-photo review and its actual coverage

The [row ledger](evidence/real-review-r132/review-ledger.json) records every immutable source row, before/after text, output-row mapping, decision and unresolved case. [Source and candidate TXT files](evidence/real-review-r132/README.md) allow exact replay. Primary reviewers inspected every source-row crop and each complete original for omissions and duplicate identities. Independent checks focused on changed corners, gripper boundaries, clipping and disputed ownership; this was not a blinded human repeatability study.

| Photograph | Source rows | Working rows | Amended retained rows | Whole-photo disposition |
| --- | ---: | ---: | ---: | --- |
| `frame_0035` | 43 | 43 | 2 | Complete candidate |
| `frame_0107` | 43 | 43 | 36 | Complete candidate |
| `frame_0166` | 32 | 32 | 32 | Complete candidate |
| `frame_0223` | 37 | 37 | 34 | Held: source rows 35–37 |
| `frame_0287` | 40 | 39 | 38 | Held: source row 39; source 40 removed as a duplicate |
| `frame_0356` | 30 | 30 | 27 | Held: source row 24's material ownership |

The three complete candidates contain **118 fronts: 115 with two known corners, two with one and one with neither**. Thus this screen does not yet supply a large qualified bank of difficult partial appearances. Most incomplete-corner opportunities are in the three held photographs. A complete candidate is ready for a separately specified data release; none is silently added to the existing 142-image TRAIN cohort by this review.

The six images were unused upstream photographs, not inputs to the current checkpoint. Errors found in their source annotations therefore **do not explain the current seven misses or nineteen extras**. Correcting them improves the proposed future supervision; only a later controlled training comparison can measure recognition effects.

### Concrete corrections

- `frame_0035`, rows 42/43: lower limits move to nominal y638/y639, excluding gripper/rack extrema while preserving the two independently unavailable corners.
- `frame_0107`: source boxes often include neighbouring frontal material or rack, particularly in the lower stack. The proposals retain each front's gray wall and owned rim. Row 41's lower turn remains visible above the rack rod; it is not automatically changed to missing.
- `frame_0166`: row 31 regains visible upper frontal material cut off by its source box. The clipped row 32 remains present with both corners unknown. Five misplaced point coordinates move to observed lower junctions; no hidden corner is reconstructed.
- `frame_0223`: row 9's right point was inside the front, while rows 27/30's left points were on rack material. Their visible junctions are corrected. Row 32's left point and row 33's right point lie on the gripper and become `0 0 0`; their visible front fragments remain.
- `frame_0287`: row 34's right point also lies on the gripper and becomes unknown. Source row 40 duplicates the lower frontal band already represented by row 37; it is removed with the original row identity retained in the ledger. Source row 39 stays unresolved.
- `frame_0356`: rows 28/29 shrink only where their extrema were on the jaw. Row 30 expands rightward to include an owned gray frontal wall beyond its covered lower corner. Its missing point remains missing. This is not a uniform shrinking rule.

Across the working files, known corners change from 422 to 419. The three removed known flags are independent of eighteen observed-coordinate corrections. Ordinary soft boundaries receive nominal pixel estimates, usually with roughly two pixels of stated uncertainty. Those estimates are not a measured inter-annotator standard deviation, a validation tolerance or a reason to snap all boxes to corner Y coordinates.

### Specific unresolved material

`frame_0223` rows 35–37 involve bottom-clipped fragments and a narrow region between the jaws. Some visible material is clear, but the separation of a tiny new front from an existing rim, and part of the frontal-versus-receding-surface boundary, is unresolved. The clear row 31–34 corrections remain in the working copy.

`frame_0287` row 39 is a roughly one-to-two-pixel transition below row 36 at the image edge. It may be a distinct clipped front or the previous front's lower rim/blur. It remains a held proposal rather than being certified as either a positive target or background.

`frame_0356` row 24 has a plausible disconnected gray/blue piece near x583–588, y626–632. A proposed large left-bound shrink to x638 was withdrawn after independent review: the small piece may belong to this front. Its source left/top bounds remain provisional, and its clear right/bottom corrections remain. This is the same reason the cyan example cannot be resolved by removing all overlap.

A bounded [context check](evidence/real-review-r132/context-check.json) authenticated and inspected exactly two nearest available filename neighbours, `frame_0355` and `frame_0357`. The former shows a front with visible portions on both sides of a jaw, supporting the disconnected-piece possibility. Neither assigns the few disputed `0356` pixels uniquely. Filename adjacency is not proven temporal continuity; no coordinates, corners or hidden extent were transferred. The fixed six-image treatment sample is unchanged.

These holds apply to whole photographs for future training. Deleting unresolved occupied rows while retaining the rest of a photograph would silently teach those regions as background. The original twelve R130 holds are separate and unchanged. No new blanket requirement for user approval is introduced; the holds name specific competing material interpretations.

## 3. A useful software change in the existing editor

The [cassette labeler](../../tools/cassette_labeler/README.md) already provides point and box editing, original-only inspection, canonical unknown slots, Undo and strict geometric validation. R52 also already supplies geometry-review cues. R132 extends this existing path instead of adding another annotation framework.

The editor now opens `.png`, `.jpg` and `.jpeg` originals directly, including case-insensitive extensions. The explicit `images/review` and `labels/review` layout keeps unassigned working files separate from existing TRAIN/VAL data. Same-stem extension or case collisions fail before loading an image or writing a label. A rejected second folder leaves the existing working copy available. Saving a label never rewrites the image.

The [bounded packer](../../tools/cassette_labeler/pack_review_r132.py) verifies all six original-image/source-label hashes, candidate geometry and candidate/ledger counts and hashes. It includes exact original JPEGs, raw source TXT, proposed working TXT, the editor, the ledger and a payload manifest. The read-only HTML report is for inspection; desktop folder access is used for editing. Saving a review file is not dataset admission.

The 26 interaction/schema checks completed, including JPEG loading/saving and both initial/replacement-folder collision cases. The separate historical 157-label corpus fixture was interrupted during sparse-object fetching and is not counted as a pass. The six actual candidate files receive their own full parser, geometry, source-binding and operation-replay checks. Native browser folder permissions and browser rendering were not exercised in this runtime; that limitation does not affect the byte-level or geometry checks.

## 4. What this says about model knowledge and certainty

The useful hypothesis remains that consistent visible-front supervision and better appearance coverage can improve discrimination. Our recognition of the physical cassette does not automatically change a trained detector's parameters. The amended files must enter a defined training treatment, and the returned model must be measured at the same operating point.

[ObjectLab](https://arxiv.org/abs/2309.00832) motivates diagnosing overlooked, misplaced and misclassified detection labels and prioritizing review. This work applies original-image review and existing mechanical checks; it does not implement ObjectLab's prediction scoring or claim an ObjectLab replication. A model overlay can identify a review question but cannot adjudicate physical ownership by itself.

[Generalized Focal Loss](https://arxiv.org/abs/2006.04388) combines classification and localization-quality representation. The project's existing QFL path has already been investigated in R106/R116/R120; its learned score is not a calibrated probability of cassette presence. Raising scores alone is not evidence of more reliable recognition. R129's tested score relaxation recovers five fronts at the cost of 82 additional extras, and its size analysis does not justify a full-size gate.

The next model experiment should therefore use one explicitly frozen, qualified data treatment, with unchanged architecture, loss, zero-added-rotation recipe, inference and checkpoint rule. Its image presentations, minibatches and optimizer-update indices must be declared. Adding photographs while keeping the epoch number does not preserve compute or old-image exposure. A native transformed-target pilot is still needed before a long run.

The three currently complete candidates offer only three incomplete-corner instances, so a result from adding them would principally test this small real-context/labelled-data addition. It must not be described as a decisive test of a broad gripper-occlusion curriculum. The held working copies and precise crop questions identify what additional review or clearer original evidence would make that narrower hypothesis stronger. No further threshold/size/assignment replay is needed to make this decision.

R132 performs no model forward, optimizer update or native training-loader run and creates no training notebook. The primary development outcome remains the existing misses/total-extras vector, with corner tradeoffs and recording/initializer exposure retained. The source-bound R100 manuscript remains its separately validated historical edition.
