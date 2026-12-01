# R100: geometry and training representation of historical recognition errors

## Scope

This is a descriptive audit of the **historical main QFL one-to-one checkpoint**, using the corrected R73 visible-front reference and unchanged R92/R97 saved outcomes. It is separate from the fresh reference and candidate endpoints returned in PR175. It uses annotation coordinates, corner-availability flags and recorded predictions; it performs **no image inference, training, threshold search or visual appearance judgement**.

The profile verifies all 20 R73 label hashes and all 142 training-label hashes against the saved manifests. Image dimensions are taken from source manifests whose image identities agree with the training/evaluation staging records. All images in these records are 1280 by 720 pixels. It reconstructs every missed front's coordinates and replays each other extra's greatest reference IoU. The historical inventory remains 658 fronts, 637 detected, 21 misses, 1 duplicate and 27 other extras. No target is excluded from official evaluation.

Files:

- [`summary.json`](summary.json): group denominators, geometry distributions, training support, limitations and input hashes.
- [`cases.json.gz`](cases.json.gz): all 658 reference fronts and 27 other extras, with geometry and historical outcomes.
- [`training-geometry.json.gz`](training-geometry.json.gz): the 3999 training annotations and their coordinate-derived features.
- [`profile_cassette_geometry_r100.py`](../../../../scripts/profile_cassette_geometry_r100.py): standalone standard-library reproduction script.

## Small size is associated with errors, but does not explain all remaining misses

All 583 fronts with two annotated lower corners are detected. The 75 fronts with fewer than two annotated corners contain all 21 misses, but 54 are detected. Here "partial" abbreviates this annotation-availability group; it is not a measured occlusion fraction.

| Descriptive partial-front slice | Detected / fronts | Missed | Detection fraction |
|---|---:|---:|---:|
| All partial fronts | 54 / 75 | 21 | 72.0% |
| Short side at most 16 px | 4 / 11 | 7 | 36.4% |
| Short side above 16 px | 50 / 64 | 14 | 78.1% |
| Area at most 1024 px² | 13 / 25 | 12 | 52.0% |
| Area above 1024 px² | 41 / 50 | 9 | 82.0% |
| Box within 1 px of an image boundary | 6 / 11 | 5 | 54.5% |
| Box farther than 1 px from all boundaries | 48 / 64 | 16 | 75.0% |

These slices overlap and must not be added together. The thresholds provide readable scale descriptions; they were not optimized to separate successful and failed cases. Rounding tolerance accounts for decimal label serialization. Border proximity describes the labelled rectangle, not a visually established truncation mechanism.

Setting the 11 fronts with a short side at most 16 pixels aside **for a diagnostic viewing pass** still leaves 14 misses among 64 partial fronts. All 14 have an eligible raw box but fail the score gate. Their proximate rejection stage does not by itself identify the training cause, nor does a geometrically eligible raw box prove adequate image information.

Missing fronts have median reference area 874 px², versus 1792 px² for detected partial fronts. The ranges overlap substantially. The smallest detected partial front is about 336 px², while the largest missed partial front is 4608 px². A universal statement that all remaining errors lack sufficient pixels is unsupported.

The zero-corner group is detected in 13/18 cases (72.2%); the one-corner group in 41/57 (71.9%). The difference between these two groups is negligible in this small descriptive sample. The much larger complete/partial contrast should not be rephrased as a causal effect of corner count.

## Concrete cases for visual investigation

| Reference | Labelled extent | Highest raw box IoU | Highest eligible score | Useful question |
|---|---:|---:|---:|---|
| `new_000010/R032` | 128 × 36 px | 0.732 | 0.0443 | Why is a comparatively large interior partial front scored so weakly? |
| `new_000008/R033` | 50 × 45.56 px | 0.930 | 0.0615 | What differs from correctly detected partial fronts at the same right image boundary? |
| `new_000008/R034` | 66 × 41 px | 0.896 | 0.1225 | Does the failure repeat along the clipped rightmost column? |
| `new_000008/R001` | 217.5 × 10 px | 0.886 | 0.1115 | A thin top strip has an overly tall, higher-scoring assigned box; is visible extent confused with a fuller front? |

The last case illustrates why area alone is insufficient: its reference area exceeds 2000 px² despite being only 10 pixels high. Its assigned positive has score 0.610, ordinary box IoU 0.402 and native mixed-quality target 0.650. The original objective asks that assigned score to rise even though the selected box fails the evaluation overlap criterion. Other lower-score boxes fit the reference adequately. This is an observed target/extent mismatch in that checkpoint, not proof that a new target would improve training.

Each missed front has up to three detected partial comparators in `cases.json.gz`. They have the same known-corner count and come from the same photograph when available; selection then uses distance in log width and log height. Border flags are included but not matched. These comparators support a visual audit, not a randomized causal contrast. For example, missed `new_000010/R032` can be viewed alongside detected `R014` (149 × 33 px) and `R013` (162.5 × 32 px) in the same photograph, all with zero annotated corners.

## Many other extras have incorrect extent near partial fronts

Of 27 other extras, 24 have positive overlap with a reference. Among those 24, the greatest-overlap reference has incomplete corner annotations in 22 cases and two known corners in 2 cases. The remaining 3 outputs overlap no reference; their all-zero overlap tie is explicitly not assigned to an arbitrary row.

Among the 22 partial-associated extras:

- Median predicted/reference width ratio is **1.85**; 14 have width more than 1.5 times the reference width.
- Median height ratio is **1.32**.
- 10 are associated with a missed reference; 12 with a detected reference.

Thus "other extra" is not synonymous with a detection of an unrelated background object. Some are inaccurate extents near an annotated cassette that either cause a coupled miss or accompany an existing correct match. The data here establish coordinates and overlap, not whether the excess pixels depict rack, gripper, neighbouring cassette or another material; that requires viewing the original images.

This finding motivates separate review columns for the reference's visible extent and the predicted extent, rather than one undifferentiated false-positive count. A review should also retain the three no-overlap cases as a separate group.

## Training representation exists, while some subgroups are sparse

The current 142-photo training cohort contains 3999 annotated fronts: 3397 with two known corners, 465 with one and 137 with neither. The **602 partial-front annotations occur in 93 photographs**. Original-photo counts are not independent capture-session counts or effective gradient exposure after augmentation.

| Training partial-front property | Annotations | Photographs containing them |
|---|---:|---:|
| One known corner | 465 | 91 |
| Zero known corners | 137 | 61 |
| Short side at most 16 px | 58 | 41 |
| Border within 1 px | 60 | 34 |

Partial fronts are 15.1% of training annotations and 11.4% of the development reference. Therefore, absence of partial-front training annotations is not an explanation for the whole group. Appearance, capture diversity, loss exposure and specific subtypes can still be insufficient.

For each development partial front, a deliberately coarse support count finds training labels with the same known-corner count and border flag and with width and height each within a factor of two. This is a geometry inventory, **not** a test of appearance coverage or information sufficiency. All 21 historical misses have at least some support under this definition, ranging from 2 to 267 annotations. Counts for the right-border `new_000008/R033` and `R034` are only 4 and 7; top-strip `new_000053/R022` has 2. Conversely, interior `new_000010/R032` has 43 coarse neighbours across 30 photographs, and `new_000090/R039` has 198 across 59 photographs.

The useful question is therefore which **visual subtype** is underrepresented or poorly learned, rather than whether every missed cassette has too little data.

## Reproduce

Use the checked PR175 return directory containing `staging.json`, `inputs/`, `references/` and `datasets/`. The script reads the existing R92/R97 historical evidence from this repository and writes only its requested output directory:

```bash
python scripts/profile_cassette_geometry_r100.py \
  --root . \
  --return-root /path/to/checked-pr175-return \
  --output docs/thesis/evidence/failure-profile-r100
```

No new recognition result, physical measurement, model improvement, annotation change or minimum-size exclusion is claimed. The same 20 development photographs support these summaries, so individual fronts must not be treated as independent experimental replicates.
