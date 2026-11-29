# Size, brightness and box extent: completed diagnostic

## What this adds

The [completed CPU analysis](evidence/size-brightness-r78/findings.md) measures the original photographs and joins the same reference regions to all four seed × arm outputs. It adds no model, preprocessing stage or label change. The source is [analyze_size_brightness_r78.py](../../scripts/analyze_size_brightness_r78.py).

The new result is more specific than “small or dark objects are missed.” All four models detect every two-corner front, including all six complete fronts in the thinnest occupied height band. Missed one-corner fronts are somewhat darker within comparable photographs, but zero-corner fronts do not show the same relationship. Height and ring-contrast differences do not consistently retain their pooled direction after photograph controls.

The repeated width error is clearer. Across the four runs, 27–34 nonduplicate extra outputs have their greatest overlap with a one-corner reference. Their median predicted/reference width is 1.95–1.97, while matched outputs associated with that group have median ratios 1.02–1.04. This association describes visible-front extent and does not identify a training assignment or prove the physical ownership of an unmatched box.

## Measurement choices

The fixed protocol reuses historical height bands and records continuous width, height, area and aspect ratio. All measurements use original 1280 by 720 pixels. Reference boxes support missed-versus-detected comparisons. Prediction boxes support separate matched, duplicate and other-extra descriptions. An incorrectly wide box can include additional material, so its brightness cannot be substituted for the brightness of the corresponding reference region.

Encoded brightness is a declared weighted RGB proxy, summarized by its region median. It is not physical illumination. The analysis also records within-box percentile spread and signed/absolute differences to a five-pixel surrounding ring. Boxes and rings can include lettering, reflections, neighbouring cassettes, a gripper or background. No material mask or exposure calibration is inferred.

Known-corner count is an annotation-availability measure. It does not estimate an occlusion percentage. Comparisons within photograph × known-corner blocks use only blocks containing both a miss and a detection. They give each such block one median contrast, rather than pretending that every cassette supplies an independent lighting condition. Only four or five photographs contribute to the one-corner brightness comparison per run.

An independent review identified stored normalized coordinates extremely close to the fixed 16/32-pixel height boundaries. A separately labelled, audit-triggered numerical sensitivity snaps only values within 0.00001 pixels of those boundaries. It changes 11 band memberships, including five partial fronts. The primary protocol and continuous measurements are unchanged. The thinnest one-corner band's missed fractions remain at least one-half, and all six thin complete fronts remain detected. These bands are descriptive groups, not physically meaningful discontinuities.

## What the literature contributes

1. **Hoiem, Chodpathumwan and Dai, ECCV 2012.** [Diagnosing Error in Object Detectors](https://dhoiem.cs.illinois.edu/publications/eccv2012_detanalysis_derek.pdf) separates object attributes and false-positive types. It supports this diagnostic structure. Its detector-specific findings do not establish why cassette fronts fail.
2. **W3C.** The [relative-luminance definition](https://www.w3.org/WAI/WCAG21/Understanding/relative-luminance.html) distinguishes encoded RGB channels from linearized values. This helps keep the brightness measurement physically honest. Neither image statistic is a lux measurement.
3. **Michaelis et al., arXiv 1907.07484v2.** [Benchmarking Robustness in Object Detection](https://arxiv.org/html/1907.07484v2) compares clean and deliberately altered inputs. We borrow the controlled-comparison principle for a small intensity probe, without reproducing that benchmark or using its evaluation corruptions as a training toolbox.

The sources are verified primary works. Their complete metadata, supported claims and transfer limits are recorded as references 24–26 in [the bibliography](bibliography-fyp-i.json). Prior [CLAHE and scale experiments](r53-results.md) remain completed adverse comparisons, not untried recommendations.

## Next experiment and simplicity

The [prepared intensity probe](intensity-probe-r78.md) asks whether a fixed digital pixel-value change alters the measured failures. It retains all four checkpoints, gains of 0.8, 1.0 and 1.2, the same full images, original/reflected views and all established scoring rules. Identity controls must pass before treatment deltas are interpreted. There is no new training and no automatic deployment change.

This probe answers the brightness-sensitivity question. The stable width discrepancy continues to motivate investigation of visible-front box learning. A later training experiment should change one existing mechanism with a specific purpose and preserve both partial-front detection and corner outcomes. The current recipe already includes HSV value augmentation at 0.2, so “add brightness augmentation” would misdescribe the baseline.

## Evidence and limitations

The [summary](evidence/size-brightness-r78/summary.json), [reference cases](evidence/size-brightness-r78/reference-cases.csv), [prediction cases](evidence/size-brightness-r78/prediction-cases.csv) and [within-photograph comparisons](evidence/size-brightness-r78/within-image-contrasts.csv) retain all values. The [validation](evidence/size-brightness-r78/validation.json) binds source, protocol, photographs, reference labels and output files. The independent verifier checks pixel membership and quantiles separately from the producer.

![Partial-front size and brightness](evidence/size-brightness-r78/partial-fronts.png)

Each point is one reference front. Colour counts the number of the four saved models that miss it. Brightness rank is within photograph and known-corner group. A singleton group has rank 0.5 and supplies no ordering information. The same 75 partial fronts are reused across models, so four runs are not four independent photograph sets. The analysis is retrospective and descriptive, with no optimized cutoffs, p-values or generalization claim.
