# R119: a fixed local-support gate does not improve the detector

4 December 2026, Asia/Hong_Kong. Research companion to the [temporal-support audit](research-temporal-support-r118.md). This is a development-only experiment using saved detector proposals and the existing twenty development photographs. The source-bound Word manuscript remains unchanged.

## Decision

Keep the current detector, beta-two QFL and inference settings. The fixed local-support gate retains all baseline detections but recovers no missed front and adds eight final extras. Its error vector is **10 misses, 2 duplicate extras and 21 other extras**, compared with the unchanged baseline's **10, 0 and 15**. This is an unsuccessful intervention, now preserved with its frozen protocol, raw point records, original scores and independent numerical review. It provides no reason to adopt temporal admission or start another threshold search.

The experiment implements the user's clarified output contract: earlier photographs may support an existing weak proposal in the current photograph, but outputs must come from current proposals. It never copies a previous box into the current image, fills hidden corners, or emits an estimate for a completely hidden cassette. That architectural restriction does not guarantee correct detections. The added extras demonstrate why output validity still needs measurement. The [user-confirmation record](evidence/local-support-r119/user-confirmation.json) retains the distinction.

The complete [summary](evidence/local-support-r119/summary.json), [protocol](evidence/local-support-r119/protocol.json), [execution receipt](evidence/local-support-r119/receipt.json), [independent review](evidence/local-support-r119/review/verification-receipt.json) and [scientific review](evidence/local-support-r119/scientific-review.md) support this decision. No detector load, detector forward, neural-network gradient computation, optimizer update or training run occurred.

## 1. The physical clarification changes the correspondence problem

The user confirmed that the camera is mounted on the gripper and that the gripper can catch and move a cassette relative to the rack. Consequently, a transform describing many rack pixels need not describe a handled cassette. A single global transform cannot be assumed to provide object correspondence for every visible front. This is a consequence of the confirmed mechanical arrangement, not evidence that a particular fragment in these photographs is the held object.

The test therefore considers two initial displacement hypotheses: zero displacement and the previously saved global affine estimate. Neither receives a physical label. Agreement with zero does not identify a grasped cassette, and agreement with the affine estimate does not identify the rack. A rigid grasp, the relevant surface, and physical identity between the compared patches have not been established. The global affine estimate is also not a verified rack-only transform.

Lucas and Kanade describe an iterative image-gradient registration method that benefits from approximate initial alignment [1]. Shi and Tomasi distinguish features that are suitable for tracking from arbitrary image texture, while explicitly discussing difficulties near depth boundaries and reflections [2]. These methods motivate a local appearance check. They do not turn a texture point into a verified cassette identifier. The feature points used here are also distinct from the two pose-corner slots in the annotation format.

Only a numerically preceding available photograph is considered. Sixteen current photographs have such an input, and four availability starts do not. Filename adjacency is an operational lookup rule, not a newly verified frame interval or recording boundary. No future image, recursive history or time-based motion estimate is used. The earlier recording-overlap and checkpoint-selection limits in [R117](research-recording-validation-r117.md) continue to apply.

## 2. One frozen experiment

The [candidate staging audit](evidence/local-support-r119/input-audit/README.md) reconstructs all 1,253 saved native one-to-one top-300 proposals with strict score greater than 0.10 across all twenty photographs. This includes 771 proposals above 0.25 and 482 weak proposals in the interval greater than 0.10 through 0.25. Six weak proposals have zero area and are preserved as invalid input records rather than silently disappearing from the audit. Scores are the detector's original output scores, not calibrated probabilities of physical identity.

The protocol was frozen at 17:26:11 Hong Kong time before the local tracking outcomes were computed. The earlier cutoff and global-affine results were already known. This is therefore a prospectively fixed configuration within an exploratory development study, not an untouched confirmatory evaluation. All current proposals are processed, rather than selecting only the named misses.

For each positive-area current box, Shi–Tomasi selection requests at most forty texture features, with quality level 0.01, minimum distance 3 pixels and block size 3. The tracking and correlation core is 9 by 9 pixels. A fixed two-pixel guard requires the integer envelope from floor of coordinate minus 6 to ceiling of coordinate plus 6 to lie within the current box and image. This conservative envelope accounts for more than the nominal patch centers. It cannot make a rectangular detector box a foreground segmentation mask, and it does not inspect every internal tracker iteration. An occluder, reflection or neighboring surface can still occupy pixels inside the rectangle.

Local Lucas–Kanade tracking uses a 9 by 9 window, no coarser pyramid levels, at most thirty iterations, epsilon 0.01 and minimum eigenvalue threshold 0.0001. Each source feature is attempted with zero and saved-affine initializations. The reverse zero hypothesis starts at the tracked previous point, not at the original source point. The reverse affine hypothesis applies the independently saved reverse transform to that tracked point. Thus the round-trip check is not initialized at its desired answer.

An attempted correspondence passes only when both tracking statuses succeed, coordinates are finite, returned endpoints have the required image guard, round-trip error is at most 1 pixel, and normalized cross-correlation of the two 9 by 9 grayscale patches is at least 0.8 with positive variance. Forward–backward error is a tracking-consistency diagnostic, and Kalal, Mikolajczyk and Matas describe its complementary use with appearance correlation [3]. Small round-trip error is not a proof of correct physical identity, especially where repeated texture admits a consistent wrong correspondence.

When both initializations pass but their previous-image endpoints differ by more than 2 pixels, the point is rejected as ambiguous. When both pass and agree, the zero-initialized result is selected. Otherwise the single passing result is used. Agreement is an operational selection rule, not evidence for a rigid grasp or a common motion field.

Only the unchanged final baseline detections above 0.25 in the previous photograph can supply support. A previous box qualifies when it contains the full guarded envelopes of at least two selected correspondences, with separation of at least 3 pixels both in the current and previous image. Exactly one qualifying previous box is required for a supported current proposal. Two individually accepted points do not establish a fitted rigid or affine transform. Uniqueness is assessed separately for each current proposal and does not prevent several current proposals from using the same previous box.

All native current proposals above 0.25 remain admitted. Supported positive-area weak proposals are added before the unchanged stable, score-ordered hard NMS with strict box IoU greater than 0.50. Every box, keypoint, class and score remains the original current prediction. There is no score boost, geometry warp or change in ranking among high-score proposals. A weak candidate can consequently remain suppressed by an unchanged stronger competitor.

The label-free support records and arrays were saved and hashed before the reference scorer was imported or reference labels were parsed. Reference bytes were authenticated earlier without using their contents for support selection. This separation prevents the extraction rule from using reference boxes as tracking regions or choosing previous owners from their truth status. It does not undo earlier development-set use in choosing the research question.

## 3. Results on the complete development cohort

All conditions use the current 666-front reference with 1,226 known corners, including 23 zero-known, 60 one-known and 583 two-known fronts. Duplicate extras are a subset of total extras. They must not be added to the total a second time.

| Fixed output condition | Misses | Duplicate extras | Other extras | Total extras | Final outputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current score above 0.25 | 10 | 0 | 15 | 15 | 671 |
| Fixed local support for weak current proposals | 10 | 2 | 21 | 23 | 679 |
| All positive-area current proposals above 0.10 | 4 | 7 | 125 | 132 | 794 |

The broad positive-area control recovers six fronts while adding 117 extras relative to baseline. The local gate is more selective than that broad control, but it loses all six recoveries and remains worse than the baseline on extras. It therefore does not provide a useful trade-off on this cohort. The broad control excludes the six zero-area outputs that raised the earlier raw cutoff reconstruction's other-extra count from 125 to 131. Neither that bookkeeping correction nor the narrower gate is a detector improvement.

The gate admits 46 weak proposals before NMS. Thirty-eight are suppressed, including 35 suppressed by native high-score proposals and three by other admitted weak proposals. The remaining eight are all extras: two duplicates and six other extras. There are no gained or lost reference matches, no removed baseline extras and no changes in the subtype of a baseline extra. The high-score final predictions and originally matched anchor identities are unchanged.

All baseline and local-gate corner outcomes also agree. They match 21 of 23 zero-known, 52 of 60 one-known and all 583 two-known fronts. Known-endpoint coverage stays at 1,213 of 1,226, and complete pairs remain 570 of 583 within 5 pixels and 583 of 583 within 10 pixels. These corner counts concern annotated availability. They are not a quantified distribution of physical occlusion. The gate must not be credited with pose improvement when its matched boxes and keypoints are identical.

### Why an unsupported proposal is not evidence of absence

The mutually exclusive support-status counts for the 482 weak proposals are:

| Recorded terminal status | Weak proposals |
| --- | ---: |
| No available preceding photograph | 68 |
| Zero-area current box | 6 |
| Empty guarded interior | 31 |
| No selected trackable features | 7 |
| No qualifying previous owner | 312 |
| More than one qualifying previous owner | 12 |
| Supported | 46 |

These categories describe this method's decision, not whether the physical cassette existed in a previous view. In particular, no qualifying owner can result from rejected correspondences, insufficient guarded containment, or the previous detector not producing a qualifying box. The support pool excludes previous weak detections and undetected objects by construction.

The separate feature-selection status counts are not interchangeable with this table. For example, 34 weak boxes have an empty guarded interior at feature selection, but three also lack a previous photograph and receive that earlier terminal reason. A narrow fragment can be a valid annotation while being ineligible for a 13-pixel guarded tracking envelope. Zero or one annotated corner also does not prohibit image texture features, and a successful feature selection does not imply an identified cassette corner.

### The six broad-control recoveries were not admitted

The saved support records explain the failure without treating it as proof that earlier evidence is absent:

| Current reference and useful proposal | Selected source features | Selected accepted correspondences | Recorded limitation |
| --- | ---: | ---: | --- |
| Image 8, R007, A14877 | 40 | 0 | No qualifying previous owner |
| Image 8, R033, A16959 | 40 | 0 | No qualifying previous owner |
| Image 11, R055, A9038 | 6 | 0 | No qualifying previous owner |
| Image 58, R019, A9207 | 15 | 4 | None of the previous baseline boxes contains a qualifying pair |
| Image 86, R057, A12383 | 0 | 0 | No available preceding photograph, also an empty guarded interior |
| Image 87, R048, A9209 | 11 | 2 | Only one correspondence has guarded containment in previous A9366 |

These are operational candidate associations within each image. Reference row numbers are not temporal object identifiers.

## 4. Two ranking cases remain unresolved

Image 8 R001 already exposes a current-frame ranking problem above the normal score gate. Useful A239 has score 0.355513 and reference IoU 0.545346. A14759 has the higher score 0.413813 but reference IoU 0.468026, and their mutual prediction IoU is 0.791419. It suppresses A239. The fixed local gate preserves this high-score ordering, so it cannot repair that competition.

The local measurements also supply no distinction between these two competitors. Both select the same two zero-initialized correspondences, approximately (703, 8) to (702.436, 13.630) and (662, 6) to (657.636, 12.526), and neither obtains a qualifying previous owner. The lower-scored, better-fitting A238 selects only the second of those points. This is not evidence for two different objects or a verified track. It shows that this local rule does not supply the missing ranking signal in the named case.

Image 58 R020 has a different initial failure. Useful A9687 scores 0.168612, below the normal cutoff, with reference IoU 0.512783. In the broad lower-cutoff reconstruction, A9527 scores 0.238139 with reference IoU 0.455617 and suppresses it at mutual prediction IoU 0.776574. Thus admission and subsequent ranking are separate obstacles. A9687 provides eight source features and A9527 eleven, but neither obtains any passing zero- or affine-initialized correspondence. R119 does not discriminate between them or establish whether usable physical correspondence exists elsewhere in the preceding image. Both proposals are compared with the same zero-known-corner reference front, so a proposed treatment restricted to exactly one known corner would not directly address it.

The eight added final extras occur in images 88 through 90. Per-candidate uniqueness does not enforce cross-candidate exclusivity. Image 89 A9528 and A9848 both use previous A17003, while image 90 A9688 and A10168 both use previous A10007. This is an observed many-to-one relation between prediction records, not verified object identity. Adding a global one-to-one association constraint would be another hypothesis, not a justified repair derived from those records alone.

The [original-pixel diagnostic index](evidence/local-support-r119/diagnostics/README.md) shows all eight additions and the named competitors. The qualifying previous owner for added duplicate 88/A9208 is 87/A17005, itself an unmatched other extra under baseline reference scoring. The other five distinct previous owners are baseline matches and support the remaining seven additions. A unique previous prediction can therefore be incorrect, and even a previously matched prediction does not certify the extent or identity of a current proposal.

These findings narrow the next question. Existing proposals can have useful geometry but lose because their score or final competition is unfavorable. Temporal consistency checks did not create a reliable discriminating signal in this fixed experiment. Generic suppression alternatives have already been tested in [R115](research-model-diagnostics-r115.md), and simply admitting more weak proposals has a measured large extra cost.

## 5. The next bounded experiment concerns actual training supervision

Resolve the prepared thin-front TRAIN diagnostic from [R117](research-recording-validation-r117.md) before selecting a new loss, assignment formula or ranking model. Its retained protocol selects ten source fronts with exactly one known corner and shorter side at most 12 pixels. Eight survive the recorded augmentation in seven complete native batches. Two move wholly outside the augmented view and must remain excluded from that realization. Do not force them back into the image or replace them with more convenient targets.

The required result remains unverified until complete original outputs and receipts can be authenticated, or a reviewed execution reproduces the frozen input hashes and executes that prepared comparison. This local-support experiment supplies no replacement for missing TRAIN arrays and no verdict on remembered results from the interrupted work.

That comparison has a useful bounded question: for the eight surviving thin targets, does the already specified box-focused one-corner assignment select better existing visible extents without damaging competing assignments or collapsing normalized quality targets? Preserve all 907 targets in the seven batches, report the other 104 one-known targets and the zero- and two-known groups, and retain native one-to-many supervision. The planned diagnostic makes no optimizer update. It can identify assignment behavior, not demonstrate a learned detection improvement.

The earlier actual-TRAIN sample in [R116](research-annotation-assignment-r116.md) already found little reassignment and a lower average quality target. Its nineteen one-known targets did not include the selected thin cohort. The earlier development assignment replay in R115 is conditioned on the R111 reference and was not replayed after the R116 reference amendments. Those qualifications must remain attached to any q or ownership claim. Native assignment background is also not a physical background annotation.

If the thin-cohort study does not expose a useful assignment change, preserve that negative result and do not train a new rule merely because one candidate box looks better. If it does expose one, a subsequent controlled learning comparison must check both normalized supervision and actual score ordering, with all misses and extras reported. Either outcome leaves the zero-known Image 58 case as a separate scope limitation. The present evidence does not select a universal assignment or loss change.

## 6. Validation and manuscript use

The same-image execution check uses 1,223 unique selected points from image 7. All tracking statuses succeed, displacement and round-trip error are zero, and correlation is exactly one. This checks the executed zero-motion path and patch bookkeeping. It is not a benchmark of real inter-image motion or identity.

The independent saved-array review passes with zero mismatches across all 1,253 candidates, 33,589 point records, 60 condition/image score sets and 1,998 reference case records. Native and final prediction records and anchor identities agree exactly. The review independently reconstructs containment, patch-correlation arithmetic, round-trip decisions, hypothesis selection, owner eligibility, admission, suppression and scoring from retained values. It authenticates the raw tracking coordinates and statuses without independently re-solving LK or rerunning Shi–Tomasi selection. Shared grayscale conversion and float32 patch interpolation are disclosed in its receipt. Independent arithmetic agreement is evidence of computational consistency, not independent physical validation.

The current and prior conditions share the same twenty repeatedly inspected development photographs and selection history. Some TRAIN and development photographs originate from the same recordings, and the initializer was selected using this development set. No independent-recording performance claim, confidence interval from independent objects, camera frame-rate claim or physical tracking accuracy is warranted. The single-level solver is also a narrow method test. Bouguet's pyramidal formulation specifically addresses larger image displacement [4], whereas this protocol fixes maximum pyramid level to zero. Failure here does not reject every optical-flow method.

Suggested wording for a future coherent manuscript revision:

> A fixed local correspondence rule was evaluated as support for weak current-image proposals while retaining the existing high-score outputs. On the development photographs, the rule admitted 46 weak proposals before suppression. Eight additional outputs survived, all of them extras, and no missed front was recovered. The resulting counts were 10 missed fronts, 2 duplicate extras and 21 other extras, compared with 10, 0 and 15 for the current detector. Forward–backward and appearance consistency were treated as algorithmic support rather than verified object identity. The rule was therefore not adopted. These observations concern previously inspected development data and do not establish performance on unseen recordings.

This companion records the new result without inserting its counts into historical source-bound manuscript tables. A later submission revision should integrate the selected evidence coherently and omit repository revision codes, internal paths and publication workflow details.

## Primary references

1. B. D. Lucas and T. Kanade, “An Iterative Image Registration Technique with an Application to Stereo Vision,” IJCAI, 1981. [Official proceedings record and full text](https://ijcai.org/proceedings/1981/127).
2. J. Shi and C. Tomasi, “Good Features to Track,” CVPR, 1994, pp. 593–600. [CMU publication record](https://publications.ri.cmu.edu/good-features-to-track) and [paper](https://publications.ri.cmu.edu/storage/publications/pub_files/pub2/shi_jianbo_1994_1/shi_jianbo_1994_1.pdf).
3. Z. Kalal, K. Mikolajczyk and J. Matas, “Forward–Backward Error: Automatic Detection of Tracking Failures,” ICPR, 2010. [Author-hosted paper](https://cmp.felk.cvut.cz/~matas/papers/kalal-2010-fb_track-icpr.pdf). DOI: [10.1109/ICPR.2010.675](https://doi.org/10.1109/ICPR.2010.675).
4. J.-Y. Bouguet, “Pyramidal Implementation of the Lucas Kanade Feature Tracker: Description of the Algorithm,” Intel Corporation technical description. [Primary report, Stanford-hosted copy](https://robots.stanford.edu/cs223b04/algo_tracking.pdf). The consulted copy supplies no publication date on its title page.
