# R110 independent attachment review

Read-only independent visual review; candidate geometry, not accepted labels.

ZIP SHA256: `65d8482a9e33e58b1dcb8d972fbd12d6b8415c33147e9aaf57bc210ca017f3ac`. All16 attachments and eight source images inspected. No annotation edits, model calls, or matching replay.

## Important decisions

- U01 marks neighbouring R003, not focused R001.
- U07 and U08 outline the same physical bottom-edge front; they support one candidate addition.
- U05 includes an arrow to a strip over gripper, so a body-only shrink would disregard visible owned material.
- U12 requires physical-instance count/ownership clarification; upper/middle levels may be one shaded front, and thin lower strokes may cross out the triangle. Do not silently create three positives.
- U14 native magnification supports xmax620: beyond this is gripper below the R042 separator, with no independently visible owned R043 rim. U09 needs separate-instance clarification; contiguous lower strip could extend R054.
- No corner was inferred from an occlusion-boundary intersection.

## Per-attachment record

### U01 — case01 — new_000008/R003 (neighbour of focused R001)

File: `Screenshot_20261202_231957_com_hihonor_hnoffice_PDFPhoneActivity0.jpg`; source `new_000008.png`; crop `[474, 0, 804, 60]`.

**Mark:** One horizontal boundary hint; clipped at screenshot right edge.

**Proposed action:** No supported amendment to R001. Inspect R003/R004 interface separately.

**Approximate candidate box:** none accepted from this mark alone.

**Uncertainty:** The marked boundary is approximately y=8–10 near x=755–804. It does not specify the full 223-pixel-wide R003 extent or a closed outline.

**Corners:** Retain all existing corners. No new corner claim.

**Status:** `boundary_hint_incomplete`.

### U02 — case02 — new_000008/R007

File: `Screenshot_20261202_232104_com_hihonor_hnoffice_PDFPhoneActivity0.jpg`; source `new_000008.png`; crop `[1155, 0, 1280, 65]`.

**Mark:** Vertical line at left boundary.

**Proposed action:** Narrow left extent from1200 toapproximately1205; retain other extents.

**Approximate candidate box:** `[1205, 0, 1280, 23]`.

**Uncertainty:** Approximately ±2px at left edge; stroke is a guide and actual source pixels govern.

**Corners:** Retain known k1=[1221,20,2]; k2=[0,0,0].

**Status:** `supported_boundary_correction`.

### U03 — case03 — new_000008/R033

File: `Screenshot_20261202_232150_com_hihonor_hnoffice_PDFPhoneActivity0.jpg`; source `new_000008.png`; crop `[1170, 365, 1280, 493]`.

**Mark:** Horizontal line at owned shaded upper extent.

**Proposed action:** If the marked upper material belongs to R033, extend top from409.44 toapproximately395. Parent requested ownership clarification before acceptance.

**Approximate candidate box:** `[1230, 395, 1280, 455]`.

**Uncertainty:** Top approximately395±2px. Existing left/right/bottom unchanged.

**Corners:** Retain known k1=[1238,447,2]; k2=[0,0,0].

**Status:** `upper_material_ownership_question`.

### U04 — case08 — new_000089/R048

File: `Screenshot_20261202_232310_com_hihonor_hnoffice_PDFPhoneActivity0.jpg`; source `new_000089.png`; crop `[718, 408, 889, 509]`.

**Mark:** Arrow to very thin visible strip above gripper.

**Proposed action:** Include owned upper strip, conditional on user arrow asserting it belongs to this front.

**Approximate candidate box:** `[759, 436, 844, 474]`.

**Uncertainty:** Thin strip starts aroundx759,y436–439; extrema approximately±2–3px. Arrow does not provide a complete polygon.

**Corners:** Retain k1=[0,0,0], known k2=[844,471.71,2].

**Status:** `arrow_supported_extent_review`.

### U05 — case09 — new_000089/R041

File: `Screenshot_20261202_232421_com_hihonor_hnoffice_PDFPhoneActivity0.jpg`; source `new_000089.png`; crop `[536, 397, 707, 498]`.

**Mark:** Diagonal line follows gripper edge; arrow points to small strip over gripper.

**Proposed action:** Do not shrink to left body only; current broad box already accommodates the asserted visible strip.

**Approximate candidate box:** none accepted from this mark alone.

**Uncertainty:** The strip over gripper is nearx627–664,y438–441. Whether its whole extremum is R041 needs physical ownership; user arrow supports inclusion. No numerical edit independently required.

**Corners:** Retain known k1=[580.81,453.28,2], k2=[0,0,0].

**Status:** `retain_pending_extent_review`.

### U06 — case11 — new_000008/new triangular front near A13239

File: `Screenshot_20261202_232454_com_hihonor_hnoffice_PDFPhoneActivity0_edit_42271321365435.jpg`; source `new_000008.png`; crop `[869, 601, 1040, 702]`.

**Mark:** Three thin lines delimit a triangular visible region between hand and rack.

**Proposed action:** New reference candidate; transfer triangle to original pixels rather than copying prediction.

**Approximate candidate box:** `[934, 632, 969, 669]`.

**Uncertainty:** Approximately±3px. Mark segments extend beyond their intended intersections. Actual white front starts nearx934,y632.

**Corners:** Both unknown recommended. Hand/rack silhouette intersection is not proof of a semantic lower corner.

**Status:** `supported_new_front_candidate`.

### U07 — case12 — new_000008/new bottom-edge front near A14368 and A18223

File: `Screenshot_20261202_232532_com_hihonor_hnoffice_PDFPhoneActivity0_edit_42319614264687.jpg`; source `new_000008.png`; crop `[943, 657, 1114, 720]`.

**Mark:** Upper boundary and two occlusion/frame sides.

**Proposed action:** One new reference candidate shared with U08.

**Approximate candidate box:** `[995, 703, 1079, 720]`.

**Uncertainty:** Approximately±2–3px at top/left/right; bottom is hard frame limit720. Do not count U07 and U08 twice.

**Corners:** Both lower semantic corners unknown/outside frame.

**Status:** `supported_new_front_candidate`.

### U08 — case16 — same physical front as U07

File: `Screenshot_20261202_232628_com_hihonor_hnoffice_PDFPhoneActivity0.jpg`; source `new_000008.png`; crop `[942, 642, 1113, 720]`.

**Mark:** Same upper boundary and two sides in wider context.

**Proposed action:** Corroborating view only; do not create a second reference.

**Approximate candidate box:** `[995, 703, 1079, 720]`.

**Uncertainty:** Upper line falls atapproximatelyy702–705 in the same source image. Different anchor does not define a different object.

**Corners:** Both lower semantic corners unknown/outside frame.

**Status:** `same_physical_front_as_u07`.

### U09 — case17 — new_000009/new narrow front below R054 near A10168

File: `Screenshot_20261202_232703_com_hihonor_hnoffice_PDFPhoneActivity0.jpg`; source `new_000009.png`; crop `[616, 437, 787, 538]`.

**Mark:** Four lines around a narrow visible white region in gripper slot.

**Proposed action:** Resolve whether lower white strip is a distinct front or a continuation of R054 before adding a reference.

**Approximate candidate box:** `[704, 493, 717, 510]`.

**Uncertainty:** Approximately±2px geometry. Magnification of source[675,465,725,518] at16x shows contiguous pale material through narrow slot; no crisp horizontal physical separation at493–494. If one instance, extend current R054 bbox[682,471,720,494] to[682,471,720,510] instead of adding a new row. User top stroke alone does not resolve instance identity.

**Corners:** Both unknown; side silhouettes belong to gripper occlusion.

**Status:** `distinct_instance_question`.

### U10 — case20 — new_000011/R060

File: `Screenshot_20261202_232754_com_hihonor_hnoffice_PDFPhoneActivity0.jpg`; source `new_000011.png`; crop `[618, 418, 789, 519]`.

**Mark:** Horizontal divider above small front body and its rim.

**Proposed action:** Extend top and include thin rightward owned rim; retain bottom.

**Approximate candidate box:** `[683, 459, 724, 475]`.

**Uncertainty:** Approximately±2px. Purple line alone supplies top boundary; original pixels show short cap extending toapproximately724.

**Corners:** Existing bothunknown retained.

**Status:** `supported_boundary_correction`.

### U11 — case23 — new_000056/R014

File: `Screenshot_20261202_232859_com_hihonor_hnoffice_PDFPhoneActivity0.jpg`; source `new_000056.png`; crop `[381, 592, 565, 697]`.

**Mark:** Top cap boundary plus diagonal hand-occlusion boundary.

**Proposed action:** Include upper owned cap; increase top/right extent.

**Approximate candidate box:** `[414, 615, 540, 669]`.

**Uncertainty:** Top615±2px; right540±3px; left/bottom existing extents retained.

**Corners:** Retain known k1=[414,665.54,2]; k2=[0,0,0].

**Status:** `supported_boundary_correction`.

### U12 — case24 — new_000058/multiple regions below R018 near A9527

File: `Screenshot_20261202_232954_com_hihonor_hnoffice_PDFPhoneActivity0_edit_41843811240598.jpg`; source `new_000058.png`; crop `[614, 418, 785, 519]`.

**Mark:** Thick strokes around upper/middle levels plus thin crossed strokes over lower triangle; meaning ambiguous.

**Proposed action:** Resolve physical face count and whether thin lower strokes cross out the triangle. Could be one pale front with receding shaded top, or separate faces; do not automatically count every drawn level.

**Approximate candidate box:** none accepted from this mark alone.

**Uncertainty:** Upper dark trapezoidapproximatelyy441–460; middle light fragmenty460–478; lower dark triangley478–495. Cannot establish from source pixels alone whether levels are separate cassette fronts, whether upper dark area is a receding top surface of the pale front, or whether lower region is crossed out as gap/finger/background. Proposed rough region envelopes only: upper[680,440,722,461], middle[681,459,719,480], lower[684,477,717,495].

**Corners:** All semantic corners unknown if confirmed; gripper silhouette is not a cassette corner.

**Status:** `ownership_count_question`.

### U13 — case26 — new_000086/new narrow front near A12384

File: `Screenshot_20261202_233244_com_hihonor_hnoffice_PDFPhoneActivity0.jpg`; source `new_000086.png`; crop `[429, 559, 600, 660]`.

**Mark:** Four boundary strokes around strip to right of rack post, left of finger.

**Proposed action:** New reference candidate under user physical-front assertion.

**Approximate candidate box:** `[504, 597, 516, 620]`.

**Uncertainty:** Approximately±2–3px. Do not include brown finger to right.

**Corners:** Both unknown recommended pending a clear true bottom-left corner. Visible silhouette alone is insufficient.

**Status:** `supported_new_front_candidate`.

### U14 — case28 — new_000088/R043

File: `Screenshot_20261202_233324_com_hihonor_hnoffice_PDFPhoneActivity0.jpg`; source `new_000088.png`; crop `[536, 399, 707, 500]`.

**Mark:** Diagonal gripper-occlusion boundary beside left visible body.

**Proposed action:** Narrow xmax toapproximately620 under current owned-rim policy. Magnified source shows no separately identifiable R043 rim beyond620.

**Approximate candidate box:** `[582.05, 443, 620, 460]`.

**Uncertainty:** Right620±2px. In source[577,433,669,465], bright upper front ends neary441 and dark separator isaround442; right of620 aty443+ is gripper. User line follows this boundary. This is a corrected physical ownership assessment, not a change to owned-rim policy.

**Corners:** Retain known k1=[583.57,457.44,2]; k2=[0,0,0].

**Status:** `supported_boundary_correction_after_native_review`.

### U15 — case29 — new_000088/new narrow front near A12384

File: `Screenshot_20261202_233444_com_hihonor_hnoffice_PDFPhoneActivity0.jpg`; source `new_000088.png`; crop `[431, 556, 602, 657]`.

**Mark:** Four boundary strokes around strip to right of rack post, left of finger.

**Proposed action:** New reference candidate, analogous geometry to U13 but separate photograph.

**Approximate candidate box:** `[507, 594, 519, 617]`.

**Uncertainty:** Approximately±2–3px. Similar scene does not imply identical pixel coordinates.

**Corners:** Both unknown recommended pending a clear true bottom-left corner.

**Status:** `supported_new_front_candidate`.

### U16 — case33 — new_000089/new triangular front below R047 near A10007

File: `Screenshot_20261202_233611_com_hihonor_hnoffice_PDFPhoneActivity0.jpg`; source `new_000089.png`; crop `[619, 430, 790, 531]`.

**Mark:** Closed triangular outline beneath current R047.

**Proposed action:** New reference candidate rather than extending R047 downward across user-marked boundary.

**Approximate candidate box:** `[674, 482, 730, 496]`.

**Uncertainty:** Approximately±2–3px. User provides distinct face assertion; source pixels show white triangle bounded by gripper/hand.

**Corners:** Both unknown; triangular vertex formed by occlusion is not a semantic cassette corner.

**Status:** `supported_new_front_candidate`.

## Provenance and limits

Viewed all16 uploaded marked screenshots and original1280x720 RGBsource crops. Display crops were nearest-neighbour enlargements; no restoration or generated content. Approximate bounds are manually transferred from user strokes plus original pixels, not fitted to predictions. Existing atlas prediction boxes were read only as identity context; no outcomes under new labels were calculated.

Candidate integer boxes carry stated2–3px visual/stroke uncertainty, not statistical confidence intervals. Parent must perform independent final annotation check before accepting.

Owned cassette rim/lip/cap included; rack/gripper/neighbour excluded. Existing unknown corners remain[0,0,0]. New corners are not guessed from occlusion silhouettes. Physical-instance identity remains distinct from anchor identity.
