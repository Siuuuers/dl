# qfl-assignment-r90 CPU results

Provenance for the returned qfl-assignment-r90 official CPU pack. Facts below are transcribed from the returned files and the official Colab run, not a claim of improvement. This records the archive. It makes no accuracy or promotion claim. It is development evidence only. Nothing is automatically promoted. PR35 remains selected.

- Official unchanged notebook on a standard CPU runtime (High-RAM off, about 12.67 GB RAM, hostname `c3dacc2d6626`, no GPU). Nothing purchased.
- Drive copy https://colab.research.google.com/drive/1JYjNRs2FuqLM-oAnnD5QpyugCT7pr1dq. Launcher pin `43a24b58bed84f9ebe020e7b29ac3546b9bde370` (`notebooks/baomai_qfl_assignment_r90.ipynb`). Executable `SOURCE_COMMIT` `9f8c710fb2f14f14c9508c3206af905088e1a239`, also `source.json` `commit` and the first-cell print. Driver SHA-256 `dd31cbe8bafec5fe866d7f6e5ec2cea20a82886ca091990694f28db82dce356a` (`source.json` `script_sha256`, notebook `DRIVER_SHA256`).
- Cells 1-4 finished. Cell 1 about 2s, cell 2 about 29s, cell 3 about 2m (40 CPU forwards), cell 4 verify/package.
- Runtime, transcribed from `preflight.json` / `run-preflight.json` and `summary.json` `protocol.runtime`: Python 3.13.18, torch 2.14.1+cpu, torchvision 0.29.1+cpu, Ultralytics 8.4.182, Pillow 13.0.0, numpy 2.4.6, opencv-python 5.0.0.93. Device `cpu`, float32, eval unfused, `requires_grad=False`, 2 threads, 1 interop thread.
- Result schema `qfl-assignment-r90-results-v1`, `status` completed, `training` false, `optimizer_updates` 0, `model_backwards` 0, `automatic_promotion` false, development evidence only. Official verification record: `status` passed, `archive_sha256` `83e215e7a8ec349de9283bf7d118902e00e20efe96980cf4abac11ecb0578966`, `archive_bytes` 150088271, `recorded_image_forwards` 40, `new_image_forwards_in_replay` 0, `raw_caches_included` true, `source.commit` `9f8c710fb2f14f14c9508c3206af905088e1a239`. `states.json` records unchanged native and QFL parameters and buffers before and after the forty forwards. `raw_to_operating_nms_and_output_replay_exact` true; `rematched_reference_records` 0; `replay_rows_with_changed_detection_counts` 0.
- Scope, transcribed from `summary.json` `protocol.scope`: twenty development photographs, 40 image forwards, 80 native branch observations, 160 assignment records. Primary reference r50 (654 fronts); sensitivity r73 (658 fronts) on the same raw outputs. Checkpoints, transcribed from `protocol.checkpoints`: native `15d7c97d5c58f16e40462807231c7bb01a5ee9a719225cb756493e1b41714d67`, QFL `8760602df814f47685dde25a2e389a554f623a7280473c90d5e94a0f30fe519f`.
- Primary priorities: missed fronts, duplicates, and other unmatched outputs. Five-pixel corner accuracy is secondary and is not a selection veto.
- Outer upload ZIP `baomai-qfl-assignment-r90-upload.zip`, 150113056 bytes, SHA-256 `e969f4c91e63fb798a8c2e811ddf6420f7b36d6b12711a333f0d1167cb8c65d0`. That wrapper is not committed here. The reassembled inner results ZIP `baomai-qfl-assignment-r90-results.zip`, 150088271 bytes, SHA-256 `83e215e7a8ec349de9283bf7d118902e00e20efe96980cf4abac11ecb0578966`, is also not committed. The inner archive is larger than 20 MiB, so the pack uses return format `wrapped_result_parts` (8 part ZIPs). Extract only the outer upload ZIP and commit every wrapped `baomai-qfl-assignment-r90-results.partNNNNNN.zip`, plus `baomai-qfl-assignment-r90-return-manifest.json` and `verification.json`. Leave the part ZIPs wrapped.
- Return manifest schema `qfl-assignment-r90-return-manifest-v1`. `baomai-qfl-assignment-r90-return-manifest.json` 3701 bytes, SHA-256 `1b38fc324b3d3466f202a182d4ad8abb22c0842b476218fae48893aad83e1d26`. `verification.json` 17856 bytes, SHA-256 `8e5e722c68c2365383a39c202c915d008449775a742c0967b445d5449c5d1d08`.
- This pull request is based on current `main` `b4df76935178de5a122119aea48e85d2d661effc`. This results pack does not merge, close, or edit earlier PRs, including results PR 164 (https://github.com/Siuuuers/dl/pull/164), results PR 163 (https://github.com/Siuuuers/dl/pull/163), results PR 161 (https://github.com/Siuuuers/dl/pull/161), results PR 160 (https://github.com/Siuuuers/dl/pull/160), results PR 159 (https://github.com/Siuuuers/dl/pull/159), results PR 158 (https://github.com/Siuuuers/dl/pull/158), results PR 157 (https://github.com/Siuuuers/dl/pull/157), source PR 156 (https://github.com/Siuuuers/dl/pull/156), and draft PR 151 (https://github.com/Siuuuers/dl/pull/151), which are left untouched.

Official cell prints, transcribed only:

Cell 1:

```
Verified source: 9f8c710fb2f14f14c9508c3206af905088e1a239
Results folder: /content/baomai-qfl-assignment-r90/work
```

Cell 2:

```
Cached priority replay: passed | recipe rows: 104 | new model forwards: 0
Inputs and zero-forward guards verified. The next cell runs the frozen diagnostic.
```

Cell 3:

```
Status: completed
Image forwards: 40 | native branch observations: 80
Assignment records: 160 | optimizer updates: 0
Archived-output correspondence: {'unique_within_fixed_bounds': 1410}
```

Cell 4:

```
Verification: passed
Primary priorities: missed fronts, duplicates and other unmatched outputs.
The complete cached groups and case-level evidence are included in the ZIP.
Return format: wrapped_result_parts | part ZIPs: 8
Verified result SHA256: 83e215e7a8ec349de9283bf7d118902e00e20efe96980cf4abac11ecb0578966
```

`summary.json` case-group counts, transcribed only, with no promotion claim. `case_group_scope`, transcribed verbatim: Categories recomputed for saved original outputs under each reference. Additional0.50 subset uses its frozen selected output identities, retaining the original category for mechanism comparison. Group subsets overlap. Derivative sums are direct logit terms, not shared-parameter gradients.

| Reference | checkpoint | rule subset | category | cases | mapped | unavailable | native foreground | native background | positive q | q above 0.25 | foreground zero q |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r50 | native | unchanged | duplicate | 4 | 4 | 0 | 4 | 0 | 4 | 3 | 0 |
| r50 | native | existing_additional_nms_050 | matched | 631 | 631 | 0 | 627 | 4 | 627 | 625 | 0 |
| r50 | native | unchanged | matched | 636 | 636 | 0 | 632 | 4 | 632 | 630 | 0 |
| r50 | native | existing_additional_nms_050 | other_extra | 26 | 26 | 0 | 17 | 9 | 17 | 14 | 0 |
| r50 | native | unchanged | other_extra | 45 | 45 | 0 | 29 | 16 | 29 | 20 | 0 |
| r73 | native | unchanged | duplicate | 4 | 4 | 0 | 4 | 0 | 4 | 3 | 0 |
| r73 | native | existing_additional_nms_050 | matched | 632 | 632 | 0 | 627 | 5 | 627 | 625 | 0 |
| r73 | native | unchanged | matched | 637 | 637 | 0 | 632 | 5 | 632 | 630 | 0 |
| r73 | native | existing_additional_nms_050 | other_extra | 25 | 25 | 0 | 19 | 6 | 19 | 15 | 0 |
| r73 | native | unchanged | other_extra | 44 | 44 | 0 | 32 | 12 | 32 | 22 | 0 |
| r50 | qfl | existing_additional_nms_050 | duplicate | 2 | 2 | 0 | 2 | 0 | 2 | 2 | 0 |
| r50 | qfl | unchanged | duplicate | 17 | 17 | 0 | 9 | 8 | 9 | 8 | 0 |
| r50 | qfl | existing_additional_nms_050 | matched | 636 | 636 | 0 | 633 | 3 | 633 | 631 | 0 |
| r50 | qfl | unchanged | matched | 642 | 642 | 0 | 639 | 3 | 639 | 637 | 0 |
| r50 | qfl | existing_additional_nms_050 | other_extra | 42 | 42 | 0 | 19 | 23 | 19 | 10 | 0 |
| r50 | qfl | unchanged | other_extra | 66 | 66 | 0 | 32 | 34 | 32 | 16 | 0 |
| r73 | qfl | existing_additional_nms_050 | duplicate | 2 | 2 | 0 | 2 | 0 | 2 | 2 | 0 |
| r73 | qfl | unchanged | duplicate | 17 | 17 | 0 | 10 | 7 | 10 | 8 | 0 |
| r73 | qfl | existing_additional_nms_050 | matched | 637 | 637 | 0 | 633 | 4 | 633 | 631 | 0 |
| r73 | qfl | unchanged | matched | 643 | 643 | 0 | 639 | 4 | 639 | 637 | 0 |
| r73 | qfl | existing_additional_nms_050 | other_extra | 41 | 41 | 0 | 22 | 19 | 22 | 11 | 0 |
| r73 | qfl | unchanged | other_extra | 65 | 65 | 0 | 36 | 29 | 36 | 18 | 0 |

`summary.json` case-group objective sums, transcribed only. These are direct logit terms, not shared-parameter gradients, and they are not a selection or promotion:

| Reference | checkpoint | rule subset | category | objective | decrease score mass | increase score mass | gradient signed sum | normalized loss sum |
|---|---|---|---|---|---|---|---|---|
| r50 | native | unchanged | duplicate | native_bce | 0.000308228912174 | 0.00214758776029 | -0.00183935884812 | 0.00510159454799 |
| r50 | native | unchanged | duplicate | qfl_beta2 | 0.000122790208918 | 0.0011284560639 | -0.00100566585498 | 0.000761030570517 |
| r50 | native | unchanged | duplicate | global_half_bce_qfl | 0.000215509560546 | 0.0016380219121 | -0.00142251235155 | 0.00293131255925 |
| r50 | native | unchanged | duplicate | background_half_bce_qfl | 0.000122790208918 | 0.0011284560639 | -0.00100566585498 | 0.000761030570517 |
| r50 | native | existing_additional_nms_050 | matched | native_bce | 0.0647892891106 | 0.0142876636685 | 0.0505016254421 | 0.455057592916 |
| r50 | native | existing_additional_nms_050 | matched | qfl_beta2 | 0.0172572146939 | 0.00207554411499 | 0.0151816705789 | 0.0220548113581 |
| r50 | native | existing_additional_nms_050 | matched | global_half_bce_qfl | 0.0410232519022 | 0.00818160389174 | 0.0328416480105 | 0.238556202137 |
| r50 | native | existing_additional_nms_050 | matched | background_half_bce_qfl | 0.0164147426055 | 0.00207554411499 | 0.0143391984905 | 0.0241330642445 |
| r50 | native | unchanged | matched | native_bce | 0.0649682428834 | 0.0157699583199 | 0.0491982845636 | 0.460452789347 |
| r50 | native | unchanged | matched | qfl_beta2 | 0.0173092266072 | 0.00268735053466 | 0.0146218760726 | 0.0223785807393 |
| r50 | native | unchanged | matched | global_half_bce_qfl | 0.0411387347453 | 0.00922865442727 | 0.0319100803181 | 0.241415685043 |
| r50 | native | unchanged | matched | background_half_bce_qfl | 0.0164667545189 | 0.00268735053466 | 0.0137794039842 | 0.0244568336257 |
| r50 | native | existing_additional_nms_050 | other_extra | native_bce | 0.0125518783363 | 0.000531989278475 | 0.0120198890578 | 0.0280367111749 |
| r50 | native | existing_additional_nms_050 | other_extra | qfl_beta2 | 0.00717328895523 | 0.0002081469008 | 0.00696514205443 | 0.00506843751798 |
| r50 | native | existing_additional_nms_050 | other_extra | global_half_bce_qfl | 0.00986258364574 | 0.000370068089637 | 0.00949251555611 | 0.0165525743464 |
| r50 | native | existing_additional_nms_050 | other_extra | background_half_bce_qfl | 0.00838553607751 | 0.0002081469008 | 0.00817738917671 | 0.0083940205722 |
| r50 | native | unchanged | other_extra | native_bce | 0.0185111399385 | 0.00127292471722 | 0.0172382152213 | 0.0414063773202 |
| r50 | native | unchanged | other_extra | qfl_beta2 | 0.00960593572245 | 0.000549248314747 | 0.00905668740771 | 0.00652075112182 |
| r50 | native | unchanged | other_extra | global_half_bce_qfl | 0.0140585378305 | 0.000911086515984 | 0.0131474513145 | 0.023963564221 |
| r50 | native | unchanged | other_extra | background_half_bce_qfl | 0.0117548410058 | 0.000549248314747 | 0.011205592691 | 0.0114812620499 |
| r73 | native | unchanged | duplicate | native_bce | 0.000308228912174 | 0.00214764809501 | -0.00183941918283 | 0.00510168140315 |
| r73 | native | unchanged | duplicate | qfl_beta2 | 0.000122790208918 | 0.00112847085537 | -0.00100568064645 | 0.000761037159359 |
| r73 | native | unchanged | duplicate | global_half_bce_qfl | 0.000215509560546 | 0.00163805947519 | -0.00142254991464 | 0.00293135928125 |
| r73 | native | unchanged | duplicate | background_half_bce_qfl | 0.000122790208918 | 0.00112847085537 | -0.00100568064645 | 0.000761037159359 |
| r73 | native | existing_additional_nms_050 | matched | native_bce | 0.0659938937621 | 0.0142715972553 | 0.0517222965068 | 0.456389872894 |
| r73 | native | existing_additional_nms_050 | matched | qfl_beta2 | 0.018206881885 | 0.00207472687055 | 0.0161321550145 | 0.0226418199606 |
| r73 | native | existing_additional_nms_050 | matched | global_half_bce_qfl | 0.0421003878236 | 0.00817316206294 | 0.0339272257606 | 0.239515846427 |
| r73 | native | existing_additional_nms_050 | matched | background_half_bce_qfl | 0.0175216887184 | 0.00207472687055 | 0.0154469618479 | 0.0253594039992 |
| r73 | native | unchanged | matched | native_bce | 0.0661715640123 | 0.0157538919067 | 0.0504176721056 | 0.461775159323 |
| r73 | native | unchanged | matched | qfl_beta2 | 0.0182585207497 | 0.00268653329022 | 0.0155719874595 | 0.0229655268932 |
| r73 | native | unchanged | matched | global_half_bce_qfl | 0.042215042381 | 0.00922021259847 | 0.0329948297826 | 0.242370343108 |
| r73 | native | unchanged | matched | background_half_bce_qfl | 0.0175733275831 | 0.00268653329022 | 0.0148867942929 | 0.0256831109318 |
| r73 | native | existing_additional_nms_050 | other_extra | native_bce | 0.010643003245 | 0.000531989278475 | 0.0101110139666 | 0.0260834768806 |
| r73 | native | existing_additional_nms_050 | other_extra | qfl_beta2 | 0.00584734901252 | 0.0002081469008 | 0.00563920211172 | 0.00421608700935 |
| r73 | native | existing_additional_nms_050 | other_extra | global_half_bce_qfl | 0.00824517612878 | 0.000370068089637 | 0.00787510803914 | 0.015149781945 |
| r73 | native | existing_additional_nms_050 | other_extra | background_half_bce_qfl | 0.00662153854805 | 0.0002081469008 | 0.00641339164725 | 0.00633875797594 |
| r73 | native | unchanged | other_extra | native_bce | 0.0161734817795 | 0.00171085169115 | 0.0144626300884 | 0.0399834149923 |
| r73 | native | unchanged | other_extra | qfl_beta2 | 0.00815267851352 | 0.000779730960415 | 0.0073729475531 | 0.00574982639496 |
| r73 | native | unchanged | other_extra | global_half_bce_qfl | 0.0121630801465 | 0.00124529132578 | 0.0109177888207 | 0.0228666206937 |
| r73 | native | unchanged | other_extra | background_half_bce_qfl | 0.00971736089821 | 0.000779730960415 | 0.0089376299378 | 0.00928484611914 |
| r50 | qfl | existing_additional_nms_050 | duplicate | native_bce | 0 | 0.00132609049951 | -0.00132609049951 | 0.00372618861718 |
| r50 | qfl | existing_additional_nms_050 | duplicate | qfl_beta2 | 0 | 0.000777160767059 | -0.000777160767059 | 0.0005317269252 |
| r50 | qfl | existing_additional_nms_050 | duplicate | global_half_bce_qfl | 0 | 0.00105162563328 | -0.00105162563328 | 0.00212895777119 |
| r50 | qfl | existing_additional_nms_050 | duplicate | background_half_bce_qfl | 0 | 0.000777160767059 | -0.000777160767059 | 0.0005317269252 |
| r50 | qfl | unchanged | duplicate | native_bce | 0.00474706349527 | 0.00426733351985 | 0.000479729975421 | 0.0180018378606 |
| r50 | qfl | unchanged | duplicate | qfl_beta2 | 0.00120103367936 | 0.00210598566037 | -0.000904951981017 | 0.00179629250782 |
| r50 | qfl | unchanged | duplicate | global_half_bce_qfl | 0.00297404858731 | 0.00318665959011 | -0.000212611002798 | 0.00989906518421 |
| r50 | qfl | unchanged | duplicate | background_half_bce_qfl | 0.00294292003139 | 0.00210598566037 | 0.000836934371014 | 0.00431659876071 |
| r50 | qfl | existing_additional_nms_050 | matched | native_bce | 0.0351787040656 | 0.0340825465496 | 0.00109615751602 | 0.425109469273 |
| r50 | qfl | existing_additional_nms_050 | matched | qfl_beta2 | 0.0116595218623 | 0.0057468657913 | 0.00591265607096 | 0.0135552927873 |
| r50 | qfl | existing_additional_nms_050 | matched | global_half_bce_qfl | 0.023419112964 | 0.0199147061705 | 0.00350440679349 | 0.21933238103 |
| r50 | qfl | existing_additional_nms_050 | matched | background_half_bce_qfl | 0.011243215904 | 0.0057468657913 | 0.00549635011267 | 0.0154406155564 |
| r50 | qfl | unchanged | matched | native_bce | 0.0355091195175 | 0.0363825498823 | -0.000873430364836 | 0.433757697413 |
| r50 | qfl | unchanged | matched | qfl_beta2 | 0.011766223298 | 0.00724288618666 | 0.00452333711138 | 0.0147491983562 |
| r50 | qfl | unchanged | matched | global_half_bce_qfl | 0.0236376714078 | 0.0218127180345 | 0.00182495337327 | 0.224253447885 |
| r50 | qfl | unchanged | matched | background_half_bce_qfl | 0.0113499173398 | 0.00724288618666 | 0.00410703115309 | 0.0166345211252 |
| r50 | qfl | existing_additional_nms_050 | other_extra | native_bce | 0.0246764899613 | 0.000133679147638 | 0.0245428108136 | 0.0426822482166 |
| r50 | qfl | existing_additional_nms_050 | other_extra | qfl_beta2 | 0.0132902606469 | 4.76462418364e-05 | 0.013242614405 | 0.00919758237219 |
| r50 | qfl | existing_additional_nms_050 | other_extra | global_half_bce_qfl | 0.0189833753041 | 9.06626947371e-05 | 0.0188927126093 | 0.0259399152944 |
| r50 | qfl | existing_additional_nms_050 | other_extra | background_half_bce_qfl | 0.0172024881751 | 4.76462418364e-05 | 0.0171548419333 | 0.018215772 |
| r50 | qfl | unchanged | other_extra | native_bce | 0.033249376147 | 0.00059370806053 | 0.0326556680865 | 0.0599231640547 |
| r50 | qfl | unchanged | other_extra | qfl_beta2 | 0.0166553867574 | 0.000205409032868 | 0.0164499777245 | 0.0110293855352 |
| r50 | qfl | unchanged | other_extra | global_half_bce_qfl | 0.0249523814522 | 0.000399558546699 | 0.0245528229055 | 0.0354762747949 |
| r50 | qfl | unchanged | other_extra | background_half_bce_qfl | 0.0223228250174 | 0.000205409032868 | 0.0221174159845 | 0.022934051017 |
| r73 | qfl | existing_additional_nms_050 | duplicate | native_bce | 0 | 0.00132609049951 | -0.00132609049951 | 0.00372618861718 |
| r73 | qfl | existing_additional_nms_050 | duplicate | qfl_beta2 | 0 | 0.000777160767059 | -0.000777160767059 | 0.0005317269252 |
| r73 | qfl | existing_additional_nms_050 | duplicate | global_half_bce_qfl | 0 | 0.00105162563328 | -0.00105162563328 | 0.00212895777119 |
| r73 | qfl | existing_additional_nms_050 | duplicate | background_half_bce_qfl | 0 | 0.000777160767059 | -0.000777160767059 | 0.0005317269252 |
| r73 | qfl | unchanged | duplicate | native_bce | 0.00472444020072 | 0.00426749137425 | 0.000456948826475 | 0.0180147895925 |
| r73 | qfl | unchanged | duplicate | qfl_beta2 | 0.00119510521976 | 0.00210604958545 | -0.000910944365691 | 0.00179373063086 |
| r73 | qfl | unchanged | duplicate | global_half_bce_qfl | 0.00295977271024 | 0.00318677047985 | -0.000226997769608 | 0.00990426011168 |
| r73 | qfl | unchanged | duplicate | background_half_bce_qfl | 0.00268610738595 | 0.00210604958545 | 0.000580057800501 | 0.00396672842834 |
| r73 | qfl | existing_additional_nms_050 | matched | native_bce | 0.0367537064087 | 0.0340307747378 | 0.00272293167091 | 0.42746570096 |
| r73 | qfl | existing_additional_nms_050 | matched | qfl_beta2 | 0.0133314707545 | 0.00573410758583 | 0.00759736316871 | 0.0150498804586 |
| r73 | qfl | existing_additional_nms_050 | matched | global_half_bce_qfl | 0.0250425885816 | 0.0198824411618 | 0.00516014741981 | 0.221257790709 |
| r73 | qfl | existing_additional_nms_050 | matched | background_half_bce_qfl | 0.0128820263876 | 0.00573410758583 | 0.00714791880174 | 0.0176160968249 |
| r73 | qfl | unchanged | matched | native_bce | 0.0370827329622 | 0.0363234423209 | 0.000759290641293 | 0.436090076616 |
| r73 | qfl | unchanged | matched | qfl_beta2 | 0.0134377447569 | 0.00722476818968 | 0.00621297656726 | 0.0162392193928 |
| r73 | qfl | unchanged | matched | global_half_bce_qfl | 0.0252602388596 | 0.0217741052553 | 0.00348613360428 | 0.226164648004 |
| r73 | qfl | unchanged | matched | background_half_bce_qfl | 0.01298830039 | 0.00722476818968 | 0.0057635322003 | 0.0188054357591 |
| r73 | qfl | existing_additional_nms_050 | other_extra | native_bce | 0.022143158899 | 0.000133679147638 | 0.0220094797514 | 0.0398016369567 |
| r73 | qfl | existing_additional_nms_050 | other_extra | qfl_beta2 | 0.0110370311209 | 4.76462418364e-05 | 0.010989384879 | 0.00730175654723 |
| r73 | qfl | existing_additional_nms_050 | other_extra | global_half_bce_qfl | 0.0165900950099 | 9.06626947371e-05 | 0.0164994323152 | 0.023551696752 |
| r73 | qfl | existing_additional_nms_050 | other_extra | background_half_bce_qfl | 0.0144810313127 | 4.76462418364e-05 | 0.0144333850709 | 0.0145841268391 |
| r73 | qfl | unchanged | other_extra | native_bce | 0.0301915050893 | 0.000932445250734 | 0.0292590598385 | 0.0572881957755 |
| r73 | qfl | unchanged | other_extra | qfl_beta2 | 0.0141819211574 | 0.000360287424416 | 0.013821633733 | 0.0090949897353 |
| r73 | qfl | unchanged | other_extra | global_half_bce_qfl | 0.0221867131233 | 0.000646366337575 | 0.0215403467857 | 0.0331915927554 |
| r73 | qfl | unchanged | other_extra | background_half_bce_qfl | 0.0192320346279 | 0.000360287424416 | 0.0188717472035 | 0.0189902990536 |

`summary.json` `interpretation`, transcribed verbatim:

Current frozen, label-conditioned development supervision. Not historical training replay, shared-parameter gradient norms, calibration, recognition improvement or automatic promotion.

From notebook cell 4, transcribed verbatim:

Direct logit derivatives describe a frozen current signal. They do not reconstruct historical training, measure shared-parameter gradient cancellation or prove that another loss would improve recognition.

These are reused development photographs, so the run does not prove generalization to new captures. No model is promoted automatically. Assignment, evaluation matching and physical identity are different concepts. The cached 104-row full-recipe figures change training and output handling together and are not this diagnostic's forty-forward result. No rerun of seed 46 or 47 is requested. PR35 remains selected.

How to reassemble the inner results ZIP from the wrapped parts (do not unwrap the parts in this repository). From `baomai-qfl-assignment-r90-return-manifest.json`: in ascending index order, verify each wrapper SHA-256 and size; extract and verify each listed member SHA-256 and size; concatenate the member bytes in that same order; verify the complete archive is 150088271 bytes with SHA-256 `83e215e7a8ec349de9283bf7d118902e00e20efe96980cf4abac11ecb0578966`.

Wrapper hashes transcribed from `baomai-qfl-assignment-r90-return-manifest.json`:

- `baomai-qfl-assignment-r90-results.part000001.zip`, 20971520 bytes, SHA-256 `4e826e37fd9f5948e81e97b958fe5559aa68df236d8efc6f5f21840fe5fce420`, member `baomai-qfl-assignment-r90-results.zip.part000001` 20971326 bytes, member SHA-256 `0c4625a0e1a1e1576af5d26f5358c25afc47db8748100b324e75b89e12043f9b`
- `baomai-qfl-assignment-r90-results.part000002.zip`, 20971520 bytes, SHA-256 `f2594f30cb8fe46b43a18c9aa5d51f1e4e6b33762eae6bc93b1acfd268b1184f`, member `baomai-qfl-assignment-r90-results.zip.part000002` 20971326 bytes, member SHA-256 `2139f0eca4b4ca75c17eae826cf40b0c25cfcd72ebd71bde2099b14d3e955cb4`
- `baomai-qfl-assignment-r90-results.part000003.zip`, 20971520 bytes, SHA-256 `37ef68a2d1971effa219efa27c7df59052640642e9991fac330005d6822b2660`, member `baomai-qfl-assignment-r90-results.zip.part000003` 20971326 bytes, member SHA-256 `fefed2ae11bd26ead45f80abe9de0c10e245d9206f4d9ff0475e7beace2d65f1`
- `baomai-qfl-assignment-r90-results.part000004.zip`, 20971520 bytes, SHA-256 `37462448a3d0b6e0264e85f00a65475f58c7eb4330f18a94bd95b8df2646bfe5`, member `baomai-qfl-assignment-r90-results.zip.part000004` 20971326 bytes, member SHA-256 `372317c89728fb9b5efc8ebb30d408830b910dabb8374e1511440414b68ec42e`
- `baomai-qfl-assignment-r90-results.part000005.zip`, 20971520 bytes, SHA-256 `cfc1328eb19004c979be42af18b1dece2f3a28684f80f247691e6769f77b57ae`, member `baomai-qfl-assignment-r90-results.zip.part000005` 20971326 bytes, member SHA-256 `f357af72c0db94723e2aef63e63a022f59ac77dc553b3e0d82e074b2300e4fe4`
- `baomai-qfl-assignment-r90-results.part000006.zip`, 20971520 bytes, SHA-256 `a703aaf3a1dc020134c347e48b10419899619ab2aaf802a392b496abe4317b06`, member `baomai-qfl-assignment-r90-results.zip.part000006` 20971326 bytes, member SHA-256 `c0c8bd8cd7d5a83870447eb9aecbdfcaa2ddb545d2fa39403f06587ab0f2d8c2`
- `baomai-qfl-assignment-r90-results.part000007.zip`, 20971520 bytes, SHA-256 `a575616702776119bf9620c99d8c4f74e5dd3d50ae8ff0a3989f881e39ca8e8e`, member `baomai-qfl-assignment-r90-results.zip.part000007` 20971326 bytes, member SHA-256 `92176e0ede7381ea1a13b0335f4669f3a6bec61e751dc3abc0118419725818e4`
- `baomai-qfl-assignment-r90-results.part000008.zip`, 3289183 bytes, SHA-256 `adddb675822b37485b7843e7be8492a4ee2d27f6cbf0b67581bc7d8688ebcf11`, member `baomai-qfl-assignment-r90-results.zip.part000008` 3288989 bytes, member SHA-256 `4e9423ed04836bd98103c72e6ed088b32d60d914e3c1bb6f4dff41e50ff51bda`

All pack files are ordinary git `100644` blobs, not Git LFS, and neither the full outer upload ZIP nor the reassembled inner results ZIP is committed.

This records the returned archive. It makes no accuracy or performance claim. It is development evidence only, not an automatic model promotion.
