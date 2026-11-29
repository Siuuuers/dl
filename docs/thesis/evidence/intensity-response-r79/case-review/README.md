# Exact-pixel case panels for the returned intensity probe

These three displays compare the unchanged photograph with the exact 0.8 and 1.2 gain transformations. The top row contains pixels without overlays. The lower row adds the fixed reference and selected retained prediction. Each image is enlarged using nearest-neighbour display, with a common crop rectangle across all gains. These are display crops only. The experiment used full-image inference.

| Panel | Fixed checkpoint | What the displayed case establishes |
| --- | --- | --- |
| [new_000008/R011](new_000008-R011.png) | Seed 47, native decay | The reference remains detected, but darkening changes the averaged left/right errors from 3.25/5.92 px to 16.22/18.66 px. Brightening gives 2.79/5.10 px. The same reference loses ten-pixel complete-pair success under darkening in all four checkpoints. |
| [new_000007/R013](new_000007-R013.png) | Seed 47, native decay | The approximately 74.5 × 10 px front at the top image boundary is matched in the control and darkened inputs, but missed after brightening. The displayed best-overlap retained prediction has IoU 0.151612 and may describe neighbouring material. It is not an accepted match to this front. Both seed-47 checkpoints lose this reference after brightening. |
| [new_000011/R059](new_000011-R059.png) | Seed 46, constant weight | The closest retained box changes from IoU 0.4944036661 to an accepted match at 0.5000215663 after brightening. This is a narrow threshold crossing. The known right-corner error of the accepted output is 0.9443 px. The left physical corner remains unavailable. |

Green identifies the reference box and the observed reference corners. Orange identifies the selected prediction and its points corresponding to known reference corners. A solid orange box is the accepted match. A dashed orange box is the retained prediction with greatest overlap when the reference was missed. Distances displayed for such unmatched candidates are descriptive and are not official matched-corner errors. The photographs, annotations and output arrays remain unchanged.

The panels establish changes in recorded outputs under a specified pixel intervention. They do not establish that gain caused a particular internal candidate-stage failure, that clipping alone caused the change, or that the nearest retained prediction depicts the missed physical front.

The builder also independently counts clipping in each fixed reference rectangle, using original-image pixel centres and half-open box membership. At gain 1.2, new_000007/R013 has 168 of 740 pixels (22.7027%) with at least one pre-rounding channel value above 255, compared with 2.08084% for its full photograph. The other two reference regions have no clipped pixels under that gain. Both seed-46 checkpoints retain R013 after brightening, so this local clipping observation does not establish that clipping alone caused the two seed-47 losses. These counts refer to newly clipped values, not all pixels already at 255.

## Reproduction and checks

Run `build_panels.py` with `--repo` pointing to the repository, `--return-dir` to the safely extracted PR161 return, `--images` to the original PNG folder and `--out` to this directory. It requires NumPy, Pillow and Matplotlib and performs zero model forwards.

The builder uses the independent case identities and the independently verified replay outputs. It recomputes IoU and known-corner distances. All nine transformed-image BGR byte hashes must equal the returned photometry records, including all three unchanged controls. The full selected records, crop coordinates, input hashes, source-file hash and output-image hashes are saved in [case-data.json](case-data.json).

All three complete final panels have been visually inspected for readable titles, explicit model/view labels, unclipped axes and legends, shared image geometry, and separation of unmarked pixels from overlays. The [visual receipt](visual-review.json) binds that inspection to their exact files.
