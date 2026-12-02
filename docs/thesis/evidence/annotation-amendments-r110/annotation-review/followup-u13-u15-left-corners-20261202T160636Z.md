# U13/U15 visible left-corner follow-up

Date: 2026-12-02 16:06:36 UTC. This addendum preserves the frozen initial review.

## Recommendation

Dedicated original-pixel magnification supports restoring only the left semantic corner for each user-marked narrow front:

| Attachment | Image | Left corner | Right corner |
|---|---|---|---|
| U13 | new_000086 | [505,617,2] | [0,0,0] |
| U15 | new_000088 | [508,614,2] | [0,0,0] |

At each location, the pale face has an observable turn from its left edge into a short lower edge against dark rack/background. The turn lies to the left of the brown finger boundary. It is therefore not merely an intersection with the finger occluder. Source blur leaves approximately±2pixels of visual coordinate uncertainty. The hidden right endpoint remains unknown. No complete pair is added.

This revises the initial conservative both-unknown recommendation after a focused20x nearest-neighbour inspection of source crops [499,590,522,626] and [502,587,524,622]. No generated detail or restoration was used.

## Historical lineage

The parent training-lineage audit reports prior R37/R057 left corners [505.25,616.95] for new86 and [507.91,613.93] for new88, with right endpoints unknown. These rows were subsequently excluded at R38 under an earlier user request. I independently checked that scripts/front_review_r38.py lists both image/R057 identities in DELETIONS. The old R37 manifest is absent from this checkout, so exact historical coordinates are attributed to that parent audit. Current integer coordinates are supported by current source-pixel inspection, not copied automatically from the old review.

No accepted label file was edited. No model call, matching replay or amended-label score outcome was used in this decision.
