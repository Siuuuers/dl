# Visible-boundary correction for new_000090/R039

This evaluation reference changes the right edge of one visible-front box from x = 620 to x = 615 in the original 1280 by 720 photograph. The green mark supplied by the user identifies the last visible frontal material. The blue alternative, approximately x = 611, would cut off the upper visible rim to exclude gripper pixels elsewhere inside the rectangle.

The box is the axis-aligned envelope of visible target material. An occluder may occupy part of that rectangle beside a sloping boundary. It must not determine the outer extent. The actual lower-right corner is hidden and remains unavailable. The left corner and other box sides retain their observed locations.

The [amendment](amendment.json) records the exact row and geometry. The [manifest](manifest.json) binds all 20 label files and original photographs. There are 658 fronts, comprising 18 with no known corner, 57 with one and 583 with two.

This is a correction to the evaluation reference. The accompanying saved-prediction replay separates its effect from model inference changes. The [research and result note](../../../docs/thesis/research-boundary-context-r73.md) explains the crop trigger, context-window comparison and interpretation.
