"""Record line-centre estimates for the user's R111 screenshot rectangles.

This independent review helper uses only user screenshots and their printed crop
bounds. It does not import a detector, predictions, matching code or outcome data.
Panel bounds were identified visually and are approximate screenshot coordinates;
the resulting native coordinates are inspection aids, not physical calibration.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
from PIL import Image
from scipy import ndimage


ROOT = Path(__file__).resolve().parents[1]
PANELS = {
    "V01": ([582, 578, 1120, 1200], [1170, 365, 1280, 493]),
    "V02": ([295, 582, 1348, 1206], [718, 408, 889, 509]),
    "V03": ([317, 585, 1369, 1208], [536, 397, 707, 498]),
    "V04": ([328, 592, 1381, 1215], [869, 601, 1040, 702]),
    "V05": ([323, 586, 1375, 1209], [616, 437, 787, 538]),
    "V06": ([325, 580, 1377, 1205], [614, 418, 785, 519]),
    "V07": ([298, 573, 1351, 1196], [429, 559, 600, 660]),
    "V08": ([317, 584, 1370, 1207], [431, 556, 602, 657]),
}
GREEN_ROIS = {"V05": [850, 930, 950, 1050], "V06": [720, 680, 1000, 860]}


def component_coordinates(mask, join_parts=False):
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    components = []
    for label in range(1, count + 1):
        yy, xx = np.where(labels == label)
        if len(xx) >= 100:
            components.append((len(xx), yy, xx))
    components.sort(key=lambda item: item[0], reverse=True)
    if not components:
        raise ValueError("Expected a marked rectangle")
    if join_parts:
        yy = np.concatenate([x[1] for x in components])
        xx = np.concatenate([x[2] for x in components])
    else:
        _, yy, xx = components[0]
    edges = []
    for values in (xx, yy):
        lo = float(np.median(values[values < values.min() + 6]))
        hi = float(np.median(values[values > values.max() - 6]))
        edges.append((lo, hi))
    return [edges[0][0], edges[1][0], edges[0][1], edges[1][1]]


records = []
for mark, (panel, crop) in PANELS.items():
    path = ROOT / "user-marks" / (mark + ".jpg")
    pixels = np.asarray(Image.open(path).convert("RGB"))
    r, g, b = [pixels[:, :, i].astype(int) for i in range(3)]
    roi = np.zeros(pixels.shape[:2], bool)
    roi[700:1100, :] = True
    masks = {
        "blue": (b > 140) & (g > 90) & (g < 200) & (b-r > 70)
        & (g-r > 40) & (b-g > 20) & roi,
    }
    if mark in GREEN_ROIS:
        x0, y0, x1, y1 = GREEN_ROIS[mark]
        roi = np.zeros(pixels.shape[:2], bool)
        roi[y0:y1, x0:x1] = True
        masks["green"] = (g > 115) & (g-r > 15) & (g-b > 15) & (np.abs(r-b) < 45) & roi
    for color, mask in masks.items():
        centers = component_coordinates(mask, join_parts=mark == "V08")
        native = []
        for value, axis in zip(centers, (0, 1, 0, 1)):
            native.append(crop[axis] + (value-panel[axis]) *
                          (crop[axis+2]-crop[axis]) / (panel[axis+2]-panel[axis]))
        records.append({
            "mark": mark, "color": color,
            "source_jpeg_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "approximate_screenshot_panel": panel,
            "printed_native_crop": crop,
            "line_center_screenshot_xyxy": centers,
            "mapped_native_xyxy": native,
            "nearest_integer_xyxy": np.rint(native).astype(int).tolist(),
        })

output = {
    "schema": "r111-independent-screenshot-line-centres-v1",
    "status": "inspection_aid_only",
    "native_image_pixels_used": False,
    "prediction_data_used": False,
    "manual_decisions": [
        "V01 right boundary is the original image edge, so retain xmax1280 even when the centre mapping rounds to1279.",
        "R041 xmax664.14 is within screenshot precision of the proposed right line; preserve it rather than introducing a0.14px edit.",
    ],
    "rectangles": records,
}
(Path(__file__).parent / "screenshot-line-centres.json").write_text(
    json.dumps(output, indent=2, sort_keys=True) + "\n"
)
print(json.dumps({"rectangles": len(records), "prediction_data_used": False}))
