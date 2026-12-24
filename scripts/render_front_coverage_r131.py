#!/usr/bin/env python3
"""Render the fixed six-photo visual screen without changing source pixels."""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/thesis/evidence/real-sample-r131"
SHAPE = ROOT / "docs/thesis/evidence/front-shape-r131"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def data_image(path, expected):
    raw = path.read_bytes()
    require(sha(raw) == expected, "Image hash differs: " + path.name)
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, default=EVIDENCE / "render.json")
    args = parser.parse_args()
    require(not args.output.resolve().is_relative_to(ROOT.resolve()), "Deliverable must be outside the Git project")
    selection_raw = (EVIDENCE / "selection.json").read_bytes()
    screen_raw = (EVIDENCE / "visual-screen.json").read_bytes()
    selection, screen = json.loads(selection_raw), json.loads(screen_raw)
    materialization = json.loads((EVIDENCE / "materialization.json").read_bytes())
    shape_meta = json.loads((SHAPE / "provenance.json").read_bytes())
    require(screen["selection_sha256"] == sha(selection_raw), "Screen/selection binding differs")
    require(materialization["selection_sha256"] == sha(selection_raw), "Materialization/selection binding differs")
    selected = selection["selected"]
    observations = {row["image_id"]: row for row in screen["observations"]}
    counts = {row["image_id"]: row["unreviewed_source_counts"] for row in materialization["rows"]}
    require(len(selected) == len(observations) == len(counts) == 6, "Expected complete six-photo screen")
    require(all(not row["training_admission"] and not row["annotation_complete"] for row in observations.values()),
            "This renderer is for the unqualified visual screen")
    esc = html.escape
    source_note = "https://github.com/Siuuuers/dl/blob/codex/r131-front-coverage-20261224/docs/thesis/research-front-coverage-r131.md"
    parts = ["""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cassette front coverage — R131</title>
<style>
:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f3f5f6;color:#182b36;font:17px/1.6 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:24px}header,section,article{background:#fff;border:1px solid #dce3e6;border-radius:12px;padding:24px;margin:0 0 22px}
h1,h2,h3{line-height:1.2;margin:0 0 16px}h1{font-size:clamp(28px,5vw,42px);max-width:850px}h2{font-size:26px}h3{font-size:21px}
p{margin:12px 0}a{color:#205f83}.eyebrow{color:#58717c;font-size:14px;letter-spacing:.06em;text-transform:uppercase}
.notice{border-left:4px solid #ca9249;padding:10px 16px;background:#fff7e9}.quiet{font-size:14px;color:#506773}
.fig{margin:20px 0 14px}img{display:block;width:100%;height:auto;border:1px solid #dce3e6;border-radius:5px}figcaption{font-size:14px;margin-top:8px;color:#506773}
table{border-collapse:collapse;width:100%;font-size:15px}th,td{padding:10px 9px;text-align:left;vertical-align:top;border-bottom:1px solid #dce3e6}
.scroll{overflow:auto}code{overflow-wrap:anywhere;font-size:14px}summary{cursor:pointer;font-weight:600}details{margin:16px 0}
nav{display:flex;flex-wrap:wrap;gap:10px 18px}ul{padding-left:22px}li{margin:8px 0}.tag{color:#77541e;font-size:15px;font-weight:650}
@media(max-width:650px){main{padding:12px}header,section,article{padding:17px}th,td{padding:7px}}@media print{body{background:white}main{max-width:none;padding:0}article{break-inside:avoid}nav{display:none}}
</style></head><body><main>
<header><div class="eyebrow">Thesis research · 24 December 2026 · R131</div>
<h1>Real appearances for partially visible cassette fronts</h1>
<p>Next question: can a small, completely reviewed real-image treatment reduce missed fronts without increasing total extras, at the same model, loss and operating point?</p>
<p class="notice"><strong>Historical R131 visual screen.</strong> At this stage all six photographs required complete annotation review. The subsequent <a href="https://github.com/Siuuuers/dl/blob/codex/r132-reviewed-fronts-20261224/docs/thesis/research-reviewed-fronts-r132.md">R132 review</a> contains the later row decisions and current holds. No recognition result is reported by this screen.</p>
<p>The fixed source sample contains two mostly exposed-front/context views and four with useful image-edge or gripper-overlap regions. Every original is shown below without a new overlay, enhancement or generated pixels.</p>
""", f'<p><a href="{source_note}">Full thesis note, research papers and experiment interpretation</a></p><nav>']
    parts += [f'<a href="#{esc(r["image_id"])}">{esc(r["image_id"])}</a>' for r in selected]
    parts += ["</nav></header><section><h2>Your shape reference</h2>",
        '<p><strong>R132 source correction:</strong> the screenshot matches our C01 proposed review of TRAIN new_000080, source row 8. Cyan boxes display saved annotations, not model predictions. The crossing line is the upper box edge of row 12; it does not split row 8 into two targets. The earlier pending-source question is resolved. The marked JPEG is not used to transfer precise coordinates.</p>',
        '<p>The visible face, its axis-aligned box and its actual lower physical corners are different geometric objects. Uniform physical size does not supply hidden boundaries.</p>',
        '<details><summary>Show the original marked illustration</summary>',
        f'<figure class="fig"><img src="{data_image(SHAPE / shape_meta["retained_file"], shape_meta["sha256"])}" alt="User-supplied orange outline over cyan rectangles"><figcaption>Original attachment, 1536 × 742. No editing or source-coordinate inference.</figcaption></figure></details></section>',
        '<section><h2>How these six were chosen</h2><p>Exclude the twelve previously reviewed white-box photographs; sort the remaining 308 by numeric filename suffix; select six fixed midpoint ranks. Current detector predictions, source corner counts and image pixels do not enter that rule. Intake object totals were visible during metadata inspection but were not used to select the images.</p>',
        '<p>Every JPEG and source TXT matches the retained November intake. Exact image hashes differ from current TRAIN and DEV. This does not establish independent recordings, rule out neighbouring frames, or validate the old source annotations.</p>',
        '<div class="scroll"><table><thead><tr><th>Image</th><th>Rank</th><th>Source rows</th><th>2 / 1 / 0 known corners</th></tr></thead><tbody>']
    for row in selected:
        c = counts[row["image_id"]]
        groups = c["known_corner_groups"]
        parts.append(f'<tr><td>{esc(row["image_id"])}</td><td>{row["eligible_pool_zero_based_rank"]}</td><td>{c["rows"]}</td><td>{groups["2"]} / {groups["1"]} / {groups["0"]}</td></tr>')
    parts += ['</tbody></table></div><p class="quiet">All source counts are unreviewed: 225 rows, including 20 with fewer than two known corners. They are not 20 newly qualified partial-front examples. Corner availability is not an occlusion percentage.</p></section>']
    for row in selected:
        identity = row["image_id"]
        observation = observations[identity]
        require(observation["image_sha256"] == row["image_sha256"], "Screen/image binding differs")
        regions = "; ".join("[" + ", ".join(map(str, region)) + "]" for region in observation["approximate_review_regions_xyxy_original_px"])
        github = f'https://github.com/an94-doll/embedding_vision/blob/{selection["upstream_commit"]}/{row["source_image_path"]}'
        parts += [f'<article id="{esc(identity)}"><h2>{esc(identity)}</h2>',
            f'<p class="tag">{esc(observation["screen_category"])}</p><p>{esc(observation["observation"])}</p>',
            f'<figure class="fig"><img loading="lazy" src="{data_image(args.images / (identity + ".jpg"), row["image_sha256"])}" alt="{esc(identity)} original unannotated photograph, 1280 by 720"><figcaption>Original JPEG, 1280 × 720. All displayed pixels come from the authenticated source.</figcaption></figure>',
            f'<p><strong>Review question:</strong> {esc(observation["remaining_question"])}</p>',
            f'<details><summary>Approximate review regions and original source</summary><p><code>{esc(regions)}</code></p><p class="quiet">Each region is [left, top, right, bottom] in original pixels. These locate areas to inspect; they are not proposed annotation boxes.</p><p><a href="{github}">Pinned original on GitHub</a></p><p class="quiet">SHA-256: <code>{row["image_sha256"]}</code></p></details></article>']
    parts += ['''<section><h2>What makes the next experiment useful</h2>
<ol><li>Review complete photographs and preserve every identifiable front; do not turn unresolved occupied regions into background.</li>
<li>Freeze one qualified image/label treatment and its exposure budget. Keep model, loss, added rotation and inference unchanged.</li>
<li>Use a short native pilot to check actual transformed labels before full training.</li>
<li>Report misses and total extras together, plus gained/lost identities and corner tradeoffs. A lower miss count with more extras remains a tradeoff.</li></ol>
<p>No new GPU run is needed for this completed screen. A training notebook becomes useful after the treatment is qualified and fixed.</p>
<h3>What the papers add</h3>
<p>Copy-Paste supports updating targets after occlusion. Context studies disagree across their different settings, so visual realism is not a universal proved requirement. C01 remains outside our selected gripper treatment; its seam has not been shown to reduce accuracy. The current quality-aware score is also not a calibrated probability that cassette material exists.</p>
<ul><li><a href="https://arxiv.org/abs/1604.08202">Amodal Instance Segmentation — Li and Malik, 2016</a></li>
<li><a href="https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/NIKITA_DVORNIK_Modeling_Visual_Context_ECCV_2018_paper.php">Modeling Visual Context is Key — Dvornik et al., 2018</a></li>
<li><a href="https://arxiv.org/html/2012.07177v2">Simple Copy-Paste — Ghiasi et al., 2021</a></li>
<li><a href="https://arxiv.org/abs/2006.04388">Generalized Focal Loss — Li et al., 2020</a></li>
<li><a href="https://arxiv.org/html/2309.00832v1">ObjectLab — Tkachenko et al., 2023</a></li></ul>
<p class="quiet">Root and a second reviewer inspected each sampled original. This packet is read-only and contains no JavaScript, external image requests, editable labels, model predictions or training export. All inherited R130 holds remain. The current development set's recording overlap and initializer exposure are unchanged.</p>
</section></main></body></html>''']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(parts), encoding="utf-8")
    receipt = {"schema": "front-coverage-r131-render-v1", "renderer_sha256": sha(Path(__file__).read_bytes()),
        "selection_sha256": sha(selection_raw), "visual_screen_sha256": sha(screen_raw),
        "shape_provenance_sha256": sha((SHAPE / "provenance.json").read_bytes()),
        "artifact": {"filename": args.output.name, "bytes": args.output.stat().st_size,
                     "sha256": sha(args.output.read_bytes())},
        "images_embedded_verbatim": 7, "source_pixels_edited": False, "javascript": False}
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt["artifact"]))


if __name__ == "__main__":
    main()
