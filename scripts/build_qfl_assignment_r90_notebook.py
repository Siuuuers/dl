#!/usr/bin/env python3
"""Build the four-cell, immutable-source QFL assignment diagnostic notebook."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from build_inference_ablation_r53_notebooks import cell
import analyze_qfl_assignment_r90 as study


def build(commit, driver_sha, template=False):
    if not template and (not re.fullmatch(r"[0-9a-f]{40}", commit)
                         or commit == "0" * 40
                         or not re.fullmatch(r"[0-9a-f]{64}", driver_sha)):
        raise ValueError("A complete published commit and driver SHA256 are required")
    hashes = study.source_files(study.ROOT)
    sparse = ["/scripts/", *["/" + name for name in hashes if not name.startswith("scripts/")]]
    cells = [cell("markdown", """
        # Understand the missed, duplicate and unmatched cassette detections

        **Choose a CPU runtime, then Run all four cells.** This diagnostic uses
        the exact native and QFL checkpoints from the completed paired loss
        experiment. It examines the same twenty development photographs, with
        no training and no optimizer updates.

        Our primary outcomes are missed fronts, duplicate detections and other
        unmatched outputs. Five-pixel corner accuracy is secondary and does not
        veto a detection improvement by itself. Known-corner availability and
        larger coordinate failures remain visible.

        The notebook records each native score and assignment before comparing
        BCE, QFL, a fixed global mixture and a background-only mixture at the
        same values. This asks whether unwanted outputs are weakly discouraged
        as background or receive positive targets. It does not change the
        detector, tune a threshold or establish a trained improvement.
        """), cell("markdown", """
        ## 1. Verify the published source

        The source, work and cache folders must be separate. For persistent
        work, set `BAOMAI_QFL_ASSIGNMENT_BASE` to an already mounted folder.
        `BAOMAI_QFL_ASSIGNMENT_CACHE` can reuse a previously verified cache.
        Existing incompatible source or results are preserved.
        """), cell("code", f'''
        from pathlib import Path
        import hashlib,json,os,re,subprocess,sys
        sys.dont_write_bytecode=True
        SOURCE_COMMIT="{commit}"
        DRIVER_SHA256="{driver_sha}"
        SOURCE_HASHES={hashes!r}
        if not re.fullmatch("[0-9a-f]{{40}}",SOURCE_COMMIT) or SOURCE_COMMIT=="0"*40:
            raise RuntimeError("This authoring template needs its published source pin. Use the final notebook.")
        BASE=Path(os.environ.get("BAOMAI_QFL_ASSIGNMENT_BASE","/content/baomai-qfl-assignment-r90")).resolve()
        SOURCE,WORK=BASE/"source",BASE/"work"
        CACHE=Path(os.environ.get("BAOMAI_QFL_ASSIGNMENT_CACHE",str(BASE/"cache"))).resolve()
        directories=(SOURCE,WORK,CACHE)
        for i,left in enumerate(directories):
            for right in directories[i+1:]:
                if left==right or left in right.parents or right in left.parents:
                    raise RuntimeError("Source, work and cache folders must be separate, with no nesting.")
        for directory in (BASE,WORK,CACHE):directory.mkdir(parents=True,exist_ok=True)
        ENV={{**os.environ,"GIT_LFS_SKIP_SMUDGE":"1","GIT_TERMINAL_PROMPT":"0","PYTHONDONTWRITEBYTECODE":"1","CUDA_VISIBLE_DEVICES":"","YOLO_CONFIG_DIR":str(WORK/"runtime-config")}}
        def run(command,cwd=None):
            subprocess.run(list(map(str,command)),cwd=cwd,env=ENV,check=True)
        def git(*args):
            return subprocess.check_output(["git",*args],cwd=SOURCE,env=ENV,text=True).strip()
        if not (SOURCE/".git").exists():
            if SOURCE.exists() and any(SOURCE.iterdir()):
                raise RuntimeError("Existing source preserved. Choose a fresh BAOMAI_QFL_ASSIGNMENT_BASE.")
            run(["git","init",SOURCE])
            run(["git","remote","add","origin","https://github.com/Siuuuers/dl.git"],SOURCE)
            run(["git","fetch","--depth=1","--filter=blob:none","origin",SOURCE_COMMIT],SOURCE)
            run(["git","sparse-checkout","init","--no-cone"],SOURCE)
            run(["git","sparse-checkout","set",*{sparse!r}],SOURCE)
            run(["git","checkout","--detach",SOURCE_COMMIT],SOURCE)
        def verify_source():
            if git("rev-parse","HEAD")!=SOURCE_COMMIT or git("status","--porcelain","--untracked-files=all"):
                raise RuntimeError("Different or changed source preserved. Choose a fresh base folder.")
            for name,expected in SOURCE_HASHES.items():
                path=SOURCE/name
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                    raise RuntimeError("Pinned source differs: "+name)
        SCRIPT=SOURCE/"scripts/analyze_qfl_assignment_r90.py"
        def command(action):
            verify_source()
            return [sys.executable,"-B",SCRIPT,action,"--root",SOURCE,"--work",WORK,
                    "--cache-dir",CACHE,"--source-commit",SOURCE_COMMIT,"--script-sha256",DRIVER_SHA256]
        verify_source()
        if hashlib.sha256(SCRIPT.read_bytes()).hexdigest()!=DRIVER_SHA256:
            raise RuntimeError("Pinned driver identity differs.")
        print("Verified source:",SOURCE_COMMIT)
        print("Results folder:",WORK)
        '''), cell("markdown", """
        ## 2. Prepare the exact inputs and run the guards

        This cell downloads and verifies the two original checkpoints, the
        returned evidence and the twenty original photographs. It retains the
        original 654-front reference as primary and the corrected 658-front
        reference as a separate sensitivity calculation on the same outputs.

        The runtime keeps its compatible Torch and torchvision pair. Native
        implementation files and the remaining package versions are pinned.
        Synthetic checks verify assignment observation, scalar derivatives and
        the distinction between zero-target foreground and background. No
        photograph passes through the model in this cell.

        A separate cached replay compares existing output rules by misses,
        duplicates and other unmatched outputs. It keeps each experiment and
        annotation reference separate and assigns no invented numeric error
        costs. Five-pixel corner accuracy does not veto a detection candidate.
        """), cell("code", '''
        from importlib.util import find_spec
        from importlib.metadata import version,PackageNotFoundError
        if find_spec("torch") is None or find_spec("torchvision") is None:
            run([sys.executable,"-m","pip","install","--quiet","--index-url",
                 "https://download.pytorch.org/whl/cpu","torch==2.10.0+cpu","torchvision==0.25.0+cpu"])
        required={"ultralytics":"8.4.182","opencv-python":"5.0.0.93","numpy":"2.4.6","Pillow":"13.0.0"}
        def installed(name):
            try:return version(name)
            except PackageNotFoundError:return None
        if any(installed(name)!=expected for name,expected in required.items()):
            constraints=BASE/"torch-constraints.txt"
            constraints.write_text("".join(f"{name}=={version(name)}"+chr(10) for name in ("torch","torchvision")))
            run([sys.executable,"-m","pip","install","--quiet","-c",constraints,
                 *[f"{name}=={expected}" for name,expected in required.items()]])
        run(command("prepare"))
        run([sys.executable,"-B",SOURCE/"scripts/analyze_detection_priorities_r90.py",
             "--root",SOURCE,"--output",WORK/"detection-priorities"])
        priorities=json.loads((WORK/"detection-priorities/summary.json").read_text())
        print("Cached priority replay:",priorities["status"],"| recipe rows:",priorities["total_recipe_rows"],
              "| new model forwards:",priorities["model_forwards"])
        print("Inputs and zero-forward guards verified. The next cell runs the frozen diagnostic.")
        '''), cell("markdown", """
        ## 3. Record the frozen model observations

        This is the only cell that performs image inference: exactly forty
        original-image forwards, two checkpoints times twenty photographs.
        Both native heads are collected from each forward. Reconstructing
        assignments against the two references reuses those predictions.

        Every raw classification logit and native foreground flag is retained.
        Original-view boxes and predicted corners supply assignment. Averaged
        corners remain outcome context. Case correspondence is checked against
        the archived outputs, with ambiguous or changed correspondence kept
        unavailable. All cases are retained, including the six QFL recoveries.

        Model parameters and buffers must remain unchanged. There is no
        augmentation, optimizer, parameter backward pass or automatic model
        promotion. A partial or completed result is preserved rather than
        overwritten. For a separate rerun, use a fresh base folder.
        """), cell("code", '''
        run(command("run"))
        summary=json.loads((WORK/"summary.json").read_text())
        print("Status:",summary["status"])
        print("Image forwards:",summary["image_forwards"],"| native branch observations:",summary["branch_images"])
        print("Assignment records:",summary["assignment_records"],"| optimizer updates:",summary["optimizer_updates"])
        print("Archived-output correspondence:",summary["correspondence"])
        '''), cell("markdown", """
        ## 4. Verify the saved observations and download

        Replay the objectives from saved logits, targets and masks without
        another model call. The result ZIP contains the numeric cache, case
        associations, summaries, source identities, cached priority replay and
        verification records.
        It includes no model weights. Small results download directly. Larger
        results download as one outer ZIP containing ordered part ZIPs, a
        manifest and the verification receipt. Each part stays within 20 MiB.

        If the downloaded filename ends in `-upload.zip`, extract only that
        outer ZIP and upload every part ZIP plus both JSON files together.
        Leave the part ZIPs wrapped. A filename ending in `-results.zip` can
        be uploaded directly. Keep the complete download.

        The summaries distinguish missed fronts, duplicates, other extras and
        useful recoveries. Corner outcomes remain secondary measurements.
        Direct logit derivatives describe a frozen current signal. They do not
        reconstruct historical training, measure shared-parameter gradient
        cancellation or prove that another loss would improve recognition.
        """), cell("code", '''
        run(command("verify"))
        summary=json.loads((WORK/"summary.json").read_text())
        verification=json.loads((WORK/"verification.json").read_text())
        print("Verification:",verification["status"])
        print("Primary priorities: missed fronts, duplicates and other unmatched outputs.")
        print("The complete cached groups and case-level evidence are included in the ZIP.")
        verify_source()
        packaged=json.loads(subprocess.check_output(
            [sys.executable,"-B",str(SOURCE/"scripts/package_qfl_assignment_return_r90.py"),
             "--work",str(WORK)],env=ENV,text=True))
        ARTIFACT=Path(packaged["download_path"])
        print("Return format:",packaged["mode"],"| part ZIPs:",packaged["part_count"])
        print("Verified result SHA256:",verification["archive_sha256"])
        if not ARTIFACT.is_file():raise RuntimeError("Verified result archive is missing.")
        from IPython.display import FileLink,display
        try:from google.colab import files
        except ImportError:display(FileLink(str(ARTIFACT)))
        else:files.download(str(ARTIFACT))
        ''')]
    for entry in cells:
        if entry["cell_type"] == "code":
            compile("".join(entry["source"]), "r90-notebook-cell", "exec")
    return {"nbformat": 4, "nbformat_minor": 5, "cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "experiment": "qfl-assignment-r90",
        "status": "prepared-awaiting-source-pin" if template else "prepared-not-executed",
        "source_commit": commit, "driver_sha256": driver_sha, "code_cells": 4,
        "image_forwards": 40, "branch_images": 80, "assignment_records": 160,
        "training": False, "automatic_promotion": False,
        "primary_priorities": ["missed_fronts", "duplicate_outputs", "other_unmatched_outputs"],
        "five_pixel_corner_accuracy": "secondary"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--template", action="store_true")
    args = parser.parse_args()
    driver = study.sha(study.ROOT / "scripts/analyze_qfl_assignment_r90.py")
    if not args.template:
        if not args.source_commit:
            raise ValueError("Published --source-commit is required")
        for name, expected in study.source_files(study.ROOT).items():
            data = subprocess.check_output(["git", "show", args.source_commit + ":" + name], cwd=study.ROOT)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("Published source differs: " + name)
    notebook = build("AWAITING_PUBLICATION" if args.template else args.source_commit,
                     driver, args.template)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, indent=1) + "\n")
    print(json.dumps({"path": str(args.output), "status": notebook["metadata"]["status"],
                      "source_commit": notebook["metadata"]["source_commit"],
                      "driver_sha256": driver, "code_cells": 4, "executed_image_forwards": 0}))


if __name__ == "__main__":
    main()
