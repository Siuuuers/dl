#!/usr/bin/env python3
"""Build the four-cell CPU notebook for fixed local-crop confirmation."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import analyze_targeted_crop_r72 as study
import analyze_crop_context_r71 as prior
import diagnose_current_proposals_r69 as current
from build_inference_ablation_r53_notebooks import cell


def build(source_commit, root):
    if re.fullmatch("[0-9a-f]{40}", source_commit) is None:
        raise ValueError("A complete published implementation commit is required")
    study.protocol(root)
    source_names = (*study.SOURCES, "build_targeted_crop_r72_notebook.py", "build_inference_ablation_r53_notebooks.py")
    sources = {"scripts/" + name: hashlib.sha256((root / "scripts" / name).read_bytes()).hexdigest() for name in source_names}
    fixed = [study.PROTOCOL_PATH, prior.PROTOCOL_PATH,
             *(str(Path(study.CONTROL_DIRECTORY) / name) for name in study.CONTROL_FILES)]
    fixed_hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in fixed}
    sparse = ["/scripts/", "/" + current.R68_PATH, "/" + str(Path(current.REFERENCE_PATH).parent) + "/",
              "/" + current.PROVENANCE_PATH, *("/" + name for name in fixed)]
    cells = [cell("markdown", """
        # Targeted crop confirmation

        **CPU only. Run all four code cells. No training is used.**

        This fixed comparison uses the PR158 reviewed-label and supplied-label
        checkpoints on the same 20 development photographs. The first arm keeps
        the established original/reflected outputs. The second applies the
        existing corner-agreement suppression rule. The third asks a local crop
        to confirm each proposed removal.

        Crops are triggered by predictions alone. A crop surrounds the entire
        connected group of overlapping predictions that contains a proposed
        removal. A minimum 256-pixel crop and one group-extent of surrounding
        context are used, then the crop is resized at input 768.

        Confirmation requires exactly one valid crop record overlapping either
        member of the proposed removal pair. It must overlap both members and
        agree with both of their accepted corners within five pixels. Crop
        outputs never replace coordinates or add detections. Surviving original
        records keep their coordinates, scores and order.

        The package retains all four reference evaluations and a direct trace
        of the supplied-label counterexample, new_000009/R012. A separate
        prediction-trigger coverage audit measures which existing missed fronts
        even lie inside the proposed windows. The comparison does not select a
        deployment default.
        """), cell("markdown", """
        ## 1 Load the immutable source and fixed protocol

        Source, verified inputs and outputs use separate directories. Existing
        edited source is preserved. Choose a fresh `BAOMAI_TARGETED_CROP_BASE`
        to run beside it. Source hashes, the protocol and saved CPU control are
        verified before inference.
        """), cell("code", f'''
        from pathlib import Path
        import hashlib, json, os, subprocess, sys

        SOURCE_COMMIT = "{source_commit}"
        SOURCE_HASHES = {sources!r}
        FIXED_HASHES = {fixed_hashes!r}
        BASE = Path(os.environ.get("BAOMAI_TARGETED_CROP_BASE", "/content/baomai-targeted-crop-r72")).resolve()
        SOURCE, WORK = BASE / "source", BASE / "work"
        INPUT_DIR, OUTPUT = WORK / "inputs", WORK / "targeted-crop"
        COVERAGE_OUTPUT = WORK / "trigger-coverage"
        BASE.mkdir(parents=True, exist_ok=True)
        ENV = {{**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0", "PYTHONDONTWRITEBYTECODE": "1"}}
        def run(command, cwd=None):
            subprocess.run(list(map(str, command)), cwd=cwd, env=ENV, check=True)
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=SOURCE, env=ENV, text=True).strip()
        if not (SOURCE / ".git").exists():
            if SOURCE.exists() and any(SOURCE.iterdir()):
                raise RuntimeError("Existing files preserved. Choose a fresh BAOMAI_TARGETED_CROP_BASE.")
            run(["git", "init", SOURCE])
            run(["git", "remote", "add", "origin", "https://github.com/Siuuuers/dl.git"], SOURCE)
            run(["git", "fetch", "--depth=1", "--filter=blob:none", "origin", SOURCE_COMMIT], SOURCE)
            run(["git", "sparse-checkout", "init", "--no-cone"], SOURCE)
            run(["git", "sparse-checkout", "set", *{sparse!r}], SOURCE)
            run(["git", "checkout", "--detach", SOURCE_COMMIT], SOURCE)
        def verify_source():
            if git("rev-parse", "HEAD") != SOURCE_COMMIT or git("status", "--porcelain", "--untracked-files=all"):
                raise RuntimeError("Source changed. Choose a fresh BAOMAI_TARGETED_CROP_BASE.")
            for name, expected in {{**SOURCE_HASHES, **FIXED_HASHES}}.items():
                if hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() != expected:
                    raise RuntimeError("Pinned file differs: " + name)
        verify_source()
        WORK.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(WORK / "runtime-config")
        ENV["YOLO_CONFIG_DIR"] = os.environ["YOLO_CONFIG_DIR"]
        print("Immutable source:", SOURCE_COMMIT)
        '''), cell("markdown", """
        ## 2 Verify the runtime, two checkpoints and existing photographs

        Existing Torch and torchvision installations are retained. CPU packages
        are installed if absent. Ultralytics, NumPy, OpenCV and Pillow use the
        recorded versions. Native source files and both checkpoint hashes are
        checked. Reuse verified cached inputs or download the immutable files.
        The coverage audit freezes its regions from predictions before using
        reference labels to measure their reach.
        """), cell("code", '''
        from importlib.util import find_spec
        from importlib.metadata import version, PackageNotFoundError
        if find_spec("torch") is None or find_spec("torchvision") is None:
            run([sys.executable, "-m", "pip", "install", "--quiet", "--index-url",
                 "https://download.pytorch.org/whl/cpu", "torch==2.10.0+cpu", "torchvision==0.25.0+cpu"])
        required = {"ultralytics": "8.4.182", "numpy": "2.4.6", "opencv-python": "5.0.0.93", "Pillow": "13.0.0"}
        def installed(name):
            try:
                return version(name)
            except PackageNotFoundError:
                return None
        missing = [name + "==" + expected for name, expected in required.items() if installed(name) != expected]
        if missing:
            constraints = WORK / "torch-constraints.txt"
            constraints.write_text("".join(name + "==" + version(name) + "\\n" for name in ("torch", "torchvision")))
            run([sys.executable, "-m", "pip", "install", "--quiet", "--constraint", constraints, *missing])
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(SOURCE / "scripts"))
        import analyze_targeted_crop_r72 as study
        plan = study.prepare(SOURCE, INPUT_DIR)
        runtime = study.current.native_runtime()
        coverage = study.coverage_study.coverage(SOURCE, INPUT_DIR, COVERAGE_OUTPUT)
        print("Frozen checkpoints:", plan["checkpoints"])
        print("Verified photographs:", len(plan["images"]))
        print("Runtime packages:", runtime["packages"])
        print("Prediction-trigger coverage:", json.dumps(coverage["trigger_coverage"], indent=2))
        '''), cell("markdown", """
        ## 3 Reproduce the baselines and run crop confirmation

        Reviewed-model native and two-view records must exactly reproduce the
        saved CPU baseline. The supplied-label model is compared with its
        earlier L4 return, with target and coordinate differences recorded.
        All three arms then use each model's same fresh CPU baseline.

        The run first makes 80 full-image calls. Crop calls are made only for
        components containing an existing proposed deletion. Boxes touching
        any artificial crop edge are excluded. Pre-clamp corner coordinates
        must be inside the crop before mapping to photograph coordinates.
        Model states and checkpoint files must remain unchanged.
        """), cell("code", '''
        summary, records = study.analyze(SOURCE, INPUT_DIR, OUTPUT, plan)
        study.write_outputs(SOURCE, OUTPUT, summary, records)
        from IPython.display import Markdown, display
        display(Markdown((OUTPUT / "results.md").read_text()))
        print("Reviewed-model baseline exact:", summary["reviewed_control_records_exact"])
        print("Recorded comparisons:", summary["record_counts"])
        print("Crop decisions:", json.dumps(summary["crop_counts"], indent=2))
        '''), cell("markdown", """
        ## 4 Verify and download the complete evidence

        Recheck source and saved members, then package all three arms for both
        models. The archive includes the coverage diagnostic, raw point
        validity decisions, confirmation decisions and the counterexample.
        It contains no new checkpoint or training labels.
        """), cell("code", '''
        verify_source()
        for name in ("coverage-summary.json", "coverage-groups.json.gz", "coverage-targets.json.gz", "coverage-inventory.json"):
            study.current.frozen(OUTPUT / name, (COVERAGE_OUTPUT / name).read_bytes())
        inventory = json.loads((OUTPUT / "inventory.json").read_bytes())
        for name in ("coverage-summary.json", "coverage-groups.json.gz", "coverage-targets.json.gz", "coverage-inventory.json"):
            data = (OUTPUT / name).read_bytes()
            inventory[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        (OUTPUT / "inventory.json").write_bytes(study.encoded(inventory))
        RESULT = study.package_results(OUTPUT, SOURCE_COMMIT)
        manifest = {"source_commit": SOURCE_COMMIT, "notebook_code_cells": 4,
                    "fresh_inference": True, "training": False, "optimizer_updates": 0,
                    "labels_changed": False, "threshold_search": False, "automatic_promotion": False,
                    "reviewed_control_records_exact": summary["reviewed_control_records_exact"],
                    "matrix_rows": len(summary["matrix"]),
                    "result": {"filename": RESULT.name, "bytes": RESULT.stat().st_size,
                               "sha256": hashlib.sha256(RESULT.read_bytes()).hexdigest()}}
        (WORK / "package-manifest.json").write_text(json.dumps(manifest, indent=2) + "\\n")
        print(json.dumps(manifest, indent=2))
        from IPython.display import FileLink
        try:
            from google.colab import files
        except ImportError:
            display(FileLink(str(RESULT)))
        else:
            files.download(str(RESULT))
        ''')]
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "source_commit": source_commit,
        "source_hashes": sources, "fixed_input_hashes": fixed_hashes,
        "fresh_inference": True, "training_required": False}, "nbformat": 4, "nbformat_minor": 5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    notebook = build(args.source_commit, root)
    for i, item in enumerate(notebook["cells"]):
        if item["cell_type"] == "code":
            compile("".join(item["source"]), f"cell-{i}", "exec")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, indent=1) + "\n")
    print(args.output, args.output.stat().st_size, "bytes, four code cells syntax checked")


if __name__ == "__main__":
    main()
