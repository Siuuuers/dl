#!/usr/bin/env python3
"""Build the four-cell, immutable-source paired one-to-one background notebook."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from build_inference_ablation_r53_notebooks import SPARSE as ORIGINAL_SPARSE, cell

SPARSE = [*ORIGINAL_SPARSE, '/data/reviews/fronts-2026-11-29-r73/',
          '/docs/thesis/evidence/one2one-background-r95/protocol.json',
          '/docs/thesis/evidence/one2one-background-r95/protection-identities.json']


def build(source_commit, driver_sha, template=False):
    if not re.fullmatch('[0-9a-f]{40}', source_commit) or not re.fullmatch('[0-9a-f]{64}', driver_sha):
        raise ValueError('A complete source commit and driver SHA256 are required')
    cells = [cell('markdown', '''
        # Test background exponent one for cassette recognition

        The preceding half-BCE experiment reduced extra outputs but lost nine
        previously detected fronts at the fixed cutoff. This experiment tests
        whether less pressure on very low-score background assignments preserves
        useful partial fronts while still controlling unwanted outputs.

        **Select one GPU runtime, then Run all.** This paired experiment compares
        the existing quality-focal objective with focal exponent one on
        actual background assignments in the one-to-one branch. Both branches
        of the baseline, all assigned foreground, and the candidate one-to-many
        branch keep QFL beta 2.
        Foreground with a zero soft target remains foreground.

        Both fresh arms receive the same 142 photographs and reviewed labels,
        initializer, seed and consumed augmented tensors. Native assignment and
        geometry-loss algorithms stay intact. Assignments can evolve differently
        after optimization. Global gradient clipping remains active and may couple
        the effective updates across parameter groups.

        This is a prepared experiment, not evidence of improvement. The main
        outcomes are missed fronts, duplicates and other extras. Five-pixel corner
        accuracy is secondary. The twenty evaluation photographs are development
        images. No model is automatically promoted.
        '''), cell('markdown', '''
        ## 1 Load the fixed implementation

        The notebook checks an immutable source commit and its complete Python
        dependency closure. An incompatible existing source directory is preserved.
        Set `BAOMAI_ONE2ONE_BACKGROUND_R95_BASE` to a fresh directory for a separate run.
        Run all mounts Google Drive and keeps verified completed-arm backups there.
        Drive backup does not prevent Colab from dropping the VM.
        '''), cell('code', f'''
        from pathlib import Path
        import hashlib, json, os, subprocess, sys
        sys.dont_write_bytecode = True
        from google.colab import drive
        drive.mount("/content/drive")
        mounted = Path("/content/drive/MyDrive")
        if not mounted.is_dir():
            raise RuntimeError("Google Drive did not mount. Refusing to train on ephemeral /content only.")
        os.environ["BAOMAI_R95_BACKUP"] = str(mounted / "baomai-one2one-background-r95")
        Path(os.environ["BAOMAI_R95_BACKUP"]).mkdir(parents=True, exist_ok=True)

        SOURCE_COMMIT = "{source_commit}"
        DRIVER_SHA256 = "{driver_sha}"
        BASE = Path(os.environ.get("BAOMAI_ONE2ONE_BACKGROUND_R95_BASE", "/content/baomai-one2one-background-r95")).resolve()
        SOURCE, WORK = BASE / "source", BASE / "work"
        CACHE = Path(os.environ.get("BAOMAI_R95_CACHE", "/content/baomai-r95-cache")).resolve()
        ASSETS = CACHE / "assets"
        BASE.mkdir(parents=True, exist_ok=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        ENV = {{**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0", "PYTHONDONTWRITEBYTECODE": "1"}}
        def run(command, cwd=None):
            subprocess.run(list(map(str, command)), cwd=cwd, env=ENV, check=True)
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=SOURCE, env=ENV, text=True).strip()
        if not (SOURCE / ".git").exists():
            if SOURCE.exists() and any(SOURCE.iterdir()):
                raise RuntimeError("Existing source preserved. Choose a fresh BAOMAI_ONE2ONE_BACKGROUND_R95_BASE.")
            run(["git", "init", SOURCE])
            run(["git", "remote", "add", "origin", "https://github.com/Siuuuers/dl.git"], SOURCE)
            run(["git", "fetch", "--depth=1", "--filter=blob:none", "origin", SOURCE_COMMIT], SOURCE)
            run(["git", "sparse-checkout", "init", "--no-cone"], SOURCE)
            run(["git", "sparse-checkout", "set", *{SPARSE!r}], SOURCE)
            run(["git", "checkout", "--detach", SOURCE_COMMIT], SOURCE)
        if git("rev-parse", "HEAD") != SOURCE_COMMIT or git("status", "--porcelain", "--untracked-files=all"):
            raise RuntimeError("Changed source preserved. Choose a fresh BAOMAI_ONE2ONE_BACKGROUND_R95_BASE.")
        run(["git", "sparse-checkout", "init", "--no-cone"], SOURCE)
        run(["git", "sparse-checkout", "set", *{SPARSE!r}], SOURCE)
        SCRIPT = SOURCE / "scripts/run_one2one_background_r95.py"
        assert hashlib.sha256(SCRIPT.read_bytes()).hexdigest() == DRIVER_SHA256
        def command(action, *extra):
            return [sys.executable, "-B", SCRIPT, action, "--root", SOURCE, "--work", WORK,
                    "--source-revision", SOURCE_COMMIT, "--script-sha256", DRIVER_SHA256, *extra]
        run(command("source-check"))
        print("Verified source:", SOURCE_COMMIT)
        print("Results:", WORK)
        print("Completed-arm backup:", Path(os.environ["BAOMAI_R95_BACKUP"]) / "one2one-background-r95")
        '''), cell('markdown', '''
        ## 2 Prepare data and check the objective

        This cell verifies photograph, annotation and initializer hashes, then
        constructs both real loaders. A bounded CPU guard uses two training
        photographs and a synthetic blank to check the actual native criterion,
        assignment-mask routing, loss values and derivatives. It also checks empty
        batches, foreground targets equal to zero, missing-corner behavior and
        agreement of the baseline with existing QFL. It performs zero optimizer
        updates and does not estimate recognition accuracy.
        '''), cell('code', '''
        from importlib.metadata import version
        import torch
        constraints = BASE / "torch-constraints.txt"
        constraints.write_text("".join(f"{name}=={version(name)}\\n" for name in ("torch", "torchvision")))
        run([sys.executable, "-m", "pip", "install", "--quiet", "-c", constraints,
             "ultralytics==8.4.182", "opencv-python==5.0.0.93", "numpy==2.4.6", "Pillow==13.0.0"])
        sys.path.insert(0, str(SOURCE / "scripts"))
        import audit_additional_front_pilot_r47_results as prior
        ARCHIVE = prior.obtain_archive(CACHE / "pr137")
        run(command("prepare", "--archive", ARCHIVE, "--inputs-dir", ASSETS, "--download-inputs"))
        run(command("cpu-loader", "--archive", ARCHIVE))
        run(command("loss-guard", "--archive", ARCHIVE, "--inputs-dir", ASSETS))
        run(command("verify-cpu", "--archive", ARCHIVE))
        print("Verified: identical 142-photo / 3999-front training sets, including 13 empty photographs.")
        print("Native criterion and CPU loader gates passed. No training accuracy has been measured.")
        '''), cell('markdown', '''
        ## 3 Train the matched pair

        A disposable four-batch GPU trial must show finite gradients and real
        updates. Each complete arm then starts afresh from epoch 173 and runs
        thirty epochs with seed 46, batch four, input size 1280 and native FP32
        AdamW. Actual receipts must show 1,080 batches, eighty optimizer updates
        and 4,260 image presentations per arm. Native accumulation, clipping,
        branch scheduling and EMA behavior remain in place.

        The final epoch checkpoint is fixed in advance. Every consumed image and
        target tensor is fingerprinted and compared between arms. Completed
        compatible arms can be resumed after verification. Interrupted partial
        training is preserved and is not continued as if it were a fresh arm.
        A runtime or GPU change can make a completed backup incompatible.
        The Drive folder mounted above is passed as `--backup-dir`.
        '''), cell('code', '''
        import torch
        assert torch.cuda.is_available(), "Select one GPU runtime before training."
        backup = os.environ.get("BAOMAI_R95_BACKUP")
        if not backup:
            raise RuntimeError("BAOMAI_R95_BACKUP is unset. Refusing to train on ephemeral /content only.")
        extra = ["--backup-dir", str(Path(backup).resolve() / "one2one-background-r95")]
        run(command("run-pair", "--archive", ARCHIVE, *extra))
        for role in ("reference", "candidate"):
            receipt = json.loads((WORK / role / "receipt.json").read_text())
            print(role, receipt["status"], "epochs", len(receipt["epochs"]),
                  "updates", receipt["steps"], "presentations", receipt["images"])
        print("Both completed arms passed paired initializer, sample-order and consumed-tensor checks.")
        '''), cell('markdown', '''
        ## 4 Evaluate both heads and download the evidence

        Both unfused final checkpoints process the same twenty original images.
        Each shared forward records both native heads. The one-to-one output uses
        native top-300 selection, strict score above 0.25 and postclip suppression
        above IoU 0.50. The one-to-many comparator retains its native IoU 0.70 NMS
        and the established postclip 0.70 then 0.50 sequence.

        All outputs are freshly matched under the R73 primary reference and R50
        sensitivity reference. The return records gained and lost front identities,
        duplicate owners, unmatched rows, known-corner results, all eighteen useful
        background protection cases, the twenty-one current misses and all six
        original QFL recovery identities, and the fixed PR168 loss/recovery/residual
        identities recorded before this experiment. These historical identities are monitored
        again, not assumed to retain their old predictions or assignments.

        Saved native-stage arrays, predictions, suppression and score replay must
        pass before packaging. The single upload ZIP contains bounded, verified evidence-part wrappers and
        both complete checkpoints in verified small modelpart ZIPs. Extract it and
        upload its contents together to the results PR.
        '''), cell('code', '''
        run(command("evaluate", "--archive", ARCHIVE))
        run(command("verify-evaluation", "--archive", ARCHIVE))
        run(command("package", "--archive", ARCHIVE))
        run(command("verify-return", "--archive", ARCHIVE))
        result = json.loads((WORK / "evaluation/summary.json").read_text())
        for reference in ("r73", "r50"):
            print("Annotation reference:", reference)
            for role in ("reference", "candidate"):
                for head in ("one2one", "one2many"):
                    row = result["measurement"]["references"][reference][role][head]
                    counts = row["detection"]
                    print(role, head, "misses", counts["fn"], "duplicates", counts["duplicate_fp"],
                          "other extras", counts["other_fp"], "complete-pair result", row["pairs"])
        RETURN = WORK / "baomai-one2one-background-r95-upload.zip"
        from IPython.display import FileLink, display
        try:
            from google.colab import files
        except ImportError:
            display(FileLink(str(RETURN)))
        else:
            files.download(str(RETURN))
        ''')]
    return {'cells': cells, 'nbformat': 4, 'nbformat_minor': 5, 'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'}, 'source_commit': source_commit, 'driver_sha256': driver_sha,
        'experiment': 'one2one-background-r95', 'prepared_not_executed': True,
        'training_required': True, 'accuracy_result_available': False, 'template': template,
        'colab': {'name': 'baomai_one2one_background_r95.ipynb', 'provenance': []}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--template', action='store_true', help='Build a non-deliverable template before publishing source')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    import run_one2one_background_r95 as driver
    if not args.template:
        for name, expected in driver.local_source_files(root).items():
            data = subprocess.check_output(['git', 'show', args.source_commit + ':' + name], cwd=root)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError('Requested immutable source differs: ' + name)
    notebook = build(args.source_commit, driver.sha(root / 'scripts/run_one2one_background_r95.py'), args.template)
    target = args.output or root / 'notebooks/baomai_one2one_background_r95.ipynb'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(notebook, indent=1) + '\n')
    print(json.dumps({'path': str(target), 'source_commit': args.source_commit,
                      'driver_sha256': notebook['metadata']['driver_sha256'], 'template': args.template}))


if __name__ == '__main__':
    main()
