#!/usr/bin/env python3
"""Build a four-cell CPU notebook for the fixed context-window comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import analyze_crop_margin_r73 as study
from build_inference_ablation_r53_notebooks import cell


def build(source_commit, root):
    if re.fullmatch('[0-9a-f]{40}',source_commit) is None:
        raise ValueError('A complete published source commit is required')
    study.protocol(root)
    prior = study.prior
    names = (*study.SOURCES,'build_crop_margin_r73_notebook.py','build_inference_ablation_r53_notebooks.py')
    sources = {'scripts/'+n:hashlib.sha256((root/'scripts'/n).read_bytes()).hexdigest() for n in names}
    fixed = [study.PROTOCOL_PATH,study.ARCHIVE_PATH,prior.PROTOCOL_PATH,prior.crop.PROTOCOL_PATH,
             *(str(Path(prior.CONTROL_DIRECTORY)/n) for n in prior.CONTROL_FILES),
             *(p.relative_to(root).as_posix() for p in sorted((root/study.REFERENCE_ROOT).rglob('*')) if p.is_file())]
    fixed_hashes = {n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in fixed}
    sparse = ['/scripts/','/'+prior.current.R68_PATH,'/'+str(Path(prior.current.REFERENCE_PATH).parent)+'/',
              '/'+prior.current.PROVENANCE_PATH,*('/'+n for n in fixed)]
    cells = [cell('markdown', '''
        # A fixed 10% crop-margin comparison

        **CPU only. Run all four code cells. No training.**

        This notebook changes one crop-window rule from the completed R72
        experiment. It pads the union of the competing boxes by 10% per side,
        then retains the existing square shape and minimum 256-pixel side.
        These constraints make six of the nine windows exactly unchanged.
        Their saved outputs are reused. Only three windows need new inference.

        Two repeated old windows, one per checkpoint, must exactly reproduce
        their archived predictions, input tensors and unclipped coordinates
        before the three new windows run. There are five recorded crop calls
        and two separate zero-image model-setup calls.

        Both models retain the same full-image records, proposed removals,
        confidence and overlap thresholds, four-edge filter and crop-confirmation
        rule. A crop can approve an existing removal. It cannot add a detection
        or replace surviving coordinates. The fixed input size is 768, so changing
        crop extent changes context and object magnification together.

        Results are scored against both the earlier r67 reference and r73,
        which revises one partial front's right box edge. The photographs are
        the existing development collection. This comparison selects no default.
        '''),cell('markdown','''
        ## 1 Load and verify the published source

        The source, cached inputs and new output use separate directories.
        Choose a fresh `BAOMAI_CROP_MARGIN_BASE` if a previous source checkout
        or output has been edited. The source pin and all fixed input hashes
        are checked before any inference.
        '''),cell('code',f'''
        from pathlib import Path
        import hashlib, json, os, subprocess, sys
        SOURCE_COMMIT = "{source_commit}"
        SOURCE_HASHES = {sources!r}
        FIXED_HASHES = {fixed_hashes!r}
        BASE = Path(os.environ.get("BAOMAI_CROP_MARGIN_BASE", "/content/baomai-crop-margin-r73")).resolve()
        SOURCE, WORK = BASE / "source", BASE / "work"
        INPUT_DIR, OUTPUT = WORK / "inputs", WORK / "crop-margin"
        BASE.mkdir(parents=True,exist_ok=True)
        ENV = {{**os.environ,"GIT_LFS_SKIP_SMUDGE":"1","GIT_TERMINAL_PROMPT":"0","PYTHONDONTWRITEBYTECODE":"1"}}
        def run(command,cwd=None):
            subprocess.run(list(map(str,command)),cwd=cwd,env=ENV,check=True)
        def git(*args):
            return subprocess.check_output(["git",*args],cwd=SOURCE,env=ENV,text=True).strip()
        if not (SOURCE/".git").exists():
            if SOURCE.exists() and any(SOURCE.iterdir()):
                raise RuntimeError("Existing source preserved. Choose a fresh BAOMAI_CROP_MARGIN_BASE.")
            run(["git","init",SOURCE])
            run(["git","remote","add","origin","https://github.com/Siuuuers/dl.git"],SOURCE)
            run(["git","fetch","--depth=1","--filter=blob:none","origin",SOURCE_COMMIT],SOURCE)
            run(["git","sparse-checkout","init","--no-cone"],SOURCE)
            run(["git","sparse-checkout","set",*{sparse!r}],SOURCE)
            run(["git","checkout","--detach",SOURCE_COMMIT],SOURCE)
        def verify_source():
            if git("rev-parse","HEAD")!=SOURCE_COMMIT or git("status","--porcelain","--untracked-files=all"):
                raise RuntimeError("Source changed. Choose a fresh BAOMAI_CROP_MARGIN_BASE.")
            for name,expected in {{**SOURCE_HASHES,**FIXED_HASHES}}.items():
                if hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()!=expected:
                    raise RuntimeError("Pinned input differs: "+name)
        verify_source()
        WORK.mkdir(parents=True,exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(WORK/"runtime-config")
        ENV["YOLO_CONFIG_DIR"] = os.environ["YOLO_CONFIG_DIR"]
        print("Published source:",SOURCE_COMMIT)
        '''),cell('markdown','''
        ## 2 Verify the CPU runtime, models, photographs and geometry

        This comparison pins the recorded CPU package versions. It installs
        missing or differing packages in this notebook environment. Cached
        checkpoints and photographs are reused only when their hashes agree.
        This cell checks all nine windows and reports the three that change.
        '''),cell('code','''
        from importlib.metadata import version, PackageNotFoundError
        def installed(name):
            try:
                return version(name)
            except PackageNotFoundError:
                return None
        if installed("torch")!="2.10.0+cpu" or installed("torchvision")!="0.25.0+cpu":
            run([sys.executable,"-m","pip","install","--quiet","--index-url","https://download.pytorch.org/whl/cpu",
                 "torch==2.10.0+cpu","torchvision==0.25.0+cpu"])
        required={"ultralytics":"8.4.182","numpy":"2.4.6","opencv-python":"5.0.0.93","Pillow":"13.0.0"}
        missing=[name+"=="+expected for name,expected in required.items() if installed(name)!=expected]
        if missing:
            constraints=WORK/"torch-constraints.txt"
            constraints.write_text("torch==2.10.0+cpu\\ntorchvision==0.25.0+cpu\\n")
            run([sys.executable,"-m","pip","install","--quiet","--constraint",constraints,*missing])
        sys.dont_write_bytecode=True
        sys.path.insert(0,str(SOURCE/"scripts"))
        import analyze_crop_margin_r73 as study
        plan=study.prepare(SOURCE,INPUT_DIR)
        _,ledger=study.geometry(study.load_prior(SOURCE))
        print("Verified checkpoints:",plan["checkpoints"])
        print("Changed windows:",json.dumps([r for r in ledger if r["changed"]],indent=2))
        print("Exactly reused windows:",sum(r["reuse_r72_crop_records"] for r in ledger))
        '''),cell('markdown','''
        ## 3 Check the two controls and run three changed windows

        Both old-window control predictions must match exactly before any new
        window inference begins. The completed full-image baseline and six
        identical crop outputs come from the verified R72 archive. Model states,
        source files, reference labels and surviving prediction records remain
        fixed throughout the comparison.
        '''),cell('code','''
        summary,records=study.analyze(SOURCE,INPUT_DIR,OUTPUT,plan)
        study.write_outputs(SOURCE,OUTPUT,summary,records)
        print("Exact old-window controls:",summary["old_window_controls_exact"])
        print("Recorded crop calls:",summary["crop_calls"],"including",summary["changed_window_calls"],"changed windows")
        print("Confirmed removals:",summary["crop_confirmations"])
        for row in summary["matrix"]:
            print(row["reference"],row["model"],row["variant"],
                  "misses",row["missed"],"extras",row["extras"],"duplicates",row["duplicates"],
                  "5px",row["within5"],"10px",row["within10"])
        '''),cell('markdown','''
        ## 4 Verify and download the complete result archive

        The package includes the fixed protocol, crop geometry and reuse ledger,
        the two runtime checks, all five crop traces, confirmation decisions,
        four arms for both models, both reference versions and paired outcomes.
        It contains no trained checkpoint.
        '''),cell('code','''
        verify_source()
        RESULT=study.package_results(OUTPUT,SOURCE_COMMIT)
        manifest={"source_commit":SOURCE_COMMIT,"code_cells":4,"training":False,"optimizer_updates":0,
                  "labels_changed_by_experiment":False,"automatic_promotion":False,
                  "crop_calls":5,"changed_window_calls":3,"unchanged_groups_reused":6,
                  "result":{"filename":RESULT.name,"bytes":RESULT.stat().st_size,
                            "sha256":hashlib.sha256(RESULT.read_bytes()).hexdigest()}}
        (WORK/"package-manifest.json").write_text(json.dumps(manifest,indent=2)+"\\n")
        print(json.dumps(manifest,indent=2))
        from IPython.display import FileLink, display
        try:
            from google.colab import files
        except ImportError:
            display(FileLink(str(RESULT)))
        else:
            files.download(str(RESULT))
        ''')]
    return {'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python'},'source_commit':source_commit,'source_hashes':sources,
        'fixed_input_hashes':fixed_hashes,'training_required':False},'nbformat':4,'nbformat_minor':5}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-commit',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    notebook=build(args.source_commit,Path(__file__).resolve().parents[1])
    for i,item in enumerate(notebook['cells']):
        if item['cell_type']=='code':
            compile(''.join(item['source']),f'cell-{i}','exec')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(notebook,indent=1)+'\n')
    print(args.output,args.output.stat().st_size,'bytes, four code cells syntax checked')


if __name__=='__main__':
    main()
