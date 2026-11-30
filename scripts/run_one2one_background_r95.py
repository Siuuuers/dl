#!/usr/bin/env python3
"""Paired QFL versus one-to-one native-background exponent one with fixed supervision."""
import argparse
import ast
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
import run_partial_classification_r51 as base
import run_additional_front_pilot_r47 as r47
import rebuild_additional_front_pilot_r45 as r45
import audit_additional_front_pilot_r47_results as prior
import run_training_label_comparison_r61 as shared
from evaluate_pose import INFERENCE, _prediction_records
from predict_pose_folder import postclip_nms
from detection_ranking_r61 import score_detection_ranking
from pose_checkpoint import get_recipe, recipe_identity, check_training_settings, check_loaded_pose_model

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'baomai-one2one-background-r95'
PROTOCOL_PATH = 'docs/thesis/evidence/one2one-background-r95/protocol.json'
PROTECTION_PATH = 'docs/thesis/evidence/one2one-background-r95/protection-identities.json'
R73 = 'data/reviews/fronts-2026-11-29-r73'
R73_SHA = '34eac516fb6a989f143eca55db7bce9521d64cffe83d5d5da045f801dadede4c'
ARM_NAMES = {'reference': 'QFL beta2 baseline', 'candidate': 'QFL beta2 with one2one background exponent1'}
ROLES = ('reference', 'candidate')
PROTECTION_GROUPS = ('useful_background_matches', 'misses', 'original_six_recoveries',
                     'r94_new_losses', 'r94_lower_cutoff_gains', 'r94_residual_mechanisms')
BETAS = {'reference': 2, 'candidate': 2}
RECIPE, INIT, VAL = base.RECIPE, base.INIT, base.VAL
COUNTS = base.COUNTS
need, digest, sha, checked = r45.need, r45.digest, r45.sha, r45.checked
encoded, put, save, read, rev, counts, labels = r45.encoded, r45.put, r45.save, r45.read, r45.rev, r45.counts, r45.labels
verify_loader, dataset_config, image_size = base.verify_loader, base.dataset_config, base.image_size
backup_paths, validate_backup = r47.backup_paths, r47.validate_backup


def local_source_files(root):
    pending = {Path(__file__).name, 'one2one_background_r95.py', 'build_one2one_background_r95_notebook.py'}
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        path = root / 'scripts' / name
        need(path.is_file() and not path.is_symlink(), 'Missing local source: ' + name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = [v.name for v in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for module in modules:
                candidate = module.split('.')[0] + '.py'
                if (root / 'scripts' / candidate).is_file() and candidate not in seen:
                    pending.add(candidate)
    return {'scripts/' + name: sha(root / 'scripts' / name) for name in sorted(seen)}


def protocol():
    from one2one_background_r95 import SPEC
    return {'schema': 'one2one-background-r95-protocol-v1', 'arms': ARM_NAMES, 'loss': SPEC,
        'cohort': {'training_photos': 142, 'fronts': 3999, 'empty_photos': 13, 'development_photos': 20},
        'initializer_sha256': INIT, 'recipe': recipe_identity(RECIPE), 'seed': 46,
        'epochs': 30, 'batch': 4, 'imgsz': 1280, 'precision': 'FP32', 'optimizer': 'native AdamW',
        'per_arm_budget': {'batches': 1080, 'updates': 80, 'presentations': 4260},
        'paired_initial_state_sample_order_and_consumed_tensor_hashes_required': True,
        'checkpoint_selection': 'final_epoch_30_last_pt_native_EMA_checkpoint',
        'evaluation': {'primary_reference': 'r73', 'sensitivity': ['r50'], 'views': ['original'],
            'heads': ['one2many', 'one2one'], 'confidence_strictly_greater_than': .25,
            'native_one2many_nms_iou': .70, 'native_one2many_score_floor': .001,
            'one2many_postclip_prepass_iou': .70, 'native_one2one': 'top300_no_ordinary_NMS',
            'both_heads_postclip_suppression_iou_strictly_greater_than': .50,
            'matching_iou_at_least': .50, 'maximum_native_outputs': 300,
            'preprocessing': 'unfused FP32 eval, native LetterBox1280 auto stride32 scaleupFalse, RGB/255, 736x1280',
            'fresh_matches_and_duplicate_owners': True, 'five_pixel_results': 'secondary_no_automatic_veto'},
        'protection_identity_file': PROTECTION_PATH,
        'protection_groups': list(PROTECTION_GROUPS),
        'prior_motivation': {'result_pr': 168, 'audit_pr': 169,
            'condition': 'half_BCE_reduced_extras_but_lost_nine_true_fronts_at_fixed_cutoff',
            'next_hypothesis': 'prespecified_actual_one2one_background_exponent_one'},
        'decision': 'Report misses, duplicates and other extras separately, all gains/losses and protection identities; no automatic promotion.',
        'development_only': True, 'additional_fusion_or_parameter_sweep': False}


def references_and_sources(root, entries=None):
    from evaluate_pose import parse_pose_labels
    original = read(checked(root / 'data/manifest.json', r47.ORIGINAL_MANIFEST_SHA))
    wanted = {row['id']: row['image_sha256'] for row in original['records'] if row['split'] == 'val'}
    if entries is not None:
        need({r['id']: r['image_sha256'] for r in entries if r['split'] == 'val'} == wanted, 'Development identities differ')
    refs, sources = shared.read_references(root, original['records'])
    refs, sources = {'r50': refs['r50']}, {'r50': sources['r50']}
    manifest = read(checked(root / R73 / 'manifest.json', R73_SHA))
    need(set(manifest['files']) == set(wanted), 'R73 photograph membership differs')
    refs['r73'], sources['r73'] = {}, {'manifest_path': R73 + '/manifest.json', 'manifest_sha256': R73_SHA,
                                     'objects': 658, 'labels': {}}
    for identity, row in sorted(manifest['files'].items()):
        need(row['image_sha256'] == wanted[identity], 'R73 image lineage differs')
        relative = R73 + '/' + row['path']
        text = checked(root / relative, row['sha256']).read_text()
        refs['r73'][identity] = parse_pose_labels(text, 1280, 720, identity)
        sources['r73']['labels'][identity] = {'path': relative, 'sha256': row['sha256']}
    need(sum(map(len, refs['r73'].values())) == 658, 'R73 front inventory differs')
    return refs, sources


def read_refs(root, entries=None):
    return references_and_sources(root, entries)[0]


def label_plan(root, archive):
    from one2one_background_r95 import SPEC, CRITERION_CONTRACT
    plan, payload, provenance = base.label_plan(root, archive)
    _, reference_sources = references_and_sources(root)
    plan.update(schema='baomai-one2one-background-r95-v1', experiment='one2one-background-r95',
        source_files_sha256=local_source_files(root), references=reference_sources,
        protocol=protocol(), protocol_sha256=sha(root / PROTOCOL_PATH),
        protection_identities_sha256=sha(root / PROTECTION_PATH), evaluation_protocol=protocol()['evaluation'],
        treatment=dict(focal_beta=BETAS, arm_names=ARM_NAMES, loss_spec=SPEC, criterion_contract=CRITERION_CONTRACT,
            same_images_and_labels=True, same_initializer=True, equal_image_exposure=True,
            equal_optimizer_updates=True, same_consumed_augmented_tensors=True,
            no_label_changes=True, automatic_promotion=False))
    return json.loads(encoded(plan)), payload, provenance


def source_check(root, revision, script_sha):
    """Fail closed on first setup and every resumed command, before GPU imports."""
    need(re.fullmatch(r"[0-9a-f]{40}", revision or "") is not None, "Source revision is not published")
    need(re.fullmatch(r"[0-9a-f]{64}", script_sha or "") is not None, "Script hash is not published")
    need(rev(root) == revision, "Wrong checkout preserved; choose a fresh R95 base directory")
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=root, text=True)
    need(not status.strip(), "Changed checkout preserved; choose a fresh R95 base directory")
    need(Path(__file__).resolve() == (root / "scripts" / Path(__file__).name).resolve(), "Run from the pinned checkout")
    checked(Path(__file__), script_sha)
    tree = subprocess.check_output(["git", "ls-tree", "-r", "HEAD"], cwd=root, text=True)
    tracked = {}
    for line in tree.splitlines():
        meta, relative = line.split("\t", 1)
        mode, kind, object_id = meta.split()
        if relative.startswith("scripts/") and relative.endswith(".py"):
            path = root / relative
            need(kind == "blob" and mode in ("100644", "100755") and path.is_file() and not path.is_symlink(), "Missing source closure: " + relative)
            data = path.read_bytes()
            need(hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == object_id, "Source Git object differs: " + relative)
            tracked[relative] = digest(data)
    closure = local_source_files(root)
    need(all(tracked.get(name) == value for name, value in closure.items()), "Untracked source dependency")
    need(read(root / PROTOCOL_PATH) == protocol(), 'Published protocol differs')
    original = read(checked(root / "data/manifest.json", r47.ORIGINAL_MANIFEST_SHA))
    read_refs(root, [dict(id=r["id"], split=r["split"], image_sha256=r["image_sha256"]) for r in original["records"]])
    print("R95 source closure verified:", revision, len(closure), "Python files", flush=True)
    return dict(source=revision, script_sha256=script_sha, source_files_sha256=closure)


def prepare(root, work, archive, inputs, source_contract=None):
    plan, payload, provenance = label_plan(root, archive)
    if source_contract is not None:
        need(plan["source"] == source_contract["source"] and plan["source_files_sha256"] == source_contract["source_files_sha256"], "Preflight source changed")
    need(not work.resolve().is_relative_to(root.resolve()), "Work directory must be outside source checkout")
    original = read(root / "data/manifest.json")
    put(work / "initializer/cassette_lower_epoch173.pt", checked(inputs / original["model_checkpoint"], INIT).read_bytes())
    for role in ROLES:
        folder = work / "datasets" / role
        for entry in plan["roles"][role]:
            data = checked(inputs / entry["image_source"], entry["image_sha256"]).read_bytes()
            need(image_size(data) == (1280, 720), "Original size differs: " + entry["id"])
            put(folder / entry["image"], data)
            put(folder / entry["label"], payload[entry["id"]])
        put(folder / "data.yaml", encoded(dataset_config(folder)))
    for name, data in provenance.items():
        put(work / "inputs" / name, data)
    put(work / "staging.json", encoded(plan))
    verify_stage(root, work, archive)
    print("R95 CPU input preflight passed: both roles", COUNTS, "; identical 1080 batches / 80 updates / 4260 image presentations", flush=True)
    return plan


def verify_stage(root, work, archive):
    expected, _, provenance = label_plan(root, archive)
    plan = read(work / "staging.json")
    need(plan == expected, "Staged R95 source/data protocol differs")
    checked(work / "initializer/cassette_lower_epoch173.pt", INIT)
    for name, data in provenance.items():
        checked(work / "inputs" / name, digest(data))
    need(plan["roles"]["reference"] == plan["roles"]["candidate"], "Paired input identities differ")
    for role, entries in plan["roles"].items():
        folder = work / "datasets" / role
        grouped = {"train": [], "val": []}
        for entry in entries:
            data = checked(folder / entry["image"], entry["image_sha256"]).read_bytes()
            need(image_size(data) == (1280, 720), "Staged size differs")
            grouped[entry["split"]].append(labels(checked(folder / entry["label"], entry["label_sha256"]).read_bytes(), entry["id"]))
        for field, sub, suffixes in (("image", "images", {".png", ".jpg", ".jpeg"}), ("label", "labels", {".txt"})):
            found = {p.relative_to(folder).as_posix() for p in (folder / sub).rglob("*") if p.is_file() and p.suffix.lower() in suffixes}
            need(found == {e[field] for e in entries}, "Staged file membership differs")
        need({split: list(counts(values)) for split, values in grouped.items()} == plan["counts"][role], "Staged counts differ")
        need(read(folder / "data.yaml") == dataset_config(folder), "Dataset paths/settings differ")
    read_refs(root, plan["roles"]["reference"])
    return plan


def cpu_loader_preflight(root, work, archive):
    """Construct the real pinned datasets/loaders and consume one CPU batch each."""
    import torch
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset, build_dataloader
    from ultralytics.utils.torch_utils import init_seeds
    from one2one_background_r95 import verify_native_sources
    plan = verify_stage(root, work, archive)
    native = verify_native_sources()
    result = dict(status="passed", source=plan["source"], staging_sha256=sha(work / "staging.json"),
                  native_source_hashes=native, device="cpu", training=False, fresh_inference=False, datasets={})
    torch.set_num_threads(2)
    for role in ROLES:
        folder = work / "datasets" / role
        cfg = get_cfg(overrides={**get_recipe(RECIPE), "task": "pose", "mode": "train", "workers": 0})
        for split in ("train", "val"):
            init_seeds(46, deterministic=True)
            dataset = build_yolo_dataset(cfg, str(folder / "images" / split), 4, dataset_config(folder), mode=split, rect=split == "val", stride=32)
            evidence = verify_loader(folder, plan, role, split, dataset)
            loader = build_dataloader(dataset, 4, 0, shuffle=split == "train", rank=-1, pin_memory=False, device="cpu")
            need(len(loader) == (36 if split == "train" else 5), "CPU loader batch count differs")
            batch = next(iter(loader))
            need(batch["img"].device.type == "cpu" and len(batch["im_file"]) == 4 and batch["img"].shape[0] == 4, "CPU batch construction failed")
            evidence.update(batches=len(loader), sample_image_ids=[Path(p).stem for p in batch["im_file"]], sample_shape=list(batch["img"].shape))
            result["datasets"][role + "/" + split] = evidence
            del loader, dataset, batch
    for split in ("train", "val"):
        need(result["datasets"]["reference/" + split] == result["datasets"]["candidate/" + split], "CPU paired loader behavior differs")
    put(work / "cpu-loader-preflight.json", encoded(result))
    return result


def verify_cpu_gates(root, work, plan):
    from one2one_background_r95 import NATIVE_SOURCE_HASHES, SPEC, CRITERION_CONTRACT, digest_json, verify_guard
    loader, guard = read(work / 'cpu-loader-preflight.json'), read(work / 'loss-guard.json')
    need(loader['status'] == 'passed' and loader['source'] == plan['source']
         and loader['staging_sha256'] == sha(work / 'staging.json')
         and loader['native_source_hashes'] == NATIVE_SOURCE_HASHES
         and loader['device'] == 'cpu' and not loader['training'] and not loader['fresh_inference'],
         'CPU loader gate differs')
    for role in ROLES:
        for split in ('train', 'val'):
            evidence = loader['datasets'][role + '/' + split]
            need(evidence['counts'] == plan['counts'][role][split] and evidence['exact_image_and_label_bytes']
                 and evidence['batches'] == (36 if split == 'train' else 5), 'CPU loader inventory differs')
    verify_guard(guard)
    need(guard['initializer_sha256'] == INIT and guard['dataset_archive_sha256'] == prior.ARCHIVE_SHA
         and guard['native_sources_sha256'] == NATIVE_SOURCE_HASHES
         and guard['optimizer_updates'] == 0
         and guard['loss_weighting_spec_sha256'] == digest_json(SPEC)
         and guard['criterion_contract'] == CRITERION_CONTRACT, 'CPU differentiation gate identity differs')
    for name, expected in guard['source_sha256'].items():
        checked(root / 'scripts' / name, expected)
    need(set(guard['source_sha256']) == {'one2one_background_r95.py', 'quality_focal_r61.py', 'check_quality_focal_r61.py',
                                             'partial_classification_r51.py', 'check_partial_classification_r51.py'},
         'CPU differentiation source inventory differs')
    return {name: sha(work / name) for name in ('cpu-loader-preflight.json', 'loss-guard.json')}


def verify_controller(work, plan, role, receipt, trial=False):
    from one2one_background_r95 import validate_state
    ids = sorted(entry['id'] for entry in plan['roles'][role] if entry['split'] == 'train')
    need(receipt['focal_beta'] == BETAS[role], 'Arm focal exponent differs')
    state = receipt['one2one_background_controller']
    validate_state(state, ids, BETAS[role], role=role, protocol_sha256=sha(work / 'staging.json'), complete=not trial, trial=trial)
    need(len(receipt['optimizer_trace']) == receipt['steps']
         and [r['batch_index'] for r in receipt['optimizer_trace']] == receipt['optimizer_batch_indices'],
         'Actual optimizer/accumulation/clipping trace differs')
    need(state['batches_seen'] == receipt['batches'] and state['images_seen'] == receipt['images'],
         'Loss observer and trainer exposure differ')
    need(receipt['cpu_preflight_sha256'] == verify_cpu_gates(ROOT, work, plan), 'CPU gate bytes changed')
    for split in ('train', 'val'):
        evidence = receipt['actual_loader'][split]
        entries = sorted((entry for entry in plan['roles'][role] if entry['split'] == split), key=lambda row: row['image'])
        need(evidence['counts'] == plan['counts'][role][split] and evidence['exact_image_and_label_bytes']
             and evidence['cached_coordinates_atol'] == 1e-7
             and evidence['entries_sha256'] == digest(encoded(entries)), 'Actual loader evidence differs')


def verify_arm(work, role, plan, current=None):
    receipt = r47.verify_arm(work, role, plan, current)
    verify_controller(work, plan, role, receipt)
    return receipt


def verify_trial(work, plan, current=None):
    receipt = r47.verify_trial(work, plan, current)
    verify_controller(work, plan, 'candidate', receipt, trial=True)
    return receipt


def train(root, work, archive, role, trial=False):
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.pose import PoseTrainer
    from one2one_background_r95 import One2OneBackgroundLoss, verify_native_sources
    from ultralytics.utils import SETTINGS
    plan, runtime = verify_stage(root, work, archive), r45.runtime()
    cpu_gates = verify_cpu_gates(root, work, plan)
    need(runtime["native"] == verify_native_sources(), "Runtime loss/trainer source differs")
    need(not trial or role == "candidate", "Resource trial uses the candidate treatment")
    folder, out = work / "datasets" / role, work / ("resource-trial" if trial else role)
    budget = plan["budgets"][role]
    if (out / "receipt.json").exists():
        verify_trial(work, plan, runtime) if trial else verify_arm(work, role, plan, runtime)
        print("Reusing verified completed", out.name, flush=True)
        return
    if not trial:
        verify_trial(work, plan, runtime)
        if role == "candidate":
            verify_arm(work, "reference", plan, runtime)
    need(not out.exists(), "Preserved incomplete run; rename before retry: " + str(out))
    out.mkdir(parents=True)
    initializer = checked(work / "initializer/cassette_lower_epoch173.pt", INIT)
    training_ids = sorted(entry["id"] for entry in plan["roles"][role] if entry["split"] == "train")
    controller = One2OneBackgroundLoss(training_ids, BETAS[role], role=role, protocol_sha256=sha(work / "staging.json"))
    progress = dict(focal_beta=BETAS[role], cpu_preflight_sha256=cpu_gates, role=role, trial=trial, source=plan["source"], runtime=runtime, staging_sha256=sha(work / "staging.json"),
                    status="starting", epochs=[], batches=0, images=0, steps=0, optimizer_batch_indices=[], optimizer_trace=[], updated=False)
    def record():
        save(out / "progress.json", progress)
    class TrialDone(Exception):
        pass
    class Trainer(PoseTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            need(self.world_size in (0, 1) and not self.ddp, "Single GPU only")
            for event, callback in (("on_train_epoch_start", self.start), ("on_train_batch_end", self.batch_done),
                                    ("on_train_epoch_end", self.epoch_done), ("on_model_save", self.saved)):
                self.add_callback(event, callback)
        def _build_train_pipeline(self):
            super()._build_train_pipeline()
            need(self.batch_size == budget["batch"] and len(self.train_loader) == budget["batches_per_epoch"], "Actual batch budget differs")
            progress["actual_loader"] = {split: verify_loader(folder, plan, role, split, loader.dataset)
                                         for split, loader in (("train", self.train_loader), ("val", self.test_loader))}
            check_training_settings(dict(vars(self.args)), RECIPE, model=initializer, data=folder / "data.yaml", device="0", project=out)
            progress["settings"] = dict(vars(self.args))
            initial = hashlib.sha256()
            for name, value in sorted(self.model.state_dict().items()):
                value = value.detach().cpu().contiguous()
                initial.update(name.encode() + str(value.dtype).encode() + str(tuple(value.shape)).encode() + value.numpy().tobytes())
            progress["initial_state_sha256"] = initial.hexdigest()
            record()
        def start(self, trainer):
            self.seen, self.nb = Counter(), 0
            controller.start_epoch(self.model, self.ema.ema, self.epoch + 1)
        def preprocess_batch(self, batch):
            result = super().preprocess_batch(batch)
            self.ids = [Path(path).stem for path in result["im_file"]]
            need(len(self.ids) == result["img"].shape[0], "Batch image count differs")
            controller.prepare_batch(result, self.epoch + 1)
            return result
        def optimizer_step(self):
            need(bool(torch.isfinite(self.loss).all()), "Nonfinite loss")
            gradients = [parameter.grad for parameter in self.model.parameters() if parameter.grad is not None]
            need(gradients and all(bool(torch.isfinite(gradient).all()) for gradient in gradients), "Nonfinite or missing gradients")
            parameter = next((parameter for group in self.optimizer.param_groups if group["lr"] > 0 for parameter in group["params"] if parameter.grad is not None and bool(torch.count_nonzero(parameter.grad))), None)
            need(parameter is not None, "No nonzero gradient at positive learning rate")
            before = parameter.detach().clone()
            norm = float(torch.stack([g.detach().float().norm(2) for g in gradients]).norm(2))
            progress['optimizer_trace'].append({'batch_index': progress['batches'], 'epoch': self.epoch + 1,
                'accumulate': int(self.accumulate), 'gradient_norm_before_native_clip': norm,
                'native_clip_max_norm': 10., 'prospective_clip_factor': min(1., 10. / (norm + 1e-6)),
                'learning_rates': [float(group['lr']) for group in self.optimizer.param_groups]})
            super().optimizer_step()
            need(bool(torch.isfinite(parameter).all()), "Nonfinite parameter")
            progress["updated"] |= bool(torch.any(before != parameter.detach()))
            progress["steps"] += 1
            progress["optimizer_batch_indices"].append(progress["batches"])
        def batch_done(self, trainer):
            need(bool(torch.isfinite(self.loss).all()), "Nonfinite batch loss")
            controller.finish_batch(self.ids, self.epoch + 1)
            self.seen.update(self.ids)
            self.nb += 1
            progress["batches"] += 1
            progress["images"] += len(self.ids)
            record()
            if trial and progress["batches"] == 4:
                need(progress["updated"] and progress["steps"] == 4, "No actual trial update")
                raise TrialDone()
        def epoch_done(self, trainer):
            controller.finish_epoch(self.epoch + 1)
            need(self.nb == budget["batches_per_epoch"] and self.seen == Counter(entry["id"] for entry in plan["roles"][role] if entry["split"] == "train"), "Epoch image exposure differs")
        def saved(self, trainer):
            need(self.last.is_file() and self.epoch + 1 == len(progress["epochs"]) + 1, "Noncontiguous saved epoch")
            progress["epochs"].append(self.epoch + 1)
            record()
    SETTINGS.update({key: False for key in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb")})
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = YOLO(str(initializer))
    check_loaded_pose_model(model)
    try:
        model.train(trainer=Trainer, **get_recipe(RECIPE), data=str(folder / "data.yaml"), device="0", workers=0,
                    plots=False, verbose=False, project=str(out), name="fit", exist_ok=False)
        need(not trial, "Trial did not stop")
        need(progress["epochs"] == list(range(1, budget["epochs"] + 1)) and progress["updated"] and
             all(progress[key] == budget[key] for key in ("batches", "images", "steps", "optimizer_batch_indices")), "Full measured budget differs")
        with (out / "fit/results.csv").open() as stream:
            need([int(row["epoch"]) for row in csv.DictReader(stream)] == list(range(1, budget["epochs"] + 1)), "Training CSV epochs differ")
        verify_stage(root, work, archive)
        progress["artifacts"] = {name: sha(out / name) for name in ("fit/weights/last.pt", "fit/results.csv")}
        progress["status"] = "complete"
    except TrialDone:
        progress["status"] = "trial-complete"
    except Exception as error:
        progress["status"], progress["error"] = "failed", str(error)
        record()
        raise
    progress["one2one_background_controller"] = controller.state()
    record()
    save(out / "receipt.json", progress)
    verify_trial(work, plan, runtime) if trial else verify_arm(work, role, plan, runtime)
    print(role, progress["status"], flush=True)


def restore_backup(work, backup, name, plan):
    if backup is None or (work / name).exists() or not (backup / name / 'backup.json').exists():
        return
    source = backup / name
    marker = validate_backup(source, name, sha(work / 'staging.json'), plan['source'])
    for relative in backup_paths(name):
        target = work / name / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, target)
    if marker.get('log_sha256'):
        shutil.copyfile(source / 'run.log', work / (name + '.log'))
    verify_trial(work, plan) if name == 'resource-trial' else verify_arm(work, name, plan)
    print('Restored verified completed', name, flush=True)


def save_backup(work, backup, name, plan):
    if backup is None:
        return
    verify_trial(work, plan) if name == 'resource-trial' else verify_arm(work, name, plan)
    source, destination = work / name, backup / name
    marker = dict(source=plan['source'], staging_sha256=sha(work / 'staging.json'), files={relative: sha(source / relative) for relative in backup_paths(name)})
    log = work / (name + '.log')
    if log.is_file():
        marker['log_sha256'] = sha(log)
    if (destination / 'backup.json').exists():
        need(validate_backup(destination, name, marker['staging_sha256'], plan['source']) == marker, 'Different completed backup preserved')
        return
    need(not destination.exists(), 'Incomplete backup preserved: ' + str(destination))
    destination.mkdir(parents=True)
    for relative in backup_paths(name):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, target)
    if log.is_file():
        shutil.copyfile(log, destination / 'run.log')
    save(destination / 'backup.json', marker)
    validate_backup(destination, name, marker['staging_sha256'], plan['source'])
    print('Saved verified completed', name, flush=True)


def run_pair(root, work, archive, backup):
    plan = verify_stage(root, work, archive)
    verify_cpu_gates(root, work, plan)
    script = Path(__file__).resolve()
    for name, action, role in (('resource-trial', 'trial', 'candidate'), ('reference', 'train', 'reference'), ('candidate', 'train', 'candidate')):
        restore_backup(work, backup, name, plan)
        command = [sys.executable, '-B', str(script), action, '--root', str(root), '--work', str(work),
                   '--archive', str(archive), '--role', role, '--source-revision', plan['source'], '--script-sha256', sha(script)]
        if (work / name / 'receipt.json').exists():
            subprocess.run(command, check=True)
        else:
            with (work / (name + '.log')).open('a', encoding='utf-8') as log:
                with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        log.write(line); log.flush()
                    need(process.wait() == 0, name + ' failed; inspect the preserved run and log')
        save_backup(work, backup, name, plan)


def verify_pair(work, plan, current=None):
    receipts = {role: verify_arm(work, role, plan, current) for role in ROLES}
    need(receipts['reference']['runtime'] == receipts['candidate']['runtime'], 'Paired runtime differs')
    need(receipts['reference']['initial_state_sha256'] == receipts['candidate']['initial_state_sha256'],
         'Initial parameter and buffer states differ')
    a, b = (receipts[role]['one2one_background_controller']['epochs'] for role in ROLES)
    need([row['observed_image_ids'] for row in a] == [row['observed_image_ids'] for row in b],
         'Paired image presentation order differs')
    need([[batch['consumed_tensor_sha256'] for batch in row['batches']] for row in a]
         == [[batch['consumed_tensor_sha256'] for batch in row['batches']] for row in b],
         'Paired consumed image/label augmentation tensors differ')
    return receipts


def save_gzip(path, value):
    put(path, gzip.compress(encoded(value), mtime=0))


def load_gzip(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def native_stage(array, head):
    import torch
    import torchvision  # Select the same torchvision NMS operator for collection and replay.
    from ultralytics.utils import nms
    rows, indices = nms.non_max_suppression(torch.as_tensor(array).clone(),
        conf_thres=.001 if head == 'one2many' else .25, iou_thres=.70,
        classes=None, agnostic=False, max_det=300, nc=1,
        end2end=head == 'one2one', rotated=False, return_idxs=True)
    ids = indices[0].to(dtype=torch.long).flatten()
    mask = rows[0][:, 4] > .25
    return rows[0][mask], ids[mask], len(rows[0])


def fixed_suppression(records, head):
    """Existing comparator: one2many postclip .70 then .50; one2one .50."""
    from pose_scoring import _box_iou
    first = postclip_nms(records)[1] if head == 'one2many' else None
    eligible = [i - 1 for i in first['retained_primary_prediction_ids']] if first else list(range(len(records)))
    kept, suppressed = [], []
    for index in sorted(eligible, key=lambda i: (-records[i]['confidence'], i)):
        other = next((j for j in kept if _box_iou(records[index]['bbox_xyxy'], records[j]['bbox_xyxy']) > .50), None)
        if other is None:
            kept.append(index)
        else:
            suppressed.append({'native_prediction_index': index, 'suppressor_native_prediction_index': other,
                               'iou': _box_iou(records[index]['bbox_xyxy'], records[other]['bbox_xyxy'])})
    return [records[i] for i in kept], {'retained_native_prediction_indices': kept,
        'postclip_070_prepass': first, 'postclip_050_suppressed': suppressed, 'strict_iou': .50}


def score_outputs(root, native, anchor_ids):
    from run_corner_average_r58 import report, clipped_prediction_indices
    from analyze_corner_suppression_r69 import known_corners
    from pose_scoring import _box_iou
    refs = read_refs(root)
    protected = read(root / PROTECTION_PATH)['references']
    details = {'native_predictions': native, 'native_anchor_ids': anchor_ids, 'predictions': {},
               'final_anchor_ids': {}, 'suppression': {}, 'references': {}}
    measurement = {'references': {}, 'paired_changes': {}, 'protection_outcomes': {}}
    for role in ROLES:
        details['predictions'][role], details['final_anchor_ids'][role], details['suppression'][role] = {}, {}, {}
        for head in ('one2many', 'one2one'):
            details['predictions'][role][head], details['final_anchor_ids'][role][head], details['suppression'][role][head] = {}, {}, {}
            for identity, records in native[role][head].items():
                need(all(p['confidence'] > .25 for p in records), 'Native strict score cutoff differs')
                rows, audit = fixed_suppression(records, head)
                details['predictions'][role][head][identity] = rows
                details['final_anchor_ids'][role][head][identity] = [anchor_ids[role][head][identity][i]
                    for i in audit['retained_native_prediction_indices']]
                details['suppression'][role][head][identity] = audit
    for ref, gold in refs.items():
        measurement['references'][ref], details['references'][ref] = {}, {}
        for role in ROLES:
            measurement['references'][ref][role], details['references'][ref][role] = {}, {}
            for head in ('one2many', 'one2one'):
                predictions = details['predictions'][role][head]
                summary, images, cases = report(gold, predictions)
                summary['detection'].pop('endpoint_errors_px', None)
                summary['invalid_outputs'] = sum(len(clipped_prediction_indices(rows)) for rows in predictions.values())
                summary['empty_image_outputs'] = sum(len(predictions[i]) for i, rows in gold.items() if not rows)
                summary['known_corner_groups'] = {str(n): {'fronts': sum(sum(p[2] == 2 for p in gold[c['image']][c['reference_index']]['keypoints']) == n for c in cases),
                    'matched': sum(c['detected'] and sum(p[2] == 2 for p in gold[c['image']][c['reference_index']]['keypoints']) == n for c in cases)} for n in (0, 1, 2)}
                duplicate_owners, extra_records = [], []
                for identity, result in images.items():
                    owners = {pair['gold_index']: pair['prediction_index'] for pair in result['matches']}
                    for index in result['duplicate_prediction_indices']:
                        eligible = [gi for gi in owners if _box_iou(predictions[identity][index]['bbox_xyxy'], gold[identity][gi]['bbox_xyxy']) >= .50]
                        duplicate_owners.append({'image': identity, 'prediction_index': index,
                            'anchor': details['final_anchor_ids'][role][head][identity][index],
                            'matched_reference_owners': [{'reference': identity + '/R' + str(gi + 1).zfill(3),
                                'matched_prediction_index': owners[gi],
                                'matched_anchor': details['final_anchor_ids'][role][head][identity][owners[gi]],
                                'iou': _box_iou(predictions[identity][index]['bbox_xyxy'], gold[identity][gi]['bbox_xyxy'])} for gi in eligible]})
                    for index in result['unmatched_prediction_indices']:
                        extra_records.append({'image': identity, 'prediction_index': index,
                            'anchor': details['final_anchor_ids'][role][head][identity][index],
                            'category': 'duplicate' if index in result['duplicate_prediction_indices'] else 'other',
                            'prediction': predictions[identity][index]})
                for case in cases:
                    identity, gi, pi = case['image'], case['reference_index'], case['prediction_index']
                    case['reference_id'] = identity + '/R' + str(gi + 1).zfill(3)
                    case['anchor'] = details['final_anchor_ids'][role][head][identity][pi] if pi is not None else None
                    case['known_corner_outcomes'] = known_corners(gold[identity][gi], predictions[identity][pi]) if pi is not None else []
                measurement['references'][ref][role][head] = summary
                details['references'][ref][role][head] = {'per_image': images, 'cases': cases,
                    'duplicate_owners': duplicate_owners, 'unmatched': extra_records}
        measurement['paired_changes'][ref], measurement['protection_outcomes'][ref] = {}, {}
        for head in ('one2many', 'one2one'):
            by_role = {role: {r['reference_id']: r for r in details['references'][ref][role][head]['cases']} for role in ROLES}
            old, new = by_role['reference'], by_role['candidate']
            need(set(old) == set(new), 'Paired reference identity inventory differs')
            measurement['paired_changes'][ref][head] = {
                'gained_reference_ids': sorted(k for k in old if not old[k]['detected'] and new[k]['detected']),
                'lost_reference_ids': sorted(k for k in old if old[k]['detected'] and not new[k]['detected']),
                'complete_pair_changes': {str(n): {
                    'gained': sorted(k for k in old if not old[k]['within' + str(n)] and new[k]['within' + str(n)]),
                    'lost': sorted(k for k in old if old[k]['within' + str(n)] and not new[k]['within' + str(n)])} for n in (5, 10)}}
            measurement['protection_outcomes'][ref][head] = {}
            for group in PROTECTION_GROUPS:
                outcomes = []
                for frozen in protected[ref][group]:
                    identity = frozen['reference']
                    need(identity in old and identity in new, 'Historical protection identity missing')
                    outcomes.append({**frozen, 'baseline': old[identity], 'candidate': new[identity]})
                measurement['protection_outcomes'][ref][head][group] = outcomes
            measurement['protection_outcomes'][ref][head]['historical_duplicate_reference_ids'] = [
                {'reference': identity, 'baseline': old[identity], 'candidate': new[identity]}
                for identity in protected[ref]['duplicate_reference_ids']]
    return measurement, details


def evaluate(root, work, archive):
    if (work / 'evaluation/summary.json').exists():
        verify_evaluation(root, work, archive)
        print('Reusing verified completed evaluation', flush=True)
        return
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from run_current_heads_r75 import mapped_records, EXTRA_NATIVE
    from audit_score_assignment_r65 import NATIVE_FILES, state_hash
    plan, runtime = verify_stage(root, work, archive), r45.runtime()
    receipts = verify_pair(work, plan, runtime)
    for relative, expected in {**NATIVE_FILES, **EXTRA_NATIVE}.items():
        checked(Path(ultralytics.__file__).parent / relative, expected)
    folder = work / 'evaluation'
    need(not folder.exists(), 'Partial evaluation preserved; choose a separate verified work directory')
    folder.mkdir(parents=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    entries = [row for row in plan['roles']['reference'] if row['split'] == 'val']
    arrays, traces, native, anchors, states = {}, [], {}, {}, {}
    letterbox = LetterBox(new_shape=(1280, 1280), auto=True, stride=32, scaleup=False)
    for role in ROLES:
        path = checked(work / role / 'fit/weights/last.pt', receipts[role]['artifacts']['fit/weights/last.pt'])
        wrapper = YOLO(str(path))
        check_loaded_pose_model(wrapper)
        model = wrapper.model.float().to('cuda:0').eval().requires_grad_(False)
        head = model.model[-1]
        need(type(head).__name__ == 'Pose26' and head.nc == 1 and head.reg_max == 1 and list(head.kpt_shape) == [2, 3], 'Head architecture differs')
        need(all(v is not None for branch in (head.one2many, head.one2one) for v in branch.values()), 'Final checkpoint lacks either trained head')
        head.end2end, head.max_det, head.agnostic_nms = False, 300, False
        before = state_hash(model)
        calls = []
        hook = model.register_forward_pre_hook(lambda module, args: calls.append(list(args[0].shape)))
        native[role], anchors[role] = {h: {} for h in ('one2many', 'one2one')}, {h: {} for h in ('one2many', 'one2one')}
        with torch.inference_mode():
            for row in entries:
                raster = cv2.imread(str(work / 'datasets/reference' / row['image']))
                need(raster is not None and raster.shape == (720, 1280, 3), 'Original image shape differs')
                processed = letterbox(image=raster)
                tensor = torch.from_numpy(np.ascontiguousarray(processed[:, :, ::-1].transpose(2, 0, 1))).float()[None] / 255
                need(list(tensor.shape) == [1, 3, 736, 1280], 'Input tensor shape differs')
                input_sha = digest(tensor.numpy().tobytes())
                head.end2end = False
                primary, raw = model(tensor.to('cuda:0'))
                need(set(raw) == {'one2many', 'one2one'}, 'Unfused forward lacks both raw heads')
                for branch in ('one2many', 'one2one'):
                    head.end2end = branch == 'one2one'
                    decoded = head._inference(raw[branch])
                    need(tuple(decoded.shape) == (1, 11, 19320) and decoded.dtype == torch.float32
                         and bool(torch.isfinite(decoded).all()), 'Native decoded tensor contract differs')
                    if branch == 'one2many':
                        need(torch.equal(primary, decoded), 'Auxiliary-head native decode differs')
                        stage = decoded.detach().cpu().numpy()
                        pool_ids = torch.arange(19320, dtype=torch.long)
                    else:
                        stage_tensor = head.postprocess(decoded.permute(0, 2, 1))
                        _, _, top_ids = head.get_topk_index(decoded[:, 4:5].permute(0, 2, 1), 300)
                        pool_ids = top_ids[0].cpu()
                        reconstructed = torch.cat([decoded[0, :4, top_ids[0]].T, decoded[0, 4, top_ids[0], None],
                            torch.zeros((300, 1), device=decoded.device), decoded[0, 5:, top_ids[0]].T], dim=1)
                        need(torch.equal(stage_tensor[0], reconstructed), 'Native top-k anchor mapping differs')
                        stage = stage_tensor.detach().cpu().numpy()
                    rows, selected, low_count = native_stage(stage, branch)
                    records = mapped_records(rows.numpy())
                    selected_anchors = pool_ids[selected].tolist()
                    native[role][branch][row['id']] = records
                    anchors[role][branch][row['id']] = selected_anchors
                    key = role + '/' + branch + '/' + row['id']
                    arrays[key + '/decoded'] = decoded.detach().cpu().numpy()
                    arrays[key + '/stage_input'] = stage
                    arrays[key + '/pool_anchor_ids'] = pool_ids.numpy()
                    arrays[key + '/selected_anchor_ids'] = np.asarray(selected_anchors, dtype=np.int64)
                    arrays[key + '/preclip_rows'] = rows.numpy()
                    traces.append({'role': role, 'head': branch, 'image_id': row['id'], 'array_prefix': key,
                        'image_sha256': row['image_sha256'], 'input_tensor_sha256': input_sha,
                        'full_decoded_sha256': digest(arrays[key + '/decoded'].tobytes()),
                        'native_outputs_above_025': len(records), 'native_low_floor_outputs': low_count,
                        'native_output_cap_reached': low_count == 300, 'model_forward_number': len(calls)})
                head.end2end = False
                print(role, len(calls), '/20 shared original-view forwards, both heads recorded', flush=True)
        hook.remove()
        after = state_hash(model)
        need(before == after and calls == [[1, 3, 736, 1280]] * 20
             and all(not module.training for module in model.modules())
             and all(p.grad is None and not p.requires_grad for p in model.parameters()), 'Frozen evaluation state changed')
        states[role] = {'before_sha256': before, 'after_sha256': after, 'image_forwards': len(calls),
                        'warmup_forwards': 0, 'optimizer_updates': 0, 'model_backwards': 0}
        del model, wrapper
    np.savez_compressed(folder / 'native-stage-arrays.npz', **arrays)
    save_gzip(folder / 'native-predictions.json.gz', {'predictions': native, 'anchor_ids': anchors})
    put(folder / 'traces.json', encoded(traces))
    measurement, details = score_outputs(root, native, anchors)
    save_gzip(folder / 'details.json.gz', details)
    summary = {'schema': 'one2one-background-r95-results-v1', 'source': plan['source'],
        'staging_sha256': sha(work / 'staging.json'), 'protocol': protocol(), 'runtime': runtime,
        'model_sha256': {role: receipts[role]['artifacts']['fit/weights/last.pt'] for role in ROLES},
        'budgets': plan['budgets'], 'treatment': plan['treatment'], 'states': states,
        'actual_forward_calls': 40, 'native_evaluation_sources': {**NATIVE_FILES, **EXTRA_NATIVE},
        'evidence_sha256': {name: sha(folder / name) for name in ('native-stage-arrays.npz', 'native-predictions.json.gz', 'traces.json', 'details.json.gz')},
        'measurement': measurement, 'automatic_promotion': False, 'development_only': True}
    put(folder / 'summary.json', encoded(summary))
    verify_evaluation(root, work, archive)


def verify_evaluation(root, work, archive):
    import numpy as np
    from run_current_heads_r75 import mapped_records, EXTRA_NATIVE
    from audit_score_assignment_r65 import NATIVE_FILES
    plan = verify_stage(root, work, archive)
    receipts = verify_pair(work, plan)
    folder = work / 'evaluation'
    summary, traces = read(folder / 'summary.json'), read(folder / 'traces.json')
    need(summary['source'] == plan['source'] and summary['staging_sha256'] == sha(work / 'staging.json')
         and summary['protocol'] == protocol() and summary['runtime'] == receipts['reference']['runtime']
         and summary['model_sha256'] == {role: receipts[role]['artifacts']['fit/weights/last.pt'] for role in ROLES}
         and summary['treatment'] == plan['treatment'] and summary['budgets'] == plan['budgets']
         and summary['actual_forward_calls'] == 40 and summary['native_evaluation_sources'] == {**NATIVE_FILES, **EXTRA_NATIVE},
         'Evaluation provenance or scope differs')
    for name, expected in summary['evidence_sha256'].items():
        checked(folder / name, expected)
    need(set(summary['states']) == set(ROLES), 'Evaluation model inventory differs')
    for state in summary['states'].values():
        need(state['before_sha256'] == state['after_sha256'] and state['image_forwards'] == 20
             and state['warmup_forwards'] == state['optimizer_updates'] == state['model_backwards'] == 0,
             'Frozen evaluation receipt differs')
    saved = load_gzip(folder / 'native-predictions.json.gz')
    need(len(traces) == 80, 'Evaluation trace membership differs')
    expected_images = {r['id'] for r in plan['roles']['reference'] if r['split'] == 'val'}
    expected_keys = {(role, head, image) for role in ROLES for head in ('one2many', 'one2one') for image in expected_images}
    need({(t['role'], t['head'], t['image_id']) for t in traces} == expected_keys, 'Trace membership differs')
    inputs = {}
    with np.load(folder / 'native-stage-arrays.npz', allow_pickle=False) as raw:
        need(len(raw.files) == 80 * 5, 'Raw array inventory differs')
        for trace in traces:
            role, head, image, key = trace['role'], trace['head'], trace['image_id'], trace['array_prefix']
            decoded, stage, pool = raw[key + '/decoded'], raw[key + '/stage_input'], raw[key + '/pool_anchor_ids']
            need(decoded.shape == (1, 11, 19320) and np.isfinite(decoded).all()
                 and digest(decoded.tobytes()) == trace['full_decoded_sha256'], 'Raw decoded tensor differs')
            if head == 'one2many':
                need(np.array_equal(stage, decoded) and np.array_equal(pool, np.arange(19320)), 'Ordinary decoded pool differs')
            else:
                need(stage.shape == (1, 300, 12) and pool.shape == (300,) and len(set(pool.tolist())) == 300,
                     'Top300 pool inventory differs')
                reconstructed = np.concatenate([decoded[0, :4, :][:, pool].T, decoded[0, 4, pool, None],
                    np.zeros((300, 1), dtype=np.float32), decoded[0, 5:, :][:, pool].T], axis=1)
                need(np.array_equal(stage[0], reconstructed), 'Top300 row-to-anchor mapping differs')
                excluded = np.delete(decoded[0, 4], pool)
                need(float(decoded[0, 4, pool].min()) >= float(excluded.max()), 'Recorded top300 omitted a larger score')
            rows, selected, low_count = native_stage(stage, head)
            anchors = pool[selected.numpy()].tolist()
            need(np.array_equal(rows.numpy(), raw[key + '/preclip_rows'])
                 and anchors == raw[key + '/selected_anchor_ids'].tolist()
                 and anchors == saved['anchor_ids'][role][head][image]
                 and mapped_records(rows.numpy()) == saved['predictions'][role][head][image]
                 and low_count == trace['native_low_floor_outputs'], 'Native-stage and coordinate replay differs')
            inputs.setdefault(image, set()).add(trace['input_tensor_sha256'])
    need(all(len(values) == 1 for values in inputs.values()), 'Paired evaluation inputs differed')
    measurement, details = score_outputs(root, saved['predictions'], saved['anchor_ids'])
    need(measurement == summary['measurement'] and details == load_gzip(folder / 'details.json.gz'),
         'Fresh matching, duplicate owners, protection identities or summary replay differs')
    return plan


def verify_component(work, descriptor, *, model=False):
    """Verify explicitly ordered wrappers and the complete reconstructed byte stream."""
    import io
    from zipfile import ZipFile
    size, hashed = 0, hashlib.sha256()
    payloads = [] if not model else None
    name = descriptor['model_file'] if model else descriptor['file']
    expected_size = descriptor['model_bytes'] if model else descriptor['bytes']
    expected_hash = descriptor['model_sha256'] if model else descriptor['sha256']
    need(descriptor['parts'], 'Missing component parts: ' + name)
    for index, part in enumerate(descriptor['parts']):
        expected_member = name + ('.part' + str(index).zfill(2) if model else '.part' + str(index + 1).zfill(6))
        need(part['member'] == expected_member, 'Component part ordering differs: ' + name)
        if not model:
            need(part['index'] == index + 1 and part['file'] == PREFIX + f'-results.part{index + 1:06d}.zip',
                 'Evidence part ordering differs')
        else:
            need(part['file'] == expected_member + '.zip', 'Model part filename differs')
        path = checked(work / part['file'], part['sha256'])
        need(path.stat().st_size == part['bytes'], 'Component wrapper length differs')
        with ZipFile(path) as wrapped:
            need(wrapped.namelist() == [part['member']] and wrapped.testzip() is None,
                 'Component wrapper membership or CRC differs')
            value = wrapped.read(part['member'])
        need(len(value) == part['member_bytes'] and digest(value) == part['member_sha256'],
             'Component member hash or length differs')
        size += len(value)
        hashed.update(value)
        if payloads is not None:
            payloads.append(value)
    need(size == expected_size and hashed.hexdigest() == expected_hash,
         'Reconstructed component hash or byte count differs: ' + name)
    if model:
        return None
    stream = io.BytesIO(b''.join(payloads))
    with ZipFile(stream) as archive:
        names = archive.namelist()
        inventory = json.loads(archive.read('inventory.json'))
        need(len(names) == len(set(names)) and set(names) == set(inventory) | {'inventory.json'}
             and archive.testzip() is None, 'Reconstructed evidence membership or CRC differs')
        for member, expected in inventory.items():
            value = archive.read(member)
            need(expected == {'bytes': len(value), 'sha256': digest(value)}, 'Evidence member differs: ' + member)
    return len(inventory)


def verify_return_package(work):
    from zipfile import ZipFile
    work = Path(work)
    manifest = read(work / 'return-manifest.json')
    need(manifest['schema'] == 'one2one-background-r95-return-v1' and manifest['status'] == 'completed'
         and set(manifest['models']) == set(ROLES), 'Return manifest identity differs')
    limit = manifest['upload_limit_bytes']
    need(type(limit) is int and limit > 0 and manifest['evidence']['file'] == PREFIX + '-results.zip',
         'Evidence filename or upload limit differs')
    verify_component(work, manifest['evidence'])
    for role, model in manifest['models'].items():
        need(model['model_file'] == role + '-last.pt', 'Checkpoint arm filename differs')
        verify_component(work, model, model=True)
    names = {'return-manifest.json'} | {p['file'] for p in manifest['evidence']['parts']}
    names |= {p['file'] for model in manifest['models'].values() for p in model['parts']}
    need(all((work / name).stat().st_size <= limit for name in names), 'An extracted upload member exceeds the declared limit')
    with ZipFile(work / (PREFIX + '-upload.zip')) as archive:
        need(len(archive.namelist()) == len(names) and set(archive.namelist()) == names and archive.testzip() is None,
             'Upload archive member inventory or CRC differs')
        for name in names:
            need(digest(archive.read(name)) == sha(work / name), 'Upload archive member differs: ' + name)
    return manifest


def package_return(work, files, checkpoints, *, upload_limit_bytes=20 * 1024 * 1024):
    """Reuse tested modelpart packaging and R90 wrappers, bounding evidence parts too."""
    import tempfile
    from zipfile import ZIP_STORED, ZipFile
    import package_qfl_assignment_return_r90 as wrapping
    work = Path(work)
    core = work / 'return-assembly'
    core.mkdir(parents=True, exist_ok=True)
    original = shared.package_evidence(core, files, checkpoints, prefix=PREFIX)
    evidence = checked(core / original['evidence_file'], original['evidence_sha256'])
    # The R61 core archive is an intermediate. Only bounded wrappers enter the final upload.
    manifest = {'schema': 'one2one-background-r95-return-v1', 'status': 'completed',
        'upload_limit_bytes': upload_limit_bytes, 'models': original['models'],
        'part_order': 'Use the manifest list in strict ascending index; verify each wrapper/member, then concatenated bytes.',
        'instructions': 'Upload every file extracted from the outer ZIP together. Evidence and models are already wrapped. No manual splitting is needed.',
        'evidence': {'file': evidence.name, 'bytes': evidence.stat().st_size, 'sha256': sha(evidence), 'parts': []}}
    sample = evidence.name + '.part000001'
    capacity = min(16 * 1024 * 1024, upload_limit_bytes - len(wrapping.wrapped(sample, b'')))
    need(capacity > 0, 'Upload limit is smaller than one evidence wrapper')
    with evidence.open('rb') as incoming:
        index = 1
        while payload := incoming.read(capacity):
            member = evidence.name + f'.part{index:06d}'
            filename = PREFIX + f'-results.part{index:06d}.zip'
            wrapper = wrapping.wrapped(member, payload)
            need(len(wrapper) <= upload_limit_bytes, 'Evidence wrapper exceeds upload limit')
            wrapping.frozen(work / filename, wrapper)
            manifest['evidence']['parts'].append({'index': index, 'file': filename, 'bytes': len(wrapper),
                'sha256': digest(wrapper), 'member': member, 'member_bytes': len(payload), 'member_sha256': digest(payload)})
            index += 1
    for model in manifest['models'].values():
        for part in model['parts']:
            payload = checked(core / part['file'], part['sha256']).read_bytes()
            need(len(payload) <= upload_limit_bytes, 'Model wrapper exceeds upload limit')
            wrapping.frozen(work / part['file'], payload)
    wrapping.frozen(work / 'return-manifest.json', encoded(manifest))
    verify_component(work, manifest['evidence'])
    for role, model in manifest['models'].items():
        need(model['model_file'] == role + '-last.pt', 'Checkpoint arm filename differs')
        verify_component(work, model, model=True)
    names = {'return-manifest.json'} | {p['file'] for p in manifest['evidence']['parts']}
    names |= {p['file'] for model in manifest['models'].values() for p in model['parts']}
    need(all((work / name).stat().st_size <= upload_limit_bytes for name in names), 'Upload member exceeds limit')
    with tempfile.NamedTemporaryFile(prefix='r95-upload-', suffix='.zip', dir=work, delete=False) as temporary:
        target = Path(temporary.name)
    try:
        with ZipFile(target, 'w', compression=ZIP_STORED) as archive:
            for name in sorted(names):
                entry = wrapping.info(name)
                entry.file_size = (work / name).stat().st_size
                with (work / name).open('rb') as incoming, archive.open(entry, 'w') as outgoing:
                    shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
        wrapping.install_file(target, work / (PREFIX + '-upload.zip'))
    finally:
        target.unlink(missing_ok=True)
    return verify_return_package(work)


def package_fixture(work):
    """Small deterministic roundtrip with multiple evidence parts and rejection fixtures."""
    from copy import deepcopy
    import random
    import tempfile
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='bounded-return-fixture-', dir=work) as directory:
        folder = Path(directory)
        generator = random.Random(46)
        files = {'raw/incompressible-fixture.bin': generator.randbytes(40000),
                 'README.txt': b'Synthetic packaging fixture; not trained checkpoints or predictions.\n'}
        models = {}
        for role, size in (('reference', 4096), ('candidate', 6144)):
            models[role] = folder / (role + '.pt')
            models[role].write_bytes(generator.randbytes(size))
        manifest = package_return(folder, files, models, upload_limit_bytes=8192)
        need(len(manifest['evidence']['parts']) > 1, 'Packaging fixture did not span multiple evidence parts')
        negative = {}
        manifest_path = folder / 'return-manifest.json'
        original = manifest_path.read_bytes()
        def rejected(name, mutate, restore):
            mutate()
            try:
                verify_return_package(folder)
            except (RuntimeError, ValueError, FileNotFoundError) as error:
                negative[name] = str(error)
            else:
                raise RuntimeError('Invalid packaging fixture was accepted: ' + name)
            finally:
                restore()
        missing = deepcopy(manifest)
        missing['evidence']['parts'] = missing['evidence']['parts'][:-1]
        rejected('missing_manifest_part', lambda: manifest_path.write_bytes(encoded(missing)),
                 lambda: manifest_path.write_bytes(original))
        reordered = deepcopy(manifest)
        reordered['evidence']['parts'][0], reordered['evidence']['parts'][1] = reordered['evidence']['parts'][1], reordered['evidence']['parts'][0]
        rejected('reordered_manifest_parts', lambda: manifest_path.write_bytes(encoded(reordered)),
                 lambda: manifest_path.write_bytes(original))
        first = folder / manifest['evidence']['parts'][0]['file']
        first_bytes = first.read_bytes()
        rejected('corrupt_evidence_wrapper', lambda: first.write_bytes(first_bytes[:-1] + bytes([first_bytes[-1] ^ 1])),
                 lambda: first.write_bytes(first_bytes))
        absent = first.with_suffix('.held')
        rejected('missing_evidence_wrapper', lambda: first.rename(absent), lambda: absent.rename(first))
        altered = deepcopy(manifest)
        altered['models']['candidate']['model_sha256'] = '0' * 64
        rejected('wrong_reconstructed_model_hash', lambda: manifest_path.write_bytes(encoded(altered)),
                 lambda: manifest_path.write_bytes(original))
        need(package_return(folder, files, models, upload_limit_bytes=8192) == manifest,
             'Compatible package rerun changed its manifest')
        verified = verify_return_package(folder)
        return {'schema': 'one2one-background-r95-packaging-fixture-v1', 'status': 'passed',
            'fixture_limit_bytes': 8192, 'evidence_parts': len(verified['evidence']['parts']),
            'largest_evidence_wrapper': max(p['bytes'] for p in verified['evidence']['parts']),
            'evidence_reconstructed_sha256': verified['evidence']['sha256'],
            'model_reconstructed_sha256': {role: value['model_sha256'] for role, value in verified['models'].items()},
            'negative_cases_rejected': negative, 'compatible_rerun_exact': True,
            'scope': 'Synthetic byte payloads exercise bounded evidence and existing modelpart wrappers; no model or recognition result.'}


def package(root, work, archive):
    plan = verify_evaluation(root, work, archive)
    files = {}
    for relative in ('staging.json', 'cpu-loader-preflight.json', 'loss-guard.json',
                     'evaluation/summary.json', 'evaluation/details.json.gz', 'evaluation/native-stage-arrays.npz',
                     'evaluation/native-predictions.json.gz', 'evaluation/traces.json'):
        files[relative] = (work / relative).read_bytes()
    for name in ('resource-trial', *ROLES):
        for relative in ('receipt.json', 'progress.json', 'fit/args.yaml', 'fit/results.csv'):
            path = work / name / relative
            if path.is_file():
                files[name + '/' + relative] = path.read_bytes()
        log = work / (name + '.log')
        if log.is_file():
            files['logs/' + name + '.txt'] = log.read_bytes()
    for role, entries in plan['roles'].items():
        folder = work / 'datasets' / role
        files['datasets/' + role + '/data.yaml'] = (folder / 'data.yaml').read_bytes()
        for row in entries:
            files['datasets/' + role + '/' + row['label']] = checked(folder / row['label'], row['label_sha256']).read_bytes()
    for name, expected in plan['source_files_sha256'].items():
        files['source/' + name] = checked(root / name, expected).read_bytes()
    for name, expected in plan['provenance_sha256'].items():
        files['inputs/' + name] = checked(work / 'inputs' / name, expected).read_bytes()
    files['inputs/source-manifest.json'] = checked(root / 'data/manifest.json', r47.ORIGINAL_MANIFEST_SHA).read_bytes()
    for name, item in plan['references'].items():
        files['references/' + name + '/manifest.json'] = checked(root / item['manifest_path'], item['manifest_sha256']).read_bytes()
        for identity, row in item['labels'].items():
            files['references/' + name + '/labels/' + identity + '.txt'] = checked(root / row['path'], row['sha256']).read_bytes()
    files['protocol.json'] = (root / PROTOCOL_PATH).read_bytes()
    files['protection-identities.json'] = (root / PROTECTION_PATH).read_bytes()
    files['README.txt'] = ('QFL beta2 baseline versus QFL beta2 with one-to-one actual-background exponent one.\n'
        'Both arms use identical 142-photo training supervision and independent epoch173 initialization.\n'
        'Read evaluation/summary.json and retain all modelparts and return-manifest.json.\n'
        'Both final native heads use original-view strict score>.25 and postclip IoU>.50. R73 primary, R50 sensitivity.\n').encode()
    return package_return(work, files, {role: work / role / 'fit/weights/last.pt' for role in ROLES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('source-check', 'package-fixture', 'prepare', 'verify', 'cpu-loader', 'loss-guard', 'verify-cpu',
        'trial', 'train', 'run-pair', 'evaluate', 'verify-evaluation', 'package', 'verify-return'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--source-revision', required=True)
    parser.add_argument('--script-sha256', required=True)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--inputs-dir', type=Path)
    parser.add_argument('--download-inputs', action='store_true')
    parser.add_argument('--role', choices=ROLES, default='candidate')
    parser.add_argument('--backup-dir', type=Path)
    args = parser.parse_args()
    root, work = args.root.resolve(), args.work.resolve()
    contract = source_check(root, args.source_revision, args.script_sha256)
    if args.command == 'source-check':
        return
    need(root != work and not work.is_relative_to(root) and not root.is_relative_to(work),
         'Work and source folders must be separate')
    if args.command == 'package-fixture':
        print(json.dumps(package_fixture(work), indent=2))
        return
    archive = args.archive.resolve() if args.archive else prior.obtain_archive(work / 'cache/pr137')
    if args.command == 'prepare':
        plan, _, _ = label_plan(root, archive)
        inputs = (args.inputs_dir or work / 'cache/assets').resolve()
        if args.download_inputs:
            r47.obtain_inputs(root, inputs)
            base.obtain_supplementary(root, inputs, plan['roles']['candidate'])
        prepare(root, work, archive, inputs, contract)
    elif args.command in ('verify', 'verify-cpu'):
        plan = verify_stage(root, work, archive)
        if args.command == 'verify-cpu':
            verify_cpu_gates(root, work, plan)
        print('Input/source gates passed; no training performed', flush=True)
    elif args.command == 'cpu-loader':
        print(json.dumps(cpu_loader_preflight(root, work, archive), indent=2))
    elif args.command == 'loss-guard':
        from one2one_background_r95 import run_guard
        inputs = (args.inputs_dir or work / 'cache/assets').resolve()
        if not (work / 'loss-guard.json').exists():
            run_guard(root, inputs, archive, work / 'loss-guard.json')
        verify_cpu_gates(root, work, read(work / 'staging.json'))
    elif args.command in ('trial', 'train'):
        train(root, work, archive, args.role, args.command == 'trial')
    elif args.command == 'run-pair':
        run_pair(root, work, archive, args.backup_dir.resolve() if args.backup_dir else None)
        verify_pair(work, read(work / 'staging.json'))
    elif args.command in ('evaluate', 'verify-evaluation'):
        (evaluate if args.command == 'evaluate' else verify_evaluation)(root, work, archive)
    elif args.command == 'package':
        print(json.dumps(package(root, work, archive), indent=2))
    else:
        print(json.dumps(verify_return_package(work), indent=2))


if __name__ == '__main__':
    main()
