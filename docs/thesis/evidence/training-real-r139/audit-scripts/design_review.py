"""Source-only independent R139 design review; no model or native runtime import."""
from pathlib import Path
from fractions import Fraction
from collections import Counter
import hashlib
import json

ROOT = Path('/workspace/scratch/07941ed53701/dl')
OUT = Path(__file__).resolve().parent
paths = [
    'scripts/run_training_labels_r113.py',
    'scripts/run_training_rotation_r127.py',
    'scripts/rotation_trace_r127.py',
    'scripts/partial_front_sampling.py',
    'scripts/prepare_thin_training_r120.py',
    'docs/thesis/evidence/training-rotation-r127/protocol.json',
    'docs/thesis/evidence/real-review-r138/review-ledger.json',
    'docs/thesis/evidence/real-review-r138/summary.json',
]
hashes = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}
old = json.loads((ROOT/paths[5]).read_text())
review = json.loads((ROOT/paths[6]).read_text())
summary = json.loads((ROOT/paths[7]).read_text())
selected = [r for r in review['images'] if r['annotation_complete']]
assert len(selected) == 1 and selected[0]['image_id'] == 'frame_0127'
assert selected[0]['candidate_rows'] == 43
assert selected[0]['candidate_counts']['known_corner_groups'] == {'0':0,'1':10,'2':33}
assert all(r['training_admission'] is False for r in review['images'])
nb, epochs, batch, nbs = 36, 200, 4, 64
warmup = 3 * nb
last = -1
indices = []
for ni in range(nb*epochs):
    accumulate = max(1, round(Fraction(1) + Fraction(nbs//batch-1)*ni/warmup)) if ni < warmup else nbs//batch
    if ni - last >= accumulate:
        indices.append(ni)
        last = ni
assert indices == old['per_arm_budget']['optimizer_batch_indices']
assert len(indices) == 463
omitted = Counter(i % 129 for i in range(200))
exposures = Counter(200-omitted[i] for i in range(129))
assert exposures == {198:71,199:58}
assert sum(k*v for k,v in exposures.items()) + 13*200 == 28200
report = {
    'schema':'r139-independent-source-design-review-v1',
    'date':'2026-12-28',
    'timezone':'Asia/Hong_Kong',
    'status':'source_review_completed_native_pending',
    'source_sha256':hashes,
    'qualified_bank':{'image_ids':['frame_0127'],'fronts':43,'known_corner_groups':{'0':0,'1':10,'2':33},'historical_review_not_yet_train_admission':True},
    'independent_budget':{'slots_per_pass':142,'passes':200,'batch':4,'batches':7200,'presentations':28400,'warmup_batches':108,'optimizer_updates':463,'first_pass_update_indices':[x for x in indices if x<36],'last_update_index':indices[-1],'final_unstepped_batch_count':7199-indices[-1],'new_photo_presentations':200,'old_photo_presentations':28200,'old_nonempty_exposure_counts':dict(exposures),'empty_photo_presentations_each':200},
    'source_findings':[
        {'finding':'R127 observation can be installed with expected_degrees=0 in both arms. Its hardcoded5/0 comparator is not the data-study comparator.','source':'rotation_trace_r127.install_rotation_trace / compare_rotation_trace_batches'},
        {'finding':'The pinned graph disables all image mixing. Its seven private Albumentations leaves are image-only and nonspatial. Global/private RNG states, aliases and realized parameters are observable.','source':'rotation_trace_r127.graph_config / _observe_compose'},
        {'finding':'Per-image final pixel hashes are needed inside mixed batches. The frozen trace exposes only the whole batch image tensor hash.','source':'run_training_labels_r113.consumed_trace'},
        {'finding':'The old prefix checks assume2/4batches and one update per batch. A fullpass pilot needs its13 actual update indices and must retain epochs200.','source':'run_training_labels_r113.expected_budget / train'},
        {'finding':'The native R120 observer pattern records actual affine keep masks and source-row visibility without reimplementing transforms. Empty photographs need explicit zero-row handling.','source':'prepare_thin_training_r120 observed_keypoints / observed_candidates / observed_affine'},
        {'finding':'Unknown source corners must remain unavailable, but their unused nativeXY may move. Horizontal flips reorder the two slots. Do not add a coordinate-zeroing treatment.','source':'docs/thesis/research-real-data-occlusion-r130.md section4'},
        {'finding':'An explicit isolated142-ID order common to both new arms is coherent when declared as a new common schedule. It is not historical R127 order reproduction.','source':'R138 fixed-slot contrast and partial_front_sampling.install pattern'},
        {'finding':'The public source supports fresh arms and verified completed artifacts, not private interrupted optimizer continuation.','source':'run_training_labels_r113.restore_completed_backup / R138 feasibility'},
    ],
    'native_required_gates':[
        'Byte-bound complete source/cache inventory; held photographs excluded from the new bank.',
        'Exactly142 consumed slots per pass, last batch2, one new-image substitution, protectedempty exposures and balanced omissions.',
        'Source identity/bytes and final pixels/labels equal for sharedslots; only declared source differences for substitutions.',
        'Identical native draws/global/private RNG boundaries and actual nonspatialparameters in pairedslots.',
        'Everynew source row accounted for as retained or dropped; source-unknown visibility neverinvented; flippermutation explicit.',
        'Native finite loss/gradients, actualweight updates and exact optimizerbatchindices.',
        'Fullpass timing includes validation/save; measuredarms restart from sharedinitializer afterdisposablepilot.',
    ],
    'scientific_limits':['one newlycomplete photograph is a narrow dataaddition','one pairedseed does not measure seedvariability','same-recording reusedDEV and initializerselection exposure remain','historical7/19 or optional7/18 is not the new causalcontrol','nativevalidity does not establish recognitionimprovement'],
    'execution':{'model_imports':0,'native_loader_runs':0,'model_forwards':0,'optimizer_updates':0},
}
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'design-review.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'status':report['status'],'bank':report['qualified_bank'],'budget':report['independent_budget']},indent=2))
