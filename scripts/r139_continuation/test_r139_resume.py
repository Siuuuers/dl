"""Static and standard-library tests; real native GPU parity is the notebook gate."""
from pathlib import Path
import ast
import hashlib
import json
import tempfile
import unittest
import r139_resume as r
import r139_checkpoint_store as disk

class ContinuationTests(unittest.TestCase):
    def test_pinned_source_anchors(self):
        path=Path(__file__).parent/'pinned/source/scripts/run_training_real_r139.py'
        if not path.exists(): path=Path(__file__).resolve().parents[1]/'run_training_real_r139.py'
        raw=path.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),r.DRIVER)
        text=raw.decode()
        train=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='train')
        source=ast.get_source_segment(text,train)
        for proof in (False,True):
            patched=r.patched_source(source,proof)
            compile(patched,'<overlay>','exec')
            self.assertIn('CONTROL.on_save',patched)
            self.assertIn('CONTROL.restore',patched)
            self.assertIn('compare_slot_trace_batches',patched)
            self.assertEqual('if False else None' in patched,proof)
    def test_completed_arm_round_trip_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);out=base/'work';storage=base/'storage'/'arm'
            for name in r.COMPLETE_FILES:
                p=out/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(name.encode())
            r.persist_completed(out,storage)
            restored=base/'restored'
            self.assertTrue(r.restore_completed(storage,restored))
            for name in r.COMPLETE_FILES:
                self.assertEqual((out/name).read_bytes(),(restored/name).read_bytes())
            with self.assertRaises(RuntimeError):
                r.restore_completed(storage,restored)
            (storage/'fit/weights/last.pt').write_bytes(b'corrupt')
            with self.assertRaises(RuntimeError):
                r.check_completed(storage)
    def test_committed_progress(self):
        budget={"batches_per_epoch":36,"images":28400,"optimizer_batch_indices":[0,1,34,41]}
        progress={"epochs":[1],"batches":36,"images":142,"steps":3,"optimizer_batch_indices":[0,1,34]}
        self.assertEqual(disk.validate_progress(progress,budget),1)
        progress['batches']=37
        with self.assertRaises(RuntimeError):
            disk.validate_progress(progress,budget)

if __name__=='__main__': unittest.main()
