"""Contract examples for R142 geometry, ownership and protected-primary logic."""
import copy
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import head_selector_r142 as selector


def pred(box, score=.6):
    return {"bbox_xyxy": list(box), "confidence": score, "class_id": 0,
            "keypoints": [[0., 0., .1], [0., 0., .1]]}


def ref(box, known=0):
    return {"bbox_xyxy": list(box), "class_id": 0,
            "keypoints": [[0., 0., 2 if known > 0 else 0], [0., 0., 2 if known > 1 else 0]]}


def fixed_model():
    return {"schema": selector.SCHEMA, "feature_spec": copy.deepcopy(selector.FEATURE_SPEC),
            "fit_spec": copy.deepcopy(selector.FIT_SPEC), "classes": [0, 1], "converged": True,
            "mean": [0.] * 8, "scale": [1.] * 8, "coef": [1.] + [0.] * 7, "intercept": 0.}


class SelectorContracts(unittest.TestCase):
    def test_support_uses_unfiltered_pool_and_first_native_tie(self):
        alternative = pred([10, 10, 20, 20], .75)
        pool = [pred([10, 10, 20, 20], .2), pred([10, 10, 20, 20], .2)]
        values = selector.feature_matrix([alternative], pool, [pred([50, 50, 60, 60])], (100, 100))[0]
        np.testing.assert_allclose(values, [math.log(3), math.log(.2/.8), 1, .2, 0, 0, .1, 0], rtol=0, atol=1e-14)
        # Equal agreement with unequal IoU/confidence exposes the native-order tie.
        first, second = pred([10, 10, 20, 20], .3), pred([10, 10, 30, 20], .6)
        before = selector.feature_matrix([alternative], [first, second], [], (100, 100))[0]
        after = selector.feature_matrix([alternative], [second, first], [], (100, 100))[0]
        self.assertEqual(before[2], 1)
        self.assertEqual(after[2], .5)
        self.assertEqual(before[3], after[3])
        values, indices = selector.feature_matrix_and_support([alternative],
            [pred([0,0,0,0]), first, second], [], (100,100))
        self.assertEqual(indices,[1])
        np.testing.assert_array_equal(values[0], before)

    def test_no_support_empty_and_degenerate_pool_are_explicit(self):
        alternative = pred([0, 0, .0001, .0002])
        empty = selector.feature_matrix([alternative], [], [], (100, 100))[0]
        unrelated = selector.feature_matrix([alternative], [pred([50, 50, 60, 60])], [], (100, 100))[0]
        invalid = selector.feature_matrix([alternative], [pred([0, 0, 0, 0])], [], (100, 100))[0]
        np.testing.assert_array_equal(empty, unrelated)
        np.testing.assert_array_equal(empty, invalid)
        self.assertAlmostEqual(empty[1], math.log(1e-6/(1-1e-6)))
        np.testing.assert_array_equal(empty[2:], np.zeros(6))
        self.assertEqual(selector.feature_matrix([], [], []).shape, (0, 8))

    def test_adequacy_ownership_overlap_and_tie_break(self):
        references = [ref([0, 0, 10, 10], 0), ref([20, 0, 30, 10], 1)]
        proposals = [pred([0, 0, 10, 10], .6), pred([0, 0, 10, 10], .7),
                     pred([20, 0, 30, 10], .8), pred([20, 0, 30, 10], .8),
                     pred([4, 4, 14, 14]), pred([50, 50, 60, 60]), pred([0, 0, 0, 2])]
        result = selector.select_training_examples(proposals, references, [1, 2, 4, 3, 5, 6, 7])
        self.assertEqual([(r['anchor'],r['label']) for r in result['selected']], [(2,1),(3,1),(5,0),(6,0)])
        self.assertEqual(result['counts'], {'positive': 2, 'duplicate_adequate_proposal': 2,
                                            'inadequate_overlap': 1, 'zero_intersection': 1, 'invalid_geometry': 1})
        self.assertEqual(result['positive_known_corner_counts'], {'0': 1, '1': 1})
        ambiguous = selector.select_training_examples([pred([0, 0, 20, 10])],
            [ref([0,0,10,10]),ref([10,0,20,10])], [9])
        self.assertEqual(ambiguous['counts'], {'multiple_eligible_references': 1})
        self.assertEqual(ambiguous['selected'], [])

    def test_primary_protected_against_higher_score_conflict_and_anchor_collision(self):
        primary = [pred([0,0,10,10], .4)]
        alternate = [pred([0,0,10,10], .99), pred([20,0,30,10], .6)]
        original = copy.deepcopy((primary, alternate))
        result = selector.apply_policy(primary, [3], alternate, [4,3], [2.,1.], 1.)
        self.assertEqual(result['predictions'], primary + [alternate[1]])
        self.assertIs(result['predictions'][0], primary[0])
        self.assertEqual(result['final_prediction_ids'], ['one2one/A3','one2many/A3'])
        self.assertEqual(result['blocked'][0]['reason'], 'primary_conflict')
        self.assertEqual((primary,alternate), original)

    def test_iou_equal_half_is_retained_and_margin_boundary_is_inclusive(self):
        primary, alternate = [pred([0,0,10,10])], [pred([0,0,20,10])]
        self.assertEqual(selector.box_iou(primary[0]['bbox_xyxy'],alternate[0]['bbox_xyxy']), .5)
        result = selector.apply_policy(primary,[1],alternate,[2],[.8],.8)
        self.assertEqual(len(result['added']),1)

    def test_ordered_conflicts_and_abstention_preserve_primary(self):
        primary = [pred([90,90,99,99])]
        alternate = [pred([0,0,10,10],.5),pred([0,0,10,10],.6),pred([20,0,30,10],.6),pred([20,0,30,10],.6)]
        result = selector.apply_policy(primary,[5],alternate,[1,2,4,3],[1,1,1,1],1)
        self.assertEqual([r['anchor'] for r in result['added']], [2,3])
        self.assertEqual([r['reason'] for r in result['blocked']], ['added_conflict','added_conflict'])
        abstain = selector.apply_policy(primary,[5],alternate,[1,2,4,3],[1,1,1,1],None)
        self.assertEqual(abstain['predictions'],primary)
        self.assertEqual(abstain['added'],[])

    def test_portable_adapter_and_invalid_candidates(self):
        alternate = [pred([0,0,10,10],.75),pred([20,0,20,10])]
        model = fixed_model()
        result = selector.apply_frame([],[],alternate,[1,2],[],model,math.log(3)-1e-12,(100,100))
        self.assertEqual(result['predictions'], [alternate[0]])
        self.assertEqual(result['margins'][1],None)
        self.assertEqual(result['blocked'][0]['reason'],'invalid_geometry')
        self.assertAlmostEqual(result['margins'][0],math.log(3))

    def test_invalid_input_and_model_fail_before_policy(self):
        for bad in (float('nan'),float('inf'),True):
            with self.assertRaises(ValueError):
                selector.feature_matrix([pred([0,0,10,10],bad)],[],[])
        with self.assertRaises(ValueError):
            selector.apply_policy([],[],[pred([0,0,1,1]),pred([2,2,3,3])],[1,1],[0,0],0)
        with self.assertRaises(ValueError):
            selector.feature_matrix([pred([-1,0,10,10])],[],[])
        with self.assertRaises(ValueError):
            selector.feature_matrix([pred([0,0,1e-200,1e-200])],[],[])
        with self.assertRaises(ValueError):
            selector.apply_policy([],[],[pred([0,0,1,1])],[1],[float('nan')],None)
        model = fixed_model(); model['scale'][0] = 0
        with self.assertRaises(ValueError):
            selector.decision_function(model,np.zeros((1,8)))
        model = fixed_model(); model['feature_spec']['logit_clip'][0] = 1e-5
        with self.assertRaises(ValueError):
            selector.decision_function(model,np.zeros((1,8)))


if __name__ == '__main__':
    unittest.main()
