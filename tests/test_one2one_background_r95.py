"""Focused checks for the new exponent-one route, before native model guards."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import one2one_background_r94 as previous
import one2one_background_r95 as proposed

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'CPU torch is required; native notebook guard also runs these invariants')
class BackgroundExponentTests(unittest.TestCase):
    def test_mask_routing_and_autograd_guard(self):
        result = proposed.scalar_guard()
        self.assertEqual(result['status'], 'passed')
        self.assertTrue(result['foreground_zero_target_preserved'])
        self.assertTrue(result['background_exponent_one_has_gradient'])
        self.assertLess(max(result['maximum_analytic_gradient_errors'].values()), 1e-12)

    def test_derivative_allocation_is_not_uniformly_intermediate(self):
        # Independent analytic derivatives detect accidentally detached focal
        # factors. The two inequalities also guard against treating gamma1 as
        # an interpolation of the earlier gradients at every score.
        p = torch.tensor([.001, .01, .1, .25, .5, .9, .99], dtype=torch.float64)
        z = torch.logit(p).reshape(1, -1, 1).requires_grad_()
        q = torch.zeros_like(z)
        foreground = torch.zeros((1, len(p)), dtype=torch.bool)
        terms = proposed.background_terms(z, q, foreground, 'candidate', 'one2one')[2]
        derivative = torch.autograd.grad(terms.sum(), z)[0].flatten()
        independent = p * (p - (1 - p) * torch.log1p(-p))
        torch.testing.assert_close(derivative, independent, rtol=1e-12, atol=1e-12)
        old_terms = previous.mixture_terms(z, q, foreground, 'candidate', 'one2one')[2]
        old_derivative = torch.autograd.grad(old_terms.sum(), z)[0].flatten()
        self.assertTrue(bool((derivative > 0).all()))
        self.assertLess(float(derivative[1]), float(old_derivative[1]))
        self.assertGreater(float(derivative[4]), float(old_derivative[4]))
        self.assertGreater(float(terms.detach().sum()), 0.)  # Empty images retain supervision.

    def test_receipt_rejects_old_mixture_and_wrong_foreground_route(self):
        z = torch.tensor([[[-2.], [.4], [1.2], [-.7]]], dtype=torch.float64)
        q = torch.tensor([[[0.], [.65], [0.], [0.]]], dtype=torch.float64)
        foreground = torch.tensor([[True, True, False, False]])
        native, focal, selected = proposed.background_terms(z, q, foreground, 'candidate', 'one2one')
        weight = 1.7
        native, focal, selected = (x * weight for x in (native, focal, selected))
        gamma1 = native * z.sigmoid()
        stats = {
            'actual_native_mask_used': True, 'mask_consumed_once': True,
            'foreground_zero_target_anchors': 1, 'foreground_anchors': 2,
            'background_anchors': 2, 'exponent1_background_anchors': 2,
            'selected_background_focal_beta': 1,
            'native_background_bce_numerator': float(native[~foreground].sum()),
            'focal_background_bce_numerator': float(focal[~foreground].sum()),
            'focal_foreground_bce_numerator': float(focal[foreground].sum()),
            'exponent1_background_bce_numerator': float(gamma1[~foreground].sum()),
            'selected_background_bce_numerator': float(selected[~foreground].sum()),
            'selected_foreground_bce_numerator': float(selected[foreground].sum()),
            'selected_bce_numerator': float(selected.sum()),
        }
        proposed.verify_selected_statistics(stats, 'candidate', 'one2one')
        old = deepcopy(stats)
        old['selected_background_bce_numerator'] = .5 * (
            old['native_background_bce_numerator'] + old['focal_background_bce_numerator'])
        old['selected_bce_numerator'] = old['selected_foreground_bce_numerator'] + old['selected_background_bce_numerator']
        with self.assertRaisesRegex(ValueError, 'Actual selected classification objective differs'):
            proposed.verify_selected_statistics(old, 'candidate', 'one2one')
        wrongly_routed = deepcopy(stats)
        wrongly_routed['selected_foreground_bce_numerator'] = float(gamma1[foreground].sum())
        with self.assertRaisesRegex(ValueError, 'Actual selected classification objective differs'):
            proposed.verify_selected_statistics(wrongly_routed, 'candidate', 'one2one')
        nonzero_background = q.clone()
        nonzero_background[0, 2, 0] = .2
        with self.assertRaisesRegex(ValueError, 'native background target contract'):
            proposed.background_terms(z, nonzero_background, foreground, 'candidate', 'one2one')


if __name__ == '__main__':
    unittest.main()
