#!/usr/bin/env python3
"""Check fixed-target QFL algebra without loading data, a model or an optimizer.

The numbers are illustrative loss-term derivatives, not measured cassette
training gradients. Native normalization and network Jacobians are not modeled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def probability(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def bce(z, q):
    return np.logaddexp(0.0, z) - q * z


def loss(z, q, beta):
    p = probability(z)
    return np.abs(p - q) ** beta * bce(z, q)


def gradient(z, q, beta):
    p = probability(z)
    d = p - q
    if beta == 0:
        return d
    # beta=1 has a cusp at p=q for an interior soft target. At an exact
    # equality this formula chooses the zero subgradient of abs, not a
    # nonexistent two-sided derivative. beta>1 is differentiable there.
    return np.abs(d) ** beta * d + beta * np.sign(d) * np.abs(d) ** (beta - 1) * p * (1 - p) * bce(z, q)


def run(output: Path, png: Path | None = None):
    output.mkdir(parents=True, exist_ok=True)
    ps = np.asarray([0.01, 0.05, 0.25, 0.5, 0.75, 0.9, 0.99])
    qs = np.asarray([0.0, 0.2, 0.6, 0.9, 1.0])
    p, q = np.meshgrid(ps, qs)
    z = np.log(p / (1 - p))
    h = 1e-5
    errors = {}
    for beta in (0, 1, 2):
        numeric = (loss(z + h, q, beta) - loss(z - h, q, beta)) / (2 * h)
        analytic = gradient(z, q, beta)
        differentiable = np.abs(probability(z) - q) > 1e-4 if beta == 1 else np.ones_like(q, dtype=bool)
        error = float(np.max(np.abs(numeric - analytic)[differentiable]))
        assert error < 1e-7, (beta, error)
        assert np.all(np.sign(analytic) == np.sign(probability(z) - q))
        errors[str(beta)] = error
    residual = p - q
    explicit = residual ** 3 + 2 * residual * p * (1 - p) * bce(z, q)
    assert np.allclose(explicit, gradient(z, q, 2), atol=1e-14)
    # A normalized residual floor is a convex BCE/QFL mixture.
    mixture_errors = []
    for epsilon in (0.01, 0.1, 1.0):
        coefficient = epsilon / (1 + epsilon)
        floor = (residual ** 2 + epsilon) * bce(z, q) / (1 + epsilon)
        mixture = coefficient * bce(z, q) + (1 - coefficient) * loss(z, q, 2)
        mixture_errors.append(float(np.max(np.abs(floor - mixture))))
        assert np.allclose(floor, mixture, atol=1e-14)
    ratios = []
    for value in ps:
        logit = np.log(value / (1 - value))
        ratios.append({
            'p': float(value), 'q': 0.0,
            'bce_logit_gradient': float(value),
            'qfl_beta1_over_bce': float(gradient(logit, 0.0, 1) / value),
            'qfl_beta2_over_bce': float(gradient(logit, 0.0, 2) / value),
            'vfl_alpha075_gamma2_over_qfl_beta2': 0.75,
        })
    result = {
        'schema': 'qfl-fixed-target-algebra-r87-v1',
        'status': 'passed',
        'scope': 'Synthetic fixed-target scalar algebra. No trained model, images, assignments or optimizer.',
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'finite_difference_step': h,
        'finite_difference_max_absolute_errors': errors,
        'beta1_cusp_handling': 'Exclude p=q interior soft-target cusp from derivative verification. Zero is an admissible abs subgradient at exact equality.',
        'grid_probabilities': ps.tolist(), 'grid_targets': qs.tolist(),
        'normalized_floor_mixture_max_errors': mixture_errors,
        'zero_target_examples': ratios,
        'selected_training_hyperparameter': None,
        'model_forwards': 0, 'optimizer_updates': 0,
        'limits': [
            'The target is detached and held fixed. Actual assignments and targets change during training.',
            'Ratios compare identical p, q, normalization and gain. Model-wide gradients also depend on network Jacobians.',
            'An evaluation extra need not have q=0. Positive-target extras may receive upward gradients.',
            'The derivative of the probability-dependent modulator is included.',
        ],
    }
    (output / 'gradient-algebra.json').write_text(json.dumps(result, indent=2) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.hashsalt': 'qfl-gradient-r87', 'font.size': 10})
    values = np.linspace(0.01, 0.99, 500)
    logits = np.log(values / (1 - values))
    fig, ax = plt.subplots(figsize=(7.3, 4.2), layout='constrained')
    ax.axhline(1, color='#344256', linestyle='--', label='Native BCE')
    ax.plot(values, gradient(logits, 0.0, 1) / values, color='#168a8a', label='QFL, beta = 1 (untrained hypothesis)')
    ax.plot(values, gradient(logits, 0.0, 2) / values, color='#d97a31', label='QFL, beta = 2 (completed loss form)')
    ax.axvline(0.25, color='#a2a9b3', linewidth=0.8)
    ax.scatter([0.25], [ratios[2]['qfl_beta2_over_bce']], color='#d97a31', zorder=4)
    ax.annotate('p = 0.25: 0.1704 of BCE', (0.25, ratios[2]['qfl_beta2_over_bce']),
                xytext=(0.35, 0.08), arrowprops={'arrowstyle': '-', 'color': '#6b7280'}, fontsize=9)
    ax.set(xlabel='Predicted score p for a fixed zero target', ylabel='Logit-gradient magnitude / native BCE',
           title='How focal modulation changes one negative loss term', ylim=(0, 1.45), xlim=(0, 1))
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#e7eaf0', linewidth=0.6)
    ax.legend(loc='upper left', frameon=False, fontsize=9)
    svg_path = output / 'negative-gradient-ratio.svg'
    fig.savefig(svg_path, metadata={'Date': None})
    # Matplotlib emits trailing separators in SVG path data. Newlines retain
    # those token boundaries while making the generated source whitespace-clean.
    svg_path.write_text('\n'.join(line.rstrip() for line in svg_path.read_text().splitlines()) + '\n')
    if png:
        png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png, dpi=190)
    plt.close(fig)
    print(json.dumps({'status': 'passed', 'finite_difference_max_error': max(errors.values()),
                      'q0_p025_beta2_over_bce': ratios[2]['qfl_beta2_over_bce']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('docs/thesis/evidence/qfl-gradient-r87'))
    parser.add_argument('--png', type=Path)
    args = parser.parse_args()
    run(args.output, args.png)
