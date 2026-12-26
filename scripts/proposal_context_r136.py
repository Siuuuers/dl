#!/usr/bin/env python3
"""Fixed inside-plus-context HOG features and one portable linear verifier."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import warnings

import numpy as np

import proposal_appearance_r133 as appearance


SCHEMA = 'proposal-context-r136-v1'
FEATURE_COUNT = 3240
CONTEXT_MINIMUM_PIXELS = 8.0
CONTEXT_FRACTION = .25
FEATURE_SPEC = {
    'input': 'original RGB Pillow image',
    'inside': json.loads(json.dumps(appearance.FEATURE_SPEC)),
    'context': {
        'extractor': 'unchanged proposal_appearance_r133.extract_features',
        'padding': 'max(8.0,0.25*original_float_width_or_height) per side before clipping/rounding',
        'minimum_pixels': CONTEXT_MINIMUM_PIXELS, 'fraction': CONTEXT_FRACTION,
        'includes_inside': True, 'synthetic_padding': False,
        'invalid': 'Original ROI must be valid before context expansion.',
    },
    'order': ['inside', 'context'], 'feature_count': FEATURE_COUNT,
}
FIT_SPEC = dict(appearance.FIT_SPEC)


def versions(names):
    return {name: importlib.metadata.version(name) for name in names}


def array_hash(values, dtype):
    return hashlib.sha256(np.ascontiguousarray(values, dtype=dtype).tobytes()).hexdigest()


def context_box(image, xyxy):
    appearance.crop_bounds(image, xyxy)
    box = np.asarray(xyxy, dtype=np.float64)
    padx = max(CONTEXT_MINIMUM_PIXELS, CONTEXT_FRACTION * float(box[2] - box[0]))
    pady = max(CONTEXT_MINIMUM_PIXELS, CONTEXT_FRACTION * float(box[3] - box[1]))
    expanded = box + np.asarray([-padx, -pady, padx, pady], dtype=np.float64)
    if not np.isfinite(expanded).all():
        raise ValueError('Nonfinite expanded context box')
    return expanded.tolist()


def extract_features(image, xyxy):
    inside = appearance.extract_features(image, xyxy)
    outside = appearance.extract_features(image, context_box(image, xyxy))
    result = np.concatenate((inside, outside))
    if result.shape != (FEATURE_COUNT,) or result.dtype != np.float64 or not np.isfinite(result).all():
        raise ValueError('Context HOG feature contract differs')
    return result


def matrix(features):
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != FEATURE_COUNT or not np.isfinite(values).all():
        raise ValueError('Expected a finite N-by-3240 feature matrix')
    return values


def validate_artifact(model):
    if (model.get('schema') != SCHEMA or model.get('score_kind') != 'linear_decision_logit'
            or model.get('feature_spec') != FEATURE_SPEC or model.get('fit_spec') != FIT_SPEC
            or model.get('classes') != [0, 1] or model.get('converged') is not True):
        raise ValueError('Fixed R136 feature/fit contract differs')
    if model.get('feature_versions') != versions(appearance.FEATURE_PACKAGES):
        raise ValueError('Context feature library versions differ')
    params = {}
    for name in ('mean', 'scale', 'coef'):
        values = np.asarray(model[name], dtype=np.float64)
        if values.shape != (FEATURE_COUNT,) or not np.isfinite(values).all():
            raise ValueError('Invalid context model ' + name)
        params[name] = values
    if np.any(params['scale'] <= 0) or not math.isfinite(float(model['intercept'])):
        raise ValueError('Invalid context scaling/intercept')
    if not isinstance(model.get('iterations'), int) or not 0 < model['iterations'] < 2000:
        raise ValueError('Invalid context convergence record')
    return params


def decision_function(model, features):
    from threadpoolctl import threadpool_limits
    values, params = matrix(features), validate_artifact(model)
    with threadpool_limits(limits=1):
        result = ((values - params['mean']) / params['scale']) @ params['coef'] + model['intercept']
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite context decision logits')
    return result


def fit(features, labels):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    if importlib.metadata.version('scikit-learn') != '1.8.0':
        raise ValueError('Expected the fixed scikit-learn 1.8.0 fitting runtime')
    values, target = matrix(features), np.asarray(labels)
    if target.shape != (len(values),) or set(target.tolist()) != {0, 1}:
        raise ValueError('Both context fit classes are required')
    target = target.astype(np.int8)
    scaler = StandardScaler(with_mean=True, with_std=True)
    classifier = LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', max_iter=2000,
                                    class_weight='balanced', random_state=133)
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        transformed = scaler.fit_transform(values)
        classifier.fit(transformed, target)
    if (int(classifier.n_iter_.max()) >= 2000
            or any(issubclass(w.category, ConvergenceWarning) for w in caught)):
        raise RuntimeError('Fixed context classifier failed to converge')
    model = {
        'schema': SCHEMA, 'score_kind': 'linear_decision_logit',
        'feature_spec': json.loads(json.dumps(FEATURE_SPEC)), 'fit_spec': dict(FIT_SPEC),
        'feature_versions': versions(appearance.FEATURE_PACKAGES),
        'fit_versions': versions((*appearance.FEATURE_PACKAGES, 'scipy', 'scikit-learn', 'threadpoolctl')),
        'classes': classifier.classes_.astype(int).tolist(),
        'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
        'coef': classifier.coef_[0].tolist(), 'intercept': float(classifier.intercept_[0]),
        'converged': True, 'iterations': int(classifier.n_iter_[0]), 'fit_rows': len(values),
        'class_counts': {str(k): int(np.sum(target == k)) for k in (0, 1)},
        'feature_array_sha256_f64_le': array_hash(values, '<f8'),
        'inside_feature_array_sha256_f64_le': array_hash(values[:, :appearance.FEATURE_COUNT], '<f8'),
        'label_array_sha256_i8': array_hash(target, 'i1'),
        'scaler_fit_on': 'FIT photograph proposals only; all3240features',
        'score_meaning': 'Linear adequacy-ranking logit; sigmoid is not an established correctness probability.',
        'fit_warnings': [{'category': w.category.__name__, 'message': str(w.message)} for w in caught],
    }
    model = json.loads(json.dumps(model, allow_nan=False))
    with threadpool_limits(limits=1):
        expected = classifier.decision_function(transformed)
    observed = decision_function(model, values)
    delta = float(np.max(np.abs(expected - observed)))
    if not np.allclose(expected, observed, rtol=1e-12, atol=1e-10):
        raise RuntimeError('Portable context classifier failed all-FIT native logit parity')
    model.update(native_portable_max_absolute_logit_delta=delta, native_portable_parity_rows=len(values),
                 native_portable_rtol=1e-12, native_portable_atol=1e-10)
    return model
