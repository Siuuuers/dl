#!/usr/bin/env python3
"""One fixed RBF C-SVC with numeric-only portable inference artifacts."""
from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import math
import warnings

import numpy as np

import proposal_appearance_r133 as appearance


SCHEMA = 'proposal-rbf-r135-v1'
FEATURE_COUNT = appearance.FEATURE_COUNT
BATCH_ROWS = 64
PARITY_ATOL = PARITY_RTOL = 1e-9
CLASSIFIER_SPEC = {
    'family': 'sklearn.svm.SVC', 'C': 1.0, 'kernel': 'rbf', 'gamma': 'scale',
    'class_weight': 'balanced', 'probability': False, 'tol': .001, 'shrinking': True,
    'cache_size': 256, 'max_iter': 100000, 'random_state': 133,
    'fit_thread_limit': 1,
}
ARRAY_NAMES = {'support_vectors', 'dual_coef', 'support_indices'}


def versions(names):
    return {name: importlib.metadata.version(name) for name in names}


def matrix(features):
    value = np.asarray(features, dtype=np.float64, order='C')
    if value.ndim != 2 or value.shape[1] != FEATURE_COUNT or not np.isfinite(value).all():
        raise ValueError('Expected a finite N-by-1620 HOG matrix')
    return value


def array_hash(value, dtype):
    return hashlib.sha256(np.ascontiguousarray(value, dtype=dtype).tobytes()).hexdigest()


def scale_gamma(standardized):
    variance = float(standardized.var())
    if not math.isfinite(variance) or variance < 0:
        raise ValueError('Invalid standardized FIT variance')
    return (1.0 / (FEATURE_COUNT * variance) if variance != 0 else 1.0), variance


def validate_artifact(model):
    if (model.get('schema') != SCHEMA or model.get('score_kind') != 'svm_decision_margin'
            or model.get('feature_spec') != appearance.FEATURE_SPEC
            or model.get('classifier_spec') != CLASSIFIER_SPEC
            or model.get('classes') != [0, 1] or model.get('converged') is not True
            or model.get('native_fit_status') != 0 or model.get('batch_rows') != BATCH_ROWS
            or model.get('support_vectors_file') != 'support-vectors.npz'):
        raise ValueError('Fixed R135 model contract differs')
    iterations = model.get('iterations')
    if (not isinstance(iterations, list) or len(iterations) != 1
            or not isinstance(iterations[0], int) or not 0 < iterations[0] < 100000):
        raise ValueError('Invalid native convergence record')
    if model.get('feature_versions') != versions(appearance.FEATURE_PACKAGES):
        raise ValueError('Feature library versions differ')
    if model.get('portable_versions') != versions(('numpy', 'scipy', 'threadpoolctl')):
        raise ValueError('Portable scoring versions differ')
    params = {}
    for name in ('mean', 'scale'):
        values = np.asarray(model[name], dtype=np.float64)
        if values.shape != (FEATURE_COUNT,) or not np.isfinite(values).all():
            raise ValueError('Invalid scaler ' + name)
        params[name] = values
    if np.any(params['scale'] <= 0):
        raise ValueError('Scaler values must be positive')
    variance = float(model['standardized_fit_variance'])
    gamma = float(model['resolved_gamma'])
    expected_gamma = 1.0 / (FEATURE_COUNT * variance) if variance > 0 else 1.0
    if (not math.isfinite(variance) or variance < 0 or not math.isfinite(gamma) or gamma <= 0
            or gamma != expected_gamma or not math.isfinite(float(model['intercept']))):
        raise ValueError('Invalid resolved gamma or intercept')
    n, rows = model['support_vector_count'], model['fit_rows']
    counts = model['support_class_counts']
    if (not isinstance(n, int) or not isinstance(rows, int) or not 0 < n <= rows
            or not isinstance(counts, list) or len(counts) != 2
            or any(not isinstance(v, int) or v <= 0 for v in counts) or sum(counts) != n):
        raise ValueError('Invalid support-vector census')
    return params


def load_support_vectors(payload, model):
    validate_artifact(model)
    if (hashlib.sha256(payload).hexdigest() != model['support_vectors_sha256']
            or len(payload) != model['support_vectors_bytes']):
        raise ValueError('Support-vector artifact identity differs')
    with np.load(io.BytesIO(payload), allow_pickle=False) as bundle:
        if set(bundle.files) != ARRAY_NAMES or len(bundle.files) != len(ARRAY_NAMES):
            raise ValueError('Support-vector array inventory differs')
        arrays = {name: bundle[name] for name in sorted(ARRAY_NAMES)}
    validate_arrays(model, arrays)
    return arrays


def validate_arrays(model, arrays):
    n = model['support_vector_count']
    if set(arrays) != ARRAY_NAMES:
        raise ValueError('Support-vector array inventory differs')
    for name, shape in (('support_vectors', (n, FEATURE_COUNT)), ('dual_coef', (n,))):
        array = arrays[name]
        if array.dtype != np.dtype('<f8') or array.shape != shape or not np.isfinite(array).all():
            raise ValueError('Invalid numeric support array: ' + name)
    indices = arrays['support_indices']
    if (indices.dtype != np.dtype('<i8') or indices.shape != (n,)
            or len(np.unique(indices)) != n or np.any(indices < 0)
            or np.any(indices >= model['fit_rows'])):
        raise ValueError('Invalid support indices')


def decision_function(model, arrays, features):
    from scipy.spatial.distance import cdist
    from threadpoolctl import threadpool_limits

    values = matrix(features)
    params = validate_artifact(model)
    validate_arrays(model, arrays)
    standardized = (values - params['mean']) / params['scale']
    if not np.isfinite(standardized).all():
        raise ValueError('Nonfinite standardized query')
    result = np.empty(len(values), dtype=np.float64)
    with threadpool_limits(limits=1):
        for start in range(0, len(values), BATCH_ROWS):
            block = standardized[start:start + BATCH_ROWS]
            distance = cdist(block, arrays['support_vectors'], metric='sqeuclidean')
            if not np.isfinite(distance).all() or np.any(distance < 0):
                raise ValueError('Invalid squared kernel distances')
            kernel = np.exp(-model['resolved_gamma'] * distance)
            result[start:start + len(block)] = np.sum(kernel * arrays['dual_coef'][None, :],
                                                       axis=1, dtype=np.float64) + model['intercept']
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite SVC decision margins')
    return result


def fit(features, labels, parent_scaler_model):
    """One native fit; require numeric serialization parity before returning."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.svm import SVC
    from threadpoolctl import threadpool_limits

    if importlib.metadata.version('scikit-learn') != '1.8.0':
        raise ValueError('Expected fixed scikit-learn 1.8.0 fitting runtime')
    values = matrix(features)
    target = np.asarray(labels)
    if target.shape != (len(values),) or set(target.tolist()) != {0, 1}:
        raise ValueError('Both fit classes are required')
    target = target.astype(np.int8)
    params = appearance.validate_artifact(parent_scaler_model)
    standardized = np.ascontiguousarray((values - params['mean']) / params['scale'], dtype=np.float64)
    if not np.isfinite(standardized).all():
        raise ValueError('Nonfinite standardized FIT matrix')
    gamma, variance = scale_gamma(standardized)
    classifier = SVC(C=1.0, kernel='rbf', gamma=gamma, class_weight='balanced', probability=False,
                     tol=.001, shrinking=True, cache_size=256, max_iter=100000, random_state=133)
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        classifier.fit(standardized, target)
    if (classifier.fit_status_ != 0 or np.any(classifier.n_iter_ >= 100000)
            or any(issubclass(w.category, ConvergenceWarning) for w in caught)):
        raise RuntimeError('Fixed SVC did not converge; no artifact may be evaluated')
    if classifier.classes_.tolist() != [0, 1]:
        raise ValueError('Native positive-margin class contract differs')
    arrays = {
        'support_vectors': np.asarray(classifier.support_vectors_, dtype='<f8', order='C'),
        'dual_coef': np.asarray(classifier.dual_coef_[0], dtype='<f8', order='C'),
        'support_indices': np.asarray(classifier.support_, dtype='<i8', order='C'),
    }
    support_counts = classifier.n_support_.astype(int).tolist()
    if np.bincount(target[arrays['support_indices']], minlength=2).tolist() != support_counts:
        raise ValueError('Native support-vector class counts differ')
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    payload = buffer.getvalue()
    model = {
        'schema': SCHEMA, 'score_kind': 'svm_decision_margin',
        'score_meaning': 'Signed adequacy-ranking margin; not a logit or a validated correctness probability.',
        'legacy_policy_field': 'threshold_logit contains this SVM decision margin, not a logit.',
        'feature_spec': copy_json(appearance.FEATURE_SPEC), 'classifier_spec': dict(CLASSIFIER_SPEC),
        'feature_versions': versions(appearance.FEATURE_PACKAGES),
        'portable_versions': versions(('numpy', 'scipy', 'threadpoolctl')),
        'fit_versions': versions((*appearance.FEATURE_PACKAGES, 'scipy', 'threadpoolctl', 'scikit-learn')),
        'classes': [0, 1], 'mean': params['mean'].tolist(), 'scale': params['scale'].tolist(),
        'scaler_refitted': False, 'resolved_gamma': gamma, 'standardized_fit_variance': variance,
        'intercept': float(classifier.intercept_[0]), 'converged': True,
        'native_fit_status': int(classifier.fit_status_), 'iterations': classifier.n_iter_.astype(int).tolist(),
        'class_weights': classifier.class_weight_.tolist(), 'fit_rows': len(values),
        'class_counts': {str(k): int(np.sum(target == k)) for k in (0, 1)},
        'support_vector_count': len(arrays['support_indices']), 'support_class_counts': support_counts,
        'support_vectors_file': 'support-vectors.npz', 'support_vectors_bytes': len(payload),
        'support_vectors_sha256': hashlib.sha256(payload).hexdigest(),
        'feature_array_sha256_f64_le': array_hash(values, '<f8'),
        'label_array_sha256_i8': array_hash(target, 'i1'),
        'standardized_feature_sha256_f64_le': array_hash(standardized, '<f8'),
        'batch_rows': BATCH_ROWS,
        'fit_warnings': [{'category': w.category.__name__, 'message': str(w.message)} for w in caught],
    }
    model = copy_json(model)
    restored = load_support_vectors(payload, model)
    with threadpool_limits(limits=1):
        expected = classifier.decision_function(standardized)
    observed = decision_function(model, restored, values)
    delta = float(np.max(np.abs(expected - observed)))
    if not np.allclose(expected, observed, atol=PARITY_ATOL, rtol=PARITY_RTOL):
        raise RuntimeError('Portable SVC failed all-FIT native margin parity')
    model.update(native_portable_max_absolute_margin_delta=delta,
                 native_portable_parity_rows=len(values),
                 native_portable_atol=PARITY_ATOL, native_portable_rtol=PARITY_RTOL)
    return model, payload


def copy_json(value):
    return json.loads(json.dumps(value, allow_nan=False))
