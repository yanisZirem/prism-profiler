"""
Class balancing INSIDE cross-validation folds.

Resampling (SMOTE, ADASYN, under-sampling…) must only ever see the TRAINING part of
each fold: if the whole dataset is oversampled first, synthetic copies of a sample end
up in the test fold and every metric becomes optimistic. These helpers are used by
`train_models` (as a step of an imblearn Pipeline, applied at fit time only, never at
predict time) and by `train_DL` (applied to the training part of each fold).
"""
from collections import Counter

import numpy as np

BALANCING_CHOICES = ['None', 'SMOTE', 'ADASYN', 'RandomOverSampler',
                     'RandomUnderSampler', 'NearMiss']


def resample_training_fold(X, y, name='SMOTE', random_state=1):
    """Balance one training fold. Returns (X, y) unchanged if the technique cannot be
    applied to this fold (class too small, no neighbours of another class…)."""
    if not name or str(name).lower() == 'none':
        return X, y
    y_arr = np.asarray(y)
    counts = Counter(y_arr.tolist())
    if len(counts) < 2:
        return X, y
    smallest = min(counts.values())
    try:
        if name == 'SMOTE':
            if smallest < 2:
                return X, y
            from imblearn.over_sampling import SMOTE
            s = SMOTE(k_neighbors=max(1, min(5, smallest - 1)), random_state=random_state)
        elif name == 'ADASYN':
            if smallest < 2:
                return X, y
            from imblearn.over_sampling import ADASYN
            s = ADASYN(n_neighbors=max(1, min(5, smallest - 1)), random_state=random_state)
        elif name == 'RandomOverSampler':
            from imblearn.over_sampling import RandomOverSampler
            s = RandomOverSampler(random_state=random_state)
        elif name == 'RandomUnderSampler':
            from imblearn.under_sampling import RandomUnderSampler
            s = RandomUnderSampler(random_state=random_state)
        elif name == 'NearMiss':
            from imblearn.under_sampling import NearMiss
            s = NearMiss(version=1, n_neighbors=max(1, min(3, smallest)))
        else:
            return X, y
        return s.fit_resample(X, y)
    except Exception:
        return X, y


def make_fold_sampler(name):
    """imblearn FunctionSampler (a pipeline step) or None when no balancing is requested."""
    if not name or str(name).lower() == 'none':
        return None
    from imblearn import FunctionSampler
    return FunctionSampler(func=resample_training_fold, kw_args={'name': name, 'random_state': 1},
                           validate=False)
