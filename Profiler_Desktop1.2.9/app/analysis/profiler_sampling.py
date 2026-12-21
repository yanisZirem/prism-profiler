
import pandas as pd
import profiler_perf
from imblearn.over_sampling import SMOTE, ADASYN
import streamlit as st

_N_JOBS = profiler_perf.OUTER_JOBS  # budget CPU partagé, pas -1 en dur



# @st.cache_data
def apply_sampling(df, technique='none', _progress_bar=None):
    class _NoBar:
        def progress(self, *a, **k):
            pass
    if _progress_bar is None:
        _progress_bar = _NoBar()
    NON_FEATURE_COLS = ['Class', 'ID', 'File', 'RT', 'Sum', 'Original_index']
    meta_cols = [c for c in df.columns if str(c).endswith('_meta')]
    cols_to_drop = [c for c in NON_FEATURE_COLS + meta_cols if c in df.columns]
    X = df.drop(cols_to_drop, axis=1, errors='ignore').select_dtypes(include='number')
    y = df['Class']
    sampler = None

    # Vérifiez la distribution des classes avant le suréchantillonnage
    class_counts_before = y.value_counts()
    st.write("Class Distribution Before Oversampling :")
    st.write(class_counts_before)

    min_count = int(class_counts_before.min()) if len(class_counts_before) else 0
    if technique in ('smote', 'adasyn') and min_count < 2:
        st.error("Oversampling needs at least 2 samples in every class "
                 f"(smallest class has {min_count}).")
        _progress_bar.progress(1.0)
        return df
    k = max(1, min(5, min_count - 1))

    def _make(cls, **kw):
        try:
            return cls(n_jobs=_N_JOBS, **kw)
        except TypeError:       # n_jobs removed in recent imbalanced-learn
            return cls(**kw)

    if technique == 'smote':
        sampler = _make(SMOTE, k_neighbors=k, sampling_strategy='not majority')
    elif technique == 'adasyn':
        sampler = _make(ADASYN, n_neighbors=max(2, k), sampling_strategy='minority')

    if sampler:
        # ── NaN guard ────────────────────────────────────────────────────────
        nan_cols = X.columns[X.isna().any()].tolist()
        if nan_cols:
            st.error(
                " **Missing values detected in your dataset.**\n\n"
                "Oversampling algorithms (SMOTE / ADASYN) cannot handle NaN values. "
                "Please follow these steps before applying oversampling:\n\n"
                "1. Go to the **Preprocessing** step\n"
                "2. Apply **Imputation** (e.g. mean, median, or KNN imputer...)\n"
                "3. Come back here and select the **preprocessed dataset**\n"
                "4. Then apply oversampling\n\n"
                f"Columns with missing values: `{', '.join(nan_cols)}`"
            )
            _progress_bar.progress(1.0)
            return df
        # ─────────────────────────────────────────────────────────────────────
        try:
            X_resampled, y_resampled = sampler.fit_resample(X, y)
            resampled_df = pd.concat([
                pd.DataFrame(X_resampled, columns=X.columns),
                pd.DataFrame(y_resampled, columns=['Class'])
            ], axis=1)

            # Vérifier l'équilibre des classes après le suréchantillonnage
            class_counts_after = resampled_df['Class'].value_counts()
            st.write("Class Distribution After Oversampling :")
            st.write(class_counts_after)

            _progress_bar.progress(1.0)
            return resampled_df
        except (ValueError, RuntimeError) as e:
            st.error(f" Oversampling error: {str(e)}")
            _progress_bar.progress(1.0)
            return df
    else:
        _progress_bar.progress(1.0)
        return df
