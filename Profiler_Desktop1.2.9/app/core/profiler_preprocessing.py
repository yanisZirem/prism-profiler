"""
Software Name: Profiler
Author: Yanis Zirem
Email : yanis.zirem@yahoo.com / yanis.zirem@univ-lille.fr
Creation Date: 15/01/2025
Last Updated: 30/04/2026
Version: 1.2.0

Context:
This module is part of the "Profiler" project, originally developed for a web version (https://prism-profiler.univ-lille.fr) and now adapted for a desktop version (profiler_desktop_GUI).
It is designed for archiving on Zenodo and integration into GitHub releases.

License: l’Agence pour la Protection des Programmes IDDN (InterDeposit Digital Number) : FR2 .0013 .0300044 .0005 .S6 .C7 .20258 .0009 .312301
Citation:
If Profiler or this module (a part of Profiler) is used in a publication, please cite:
Zirem, Y. (2025). Profiler: an open web platform for multi-omics analysis. Journal of Bioinformatics. doi:10.1093/bioinformatics/btaf644

Links:
- GitHub temporary Repository: https://github.com/yanisZirem/Profiler_v1_requests_datatests

"""

import os
import profiler_perf  # noqa: F401 — must be imported before numpy/pandas/numexpr set BLAS threads
import pandas as pd
import numpy as np
import streamlit as st
from scipy.stats import rankdata
from app.utils.lazy import LazyModule
dd = LazyModule("dask.dataframe")   # import différé (Profiler 1.2.9)
import numexpr as ne
import gc
import threading

# ── Desktop: budget CPU centralisé (voir profiler_perf.py) ───────────────────
# Un seul point de vérité pour tout le process : évite que ce module,
# features_importance.py, training.py, pandarallel, dask et TensorFlow ne
# réclament CHACUN tous les cœurs en même temps (sur-souscription).
_N_CPUS = profiler_perf.LOGICAL_CPUS
_N_WORKERS = profiler_perf.PANDARALLEL_WORKERS

# ── numexpr : suit le budget global (pas "tous les threads" en dur) ──────────
ne.set_num_threads(profiler_perf.BLAS_THREADS)

# (Les variables OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS sont déjà fixées une
# seule fois par profiler_perf, importé avant ce module — on ne les
# ré-écrase plus ici pour éviter des valeurs incohérentes entre modules.)

# ── pandarallel : initialisation lazy, thread-safe, budget partagé ───────────
_pandarallel_lock = threading.Lock()
_pandarallel_ready = False

def _ensure_pandarallel():
    """Initialise pandarallel une seule fois, avec le budget CPU partagé
    (jamais 'tous les cœurs' : on laisse la marge que profiler_perf calcule
    pour l'OS / l'UI Streamlit)."""
    global _pandarallel_ready
    if _pandarallel_ready:
        return
    with _pandarallel_lock:
        if not _pandarallel_ready:
            try:
                from pandarallel import pandarallel as _pp
                _pp.initialize(progress_bar=False, nb_workers=_N_WORKERS, verbose=0)
                _pandarallel_ready = True
            except Exception:
                pass  # fallback silencieux si pandarallel indispo


# ── Trois leviers distincts, applicables en séquence ──────────────────────────
# 1) Normalization    : corrige le biais échantillon-à-échantillon (quantité chargée,
#                        signal total, taille de librairie).
# 2) Transformation    : reshape la distribution de chaque feature (log / VST) pour
#                        stabiliser la variance et se rapprocher de la normalité.
# 3) Scaling           : standardisation par feature (z-score / robuste / min-max),
#                        utile en amont de PCA/UMAP/t-SNE et de l'entraînement de
#                        modèles biomarqueurs, PAS des tests stat univariés
#                        (t-test/ANOVA/volcano), qui doivent rester sur les
#                        intensités normalisées/transformées, non centrées-réduites.
_TRANSFORM_TYPES = {'Log1p', 'Log10', 'Log2', 'VST'}


def _apply_normalization(intensity_data, normalization_type):
    if normalization_type == 'RMS':
        rms_vals = np.sqrt(np.sum(np.square(intensity_data), axis=1)).reshape(-1, 1)
        return intensity_data / np.where(rms_vals == 0, np.nan, rms_vals)
    elif normalization_type == 'BasePeak':
        max_vals = np.max(intensity_data, axis=1).reshape(-1, 1)
        return intensity_data / np.where(max_vals == 0, np.nan, max_vals)
    elif normalization_type == 'QNorm':
        return quantile_normalization(intensity_data)
    elif normalization_type == 'Median of Ratios (Deseq2-like)':
        return median_of_ratios_norm(intensity_data)
    elif normalization_type in ('TMM (edgeR)', 'TMM (Deseq2-like)'):   # old label kept as alias
        return tmm_norm(intensity_data)
    elif normalization_type == 'CPM':
        return cpm_norm(intensity_data, log=False)
    elif normalization_type == 'logCPM':
        return cpm_norm(intensity_data, log=True)
    elif normalization_type == 'Median':
        return median_norm(intensity_data)
    elif normalization_type == 'Mean':
        return mean_norm(intensity_data)
    elif normalization_type == 'Total Intensity':
        return total_intensity_norm(intensity_data)
    return intensity_data


def _apply_transformation(intensity_data, transformation_type):
    if transformation_type == 'Log1p':
        return np.log1p(intensity_data)
    elif transformation_type == 'Log10':
        return np.log10(intensity_data + 1)
    elif transformation_type == 'Log2':
        return np.log2(intensity_data + 1)
    elif transformation_type == 'VST':
        return vst_norm(intensity_data)
    return intensity_data


def _apply_scaling(intensity_data, scaling_type):
    from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
    scaler_cls = {
        'StandardScaler (z-score)': StandardScaler,
        'RobustScaler': RobustScaler,
        'MinMaxScaler': MinMaxScaler,
    }.get(scaling_type)
    if scaler_cls is None:
        return intensity_data
    return scaler_cls().fit_transform(intensity_data)


def preprocess_data(all_data, normalization_type=None, transformation_type=None,
                     scaling_type=None, _progress_bar=None, _progress_span=(0.0, 1.0)):
    """
    Applies, in order: Normalization → Transformation → Scaling.

    Backward-compatible: if `normalization_type` is passed one of the old
    log-transform values (Log2/Log10/Log1p/VST) and `transformation_type` is
    not given, it is treated as a transformation — so existing call sites
    that still use a single combined selectbox keep working unchanged.
    """
    st.info("Applying Normalization / Transformation...")

    if all_data.empty:
        st.error("DataFrame is empty.")
        return pd.DataFrame()

    # backward compatibility shim for old single-selectbox callers
    if normalization_type in _TRANSFORM_TYPES and transformation_type is None:
        transformation_type = normalization_type
        normalization_type = None

    if _progress_bar:
        _progress_bar.progress(_progress_span[0] + (0.1) * (_progress_span[1] - _progress_span[0]))

    # ── Preserve ALL non-numeric columns: hard metadata + _meta cols + any categorical ──
    _NON_FEAT_BASE = {'Class', 'File', 'RT', 'Sum', 'ID', 'Original_index'}
    fixed_columns = [
        c for c in all_data.columns
        if c in _NON_FEAT_BASE
        or str(c).endswith('_meta')
        or not pd.api.types.is_numeric_dtype(all_data[c])
    ]
    if not {'Class'}.issubset(all_data.columns):
        st.error("Missing required column: 'Class'.")
        return pd.DataFrame()

    fixed_data = all_data[fixed_columns].reset_index(drop=True)
    intensity_df = all_data.drop(columns=fixed_columns)
    intensity_cols = intensity_df.columns
    intensity_data = intensity_df.fillna(0).astype(np.float32).values

    if _progress_bar:
        _progress_bar.progress(_progress_span[0] + (0.3) * (_progress_span[1] - _progress_span[0]))

    try:
        if normalization_type and normalization_type != 'None':
            intensity_data = _apply_normalization(intensity_data, normalization_type)
        if transformation_type and transformation_type != 'None':
            intensity_data = _apply_transformation(intensity_data, transformation_type)
        if scaling_type and scaling_type != 'None':
            intensity_data = _apply_scaling(intensity_data, scaling_type)
    except Exception as e:
        st.error(f"Normalization/Transformation error: {e}")
        return pd.DataFrame()

    if _progress_bar:
        _progress_bar.progress(_progress_span[0] + (0.9) * (_progress_span[1] - _progress_span[0]))

    # Nettoyage final
    intensity_data = np.nan_to_num(intensity_data, nan=0.0, posinf=0.0, neginf=0.0)
    intensity_df = pd.DataFrame(intensity_data, columns=intensity_cols, dtype=np.float32)

    # Libération mémoire
    del intensity_data
    gc.collect()

    if _progress_bar:
        _progress_bar.progress(_progress_span[0] + (1.0) * (_progress_span[1] - _progress_span[0]))

    return pd.concat([fixed_data, intensity_df], axis=1)

def quantile_normalization(data):
    """
    Quantile normalisation ACROSS SAMPLES (rows = samples, columns = features).

    Every sample (row) is forced onto the same distribution: the reference is
    the mean, over samples, of the sorted feature vectors. Ties get the average
    of the reference over their rank block (preprocessCore behaviour), so a block
    of zeros stays one value instead of being split arbitrarily.

    (The previous version sorted each FEATURE across samples, which gave every
    feature the same set of values and flattened the differences between groups.)
    """
    X = np.asarray(data)
    n, p = X.shape
    if n < 2 or p < 2:
        return X.astype(np.float32, copy=True)
    ref = np.zeros(p, dtype=np.float64)
    for i in range(n):                                  # one row at a time: no n x p copy
        ref += np.sort(X[i].astype(np.float64))
    ref /= n
    grid = np.arange(p, dtype=np.float64)
    out = np.empty((n, p), dtype=np.float32)
    for i in range(n):
        ranks = rankdata(X[i], method='average') - 1.0   # 0-based, fractional for ties
        out[i] = np.interp(ranks, grid, ref)
    return out

def load_and_preprocess_data(*args, **kwargs):
    """Obsolète (n'était plus appelée et référençait une fonction `load_data` inexistante)."""
    raise NotImplementedError("Use the Data Lab loaders then preprocess_data().")
    
def apply_binning_to_mass_range(data, bin_width=0.1, mass_range=(600, 1000)):
    if bin_width <= 0:
        raise ValueError("bin_width must be greater than zero.")

    min_mass, max_mass = mass_range
    if min_mass >= max_mass:
        raise ValueError("Invalid mass range.")

    fixed_cols = ['Class', 'File', 'RT', 'Sum']
    if not all(col in data.columns for col in fixed_cols):
        raise ValueError("Missing one or more fixed columns.")
    # ID and clinical columns are kept (they were dropped before)
    fixed_cols += [c for c in data.columns
                   if c in ('ID', 'Original_index') or str(c).endswith('_meta')]

    bins = np.arange(min_mass, max_mass + bin_width, bin_width)
    bin_centers = ((bins[:-1] + bins[1:]) / 2).round(3)
    binned_array = np.zeros((len(data), len(bin_centers)), dtype=np.float32)

    cols, masses = [], []
    for pos, col in enumerate(data.columns):
        if col in fixed_cols:
            continue
        try:
            masses.append(float(col))
            cols.append(pos)   # by position: safe with duplicated labels
        except ValueError:
            continue  # skip non-numeric columns

    if cols:
        idx = np.digitize(masses, bins) - 1
        keep = np.flatnonzero((idx >= 0) & (idx < len(bin_centers)))
        if keep.size:
            order = keep[np.argsort(idx[keep], kind='stable')]
            used, starts = np.unique(idx[order], return_index=True)
            # A missing m/z (NaN) counts as 0: it must not turn the whole bin into NaN
            values = np.nan_to_num(data.iloc[:, [cols[i] for i in order]].to_numpy(dtype=np.float32))
            binned_array[:, used] = np.add.reduceat(values, starts, axis=1)

    binned_df = pd.DataFrame(binned_array, columns=bin_centers)
    return pd.concat([data[fixed_cols].reset_index(drop=True), binned_df], axis=1)



def median_of_ratios_norm(X):
    """
    DESeq2-style size factors (rows = samples, columns = features).

    Reference = geometric mean of each feature over samples, computed on the
    features detected in EVERY sample (as DESeq2 does). When too few features are
    detected everywhere (sparse spectra) a +1 pseudo-count is used to *estimate*
    the factors only; the data themselves are divided by the factors without any
    +1 shift (the old version returned X + 1).
    """
    X = X.astype(np.float64)
    full = (X > 0).all(axis=0)
    if full.sum() >= 10:
        L = np.log(X[:, full])
    else:
        L = np.log(X + 1.0)
    size_factors = np.exp(np.median(L - L.mean(axis=0), axis=1))
    size_factors[~np.isfinite(size_factors) | (size_factors == 0)] = 1.0
    return (X / size_factors[:, None]).astype(np.float32)



def _tmm_factor(obs, ref, n_obs, n_ref, logratio_trim=0.3, sum_trim=0.05):
    """TMM factor of one sample against the reference (Robinson & Oshlack 2010, edgeR)."""
    m = (obs > 0) & (ref > 0)
    if m.sum() < 3:
        return 1.0
    o, r = obs[m], ref[m]
    lo, lr = np.log2(o / n_obs), np.log2(r / n_ref)
    M = lo - lr                                     # log-ratio
    A = 0.5 * (lo + lr)                             # absolute expression
    v = (n_obs - o) / n_obs / o + (n_ref - r) / n_ref / r   # asymptotic variance
    n = len(M)
    lo_m, hi_m = int(np.floor(n * logratio_trim)) + 1, n + 1 - (int(np.floor(n * logratio_trim)) + 1)
    lo_a, hi_a = int(np.floor(n * sum_trim)) + 1, n + 1 - (int(np.floor(n * sum_trim)) + 1)
    rM, rA = rankdata(M), rankdata(A)
    keep = (rM >= lo_m) & (rM <= hi_m) & (rA >= lo_a) & (rA <= hi_a)
    if not keep.any():
        return 1.0
    w = 1.0 / v[keep]
    f = np.sum(M[keep] * w) / np.sum(w)
    return float(2.0 ** f) if np.isfinite(f) else 1.0


def tmm_norm(X):
    """
    TMM normalisation as in edgeR::calcNormFactors(method="TMM") (weighted trimmed
    mean of M-values, 30 % / 5 % trimming, reference = sample whose upper quartile
    is closest to the mean upper quartile). Intensities are divided by the
    effective library size (library size x TMM factor) and rescaled to the mean
    effective size, so they stay on the original scale.
    """
    X = X.astype(np.float64)
    lib = X.sum(axis=1)
    if X.shape[0] < 2 or (lib <= 0).all():
        return X.astype(np.float32)
    lib_safe = np.where(lib > 0, lib, np.nan)
    uq = np.array([np.percentile(row[row > 0] / l, 75) if (row > 0).any() and np.isfinite(l) else np.nan
                   for row, l in zip(X, lib_safe)])
    ref = int(np.nanargmin(np.abs(uq - np.nanmean(uq))))
    f = np.ones(X.shape[0])
    for i in range(X.shape[0]):
        if i != ref and lib[i] > 0:
            f[i] = _tmm_factor(X[i], X[ref], lib[i], lib[ref])
    f /= np.exp(np.mean(np.log(f)))                  # geometric mean of the factors = 1
    eff = np.where(lib > 0, lib, 1.0) * f
    return (X / eff[:, None] * eff.mean()).astype(np.float32)



def cpm_norm(X, log=True):
    lib_sizes = X.sum(axis=1).astype(np.float32)
    lib_sizes[lib_sizes == 0] = np.nan

    cpm = (X / lib_sizes[:, None]) * 1e6
    if log:
        cpm = np.log2(cpm + 1)

    return cpm


def vst_norm(X):
    X = X.astype(np.float32)
    mean = np.mean(X, axis=0)
    var = np.var(X, axis=0)

    a = np.maximum(var - mean, 1e-6)
    return np.log2(X + np.sqrt(X * a) + a)

def median_norm(X):
    # Median of the detected signals only: with sparse spectra the median over all
    # values is 0, and those samples were silently left un-normalised.
    med = np.ma.median(np.ma.masked_less_equal(X, 0), axis=1).filled(1.0)
    return X / med[:, None]


def mean_norm(X):
    mean = np.mean(X, axis=1)
    mean[mean == 0] = 1.0
    return X / mean[:, None]


def total_intensity_norm(X):
    total = np.sum(X, axis=1)
    total[total == 0] = 1.0
    return X / total[:, None]



########Paralellization dask ########
# ne et _N_CPUS déjà importés en haut du fichier

def preprocess_data_dask(ddf, normalization_type=None, _progress_bar=None):
    if _progress_bar:
        _progress_bar.progress(0.6)

    # Convertir les colonnes d’intensité
    columns_to_exclude = ['Class', 'File', 'RT', 'Sum']
    intensity_columns = [col for col in ddf.columns if col not in columns_to_exclude]

    if normalization_type:
        if normalization_type == 'Log Normalization':
            ddf[intensity_columns] = ddf[intensity_columns].map_partitions(lambda df: np.log1p(df))
        elif normalization_type == 'Log10':
            ddf[intensity_columns] = ddf[intensity_columns].map_partitions(lambda df: np.log10(df + 1))
        elif normalization_type == 'Log2':
            ddf[intensity_columns] = ddf[intensity_columns].map_partitions(lambda df: np.log2(df + 1))
        elif normalization_type == 'TIC':
            ddf[intensity_columns] = ddf[intensity_columns].div(ddf['Sum'], axis=0)
        elif normalization_type == 'RMS':
            def rms_norm(df):
                rms = np.sqrt((df[intensity_columns] ** 2).sum(axis=1))
                return df[intensity_columns].div(rms, axis=0)
            ddf[intensity_columns] = ddf.map_partitions(rms_norm)
        elif normalization_type == 'BasePeak':
            def basepeak(df):
                max_peak = df[intensity_columns].max(axis=1)
                return df[intensity_columns].div(max_peak, axis=0)
            ddf[intensity_columns] = ddf.map_partitions(basepeak)
        elif normalization_type == 'QNorm':
            # Pas de support direct de QNorm avec Dask, fallback Pandas
            ddf = ddf.compute()
            ddf[intensity_columns] = quantile_normalization(ddf[intensity_columns])
            ddf = dd.from_pandas(ddf, npartitions=max(2, profiler_perf.OUTER_JOBS))

    # Remplacer inf/NaN
    ddf = ddf.replace([np.inf, -np.inf], np.nan).fillna(0)

    if _progress_bar:
        _progress_bar.progress(0.8)

    return ddf


def apply_binning_to_mass_range_dask(ddf, bin_width=0.1, mass_range=(600, 1000)):
    min_mass, max_mass = mass_range
    bins = np.arange(min_mass, max_mass, bin_width)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_labels = [round(center, 3) for center in bin_centers]

    columns_to_exclude = ['Class', 'File', 'RT', 'Sum']
    numeric_cols = [col for col in ddf.columns if col not in columns_to_exclude]

    def bin_partition(df):
        binned = pd.DataFrame(0, index=df.index, columns=bin_labels)
        for col in numeric_cols:
            mass = float(col)
            bin_idx = np.digitize(mass, bins) - 1
            if 0 <= bin_idx < len(bin_centers):
                binned[bin_labels[bin_idx]] += df[col]
        return pd.concat([df[columns_to_exclude], binned], axis=1)

    return ddf.map_partitions(bin_partition)
