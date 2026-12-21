"""
Software Name: Profiler
Module Name: Features importance
Author: Yanis Zirem
Email : yanis.zirem@yahoo.com / yanis.zirem@univ-lille.fr
Creation Date: 15/01/2025
Last Updated: 14/12/2026
Version: 1.2.0

Context:
This module is part of the "Profiler" project, originally developed for a web version (https://prism-profiler.univ-lille.fr) and now adapted for a desktop version (profiler_desktop_GUI).
It is designed for archiving on Zenodo and integration into GitHub releases.

License: l’Agence pour la Protection des Programmes IDDN (InterDeposit Digital Number) : FR2 .0013 .0300044 .0005 .S6 .C7 .20258 .0009 .312301
Citation:
If Profiler or this module (a part of Profiler) is used in a publication, please cite:
Zirem, Y. (2025). Profiler: an open web platform for multi-omics analysis. Journal of Bioinformatics. [DOI or Zenodo/GitHub link available in the article].

Links:
- GitHub temporary Repository: https://github.com/yanisZirem/Profiler_v1_requests_datatests

"""


import os
import time
import joblib
import pandas as pd
import numpy as np
import streamlit as st
from pyopenms import MSExperiment, MzMLFile
from scipy.signal import find_peaks, detrend
import subprocess
import plotly.graph_objects as go
import plotly.express as px
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import zipfile
import subprocess


def load_all_rt(model_files, feature_file, label_encoder_file):

    # --- Charger les modèles ---
    if model_files:
        try:
            models = []
            for file in model_files:
                model_data = joblib.load(file)
                # compatibilité avec anciens/nouveaux formats
                if isinstance(model_data, dict) and 'model' in model_data:
                    model = model_data['model']  # extrait le vrai pipeline
                else:
                    model = model_data  # ancien format
                models.append(model)

            st.session_state['rt_models'] = models
            st.success(f"✅ {len(models)} model(s) loaded successfully.")
        except Exception as e:
            st.error(f"❌ Error loading models: {e}")

    # --- Charger les features ---
    if feature_file:
        try:
            numeric_features = joblib.load(feature_file)
            st.session_state['numeric_features'] = numeric_features
            st.success("✅ Numeric features loaded successfully.")
        except Exception as e:
            st.error(f"❌ Error loading numeric features: {e}")

    # --- Charger le label encoder ---
    if label_encoder_file:
        try:
            label_encoder = joblib.load(label_encoder_file)
            st.session_state['label_encoder'] = label_encoder
            st.success("✅ Label encoder loaded successfully.")
        except Exception as e:
            st.error(f"❌ Error loading label encoder: {e}")




def convert_raw_to_mzml_rt(raw_dir, output_dir):
    raw_files = [f for f in os.listdir(raw_dir) if f.lower().endswith('.raw') and f not in _processed_set()]
    if not raw_files:
        return False

    for raw_file in raw_files:
        raw_file_path = os.path.join(raw_dir, raw_file)
        command = [
            "msconvert", raw_file_path,
            "--filter", "lockmassRefiner mz=524 tol=1.0",
            "-o", output_dir, "--mzML"
        ]
        try:
            subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            _processed_set().add(raw_file)
            st.write(f"Converted {raw_file} to mzML.")
        except subprocess.CalledProcessError as e:
            st.error(f"Conversion failed: {e}")
    return True



# ─────────────────────────────────────────────────────────────────────────────
# Projection d'un spectre brut (ou d'un tableau) sur les features d'ENTRAÎNEMENT
# ─────────────────────────────────────────────────────────────────────────────
_META_COLS = ['Class', 'File', 'RT', 'Sum']

RT_DEFAULT_OPTIONS = {
    'scan_mode': 'peak',          # 'peak' = pic chromatographique complet (comme à l'entraînement)
                                  # 'apex' = scans autour du maximum du TIC seulement
    'apex_scans': 5,              # mode 'apex' : ± N scans autour du maximum
    'min_total_intensity': 1e4,   # intensité totale minimale (dans la plage m/z du modèle)
    'min_coverage_pct': 20.0,     # couverture m/z minimale ; en dessous → « Outlier »
    'min_apex_pct': 1.0,          # mêmes réglages que « Load Spectra » à l'entraînement
    'prominence_pct': 5.0,
    'tol_ppm': 10.0,              # tolérance m/z si les features ne forment pas une grille régulière
    'tol_da': 0.0,
    'live': False,                # prédire PENDANT l'acquisition (fichier .raw encore en écriture)
    'live_interval': 20,          # secondes entre deux instantanés
    'live_tail_scans': 10,        # fenêtre « en cours » = derniers scans
    'quiet': False,
}


def _to_float(x):
    try:
        return float(str(x).strip().replace(',', '.'))
    except (TypeError, ValueError):
        return np.nan


class FeatureGrid:
    """
    Associe n'importe quelle valeur m/z aux features du modèle.

    • Features = centres de bins réguliers (ex. 600.05, 600.15 … = bins de 0.1 Da,
      le cas du binning de Profiler) → le pic 605.5523 tombe dans le bin 605.55,
      exactement comme le binning d'entraînement (somme des intensités du bin).
    • Features = liste de pics irrégulière → pic le plus proche dans la tolérance (ppm / Da).
    • Features non numériques (protéines, gènes…) → `numeric = False`.
    """

    def __init__(self, feature_names, tol_ppm=10.0, tol_da=0.0):
        self.names = [str(f) for f in feature_names]
        self.n = len(self.names)
        self.tol_ppm, self.tol_da = float(tol_ppm), float(tol_da)
        vals = np.array([_to_float(f) for f in self.names], dtype=float)
        self.numeric = self.n > 0 and np.isfinite(vals).mean() >= 0.9
        self.regular = False
        self.step = None
        if not self.numeric:
            return
        vals = np.where(np.isfinite(vals), vals, np.nan)
        order = np.argsort(np.where(np.isnan(vals), np.inf, vals), kind='stable')
        good = order[np.isfinite(vals[order])]
        self.order = good                      # indices (ordre d'origine) triés par m/z
        self.sorted = vals[good]
        self.lo_mz, self.hi_mz = float(self.sorted[0]), float(self.sorted[-1])
        d = np.diff(self.sorted)
        d = d[d > 1e-9]
        if len(d) >= 2:
            step = float(np.median(d))
            r = d / step
            if step > 0 and np.mean(np.abs(r - np.round(r)) < 0.1) >= 0.98:
                self.regular, self.step = True, step
                self.edge0 = self.sorted[0] - step / 2.0
                self.nb = int(round((self.sorted[-1] - self.sorted[0]) / step)) + 1
                self.bin2feat = np.full(self.nb, -1, dtype=np.int64)
                k = np.rint((self.sorted - self.sorted[0]) / step).astype(int)
                self.bin2feat[k] = good

    def span(self):
        if not self.numeric:
            return None
        if self.regular:
            return self.edge0, self.edge0 + self.nb * self.step
        return self.lo_mz, self.hi_mz

    def assign(self, mz):
        """Indice de feature (ordre d'origine) pour chaque m/z, -1 si hors plage / sans feature."""
        mz = np.asarray(mz, dtype=float)
        out = np.full(mz.shape, -1, dtype=np.int64)
        if not self.numeric or mz.size == 0:
            return out
        if self.regular:
            k = np.floor((mz - self.edge0) / self.step + 1e-9)
            ok = np.isfinite(k) & (k >= 0) & (k < self.nb)
            out[ok] = self.bin2feat[k[ok].astype(np.int64)]
            return out
        pos = np.searchsorted(self.sorted, mz)
        left = np.clip(pos - 1, 0, len(self.sorted) - 1)
        right = np.clip(pos, 0, len(self.sorted) - 1)
        use_right = np.abs(self.sorted[right] - mz) < np.abs(self.sorted[left] - mz)
        near = np.where(use_right, right, left)
        tol = np.maximum(mz * self.tol_ppm * 1e-6, self.tol_da)
        ok = np.isfinite(mz) & (np.abs(self.sorted[near] - mz) <= tol)
        out[ok] = self.order[near[ok]]
        return out

    def project(self, mz, intensity):
        """Somme les intensités par feature. Renvoie (vecteur, intensité totale dans la plage m/z)."""
        mz = np.asarray(mz, dtype=float)
        inten = np.nan_to_num(np.asarray(intensity, dtype=float))
        idx = self.assign(mz)
        ok = idx >= 0
        vec = np.bincount(idx[ok], weights=inten[ok], minlength=self.n)
        lo, hi = self.span()
        in_range = float(inten[(mz >= lo) & (mz < hi)].sum()) if self.regular else float(inten[ok].sum())
        return vec.astype(float), in_range


def align_to_features(df, feature_names, tol_ppm=10.0, tol_da=0.0):
    """
    Aligne un tableau (colonnes = m/z ou noms) sur les features du modèle.

      1. mêmes noms           → simple réordonnancement ;
      2. features numériques  → chaque colonne m/z est rapprochée du bin / pic le plus proche
                                (605.55 ≡ '605.55000' ≡ 605.5523 ; plusieurs colonnes dans un bin
                                sont sommées, comme au binning) ;
      3. sinon                → correspondance exacte par nom, manquants = 0.

    Renvoie (X aligné, info) ; `info` sert à prévenir l'utilisateur au lieu de remplir de 0 en silence.
    """
    names = [str(f) for f in feature_names]
    cols = [str(c) for c in df.columns]
    info = {'mode': 'exact', 'n_features': len(names), 'n_matched': 0, 'n_columns': len(cols), 'n_columns_used': 0}

    if set(names).issubset(cols):
        X = df.copy()
        X.columns = cols
        X = X.loc[:, ~X.columns.duplicated()][names]
        info.update(n_matched=len(names), n_columns_used=len(names))
        return X.apply(pd.to_numeric, errors='coerce'), info

    grid = FeatureGrid(names, tol_ppm=tol_ppm, tol_da=tol_da)
    if not grid.numeric:
        info['mode'] = 'names'
        X = pd.DataFrame(0.0, index=df.index, columns=names)
        common = [c for c in names if c in set(cols)]
        if common:
            tmp = df.copy(); tmp.columns = cols
            X[common] = tmp[common].apply(pd.to_numeric, errors='coerce').to_numpy()
        info.update(n_matched=len(common), n_columns_used=len(common))
        return X, info

    from scipy import sparse
    col_vals = np.array([_to_float(c) for c in cols], dtype=float)
    numeric_cols = np.where(np.isfinite(col_vals))[0]
    fidx = grid.assign(col_vals[numeric_cols])
    keep = fidx >= 0
    src, dst = numeric_cols[keep], fidx[keep]
    A = df.iloc[:, src].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    A = np.nan_to_num(A)
    M = sparse.csr_matrix((np.ones(len(src)), (np.arange(len(src)), dst)), shape=(len(src), grid.n))
    X = pd.DataFrame(np.asarray(A @ M.toarray() if M.shape[0] * M.shape[1] < 5e7 else (M.T @ A.T).T),
                     index=df.index, columns=names)
    info.update(mode='grid' if grid.regular else 'nearest', n_columns_used=int(len(src)),
                n_matched=int(len(np.unique(dst))), n_numeric_columns=int(len(numeric_cols)))
    return X, info


def _auto_min_distance_rt(sig):
    """Distance minimale entre apex, estimée depuis l'espacement des vallées (comme à l'entraînement)."""
    if len(sig) < 6:
        return 2
    valleys, _ = find_peaks(-sig)
    if len(valleys) >= 2:
        dist = max(2, int(np.median(np.diff(valleys)) // 2))
    else:
        dist = max(2, len(sig) // 10)
    return min(dist, max(2, len(sig) // 4))


def find_peak_windows(times, intensities, min_apex_pct=1.0, prominence_pct=5.0, min_width=2):
    """
    Pics chromatographiques → [(début, apex, fin)] en indices.

    Même critères que « Load Spectra » (apex ≥ x % du max, proéminence ≥ y % du max, TIC détrendé),
    MAIS les pics voisins sont séparés au fond de la VALLÉE qui les sépare. L'ancienne version faisait
    descendre chaque pic jusqu'à 5 % de son apex puis fusionnait les intervalles qui se chevauchaient :
    dès que la vallée restait au-dessus de 5 %, tous les pics devenaient une seule fenêtre.
    """
    y = np.asarray(intensities, dtype=float)
    if len(y) < 3:
        return []
    sig = np.clip(detrend(y), 0, None)
    # Lissage léger : sans lui, le bruit scan-à-scan découpe un même pic en 3-4 fenêtres
    # (le chargement d'entraînement donne 1 fenêtre par pic).
    _w = int(min(9, max(3, (len(sig) // 40) | 1)))
    if len(sig) > _w:
        sig = np.convolve(np.pad(sig, _w // 2, mode='edge'), np.ones(_w) / _w, mode='valid')
    gmax = float(sig.max())
    if gmax <= 0:
        return []
    apexes, _ = find_peaks(sig, height=gmax * min_apex_pct / 100.0,
                           distance=min(_auto_min_distance_rt(sig), max(2, _w)),
                           prominence=gmax * prominence_pct / 100.0)
    if len(apexes) == 0:
        return []
    apexes = np.sort(apexes)
    valley = [int(a + np.argmin(sig[a:b + 1])) for a, b in zip(apexes[:-1], apexes[1:])]
    out = []
    for k, a in enumerate(apexes):
        floor = sig[a] * 0.05
        left = a
        lim_l = valley[k - 1] + 1 if k > 0 else 0
        while left > lim_l and sig[left - 1] >= floor:
            left -= 1
        right = a
        lim_r = valley[k] if k < len(apexes) - 1 else len(sig) - 1
        while right < lim_r and sig[right + 1] >= floor:
            right += 1
        if right - left + 1 >= min_width:
            out.append((int(left), int(a), int(right)))
    return out


def _scan_windows(spec_rts, tic, chrom, opts):
    """Fenêtres de scans (début, apex, fin)."""
    n = len(spec_rts)
    windows = []
    if opts['scan_mode'] == 'peak':
        kw = dict(min_apex_pct=float(opts['min_apex_pct']), prominence_pct=float(opts['prominence_pct']))
        if chrom is not None:                           # chromatogramme TIC stocké dans le fichier
            times, ints = chrom
            for lt, at, rt_i in find_peak_windows(times, ints, **kw):
                idxs = np.where((spec_rts >= times[lt]) & (spec_rts <= times[rt_i]))[0]
                if len(idxs):
                    a = int(idxs[int(np.argmin(np.abs(spec_rts[idxs] - times[at])))])
                    windows.append((int(idxs[0]), a, int(idxs[-1])))
        if not windows:                                 # TIC reconstruit depuis les scans MS1
            windows = find_peak_windows(spec_rts, tic, **kw)
    if not windows or opts['scan_mode'] == 'apex':      # mode 'apex' ou aucun pic détecté
        a = int(np.argmax(tic))
        h = max(0, int(opts['apex_scans']))
        windows = [(max(0, a - h), a, min(n - 1, a + h))]
    return windows


def load_data_single_file_rt(file_path, class_name="Unknown", feature_names=None, options=None):
    """
    mzML brut → une ligne par pic chromatographique, DÉJÀ projetée sur les features du modèle :
      scans du pic sommés (comme « Load Spectra ») → binning sur la grille d'entraînement
      (plage m/z incluse) → filtre d'intensité totale minimale.
    Colonnes renvoyées : features du modèle + Class, File, RT, Sum.
    `df.attrs` contient des diagnostics (couverture de la plage m/z, nb de scans…).
    """
    opts = dict(RT_DEFAULT_OPTIONS)
    opts.update(options or {})
    if feature_names is None:
        feature_names = st.session_state.get('numeric_features')
    if not feature_names:
        st.warning("Load the feature file first.")
        return pd.DataFrame()
    grid = FeatureGrid(feature_names, tol_ppm=opts['tol_ppm'], tol_da=opts['tol_da'])
    if not grid.numeric:
        st.warning("The model features are not m/z values: raw spectra cannot be projected on them.")
        return pd.DataFrame()

    try:
        exp = MSExperiment()
        MzMLFile().load(file_path, exp)
    except RuntimeError as e:
        st.error(f"Error loading mzML file: {e}")
        return pd.DataFrame()

    spectra = [sp for sp in exp.getSpectra() if sp.getMSLevel() in (0, 1)] or list(exp.getSpectra())
    if not spectra:
        st.warning(f"No spectra found in {file_path}")
        return pd.DataFrame()
    spectra.sort(key=lambda sp: sp.getRT())
    spec_rts = np.array([sp.getRT() for sp in spectra], dtype=float)
    peaks = [sp.get_peaks() for sp in spectra]
    tic = np.array([float(np.sum(i)) if len(i) else 0.0 for _, i in peaks], dtype=float)

    chrom = None
    for c in exp.getChromatograms():                    # on ne prend que le TIC (pas une pression, un SIM…)
        if 'tic' in str(c.getNativeID()).lower() or 'total ion' in str(c.getNativeID()).lower():
            t, i = c.get_peaks()
            if len(t) > 2:
                chrom = (np.asarray(t, dtype=float), np.asarray(i, dtype=float))
                break

    windows = _scan_windows(spec_rts, tic, chrom, opts)
    n_sc = len(spectra)
    if opts.get('live'):
        K = max(3, int(opts['live_tail_scans']))
        tail_mean = float(np.mean(tic[max(0, n_sc - K):])) if n_sc else 0.0
        # fenêtre « en cours » seulement si aucun pic ne couvre la fin ET si le signal n'est pas un creux
        if (not any(e >= n_sc - K for _, _, e in windows)) and tail_mean >= 0.10 * float(np.max(tic)):
            windows.append((max(0, n_sc - K), n_sc - 1, n_sc - 1))
    rows, meta, kept_scans, coverage, rejected, kept_win = [], [], [], [], 0, []
    for start, apex, end in windows:
        mz = [peaks[k][0] for k in range(start, end + 1) if len(peaks[k][0])]
        if not mz:
            continue
        inten = [peaks[k][1] for k in range(start, end + 1) if len(peaks[k][0])]
        mz, inten = np.concatenate(mz), np.concatenate(inten)
        vec, in_range = grid.project(mz, inten)
        total_all = float(np.nan_to_num(inten).sum())
        if vec.sum() < float(opts['min_total_intensity']):
            rejected += 1
            continue
        rows.append(vec)
        meta.append({'Class': class_name, 'File': os.path.basename(file_path),
                     'RT': float(spec_rts[apex]), 'Sum': float(vec.sum())})
        kept_scans.append(end - start + 1)
        kept_win.append({'Start RT': float(spec_rts[start]), 'End RT': float(spec_rts[end]),
                         'Coverage (%)': round(100.0 * in_range / total_all, 1) if total_all > 0 else 0.0,
                         'Apex RT': float(spec_rts[apex]), 'Scans': end - start + 1,
                         'In progress': bool(opts.get('live') and end >= n_sc - 2)})
        coverage.append(100.0 * in_range / total_all if total_all > 0 else 0.0)

    if not rows:
        msg = (f"No spectrum above the minimum total intensity "
               f"({opts['min_total_intensity']:.0e}) in the model m/z range in {os.path.basename(file_path)}")
        if not opts.get('quiet'):
            st.warning(msg)
        out = pd.DataFrame()
        out.attrs.update(reason='low_intensity' if rejected else 'no_signal', rt=spec_rts, tic=tic)
        return out

    out = pd.concat([pd.DataFrame(np.vstack(rows), columns=grid.names), pd.DataFrame(meta)], axis=1)
    out.attrs.update(scans=int(sum(kept_scans)), peaks=len(rows), n_windows=len(windows),
                     coverage=float(np.mean(coverage)),
                     row_coverage=[float(c) for c in coverage],
                     rejected=rejected, rt=spec_rts, tic=tic, windows=kept_win)
    return out

def preprocess_data_rt(all_data, normalization_type=None):
    """Normalisation APRÈS binning sur la plage du modèle (même ordre qu'à l'entraînement)."""
    if all_data.empty:
        st.warning("Data is empty after loading.")
        return pd.DataFrame()

    intensity_columns = all_data.columns.drop(['Class', 'File', 'RT', 'Sum'], errors='ignore')
    block = all_data[intensity_columns].astype(float)

    if normalization_type == 'TIC':
        denom = block.sum(axis=1)
    elif normalization_type == 'RMS':
        denom = np.sqrt((block ** 2).sum(axis=1))
    elif normalization_type == 'BasePeak':
        denom = block.max(axis=1)
    else:
        return all_data
    denom = denom.where(denom > 0, np.nan)          # spectre vide → NaN → 0 après imputation
    all_data[intensity_columns] = block.div(denom, axis=0).fillna(0.0)
    return all_data

def apply_binning_to_mass_range_rt(data, bin_width=0.1, mass_range=(600, 1000)):
    """
    Auteur : Yanis Zirem . yanis.zirem@univ-lille.fr ot yanis.zirem2016@gmail.com
    Regroupe les colonnes numériques basées sur une plage de masse et une largeur de bin définie.
    - Le nom de chaque nouvelle colonne est le centre du bin.
    - La valeur correspondante est la somme des valeurs des colonnes appartenant au bin.

    :param data: DataFrame contenant les données.
    :param bin_width: Largeur de chaque bin (par exemple 0.1 Da).
    :param mass_range: Tuple définissant la plage de masse (min, max).
    :return: DataFrame avec les colonnes regroupées par bins.
    """
    if bin_width <= 0:
        raise ValueError("bin_width must be greater than zero.")
    
    min_mass, max_mass = mass_range
    if min_mass >= max_mass:
        raise ValueError("Invalid mass range. Ensure min_mass < max_mass.")
    
    # Colonnes fixes à ne pas modifier
    fixed_cols = ["Class", "File", "RT", "Sum"]
    fixed_data = data[fixed_cols]  # Les colonnes à conserver telles quelles

    # Colonnes numériques restantes
    numerical_cols = data.drop(columns=fixed_cols).columns

    # Créer les bins
    bins = np.arange(min_mass, max_mass, bin_width)
    bin_centers = (bins[:-1] + bins[1:]) / 2  # Centres des bins
    bin_labels = [round(center, 3) for center in bin_centers]

    # Assigner chaque colonne numérique à un bin
    binned_data = pd.DataFrame(0, index=data.index, columns=bin_labels)  # Colonnes binned initialisées à 0
    for col in numerical_cols:
        mass = float(col)  # Convertir le nom de la colonne en float
        bin_index = np.digitize(mass, bins) - 1  # Trouver le bin correspondant (0-based index)
        if 0 <= bin_index < len(bin_centers):  # Vérifier si la masse est dans la plage
            binned_data[bin_labels[bin_index]] += data[col]  # Ajouter les valeurs à la bonne colonne bin

    # Combiner les colonnes fixes et les colonnes binées
    result = pd.concat([fixed_data, binned_data], axis=1)

    return result

def apply_svd_rt(data, n_components):
    data.columns = data.columns.astype(str)
    numeric_data = data.select_dtypes(include=[np.number])

    if numeric_data.shape[1] < 2:
        st.warning("Not enough numeric features for SVD. Please check your data.")
        return data

    imputer = SimpleImputer(strategy='mean')
    numeric_data_imputed = imputer.fit_transform(numeric_data)

    svd = TruncatedSVD(n_components=n_components)
    svd_data = svd.fit_transform(numeric_data_imputed)

    st.session_state['svd_model'] = svd
    return svd_data


def decision_rt(processed_data, use_svd=False):
    if st.session_state['numeric_features'] and st.session_state.get('rt_models'):
        if use_svd and st.session_state['svd_model'] is not None:
            processed_data = st.session_state['svd_model'].transform(processed_data)
        else:
            processed_data = processed_data.reindex(columns=st.session_state['numeric_features'], fill_value=0)

        models = st.session_state['rt_models']
        predictions = np.array([model.predict(processed_data) for model in models])
        _u = [np.unique(predictions[:, j], return_counts=True) for j in range(predictions.shape[1])]
        majority_predictions = np.array([v[int(np.argmax(c))] for v, c in _u])
        counts = np.array([int(c.max()) for _, c in _u])
        majority_predictions = np.asarray(majority_predictions).reshape(-1)
        percentages = (np.asarray(counts).reshape(-1) / len(models)) * 100

        if st.session_state['label_encoder'] is not None:
            categories = st.session_state['label_encoder'].inverse_transform(majority_predictions)
        else:
            categories = [str(label) for label in majority_predictions]

        result_df = pd.DataFrame({
            'Category': categories,
            'Confidence (%)': percentages
        })

        # Probabilité moyenne de la classe votée (modèles qui exposent predict_proba)
        try:
            probs = []
            for model in models:
                if hasattr(model, 'predict_proba'):
                    cls = list(getattr(model, 'classes_', range(np.asarray(model.predict_proba(processed_data[:1])).shape[1])))
                    pr = np.asarray(model.predict_proba(processed_data))
                    probs.append(np.array([pr[i, cls.index(c)] if c in cls else np.nan
                                           for i, c in enumerate(majority_predictions)]))
            if probs:
                result_df['Probability (%)'] = np.nanmean(np.vstack(probs), axis=0) * 100
        except Exception:
            pass

        return result_df
    else:
        st.warning("Numeric features or models are missing.")
        return pd.DataFrame({"Category": ["None"], "Confidence (%)": ["None"]})

def visualize_predictions_circles_rt(result_df):
    # Calculate the majority prediction (mode)
    majority_label = result_df['Category'].mode()[0]  # Get the most frequent label
    majority_confidence = result_df[result_df['Category'] == majority_label]['Confidence (%)'].mean()

    # Find if there is a tie in the predictions
    prediction_counts = result_df['Category'].value_counts()
    is_tie = len(prediction_counts) > 1 and prediction_counts.iloc[0] == prediction_counts.iloc[1]

    fig, ax = plt.subplots(figsize=(8, 4))

    # Display only the majority label in a circle
    if not is_tie:
        color = st.session_state['label_colors'].get(majority_label, 'gray')
        display_label = majority_label  # Only show the label for the majority prediction

        # Create the circle for the majority prediction
        circle = plt.Circle((0, 0), majority_confidence * 0.1, color=color, alpha=0.5)
        ax.add_artist(circle)

        # Display the majority label
        ax.text(0, 0, display_label, ha='center', va='center', fontsize=12, color='black')
    else:
        # If there is a tie, display "Outlier" in black
        color = 'black'
        display_label = "Outlier"

        # Create the circle for the outlier
        circle = plt.Circle((0, 0), majority_confidence * 0.1, color=color, alpha=0.5)
        ax.add_artist(circle)

        # Display the outlier label
        ax.text(0, 0, display_label, ha='center', va='center', fontsize=12, color='black')

    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.2, 0.2)
    ax.axis('off')

    plt.title('Prediction Results', fontsize=16)
    st.pyplot(fig)





def convert_raw_to_mzml_rt_multi_format_with_zip(
    raw_dir,
    output_dir,
    file_type="thermo",
    mass_range=None,
    peak_picking=False,
    lock_mass=None,
    output_format='mzML'
):
    file_extensions = {
        "thermo": ".raw",
        "waters": ".raw",
        "bruker": ".d"
    }

    if file_type not in file_extensions:
        st.error(f"Unsupported file type: {file_type}")
        return False

    file_ext = file_extensions[file_type]
    raw_files = []

    # Décompresser les fichiers .zip dans le répertoire
    for f in os.listdir(raw_dir):
        full_path = os.path.join(raw_dir, f)

        # Si c'est un fichier zip, on le décompresse
        if f.lower().endswith('.zip'):
            try:
                with zipfile.ZipFile(full_path, 'r') as zip_ref:
                    zip_ref.extractall(raw_dir)  # Décompresser les fichiers dans le même dossier
                    # st.write(f"📦 {f} décompressé avec succès.")
                os.remove(full_path)  # Supprimer le fichier ZIP après extraction
            except zipfile.BadZipFile:
                st.error(f"❌ Erreur lors de la décompression de {f}.")
                continue

    # Maintenant, on cherche les fichiers .raw et .d extraits
    for f in os.listdir(raw_dir):
        full_path = os.path.join(raw_dir, f)
        if f in _processed_set():
            continue
        if file_type in ["thermo", "waters"]:
            if f.lower().endswith(".raw"):
                raw_files.append(f)
        elif file_type == "bruker":
            if f.lower().endswith(".d"):
                raw_files.append(f)

    if not raw_files:
        # st.error(f"No file {file_ext} found in the folder.")
        return False

    st.write(f"Converting {len(raw_files)} files to {output_format}...")
    from profiler_progress import Progress
    progress_bar = Progress("Converting RAW files")

    def convert_file(raw_file):
        raw_file_path = os.path.join(raw_dir, raw_file)
        output_file_name = os.path.splitext(raw_file)[0] + ".mzML"
        output_file_path = os.path.join(output_dir, output_file_name)


        # Vérifier si le fichier existe
        if not os.path.exists(raw_file_path):
            st.error(f"❌ File not found: {raw_file_path}")
            return

        docker_command = [
            "sudo", "docker", "run",
            "-v", f"{os.path.abspath(raw_dir)}:/data",
            "-v", f"{os.path.abspath(output_dir)}:/out",
            "chambm/pwiz-skyline-i-agree-to-the-vendor-licenses",
            "wine", "msconvert",
            f"/data/{raw_file}",
            f"--{output_format}",
            "--outfile", output_file_name,
            "-o", "/out"
        ]

        if file_type == "waters" and lock_mass:
            docker_command += ["--filter", f"lockmassRefiner mz={lock_mass} tol=1.0"]

        if mass_range:
            docker_command += ["--filter", f"mzWindow {mass_range}"]

        if peak_picking:
            docker_command += ["--filter", "peakPicking true 1-"]

        try:
            result = subprocess.run(docker_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


            if result.returncode != 0:
                st.error(f"❌ Error with {raw_file}:\n{result.stderr}")
            else:
                # st.success(f"✅ {raw_file} converted.")
                _processed_set().add(raw_file)
        except Exception as e:
            st.error(f"❌ Exception with {raw_file}: {e}")

    # Exécution séquentielle (pas de parallèle)
    for i, raw_file in enumerate(raw_files):
        progress_bar.progress(i / len(raw_files), text=f"{raw_file} ({i + 1}/{len(raw_files)})")
        convert_file(raw_file)
        progress_bar.progress((i + 1) / len(raw_files), text=f"{raw_file} done ({i + 1}/{len(raw_files)})")
    progress_bar.close()

    return True

# ─────────────────────────────────────────────────────────────────────────────
# Live monitoring: only this block is refreshed, not the whole application
# ─────────────────────────────────────────────────────────────────────────────
_STABLE_SECONDS = 5   # a raw file must stop growing this long before conversion
_PALETTE = px.colors.qualitative.Bold


def _processed_set():
    """Return st.session_state['processed_files'] as a set (migrates dict/list/None)."""
    current = st.session_state.get('processed_files')
    if not isinstance(current, set):
        current = set(current) if isinstance(current, (list, tuple, dict)) else set()
        st.session_state['processed_files'] = current
    return current


def _size_of(path):
    if os.path.isdir(path):   # Waters .raw is a folder
        return sum(os.path.getsize(os.path.join(root, f))
                   for root, _, files in os.walk(path) for f in files)
    return os.path.getsize(path)


def _convert_ready_files(watch_dir, output_dir, normalization=None, opts=None):
    """Convert new raw files once they are fully written. Returns the number still pending."""
    done = _processed_set()
    failed = st.session_state.setdefault('rt_failed', {})
    sizes = st.session_state.setdefault('rt_sizes', {})
    pending = 0
    opts = {**RT_DEFAULT_OPTIONS, **(opts or {})}
    live_on = bool(opts['live'])
    # en mode live une pause d'acquisition ne doit pas être prise pour une fin de fichier
    stable_s = max(_STABLE_SECONDS, 2 * float(opts['live_interval'])) if live_on else _STABLE_SECONDS
    for name in sorted(os.listdir(watch_dir)):
        if not name.lower().endswith('.raw') or name in done or name in failed:
            continue
        path = os.path.join(watch_dir, name)
        size = _size_of(path)
        previous = sizes.get(path)
        if previous is None or previous[0] != size:
            sizes[path] = (size, time.time())
            pending += 1
            if live_on and os.path.isfile(path):
                with st.spinner(f"Live prediction on {name}..."):
                    _live_step(path, output_dir, normalization, opts)
            continue
        if size == 0 or time.time() - previous[1] < stable_s:
            pending += 1
            continue
        command = ["msconvert", path, "--filter", "lockmassRefiner mz=524 tol=1.0",
                   "-o", output_dir, "--mzML"]
        try:
            with st.spinner(f"Converting {name}..."):
                subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            done.add(name)
        except (subprocess.CalledProcessError, OSError) as e:
            failed[name] = str(e)   # not retried every 2 s
    return pending


# ─────────────────────────────────────────────────────────────────────────────
# Prédiction PENDANT l'acquisition (fichier .raw encore en cours d'écriture)
# ─────────────────────────────────────────────────────────────────────────────
_OKABE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]


def _snapshot_to_mzml(raw_path, live_dir, timeout=180):
    """
    Convertit l'état ACTUEL du .raw en mzML (dans `live_dir`, écrasé à chaque fois).
    1) msconvert directement sur le fichier ; 2) à défaut, sur une copie (si le fichier est verrouillé).
    Renvoie (chemin_mzML, None) ou (None, message d'erreur).
    """
    os.makedirs(live_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(raw_path))[0]
    out = os.path.join(live_dir, stem + ".mzML")
    if os.path.exists(out):
        try:
            os.remove(out)
        except OSError:
            pass

    def _run(src):
        subprocess.run(["msconvert", src, "--filter", "lockmassRefiner mz=524 tol=1.0",
                        "-o", live_dir, "--mzML", "--outfile", stem + ".mzML"],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)

    try:
        _run(raw_path)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as first:
        if os.path.isdir(raw_path):
            return None, f"live conversion failed: {first}"
        tmp = os.path.join(live_dir, stem + "__copy.raw")
        try:
            import shutil
            shutil.copyfile(raw_path, tmp)
            _run(tmp)
        except Exception as second:
            return None, f"file locked or incomplete ({second})"
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
    return (out, None) if os.path.exists(out) else (None, "no mzML produced")


def _timeline_from(data, result, opts):
    """Timeline fenêtre par fenêtre à partir d'un chargement déjà fait."""
    rows = pd.DataFrame(data.attrs['windows'])
    rows['Prediction'] = result['Category'].to_numpy()
    rows.loc[rows['Coverage (%)'] < float(opts['min_coverage_pct']), 'Prediction'] = 'Outlier'
    rows['Models agreeing (%)'] = result['Confidence (%)'].to_numpy()
    if 'Probability (%)' in result:
        rows['Probability (%)'] = result['Probability (%)'].round(1).to_numpy()
    rows['Total intensity'] = data['Sum'].to_numpy()
    return {'rt': data.attrs.get('rt'), 'tic': data.attrs.get('tic'), 'rows': rows, 'reason': None,
            'updated': time.strftime('%H:%M:%S')}


def build_timeline(mzml_path, normalization, options=None):
    """
    Prédiction FENÊTRE PAR FENÊTRE sur un mzML (complet ou instantané d'une acquisition en cours) :
    un pic chromatographique = une fenêtre = une prédiction, + la fenêtre « en cours » (derniers scans).
    """
    opts = {**RT_DEFAULT_OPTIONS, **(options or {}), 'live': True, 'quiet': True}
    data = load_data_single_file_rt(mzml_path, feature_names=st.session_state.get('numeric_features'),
                                    options=opts)
    if data.empty:
        return {'rt': data.attrs.get('rt'), 'tic': data.attrs.get('tic'), 'rows': pd.DataFrame(),
                'reason': data.attrs.get('reason'), 'updated': time.strftime('%H:%M:%S')}
    return _timeline_from(data, decision_rt(preprocess_data_rt(data, normalization_type=normalization)), opts)


def _live_step(raw_path, output_dir, normalization, opts):
    """Un instantané + une prédiction pour un .raw encore en croissance (au plus 1 fois / live_interval s)."""
    name = os.path.basename(raw_path)
    live = st.session_state.setdefault('rt_live', {})
    state = live.setdefault(name, {'last_snap': 0.0, 'last_size': -1, 'timeline': None,
                                   'status': 'acquiring', 'error': None})
    size = _size_of(raw_path)
    now = time.time()
    if size == 0 or size == state['last_size'] or now - state['last_snap'] < float(opts['live_interval']):
        return
    state['last_snap'], state['last_size'] = now, size
    mz, err = _snapshot_to_mzml(raw_path, os.path.join(output_dir, '_live'))
    if mz is None:
        state['error'] = err
        return
    try:
        state['timeline'] = build_timeline(mz, normalization, opts)
        state['error'] = None
        state['status'] = 'acquiring'
    except Exception as e:                        # instantané tronqué : on réessaiera au prochain cycle
        state['error'] = f"snapshot not readable yet ({e})"


def _class_colors(classes):
    colors = st.session_state.get('label_colors') or {}
    out = {}
    for i, c in enumerate(classes):
        out[c] = colors.get(c) or _OKABE[i % len(_OKABE)]
    out['Outlier'] = '#555555'
    return out


def _hex_alpha(color, alpha_hex="44"):
    return f"{color}{alpha_hex}" if isinstance(color, str) and color.startswith('#') and len(color) == 7 else color


def timeline_figure(tl, title="Prediction over acquisition time"):
    rows, rt, tic = tl['rows'], np.asarray(tl['rt']), np.asarray(tl['tic'])
    classes = list(st.session_state['label_encoder'].classes_) if st.session_state.get('label_encoder') is not None \
        else sorted(rows['Prediction'].unique())
    colors = _class_colors(classes)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rt, y=tic, mode='lines', line=dict(color='#444444', width=1.4),
                             name='TIC', hovertemplate="RT %{x:.1f} s<br>TIC %{y:.3g}<extra></extra>"))
    for _, r in rows.iterrows():
        c = colors.get(r['Prediction'], '#555555')
        fig.add_vrect(x0=r['Start RT'], x1=r['End RT'], fillcolor=c, opacity=0.28, line_width=0, layer='below')
        if r['In progress']:
            fig.add_vrect(x0=r['Start RT'], x1=r['End RT'], fillcolor='rgba(0,0,0,0)',
                          line=dict(color=c, width=2, dash='dot'), layer='above')
    for cls in classes + (['Outlier'] if (rows['Prediction'] == 'Outlier').any() else []):
        sub = rows[rows['Prediction'] == cls]
        y = np.interp(sub['Apex RT'].to_numpy(dtype=float), rt, tic) if len(sub) else []
        hover = [f"<b>{r['Prediction']}</b>" + ("  (in progress)" if r['In progress'] else "")
                 + (f"<br>Probability {r['Probability (%)']} %" if 'Probability (%)' in r and pd.notna(r['Probability (%)']) else "")
                 + f"<br>Models agreeing {r['Models agreeing (%)']:.0f} %<br>{int(r['Scans'])} scans"
                 for _, r in sub.iterrows()]
        fig.add_trace(go.Scatter(
            x=sub['Apex RT'] if len(sub) else [None], y=y if len(sub) else [None], mode='markers', name=cls,
            marker=dict(size=13, color=colors.get(cls, '#555555'), line=dict(color='black', width=1.5),
                        symbol=['diamond-open' if p else 'circle' for p in sub['In progress']] if len(sub) else 'circle'),
            hovertext=hover, hoverinfo='text'))
    fig.update_layout(title=f"<b>{title}</b>", meta="profiler_wide", height=470,
                      xaxis_title="Retention time (s)", yaxis_title="TIC", hovermode='closest',
                      legend=dict(orientation='h', y=1.12, x=0.5, xanchor='center'))
    fig.update_yaxes(rangemode='tozero')
    return fig


def _style_predictions(table):
    colors = _class_colors(list(st.session_state['label_encoder'].classes_)) \
        if st.session_state.get('label_encoder') is not None else {}

    def _c(v):
        c = colors.get(v)
        return f"background-color: {_hex_alpha(c)}; font-weight: 600" if c else ""
    try:
        return table.style.map(_c, subset=['Prediction'])
    except Exception:
        try:
            return table.style.applymap(_c, subset=['Prediction'])
        except Exception:
            return table


def _render_live_panel():
    live = st.session_state.get('rt_live') or {}
    if not live:
        return
    names = list(live)
    st.markdown("#### Acquisition timeline")
    name = names[-1]
    if len(names) > 1:
        name = st.selectbox("Acquisition", names[::-1], key="rt_live_select")
    state = live[name]
    tl = state.get('timeline')
    if state['status'] == 'finished':
        st.caption(f"✔ {name} — acquisition finished")
    else:
        st.caption(f"● {name} — acquisition in progress"
                   + (f" · last update {tl['updated']}" if tl else " · waiting for the first snapshot"))
    if state.get('error'):
        st.warning(f"Live snapshot: {state['error']}. Retrying at the next interval.")
    if not tl or tl['rows'].empty:
        if tl and tl.get('reason') == 'low_intensity':
            st.info("Signal still below the minimum total intensity.")
        elif tl:
            st.info("No usable signal yet.")
        return
    rows = tl['rows']
    last = rows.iloc[-1]
    colors = _class_colors(list(st.session_state['label_encoder'].classes_)
                           if st.session_state.get('label_encoder') is not None else rows['Prediction'].unique())
    c = colors.get(last['Prediction'], '#555555')
    prob = f" · {last['Probability (%)']} %" if 'Probability (%)' in last and pd.notna(last.get('Probability (%)')) else ""
    st.markdown(
        f"<div style='border-left:10px solid {c};padding:10px 18px;font-size:1.9rem;font-weight:700'>"
        f"{last['Prediction']}<span style='font-size:1rem;font-weight:400'> "
        f"&nbsp;{'(current window)' if last['In progress'] else '(last completed peak)'}{prob}</span></div>",
        unsafe_allow_html=True)
    st.plotly_chart(timeline_figure(tl), key=f"rt_live_fig_{name}")
    show = rows.drop(columns=['Start RT', 'End RT']).rename(columns={'Apex RT': 'RT (s)'}).round(1)
    st.dataframe(_style_predictions(show.iloc[::-1].reset_index(drop=True)), hide_index=True,
                 use_container_width=True)



def _predict_file(path, normalization, options=None):
    start = time.time()
    name = os.path.basename(path)
    row = {'File': name, 'Date': time.strftime('%Y-%m-%d'), 'Time': time.strftime('%H:%M:%S'),
           'Prediction': None}
    data = load_data_single_file_rt(path, feature_names=st.session_state.get('numeric_features'),
                                    options=options)
    if data.empty:
        row['Status'] = ('Total intensity below the minimum' if data.attrs.get('reason') == 'low_intensity'
                         else 'No usable spectrum')
        return row
    diag = dict(data.attrs)
    result = decision_rt(preprocess_data_rt(data, normalization_type=normalization))
    if result['Category'].iloc[0] == 'None':
        row['Status'] = 'Models or features missing'
        return row
    # spectre trop peu couvert par la plage m/z du modèle → non fiable → « Outlier »
    min_cov = float({**RT_DEFAULT_OPTIONS, **(options or {})}['min_coverage_pct'])
    low = np.asarray(diag.get('row_coverage', []), dtype=float) < min_cov
    if low.size == len(result):
        result.loc[low, 'Category'] = 'Outlier'
    try:                                   # timeline par pic, conservée pour l'affichage
        _o = {**RT_DEFAULT_OPTIONS, **(options or {})}
        st.session_state.setdefault('rt_live', {})[os.path.splitext(name)[0] + '.raw'] = {
            'timeline': _timeline_from(data, result.copy(), _o), 'status': 'finished', 'error': None,
            'last_snap': 0.0, 'last_size': -1}
    except Exception:
        pass
    counts = result['Category'].value_counts()
    tie = len(counts) > 1 and counts.iloc[0] == counts.iloc[1]
    label = 'Outlier' if tie else counts.index[0]
    agreeing = result[result['Category'] == counts.index[0]]
    row.update({
        'Prediction': label,
        'Spectra': len(result),
        'Peaks detected': diag.get('n_windows'),
        'Scans used': diag.get('scans'),
        'm/z range coverage (%)': round(diag.get('coverage', float('nan')), 1),
        'Spectra agreeing (%)': round(100 * counts.iloc[0] / len(result), 1),
        'Model agreement (%)': round(float(agreeing['Confidence (%)'].mean()), 1),
        'Seconds': round(time.time() - start, 1),
        'Status': 'OK',
    })
    if 'Probability (%)' in agreeing:
        row['Probability (%)'] = round(float(agreeing['Probability (%)'].mean()), 1)
    return row


def _render_results(history):
    last = history[-1]
    st.markdown(f"##### Last sample: {last['File']}")
    if last['Prediction'] is None:
        st.error(f"{last['Status']}")
    else:
        color = st.session_state['label_colors'].get(last['Prediction'], '#555555')
        st.markdown(
            f"<div style='border-left:10px solid {color};padding:12px 20px;"
            f"font-size:2.2rem;font-weight:700'>{last['Prediction']}</div>",
            unsafe_allow_html=True,
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Spectra agreeing", f"{last['Spectra agreeing (%)']} %")
        c2.metric("Model agreement", f"{last['Model agreement (%)']} %")
        if last.get('Probability (%)') is not None:
            c3.metric("Probability", f"{last['Probability (%)']} %")
        c4.metric("Processing time", f"{last['Seconds']} s")
        cov = last.get('m/z range coverage (%)')
        if cov is not None and cov == cov and cov < 5:
            st.warning(f"Only {cov} % of the signal falls inside the m/z range of the model: "
                       "check that the acquisition matches the training mass range.")

    table = pd.DataFrame(history[::-1])
    st.dataframe(_style_predictions(table) if 'Prediction' in table else table,
                 hide_index=True, use_container_width=True)
    st.download_button("Download history (CSV)", table.to_csv(index=False),
                       "realtime_predictions.csv", "text/csv", key="rt_download")


@st.fragment(run_every=2)
def render_rt_monitor(watch_dir, output_dir, normalization, options=None):
    if not (os.path.isdir(watch_dir) and os.path.isdir(output_dir)):
        st.error("Directory not found. Check both paths.")
        return
    opts = {**RT_DEFAULT_OPTIONS, **(options or {})}
    history = st.session_state.setdefault('rt_history', [])
    pending = _convert_ready_files(watch_dir, output_dir, normalization, opts)

    done = _processed_set()
    for name in sorted(os.listdir(output_dir)):
        if name.endswith('.mzML') and name not in done:
            try:
                with st.spinner(f"Predicting {name}..."):
                    history.append(_predict_file(os.path.join(output_dir, name), normalization, options))
            except Exception as e:
                history.append({'File': name, 'Date': time.strftime('%Y-%m-%d'), 'Time': time.strftime('%H:%M:%S'),
                                'Prediction': None, 'Status': f"Error: {e}"})
            done.add(name)

    st.caption(f"Monitoring · last check {time.strftime('%H:%M:%S')} · "
               f"{len(history)} sample(s) · {pending} file(s) being written")
    for name, error in st.session_state.get('rt_failed', {}).items():
        st.error(f"Conversion failed for {name}: {error}")
    _render_live_panel()
    if history:
        _render_results(history)
    elif not st.session_state.get('rt_live'):
        st.info("Waiting for a new acquisition...")
