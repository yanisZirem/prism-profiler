"""
Software Name: Profiler
Module Name: Features importance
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



# === Standard Library ===
import gc
import os
import profiler_perf  # noqa: F401 — budget CPU centralisé, à importer avant sklearn/numpy

# ── Desktop: budget CPU centralisé (voir profiler_perf.py) ───────────────────
# ⚠️ Piège de sur-souscription corrigé ici : chaque modèle (RandomForest,
# ExtraTrees, LGBM, ...) parallélise déjà en interne avec n_jobs=_N_JOBS.
# Si en PLUS on enveloppe cross_val_predict(..., n_jobs=_N_CPUS) autour de
# ce même modèle, on obtient jusqu'à _N_CPUS × _N_CPUS processus/threads en
# concurrence pour _N_CPUS cœurs réels — c'est exactement ce qui rend
# l'entraînement plus lent (et l'UI qui freeze) sur un PC normal alors que
# ça "passait" sur une VM avec beaucoup de cœurs de marge.
# Règle : parallélisme à UN SEUL niveau à la fois.
#   - Le modèle garde n_jobs=_N_JOBS (parallélise l'entraînement d'un fold).
#   - La boucle de CV (cross_val_predict/cross_validate) repasse à 1 : les
#     folds s'enchaînent, mais chacun utilise vraiment tous les cœurs
#     disponibles au lieu de se les partager avec les autres folds.
_N_CPUS   = profiler_perf.LOGICAL_CPUS
_N_JOBS   = profiler_perf.OUTER_JOBS   # sklearn/joblib → budget partagé (plus de -1 en dur)
_N_CV_JOBS = 1                          # anti-sur-souscription : les modèles parallélisent déjà

# === Data manipulation ===
import numpy as np
import pandas as pd

# === Visualization ===
import plotly.express as px
import plotly.graph_objects as go
from plotly.graph_objs import Figure

# === Web app ===
import streamlit as st

# === Machine Learning - Scikit-learn ===
from sklearn.base import clone

# Models - Ensembles
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    StackingClassifier,
    VotingClassifier
)

# Models - Linear
from sklearn.linear_model import (
    SGDClassifier,
    LogisticRegression,
    RidgeClassifier,
    PassiveAggressiveClassifier,
    Perceptron,
    Lasso
)

# Models - Naive Bayes
from sklearn.naive_bayes import GaussianNB, BernoulliNB

# Models - Trees
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier

# Models - SVM
from sklearn.svm import SVC, NuSVC, LinearSVC

# Models - Neighbors
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid

# Models - Other
from sklearn.dummy import DummyClassifier
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis
)

# === LightGBM ===
from lightgbm import LGBMClassifier

# === Preprocessing & Pipelines ===
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# === Model Selection & Evaluation ===
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    learning_curve
)
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score
)


from sklearn.calibration import CalibratedClassifierCV



def _adaboost():
    """`algorithm` is deprecated in scikit-learn 1.6 and removed in 1.8."""
    import inspect
    kw = {'algorithm': 'SAMME'} if 'algorithm' in inspect.signature(AdaBoostClassifier).parameters else {}
    return AdaBoostClassifier(n_estimators=100, random_state=1, **kw)


def train_models(
    X, y,
    n_splits=3,
    progress_bar=None,
    n_jobs_cv=_N_CV_JOBS,   # desktop: =1, les modèles parallélisent déjà (anti sur-souscription)
    calibrate=False,
    warnings_out=None,      # list: warnings are appended instead of st.warning (background thread)
    balance=None            # None | 'SMOTE' | 'ADASYN' | 'RandomOverSampler' | 'RandomUnderSampler' | 'NearMiss'
):
    # --- Encodage labels ---
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    class_names = le.classes_

    def _warn(msg):
        if warnings_out is not None:
            warnings_out.append(msg)
        else:
            st.warning(msg)

    if len(class_names) < 2:
        _warn("Training skipped: at least 2 classes are required.")
        return {}

    # --- Préprocess : réappris dans chaque fold (pas de fuite) et inclus dans le modèle exporté ---
    def _make_preprocess():
        return Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
            ('scaler', StandardScaler())
        ])

    feature_names = X.columns.tolist() if hasattr(X, 'columns') else [
        f'feature_{i}' for i in range(X.shape[1])
    ]

    # --- Adapter KNN ---
    min_samples_per_class = int(np.min(np.bincount(y_encoded)))
    n_total = len(y_encoded)

    # --- StratifiedKFold crashes if n_splits > smallest class: cap it ---
    n_splits = int(n_splits)
    if min_samples_per_class < n_splits:
        new_splits = min_samples_per_class
        if new_splits >= 2:
            _warn(f"n_splits reduced from {n_splits} to {new_splits} "
                  f"(smallest class has {min_samples_per_class} samples).")
            n_splits = new_splits
        else:
            _warn("A class has a single sample: stratified cross-validation is "
                  "impossible, using plain shuffled K-fold (metrics are unreliable).")
            n_splits = max(2, min(n_splits, n_total))
    n_splits = max(2, min(n_splits, n_total))

    # KNN: n_neighbors cannot exceed the size of a training fold
    min_train_fold = n_total - int(np.ceil(n_total / n_splits))
    adapted_n_neighbors = max(1, min(5, min_samples_per_class, min_train_fold))

    # ── Desktop: parallélisme à un seul niveau ──────────────────────────────
    # Les modèles internes utilisent le budget CPU partagé (_N_JOBS).
    # cross_val_predict tourne en n_jobs=1 (_N_CV_JOBS) pour ne pas empiler
    # un deuxième niveau de parallélisme par-dessus (voir tête de fichier).
    models = {
        'RandomForest': RandomForestClassifier(n_estimators=200, max_depth=None, n_jobs=_N_JOBS, random_state=1),
        'AdaBoost': _adaboost(),
        'SGD': SGDClassifier(n_jobs=_N_JOBS, random_state=1),
        'NaiveBayes_Gaussian': GaussianNB(),
        'DecisionTree': DecisionTreeClassifier(max_depth=None, random_state=1),
        'LogisticRegression': LogisticRegression(max_iter=1000, solver='lbfgs', n_jobs=_N_JOBS),
        'Perceptron': Perceptron(n_jobs=_N_JOBS, random_state=1),
        'RidgeClassifier': RidgeClassifier(),
        'Lasso': LogisticRegression(
            penalty='l1',
            solver='saga',
            max_iter=2000,
            C=0.5,
            n_jobs=_N_JOBS,
        ),
        'ElasticNet': LogisticRegression(
            penalty='elasticnet',
            solver='saga',
            l1_ratio=0.5,
            max_iter=3000,
            C=1.0,
            n_jobs=_N_JOBS,
        ),
        'PassiveAggressive': PassiveAggressiveClassifier(n_jobs=_N_JOBS, random_state=1),
        'ExtraTrees': ExtraTreesClassifier(n_estimators=200, n_jobs=_N_JOBS, max_depth=None, random_state=1),
        'KNeighbors': KNeighborsClassifier(n_neighbors=adapted_n_neighbors, n_jobs=_N_JOBS),
        'LinearDiscriminantAnalysis': LinearDiscriminantAnalysis(),
        'QuadraticDiscriminantAnalysis': QuadraticDiscriminantAnalysis(),
        'GradientBoosting': GradientBoostingClassifier(n_estimators=100, random_state=1),
        'HistGradientBoosting': HistGradientBoostingClassifier(max_iter=200, random_state=1),
        'LGBMClassifier': LGBMClassifier(n_jobs=_N_JOBS, max_depth=-1, n_estimators=200, random_state=1, verbose=-1),
    }

    if min_samples_per_class >= n_splits:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=1)
    else:
        from sklearn.model_selection import KFold
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=1)
    # inner calibration folds must fit in the (smaller) training fold
    cal_cv = int(min(3, (min_samples_per_class * (n_splits - 1)) // n_splits))
    _sampler = None
    if balance and str(balance).lower() != 'none':
        from app.core.profiler_balance import make_fold_sampler
        _sampler = make_fold_sampler(balance)
        _train_min = (min_samples_per_class * (n_splits - 1)) // n_splits
        if str(balance) in ('SMOTE', 'ADASYN') and _train_min < 2:
            _warn(f"{balance}: a class has fewer than 2 training samples per fold; "
                  "it is skipped in the folds where it cannot be applied.")
    results = {}
    total_models = len(models)

    # Modèles où calibration peut être utile
    models_requiring_calibration = (
        RidgeClassifier,
        SGDClassifier,
        Perceptron,
        PassiveAggressiveClassifier
    )

    def _tick(frac, text):
        if progress_bar is None:
            return
        try:
            progress_bar.progress(min(max(frac, 0.0), 1.0), text=text)
        except TypeError:                      # anciennes versions de Streamlit
            progress_bar.progress(min(max(frac, 0.0), 1.0))

    for i, (model_name, model) in enumerate(models.items()):
        _tick(i / total_models, f"Training {model_name} ({i + 1}/{total_models})…")
        try:

            # --- Calibration optionnelle ---
            if calibrate and cal_cv >= 2 and isinstance(model, models_requiring_calibration):
                # calibration interne = coûteux
                model_to_use = CalibratedClassifierCV(
                    estimator=model,
                    method="sigmoid",
                    cv=cal_cv
                )
            else:
                model_to_use = model

            if _sampler is not None:
                # rééchantillonnage DANS chaque fold d'entraînement uniquement (jamais sur le test)
                from imblearn.pipeline import Pipeline as _ImbPipeline
                pipeline = _ImbPipeline(_make_preprocess().steps + [('balance', _sampler), ('model', model_to_use)])
            else:
                pipeline = Pipeline(_make_preprocess().steps + [('model', model_to_use)])

            # --- Une seule passe de validation croisée par modèle ---
            # y_pred est déduit des probabilités / scores (même résultat que predict),
            # au lieu de relancer 2 à 3 fois la validation croisée complète.
            confidence_scores = np.full(len(y_encoded), np.nan)
            probas = None  # (n_samples, n_classes) si disponible
            y_pred = None
            try:
                if hasattr(pipeline, 'predict_proba'):
                    probas = cross_val_predict(pipeline, X, y_encoded, cv=cv,
                                               method='predict_proba', n_jobs=n_jobs_cv)
                    y_pred = np.argmax(probas, axis=1)
                    confidence_scores = np.max(probas, axis=1)
                elif hasattr(pipeline, 'decision_function'):
                    decision_scores = cross_val_predict(pipeline, X, y_encoded, cv=cv,
                                                        method='decision_function', n_jobs=n_jobs_cv)
                    if decision_scores.ndim == 2:
                        y_pred = np.argmax(decision_scores, axis=1)
                        ds_min = decision_scores.min(axis=1, keepdims=True)
                        ds_max = decision_scores.max(axis=1, keepdims=True)
                        norm = (decision_scores - ds_min) / (ds_max - ds_min + 1e-9)
                        confidence_scores = np.max(norm, axis=1)
                        exp_n = np.exp(norm - norm.max(axis=1, keepdims=True))
                        probas = exp_n / exp_n.sum(axis=1, keepdims=True)
                    else:
                        y_pred = (decision_scores > 0).astype(int)
                        norm_1d = (decision_scores - decision_scores.min()) / (np.ptp(decision_scores) + 1e-9)
                        confidence_scores = norm_1d
                        probas = np.column_stack([1 - norm_1d, norm_1d])
            except Exception:
                y_pred = None
            if y_pred is None:
                probas = None
                y_pred = cross_val_predict(pipeline, X, y_encoded, cv=cv, method='predict', n_jobs=n_jobs_cv)

            # --- Metrics ---
            report = classification_report(
                y_encoded,
                y_pred,
                labels=np.arange(len(class_names)),
                target_names=class_names,
                zero_division=0,
                output_dict=True
            )
            cm = confusion_matrix(y_encoded, y_pred, labels=np.arange(len(class_names)))
            f1 = f1_score(y_encoded, y_pred, average='weighted', zero_division=0)
            accuracy = accuracy_score(y_encoded, y_pred)

            # --- Fit final sur tout le dataset (pour usage après) ---
            _tick((i + 0.8) / total_models, f"{model_name}: fitting the final model ({i + 1}/{total_models})…")
            pipeline.fit(X, y_encoded)

            results[model_name] = {
                'classification_report': report,
                'confusion_matrix': cm,
                'label_encoder': le,
                'model': pipeline,  # entraîné final sur tout
                'f1_score': f1,
                'accuracy': accuracy,
                'features': feature_names,
                'confidence_scores': confidence_scores,
                'probas': probas,          # (n_samples, n_classes) for ROC
                'y_true': y_encoded,       # encoded labels
                'class_names': class_names
            }

            _tick((i + 1) / total_models, f"{model_name} done ({i + 1}/{total_models})")

            gc.collect()

        except Exception as e:
            _warn(f"{model_name} skipped: {e}")
            _tick((i + 1) / total_models, f"{model_name} done ({i + 1}/{total_models})")

    return results




# ─────────────────────────────────────────────────────────────────────────────
# Shared publication-ready layout helper
# ─────────────────────────────────────────────────────────────────────────────
def _pub_layout(fig, title="", xlab="", ylab="", height=560, width=820):
    """Apply a clean, publication-quality Plotly layout in-place."""
    _ax = dict(
        title_font=dict(size=17, color="black", family="Arial Black"),
        tickfont=dict(size=14, color="black", family="Arial"),
        showgrid=True, gridcolor="#ececec", zeroline=False,
        showline=True, linecolor="black", linewidth=1.5, mirror=True,
    )
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>",
                   font=dict(size=20, color="black", family="Arial Black"),
                   x=0.5, xanchor="center"),
        xaxis=dict(title=xlab, **_ax),
        yaxis=dict(title=ylab, **_ax),
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(
            font=dict(size=13, color="black", family="Arial"),
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="black", borderwidth=1,
        ),
        height=height, width=width,
        margin=dict(l=65, r=30, t=65, b=65),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Publication-ready Confusion Matrix
# ─────────────────────────────────────────────────────────────────────────────
def plot_confusion_matrix(model_result: dict) -> "go.Figure":
    """
    Render a polished, annotated confusion matrix from a train_models() result dict.
    Returns a Plotly Figure with a download button in Streamlit.
    """
    cm          = model_result["confusion_matrix"]
    le          = model_result.get("label_encoder")
    cm          = np.asarray(cm)
    if le is not None:
        class_names = [str(c) for c in le.classes_]
    else:
        class_names = [str(c) for c in model_result.get("class_names", range(cm.shape[0]))]
    if len(class_names) != cm.shape[0]:
        class_names = [str(i) for i in range(cm.shape[0])]

    # Normalised version for colour scale
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    text = [[
        f"<b>{cm[i][j]}</b><br>({cm_norm[i][j]*100:.1f}%)"
        for j in range(len(class_names))]
        for i in range(len(class_names))]

    fig = go.Figure(go.Heatmap(
        z=cm_norm,
        x=class_names,
        y=class_names,
        text=text,
        texttemplate="%{text}",
        colorscale=[
            [0.0, "#f7fbff"],
            [0.3, "#6baed6"],
            [0.7, "#2171b5"],
            [1.0, "#08306b"],
        ],
        showscale=True,
        colorbar=dict(
            title=dict(text="Recall", font=dict(size=13, family="Arial")),
            tickfont=dict(size=12, family="Arial"),
        ),
        xgap=2, ygap=2,
    ))

    fig.update_layout(
        title=dict(
            text="<b>Confusion Matrix</b>",
            font=dict(size=20, color="black", family="Arial Black"),
            x=0.5, xanchor="center",
        ),
        xaxis=dict(
            title="<b>Predicted</b>",
            title_font=dict(size=16, color="black", family="Arial Black"),
            tickfont=dict(size=13, color="black", family="Arial"),
            side="bottom",
        ),
        yaxis=dict(
            title="<b>Actual</b>",
            title_font=dict(size=16, color="black", family="Arial Black"),
            tickfont=dict(size=13, color="black", family="Arial"),
            autorange="reversed",
        ),
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=max(400, 120 * len(class_names)),
        width=max(450, 130 * len(class_names)),
        margin=dict(l=60, r=30, t=70, b=60),
        font=dict(family="Arial"),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Classification report as a colour-coded figure instead of a plain table
# ─────────────────────────────────────────────────────────────────────────────
def plot_classification_report(combined_df, capture_name=None):
    """
    Render a classification_report DataFrame (one row per class, plus
    accuracy / macro avg / weighted avg with a blank separator row before
    them — exactly what the caller already builds for the table view) as a
    compact, colour-coded heatmap: precision / recall / f1-score on a 0-1
    red→green scale so the best/worst classes jump out at a glance, with
    the exact value printed in each cell and the support (n) folded into
    the row label since it isn't a 0-1 score and wouldn't belong on the
    same colour scale.
    """
    metrics = [c for c in ['precision', 'recall', 'f1-score'] if c in combined_df.columns]
    if not metrics:
        return None

    if len(combined_df) == 0:
        return None
    rows = list(combined_df.index)
    z = combined_df[metrics].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float, copy=True)
    support_col = (pd.to_numeric(combined_df['support'], errors='coerce')
                   if 'support' in combined_df.columns else None)

    # sklearn's classification_report stores 'accuracy' as a single scalar
    # (not a per-metric dict); once reshaped into this table it gets
    # broadcast across precision/recall/f1-score identically. Mask
    # precision/recall on that row and keep the single accuracy value only
    # under the last (f1-score) column — the same convention sklearn's own
    # printed text report uses — instead of implying accuracy==precision.
    if 'f1-score' in metrics:
        f1_idx = metrics.index('f1-score')
        for i, r in enumerate(rows):
            if str(r).strip().lower() == 'accuracy':
                for j in range(len(metrics)):
                    if j != f1_idx:
                        z[i, j] = np.nan

    text = np.array([["" if np.isnan(v) else f"{v:.3f}" for v in row] for row in z], dtype=object)
    row_labels = []
    # For the true total-sample count, prefer 'weighted avg' support (sklearn
    # sets it to n_samples) over the 'accuracy' row's own (broadcast, wrong) value.
    _total_support = None
    if support_col is not None:
        for i, r in enumerate(rows):
            if str(r).strip().lower() == 'weighted avg' and pd.notna(support_col.iloc[i]):
                _total_support = int(support_col.iloc[i])
                break

    for i, r in enumerate(rows):
        if np.all(np.isnan(z[i])):
            # Blank separator row inserted by the caller between per-class
            # rows and the accuracy/macro/weighted-avg summary rows.
            row_labels.append('')
            continue
        r_str = str(r).strip()
        if r_str.lower() == 'accuracy':
            row_labels.append(f"{r_str}  (n={_total_support})" if _total_support is not None else r_str)
            continue
        sup = None
        if support_col is not None and pd.notna(support_col.iloc[i]):
            sup = int(support_col.iloc[i])
        row_labels.append(f"{r_str}  (n={sup})" if sup is not None else r_str)

    fig = go.Figure(go.Heatmap(
        z=z,
        x=[m.replace('-', ' ').title() for m in metrics],
        y=row_labels,
        colorscale=[[0.0, '#d73027'], [0.5, '#ffffbf'], [1.0, '#1a9850']],
        zmin=0, zmax=1,
        text=text,
        texttemplate="<b>%{text}</b>",
        textfont=dict(size=14, color="black", family="Arial Black"),
        hovertemplate="%{y}<br>%{x}: %{z:.4f}<extra></extra>",
        xgap=3, ygap=3,
        colorbar=dict(
            title=dict(text="Score", font=dict(size=12, color="black", family="Arial")),
            tickfont=dict(size=11, color="black", family="Arial"),
            thickness=14, len=0.6, x=1.02, xanchor="left",
        ),
    ))
    fig.update_layout(
        title=dict(text="<b>Classification Report</b>",
                   font=dict(size=20, color="black", family="Arial Black"), x=0.5, xanchor="center"),
        xaxis=dict(side="top", tickfont=dict(size=14, color="black", family="Arial Black"),
                   showgrid=False, zeroline=False),
        yaxis=dict(tickfont=dict(size=13, color="black", family="Arial"),
                   autorange="reversed", showgrid=False, zeroline=False),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color="black", family="Arial"),
        height=max(320, 70 + 42 * len(rows)),
        width=620,
        margin=dict(l=210, r=90, t=95, b=20),
    )
    if capture_name:
        try:
            st.session_state[f"_report_{capture_name}"] = ("plotly", fig)
        except Exception:
            pass
    return fig



# ─────────────────────────────────────────────────────────────────────────────
# LDA projection — "smart" class-separability view for classification tasks
# ─────────────────────────────────────────────────────────────────────────────
def plot_lda_projection(X, y_true, y_pred=None, class_names=None, capture_name=None,
                         custom_colors=None):
    """
    Linear-Discriminant-Analysis view of how separable the classes are,
    independent of which model the user actually picked in the report:

      - Projects the (imputed + scaled) feature matrix onto its LDA axes —
        the axes that maximize between-class separation. 2 axes for 3+
        classes, a single axis (shown as a 1-D strip) for binary problems.
      - Colours every point by its TRUE class, using the app's own
        per-class colour map (custom_colors) when supplied, so this plot
        matches every other class-coloured plot in the app (PCA, UMAP…).
      - Marks samples the selected model got wrong with a larger red "",
        so misclassifications that sit deep inside another class's cluster
        (real confusion) are visually distinct from ones near the boundary
        (expected, borderline cases) — this is what makes the plot useful
        beyond a plain confusion matrix, and why it is shown for every
        model (not just an actual LinearDiscriminantAnalysis model): LDA
        is used here purely as a supervised projection technique to give a
        consistent "class map" against which any model's errors can be
        read, the same way PCA is used as a projection technique that has
        nothing to do with which classifier was trained.
      - Axis titles show the % of between-class variance each LD axis
        captures, the same convention as the PCA plot's "PC1 (xx%)" labels.

    Returns None (instead of raising) if LDA cannot be fit (e.g. too few
    samples per class) — callers should treat that as "not available".
    """
    try:
        X_arr = X.values if hasattr(X, 'values') else np.asarray(X)
        imputer = SimpleImputer(strategy='constant', fill_value=0)
        scaler = StandardScaler()
        X_proc = scaler.fit_transform(imputer.fit_transform(X_arr))

        y_true = np.asarray(y_true)
        classes = np.unique(y_true)
        n_classes = len(classes)
        if n_classes < 2:
            return None
        n_comp = min(2, n_classes - 1, X_proc.shape[1])
        if n_comp < 1:
            return None

        lda = LinearDiscriminantAnalysis(n_components=n_comp)
        proj = lda.fit_transform(X_proc, y_true)
    except Exception:
        return None

    evr = getattr(lda, 'explained_variance_ratio_', None)

    def _ld_label(i):
        if evr is not None and i < len(evr):
            return f"LD{i+1} ({evr[i] * 100:.1f}% of between-class variance)"
        return f"LD{i+1}"

    names = list(class_names) if class_names is not None else [str(c) for c in classes]

    def _to_name(v):
        try:
            return names[int(v)]
        except Exception:
            return str(v)

    df = pd.DataFrame({'LD1': proj[:, 0]})
    df['LD2'] = proj[:, 1] if n_comp == 2 else np.random.RandomState(0).uniform(-0.15, 0.15, size=len(proj))
    df['True class'] = [_to_name(v) for v in y_true]

    if y_pred is not None and len(y_pred) == len(y_true):
        y_pred = np.asarray(y_pred)
        df['Predicted class'] = [_to_name(v) for v in y_pred]
        df['Result'] = np.where(y_true.astype(str) == y_pred.astype(str), 'Correct', 'Misclassified')
        hover_cols = ['Predicted class']
    else:
        df['Result'] = 'Correct'
        hover_cols = None

    # Match the app's own per-class colours (same palette as PCA/UMAP/t-SNE)
    color_map = None
    if custom_colors:
        color_map = {n: custom_colors.get(n) for n in df['True class'].unique() if custom_colors.get(n)}
        color_map = color_map or None

    fig = px.scatter(
        df, x='LD1', y='LD2', color='True class',
        color_discrete_map=color_map,
        hover_data=hover_cols,
        title="Class Separability" 
    )
    fig.update_traces(marker=dict(size=9, opacity=0.85, line=dict(width=1, color='black')))

    # Overlay misclassified points with a red "×" drawn at the *exact* same
    # coordinates, sliced straight from the same df used above — this
    # guarantees the marker sits perfectly on its point (rather than relying
    # on Plotly's own trace-splitting when symbol was mapped together with
    # color, which could visually offset it) and keeps the class-colour dot
    # visible underneath instead of replacing it.
    if 'Result' in df.columns:
        mis = df[df['Result'] == 'Misclassified']
        if len(mis):
            fig.add_trace(go.Scatter(
                x=mis['LD1'], y=mis['LD2'],
                mode='markers',
                marker=dict(symbol='x-thin', size=16, color='red',
                            line=dict(width=3, color='red')),
                name='Misclassified',
                showlegend=True,
                hovertemplate="<b>Misclassified</b><br>LD1=%{x:.3f}<br>LD2=%{y:.3f}<extra></extra>",
            ))

    _axis_style = dict(
        title_font=dict(size=15, color="black", family="Arial Black"),
        tickfont=dict(size=12, color="black", family="Arial"),
        showgrid=True, gridcolor="#ececec", zeroline=False,
        showline=True, linecolor="black", linewidth=1.5, mirror=True,
    )
    fig.update_layout(
        xaxis=dict(title=_ld_label(0), **_axis_style),
        yaxis=dict(title=(_ld_label(1) if n_comp == 2 else "spread (visual jitter only)"), **_axis_style),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color="black", family="Arial", size=13),
        legend=dict(font=dict(size=12, color="black"), bgcolor="rgba(255,255,255,0.9)",
                    bordercolor="black", borderwidth=1,
                    x=1.03, y=1, xanchor="left", yanchor="top"),
        title=dict(font=dict(color="black")),
        height=560, width=700,
        margin=dict(l=70, r=170, t=70, b=65),
    )
    if n_comp == 1:
        fig.update_yaxes(showticklabels=False, zeroline=False, showgrid=False)
        fig.add_vline(x=0, line_dash="dot", line_color="gray")

    if capture_name:
        try:
            st.session_state[f"_report_{capture_name}"] = ("plotly", fig)
        except Exception:
            pass
    return fig


from sklearn.model_selection import StratifiedKFold, learning_curve

def plot_learning_curve(model, X, y, n_splits=5):
    from sklearn.base import is_regressor
    from sklearn.model_selection import KFold

    # Le modèle exporté contient déjà imputation + scaling : ne pas les doubler.
    steps = list(model.steps) if isinstance(model, Pipeline) else [('model', model)]
    if not any(name in ('scaler', 'preprocess') for name, _ in steps):
        steps = [('imputer', SimpleImputer(strategy='constant', fill_value=0)),
                 ('scaler', StandardScaler())] + steps
    pipeline = Pipeline(steps)

    regression = is_regressor(steps[-1][1])
    y_arr = np.asarray(y)
    n = len(y_arr)
    if regression:
        n_splits = max(2, min(int(n_splits), n))
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=1)
        scoring, ylab, ttl = "r2", "R2 Score", "Learning Curve (R2)"
    else:
        min_count = int(pd.Series(y_arr).value_counts().min())
        if min_count >= 2:
            n_splits = max(2, min(int(n_splits), min_count))
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=1)
        else:   # a singleton class makes stratified folds impossible
            n_splits = max(2, min(int(n_splits), n))
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=1)
        scoring, ylab, ttl = "f1_weighted", "F1 Score", "Learning Curve (Weighted F1)"

    # n_jobs=1 : `model` peut déjà être l'un des modèles entraînés avec
    # n_jobs=_N_JOBS (RandomForest/ExtraTrees/LGBM/...) — paralléliser aussi
    # les points de la courbe d'apprentissage créerait la même sur-
    # souscription que pour cross_val_predict (voir tête de fichier).
    # shuffle=True: sinon les petits sous-ensembles d'une base triée par classe
    # ne contiennent qu'une seule classe.
    # The smallest training subset must hold a few samples (sklearn raises when
    # int(frac * n_train) == 0 on tiny datasets).
    _n_train = max(1, n - int(np.ceil(n / n_splits)))
    _lo = min(1.0, max(0.1, 3.0 / _n_train))
    _sizes = np.linspace(_lo, 1.0, 8) if _lo < 1.0 else np.array([1.0])
    train_sizes, train_scores, test_scores = learning_curve(
        pipeline,
        X, y,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        shuffle=True,
        random_state=1,
        error_score=np.nan,
        train_sizes=_sizes
    )
    # Sizes can collapse to duplicates on tiny datasets
    train_scores = np.where(np.isfinite(train_scores), train_scores, np.nan)
    test_scores = np.where(np.isfinite(test_scores), test_scores, np.nan)

    train_mean = np.nanmean(train_scores, axis=1)
    train_std  = np.nanstd(train_scores, axis=1)
    test_mean  = np.nanmean(test_scores, axis=1)
    test_std   = np.nanstd(test_scores, axis=1)

    fig = go.Figure()

    # ── CI bands ──────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=np.concatenate([train_sizes, train_sizes[::-1]]),
        y=np.concatenate([train_mean + train_std, (train_mean - train_std)[::-1]]),
        fill='toself', fillcolor='rgba(31,119,180,0.15)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo='skip', showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=np.concatenate([train_sizes, train_sizes[::-1]]),
        y=np.concatenate([test_mean + test_std, (test_mean - test_std)[::-1]]),
        fill='toself', fillcolor='rgba(214,39,40,0.12)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo='skip', showlegend=False,
    ))
    # ── Main lines ────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=train_sizes, y=train_mean,
        mode='lines+markers',
        name='Train Score',
        line=dict(color='#1f77b4', width=2.8),
        marker=dict(size=9, symbol='circle', line=dict(width=1.5, color='white')),
    ))
    fig.add_trace(go.Scatter(
        x=train_sizes, y=test_mean,
        mode='lines+markers',
        name='Validation Score',
        line=dict(color='#d62728', width=2.8, dash='dash'),
        marker=dict(size=9, symbol='diamond', line=dict(width=1.5, color='white')),
    ))

    _pub_layout(fig,
                title=ttl,
                xlab="Training Set Size",
                ylab=ylab,
                height=560, width=820)
    return fig



def compare_models(model_results):
    """Compares models based on their performance metrics."""
    data = []
    if not model_results:
        return go.Figure()

    for model_name, result in model_results.items():
        cm = np.asarray(result['confusion_matrix'])
        if cm.ndim != 2 or cm.size == 0:
            continue

        if cm.shape == (2, 2):
            # Binaire - Déballage en tn, fp, fn, tp
            tn, fp, fn, tp = cm.ravel()

            # Calcul des métriques pour la classification binaire
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # Recall
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        else:
            # Multiclasse - Traitement de la matrice de confusion
            sensitivity = []
            specificity = []

            # Calcul des métriques pour chaque classe dans la classification multiclasse
            for i in range(cm.shape[0]):
                tn = np.sum(cm) - np.sum(cm[i, :]) - np.sum(cm[:, i]) + cm[i, i]
                fp = np.sum(cm[:, i]) - cm[i, i]
                fn = np.sum(cm[i, :]) - cm[i, i]
                tp = cm[i, i]
                
                sensitivity.append(tp / (tp + fn) if (tp + fn) > 0 else 0)
                specificity.append(tn / (tn + fp) if (tn + fp) > 0 else 0)

            # Moyenne des métriques pour la classification multiclasse
            sensitivity = np.mean(sensitivity)
            specificity = np.mean(specificity)

        # Ajout des métriques dans le résultat du modèle
        result['sensitivity'] = sensitivity
        result['specificity'] = specificity

        # Ajouter les données à la liste
        data.append({
            'Model': model_name,
            'Accuracy': result.get('accuracy', np.nan),
            'F1 Score': result.get('f1_score', np.nan),
            'Sensitivity': sensitivity,
            'Specificity': specificity
        })

    # Création du DataFrame avec les métriques de chaque modèle
    if not data:
        return go.Figure()
    metrics_df = pd.DataFrame(data)

    # Tri pour obtenir les top 3 modèles
    sorted_models = sorted(
        model_results.items(),
        key=lambda item: item[1].get('f1_score', 0),
        reverse=True
    )
    top_models = [kv for kv in sorted_models
                  if 'sensitivity' in kv[1] and 'f1_score' in kv[1] and 'accuracy' in kv[1]][:3]

    # Création du message à afficher dans st.info
    top_models_info = "\n\n".join([ 
        f"**{i+1}. {name}**\n"
        f"-  F1 Score: `{info['f1_score']:.4f}`\n"
        f"-  Accuracy: `{info['accuracy']:.4f}`\n"
        f"-  Sensitivity (Recall): `{info['sensitivity']:.4f}`\n"
        f"-  Specificity: `{info['specificity']:.4f}`"
        for i, (name, info) in enumerate(top_models)
    ])

    # Afficher les meilleurs modèles
    st.info(f" **Top 3 models (by F1 Score):**\n\n{top_models_info}")

    # ── Sort by F1 for display ─────────────────────────────────────────────
    metrics_df = metrics_df.sort_values("F1 Score", ascending=False).reset_index(drop=True)

    # ── Colour palette: top-3 gold/silver/bronze, rest steel-blue ─────────
    bar_colors = []
    medals = ["#FFD700", "#C0C0C0", "#CD7F32"]
    for i in range(len(metrics_df)):
        bar_colors.append(medals[i] if i < 3 else "#4a90d9")

    fig = go.Figure()
    for metric, base_color in [("Accuracy", "#4a90d9"), ("F1 Score", "#e05252"),
                                ("Sensitivity", "#52b96e"), ("Specificity", "#c47ed4")]:
        if metric not in metrics_df.columns:
            continue
        fig.add_trace(go.Bar(
            x=metrics_df["Model"],
            y=metrics_df[metric],
            name=metric,
            text=[f"{v:.3f}" for v in metrics_df[metric]],
            textposition="outside",
            textfont=dict(size=10, color="black", family="Arial"),
            textangle=-90, cliponaxis=False,
            marker=dict(line=dict(width=0.8, color="black")),
        ))

    _pub_layout(fig,
                title="Model Comparison — All Metrics",
                xlab="Model",
                ylab="Score",
                height=580, width=980)
    fig.update_layout(
        barmode="group",
        xaxis_tickangle=-38,
        yaxis=dict(range=[0, 1.18]),
        margin=dict(l=65, r=30, t=110, b=130),
        legend=dict(
            orientation="h", x=0.5, xanchor="center",
            y=1.0, yanchor="bottom", font=dict(size=12, family="Arial"),
        ),
    )
    return fig

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import os
import streamlit as st


def train_regression_models(X, y, n_splits=5, progress_bar=None, n_jobs=None):

    # Desktop: budget CPU partagé (voir profiler_perf.py)
    if n_jobs is None:
        n_jobs = _N_JOBS

    # ==============================
    # Preprocessing
    # ==============================
    from sklearn.base import clone as _clone
    preprocess = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    n_splits = max(2, min(int(n_splits), len(y)))

    # ==============================
    # Models — paramètres optimisés pour machine locale puissante
    # ==============================
    models = {
        'Ridge': Ridge(alpha=1.0),
        'Lasso': Lasso(alpha=0.01),
        'ElasticNet': ElasticNet(alpha=0.01, l1_ratio=0.5),

        'RandomForest': RandomForestRegressor(
            n_estimators=300,
            max_depth=None,       # pas de plafond → meilleure précision
            n_jobs=n_jobs,
            random_state=1,
        ),

        'HistGradientBoosting': HistGradientBoostingRegressor(
            max_iter=200,
            random_state=1,
        ),

        'LightGBM': LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            n_jobs=n_jobs,
            num_leaves=127,       # plus de feuilles → meilleure capacité
            random_state=1,
        ),
    }

    cv = KFold(n_splits=n_splits, shuffle=True, random_state=1)

    results = {}

    # ==============================
    # Training Loop
    # ==============================
    for i, (name, model) in enumerate(models.items()):

        pipeline = Pipeline([
            ('preprocess', _clone(preprocess)),   # instance neuve par modèle (pas d'état partagé)
            ('model', model)
        ])

        # Cross-validation predictions
        # n_jobs=1 ici : le modèle (RandomForest/LGBM) parallélise déjà en
        # interne via n_jobs=_N_JOBS. Paralléliser les folds EN PLUS créerait
        # la même sur-souscription que pour les modèles de classification
        # (voir la note en tête de fichier).
        try:
            y_pred = cross_val_predict(
                pipeline,
                X,
                y,
                cv=cv,
                n_jobs=1
            )
        except Exception:
            # one failing model must not abort the whole run
            if progress_bar is not None:
                progress_bar.progress((i + 1) / len(models))
            continue

        # Metrics
        r2 = r2_score(y, y_pred)
        mae = mean_absolute_error(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))

        # Fit final model
        pipeline.fit(X, y)

        results[name] = {
            "model": pipeline,
            "r2_score": r2,
            "mae": mae,
            "rmse": rmse,
            "y_true": y,
            "y_pred": y_pred
        }

        if progress_bar is not None:
            progress_bar.progress((i + 1) / len(models))

    return results

def compare_regression_models(model_results):

    data = []

    for name, res in model_results.items():
        data.append({
            "Model": name,
            "R2 Score": res["r2_score"],
            "MAE": res["mae"],
            "RMSE": res["rmse"]
        })

    if not data:
        return go.Figure(), go.Figure()
    df = pd.DataFrame(data).sort_values(by="R2 Score", ascending=False)

    # ==============================
    # Top 3
    # ==============================
    top_info = "\n".join([
        f"{i+1}. {row['Model']} "
        f"(R²: `{row['R2 Score']:.4f}` | "
        f"MAE: `{row['MAE']:.4f}` | "
        f"RMSE: `{row['RMSE']:.4f}`)"
        for i, row in df.head(3).iterrows()
    ])

    st.success(f" **Top 3 Regression Models:**\n\n{top_info}")

    # ==============================
    fig_r2 = px.bar(df, x="Model", y="R2 Score",
                    title="Model Comparison — R² Score", text_auto=".3f")
    fig_rmse = px.bar(df, x="Model", y="RMSE",
                      title="Model Comparison — RMSE", text_auto=".3f")

    _pub_layout(fig_r2,   title="Model Comparison — R² Score", xlab="Model", ylab="R²")
    _pub_layout(fig_rmse, title="Model Comparison — RMSE",     xlab="Model", ylab="RMSE")
    for f in (fig_r2, fig_rmse):
        f.update_traces(textfont=dict(size=13, color="black", family="Arial"),
                        marker_line_width=1.2)
    return fig_r2, fig_rmse

# ─────────────────────────────────────────────────────────────────────────────
# ROC Curves (one-vs-rest, publication-ready)
# ─────────────────────────────────────────────────────────────────────────────
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
import plotly.graph_objects as go


def plot_roc_curves(model_results: dict, top_n: int = 5) -> "go.Figure":
    """
    Plot publication-ready ROC curves for the top_n models (by AUC).
    Supports binary and multi-class (OvR macro-average).

    Parameters
    ----------
    model_results : dict  output of train_models()
    top_n         : int   max models to overlay on the same figure

    Returns
    -------
    plotly Figure
    """
    import plotly.graph_objects as go
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize

    COLORS = px.colors.qualitative.Plotly

    fig = go.Figure()
    # diagonal chance line
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        line=dict(dash='dash', color='gray', width=2),
        name='Chance (AUC = 0.50)',
        showlegend=True
    ))

    # Sort models by best available AUC or F1
    ranked = sorted(
        model_results.items(),
        key=lambda kv: kv[1].get('f1_score', 0),
        reverse=True
    )[:top_n]

    for idx, (model_name, res) in enumerate(ranked):
        probas   = res.get('probas')
        y_true   = res.get('y_true')
        classes  = res.get('class_names', [])
        if probas is None or y_true is None:
            continue
        probas = np.asarray(probas)
        y_true = np.asarray(y_true)
        n_classes = len(classes)
        if probas.ndim != 2 or probas.shape[1] != n_classes or len(np.unique(y_true)) < 2:
            continue
        color = COLORS[idx % len(COLORS)]

        if n_classes == 2:
            # Binary: positive class = column 1
            fpr, tpr, _ = roc_curve(y_true, probas[:, 1])
            roc_auc = auc(fpr, tpr)
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr, mode='lines',
                line=dict(color=color, width=2.5),
                name=f"{model_name} (AUC={roc_auc:.3f})"
            ))
        else:
            # Multi-class: OvR macro-average
            y_bin = label_binarize(y_true, classes=list(range(n_classes)))
            fpr_all, tpr_all = [], []
            for ci in range(n_classes):
                if y_bin[:, ci].sum() == 0:
                    continue
                fpr_i, tpr_i, _ = roc_curve(y_bin[:, ci], probas[:, ci])
                fpr_all.append(fpr_i)
                tpr_all.append(tpr_i)

            if not fpr_all:
                continue

            # Interpolate on common grid for macro average
            import numpy as _np
            mean_fpr = _np.linspace(0, 1, 200)
            mean_tpr = _np.zeros_like(mean_fpr)
            for fpr_i, tpr_i in zip(fpr_all, tpr_all):
                mean_tpr += _np.interp(mean_fpr, fpr_i, tpr_i)
            mean_tpr /= len(fpr_all)
            roc_auc = auc(mean_fpr, mean_tpr)

            fig.add_trace(go.Scatter(
                x=mean_fpr, y=mean_tpr, mode='lines',
                line=dict(color=color, width=2.5),
                name=f"{model_name} (AUC={roc_auc:.3f})"
            ))

    # ── Publication-ready styling ──────────────────────────────────────────
    font_color = "black"
    axis_style = dict(
        title_font=dict(size=18, color=font_color, family="Arial Black"),
        tickfont=dict(size=15, color=font_color, family="Arial"),
        showgrid=True, gridcolor="#e5e5e5", zeroline=False,
        showline=True, linecolor="black", linewidth=2,
        mirror=True
    )
    fig.update_layout(
        title=dict(text="ROC Curves (Cross-validation)",
                   font=dict(size=22, color=font_color, family="Arial Black")),
        xaxis=dict(title="False Positive Rate", range=[0, 1], tickangle=0, **axis_style),
        yaxis=dict(title="True Positive Rate", range=[0, 1], **axis_style),
        legend=dict(font=dict(size=12, color=font_color, family="Arial"),
                    x=0.98, y=0.04, xanchor="right", yanchor="bottom",
                    bgcolor="rgba(255,255,255,0.85)",
                    bordercolor="black", borderwidth=1),
        plot_bgcolor="white",
        paper_bgcolor="white",
        width=700, height=700,
        margin=dict(l=60, r=30, t=60, b=60)
    )
    return fig
