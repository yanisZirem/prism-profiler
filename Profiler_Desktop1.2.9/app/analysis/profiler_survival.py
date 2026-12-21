"""
Software Name: Profiler
Module Name: Features importance
Author: Yanis Zirem
Email : yanis.zirem@yahoo.com / yanis.zirem@univ-lille.fr
Creation Date: 15/01/2025
Last Updated: 05/03/2026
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


from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
import io
from lifelines import CoxPHFitter
import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.pipeline import make_pipeline


def create_cox_pipeline(df):
    # Vérification de la présence de 'Class'
    if 'Class' not in df.columns:
        raise ValueError("The column 'Class' is missing from the dataframe.")

    # Détection automatique des colonnes numériques (hors 'Overall survival' et 'State')
    # ('Class' is always treated as categorical, even if it is numeric-coded,
    #  so it is never passed to both the numeric and categorical branches.)
    _excluded = ['Overall survival', 'State', 'Class']
    num_cols = [col for col in df.select_dtypes(include=['number']).columns if col not in _excluded]

    # Détection des colonnes catégorielles
    cat_cols = [col for col in df.select_dtypes(exclude=['number']).columns
                if col not in _excluded]
    cat_cols.append('Class')  # Assurer que 'Class' est bien inclus


    preprocessor = ColumnTransformer(
        transformers=[
            ('num', MinMaxScaler(), num_cols),
            ('cat', make_pipeline(SimpleImputer(strategy='most_frequent'),
                                OneHotEncoder(drop='first', handle_unknown='ignore')), cat_cols)
        ]
    )
    pipeline = Pipeline(steps=[('preprocessor', preprocessor)])

    return pipeline

def detect_delimiter(file_content, delimiters=(',', ';', '\t', '|')):
    """Détecte automatiquement le délimiteur dans un fichier CSV/TXT.

    The delimiter that occurs most often in the header line wins (the first
    one in ``delimiters`` breaks ties), so that e.g. a ';'-separated header
    containing a decimal comma is not mistaken for a ','-separated one."""
    if isinstance(file_content, bytes):
        file_content = file_content.decode('utf-8', errors='replace')
    first_line = str(file_content).split('\n')[0]  # Lire uniquement la première ligne
    best, best_n = ',', 0
    for delim in delimiters:
        n = first_line.count(delim)
        if n > best_n:
            best, best_n = delim, n
    return best  # Par défaut, utilise la virgule


# Fonction pour détecter la colinéarité
def detect_collinearity(X, threshold=5):
    if X.shape[1] < 2:
        return False
    # VIF must be computed with an intercept column, otherwise uncentered
    # data yields meaningless values.
    Xv = np.column_stack([np.ones(len(X)),
                          X.apply(pd.to_numeric, errors="coerce").values.astype(float)])
    Xv = Xv[~np.isnan(Xv).any(axis=1)]
    if Xv.shape[0] <= Xv.shape[1]:
        return True  # more covariates than observations: perfectly collinear
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            vifs = [variance_inflation_factor(Xv, i) for i in range(1, Xv.shape[1])]
    except np.linalg.LinAlgError:
        return True
    # inf = perfect collinearity; NaN (constant column) is not counted
    return any(v > threshold for v in vifs)  # True si une colinéarité est détectée


def infer_time_unit(survival_times):
    """Infers the time unit based on the median and distribution of survival times."""
    survival_times = pd.to_numeric(pd.Series(survival_times), errors="coerce").dropna()
    max_val = survival_times.max() if len(survival_times) else 0
    if max_val > 365:
        return "days", [30, 90, 180, 365]
    elif max_val > 24:
        return "months", [1, 3, 6, 12]
    else:
        return "years", [0.5, 1, 2, 5]