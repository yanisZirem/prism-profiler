"""
profiler_longitudinal.py
═══════════════════════════════════════════════════════════════════════════════
Longitudinal / repeated-measures omics analysis module for Profiler.

Provides:
  - validate_longitudinal_df()    → check & extract Subject/Time/Class cols
  - plot_trajectory()             → spaghetti + mean trajectory per feature
  - plot_longitudinal_heatmap()   → samples × features heatmap faceted by timepoint
  - delta_features()              → compute Δ (T1−T0) or fold-change between timepoints
  - run_lmm()                     → linear mixed-effects model (statsmodels)
  - run_rm_anova()                → repeated-measures ANOVA (pingouin)
  - volcano_longitudinal()        → volcano of LMM coefficients
  - summarise_longitudinal()      → markdown summary table of significant features
  - render_longitudinal_tab()     → full Streamlit UI sub-tab (called from Profiler.py)

Dependencies (all available in the Profiler conda env):
  pandas, numpy, plotly, scipy, statsmodels, pingouin (optional), streamlit
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import re
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from typing import Optional
from statsmodels.stats.multitest import multipletests

# ─────────────────────────────────────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────────────────────────────────────

SUBJECT_ALIASES = {
    "subject_id", "subjectid", "patient_id", "patientid",
    "subject", "patient", "individual", "animal_id",
    "participant", "participant_id", "sample_id",
}
TIME_ALIASES = {
    "time", "timepoint", "visit", "week", "day",
    "month", "year", "t", "tp", "time_point",
}
NON_FEATURE_COLS = {"Class", "ID", "Subject_ID", "Time", "File", "RT", "Sum"}

# Okabe-Ito colour-blind-safe palette (same as the global Profiler theme)
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
           "#E69F00", "#56B4E9", "#F0E442", "#000000"]
_FONT = "Arial, Helvetica, sans-serif"
_UP, _DOWN, _NS = "#D55E00", "#0072B2", "#999999"


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _find_col(df: pd.DataFrame, aliases: set) -> Optional[str]:
    """Return the first column whose lower-stripped name is in aliases."""
    for c in df.columns:
        if str(c).lower().strip().replace(" ", "_") in aliases:
            return c
    return None


def _sorted_classes(series) -> list:
    """Unique non-null class labels, sorted (mixed types are compared as strings)."""
    u = pd.Series(series).dropna().unique().tolist()
    try:
        return sorted(u)
    except TypeError:
        return sorted(u, key=str)


def _time_key(x):
    """Natural sort key for timepoints (T2 < T10, 2 < 10, dates chronological)."""
    if isinstance(x, (pd.Timestamp, np.datetime64)):
        return (0, float(pd.Timestamp(x).value), "")
    try:
        return (0, float(x), "")
    except (TypeError, ValueError):
        pass
    sx = str(x)
    m = re.search(r"-?\d+(?:\.\d+)?", sx)
    if m:
        return (1, float(m.group()), sx)
    return (2, 0.0, sx)


def _sorted_timepoints(values) -> list:
    """Unique non-null timepoints in natural order."""
    uniq = pd.Series(values).dropna().unique().tolist()
    return sorted(uniq, key=_time_key)


def _sort_by_time(agg: pd.DataFrame, time_col: str) -> pd.DataFrame:
    """Sort a frame by natural timepoint order (groupby sorts strings lexicographically)."""
    rank = {t: i for i, t in enumerate(_sorted_timepoints(agg[time_col]))}
    return (agg.assign(_rk=agg[time_col].map(rank))
               .sort_values("_rk").drop(columns="_rk"))


def _normalize_to_t0(df: pd.DataFrame, feature: str, subject_col: str, time_col: str) -> pd.DataFrame:
    """Divide each subject's values by its own value at the first timepoint.
    Duplicate baseline rows are averaged so the join never duplicates rows."""
    tps = _sorted_timepoints(df[time_col])
    if not tps:
        return df
    base = df[df[time_col] == tps[0]]
    ref = base.groupby(subject_col)[feature].mean().rename("_ref")
    out = df.drop(columns=["_ref"], errors="ignore").join(ref, on=subject_col)
    out[feature] = out[feature] / out["_ref"].replace(0, np.nan)
    return out.drop(columns=["_ref"])


def _style_axes(fig: go.Figure) -> go.Figure:
    """White background, black axis lines, Arial, tick/label font >= 12."""
    fig.update_xaxes(showline=True, linecolor="black", linewidth=1, mirror=False,
                     tickfont=dict(size=12, family=_FONT, color="black"),
                     title_font=dict(size=13, family=_FONT, color="black"))
    fig.update_yaxes(showline=True, linecolor="black", linewidth=1, mirror=False,
                     tickfont=dict(size=12, family=_FONT, color="black"),
                     title_font=dict(size=13, family=_FONT, color="black"))
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(family=_FONT, size=12, color="black"))
    return fig


def validate_longitudinal_df(
    df: pd.DataFrame,
    subject_col: Optional[str] = None,
    time_col: Optional[str] = None,
) -> dict:
    """
    Validate and extract structural columns from a longitudinal DataFrame.

    Returns a dict with keys:
      subject_col, time_col, class_col, feature_cols,
      n_subjects, n_timepoints, timepoints, is_valid, warnings
    """
    result: dict = {
        "subject_col": None, "time_col": None, "class_col": None,
        "feature_cols": [], "n_subjects": 0, "n_timepoints": 0,
        "timepoints": [], "is_valid": False, "warnings": [],
    }

    # Auto-detect if not provided
    sc = subject_col or _find_col(df, SUBJECT_ALIASES)
    tc = time_col   or _find_col(df, TIME_ALIASES)

    if sc is None:
        result["warnings"].append(
            "No Subject_ID column found. Add a column named 'Subject_ID' or 'Patient_ID'."
        )
    if tc is None:
        result["warnings"].append(
            "No Time column found. Add a column named 'Time' or 'Timepoint'."
        )
    if sc is None or tc is None:
        return result

    result["subject_col"] = sc
    result["time_col"]    = tc
    result["class_col"]   = "Class" if "Class" in df.columns else None

    meta_cols  = [c for c in df.columns if str(c).endswith("_meta")]
    excl       = NON_FEATURE_COLS | set(meta_cols) | {sc, tc}
    feat_cols  = [c for c in df.columns
                  if c not in excl and pd.api.types.is_numeric_dtype(df[c])
                  and not pd.api.types.is_bool_dtype(df[c])]

    if len(feat_cols) == 0:
        result["warnings"].append("No numeric feature columns found.")
        return result

    result["feature_cols"]  = feat_cols
    result["n_subjects"]    = df[sc].nunique()
    if result["n_subjects"] < 2:
        result["warnings"].append("Only one subject detected — mixed models and RM-ANOVA need ≥ 2 subjects.")
    result["timepoints"]    = _sorted_timepoints(df[tc])
    result["n_timepoints"]  = len(result["timepoints"])
    result["is_valid"]      = True

    if result["n_timepoints"] < 2:
        result["warnings"].append("Only one timepoint detected — need ≥ 2 for longitudinal analysis.")
        result["is_valid"] = False
    else:
        _g = df.dropna(subset=[sc, tc])
        n_dup = int(_g.duplicated(subset=[sc, tc]).sum())
        if n_dup:
            result["warnings"].append(
                f"{n_dup} duplicated Subject × Time rows: replicates are averaged in Δ and RM-ANOVA.")
        n_tp = _g.groupby(sc)[tc].nunique()
        if (n_tp < result["n_timepoints"]).any():
            result["warnings"].append(
                f"{int((n_tp < result['n_timepoints']).sum())} subject(s) have missing visits: "
                "RM-ANOVA keeps complete subjects only; the LMM uses all available visits.")

    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Plot: trajectory (spaghetti + mean)
# ─────────────────────────────────────────────────────────────────────────────

def plot_trajectory(
    df: pd.DataFrame,
    feature: str,
    subject_col: str,
    time_col: str,
    class_col: Optional[str] = None,
    show_individual: bool = True,
    show_mean: bool = True,
    normalize: bool = False,
) -> go.Figure:
    """
    Spaghetti plot of individual trajectories + group mean ± SD.
    """
    df = df.dropna(subset=[time_col]).copy()
    df[feature] = pd.to_numeric(df[feature], errors="coerce")
    if normalize:
        # Normalize each subject to its own T0 value
        df = _normalize_to_t0(df, feature, subject_col, time_col)
    tp_order = [str(t) for t in _sorted_timepoints(df[time_col])]

    class_list = _sorted_classes(df[class_col]) if class_col else ["All"]
    color_map  = {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(class_list)}

    fig = go.Figure()

    for group in class_list:
        sub = df[df[class_col] == group] if class_col else df
        grp_color = color_map[group]

        if show_individual and len(sub):
            # One trace per class (None-separated polylines): O(1) traces instead of O(subjects)
            rank = {t: i for i, t in enumerate(_sorted_timepoints(sub[time_col]))}
            ss = (sub.assign(_rk=sub[time_col].map(rank))
                     .sort_values([subject_col, "_rk"], kind="mergesort"))
            xs, ys, hov = [], [], []
            for subj, g in ss.groupby(subject_col, sort=False):
                xs.extend(g[time_col].astype(str).tolist() + [None])
                ys.extend(g[feature].tolist() + [None])
                hov.extend([str(subj)] * len(g) + [""])
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines+markers", connectgaps=False,
                line=dict(color=grp_color, width=0.8),
                marker=dict(size=4, color=grp_color),
                opacity=0.35, name=str(group), legendgroup=str(group),
                showlegend=False, customdata=hov,
                hovertemplate=f"<b>%{{customdata}}</b><br>{time_col}: %{{x}}<br>{feature}: %{{y:.3f}}<extra></extra>",
            ))

        if show_mean:
            agg = (sub.groupby(time_col)[feature]
                      .agg(["mean", "std", "count"])
                      .reset_index())
            agg = _sort_by_time(agg, time_col)
            agg["se"] = agg["std"] / np.sqrt(agg["count"])
            fig.add_trace(go.Scatter(
                x=agg[time_col].astype(str), y=agg["mean"],
                mode="lines+markers",
                line=dict(color=grp_color, width=2.5),
                marker=dict(size=9, color=grp_color, line=dict(width=1.5, color="white")),
                error_y=dict(type="data", array=agg["std"].fillna(0).tolist(),
                             visible=True, color=grp_color, thickness=1.5, width=4),
                name=str(group),
                legendgroup=str(group),
                showlegend=True,
                hovertemplate=f"<b>{group}</b><br>{time_col}: %{{x}}<br>Mean: %{{y:.3f}}<br>SD: %{{error_y.array:.3f}}<extra></extra>",
            ))

    ylabel = f"{feature} (fold-change vs T0)" if normalize else feature
    fig.update_layout(
        title=dict(text=f"<b>{feature}</b> — Longitudinal trajectory", font=dict(size=14, family=_FONT)),
        xaxis_title=time_col,
        yaxis_title=ylabel,
        legend=dict(title=dict(text=str(class_col or "")), x=1.02, xanchor="left", y=1, yanchor="top"),
        height=420,
        margin=dict(l=60, r=20, t=60, b=60),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9", zeroline=False,
                     categoryorder="array", categoryarray=tp_order)
    fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9", zeroline=False)
    return _style_axes(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  Plot: multi-feature trajectory overview (small multiples)
# ─────────────────────────────────────────────────────────────────────────────

def plot_multi_trajectory(
    df: pd.DataFrame,
    features: list,
    subject_col: str,
    time_col: str,
    class_col: Optional[str] = None,
    ncols: int = 3,
    normalize: bool = False,
) -> go.Figure:
    """Small-multiples grid of mean trajectories for the top N features."""
    features = list(features)[:12]   # cap at 12 panels
    if not features:
        return go.Figure()
    df = df.dropna(subset=[time_col])
    tp_order = [str(t) for t in _sorted_timepoints(df[time_col])]
    nrows = int(np.ceil(len(features) / ncols))
    fig   = make_subplots(rows=nrows, cols=ncols,
                          subplot_titles=[f"<b>{f}</b>" for f in features],
                          shared_xaxes=False, vertical_spacing=0.14,
                          horizontal_spacing=0.08)

    class_list = _sorted_classes(df[class_col]) if class_col else ["All"]
    color_map  = {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(class_list)}
    shown      = set()

    for idx, feat in enumerate(features):
        r = idx // ncols + 1
        c = idx %  ncols + 1
        cols = [subject_col, time_col, feat] + ([class_col] if class_col else [])
        df2 = df[list(dict.fromkeys(cols))].copy()      # only the needed columns, not the whole frame
        df2[feat] = pd.to_numeric(df2[feat], errors="coerce")

        if normalize:
            df2 = _normalize_to_t0(df2, feat, subject_col, time_col)

        for group in class_list:
            sub = df2[df2[class_col] == group] if class_col else df2
            agg = (sub.groupby(time_col)[feat]
                      .agg(["mean", "std"]).reset_index())
            agg = _sort_by_time(agg, time_col)
            show_leg = group not in shown
            shown.add(group)
            fig.add_trace(go.Scatter(
                x=agg[time_col].astype(str), y=agg["mean"],
                mode="lines+markers",
                line=dict(color=color_map[group], width=2),
                marker=dict(size=6, color=color_map[group]),
                name=str(group), legendgroup=str(group),
                showlegend=show_leg,
                error_y=dict(type="data", array=agg["std"].fillna(0).tolist(),
                             visible=True, color=color_map[group], thickness=1, width=3),
            ), row=r, col=c)

    fig.update_layout(
        height=300 * nrows,
        legend=dict(title=dict(text=str(class_col or "")), x=1.02, xanchor="left", y=1, yanchor="top"),
        margin=dict(l=50, r=20, t=70, b=50),
    )
    fig.update_annotations(font=dict(size=13, family=_FONT, color="black"))
    for ax in fig.layout:
        if ax.startswith("xaxis") or ax.startswith("yaxis"):
            fig.layout[ax].update(showgrid=True, gridcolor="#f1f5f9", zeroline=False)
        if ax.startswith("xaxis"):
            fig.layout[ax].update(categoryorder="array", categoryarray=tp_order)
    return _style_axes(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  Delta (fold-change / difference between timepoints)
# ─────────────────────────────────────────────────────────────────────────────

def delta_features(
    df: pd.DataFrame,
    feature_cols: list,
    subject_col: str,
    time_col: str,
    t0,
    t1,
    method: str = "difference",   # "difference" | "log2fc" | "pct_change"
) -> pd.DataFrame:
    """
    Compute per-subject delta between two timepoints.
    Returns a wide DataFrame: one row per subject, cols = δ(features).
    """
    fcols = list(feature_cols)
    num = df[[subject_col, time_col] + fcols].copy()
    num[fcols] = num[fcols].apply(pd.to_numeric, errors="coerce")
    # One row per subject (duplicate measurements at a timepoint are averaged)
    sub0 = num[num[time_col] == t0].groupby(subject_col)[fcols].mean()
    sub1 = num[num[time_col] == t1].groupby(subject_col)[fcols].mean()
    common = sub0.index.intersection(sub1.index)
    sub0, sub1 = sub0.loc[common], sub1.loc[common]

    if method == "log2fc":
        # Zeros (common in MS intensities) get a per-feature pseudo-count = half the
        # smallest positive value, instead of 1e-9 which produced ±30 artefacts.
        pos = pd.concat([sub0, sub1]).where(lambda x: x > 0)
        eps = (pos.min() / 2).fillna(1.0)
        a0 = sub0.where(sub0 > 0, eps, axis=1) if len(sub0) else sub0
        a1 = sub1.where(sub1 > 0, eps, axis=1) if len(sub1) else sub1
        delta = np.log2(a1 / a0)
        # negative values (e.g. centred data) have no defined fold change
        delta = delta.where((sub0 >= 0) & (sub1 >= 0))
    elif method == "pct_change":
        delta = (sub1 - sub0) / sub0.abs().replace(0, np.nan) * 100
    else:
        delta = sub1 - sub0

    delta.columns = [f"Δ_{c}" for c in delta.columns]
    # Attach Class if present
    if "Class" in df.columns:
        cls = df[df[time_col] == t0].groupby(subject_col)["Class"].first()
        delta = delta.join(cls.reindex(common).rename("Class"))
    delta.index.name = subject_col
    return delta.reset_index()


# ─────────────────────────────────────────────────────────────────────────────
#  Statistical models
# ─────────────────────────────────────────────────────────────────────────────

def _joint_wald_p(mdf, keys: list) -> float:
    """Joint Wald p-value for a set of fixed-effect terms (one term -> its own p-value).
    Falls back to a Bonferroni-adjusted minimum p when the joint test fails."""
    if len(keys) == 1:
        return float(mdf.pvalues[keys[0]])
    try:
        names = list(mdf.params.index)[:int(getattr(mdf, "k_fe", len(mdf.params)))]
        R = np.zeros((len(keys), len(names)))
        for i, k in enumerate(keys):
            R[i, names.index(k)] = 1.0
        return float(mdf.wald_test(R, scalar=True).pvalue)
    except Exception:
        return float(min(1.0, float(np.min(mdf.pvalues[keys])) * len(keys)))


def run_lmm(
    df: pd.DataFrame,
    feature_cols: list,
    subject_col: str,
    time_col: str,
    class_col: Optional[str] = None,
    max_features: int = 500,
) -> pd.DataFrame:
    """
    Fit a Linear Mixed-Effects Model for each feature:
        feature ~ Time [+ Class] + (1 | Subject_ID)

    Returns a results DataFrame with columns:
        feature, coef_Time, se_Time, pval_Time,
        coef_Class (if class_col), pval_Class (if class_col),
        pval_interaction (if class_col), padj_* (BH), converged, n_obs

    With a class term, coef_Time / pval_Time are the class-averaged slope (not the
    reference-class slope); pval_interaction tests whether slopes differ between classes.
    """
    try:
        import statsmodels.formula.api as smf
        from statsmodels.stats.multitest import multipletests
    except ImportError:
        st.error("statsmodels is required for LMM. Install with: pip install statsmodels")
        return pd.DataFrame()

    df = df.copy()
    # Ensure time is numeric if possible (non-numeric labels / dates -> chronological rank)
    _tnum = None
    if not pd.api.types.is_datetime64_any_dtype(df[time_col]):
        try:
            _tnum = pd.to_numeric(df[time_col])
        except Exception:
            _tnum = None
    if _tnum is not None:
        df[time_col] = _tnum
    else:
        _rank = {t: i for i, t in enumerate(_sorted_timepoints(df[time_col]))}
        df[time_col] = df[time_col].map(_rank)

    features = list(feature_cols)[:max_features]
    if not features:
        return pd.DataFrame()
    use_class = bool(class_col) and df[class_col].nunique() >= 2
    rows = []
    progress = st.progress(0, text="Fitting linear mixed models…")

    for k, feat in enumerate(features):
        if k % 5 == 0 or k == len(features) - 1:
            progress.progress((k + 1) / len(features),
                              text=f"LMM: {feat} ({k+1}/{len(features)})")
        row = {"feature": feat, "coef_Time": np.nan, "se_Time": np.nan,
               "pval_Time": np.nan, "converged": False}
        try:
            cols = [subject_col, time_col, feat] + ([class_col] if use_class else [])
            sub = df[cols].copy()
            sub[feat] = pd.to_numeric(sub[feat], errors="coerce")
            sub = sub.dropna()
            sub = sub.rename(columns={feat: "_y", subject_col: "_subj",
                                      time_col: "_t"})
            if (len(sub) < 3 or sub["_subj"].nunique() < 2 or sub["_t"].nunique() < 2
                    or sub["_y"].nunique() < 2):
                rows.append(row)          # constant / too sparse feature -> NaN, not a crash
                continue
            feat_class = False
            if use_class:
                sub = sub.rename(columns={class_col: "_cls"})
                feat_class = sub["_cls"].nunique() >= 2
            formula = "_y ~ _t + C(_cls) + _t:C(_cls)" if feat_class else "_y ~ _t"
            row["n_obs"] = int(len(sub))

            mdf = None
            for _meth in ("lbfgs", "powell"):
                try:
                    cand = smf.mixedlm(formula, sub, groups=sub["_subj"]).fit(
                        method=_meth, warn_convergence=False)
                except Exception:
                    continue
                if mdf is None:
                    mdf = cand
                if getattr(cand, "converged", True):
                    mdf = cand
                    break
            if mdf is None:
                rows.append(row)
                continue
            row["converged"] = bool(getattr(mdf, "converged", True))

            # Time coefficient. With a Class interaction the raw "_t" term is the slope of
            # the *reference* class only; report the class-averaged slope instead.
            names = list(mdf.params.index)
            cls_keys = [n for n in names if n.startswith("C(_cls)") and ":" not in n]
            inter_keys = [n for n in names if n.startswith("_t:") or n.endswith(":_t")]
            coef = float(mdf.params["_t"]); se = float(mdf.bse["_t"]); pv = float(mdf.pvalues["_t"])
            if feat_class and inter_keys:
                try:
                    fe = names[:int(mdf.k_fe)]      # fixed effects only (no variance params)
                    R = np.zeros((1, len(fe)))
                    R[0, fe.index("_t")] = 1.0
                    for n in inter_keys:
                        R[0, fe.index(n)] = 1.0 / (len(inter_keys) + 1)
                    tt = mdf.t_test(R)
                    coef = float(np.asarray(tt.effect).ravel()[0])
                    se = float(np.asarray(tt.sd).ravel()[0])
                    pv = float(np.asarray(tt.pvalue).ravel()[0])
                except Exception:
                    pass
            row["coef_Time"], row["se_Time"], row["pval_Time"] = round(coef, 6), round(se, 6), pv
            if feat_class:
                if cls_keys:
                    row["coef_Class"] = round(float(mdf.params[cls_keys[0]]), 6)
                    row["pval_Class"] = _joint_wald_p(mdf, cls_keys)
                if inter_keys:
                    row["pval_interaction"] = _joint_wald_p(mdf, inter_keys)
            rows.append(row)
        except Exception:
            rows.append(row)

    progress.empty()
    if not rows:
        return pd.DataFrame()

    res = pd.DataFrame(rows)
    # BH on the full-precision p-values of each family (NaN p-values excluded)
    for _pc, _ac in (("pval_Time", "padj_Time"), ("pval_Class", "padj_Class"),
                     ("pval_interaction", "padj_interaction")):
        if _pc in res.columns:
            _v = res[_pc].notna()
            res[_ac] = np.nan
            if _v.any():
                res.loc[_v, _ac] = multipletests(res.loc[_v, _pc], method="fdr_bh")[1]
    return res.sort_values("pval_Time", na_position="last").reset_index(drop=True)


def _rm_anova_np(wide: pd.DataFrame) -> dict:
    """One-way repeated-measures ANOVA on a complete subjects x timepoints matrix,
    with Greenhouse-Geisser correction (numpy/scipy; used when pingouin is absent)."""
    from scipy import stats
    Y = wide.to_numpy(dtype=float)
    n, k = Y.shape
    if n < 2 or k < 2:
        raise ValueError("need >= 2 subjects and >= 2 timepoints")
    gm = Y.mean()
    ss_t = n * ((Y.mean(axis=0) - gm) ** 2).sum()
    ss_s = k * ((Y.mean(axis=1) - gm) ** 2).sum()
    ss_tot = ((Y - gm) ** 2).sum()
    ss_e = ss_tot - ss_t - ss_s
    d1, d2 = k - 1, (n - 1) * (k - 1)
    if ss_e <= 1e-12 * max(ss_tot, 1e-300):
        raise ValueError("no residual variance")
    F = (ss_t / d1) / (ss_e / d2)
    p_unc = float(stats.f.sf(F, d1, d2))
    if k > 2:
        S = np.cov(Y, rowvar=False)
        Sc = S - S.mean(axis=0, keepdims=True) - S.mean(axis=1, keepdims=True) + S.mean()
        eps = float(np.trace(Sc) ** 2 / (d1 * (Sc ** 2).sum()))
        eps = min(1.0, max(eps, 1.0 / d1))
    else:
        eps = 1.0
    p_gg = float(stats.f.sf(F, d1 * eps, d2 * eps))
    return {"F": float(F), "ddof1": d1, "ddof2": d2, "p_unc": p_unc,
            "p_GG": p_gg, "eta_sq": float(ss_t / (ss_t + ss_s + ss_e))}


def run_rm_anova(
    df: pd.DataFrame,
    feature_cols: list,
    subject_col: str,
    time_col: str,
    max_features: int = 200,
) -> pd.DataFrame:
    """
    Repeated-measures ANOVA for each feature (pingouin when installed, otherwise a
    built-in numpy implementation). Only subjects measured at every timepoint are
    used; replicate measurements at a timepoint are averaged.
    Returns feature, F, ddof1, ddof2, p_unc, p_GG, eta_sq, padj (BH on p_GG).
    """
    try:
        import pingouin as pg
    except ImportError:
        pg = None

    features = list(feature_cols)[:max_features]
    if not features:
        return pd.DataFrame()
    rows = []
    progress = st.progress(0, text="Repeated-measures ANOVA…")
    d0 = df.dropna(subset=[subject_col, time_col])
    tp_rank = {t: i for i, t in enumerate(_sorted_timepoints(d0[time_col]))}

    for k, feat in enumerate(features):
        if k % 5 == 0 or k == len(features) - 1:
            progress.progress((k + 1) / len(features),
                              text=f"RM-ANOVA: {feat} ({k+1}/{len(features)})")
        try:
            sub = d0[[subject_col, time_col, feat]].copy()
            sub[feat] = pd.to_numeric(sub[feat], errors="coerce")
            sub = sub.dropna()
            # balanced design: average replicates, keep subjects present at every timepoint
            wide = sub.groupby([subject_col, time_col])[feat].mean().unstack(time_col)
            wide = wide.reindex(columns=sorted(wide.columns, key=lambda t: tp_rank.get(t, 0)))
            wide = wide.dropna()
            if wide.shape[0] < 2 or wide.shape[1] < 2:
                raise ValueError("not enough complete subjects")
            if pg is not None:
                long = wide.reset_index().melt(id_vars=subject_col, var_name=time_col, value_name=feat)
                aov = pg.rm_anova(data=long, dv=feat, within=time_col,
                                  subject=subject_col, correction=True, detailed=False)
                r = aov.iloc[0]
                p_unc = r.get("p-unc", np.nan)
                p_gg = r.get("p-GG-corr", np.nan)
                if pd.isna(p_gg):
                    p_gg = p_unc
                rows.append({"feature": feat, "F": float(r.get("F", np.nan)),
                             "ddof1": r.get("ddof1", np.nan), "ddof2": r.get("ddof2", np.nan),
                             "p_unc": float(p_unc), "p_GG": float(p_gg),
                             "eta_sq": float(r.get("ng2", np.nan))})
            else:
                out = _rm_anova_np(wide)
                out["feature"] = feat
                rows.append(out)
        except Exception:
            rows.append({"feature": feat, "F": np.nan, "p_unc": np.nan, "p_GG": np.nan})

    progress.empty()
    if not rows:
        return pd.DataFrame()

    res = pd.DataFrame(rows)
    res["padj"] = np.nan
    valid = res["p_GG"].notna()
    if valid.any():
        res.loc[valid, "padj"] = multipletests(res.loc[valid, "p_GG"], method="fdr_bh")[1]
    for c, nd in (("F", 4), ("eta_sq", 4)):
        if c in res.columns:
            res[c] = res[c].round(nd)
    return res.sort_values("p_GG", na_position="last").reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Volcano of LMM results
# ─────────────────────────────────────────────────────────────────────────────

def volcano_longitudinal(
    results: pd.DataFrame,
    coef_col: str = "coef_Time",
    pval_col: str = "padj_Time",
    pval_thr: float = 0.05,
    coef_thr: float = 0.0,
    top_n: int = 15,
) -> go.Figure:
    """Volcano plot of LMM / RM-ANOVA results."""
    df = results.copy()
    if pval_col not in df.columns or coef_col not in df.columns:
        return go.Figure()
    df = df.dropna(subset=[pval_col, coef_col]).copy()      # NaN fits cannot be plotted
    pv = df[pval_col].astype(float)
    df["-log10p"] = -np.log10(pv.clip(lower=1e-300))
    df["sig"] = (pv < pval_thr) & (df[coef_col].abs() > coef_thr)
    df["grp"] = np.where(df["sig"], np.where(df[coef_col] > 0, "up", "down"), "ns")

    fig = go.Figure()
    for grp, color, label in [("ns", _NS, "NS"), ("up", _UP, "↑ over time"), ("down", _DOWN, "↓ over time")]:
        sub = df[df["grp"] == grp]
        fig.add_trace(go.Scatter(
            x=sub[coef_col], y=sub["-log10p"],
            mode="markers",
            marker=dict(color=color, size=7, opacity=0.8,
                        line=dict(width=0.4, color="white")),
            name=label,
            hovertemplate="<b>%{customdata}</b><br>Coef: %{x:.4f}<br>-log10(padj): %{y:.2f}<extra></extra>",
            customdata=sub["feature"],
        ))

    # Label top features
    top = df[df["sig"]].nsmallest(top_n, pval_col)
    for _, row in top.iterrows():
        fig.add_annotation(
            x=row[coef_col], y=row["-log10p"],
            text=f"<b>{row['feature']}</b>",
            showarrow=True, arrowhead=2, arrowsize=0.8,
            arrowcolor="#475569", ax=25, ay=-18,
            font=dict(size=12, color="black", family=_FONT),
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="#cbd5e1", borderwidth=0.5,
        )

    fig.add_hline(y=-np.log10(pval_thr), line=dict(color="#E69F00", width=1.2, dash="dash"))
    fig.update_layout(
        title=dict(text="<b>Longitudinal Volcano Plot</b> — Feature significance over time",
                   font=dict(size=14, family=_FONT)),
        xaxis_title=f"Coefficient ({coef_col})",
        yaxis_title="-log₁₀(adjusted p-value)",
        height=480,
        legend=dict(x=1.02, xanchor="left", y=1, yanchor="top"),
        margin=dict(l=70, r=20, t=60, b=60),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9", zeroline=True, zerolinecolor="#999999")
    fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9")
    return _style_axes(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  Longitudinal heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_longitudinal_heatmap(
    df: pd.DataFrame,
    feature_cols: list,
    subject_col: str,
    time_col: str,
    top_n: int = 40,
    sort_by_variance: bool = True,
) -> go.Figure:
    """
    Heatmap: features (rows) × subjects@timepoints (cols), faceted by timepoint.
    """
    feature_cols = list(feature_cols)
    df = df.dropna(subset=[time_col])
    timepoints = _sorted_timepoints(df[time_col])
    ncols = len(timepoints)
    if ncols == 0 or not feature_cols:
        return go.Figure()
    num = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    if sort_by_variance:
        # the top_n most variable features (not simply the first top_n columns)
        feats = num.var().fillna(0).sort_values(ascending=False).head(top_n).index.tolist()
    else:
        feats = feature_cols[:top_n]
    if not feats:
        return go.Figure()
    fig   = make_subplots(
        rows=1, cols=ncols,
        subplot_titles=[f"<b>{t}</b>" for t in timepoints],
        shared_yaxes=True, horizontal_spacing=0.02,
    )

    # Z-score across all timepoints for a consistent colour scale
    wide = num[feats]
    mu, sd = wide.mean(), wide.std().replace(0, 1).fillna(1)
    z = ((wide - mu) / sd)
    z[subject_col] = df[subject_col].values
    z[time_col] = df[time_col].values
    # same subject order in every facet so a missing visit shows as an empty column
    subj_order = list(dict.fromkeys(df[subject_col].dropna().tolist()))
    subj_lbl = [str(x) for x in subj_order]

    for ci, tp in enumerate(timepoints, start=1):
        zt = (z[z[time_col] == tp].drop(columns=time_col)
                .groupby(subject_col)[feats].mean()        # replicates averaged
                .reindex(subj_order))
        fig.add_trace(go.Heatmap(
            z=zt.T.values, x=subj_lbl, y=feats,
            colorscale="RdBu_r",
            zmin=-3, zmax=3,
            showscale=(ci == ncols),
            colorbar=dict(title="Z-score", thickness=10, len=0.6),
            hovertemplate="Feature: %{y}<br>Subject: %{x}<br>Z-score: %{z:.2f}<extra></extra>",
        ), row=1, col=ci)

    fig.update_layout(
        title=dict(text="<b>Longitudinal Heatmap</b> — Z-scored features by timepoint",
                   font=dict(size=14, family=_FONT)),
        height=max(350, 18 * len(feats) + 120),
        margin=dict(l=120, r=60, t=80, b=60),
    )
    fig.update_annotations(font=dict(size=13, family=_FONT, color="black"))
    fig.update_yaxes(autorange="reversed")
    return _style_axes(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  Summary table
# ─────────────────────────────────────────────────────────────────────────────

def summarise_longitudinal(
    results: pd.DataFrame,
    method: str = "LMM",
    pval_col: str = "padj_Time",
    coef_col: str = "coef_Time",
    pval_thr: float = 0.05,
) -> pd.DataFrame:
    """Return a filtered + formatted summary of significant features."""
    df = results.copy()
    if pval_col not in df.columns:
        return df
    sig = df[df[pval_col] < pval_thr].copy()
    if coef_col in sig.columns:
        sig["direction"] = np.select(
            [sig[coef_col] > 0, sig[coef_col] < 0],
            ["↑ increasing", "↓ decreasing"], default="–")
    if "method" in sig.columns:
        sig = sig.drop(columns="method")
    sig.insert(0, "method", method)
    return sig.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Main Streamlit UI
# ─────────────────────────────────────────────────────────────────────────────

def render_longitudinal_tab(df: pd.DataFrame) -> None:
    """
    Full Streamlit UI for longitudinal omics analysis.
    Called inside a `with tab:` block in Profiler.py.
    """
    # ── Header ──────────────────────────────────────────────────────────────
    st.markdown("""
<div style='background:linear-gradient(135deg,#fffbeb,#fef3c7);border-left:4px solid #d97706;
border-radius:8px;padding:10px 16px;margin-bottom:14px;'>
<span style='color:#92400e;font-size:0.82rem;font-weight:700;'></span>
Linear mixed-effects models (LMM) and repeated-measures ANOVA are available. 
Standard cross-sectional ML models (Supervised ML tab) treat each row independently.</span>
</div>
""", unsafe_allow_html=True)

    if df is None:
        st.info(" No data loaded. Load a longitudinal dataset from **Step 5** in the sidebar.")
        return

    # ── Detect structure ────────────────────────────────────────────────────
    sc = st.session_state.get("long_subj_col_confirmed")
    tc = st.session_state.get("long_time_col_confirmed")
    info = validate_longitudinal_df(df, sc, tc)

    if info["warnings"]:
        for w in info["warnings"]:
            st.warning(w)
    if not info["is_valid"]:
        st.error("Cannot run longitudinal analysis — check the warnings above.")
        return

    # results cached in session_state are tied to the dataset they were computed on
    _sig = (df.shape, str(info["subject_col"]), str(info["time_col"]),
            tuple(map(str, info["feature_cols"][:5])), tuple(map(str, info["feature_cols"][-5:])))
    for _rk in ("lmm_results", "rm_anova_results"):
        if st.session_state.get(_rk + "_sig") not in (None, _sig):
            st.session_state.pop(_rk, None)
            st.session_state.pop(_rk + "_sig", None)

    subject_col  = info["subject_col"]
    time_col     = info["time_col"]
    class_col    = info["class_col"]
    feature_cols = info["feature_cols"]
    timepoints   = info["timepoints"]

    # ── Dataset summary card ─────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Subjects",    info["n_subjects"])
    c2.metric("Timepoints",  info["n_timepoints"])
    c3.metric("Features",    len(feature_cols))
    c4.metric("Groups",      df[class_col].nunique() if class_col else "—")
    st.markdown("---")

    # ── Sub-tabs ─────────────────────────────────────────────────────────────
    tab_traj, tab_delta, tab_lmm, tab_rmanova, tab_heatmap = st.tabs([
        " Trajectories",
        "Δ Delta Analysis",
        " Linear Mixed Model",
        " RM-ANOVA",
        " Heatmap",
    ])

    # ════════════════════════════════════════════════════════════════════════
    # TAB 1 — TRAJECTORIES
    # ════════════════════════════════════════════════════════════════════════
    with tab_traj:
        st.markdown("#### Individual trajectories + group mean ± SD")
        col_a, col_b, col_c = st.columns([3, 1, 1])
        with col_a:
            selected_feat = st.selectbox(
                "Feature to plot",
                feature_cols,
                key="long_traj_feat",
                help="Choose one feature to visualise its trajectory over time."
            )
        with col_b:
            show_ind = st.checkbox("Show individuals", value=True, key="long_show_ind")
        with col_c:
            normalize = st.checkbox("Normalize to T0", value=False, key="long_norm_t0",
                                    help="Divide each subject's value by its T0 value (fold-change).")

        fig = plot_trajectory(
            df, selected_feat, subject_col, time_col,
            class_col=class_col,
            show_individual=show_ind,
            show_mean=True,
            normalize=normalize,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Multi-feature overview (top 12 by variance)")
        col_m1, col_m2 = st.columns([2, 1])
        with col_m1:
            n_top = st.slider("Number of features to show", 3, 12, 6, key="long_multi_n")
        with col_m2:
            norm_multi = st.checkbox("Normalize to T0", key="long_norm_multi")

        variances   = df[feature_cols].var().sort_values(ascending=False)
        top_feats   = variances.head(n_top).index.tolist()
        fig_multi   = plot_multi_trajectory(
            df, top_feats, subject_col, time_col,
            class_col=class_col, normalize=norm_multi,
        )
        st.plotly_chart(fig_multi, use_container_width=True)

    # ════════════════════════════════════════════════════════════════════════
    # TAB 2 — DELTA ANALYSIS
    # ════════════════════════════════════════════════════════════════════════
    with tab_delta:
        st.markdown("#### Δ between two timepoints")
        st.caption(
            "Compute per-subject change between a reference and a target timepoint. "
            "The resulting Δ-matrix can then be analysed with standard ML."
        )
        col_t0, col_t1, col_meth = st.columns(3)
        with col_t0:
            tp_ref = st.selectbox("Reference timepoint (T0)",
                                  timepoints, index=0, key="long_tp_ref")
        with col_t1:
            tp_tgt = st.selectbox("Target timepoint (T1)",
                                  timepoints, index=min(1, len(timepoints)-1), key="long_tp_tgt")
        with col_meth:
            delta_method = st.selectbox(
                "Method",
                ["difference", "log2fc", "pct_change"],
                key="long_delta_meth",
                help="difference = T1−T0 · log2fc = log₂(T1/T0) · pct_change = (T1−T0)/|T0| × 100"
            )

        if tp_ref == tp_tgt:
            st.warning("Reference and target timepoints must be different.")
        else:
            df_delta = delta_features(
                df, feature_cols, subject_col, time_col,
                t0=tp_ref, t1=tp_tgt, method=delta_method
            )
            st.success(f"Δ matrix: {df_delta.shape[0]} subjects × "
                       f"{len([c for c in df_delta.columns if str(c).startswith('Δ_')])} features")
            st.dataframe(df_delta.head(10), use_container_width=True)

            # Quick bar chart: top changing features
            delta_feats = [c for c in df_delta.columns if c.startswith("Δ_")]
            means   = df_delta[delta_feats].mean().dropna().sort_values(key=abs, ascending=False)
            top10   = means.head(10)
            fig_bar = go.Figure(go.Bar(
                x=top10.values, y=top10.index,
                orientation="h",
                marker_color=[_UP if v > 0 else _DOWN for v in top10.values],
            ))
            fig_bar.update_layout(
                title=f"<b>Top 10 features by mean Δ</b> ({tp_ref} → {tp_tgt})",
                xaxis_title=f"Mean Δ ({delta_method})",
                yaxis=dict(autorange="reversed"),
                height=400, margin=dict(l=160, r=20, t=60, b=50),
            )
            _style_axes(fig_bar)
            st.plotly_chart(fig_bar, use_container_width=True)

            # Download Δ matrix
            csv_buf = df_delta.to_csv(index=False).encode()
            st.download_button(
                " Download Δ matrix (CSV)",
                csv_buf,
                file_name=f"delta_{tp_ref}_vs_{tp_tgt}.csv",
                mime="text/csv",
                key="dl_delta_csv",
            )
            st.info(
                " **Tip:** Load the Δ matrix into Profiler's **Supervised ML** tab "
                "to classify responders vs non-responders based on their change over time."
            )

    # ════════════════════════════════════════════════════════════════════════
    # TAB 3 — LINEAR MIXED MODEL
    # ════════════════════════════════════════════════════════════════════════
    with tab_lmm:
        st.markdown("#### Linear Mixed-Effects Model")
        st.markdown(
            "Model: `feature ~ Time [+ Class + Time×Class] + (1 | Subject_ID)`  \n"
            "Tests whether each feature changes significantly over time, "
            "controlling for repeated measures within subjects."
        )

        col_lm1, col_lm2, col_lm3 = st.columns(3)
        with col_lm1:
            _lmm_min = min(10, len(feature_cols))
            _lmm_step = max(1, min(10, len(feature_cols) // 2))
            lmm_max = st.number_input(
                "Max features to test",
                min_value=_lmm_min,
                max_value=len(feature_cols),
                value=min(200, len(feature_cols)),
                step=_lmm_step,
                key="lmm_max_feat",
                help="LMM is slow for large feature sets — limit to the most variable."
            )
        with col_lm2:
            lmm_padj = st.number_input(
                "Adj. p-value threshold", min_value=0.001, max_value=0.5,
                value=0.05, step=0.01, key="lmm_padj",
                format="%.3f"
            )
        with col_lm3:
            lmm_use_class = st.checkbox(
                "Include group effect", value=bool(class_col),
                key="lmm_use_class",
                help="Add Class + Time×Class interaction term."
            )

        # Pre-filter to most variable features
        var_order = df[feature_cols].var().sort_values(ascending=False)
        top_feats = var_order.head(lmm_max).index.tolist()
        st.caption(f"Testing top {len(top_feats)} features by variance.")

        if st.button(" Run LMM", key="run_lmm_btn", type="primary", use_container_width=True):
            with st.spinner("Fitting LMM (this may take a minute for large datasets)…"):
                lmm_res = run_lmm(
                    df, top_feats, subject_col, time_col,
                    class_col=class_col if lmm_use_class else None,
                    max_features=lmm_max,
                )
                st.session_state["lmm_results"] = lmm_res
                st.session_state["lmm_results_sig"] = _sig

        if "lmm_results" in st.session_state and st.session_state["lmm_results"] is not None:
            lmm_res = st.session_state["lmm_results"]
            if lmm_res is None or lmm_res.empty:
                st.warning("The LMM returned no result (check subjects / timepoints).")
                lmm_res = pd.DataFrame({"feature": [], "pval_Time": [], "padj_Time": []})
            _pc = "padj_Time" if "padj_Time" in lmm_res.columns else "pval_Time"
            sig = lmm_res[lmm_res[_pc] < lmm_padj]
            if "converged" in lmm_res.columns and (~lmm_res["converged"].astype(bool)).any():
                st.caption(f"{int((~lmm_res['converged'].astype(bool)).sum())} model(s) did not converge "
                           "(see the 'converged' column); interpret those p-values with caution.")
            st.success(
                f"**{len(sig)}** significant features (adj. p < {lmm_padj}) "
                f"out of {len(lmm_res)} tested."
            )

            col_res1, col_res2 = st.columns([3, 2])
            with col_res1:
                st.dataframe(lmm_res.head(30), use_container_width=True)
            with col_res2:
                if "coef_Time" in lmm_res.columns and "padj_Time" in lmm_res.columns:
                    fig_v = volcano_longitudinal(lmm_res, pval_thr=lmm_padj)
                    st.plotly_chart(fig_v, use_container_width=True)

            # Trajectory of top significant feature
            if len(sig) > 0:
                top_sig = sig.iloc[0]["feature"]
                st.markdown(f"**Trajectory of top hit: `{top_sig}`**")
                st.plotly_chart(
                    plot_trajectory(df, top_sig, subject_col, time_col, class_col),
                    use_container_width=True
                )

            # Download
            st.download_button(
                " Download LMM results (CSV)",
                lmm_res.to_csv(index=False).encode(),
                file_name="lmm_longitudinal_results.csv",
                mime="text/csv",
                key="dl_lmm_csv",
            )

    # ════════════════════════════════════════════════════════════════════════
    # TAB 4 — RM-ANOVA
    # ════════════════════════════════════════════════════════════════════════
    with tab_rmanova:
        st.markdown("#### Repeated-Measures ANOVA")
        st.markdown(
            "One-way within-subjects ANOVA with Greenhouse-Geisser correction. "
            "Tests whether each feature differs across timepoints. "
            "Only subjects measured at every timepoint are used. Uses **pingouin** when installed, "
            "otherwise a built-in implementation."
        )

        col_ra1, col_ra2 = st.columns(2)
        with col_ra1:
            _rm_min = min(10, len(feature_cols))
            _rm_step = max(1, min(10, len(feature_cols) // 2))
            rm_max = st.number_input(
                "Max features to test",
                min_value=_rm_min,
                max_value=len(feature_cols),
                value=min(200, len(feature_cols)),
                step=_rm_step,
                key="rma_max_feat",
            )
        with col_ra2:
            rm_padj = st.number_input(
                "Adj. p-value threshold", min_value=0.001, max_value=0.5,
                value=0.05, step=0.01, key="rma_padj", format="%.3f"
            )

        var_order2 = df[feature_cols].var().sort_values(ascending=False)
        top_feats2 = var_order2.head(rm_max).index.tolist()

        if st.button(" Run RM-ANOVA", key="run_rmanova_btn", type="primary", use_container_width=True):
            with st.spinner("Running repeated-measures ANOVA…"):
                rm_res = run_rm_anova(df, top_feats2, subject_col, time_col, max_features=rm_max)
                st.session_state["rm_anova_results"] = rm_res
                st.session_state["rm_anova_results_sig"] = _sig

        if "rm_anova_results" in st.session_state and st.session_state["rm_anova_results"] is not None:
            rm_res = st.session_state["rm_anova_results"]
            if rm_res is None or rm_res.empty or "p_GG" not in rm_res.columns:
                st.warning("RM-ANOVA returned no result (need ≥ 2 subjects measured at every timepoint).")
                rm_res = pd.DataFrame({"feature": [], "F": [], "p_GG": [], "padj": []})
            padj_col = "padj" if "padj" in rm_res.columns else "p_GG"
            sig_rm   = rm_res[rm_res[padj_col] < rm_padj]
            st.success(
                f"**{len(sig_rm)}** significant features (adj. p < {rm_padj}) "
                f"out of {len(rm_res)} tested."
            )
            st.dataframe(rm_res.head(30), use_container_width=True)

            # F-value barplot of top 15
            if "F" in rm_res.columns:
                top15  = rm_res.head(15)
                fig_f  = go.Figure(go.Bar(
                    x=top15["F"], y=top15["feature"],
                    orientation="h",
                    marker_color=[_DOWN if p < rm_padj else _NS
                                  for p in top15[padj_col]],
                    text=top15[padj_col].round(4).astype(str),
                    textposition="outside",
                ))
                fig_f.update_layout(
                    title="<b>Top 15 features — F-statistic (RM-ANOVA)</b>",
                    xaxis_title="F-statistic",
                    yaxis=dict(autorange="reversed"),
                    height=420, margin=dict(l=160, r=80, t=60, b=50),
                )
                _style_axes(fig_f)
                st.plotly_chart(fig_f, use_container_width=True)

            st.download_button(
                " Download RM-ANOVA results (CSV)",
                rm_res.to_csv(index=False).encode(),
                file_name="rmanova_longitudinal_results.csv",
                mime="text/csv",
                key="dl_rmanova_csv",
            )

    # ════════════════════════════════════════════════════════════════════════
    # TAB 5 — HEATMAP
    # ════════════════════════════════════════════════════════════════════════
    with tab_heatmap:
        st.markdown("#### Z-scored heatmap faceted by timepoint")
        col_h1, col_h2 = st.columns(2)
        with col_h1:
            heat_n = st.slider("Number of features", 5, 60, 30, key="long_heat_n")
        with col_h2:
            heat_sort = st.checkbox("Sort by variance", value=True, key="long_heat_sort")

        fig_heat = plot_longitudinal_heatmap(
            df, feature_cols, subject_col, time_col,
            top_n=heat_n, sort_by_variance=heat_sort,
        )
        st.plotly_chart(fig_heat, use_container_width=True)
