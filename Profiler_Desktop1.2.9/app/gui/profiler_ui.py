"""
profiler_ui.py — composants visuels de Profiler 1.2.9
===================================================
Fonctions pures qui fabriquent le HTML des éléments de marque (bandeau
d'accueil, cartes de fonctionnalités, logo, statut de session). Les styles
sont dans `Profiler_Desktop.css` (classes `.pf-*`) : aucun style en ligne ici,
pour qu'un changement de charte graphique ne touche que le CSS.

Aucune dépendance à Streamlit : ces fonctions renvoient des chaînes HTML et
peuvent être testées / prévisualisées isolément.
"""

from __future__ import annotations

from html import escape

# ── Icônes (trait 1.6, 24×24, héritent de `currentColor`) ────────────────────
_P = 'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"'
ICONS = {
    "import":     f'<svg {_P}><path d="M12 3v12m0 0l-4-4m4 4l4-4"/><path d="M4 17v2a2 2 0 002 2h12a2 2 0 002-2v-2"/></svg>',
    "preprocess": f'<svg {_P}><path d="M3 5h18l-7 8v6l-4-2v-4L3 5z"/></svg>',
    "qc":         f'<svg {_P}><path d="M12 3l8 3v6c0 4.5-3.2 7.8-8 9-4.8-1.2-8-4.5-8-9V6l8-3z"/><path d="M8.5 12l2.5 2.5 4.5-5"/></svg>',
    "balance":    f'<svg {_P}><path d="M12 4v16M5 20h14"/><path d="M5 8h14"/><path d="M5 8l-2.5 6a3 3 0 005 0L5 8zM19 8l-2.5 6a3 3 0 005 0L19 8z"/></svg>',
    "viz":        f'<svg {_P}><path d="M4 19V5"/><path d="M4 19h16"/><path d="M8 15l3-4 3 2 4-6"/></svg>',
    "compare":    f'<svg {_P}><circle cx="9" cy="12" r="6"/><circle cx="15" cy="12" r="6"/></svg>',
    "diff":       f'<svg {_P}><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg>',
    "heatmap":    f'<svg {_P}><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg>',
    "ml":         f'<svg {_P}><circle cx="5" cy="6" r="2"/><circle cx="5" cy="18" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="19" cy="7" r="2"/><circle cx="19" cy="17" r="2"/><path d="M7 7l3.2 3.8M7 17l3.2-3.8M14 11l3.2-3M14 13l3.2 3"/></svg>',
    "dl":         f'<svg {_P}><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/></svg>',
    "explain":    f'<svg {_P}><circle cx="11" cy="11" r="6.5"/><path d="M20 20l-4.2-4.2"/><path d="M11 8v3l2 1.5"/></svg>',
    "pathway":    f'<svg {_P}><circle cx="6" cy="6" r="2.2"/><circle cx="18" cy="9" r="2.2"/><circle cx="9" cy="18" r="2.2"/><path d="M8 7l8 1.5M7 8l1.5 8M17 11l-6.5 6"/></svg>',
    "biomarker":  f'<svg {_P}><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="4"/><circle cx="12" cy="12" r="0.8" fill="currentColor"/></svg>',
    "survival":   f'<svg {_P}><path d="M3 5h4v5h4v5h4v4h6"/><path d="M3 3v18h18"/></svg>',
    "realtime":   f'<svg {_P}><path d="M2 12h4l2-6 4 12 3-9 2 3h5"/></svg>',
    "export":     f'<svg {_P}><path d="M5 4h11l3 3v13H5z"/><path d="M8 4v5h7V4M8 20v-6h8v6"/></svg>',
    "lock":       f'<svg {_P}><rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 018 0v3"/></svg>',
    "check":      f'<svg {_P}><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
}


def icon(name: str) -> str:
    return ICONS.get(name, "")


# ── Bandeau d'accueil ─────────────────────────────────────────────────────────
def hero_html(version: str, has_data: bool, has_preprocessed: bool, has_models: bool) -> str:
    omics = ["Proteomics", "Metabolomics", "Lipidomics", "Genomics",
             "Transcriptomics", "MS Imaging"]
    chips = "".join(f'<span class="pf-chip">{escape(o)}</span>' for o in omics)

    def tile(label: str, done: bool, hint: str) -> str:
        cls = "pf-status pf-status--ok" if done else "pf-status"
        state = "Ready" if done else hint
        return (f'<div class="{cls}"><span class="pf-status__dot">{icon("check") if done else ""}</span>'
                f'<span class="pf-status__text"><b>{escape(label)}</b><small>{escape(state)}</small></span></div>')

    tiles = (tile("Dataset", has_data, "Not loaded")
             + tile("Preprocessing", has_preprocessed, "Not run")
             + tile("Models", has_models, "None trained"))
    return f"""
<section class="pf-hero">
  <div class="pf-hero__main">
    <div class="pf-hero__title"><h1>Profiler</h1><span class="pf-pill">v{escape(version)}</span></div>
    <p class="pf-hero__lab">PRISM U1192 · INSERM · Université de Lille</p>
    <p class="pf-hero__lead">Open-source omics analysis platform — from raw data to biological insight, entirely on your machine.</p>
    <div class="pf-chips">{chips}</div>
  </div>
  <div class="pf-hero__side">{tiles}</div>
</section>"""


# ── Sections de cartes ────────────────────────────────────────────────────────
def section_title(text: str) -> str:
    return f'<div class="pf-section-title"><span>{escape(text)}</span></div>'


def feature_grid(items) -> str:
    """items : liste de (icône, titre, description, couleur_css_var)."""
    cards = []
    for ic, title, desc, tone in items:
        cards.append(
            f'<div class="pf-card pf-tone-{tone}">'
            f'<div class="pf-card__icon">{icon(ic)}</div>'
            f'<div class="pf-card__title">{escape(title)}</div>'
            f'<div class="pf-card__desc">{escape(desc)}</div></div>'
        )
    return f'<div class="pf-grid">{"".join(cards)}</div>'


FEATURES = [
    ("Core pipeline", [
        ("import", "Data import", "CSV · mzML · MaxQuant · DIA-NN · Perseus · MS1 spectra", "blue"),
        ("preprocess", "Preprocessing", "Normalize · impute · batch-correct · transform", "violet"),
        ("qc", "QC & filtering", "Missing values · outliers · zero-inflation · normality", "amber"),
        ("balance", "Class balancing", "SMOTE · ADASYN · RandomUnderSampler · NearMiss", "green"),
    ]),
    ("Visualization & statistics", [
        ("viz", "Data visualization", "PCA · UMAP · t-SNE · radar · feature profiles", "cyan"),
        ("compare", "Class comparisons", "Pearson · Spearman · cosine · Cohen's κ · Venn · UpSet", "indigo"),
        ("diff", "Differential analysis", "Volcano · p-value · fold-change · FDR · Bonferroni", "red"),
        ("heatmap", "Heatmap clustering", "Hierarchical clustering · feature & sample heatmaps", "orange"),
    ]),
    ("AI & biological interpretation", [
        ("ml", "Machine learning", "20+ classifiers · cross-validation · ROC · confusion matrix", "violet"),
        ("dl", "Deep learning", "MLP · CNN · RNN · learning curves · k-fold training", "pink"),
        ("explain", "Explainability", "SHAP beeswarm / bar · LIME feature importance", "amber"),
        ("pathway", "Pathway enrichment", "GSEA · Enrichr · Gene Ontology · KEGG · Reactome", "green"),
    ]),
    ("Clinical & real-time", [
        ("biomarker", "Biomarker discovery", "Statistical ranking · effect size · feature selection", "red"),
        ("survival", "Survival analysis", "Kaplan-Meier · log-rank · Cox regression · risk groups", "teal"),
        ("realtime", "Real-time prediction", "SpiderMass MS · post-hoc tabular · live classification", "indigo"),
        ("export", "Model export", "Save & load models · .pkl · label-encoder export", "slate"),
    ]),
]


# ── Sidebar ───────────────────────────────────────────────────────────────────
def brand_html(logo_b64: str | None, mime: str = "image/png") -> str:
    if logo_b64:
        img = f'<img src="data:{mime};base64,{logo_b64}" alt="Profiler"/>'
    else:
        img = '<span class="pf-brand__fallback">Profiler</span>'
    return f'<div class="pf-brand">{img}</div>'


def session_html(greeting: str) -> str:
    return (f'<div class="pf-session"><div class="pf-session__hello">{escape(greeting)}</div>'
            f'<div class="pf-session__badge">{icon("lock")}<span>Local · offline · no account</span></div></div>')
