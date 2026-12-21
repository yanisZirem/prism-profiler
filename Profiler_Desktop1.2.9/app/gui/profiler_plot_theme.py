"""
profiler_plot_theme.py — thème graphique + accélérateurs de rendu Profiler
==========================================================================
Un seul endroit pour :

  1. LE STYLE  — un template Plotly « profiler » (publication-ready) appliqué
     à TOUS les graphes de l'application : même police, mêmes axes, même
     palette daltonien-safe, mêmes marges. Fini les tailles de police à 24
     dans un module et à 10 dans le suivant.

  2. LA VITESSE — trois leviers qui n'exigent aucun changement d'algorithme :
       • `to_webgl()`     : go.Scatter → go.Scattergl au-delà de N points.
                            Le SVG plafonne vers ~3 000 marqueurs ; la WebGL
                            en encaisse 500 000 sans transpirer.
       • `thin_line()`    : décimation LTTB des spectres / courbes. 100 000
                            points → 2 000, visuellement identique.
       • `show()`         : un seul `st.plotly_chart` centralisé qui applique
                            thème + WebGL + config d'export (PNG scale 3).

  3. LE CACHE MULTI-UTILISATEUR — `session_cache`, mémoïsation par SESSION
     (st.session_state), jamais partagée entre utilisateurs.

     ⚠️ Nuance importante sur `st.cache_data` : il n'est pas interdit en soi.
     Il est dangereux quand la clé de cache ne capture PAS les données de
     l'utilisateur — typiquement `def f(_df, k)` : le `_` dit à Streamlit
     d'ignorer `_df`, donc l'utilisateur B reçoit le résultat calculé sur les
     données de A. C'est CE cas qu'il faut bannir.
     `st.cache_data` sur une fonction sans argument utilisateur (ex.
     `load_gene_sets()` qui liste les librairies Enrichr) est au contraire
     exactement le bon outil : garde-le.
     Règle : données utilisateur → `session_cache`. Ressource publique et
     immuable → `st.cache_data` / `st.cache_resource`.

Usage minimal dans un module de plot :

    from profiler_plot_theme import style, show, to_webgl, PALETTE

    fig = px.scatter(df, x="PC1", y="PC2", color="Class")
    show(style(fig, title="PCA"), key="pca_main")
"""

from __future__ import annotations

import hashlib
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

try:
    import streamlit as st
except Exception:                                       # usage hors Streamlit
    st = None


# ═══════════════════════════════════════════════════════════════════════════
# 1. PALETTE & TEMPLATE
# ═══════════════════════════════════════════════════════════════════════════

# Okabe–Ito : discriminable par les trois formes de daltonisme, imprimable
# en niveaux de gris. Standard de fait dans les journaux à comité de lecture.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
           "#E69F00", "#56B4E9", "#F0E442", "#000000"]

# Divergente pour tout ce qui est signé (z-scores, log2FC, corrélations)
DIVERGING = "RdBu_r"
# Séquentielle pour tout ce qui est positif (intensités, abondances)
SEQUENTIAL = "Viridis"

FONT_FAMILY = "Arial, Helvetica, sans-serif"
INK = "#111111"
GRID = "#E9E9E9"
AXIS = "#333333"

# Export "publication ready" : 300 dpi réels (Plotly rend à 96 dpi à l'écran,
# donc facteur = 300/96), pas une approximation à scale=3 (~288 dpi).
EXPORT_DPI = 300
EXPORT_SCALE = round(EXPORT_DPI / 96, 3)

_AXIS_BASE = dict(
    showline=True, linecolor=AXIS, linewidth=1,
    ticks="outside", ticklen=5, tickwidth=1, tickcolor=AXIS,
    tickfont=dict(size=12, family=FONT_FAMILY, color=INK),
    title=dict(font=dict(size=15, family=FONT_FAMILY, color=INK)),
    showgrid=True, gridcolor=GRID, gridwidth=1,
    zeroline=False, automargin=True,
)

PROFILER_TEMPLATE = go.layout.Template(
    layout=dict(
        font=dict(family=FONT_FAMILY, size=13, color=INK),
        title=dict(font=dict(family=FONT_FAMILY, size=18, color=INK), x=0.5,
                   xanchor="center", y=0.97, yanchor="top"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        colorway=PALETTE,
        colorscale=dict(sequential=SEQUENTIAL, diverging=DIVERGING),
        xaxis=_AXIS_BASE, yaxis=_AXIS_BASE,
        # Légende toujours hors-cadre à droite : elle ne peut alors jamais
        # chevaucher ni les données, ni la barre d'outils Plotly (qui, elle,
        # flotte au-dessus du coin haut-droit de la ZONE DE TRACÉ).
        legend=dict(font=dict(size=12, family=FONT_FAMILY, color=INK),
                    bgcolor="rgba(255,255,255,0.85)", bordercolor=GRID, borderwidth=1,
                    itemsizing="constant", tracegroupgap=8,
                    x=1.02, xanchor="left", y=1, yanchor="top"),
        hoverlabel=dict(font=dict(family=FONT_FAMILY, size=12),
                        bgcolor="white", bordercolor=AXIS),
        # Marges généreuses : de la place pour le titre + la modebar en haut
        # (t), pour la légende à droite (r), pour les labels d'axes (l, b).
        margin=dict(l=80, r=115, t=85, b=75),
        separators=".,",
    )
)

pio.templates["profiler"] = PROFILER_TEMPLATE


def use_profiler_theme() -> None:
    """À appeler UNE fois au démarrage (Profiler.py / Profiler_Desktop_Gui.py)."""
    pio.templates.default = "profiler"


# ═══════════════════════════════════════════════════════════════════════════
# 1bis. TAILLE CARRÉE ADAPTATIVE — commune à style()/show() ET au hook global
# ═══════════════════════════════════════════════════════════════════════════

def _is_simple_2d(fig) -> bool:
    """
    True pour une figure cartésienne à un seul panneau (un axe X, un axe Y).
    False pour les subplots (xaxis2/yaxis2…), la 3D, le polaire/ternaire —
    ces figures ont leur propre logique de mise en page (ex. le heatmap
    biomarqueurs avec dendrogrammes) qu'il ne faut pas écraser.
    """
    try:
        keys = fig.layout.to_plotly_json().keys()
    except Exception:
        return False
    for k in keys:
        ks = str(k)
        if ks.startswith("scene") or ks.startswith("polar") or ks.startswith("ternary"):
            return False
        if (ks.startswith("xaxis") and ks != "xaxis") or (ks.startswith("yaxis") and ks != "yaxis"):
            return False
    return True


def _estimate_n_items(fig) -> int:
    """Nombre approximatif d'échantillons/catégories/points affichés —
    utilisé pour faire grandir la figure avec les données plutôt que de
    la garder à taille fixe quelle que soit la quantité affichée."""
    n = 0
    for tr in fig.data:
        z = getattr(tr, "z", None)
        if z is not None:
            try:
                arr = np.asarray(z)
                if arr.ndim >= 2:
                    n = max(n, arr.shape[0], arr.shape[1])
                elif arr.ndim == 1:
                    n = max(n, arr.shape[0])
            except Exception:
                pass
        for attr in ("x", "y"):
            v = getattr(tr, attr, None)
            if v is not None:
                try:
                    n = max(n, len(v))
                except TypeError:
                    pass
    return n


def adaptive_square_px(n_items: int, base: int = 560, per_item: float = 8.0,
                        min_px: int = 480, max_px: int = 1100,
                        grow_after: int = 12) -> int:
    """
    Longueur (px) d'un côté de figure carrée. Reste à `base` tant qu'il y a
    peu d'éléments (peu de samples/catégories), puis grandit progressivement
    avec `n_items` pour rester lisible, sans jamais dépasser `max_px`
    (au-delà, on gagne en lisibilité par le zoom/scroll plutôt qu'en taille).
    `base`/`min_px` sont volontairement généreux : une figure "publication
    ready" ne doit jamais paraître petite, même avec peu de données.
    """
    if n_items <= grow_after:
        return base
    side = base + per_item * (n_items - grow_after)
    return int(min(max_px, max(min_px, side)))


MIN_PLOT_PX = 560     # aucune figure ne doit descendre sous cette taille
MAX_PLOT_PX = 1200    # au-delà, on privilégie le zoom/scroll à la démesure
_SCATTER_TYPES = {"scatter", "scattergl"}
_GRID_TYPES = {"heatmap", "heatmapgl", "histogram2d", "histogram2dcontour", "contour"}
_CATEGORICAL_TYPES = {"bar", "box", "violin", "histogram"}


def _axis_has_string_values(values) -> bool:
    """True si ces valeurs d'axe sont catégorielles (chaînes) plutôt que
    numériques continues."""
    if values is None:
        return False
    try:
        for v in values:
            if isinstance(v, str):
                return True
    except TypeError:
        return False
    return False


def _scatter_is_categorical(fig) -> bool:
    """
    True pour un scatter/bubble dont X et/ou Y est catégoriel — ex. un dot
    plot "Pathway × Classe" (taille = gene ratio, couleur = score) — PAR
    OPPOSITION à une vraie relation x/y continue (PCA, UMAP, volcano).
    Ces graphes catégoriels ne doivent JAMAIS être forcés carrés ni mis à
    échelle égale (scaleanchor) : avec par ex. 20 catégories en Y et 2 en X,
    une échelle px/unité égale écrase l'axe le plus riche et fait fusionner
    les marqueurs entre eux (bug constaté sur le Dot Plot d'enrichissement).
    """
    for tr in fig.data:
        if _axis_has_string_values(getattr(tr, "x", None)) or \
           _axis_has_string_values(getattr(tr, "y", None)):
            return True
    return False


def _dominant_orientation(fig) -> str:
    """
    'h' si la dimension qui porte le plus de catégories est l'axe Y (barres
    horizontales explicites, OU un scatter/bubble catégoriel avec plus de
    catégories en Y qu'en X — ex. un dot plot pathway×classe), sinon 'v'.
    """
    for tr in fig.data:
        if getattr(tr, "orientation", None) == "h":
            return "h"
    # Pas d'orientation explicite (scatter/bubble catégoriel) : on compare
    # le nombre de catégories distinctes portées par chaque axe.
    x_cats, y_cats = set(), set()
    for tr in fig.data:
        xv, yv = getattr(tr, "x", None), getattr(tr, "y", None)
        if xv is not None:
            try:
                x_cats.update(v for v in xv if isinstance(v, str))
            except TypeError:
                pass
        if yv is not None:
            try:
                y_cats.update(v for v in yv if isinstance(v, str))
            except TypeError:
                pass
    return "h" if len(y_cats) > len(x_cats) else "v"


def _max_categorical_count(fig) -> int:
    """
    Nombre de catégories DISTINCTES sur l'axe qui en porte le plus, calculé
    en fusionnant toutes les traces. Nécessaire quand les traces sont
    scindées (ex. le dot plot d'enrichissement a une trace par Classe) :
    `_estimate_n_items` ne regarderait qu'une seule trace à la fois et
    sous-compterait le nombre réel de lignes/catégories affichées.
    """
    x_cats, y_cats = set(), set()
    for tr in fig.data:
        for cats, attr in ((x_cats, "x"), (y_cats, "y")):
            v = getattr(tr, attr, None)
            if v is None:
                continue
            try:
                cats.update(str(item) for item in v if item is not None)
            except TypeError:
                pass
    return max(len(x_cats), len(y_cats))


def _clamp(v: float, lo: int = MIN_PLOT_PX, hi: int = MAX_PLOT_PX) -> int:
    return int(min(hi, max(lo, v)))


def _estimate_max_label_chars(fig) -> int:
    """
    Longueur (en caractères) du plus long label CATÉGORIEL textuel affiché
    (ex. noms de voies d'enrichissement sur l'axe des barres horizontales).
    Sert à réserver assez de place pour les noms longs : sans ça,
    `automargin` grignote la marge sur la zone de tracé et les labels
    finissent visuellement "plus grands" que les barres elles-mêmes.
    """
    n = 0
    for tr in fig.data:
        for attr in ("x", "y"):
            v = getattr(tr, attr, None)
            if v is None:
                continue
            try:
                for item in v:
                    if isinstance(item, str):
                        n = max(n, len(item))
            except TypeError:
                pass
    return n


def _label_reserve_px(fig, cap: int = 560) -> int:
    """Largeur (px) à réserver pour les labels catégoriels les plus longs,
    à ~7 px/caractère (Arial 12px) + un peu de marge, bornée à `cap`."""
    chars = _estimate_max_label_chars(fig)
    if chars == 0:
        return 0
    return int(min(cap, 55 + 7.0 * chars))


MAX_SQUARE_PX = 900   # côté maximal d'une figure carrée (au-delà : zoom plutôt que démesure)


def _plot_dims(fig, n_items: int = None):
    """Profiler 2.0 : TOUTES les figures simples sont CARRÉES (même style partout).
    Les dimensions calculées par `_plot_dims_raw` ne servent plus qu'à choisir le
    côté (le plus grand des deux, plafonné) : un graphe à barres avec beaucoup de
    catégories est donc un grand carré, plus un rectangle paysage."""
    w, h = _plot_dims_raw(fig, n_items)
    raw = max(MIN_PLOT_PX, w, h)
    # Côté unique 700 px pour tous les graphes simples (même gabarit partout) ; seuls les
    # graphes très chargés (beaucoup de catégories) grandissent, jusqu'à MAX_SQUARE_PX.
    try:
        _n = n_items if n_items is not None else _estimate_n_items(fig)
        _c = _max_categorical_count(fig)
        if _c:
            _n = min(_n, _c)
    except Exception:
        _n = 99
    side = 700 if (raw <= 800 or _n <= 24) else int(min(MAX_SQUARE_PX, raw))
    return side, side


def _plot_dims_raw(fig, n_items: int = None):
    """
    Dimensions (largeur, hauteur) professionnelles, choisies selon le TYPE
    de graphe plutôt qu'un carré uniforme imposé à tout :
      • scatter/scattergl à axes NUMÉRIQUES (PCA, UMAP, volcano), ou
        heatmap/grille à un seul panneau → carré : c'est la seule famille
        où largeur = hauteur a un sens visuel (relation x/y à échelle
        égale, matrice carrée).
      • barres/boîtes/violons/histogrammes, ET scatter/bubble CATÉGORIELS
        (ex. un dot plot "Pathway × Classe" comme celui du module
        d'enrichissement) → rectangle "paysage" confortable (~4:3), dont la
        dimension qui porte le plus de catégories (largeur si peu de
        catégories en Y, hauteur si beaucoup) grandit avec le nombre
        d'éléments pour que rien ne se tasse ni ne se chevauche. Un
        scatter catégoriel forcé carré+scaleanchor écraserait l'axe le
        plus riche en catégories contre l'axe le plus pauvre, faisant
        fusionner les marqueurs entre eux. La dimension "labels" (largeur
        si les catégories vivent sur l'axe Y) réserve en plus la place que
        prennent réellement les libellés (ex. noms de voies d'enrichissement
        souvent longs) : sinon `automargin` mange toute la largeur pour le
        texte et ne laisse presque plus de zone de tracé pour les barres.
      • tout le reste (figures déjà mises en page par l'appelant, ex.
        multi-panneaux) → dimensions respectées, juste bornées pour ne
        jamais être minuscule ni démesurée.
    Une taille déjà fixée par le module appelant est toujours respectée
    comme plancher (jamais rétrécie), seulement complétée/bornée.
    """
    types = {tr.type for tr in fig.data if getattr(tr, "type", None)}
    n = n_items if n_items is not None else _estimate_n_items(fig)
    w0, h0 = fig.layout.width, fig.layout.height
    scatter_cat = types.issubset(_SCATTER_TYPES) and _scatter_is_categorical(fig)

    if types and ((types.issubset(_SCATTER_TYPES) and not scatter_cat)
                  or types.issubset(_GRID_TYPES)):
        side = adaptive_square_px(n)
        side = max(side, w0 or 0, h0 or 0)
        side = _clamp(side)
        return side, side

    if (types & _CATEGORICAL_TYPES) or scatter_cat:
        if scatter_cat:
            # Traces scindées par classe (une trace par catégorie de
            # couleur/forme) : recompter via les catégories distinctes
            # fusionnées, sinon on sous-compte le nombre réel de lignes.
            n = max(n, _max_categorical_count(fig))
        grow_dim = adaptive_square_px(n, base=640, per_item=26, min_px=MIN_PLOT_PX,
                                       max_px=MAX_PLOT_PX + 200, grow_after=8)
        other_dim = _clamp(grow_dim / 1.35, hi=MAX_PLOT_PX)
        # Zone de tracé confortable qu'on veut garantir en plus des labels,
        # pour que les barres restent visuellement le sujet principal.
        PLOT_AREA_MIN = 460
        label_px = _label_reserve_px(fig)
        if _dominant_orientation(fig) == "h":
            height, width = grow_dim, other_dim
            if label_px:
                width = max(width, label_px + PLOT_AREA_MIN)
        else:
            width, height = grow_dim, other_dim
            if label_px:
                height = max(height, label_px + PLOT_AREA_MIN)
        width = max(width, w0 or 0)
        height = max(height, h0 or 0)
        return (_clamp(width, hi=MAX_PLOT_PX + 400),
                _clamp(height, hi=MAX_PLOT_PX + 400))

    # Cas générique : on respecte l'existant, juste borné (jamais minuscule).
    return _clamp(w0 or MIN_PLOT_PX), _clamp(h0 or MIN_PLOT_PX)


def _force_ink_fonts(fig) -> None:
    """
    Force le titre + les titres/graduations des axes en noir bien visible et
    en taille "publication" — même si le module appelant (ou un template
    Plotly Express par défaut) avait posé une police plus claire ou plus
    petite. Idempotent : peut être rappelée sur une figure déjà stylée.

    Fournit TOUJOURS `title.text` explicitement (chaîne vide si la figure
    n'a pas de titre), même quand seul `title.font` est modifié : poser
    `title.font` sans jamais définir `title.text` laisse la clé absente du
    payload envoyé au frontend, ce qui fait afficher littéralement le mot
    "undefined" en gras sur certains rendus Plotly (bug constaté sur le
    heatmap biomarqueurs, qui n'a jamais de titre principal).
    """
    try:
        cur_title = fig.layout.title.text if fig.layout.title else None
    except Exception:
        cur_title = None
    if cur_title and "<b>" not in cur_title:
        cur_title = f"<b>{cur_title}</b>"
    fig.update_layout(
        title=dict(text=cur_title or "",
                   font=dict(family=FONT_FAMILY, size=18, color=INK)),
        font=dict(family=FONT_FAMILY, size=13, color=INK),
        legend=dict(font=dict(family=FONT_FAMILY, size=13, color=INK),
                    title=dict(font=dict(family=FONT_FAMILY, size=13, color=INK))),
    )
    fig.update_xaxes(
        title_font=dict(family=FONT_FAMILY, size=15, color=INK),
        tickfont=dict(family=FONT_FAMILY, size=12, color=INK),
        automargin=True,
    )
    fig.update_yaxes(
        title_font=dict(family=FONT_FAMILY, size=15, color=INK),
        tickfont=dict(family=FONT_FAMILY, size=12, color=INK),
        automargin=True,
    )


WIDE_META = "profiler_wide"      # fig.update_layout(meta="profiler_wide") → opt-out du carré
_MAX_SPAN_RATIO = 50.0           # au-delà, une échelle x/y égale n'a aucun sens


def _is_wide_figure(fig) -> bool:
    """True pour un graphe pleine largeur explicitement marqué ou reconnu comme spectre."""
    try:
        if fig.layout.meta == WIDE_META:
            return True
    except Exception:
        pass

    # Reconnaissance de secours : certains modules Data Viz ne posent pas meta.
    title = str(getattr(getattr(fig.layout, "title", None), "text", "") or "").lower()
    x_title = str(getattr(getattr(fig.layout.xaxis, "title", None), "text", "") or "").lower()
    return ("skyline" in title or "spectrum" in title or "spectre" in title
            or x_title.strip() in {"m/z", "mz", "features"} and "volcano" not in title)


def _is_volcano_figure(fig) -> bool:
    """Reconnaît un volcano plot pour garder -log10(p-value) à partir de zéro."""
    title = str(getattr(getattr(fig.layout, "title", None), "text", "") or "").lower()
    y_title = str(getattr(getattr(fig.layout.yaxis, "title", None), "text", "") or "").lower()
    return ("volcano" in title or "p-value" in y_title or "p value" in y_title
            or "p-value" in title)


def _detected_x_range(fig):
    """Étendue X utile d'un spectre : première à dernière intensité détectée.

    Pour les spectres, les points de signal sont ceux dont l'intensité est
    finie et strictement positive. Si aucune intensité positive exploitable
    n'est disponible, on retombe sur l'étendue complète des X numériques.
    """
    detected_x = []
    all_x = []

    for tr in fig.data:
        x = getattr(tr, "x", None)
        y = getattr(tr, "y", None)
        if x is None:
            continue
        try:
            xa = np.asarray(x, dtype=float).ravel()
        except (TypeError, ValueError):
            continue

        finite_x = np.isfinite(xa)
        if finite_x.any():
            all_x.append(xa[finite_x])

        if y is None:
            continue
        try:
            ya = np.asarray(y, dtype=float).ravel()
        except (TypeError, ValueError):
            continue
        if xa.size != ya.size:
            continue

        mask = np.isfinite(xa) & np.isfinite(ya) & (ya > 0)
        if mask.any():
            detected_x.append(xa[mask])

    source = detected_x if detected_x else all_x
    if not source:
        return None
    values = np.concatenate(source)
    if values.size == 0:
        return None
    lo, hi = float(np.min(values)), float(np.max(values))
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    if lo == hi:
        # Plotly a besoin d'une plage non nulle pour un axe continu.
        pad = max(abs(lo) * 1e-6, 1e-6)
        return [lo - pad, hi + pad]
    return [lo, hi]


def _numeric_span(values):
    """Étendue (max-min) d'un tableau de valeurs numériques, None sinon."""
    if values is None:
        return None
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return None
    return float(arr.max() - arr.min())


def _axes_have_comparable_spans(fig) -> bool:
    """
    Garde-fou pour `scaleanchor="x"` : une échelle égale px/unité n'a de
    sens que si X et Y ont des ordres de grandeur comparables (PCA, UMAP).
    Pour un spectre (x = m/z sur ~1000 unités, y = intensité ~0.008) elle
    écrase la courbe en une ligne plate ou verticale.
    """
    xs, ys = [], []
    for tr in fig.data:
        sx, sy = _numeric_span(getattr(tr, "x", None)), _numeric_span(getattr(tr, "y", None))
        if sx is not None:
            xs.append(sx)
        if sy is not None:
            ys.append(sy)
    if not xs or not ys:
        return True
    sx, sy = max(xs), max(ys)
    if sx <= 0 or sy <= 0:
        return False
    ratio = sx / sy
    return (1.0 / _MAX_SPAN_RATIO) <= ratio <= _MAX_SPAN_RATIO


def _apply_square_layout(fig, n_items: int = None, rotate_ticks_over: int = 16) -> bool:
    """
    Applique des dimensions professionnelles (voir `_plot_dims` : carré pour
    scatter/heatmap, rectangle paysage adaptatif pour barres/boîtes/violons)
    à une figure 2D simple, sans jamais rétrécir ce qu'un module avait déjà
    calculé. Force use_container_width=False côté appelant (sinon Streamlit
    ré-étire la figure et casse la mise en page), et fait pivoter les
    labels X s'ils sont trop nombreux pour ne pas se chevaucher entre eux.
    Renvoie True si la figure a été redimensionnée.
    """
    if not _is_simple_2d(fig):
        return False
    if _is_wide_figure(fig):
        # Spectre / profil pleine largeur : jamais carré, jamais scaleanchor.
        # L'axe X couvre précisément la première et la dernière détection.
        x_range = _detected_x_range(fig)
        fig.update_layout(width=None, height=fig.layout.height or 520, autosize=True)
        fig.update_yaxes(scaleanchor=None, scaleratio=None)
        if x_range is not None:
            fig.update_xaxes(range=x_range, autorange=False)
        return False
    width, height = _plot_dims(fig, n_items)
    fig.update_layout(width=width, height=height, autosize=False)
    _types = {tr.type for tr in fig.data if getattr(tr, "type", None)}

    if _is_volcano_figure(fig):
        # -log10(p) est une grandeur positive : pas de valeurs négatives sur Y.
        y_values = []
        for tr in fig.data:
            try:
                ya = np.asarray(tr.y, dtype=float).ravel()
                ya = ya[np.isfinite(ya)]
                if ya.size:
                    y_values.extend(ya.tolist())
            except (TypeError, ValueError):
                pass
        if y_values and max(y_values) >= 0:
            fig.update_yaxes(range=[0, max(y_values) * 1.05 if max(y_values) > 0 else 1],
                             autorange=False, scaleanchor=None, scaleratio=None)
    elif (_types and _types.issubset(_SCATTER_TYPES) and not _scatter_is_categorical(fig)
          and _axes_have_comparable_spans(fig)):
        fig.update_yaxes(scaleanchor="x", scaleratio=1, constrain="domain")
        fig.update_xaxes(constrain="domain")
    _n = n_items if n_items is not None else _estimate_n_items(fig)
    if (_n > rotate_ticks_over and _dominant_orientation(fig) != "h"
            and not (_types and _types.issubset(_SCATTER_TYPES) and not _scatter_is_categorical(fig))):
        fig.update_xaxes(tickangle=-45)
    return True


# ═══════════════════════════════════════════════════════════════════════════
# 2. ACCÉLÉRATEURS DE RENDU
# ═══════════════════════════════════════════════════════════════════════════

WEBGL_MIN_POINTS = 1_200        # au-delà : bascule WebGL
LINE_MAX_POINTS = 4_000         # au-delà : décimation LTTB
_NO_GL_SHAPES = {"spline", "hv", "vh", "hvh", "vhv"}


def _n_points(tr) -> int:
    for attr in ("x", "y"):
        v = getattr(tr, attr, None)
        if v is not None:
            try:
                return len(v)
            except TypeError:
                pass
    return 0


def to_webgl(fig, min_points: int = WEBGL_MIN_POINTS):
    """
    Convertit les go.Scatter volumineux en go.Scattergl (rendu GPU).
    Renvoie une nouvelle figure si une conversion a eu lieu — utilisez
    toujours la valeur de retour : `fig = to_webgl(fig)`.
    Sans effet sur les petits graphes, les heatmaps, les box/violin, la 3D.
    Les formes de ligne non supportées en WebGL sont laissées en SVG.
    """
    try:
        new_data = []
        changed = False
        for tr in fig.data:
            if tr.type == "scatter" and _n_points(tr) >= min_points:
                shape = getattr(getattr(tr, "line", None), "shape", None)
                if shape in _NO_GL_SHAPES:
                    new_data.append(tr)
                    continue
                d = tr.to_plotly_json()
                d.pop("type", None)
                try:
                    new_data.append(go.Scattergl(**d))
                    changed = True
                    continue
                except Exception:
                    pass
            new_data.append(tr)
        if changed:
            # fig.data n'accepte pas un changement de TYPE de trace :
            # il faut reconstruire la figure autour du nouveau data.
            fig = go.Figure(data=new_data, layout=fig.layout)
            for shp in getattr(fig.layout, "shapes", ()) or ():
                pass
    except Exception:
        pass
    return fig


def lttb(x, y, n_out: int):
    """
    Largest-Triangle-Three-Buckets : décimation qui préserve les pics.
    Indispensable pour les spectres de masse — un `x[::k]` naïf supprime
    justement les pics, qui sont toute l'information.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n_out >= n or n_out < 3:
        return x, y

    out_x = np.empty(n_out)
    out_y = np.empty(n_out)
    out_x[0], out_y[0] = x[0], y[0]
    out_x[-1], out_y[-1] = x[-1], y[-1]

    every = (n - 2) / (n_out - 2)
    a = 0
    for i in range(n_out - 2):
        lo = int(np.floor((i + 1) * every)) + 1
        hi = min(int(np.floor((i + 2) * every)) + 1, n)
        avg_x = x[lo:hi].mean() if hi > lo else x[-1]
        avg_y = y[lo:hi].mean() if hi > lo else y[-1]

        r0 = int(np.floor(i * every)) + 1
        r1 = min(int(np.floor((i + 1) * every)) + 1, n)
        seg_x, seg_y = x[r0:r1], y[r0:r1]
        area = np.abs((x[a] - avg_x) * (seg_y - y[a])
                      - (x[a] - seg_x) * (avg_y - y[a]))
        k = int(np.argmax(area)) if area.size else 0
        a = r0 + k
        out_x[i + 1], out_y[i + 1] = x[a], y[a]
    return out_x, out_y


def thin_line(fig, max_points: int = LINE_MAX_POINTS):
    """Applique LTTB à toutes les traces ligne trop denses de la figure."""
    for tr in fig.data:
        if tr.type in ("scatter", "scattergl") and tr.mode and "lines" in tr.mode:
            if _n_points(tr) > max_points and tr.x is not None and tr.y is not None:
                # Traces segmentées (dendrogrammes : segments séparés par NaN/None) :
                # décimer relierait des segments distincts en diagonales → on n'y touche pas.
                try:
                    if np.isnan(np.asarray(tr.y, dtype=float)).any() or np.isnan(np.asarray(tr.x, dtype=float)).any():
                        continue
                except Exception:
                    continue
                try:
                    tr.x, tr.y = lttb(tr.x, tr.y, max_points)
                    tr.text = None
                    tr.customdata = None
                except Exception:
                    pass
    return fig


def cap_hover(fig, max_cells: int = 60_000):
    """
    Supprime les tableaux de hover pré-calculés des heatmaps géantes :
    c'est ce qui fait exploser le JSON envoyé au navigateur.
    """
    for tr in fig.data:
        if tr.type == "heatmap" and tr.z is not None:
            try:
                z = np.asarray(tr.z)
                if z.size > max_cells and tr.text is not None:
                    tr.text = None
                    tr.hovertemplate = "%{z:.3g}<extra></extra>"
            except Exception:
                pass
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 3. STYLE + AFFICHAGE
# ═══════════════════════════════════════════════════════════════════════════

def style(fig, title: str = None, xtitle: str = None, ytitle: str = None,
          legend_title: str = None, square: bool = True, height: int = None,
          width: int = None, n_items: int = None):
    """
    Passe finale de mise en forme. Idempotente : peut être appelée sur une
    figure déjà stylée sans dégât.

    `square=True` (par défaut) applique une mise en page "publication
    ready" adaptée au TYPE de graphe (voir `_plot_dims`) : carré pour un
    scatter/heatmap simple, rectangle paysage adaptatif au nombre
    d'échantillons/catégories pour barres/boîtes/violons — jamais pour les
    figures multi-panneaux (subplots, 3D, polaire), qui gardent leur propre
    mise en page. `height`/`width` explicites priment comme plancher et ne
    sont jamais rétrécis par cette passe.
    """
    fig.update_layout(template="profiler")
    _force_ink_fonts(fig)
    # x/xanchor centrés — `_force_ink_fonts` a déjà posé un `text` explicite
    # (chaîne vide si pas de titre), donc pas de risque de payload "undefined"
    # ici : on ne fait que compléter le positionnement.
    fig.update_layout(title=dict(x=0.5, xanchor="center"))

    if title is not None:
        fig.update_layout(
            title=dict(
                text=f"<b>{title}</b>",
                x=0.5,
                xanchor="center",
                font=dict(size=18, family=FONT_FAMILY, color=INK),
            )
        )
    if xtitle is not None:
        fig.update_xaxes(
            title_text=xtitle,
            title_font=dict(size=15, family=FONT_FAMILY, color=INK),
        )
    if ytitle is not None:
        fig.update_yaxes(
            title_text=ytitle,
            title_font=dict(size=15, family=FONT_FAMILY, color=INK),
        )
    if legend_title is not None:
        fig.update_layout(legend=dict(title=dict(text=f"<b>{legend_title}</b>")))
    if height:
        fig.update_layout(height=height)
    if width:
        fig.update_layout(width=width)
    if square:
        _apply_square_layout(fig, n_items=n_items)
    # Les contours noirs épais sur chaque marqueur coûtent cher en SVG et
    # noient les nuages denses : on les affine au-delà de 300 points.
    for tr in fig.data:
        if tr.type in ("scatter", "scattergl") and _n_points(tr) > 300:
            try:
                tr.marker.line.width = 0
            except Exception:
                pass
    return fig


def plot_config(filename: str = "profiler_plot", scale: float = EXPORT_SCALE,
                static: bool = False) -> dict:
    """
    Config Plotly homogène : export à 300 dpi réels (`EXPORT_SCALE` =
    300/96), pas de logo, pas de lasso. `displayModeBar="hover"` : la barre
    d'outils (zoom, enregistrer…) n'apparaît qu'au survol, elle ne reste
    donc jamais plaquée en permanence sur la figure.
    """
    return {
        "displaylogo": False,
        "responsive": True,
        "scrollZoom": True,
        "staticPlot": static,
        "displayModeBar": "hover",
        "modeBarButtonsToRemove": ["select2d", "lasso2d"],
        "toImageButtonOptions": {"format": "png", "scale": scale,
                                 "filename": filename},
    }


def show(fig, key: str = None, use_container_width: bool = True,
         filename: str = None, webgl: bool = True, thin: bool = True,
         static: bool = False, square: bool = True, n_items: int = None):
    """
    Point d'entrée unique pour afficher une figure Plotly dans Profiler.
    Applique thème + police forcée + carré adaptatif + WebGL + décimation +
    config d'export, puis rend. Quand la figure devient carrée à taille
    fixe, `use_container_width` est automatiquement désactivé pour que
    Streamlit ne la ré-étire pas (ce qui casserait le carré).
    """
    if fig is None:
        return None
    fig.update_layout(template="profiler")
    _force_ink_fonts(fig)

    if square and _apply_square_layout(fig, n_items=n_items):
        use_container_width = False

    if thin:
        fig = thin_line(fig)
    if webgl:
        fig = to_webgl(fig)          # peut renvoyer une NOUVELLE figure
    fig = cap_hover(fig)
    if st is not None:
        st.plotly_chart(fig, use_container_width=use_container_width, key=key,
                        config=plot_config(filename or key or "profiler_plot",
                                           static=static))
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 4. CACHE SÛR EN MULTI-UTILISATEUR
# ═══════════════════════════════════════════════════════════════════════════

def fingerprint(obj) -> str:
    """
    Empreinte bon marché et stable d'un DataFrame / ndarray / objet simple.
    Sur un DataFrame on hache la forme, les dtypes, les noms de colonnes et
    un échantillon de valeurs — O(1) en pratique, pas O(n).
    """
    h = hashlib.blake2b(digest_size=16)
    try:
        import pandas as pd
        if isinstance(obj, pd.DataFrame):
            h.update(str(obj.shape).encode())
            h.update(str(list(obj.columns)[:200]).encode())
            h.update(str(obj.dtypes.astype(str).tolist()[:200]).encode())
            n = len(obj)
            if n:
                idx = np.unique(np.linspace(0, n - 1, min(n, 64)).astype(int))
                h.update(
                    pd.util.hash_pandas_object(obj.iloc[idx], index=False)
                    .values.tobytes()
                )
            return h.hexdigest()
        if isinstance(obj, pd.Series):
            return fingerprint(obj.to_frame())
    except Exception:
        pass
    if isinstance(obj, np.ndarray):
        h.update(str(obj.shape).encode())
        h.update(str(obj.dtype).encode())
        flat = obj.ravel()
        idx = np.unique(np.linspace(0, flat.size - 1,
                                    min(flat.size, 256)).astype(int)) if flat.size else []
        if len(idx):
            h.update(np.ascontiguousarray(flat[idx]).tobytes())
        return h.hexdigest()
    h.update(repr(obj)[:4000].encode("utf-8", "ignore"))
    return h.hexdigest()


def session_cache(namespace: str, max_entries: int = 8):
    """
    Mémoïsation par session — remplace `st.cache_data` pour tout ce qui touche
    aux données de l'utilisateur.

        @session_cache("umap")
        def compute_umap(X, n_components, seed):
            ...

    • Clé = namespace + empreinte de chaque argument → aucun risque qu'une
      session reçoive le résultat d'une autre.
    • Stockage dans st.session_state → libéré avec la session, pas de fuite
      mémoire cumulée côté serveur comme avec un cache global.
    • `max_entries` borne la mémoire par namespace (LRU simple).
    """
    def decorator(fn):
        def wrapper(*args, **kwargs):
            if st is None:
                return fn(*args, **kwargs)
            key = namespace + "|" + "|".join(
                [fingerprint(a) for a in args]
                + [f"{k}={fingerprint(v)}" for k, v in sorted(kwargs.items())]
            )
            store = st.session_state.setdefault("_profiler_cache", {})
            bucket = store.setdefault(namespace, {})
            if key in bucket:
                bucket[key] = bucket.pop(key)          # LRU touch
                return bucket[key]
            res = fn(*args, **kwargs)
            bucket[key] = res
            while len(bucket) > max_entries:
                bucket.pop(next(iter(bucket)))
            return res
        wrapper.__name__ = getattr(fn, "__name__", "wrapped")
        wrapper.__doc__ = fn.__doc__
        wrapper.clear = lambda: st.session_state.get(
            "_profiler_cache", {}).pop(namespace, None) if st else None
        return wrapper
    return decorator


def clear_session_cache(namespace: str = None) -> None:
    """Vide le cache de session (tout, ou un namespace). À appeler au reset."""
    if st is None:
        return
    if namespace is None:
        st.session_state.pop("_profiler_cache", None)
    else:
        st.session_state.get("_profiler_cache", {}).pop(namespace, None)


# ═══════════════════════════════════════════════════════════════════════════
# 5. BOOTSTRAP GLOBAL (2 lignes dans Profiler.py / Profiler_Desktop_Gui.py)
# ═══════════════════════════════════════════════════════════════════════════

_HOOK_INSTALLED = False


def install_fast_plotly_chart(webgl: bool = True, thin: bool = True,
                              scale: float = EXPORT_SCALE) -> None:
    """
    Enveloppe `st.plotly_chart` une fois pour toutes : chaque figure de
    l'application, quel que soit le module qui l'affiche, passe alors par
    WebGL + décimation + config d'export homogène — sans modifier les ~40
    appels existants un par un.

    Idempotent, et sans effet sur les figures déjà petites.
    Appeler juste après `use_profiler_theme()`.
    """
    global _HOOK_INSTALLED
    if st is None or _HOOK_INSTALLED:
        return
    original = st.plotly_chart

    def patched(figure_or_data, *args, **kwargs):
        fig = figure_or_data
        try:
            if hasattr(fig, "data") and hasattr(fig, "layout"):
                if thin:
                    fig = thin_line(fig)
                if webgl:
                    fig = to_webgl(fig)
                fig = cap_hover(fig)

                # Thème + police forcés SANS CONDITION : Plotly Express pose
                # toujours un template par défaut non vide sur chaque figure,
                # donc l'ancien test "template déjà présent ?" était presque
                # toujours vrai et empêchait le thème "profiler" de
                # s'appliquer — c'était la cause du "ça ne s'applique pas
                # partout". On écrase systématiquement, y compris pour les
                # modules qui n'importent jamais profiler_plot_theme et
                # appellent st.plotly_chart directement : cette fonction
                # remplace st.plotly_chart globalement pour tout le process.
                fig.update_layout(template="profiler")
                _force_ink_fonts(fig)

                # Mise en page pro adaptative pour toute figure 2D à un seul
                # panneau qui n'est pas déjà un subplot/3D/polaire (ex. le
                # heatmap biomarqueurs avec dendrogrammes, géré à part, est
                # ignoré ici) : carré pour scatter/heatmap, rectangle
                # paysage pour barres/boîtes/violons — voir `_plot_dims`.
                # use_container_width est alors désactivé pour que Streamlit
                # ne ré-étire pas la largeur et ne casse pas la mise en page.
                if _apply_square_layout(fig):
                    kwargs["use_container_width"] = False

                if "config" not in kwargs:
                    kwargs["config"] = plot_config(
                        kwargs.get("key") or "profiler_plot", scale=scale)
                else:
                    cfg = dict(kwargs["config"])
                    cfg.setdefault("displaylogo", False)
                    cfg.setdefault("displayModeBar", "hover")
                    # Ne jamais supprimer Autoscale si un module fournit sa config.
                    removed = list(cfg.get("modeBarButtonsToRemove", []))
                    cfg["modeBarButtonsToRemove"] = [
                        button for button in removed if button != "autoScale2d"
                    ]
                    cfg.setdefault("toImageButtonOptions",
                                   {"format": "png", "scale": scale})
                    kwargs["config"] = cfg
        except Exception:
            fig = figure_or_data
        return original(fig, *args, **kwargs)

    patched._profiler_wrapped = True
    st.plotly_chart = patched
    _HOOK_INSTALLED = True


def bootstrap(fast: bool = True) -> None:
    """Thème + accélérateur en un appel. À placer au démarrage de l'app."""
    use_profiler_theme()
    if fast:
        install_fast_plotly_chart()
