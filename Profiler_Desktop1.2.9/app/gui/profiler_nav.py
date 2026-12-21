"""
profiler_nav.py — navigation paresseuse + mémoire des widgets  (Profiler 1.2.9)
=============================================================================

POURQUOI
--------
Avec `st.tabs()`, Streamlit exécute le corps de TOUS les onglets à CHAQUE
interaction, même ceux qu'on ne regarde pas. Dans Profiler (9 onglets,
~9 000 lignes d'interface), un simple clic dans « Data Viz » recalculait donc
aussi Data Lab, AI Modeling, Biomarkers, Enrichment, Survival…

Ce module remplace la barre d'onglets par une navigation à état
(`st.radio` stylé en barre d'onglets) : seul le corps de l'onglet ACTIF est
exécuté. Les données, modèles et résultats vivent dans `st.session_state`
sous des clés explicites : ils survivent au changement d'onglet.

MÉMOIRE DES WIDGETS
-------------------
Streamlit oublie la valeur d'un widget dès qu'il n'est pas affiché pendant un
run. Sans précaution, quitter « Data Viz » puis y revenir remettrait tous ses
sélecteurs à leur valeur par défaut. `install_widget_memory()` enveloppe les
widgets « simples » (selectbox, radio, slider, number_input, text_input,
checkbox, multiselect, toggle…) : leur dernière valeur est mémorisée par
session (jamais partagée entre utilisateurs) et restaurée quand le widget
réapparaît.

Garde-fous :
  • seuls les widgets AVEC `key=` sont concernés ;
  • boutons, file_uploader, data_editor… ne sont jamais touchés ;
  • la valeur n'est restaurée que si elle est encore valide (toujours dans
    `options`, toujours entre `min_value` et `max_value`) ;
  • si le code supprime lui-même une clé (`del st.session_state[k]`) pour
    réinitialiser un widget, la mémoire de cette clé est oubliée aussi.

Aucun `st.cache_data` : rien n'est partagé entre sessions.
"""

from __future__ import annotations

import functools
import inspect

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

_MEMORY_KEY = "_pf_widget_memory"
_OPTION_WIDGETS = ("selectbox", "radio", "select_slider", "multiselect")
_VALUE_WIDGETS = ("slider", "number_input", "text_input", "text_area",
                  "checkbox", "toggle", "color_picker")
_INSTALLED = False


# ─────────────────────────────────────────────────────────────────────────────
# Mémoire des widgets
# ─────────────────────────────────────────────────────────────────────────────
def _memory() -> dict:
    mem = st.session_state.get(_MEMORY_KEY)
    if mem is None:
        mem = {}
        st.session_state[_MEMORY_KEY] = mem
    return mem


def forget_widget_memory() -> None:
    """À appeler lors d'une réinitialisation complète de la session."""
    st.session_state[_MEMORY_KEY] = {}


def _bound(original, dg, args, kwargs) -> dict:
    try:
        return dict(inspect.signature(original).bind_partial(dg, *args, **kwargs).arguments)
    except Exception:
        return {}


def _is_valid(name: str, saved, params: dict) -> bool:
    """La valeur mémorisée est-elle encore acceptable pour ce widget ?"""
    try:
        if name in ("selectbox", "radio", "select_slider"):
            options = list(params.get("options", []))
            return saved in options
        if name == "multiselect":
            options = list(params.get("options", []))
            return all(v in options for v in saved)
        if name in ("slider", "number_input"):
            lo, hi = params.get("min_value"), params.get("max_value")
            vals = saved if isinstance(saved, (list, tuple)) else (saved,)
            for v in vals:
                if lo is not None and v < lo:
                    return False
                if hi is not None and v > hi:
                    return False
            return True
        return True
    except Exception:
        return False


def _make_wrapper(name: str, original):
    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        key = kwargs.get("key")
        use_memory = isinstance(key, str)
        if use_memory:
            mem = _memory()
            if key not in st.session_state and key in mem:
                saved = mem[key]
                if _is_valid(name, saved, _bound(original, self, args, kwargs)):
                    try:
                        st.session_state[key] = saved
                    except Exception:
                        pass
        out = original(self, *args, **kwargs)
        if use_memory:
            try:
                if out is not None or name in _VALUE_WIDGETS:
                    mem[key] = list(out) if name == "multiselect" else out
            except Exception:
                pass
        return out

    wrapper._pf_memory_wrapped = True
    return wrapper


def install_widget_memory() -> None:
    """Idempotent : à appeler une fois au démarrage du script."""
    global _INSTALLED
    if _INSTALLED:
        return

    for name in _OPTION_WIDGETS + _VALUE_WIDGETS:
        original = getattr(DeltaGenerator, name, None)
        if original is None or getattr(original, "_pf_memory_wrapped", False):
            continue
        wrapper = _make_wrapper(name, original)
        setattr(DeltaGenerator, name, wrapper)
        # `st.selectbox` & co. sont des méthodes liées capturées à l'import de
        # streamlit : patcher la classe ne suffit pas, on remplace aussi
        # l'attribut du module (sinon les appels `st.xxx(...)` y échappent).
        setattr(st, name, functools.partial(wrapper, st._main))

    # Quand le code supprime une clé pour réinitialiser un widget, la mémoire
    # ne doit pas la ressusciter.
    try:
        from streamlit.runtime.state.session_state_proxy import SessionStateProxy
        if not getattr(SessionStateProxy.__delitem__, "_pf_wrapped", False):
            _orig_del = SessionStateProxy.__delitem__

            def _del(self, key):
                try:
                    mem = st.session_state.get(_MEMORY_KEY)
                    if isinstance(mem, dict):
                        mem.pop(key, None)
                except Exception:
                    pass
                return _orig_del(self, key)

            _del._pf_wrapped = True
            SessionStateProxy.__delitem__ = _del
    except Exception:
        pass

    _INSTALLED = True


# ─────────────────────────────────────────────────────────────────────────────
# Navigation
# ─────────────────────────────────────────────────────────────────────────────
def render_nav(labels, key: str = "_main_nav", container_key: str = "pf_mainnav") -> int:
    """Affiche la barre d'onglets et renvoie l'indice de l'onglet actif."""
    labels = list(labels)
    if st.session_state.get(key) not in labels:
        st.session_state[key] = labels[0]
    with st.container(key=container_key):
        choice = st.radio("Navigation", labels, key=key, horizontal=True,
                          label_visibility="collapsed")
    return labels.index(choice)


def go_to(label: str, key: str = "_main_nav"):
    """Callback `on_click` : bascule vers un onglet depuis un bouton."""
    def _cb():
        st.session_state[key] = label
    return _cb


def recall(key: str, default=None):
    """Valeur d'un widget même si son onglet n'est pas affiché dans ce run
    (Streamlit supprime l'état des widgets non rendus ; la mémoire, elle, le garde)."""
    if key in st.session_state:
        return st.session_state[key]
    return _memory().get(key, default)


# ─────────────────────────────────────────────────────────────────────────────
# Sous-onglets paresseux
# ─────────────────────────────────────────────────────────────────────────────
def lazy_tabs(labels, key: str):
    """
    Remplace `st.tabs(labels)` : affiche une barre de sous-onglets et renvoie
    une liste de booléens, True pour le seul sous-onglet actif.

        (a, b, c) = lazy_tabs([...], key="_lt_xxx")
        if a: ...        # au lieu de  with a: ...

    Seul le sous-onglet actif est exécuté (st.tabs exécutait tous les corps),
    et la sélection survit aux ré-exécutions (formulaires, boutons…).
    """
    labels = list(labels)
    if len(labels) == 1:
        return [True]
    if st.session_state.get(key) not in labels:
        st.session_state[key] = labels[0]
    with st.container(key=f"pf_subnav_{key.strip('_')}"):
        choice = st.radio("Section", labels, key=key, horizontal=True,
                          label_visibility="collapsed")
    return [lbl == choice for lbl in labels]
