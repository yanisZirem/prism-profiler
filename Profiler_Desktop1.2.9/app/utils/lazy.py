"""
lazy.py — imports différés (Profiler 1.2.9)
=========================================
Les bibliothèques lourdes (shap, eli5, gseapy, networkx, dask…) coûtent
plusieurs secondes d'import chacune au démarrage, alors qu'elles ne servent
qu'à un onglet précis. `LazyModule` se comporte comme le module, mais ne
l'importe qu'au premier accès à un attribut.

    shap = LazyModule("shap")
    shap.TreeExplainer(...)        # <- import réel ici, une seule fois

`lazy_callable("eli5", "explain_weights")` fait de même pour une fonction
ou une classe appelée directement (`explain_weights(...)`).

Contrainte : ne pas utiliser un LazyModule/lazy_callable dans un `isinstance`
ou comme clé de dictionnaire — uniquement pour l'appeler ou lire ses attributs.
"""

from __future__ import annotations

import importlib
import threading


class LazyModule:
    __slots__ = ("_name", "_mod", "_lock")

    def __init__(self, name: str):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_mod", None)
        object.__setattr__(self, "_lock", threading.Lock())

    def _load(self):
        mod = object.__getattribute__(self, "_mod")
        if mod is None:
            with object.__getattribute__(self, "_lock"):
                mod = object.__getattribute__(self, "_mod")
                if mod is None:
                    mod = importlib.import_module(object.__getattribute__(self, "_name"))
                    object.__setattr__(self, "_mod", mod)
        return mod

    def __getattr__(self, item):
        return getattr(self._load(), item)

    def __dir__(self):
        return dir(self._load())

    def __repr__(self):
        loaded = object.__getattribute__(self, "_mod") is not None
        return f"<LazyModule {object.__getattribute__(self, '_name')!r} loaded={loaded}>"


class _LazyCallable:
    __slots__ = ("_module", "_attr", "_obj")

    def __init__(self, module: str, attr: str):
        self._module, self._attr, self._obj = module, attr, None

    def _resolve(self):
        if self._obj is None:
            self._obj = getattr(importlib.import_module(self._module), self._attr)
        return self._obj

    def __call__(self, *args, **kwargs):
        return self._resolve()(*args, **kwargs)

    def __getattr__(self, item):
        return getattr(self._resolve(), item)

    def __repr__(self):
        return f"<lazy {self._module}.{self._attr}>"


def lazy_callable(module: str, attr: str) -> _LazyCallable:
    return _LazyCallable(module, attr)


def prewarm(*modules: str) -> threading.Thread:
    """Importe des modules en tâche de fond (le serveur reste réactif)."""
    def _run():
        for m in modules:
            try:
                importlib.import_module(m)
            except Exception:
                pass
    t = threading.Thread(target=_run, name="profiler-prewarm", daemon=True)
    t.start()
    return t
