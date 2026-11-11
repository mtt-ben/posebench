"""Matchers : une classe par méthode, même interface (voir base.py).

Les classes sont importées seulement quand on en a besoin : SIFT n'a pas besoin de charger
PyTorch, et un paquet mal installé ne bloque que sa propre méthode.
"""

import importlib

# nom utilisé en ligne de commande et dans les résultats -> (module, classe)
MATCHERS = {
    "sift": ("posebench.matchers.sift", "SiftMatcher"),
    "sp_lightglue": ("posebench.matchers.sp_lightglue", "SuperPointLightGlueMatcher"),
    "loftr": ("posebench.matchers.loftr", "LoFTRMatcher"),
    "roma": ("posebench.matchers.roma", "RoMaMatcher"),
}


def matcher_class(name):
    if name not in MATCHERS:
        raise ValueError(f"matcher inconnu : {name} (disponibles : {sorted(MATCHERS)})")
    module, cls = MATCHERS[name]
    return getattr(importlib.import_module(module), cls)


def build_matcher(name, cfg):
    """Crée le matcher `name` avec les réglages de la config (charge les poids du réseau)."""
    return matcher_class(name)(cfg)
