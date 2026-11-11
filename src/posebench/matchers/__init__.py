"""Matchers : une classe par méthode, même interface (voir base.py)."""

from posebench.matchers.sift import SiftMatcher

# nom utilisé en ligne de commande et dans les résultats -> classe
MATCHERS = {"sift": SiftMatcher}


def build_matcher(name, cfg):
    """Crée le matcher `name` avec les réglages de la config."""
    if name not in MATCHERS:
        raise ValueError(f"matcher inconnu : {name} (disponibles : {sorted(MATCHERS)})")
    return MATCHERS[name](cfg)
