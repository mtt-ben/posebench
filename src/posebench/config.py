"""Lecture du fichier de réglages commun (configs/default.yaml)."""

from pathlib import Path

import yaml

# Racine du dépôt : src/posebench/config.py -> remonter de 3 niveaux
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def load_config(path=None):
    """Lit le fichier YAML de réglages et le renvoie sous forme de dictionnaire."""
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
