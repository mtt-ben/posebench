"""Cache des matches sur disque (.npz) ; la clé inclut la méthode, la paire et les réglages.

Organisation : <matches_dir>/<méthode>-<empreinte>/<pair_id>.npz, avec un settings.json dans le
dossier de la méthode. L'empreinte est calculée à partir de TOUS les réglages du matcher
(matcher.settings()) : si on change un réglage, on obtient un autre dossier, et un ancien
résultat ne peut jamais être relu par erreur.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def settings_hash(settings):
    """Empreinte courte (8 caractères) et stable d'un dictionnaire de réglages."""
    text = json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


class MatchCache:
    def __init__(self, matches_dir, settings):
        self.settings = settings
        self.dir = Path(matches_dir) / f"{settings['method']}-{settings_hash(settings)}"

    def path(self, pair_id):
        return self.dir / f"{pair_id}.npz"

    def exists(self, pair_id):
        return self.path(pair_id).exists()

    def save(self, pair_id, result, time_s, gpu_mem_mb=float("nan")):
        """Sauvegarde pts1, pts2, scores, le temps de matching (s) et le pic de mémoire GPU (Mo)."""
        path = self.path(pair_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        settings_file = self.dir / "settings.json"
        if not settings_file.exists():
            settings_file.write_text(json.dumps(self.settings, indent=2, sort_keys=True), encoding="utf-8")
        # écriture dans un fichier temporaire puis renommage : un arrêt brutal ne laisse pas de fichier à moitié écrit
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, pts1=result["pts1"], pts2=result["pts2"], scores=result["scores"], time_s=time_s,
                 gpu_mem_mb=gpu_mem_mb)
        tmp.replace(path)

    def load(self, pair_id):
        with np.load(self.path(pair_id)) as data:
            return {"pts1": data["pts1"], "pts2": data["pts2"], "scores": data["scores"],
                    "time_s": float(data["time_s"]),
                    "gpu_mem_mb": float(data["gpu_mem_mb"]) if "gpu_mem_mb" in data else float("nan")}
