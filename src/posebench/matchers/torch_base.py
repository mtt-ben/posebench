"""Outils communs aux matchers par réseau de neurones (PyTorch) : appareil, conversions, GPU."""

import numpy as np
import torch

from posebench.matchers.base import Matcher


def pick_device(name):
    """'auto' -> cuda si un GPU est disponible, sinon cpu ; sinon le nom donné."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class TorchMatcher(Matcher):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.device = pick_device(cfg["matching"]["device"])
        self.seed = int(cfg["seed"])

    def settings(self):
        # l'appareil n'entre pas dans la clé du cache (même résultat attendu sur CPU et GPU)
        return super().settings()

    def reset_peak_memory(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def peak_memory_mb(self):
        if self.device.type == "cuda":
            return torch.cuda.max_memory_allocated(self.device) / 2**20
        return float("nan")


def to_numpy(t):
    return t.detach().float().cpu().numpy()


def empty_result():
    return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
