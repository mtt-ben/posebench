"""Métriques : AUC de pose @5/10/20°, erreur médiane, taux d'échec, écart de domaine."""

import numpy as np


def pose_error_deg(err_R, err_t, success, error_if_failed):
    """Erreur de pose d'une paire = la plus grande des deux erreurs ; une paire ratée vaut error_if_failed."""
    if not success:
        return float(error_if_failed)
    return float(max(err_R, err_t))


def pose_auc(errors, thresholds):
    """AUC de la courbe « fraction de paires dont l'erreur est sous x », pour x de 0 au seuil.

    Implémentation standard de SuperGlue / LoFTR / LightGlue (interpolation linéaire entre
    les erreurs triées), pour que nos chiffres soient comparables à ceux des articles.
    Renvoie un dictionnaire {seuil: AUC entre 0 et 1}.
    """
    errors = np.sort(np.asarray(errors, float))
    if errors.size == 0:
        raise ValueError("aucune erreur fournie")
    recall = np.arange(1, len(errors) + 1) / len(errors)
    errors = np.concatenate([[0.0], errors])
    recall = np.concatenate([[0.0], recall])
    aucs = {}
    for t in thresholds:
        last = np.searchsorted(errors, t)
        e = np.concatenate([errors[:last], [t]])
        r = np.concatenate([recall[:last], [recall[last - 1]]])
        aucs[t] = float(np.trapezoid(r, x=e) / t)
    return aucs


def summarize(pose_errors, successes, thresholds):
    """Résumé d'un groupe de paires (une méthode, un dataset, un niveau).

    pose_errors : erreurs de pose (déjà à error_if_failed pour les échecs) ;
    successes : booléens, False si aucune pose n'a pu être estimée.
    """
    pose_errors = np.asarray(pose_errors, float)
    successes = np.asarray(successes, bool)
    summary = {f"auc@{t}": v for t, v in pose_auc(pose_errors, thresholds).items()}
    summary["median_error"] = float(np.median(pose_errors))
    summary["failure_rate"] = float(1.0 - successes.mean())
    summary["n_pairs"] = int(len(pose_errors))
    return summary


def domain_gap(score_medical, score_natural):
    """Écart de domaine : score sur le jeu médical moins score sur ETH3D (négatif = dégradation)."""
    return float(score_medical - score_natural)
