"""Étape 0 : vérifie l'environnement (Python, PyTorch, GPU) et l'import des 4 paquets de matching.

Usage : python scripts/00_check_env.py
"""

import importlib
import platform
import sys

# (nom affiché, nom du module à importer)
PACKAGES = [
    ("opencv", "cv2"),
    ("kornia", "kornia"),
    ("lightglue", "lightglue"),
    ("romatch", "romatch"),
]


def check_python():
    print(f"Python      : {platform.python_version()} ({sys.executable})")


def check_torch():
    """Affiche PyTorch, CUDA et le GPU ; renvoie True si le GPU est utilisable."""
    try:
        import torch
    except ImportError as err:
        print(f"PyTorch     : ❌ non installé ({err})")
        return False
    print(f"PyTorch     : {torch.__version__}")
    print(f"CUDA (build): {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("GPU         : ❌ CUDA indisponible (pilote NVIDIA absent ?) -> calculs sur CPU")
        return False
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"GPU {i}       : ✅ {props.name}, {props.total_memory / 1024**3:.1f} Go")
    return True


def check_packages():
    """Essaie d'importer chaque paquet ; renvoie la liste de ceux qui échouent."""
    missing = []
    for name, module in PACKAGES:
        try:
            mod = importlib.import_module(module)
            version = getattr(mod, "__version__", "version inconnue")
            print(f"{name:<12}: ✅ {version}")
        except Exception as err:  # on veut voir toute erreur, pas seulement ImportError
            print(f"{name:<12}: ❌ {type(err).__name__}: {err}")
            missing.append(name)
    return missing


def main():
    print("=== Environnement posebench ===")
    check_python()
    gpu_ok = check_torch()
    print("--- Paquets de matching ---")
    missing = check_packages()

    print("--- Bilan ---")
    if not gpu_ok:
        print("⚠️  Pas de GPU utilisable.")
    if missing:
        print(f"⚠️  Paquets manquants : {', '.join(missing)}")
    if gpu_ok and not missing:
        print("✅ Tout est prêt.")
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
