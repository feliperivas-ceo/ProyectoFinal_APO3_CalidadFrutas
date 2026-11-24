"""Configuración común del proyecto.

Todos los integrantes deben importar la semilla, las rutas y las etiquetas
desde este módulo para que los experimentos sean reproducibles y comparables.

Uso:
    from src.utils.config import SEED, PATHS, CLASES_CALIDAD, fijar_semilla
    fijar_semilla()
"""

from pathlib import Path
import os
import random

import numpy as np

# Semilla única para todo el proyecto (partición, modelos, augmentation)
SEED = 42

# Rutas del proyecto (relativas a la raíz del repositorio)
RAIZ = Path(__file__).resolve().parents[2]
PATHS = {
    "raw": RAIZ / "data" / "raw",
    "interim": RAIZ / "data" / "interim",
    "processed": RAIZ / "data" / "processed",
    "annotations": RAIZ / "data" / "annotations",
    "manifest": RAIZ / "data" / "annotations" / "manifest.csv",
    "results": RAIZ / "experiments" / "results",
    "figures": RAIZ / "experiments" / "figures",
    "checkpoints": RAIZ / "experiments" / "checkpoints",
}

# Carpeta donde cada integrante guarda las imágenes originales.
# Si las imágenes no están en data/raw, definir la variable de entorno
# APO3_DATA con la ruta (por ejemplo: set APO3_DATA=D:\U\APO3).
DATA_RAIZ = Path(os.environ.get("APO3_DATA", RAIZ / "data" / "raw"))

# Etiquetas definidas en docs/DEFINICION_ETIQUETAS.md
CLASES_CALIDAD = ["buena", "regular", "mala"]
CLASES_TAMANO = ["pequeno", "mediano", "grande"]
FRUTAS = ["banano", "granada", "guayaba", "lima", "manzana", "naranja"]
# archive2 (bancos de imágenes, licencia no verificada) queda fuera del modelo
FUENTES_MODELO = ["fruitnet", "propias"]

# Partición train / val / test
PROPORCIONES = {"train": 0.70, "val": 0.15, "test": 0.15}

# Tamaño de imagen para los modelos
TAMANO_IMAGEN = (128, 128)


def fijar_semilla(seed: int = SEED) -> None:
    """Fija la semilla de random, numpy y, si está instalado, PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def cargar_pesos(ruta, disp=None) -> dict:
    """Carga un checkpoint de PyTorch de forma segura (``weights_only=True``).

    ``torch.load`` con pickle completo ejecuta código arbitrario si el archivo es
    malicioso. Con ``weights_only=True`` solo se aceptan tensores, listas y
    diccionarios. Si un checkpoint antiguo trae otros objetos, se avisa y se
    carga con pickle completo: hazlo únicamente con archivos del Release del equipo.
    """
    import warnings

    import torch

    try:
        return torch.load(ruta, map_location=disp, weights_only=True)
    except Exception as e:  # pickle.UnpicklingError y similares
        warnings.warn(f"{ruta}: no se pudo cargar con weights_only=True ({e}). "
                      "Se usa pickle completo; verifica el SHA-256 del archivo.")
        return torch.load(ruta, map_location=disp, weights_only=False)
