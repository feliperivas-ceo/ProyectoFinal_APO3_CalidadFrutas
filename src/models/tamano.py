"""Estimación del tamaño relativo de la fruta (pequeño, mediano, grande).

El enunciado acepta dos salidas: una clase de tamaño o el diámetro normalizado.
Este módulo entrega las dos.

**¿Por qué no lo predice la CNN?** La CNN recibe el recorte de la fruta
redimensionado a 128 x 128, así que una fruta pequeña y una grande llegan con
el mismo tamaño en píxeles: la escala se pierde al recortar. El tamaño solo se
puede medir en la foto original, sobre la máscara de segmentación. Por eso se
usa una regla geométrica en lugar de un modelo aprendido.

**Diámetro normalizado** (el mismo de ``src/data/segmentacion.py``):

    d_norm = 2 * sqrt(A / pi) / sqrt(H * W)

donde A es el área de la máscara en píxeles y H, W el alto y ancho de la foto.
Es el diámetro de un círculo con la misma área que la fruta, dividido por el
lado de un cuadrado con la misma área que la foto, de modo que no depende de la
resolución de la cámara.

**Clase de tamaño.** Un banano y una lima no tienen el mismo diámetro, así que
los umbrales se calculan por fruta: los terciles q1 y q2 de d_norm en el
conjunto de entrenamiento.

    tamaño = pequeño  si d_norm <= q1(fruta)
             mediano  si q1(fruta) < d_norm <= q2(fruta)
             grande   si d_norm > q2(fruta)

La fruta la predice la segunda cabeza de la CNN (``src/models/cnn.py``). Si no
se conoce, se usan los terciles de todas las frutas juntas.

Limitación: es un tamaño **relativo a la foto**. La misma fruta fotografiada
más cerca da un d_norm mayor. Para medir centímetros haría falta un objeto de
referencia o una distancia fija entre la cámara y la fruta.

Uso:
    from src.models.tamano import calcular_umbrales, clasificar_tamano, guardar_umbrales, cargar_umbrales
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import CLASES_TAMANO, FRUTAS, PATHS

RUTA_UMBRALES = PATHS["results"] / "umbrales_tamano.json"
TODAS = "todas"


def diametro_normalizado(mascara: np.ndarray) -> float:
    """d_norm de una máscara booleana con el tamaño de la foto completa."""
    h, w = mascara.shape[:2]
    area = float(np.count_nonzero(mascara))
    return 2 * np.sqrt(area / np.pi) / np.sqrt(h * w)


def calcular_umbrales(rec: pd.DataFrame, split: str = "train") -> dict:
    """Terciles de d_norm por fruta, calculados solo con los recortes de ``split``.

    Devuelve {fruta: {"q1": ..., "q2": ..., "n": ...}} e incluye la clave
    "todas" para cuando no se conoce la fruta.
    """
    base = rec[(rec["estado"] == "ok") & (rec["split"] == split) & rec["diametro_norm"].notna()]
    umbrales = {}
    for nombre, sub in [*base.groupby("fruta"), (TODAS, base[base["fruta"].isin(FRUTAS)])]:
        if nombre != TODAS and nombre not in FRUTAS:
            continue
        q1, q2 = sub["diametro_norm"].quantile([1 / 3, 2 / 3])
        umbrales[nombre] = {"q1": round(float(q1), 5), "q2": round(float(q2), 5), "n": int(len(sub))}
    return umbrales


def clasificar_tamano(d_norm: float, fruta: str | None, umbrales: dict) -> str:
    """Clase de tamaño a partir del diámetro normalizado y la fruta."""
    if d_norm is None or not np.isfinite(d_norm):
        return "desconocido"
    u = umbrales.get(fruta) or umbrales[TODAS]
    if d_norm <= u["q1"]:
        return CLASES_TAMANO[0]
    if d_norm <= u["q2"]:
        return CLASES_TAMANO[1]
    return CLASES_TAMANO[2]


def clasificar_tabla(d_norm: pd.Series, frutas: pd.Series, umbrales: dict) -> pd.Series:
    """Versión vectorizada de ``clasificar_tamano`` para un DataFrame."""
    return pd.Series([clasificar_tamano(d, f, umbrales) for d, f in zip(d_norm, frutas)], index=d_norm.index)


def guardar_umbrales(umbrales: dict, ruta: Path = RUTA_UMBRALES) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(umbrales, f, ensure_ascii=False, indent=2)


def cargar_umbrales(ruta: Path = RUTA_UMBRALES) -> dict:
    """Lee los umbrales guardados. Si no existen, los calcula desde recortes.csv."""
    if Path(ruta).exists():
        with open(ruta, encoding="utf-8") as f:
            return json.load(f)
    return calcular_umbrales(pd.read_csv(PATHS["annotations"] / "recortes.csv"))


if __name__ == "__main__":
    u = calcular_umbrales(pd.read_csv(PATHS["annotations"] / "recortes.csv"))
    guardar_umbrales(u)
    print(pd.DataFrame(u).T.to_string())
    print("Umbrales guardados en", RUTA_UMBRALES)
