"""Carga común de los recortes para todos los modelos.

Los tres integrantes deben leer los datos con estas funciones, para entrenar
y evaluar exactamente sobre la misma partición.

Ejemplos:
    from src.data.cargar import cargar_recortes, leer_imagen, CALIDAD_A_ID

    train = cargar_recortes("train")          # DataFrame con rutas y etiquetas
    img = leer_imagen(train.iloc[0]["ruta_abs"], tamano=(128, 128))
    y = train["calidad"].map(CALIDAD_A_ID)

    # PyTorch (CNN):
    from src.data.cargar import RecortesDataset
    ds = RecortesDataset("train", transform=mi_transformacion)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.utils.config import CLASES_CALIDAD, CLASES_TAMANO, FRUTAS, FUENTES_MODELO, PATHS, TAMANO_IMAGEN

RUTA_RECORTES = PATHS["annotations"] / "recortes.csv"
CALIDAD_A_ID = {c: i for i, c in enumerate(CLASES_CALIDAD)}
TAMANO_A_ID = {c: i for i, c in enumerate(CLASES_TAMANO)}


def cargar_recortes(
    split: str | list[str] | None = None,
    solo_etiquetados: bool = True,
    frutas: list[str] | None = FRUTAS,
    fuentes: list[str] | None = FUENTES_MODELO,
) -> pd.DataFrame:
    """Devuelve los recortes aceptados (estado ok) de uno o varios subconjuntos.

    split: "train", "val", "test", "externo", una lista de ellos o None (todos).
    solo_etiquetados: si es True, excluye los recortes sin etiqueta de calidad.
    frutas: frutas a incluir (por defecto las 6 del proyecto; None = todas).
    fuentes: fuentes a incluir (por defecto FruitNet y fotos propias; None = todas).
    """
    rec = pd.read_csv(RUTA_RECORTES)
    rec = rec[rec["estado"] == "ok"]
    if fuentes is not None:
        rec = rec[rec["fuente"].isin(fuentes)]
    if split is not None:
        rec = rec[rec["split"].isin([split] if isinstance(split, str) else split)]
    if solo_etiquetados:
        rec = rec[rec["calidad"].isin(CLASES_CALIDAD)]
    if frutas is not None:
        rec = rec[rec["fruta"].isin(frutas)]
    rec = rec.copy()
    rec["ruta_abs"] = rec["ruta_recorte"].map(lambda r: str(PATHS["interim"] / r))
    return rec.reset_index(drop=True)


def leer_imagen(ruta: str | Path, tamano: tuple[int, int] | None = TAMANO_IMAGEN, cuadrada: bool = True) -> np.ndarray:
    """Lee un recorte en RGB (uint8).

    cuadrada: rellena con negro hasta hacerla cuadrada antes de redimensionar,
    para no deformar la fruta (el fondo de los recortes ya es negro).
    """
    img = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"No se pudo leer {ruta}. ¿Generaste los recortes con src.data.recortes?")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if cuadrada:
        h, w = img.shape[:2]
        lado = max(h, w)
        lienzo = np.zeros((lado, lado, 3), np.uint8)
        y0, x0 = (lado - h) // 2, (lado - w) // 2
        lienzo[y0 : y0 + h, x0 : x0 + w] = img
        img = lienzo
    if tamano is not None:
        img = cv2.resize(img, tamano, interpolation=cv2.INTER_AREA)
    return img


def pesos_por_clase(etiquetas: pd.Series) -> dict:
    """Pesos inversamente proporcionales a la frecuencia: w_c = N / (K * n_c)."""
    conteo = etiquetas.value_counts()
    return {c: len(etiquetas) / (len(conteo) * n) for c, n in conteo.items()}


try:
    import torch
    from torch.utils.data import Dataset

    class RecortesDataset(Dataset):
        """Dataset de PyTorch sobre los recortes de un subconjunto.

        Devuelve (imagen, calidad_id, tamano_id). La imagen es un tensor
        float en [0, 1] con forma (3, H, W), salvo que ``transform`` la cambie.
        """

        def __init__(self, split, transform=None, tamano=TAMANO_IMAGEN, frutas=FRUTAS):
            self.df = cargar_recortes(split, solo_etiquetados=True, frutas=frutas)
            self.transform = transform
            self.tamano = tamano

        def __len__(self):
            return len(self.df)

        def __getitem__(self, i):
            fila = self.df.iloc[i]
            img = leer_imagen(fila["ruta_abs"], self.tamano)
            if self.transform is not None:
                img = self.transform(img)
            else:
                img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            calidad = CALIDAD_A_ID[fila["calidad"]]
            tamano = TAMANO_A_ID.get(fila["tamano"], -1)
            return img, calidad, tamano

except ImportError:  # PyTorch no instalado: el resto del módulo sigue funcionando
    pass
