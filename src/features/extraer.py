"""Extracción de características manuales de cada recorte.

Cada recorte tiene el fondo en negro, así que la máscara de la fruta es el
conjunto de píxeles distintos de (0, 0, 0). Todas las medidas se calculan
**solo dentro de la máscara**, para que el fondo no influya.

Grupos de características (vector de 75 dimensiones):

1. Color (HSV y CIELAB): media, desviación y asimetría de cada canal. El
   matiz H es un ángulo, así que se usa la media circular
   mu_H = atan2(mean(sin H), mean(cos H)) y la longitud resultante
   R = |mean(e^{iH})| como medida de dispersión.
2. Histogramas de color normalizados: H (16 bins), S (8) y V (8).
3. Defectos: fracción de píxeles oscuros (V < 0,25 y V < 0,15), pardos
   (H en 10-35°, S > 0,3, V < 0,6) y apagados (S < 0,2). Aproximan la
   fracción de superficie con defecto rho de la definición de etiquetas.
4. Textura:
   - LBP uniforme (P = 8, R = 1): histograma de 10 patrones locales.
   - GLCM (distancias 1 y 2, cuatro ángulos): contraste, disimilitud,
     homogeneidad, energía y correlación, promediadas.
   - Densidad de bordes (Canny) y varianza del laplaciano.
5. Forma: circularidad, solidez, relación de aspecto y excentricidad a partir
   de los momentos de segundo orden.

Uso:
    python -m src.features.extraer
Genera data/annotations/caracteristicas.csv.gz
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from tqdm import tqdm

from src.data.cargar import cargar_recortes
from src.utils.config import PATHS

LADO = 128
RUTA_SALIDA = PATHS["annotations"] / "caracteristicas.csv.gz"


def _cuadrar(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    lado = max(h, w)
    lienzo = np.zeros((lado, lado, 3), np.uint8)
    lienzo[(lado - h) // 2 : (lado - h) // 2 + h, (lado - w) // 2 : (lado - w) // 2 + w] = img
    return cv2.resize(lienzo, (LADO, LADO), interpolation=cv2.INTER_AREA)


def caracteristicas(rgb: np.ndarray) -> dict[str, float]:
    """Vector de características de un recorte RGB con fondo negro."""
    img = _cuadrar(rgb)
    mascara = img.max(axis=2) > 0
    if mascara.sum() < 30:
        raise ValueError("recorte casi vacío")
    f: dict[str, float] = {}

    # 1. Color
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    h = hsv[..., 0][mascara] * 2.0  # grados
    s = hsv[..., 1][mascara] / 255.0
    v = hsv[..., 2][mascara] / 255.0
    ang = np.deg2rad(h)
    c, sn = np.cos(ang).mean(), np.sin(ang).mean()
    f["H_media_sin"], f["H_media_cos"] = sn, c  # se guarda como seno y coseno (continuo)
    f["H_R"] = float(np.hypot(c, sn))
    for nombre, x in (("S", s), ("V", v)):
        f[f"{nombre}_media"], f[f"{nombre}_std"], f[f"{nombre}_asim"] = x.mean(), x.std(), float(skew(x))

    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)[mascara]
    for k, nombre in enumerate("Lab"):
        x = lab[:, k]
        f[f"{nombre}_media"], f[f"{nombre}_std"], f[f"{nombre}_asim"] = x.mean(), x.std(), float(skew(x))

    # 2. Histogramas normalizados
    for nombre, x, bins, rango in (("hH", h, 16, (0, 360)), ("hS", s, 8, (0, 1)), ("hV", v, 8, (0, 1))):
        hist, _ = np.histogram(x, bins=bins, range=rango)
        hist = hist / hist.sum()
        for i, val in enumerate(hist):
            f[f"{nombre}_{i:02d}"] = val

    # 3. Defectos
    f["frac_oscura_25"] = float((v < 0.25).mean())
    f["frac_oscura_15"] = float((v < 0.15).mean())
    f["frac_parda"] = float(((h >= 10) & (h <= 35) & (s > 0.3) & (v < 0.6)).mean())
    f["frac_apagada"] = float((s < 0.2).mean())

    # 4. Textura
    gris = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lbp = local_binary_pattern(gris, P=8, R=1, method="uniform")
    interior = cv2.erode(mascara.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    hist, _ = np.histogram(lbp[interior], bins=10, range=(0, 10))
    hist = hist / max(hist.sum(), 1)
    for i, val in enumerate(hist):
        f[f"lbp_{i}"] = val

    g = (gris // 8).astype(np.uint8)  # 32 niveles
    g[~mascara] = 0
    glcm = graycomatrix(g, distances=[1, 2], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True)
    glcm[0, :, :, :] = 0  # ignora pares con el fondo (nivel 0)
    glcm[:, 0, :, :] = 0
    glcm = glcm.astype(np.float64)
    glcm /= np.maximum(glcm.sum(axis=(0, 1), keepdims=True), 1)
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        f[f"glcm_{prop}"] = float(np.nan_to_num(graycoprops(glcm, prop)).mean())

    bordes = cv2.Canny(gris, 50, 150) > 0
    f["densidad_bordes"] = float(bordes[interior].mean()) if interior.any() else 0.0
    f["var_laplaciano"] = float(cv2.Laplacian(gris, cv2.CV_64F)[interior].var()) if interior.any() else 0.0

    # 5. Forma
    m8 = mascara.astype(np.uint8)
    contornos, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contornos, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    env = cv2.convexHull(cnt)
    per = cv2.arcLength(env, True)
    f["circularidad"] = 4 * np.pi * area / per**2 if per else 0.0
    f["solidez"] = area / cv2.contourArea(env) if cv2.contourArea(env) else 0.0
    x, y, w, hh = cv2.boundingRect(cnt)
    f["aspecto"] = min(w, hh) / max(w, hh)
    mom = cv2.moments(m8, binaryImage=True)
    mu20, mu02, mu11 = mom["mu20"], mom["mu02"], mom["mu11"]
    raiz = np.sqrt(4 * mu11**2 + (mu20 - mu02) ** 2)
    l1, l2 = (mu20 + mu02 + raiz) / 2, (mu20 + mu02 - raiz) / 2
    f["excentricidad"] = float(np.sqrt(1 - l2 / l1)) if l1 > 0 else 0.0
    return {k: float(val) for k, val in f.items()}


def _procesar(fila: tuple[str, str]) -> dict | None:
    id_recorte, ruta = fila
    img = cv2.imread(ruta)
    if img is None:
        return None
    try:
        return {"id_recorte": id_recorte, **caracteristicas(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))}
    except Exception:
        return None


def main() -> None:
    rec = cargar_recortes(split=None, solo_etiquetados=False)
    tareas = list(zip(rec["id_recorte"], rec["ruta_abs"]))
    with ProcessPoolExecutor(max_workers=10) as ex:
        filas = [r for r in tqdm(ex.map(_procesar, tareas, chunksize=64), total=len(tareas), desc="características") if r]
    X = pd.DataFrame(filas)
    meta = rec[["id_recorte", "fruta", "calidad", "tamano", "split", "grupo", "fuente"]]
    out = meta.merge(X, on="id_recorte")
    out.to_csv(RUTA_SALIDA, index=False, float_format="%.6g")
    n_feat = X.shape[1] - 1
    print(f"Recortes: {len(out)} de {len(rec)} | características por recorte: {n_feat}")
    print(f"Guardado en {RUTA_SALIDA}")


if __name__ == "__main__":
    main()
