"""Segmentación de frutas individuales con visión por computadora clásica.

Idea principal: el fondo se estima a partir del borde de la imagen. Se agrupan
los colores del borde (espacio CIELAB) con k-means, y cada píxel recibe como
puntaje su distancia de color al centro de fondo más cercano. Los píxeles
lejanos del fondo se consideran fruta (umbral de Otsu). Después se limpia la
máscara con morfología, se rellenan huecos y se separan las frutas que se
tocan con la transformada de distancia y watershed.

Para cada fruta detectada se devuelve su máscara, su caja delimitadora y el
diámetro equivalente normalizado:

    d_norm = 2 * sqrt(A / pi) / sqrt(H * W)

donde A es el área de la máscara en píxeles y H, W el alto y ancho de la
imagen. Al dividir por sqrt(H * W) la medida no depende de la resolución.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

LADO_TRABAJO = 512        # se reduce la imagen a este lado máximo para segmentar
K_FONDO = 3               # colores de fondo a estimar en el borde
FRAC_BORDE = 0.06         # grosor del borde usado para estimar el fondo
PESO_LUMINANCIA = 0.5     # menos peso al brillo: tolera sombras
AREA_MIN = 0.01           # área mínima de una fruta (fracción de la imagen)
UMBRAL_PICOS = 0.70       # para separar frutas que se tocan (fracción del máximo)


@dataclass
class Fruta:
    mascara: np.ndarray      # bool, tamaño de la imagen de trabajo
    caja: tuple[int, int, int, int]  # x, y, ancho, alto (imagen de trabajo)
    area_frac: float         # área / (H * W)
    diametro_norm: float
    circularidad: float      # 4*pi*A / P^2, con P de la envolvente convexa (1 = círculo)
    solidez: float           # A / área de la envolvente convexa
    toca_borde: bool


def _redimensionar(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    escala = LADO_TRABAJO / max(h, w)
    if escala < 1:
        rgb = cv2.resize(rgb, (round(w * escala), round(h * escala)), interpolation=cv2.INTER_AREA)
    return rgb


def mapa_distancia_fondo(rgb: np.ndarray) -> np.ndarray:
    """Distancia de color de cada píxel al fondo estimado en el borde (CIELAB)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= PESO_LUMINANCIA
    h, w = lab.shape[:2]
    b = max(4, int(FRAC_BORDE * min(h, w)))
    borde = np.concatenate(
        [lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[b:-b, :b].reshape(-1, 3), lab[b:-b, -b:].reshape(-1, 3)]
    )
    criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(0)
    _, _, centros = cv2.kmeans(borde, K_FONDO, None, criterio, 3, cv2.KMEANS_PP_CENTERS)
    pix = lab.reshape(-1, 1, 3)
    dist = np.sqrt(((pix - centros[None]) ** 2).sum(-1)).min(1)
    return dist.reshape(h, w)


def _rellenar_huecos(mascara: np.ndarray) -> np.ndarray:
    m = mascara.astype(np.uint8)
    contornos, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lleno = np.zeros_like(m)
    cv2.drawContours(lleno, contornos, -1, 1, thickness=cv2.FILLED)
    return lleno.astype(bool)


def _separar_tocadas(componente: np.ndarray) -> list[np.ndarray]:
    """Separa frutas pegadas con transformada de distancia + watershed."""
    dist = cv2.distanceTransform(componente.astype(np.uint8), cv2.DIST_L2, 5)
    picos = (dist > UMBRAL_PICOS * dist.max()).astype(np.uint8)
    n, marcadores = cv2.connectedComponents(picos)
    if n <= 2:  # fondo + un solo pico: una sola fruta
        return [componente]
    marcadores = marcadores + 1
    marcadores[~componente] = 0
    marcadores[componente & (picos == 0)] = 0
    relieve = cv2.cvtColor((255 * (1 - dist / dist.max())).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.watershed(relieve, marcadores)
    return [(marcadores == i) & componente for i in range(2, n + 1)]


def _describir(mascara: np.ndarray) -> Fruta:
    h, w = mascara.shape
    area = float(mascara.sum())
    contornos, _ = cv2.findContours(mascara.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contornos, key=cv2.contourArea)
    # Se usa el perímetro de la envolvente convexa: el contorno pixelado de
    # imágenes pequeñas infla el perímetro y subestima la circularidad.
    envolvente = cv2.convexHull(c)
    perimetro = cv2.arcLength(envolvente, True)
    casco = cv2.contourArea(envolvente)
    x, y, bw, bh = cv2.boundingRect(c)
    return Fruta(
        mascara=mascara,
        caja=(x, y, bw, bh),
        area_frac=area / (h * w),
        diametro_norm=2 * np.sqrt(area / np.pi) / np.sqrt(h * w),
        circularidad=4 * np.pi * area / perimetro**2 if perimetro else 0.0,
        solidez=area / casco if casco else 0.0,
        toca_borde=x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1,
    )


def refinar_grabcut(img: np.ndarray, mascara: np.ndarray, iteraciones: int = 4) -> np.ndarray:
    """Refina la máscara inicial con GrabCut (modelo de mezcla de gaussianas
    de color para fruta y fondo, resuelto con cortes de grafo).

    Inicialización: el interior erosionado de la máscara es fruta segura, la
    máscara es fruta probable, un anillo alrededor es fondo probable y el
    resto es fondo seguro.
    """
    h, w = mascara.shape
    k = max(5, (min(h, w) // 40) | 1)
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m8 = mascara.astype(np.uint8)
    interior = cv2.erode(m8, nucleo, iterations=2).astype(bool)
    anillo = cv2.dilate(m8, nucleo, iterations=3).astype(bool)

    gc = np.full((h, w), cv2.GC_BGD, np.uint8)
    gc[anillo] = cv2.GC_PR_BGD
    gc[mascara] = cv2.GC_PR_FGD
    gc[interior] = cv2.GC_FGD
    if not (gc == cv2.GC_FGD).any() or not (gc == cv2.GC_BGD).any():
        return mascara
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), gc, None, bgd, fgd, iteraciones, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return mascara
    refinada = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    refinada = cv2.morphologyEx(refinada.astype(np.uint8), cv2.MORPH_OPEN, nucleo)
    return _rellenar_huecos(refinada)


def segmentar(rgb: np.ndarray, separar: bool = True, refinar: bool = True) -> tuple[np.ndarray, list[Fruta]]:
    """Segmenta las frutas de una imagen RGB.

    Devuelve la imagen de trabajo (redimensionada) y la lista de frutas,
    ordenadas de mayor a menor área.

    separar: si es False no se dividen componentes pegados (útil para
    bananos, cuya forma alargada genera falsos cortes).
    """
    img = _redimensionar(rgb)
    h, w = img.shape[:2]
    dist = mapa_distancia_fondo(img)
    d8 = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mascara = cv2.threshold(d8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    k = max(3, (min(h, w) // 100) | 1)
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, nucleo, iterations=2)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, nucleo, iterations=3)
    mascara = _rellenar_huecos(mascara)
    if refinar and mascara.any():
        mascara = refinar_grabcut(img, mascara)

    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(mascara.astype(np.uint8))
    frutas: list[Fruta] = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < AREA_MIN * h * w:
            continue
        comp = etiquetas == i
        partes = _separar_tocadas(comp) if separar else [comp]
        for p in partes:
            if p.sum() >= AREA_MIN * h * w:
                frutas.append(_describir(_rellenar_huecos(p)))
    frutas.sort(key=lambda f: f.area_frac, reverse=True)
    return img, frutas


def recortar(img: np.ndarray, fruta: Fruta, margen: float = 0.08, fondo_negro: bool = True) -> np.ndarray:
    """Recorta una fruta con un margen; opcionalmente pone el fondo en negro."""
    h, w = img.shape[:2]
    x, y, bw, bh = fruta.caja
    mx, my = int(margen * bw), int(margen * bh)
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(w, x + bw + mx), min(h, y + bh + my)
    recorte = img[y0:y1, x0:x1].copy()
    if fondo_negro:
        recorte[~fruta.mascara[y0:y1, x0:x1]] = 0
    return recorte
