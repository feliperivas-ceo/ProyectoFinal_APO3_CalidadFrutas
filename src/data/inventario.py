"""Inventario de imágenes y construcción del manifiesto del proyecto.

Recorre las fuentes de datos válidas, extrae metadatos de cada imagen y
genera ``data/annotations/manifest.csv``. Ese archivo es la base común para
el EDA, la segmentación, la partición y el entrenamiento de todos los modelos.

Por cada imagen se registra:
    - fuente, fruta y calidad (según la carpeta de origen)
    - ancho, alto, formato y si está en escala de grises
    - hash MD5 (duplicados exactos) y hash perceptual (duplicados visuales)
    - grupo de ráfaga: fotos tomadas casi al mismo tiempo de la misma fruta.
      La partición train/val/test se hace por grupo para evitar fuga de datos.

Uso (desde la raíz del repositorio):
    python -m src.data.inventario --raiz "D:/U/APO3"
"""

from __future__ import annotations

import argparse
import hashlib
import re
from datetime import datetime
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from tqdm import tqdm

from src.utils.config import DATA_RAIZ, PATHS

register_heif_opener()

EXTENSIONES = {".jpg", ".jpeg", ".png", ".heic"}

# Nombre de carpeta original -> nombre de fruta en español
FRUTAS_ES = {
    "apple": "manzana",
    "banana": "banano",
    "guava": "guayaba",
    "lime": "lima",
    "lemon": "lima",
    "orange": "naranja",
    "pomegranate": "granada",
    "peach": "durazno",
    "strawberry": "fresa",
    "mango": "mango",
}

# Fuentes válidas. Se excluyen a propósito "Processed Images_Fruits" y
# "archive1", que son copias exactas de FruitNetDataset.
FUENTES = {
    "fruitnet": "FruitNetIndian_Fruits/FruitNetDataset",
    "archive2": "archive2",
    "propias": "Photos of Fruits and Vegetables _ APO III",
}

# Separación máxima entre fotos para considerarlas de la misma ráfaga.
# Se probaron 5, 10, 20 y 60 s: con 60 s una sola ráfaga llegaba a reunir
# toda una clase; con 10 s ninguna supera ~36 % de su clase.
MAX_SEGUNDOS_RAFAGA = 10
# Los nombres tipo IMG_1234 solo traen un contador, no la hora. Encadenarlos
# unía cientos de fotos en un solo grupo, así que cada uno inicia su propio
# grupo y las casi-copias se unen después por hash perceptual.
MAX_SALTO_CONTADOR = 0.5
# Distancia de Hamming máxima entre hashes perceptuales para unir grupos
MAX_DIST_PHASH = 4


def _fruta_desde(nombre: str) -> str:
    """Traduce un nombre de carpeta (Apple_Good, peaches, banana...) a español."""
    clave = nombre.lower().split("_")[0].rstrip("s")
    clave = {"peache": "peach", "strawberrie": "strawberry"}.get(clave, clave)
    return FRUTAS_ES.get(clave, clave)


def etiquetas_desde_ruta(fuente: str, rel: Path) -> tuple[str, str]:
    """Devuelve (fruta, calidad) a partir de la ruta relativa a la fuente."""
    partes = rel.parts
    if fuente == "fruitnet":
        carpeta_calidad, carpeta_fruta = partes[0], partes[1]
        if carpeta_calidad.startswith("Good"):
            return _fruta_desde(carpeta_fruta), "buena"
        if carpeta_calidad.startswith("Bad"):
            return _fruta_desde(carpeta_fruta), "mala"
        return _fruta_desde(carpeta_fruta), "mixta"  # varias frutas, sin etiqueta individual
    if fuente == "archive2":
        estado, fruta = partes[0].split("_")[:2]
        return _fruta_desde(fruta), "buena" if estado == "fresh" else "mala"
    # Fotos propias: la fruta es la carpeta más interna (corrige Lime/fruits/mango)
    return _fruta_desde(partes[-2]), "sin_etiquetar"


def clave_tiempo(nombre: str) -> tuple[str, float] | None:
    """Extrae una clave ordenable del nombre del archivo.

    Devuelve ("t", segundos) si el nombre tiene fecha y hora, ("n", número)
    si es un contador tipo IMG_1234, o None si no hay información temporal.
    """
    m = re.search(r"(\d{8})_?(\d{6})", nombre)
    if m:
        try:
            t = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
            return "t", t.timestamp()
        except ValueError:
            pass
    m = re.fullmatch(r"IMG_(\d{4})", Path(nombre).stem, flags=re.IGNORECASE)
    if m:
        return "n", float(m.group(1))
    return None


def asignar_rafagas(df: pd.DataFrame) -> pd.Series:
    """Agrupa en ráfagas las fotos consecutivas de una misma carpeta."""
    grupos = pd.Series(index=df.index, dtype=object)
    for carpeta, sub in df.groupby("carpeta"):
        claves = sub["archivo"].map(clave_tiempo)
        sin_clave = claves.isna()
        for idx in sub.index[sin_clave]:
            grupos[idx] = f"{carpeta}|{df.at[idx, 'archivo']}"
        con_clave = sub[~sin_clave].assign(
            tipo=claves[~sin_clave].map(lambda c: c[0]),
            valor=claves[~sin_clave].map(lambda c: c[1]),
        )
        for tipo, bloque in con_clave.groupby("tipo"):
            bloque = bloque.sort_values("valor")
            umbral = MAX_SEGUNDOS_RAFAGA if tipo == "t" else MAX_SALTO_CONTADOR
            nuevo = bloque["valor"].diff().fillna(np.inf) > umbral
            ids = nuevo.cumsum()
            for idx, gid in ids.items():
                grupos[idx] = f"{carpeta}|{tipo}{gid}"
    return grupos


def unir_por_phash(df: pd.DataFrame) -> pd.Series:
    """Une los grupos que contienen imágenes visualmente casi idénticas.

    Se usa union-find: si dos imágenes de la misma fruta tienen hashes
    perceptuales a distancia de Hamming <= MAX_DIST_PHASH, sus grupos se
    fusionan para que nunca queden en particiones distintas.
    """
    padre: dict[str, str] = {g: g for g in df["grupo"].unique()}

    def raiz(g: str) -> str:
        while padre[g] != g:
            padre[g] = padre[padre[g]]
            g = padre[g]
        return g

    for _, sub in df.groupby("fruta"):
        bits = np.array(
            [np.unpackbits(np.frombuffer(bytes.fromhex(h), dtype=np.uint8)) for h in sub["phash"]],
            dtype=np.uint8,
        )
        grupos = sub["grupo"].to_numpy()
        for i in range(len(bits)):
            dist = np.count_nonzero(bits[i + 1 :] != bits[i], axis=1)
            for j in np.nonzero(dist <= MAX_DIST_PHASH)[0] + i + 1:
                a, b = raiz(grupos[i]), raiz(grupos[j])
                if a != b:
                    padre[b] = a
    return df["grupo"].map(raiz)


def describir_imagen(ruta: Path) -> dict:
    """Lee la imagen y calcula tamaño, escala de grises y hashes."""
    datos = ruta.read_bytes()
    with Image.open(ruta) as img:
        img = ImageOps.exif_transpose(img)
        ancho, alto = img.size
        rgb = img.convert("RGB")
        mini = np.asarray(rgb.resize((64, 64)), dtype=np.int16)
        es_gris = bool(
            np.abs(mini[..., 0] - mini[..., 1]).mean() < 3
            and np.abs(mini[..., 1] - mini[..., 2]).mean() < 3
        )
        phash = str(imagehash.phash(rgb))
    return {
        "ancho": ancho,
        "alto": alto,
        "es_gris": es_gris,
        "md5": hashlib.md5(datos).hexdigest(),
        "phash": phash,
    }


def construir_manifiesto(raiz: Path) -> pd.DataFrame:
    filas = []
    for fuente, sub in FUENTES.items():
        base = raiz / sub
        if not base.exists():
            print(f"[aviso] No existe la fuente {fuente}: {base}")
            continue
        rutas = sorted(p for p in base.rglob("*") if p.suffix.lower() in EXTENSIONES)
        for ruta in tqdm(rutas, desc=fuente):
            rel = ruta.relative_to(base)
            fruta, calidad = etiquetas_desde_ruta(fuente, rel)
            try:
                info = describir_imagen(ruta)
            except Exception as err:  # imagen corrupta o ilegible
                print(f"[error] {ruta}: {err}")
                continue
            filas.append(
                {
                    "ruta": ruta.relative_to(raiz).as_posix(),
                    "fuente": fuente,
                    "fruta": fruta,
                    "calidad": calidad,
                    "formato": ruta.suffix.lower().lstrip("."),
                    "carpeta": rel.parent.as_posix(),
                    "archivo": ruta.name,
                    **info,
                }
            )
    df = pd.DataFrame(filas)

    # Duplicados exactos: se conserva la primera aparición
    df["duplicado_exacto"] = df.duplicated("md5", keep="first")

    # Grupos de ráfaga y fusión por similitud visual
    df["grupo"] = asignar_rafagas(df)
    df["grupo"] = unir_por_phash(df)
    df["grupo"] = pd.factorize(df["grupo"])[0]

    # Columnas que se llenan en pasos posteriores
    for col in ["tamano", "diametro_norm", "split"]:
        df[col] = pd.NA
    return df.drop(columns=["carpeta"])


def resumen(df: pd.DataFrame) -> None:
    print(f"\nTotal de imágenes: {len(df)}")
    print(f"Duplicados exactos: {int(df['duplicado_exacto'].sum())}")
    print(f"Imágenes en escala de grises: {int(df['es_gris'].sum())}")
    print(f"Grupos (ráfagas): {df['grupo'].nunique()}\n")
    print(pd.crosstab([df["fuente"], df["fruta"]], df["calidad"], margins=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raiz", type=Path, default=DATA_RAIZ, help="Carpeta con las fuentes de imágenes")
    parser.add_argument("--salida", type=Path, default=PATHS["manifest"])
    args = parser.parse_args()

    df = construir_manifiesto(args.raiz)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.salida, index=False)
    resumen(df)
    print(f"\nManifiesto guardado en {args.salida}")


if __name__ == "__main__":
    main()
