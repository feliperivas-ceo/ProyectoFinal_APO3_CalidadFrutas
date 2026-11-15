"""Segmenta todas las imágenes del manifiesto y guarda un recorte por fruta.

Para cada imagen se ejecuta ``src.data.segmentacion.segmentar`` y cada fruta
detectada se guarda con el fondo en negro en ``data/interim/recortes/``. Se
genera ``data/annotations/recortes.csv`` con una fila por recorte y un estado
de calidad de la segmentación:

    ok       la segmentación pasa todos los filtros
    revisar  hay indicios de error (ver columna ``motivos``)

Filtros (umbrales elegidos tras inspeccionar muestras de cada fuente):
    gris             imagen en escala de grises: el color no ayuda a separar
    muy_grande       la fruta ocupa > 85 % de la imagen: probable fondo incluido
    primer_plano     toca el borde y ocupa > 40 %: el fondo se estimó mal
    forma_irregular  solidez < 0,80 (< 0,55 en banano): fruta cortada o unida a otra
    posibles_varias  circularidad < 0,78 (excepto banano): dos o más frutas pegadas
                     que el watershed no separó. Con el perímetro de la envolvente
                     convexa, un círculo da 1, una elipse 2:1 cerca de 0,9 y dos
                     círculos iguales pegados cerca de 0,75.
Además, los fragmentos con menos del 15 % del área de la fruta más grande de
su imagen se descartan como ruido.

Al final se asigna el tamaño (pequeño, mediano, grande) por terciles del
diámetro normalizado dentro de cada fruta, usando solo recortes "ok".

Uso (desde la raíz del repositorio):
    python -m src.data.recortes --raiz "D:/U/APO3"
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from tqdm import tqdm

from src.data.segmentacion import recortar, segmentar
from src.utils.config import CLASES_TAMANO, DATA_RAIZ, PATHS

LADO_RECORTE = 256
MAX_FRUTAS = 15
FRAC_FRAGMENTO = 0.15
DIR_RECORTES = PATHS["interim"] / "recortes"


def motivos_revision(f, fruta: str, es_gris: bool) -> list[str]:
    motivos = []
    if es_gris:
        motivos.append("gris")
    if f.area_frac > 0.85:
        motivos.append("muy_grande")
    elif f.toca_borde and f.area_frac > 0.40:
        motivos.append("primer_plano")
    if f.solidez < (0.55 if fruta == "banano" else 0.80):
        motivos.append("forma_irregular")
    elif fruta != "banano" and f.circularidad < 0.78:
        motivos.append("posibles_varias")
    return motivos


def procesar(args: tuple) -> list[dict]:
    """Segmenta una imagen y guarda sus recortes. Se ejecuta en paralelo."""
    register_heif_opener()
    id_img, fila, raiz = args
    try:
        with Image.open(Path(raiz) / fila["ruta"]) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        img, frutas = segmentar(rgb, separar=fila["fruta"] != "banano")
    except Exception as err:
        return [{"id_imagen": id_img, "estado": "error", "motivos": str(err)[:80]}]

    if frutas:
        mayor = frutas[0].area_frac
        frutas = [f for f in frutas if f.area_frac >= FRAC_FRAGMENTO * mayor][:MAX_FRUTAS]
    if not frutas:
        return [{"id_imagen": id_img, "estado": "sin_fruta", "n_frutas_imagen": 0}]

    salida = DIR_RECORTES / fila["fuente"]
    salida.mkdir(parents=True, exist_ok=True)
    filas = []
    for k, f in enumerate(frutas):
        rec = recortar(img, f)
        escala = LADO_RECORTE / max(rec.shape[:2])
        if escala < 1:
            rec = cv2.resize(rec, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
        nombre = f"{id_img:05d}_{k:02d}.png"
        cv2.imwrite(str(salida / nombre), cv2.cvtColor(rec, cv2.COLOR_RGB2BGR))
        motivos = motivos_revision(f, fila["fruta"], bool(fila["es_gris"]))
        filas.append(
            {
                "id_imagen": id_img,
                "id_recorte": f"{id_img:05d}_{k:02d}",
                "ruta_recorte": f"recortes/{fila['fuente']}/{nombre}",
                "n_frutas_imagen": len(frutas),
                "area_frac": round(f.area_frac, 5),
                "diametro_norm": round(f.diametro_norm, 5),
                "circularidad": round(f.circularidad, 4),
                "solidez": round(f.solidez, 4),
                "toca_borde": f.toca_borde,
                "estado": "revisar" if motivos else "ok",
                "motivos": ";".join(motivos),
            }
        )
    return filas


def asignar_tamano(rec: pd.DataFrame) -> pd.DataFrame:
    """Terciles del diámetro normalizado por fruta (solo recortes ok)."""
    rec["tamano"] = pd.NA
    ok = rec["estado"] == "ok"
    for fruta, sub in rec[ok].groupby("fruta"):
        q1, q2 = sub["diametro_norm"].quantile([1 / 3, 2 / 3])
        idx = rec.index[ok & (rec["fruta"] == fruta)]
        d = rec.loc[idx, "diametro_norm"]
        rec.loc[idx, "tamano"] = np.select([d <= q1, d <= q2], CLASES_TAMANO[:2], CLASES_TAMANO[2])
    return rec


def verificar_imagenes() -> bool:
    """Comprueba que exista la imagen de cada recorte listado en recortes.csv."""
    rec = pd.read_csv(PATHS["annotations"] / "recortes.csv")
    rec = rec[rec["id_recorte"].notna()]
    faltan = [r for r in rec["ruta_recorte"] if not (PATHS["interim"] / r).exists()]
    ok = rec[rec["estado"] == "ok"]
    faltan_ok = sum(not (PATHS["interim"] / r).exists() for r in ok["ruta_recorte"])
    print(f"Recortes en recortes.csv: {len(rec)} (ok: {len(ok)})")
    print(f"Imágenes que faltan: {len(faltan)} (de recortes ok: {faltan_ok})")
    if faltan:
        print("Ejemplos de faltantes:", *faltan[:5], sep="\n  ")
    else:
        print("Todo listo: están todas las imágenes de los recortes.")
    return not faltan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raiz", type=Path, default=DATA_RAIZ)
    parser.add_argument("--procesos", type=int, default=10)
    parser.add_argument("--limite", type=int, default=None, help="Procesar solo N imágenes (prueba)")
    parser.add_argument(
        "--solo-imagenes",
        action="store_true",
        help="Genera las imágenes de los recortes sin sobrescribir recortes.csv (para B y C)",
    )
    parser.add_argument(
        "--verificar",
        action="store_true",
        help="Solo comprueba que existan las imágenes de todos los recortes de recortes.csv",
    )
    args = parser.parse_args()

    if args.verificar:
        verificar_imagenes()
        return

    man = pd.read_csv(PATHS["manifest"])
    man = man[~man["duplicado_exacto"]]
    if args.limite:
        man = man.sample(args.limite, random_state=0)
    tareas = [(i, f, str(args.raiz)) for i, f in man.iterrows()]

    filas = []
    with ProcessPoolExecutor(max_workers=args.procesos) as ex:
        for res in tqdm(ex.map(procesar, tareas, chunksize=16), total=len(tareas), desc="segmentando"):
            filas.extend(res)

    if args.solo_imagenes:
        verificar_imagenes()
        return

    rec = pd.DataFrame(filas)
    cols = ["ruta", "fuente", "fruta", "calidad", "grupo", "es_gris"]
    rec = rec.join(man[cols], on="id_imagen")
    # Mixed y fotos propias: la calidad de cada fruta se anota a mano después
    rec["calidad"] = rec["calidad"].replace({"mixta": "sin_etiquetar"})
    rec = asignar_tamano(rec)
    rec.to_csv(PATHS["annotations"] / "recortes.csv", index=False)

    r = rec[rec["id_recorte"].notna()]
    print(f"\nImágenes procesadas: {len(man)}")
    print(f"Imágenes sin fruta detectada: {int((rec['estado'] == 'sin_fruta').sum())}")
    print(f"Errores: {int((rec['estado'] == 'error').sum())}")
    print(f"Recortes: {len(r)}  (ok: {int((r['estado'] == 'ok').sum())}, revisar: {int((r['estado'] == 'revisar').sum())})")
    print("\nMotivos de revisión:")
    print(r["motivos"].str.split(";").explode().replace("", pd.NA).dropna().value_counts().to_string())
    print("\nRecortes ok por fuente y calidad:")
    print(pd.crosstab([r["fuente"], r["fruta"]], [r["estado"], r["calidad"]]).to_string())


if __name__ == "__main__":
    main()
