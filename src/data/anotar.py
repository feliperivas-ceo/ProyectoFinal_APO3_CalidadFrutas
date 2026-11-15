"""Herramienta de anotación manual de calidad para los recortes sin etiqueta.

Los criterios están en docs/DEFINICION_ETIQUETAS.md. Léelos antes de anotar.

Uso:
    python -m src.data.anotar --anotador A      # abre la ventana de anotación
    python -m src.data.anotar --progreso        # cuánto lleva cada anotador
    python -m src.data.anotar --fusionar        # integra las etiquetas en recortes.csv

Teclas: 1 = buena, 2 = regular, 3 = mala, 0 = descartar,
        b = volver al anterior, q = guardar y salir.

Reparto: los recortes pendientes se barajan con la semilla del proyecto. Los
primeros N_CALIBRACION los anotan los tres (para medir el acuerdo con el kappa
de Cohen); el resto se reparte en partes iguales entre A, B y C.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from itertools import combinations

import cv2
import numpy as np
import pandas as pd

from src.utils.config import FRUTAS, FUENTES_MODELO, PATHS, SEED

ANOTADORES = ["A", "B", "C"]
N_CALIBRACION = 40
TECLAS = {ord("1"): "buena", ord("2"): "regular", ord("3"): "mala", ord("0"): "descartar"}
# Orden de severidad para desempatar votos: ante la duda, la peor
SEVERIDAD = {"buena": 0, "regular": 1, "mala": 2, "descartar": 3}
DIR_ANOT = PATHS["annotations"] / "anotaciones"
RUTA_RECORTES = PATHS["annotations"] / "recortes.csv"


def pendientes(rec: pd.DataFrame) -> pd.DataFrame:
    """Recortes ok sin etiqueta de las frutas y fuentes del proyecto, en orden fijo."""
    p = rec[
        (rec["estado"] == "ok")
        & (rec["calidad"] == "sin_etiquetar")
        & rec["fruta"].isin(FRUTAS)
        & rec["fuente"].isin(FUENTES_MODELO)
    ]
    return p.sort_values("id_recorte").sample(frac=1, random_state=SEED).reset_index(drop=True)


def lista_de(anotador: str, rec: pd.DataFrame) -> pd.DataFrame:
    """Recortes que le tocan a un anotador: calibración + su tercio del resto."""
    p = pendientes(rec)
    calib = p.iloc[:N_CALIBRACION]
    resto = p.iloc[N_CALIBRACION:]
    k = ANOTADORES.index(anotador)
    propio = resto.iloc[k :: len(ANOTADORES)]
    return pd.concat([calib, propio]).reset_index(drop=True)


def ruta_anotador(anotador: str):
    return DIR_ANOT / f"anotador_{anotador}.csv"


def leer_anotaciones(anotador: str) -> pd.DataFrame:
    ruta = ruta_anotador(anotador)
    if not ruta.exists():
        return pd.DataFrame(columns=["id_recorte", "etiqueta", "anotador", "fecha"])
    df = pd.read_csv(ruta)
    return df.drop_duplicates("id_recorte", keep="last")  # vale la última respuesta


def _panel(fila: pd.Series, i: int, n: int, previa: str | None) -> np.ndarray:
    img = cv2.imread(str(PATHS["interim"] / fila["ruta_recorte"]))
    h, w = img.shape[:2]
    lado = max(h, w)
    lienzo = np.zeros((lado, lado, 3), np.uint8)
    lienzo[(lado - h) // 2 : (lado - h) // 2 + h, (lado - w) // 2 : (lado - w) // 2 + w] = img
    vista = cv2.resize(lienzo, (480, 480), interpolation=cv2.INTER_CUBIC)
    barra = np.full((110, 480, 3), 40, np.uint8)
    textos = [
        f"{i + 1}/{n}   {fila['fruta']}   ({fila['fuente']})   {'CALIBRACION' if i < N_CALIBRACION else ''}",
        "1 buena   2 regular   3 mala   0 descartar",
        "b anterior   q guardar y salir",
        f"respuesta guardada: {previa}" if previa else "",
    ]
    for k, t in enumerate(textos):
        cv2.putText(barra, t, (10, 24 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    return np.vstack([vista, barra])


def anotar(anotador: str) -> None:
    rec = pd.read_csv(RUTA_RECORTES)
    lista = lista_de(anotador, rec)
    DIR_ANOT.mkdir(parents=True, exist_ok=True)
    previas = leer_anotaciones(anotador)
    hechas = dict(zip(previas["id_recorte"], previas["etiqueta"]))
    i = next((k for k, r in lista.iterrows() if r["id_recorte"] not in hechas), len(lista))
    print(f"Anotador {anotador}: {len(lista)} recortes asignados, {len(hechas)} ya anotados.")
    if i >= len(lista):
        print("No te quedan recortes por anotar.")
        return

    ventana = f"Anotacion - anotador {anotador}"
    cv2.namedWindow(ventana, cv2.WINDOW_AUTOSIZE)
    while 0 <= i < len(lista):
        fila = lista.iloc[i]
        cv2.imshow(ventana, _panel(fila, i, len(lista), hechas.get(fila["id_recorte"])))
        tecla = cv2.waitKey(0) & 0xFF
        if tecla == ord("q"):
            break
        if tecla == ord("b"):
            i = max(0, i - 1)
            continue
        if tecla in TECLAS:
            etiqueta = TECLAS[tecla]
            hechas[fila["id_recorte"]] = etiqueta
            nueva = pd.DataFrame([{
                "id_recorte": fila["id_recorte"], "etiqueta": etiqueta,
                "anotador": anotador, "fecha": datetime.now().isoformat(timespec="seconds"),
            }])
            nueva.to_csv(ruta_anotador(anotador), mode="a", index=False, header=not ruta_anotador(anotador).exists())
            i += 1
    cv2.destroyAllWindows()
    print(f"Guardado en {ruta_anotador(anotador)}. Llevas {len(hechas)} de {len(lista)}.")


def progreso() -> None:
    rec = pd.read_csv(RUTA_RECORTES)
    for a in ANOTADORES:
        n = len(lista_de(a, rec))
        hechas = len(leer_anotaciones(a))
        print(f"Anotador {a}: {hechas}/{n} ({100 * hechas / n:.0f} %)")


def kappa_calibracion(anotaciones: dict[str, pd.DataFrame], ids_calib: list[str]) -> pd.DataFrame:
    """Kappa de Cohen entre cada par de anotadores sobre la muestra común."""
    from sklearn.metrics import cohen_kappa_score

    filas = []
    for a, b in combinations(ANOTADORES, 2):
        la = anotaciones[a].set_index("id_recorte")["etiqueta"]
        lb = anotaciones[b].set_index("id_recorte")["etiqueta"]
        comunes = [i for i in ids_calib if i in la.index and i in lb.index]
        if len(comunes) >= 5:
            filas.append({
                "par": f"{a}-{b}", "n": len(comunes),
                "acuerdo_%": round(100 * float((la[comunes] == lb[comunes]).mean()), 1),
                "kappa": round(cohen_kappa_score(la[comunes], lb[comunes]), 3),
            })
    return pd.DataFrame(filas)


def fusionar() -> None:
    rec = pd.read_csv(RUTA_RECORTES)
    p = pendientes(rec)
    ids_calib = p["id_recorte"].iloc[:N_CALIBRACION].tolist()
    anot = {a: leer_anotaciones(a) for a in ANOTADORES}
    todas = pd.concat(anot.values(), ignore_index=True)
    if todas.empty:
        print("No hay anotaciones todavía.")
        return

    kappa = kappa_calibracion(anot, ids_calib)
    if not kappa.empty:
        print("Acuerdo entre anotadores (muestra de calibración):")
        print(kappa.to_string(index=False))
        kappa.to_csv(DIR_ANOT / "acuerdo_kappa.csv", index=False)

    # Voto por mayoría; en empate gana la etiqueta más severa
    def votar(etiquetas: pd.Series) -> str:
        conteo = etiquetas.value_counts()
        maximos = conteo[conteo == conteo.max()].index
        return max(maximos, key=SEVERIDAD.get)

    final = todas.groupby("id_recorte")["etiqueta"].agg(votar)
    idx = rec["id_recorte"].isin(final.index)

    if "etiqueta_manual" not in rec.columns:
        rec["etiqueta_manual"] = False
    rec.loc[idx, "etiqueta_manual"] = True
    descartar = idx & rec["id_recorte"].map(final).eq("descartar")
    validas = idx & ~descartar
    rec.loc[validas, "calidad"] = rec.loc[validas, "id_recorte"].map(final)
    rec.loc[descartar, "estado"] = "revisar"
    rec.loc[descartar, "motivos"] = "descartado_anotacion"
    rec.to_csv(RUTA_RECORTES, index=False)

    print(f"\nRecortes anotados integrados: {int(idx.sum())} (descartados: {int(descartar.sum())})")
    print(final.value_counts().to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Anotación manual de calidad")
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--anotador", choices=ANOTADORES)
    grupo.add_argument("--progreso", action="store_true")
    grupo.add_argument("--fusionar", action="store_true")
    args = parser.parse_args()
    if args.anotador:
        anotar(args.anotador)
    elif args.progreso:
        progreso()
    else:
        fusionar()


if __name__ == "__main__":
    main()
