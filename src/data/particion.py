"""Partición train / val / test por grupo de ráfaga, estratificada.

Reglas:
1. Solo se reparten los recortes con ``estado == "ok"``.
2. **Todos los recortes de un mismo grupo** (misma ráfaga de fotos o fotos
   casi idénticas) van al mismo subconjunto. Así se evita la fuga de datos:
   el modelo nunca ve en prueba una foto casi igual a una de entrenamiento.
3. La partición se estratifica por clase (``fruta + calidad``) para que cada
   subconjunto conserve las proporciones 70 / 15 / 15 dentro de cada clase.
4. Las fotos propias del grupo forman un subconjunto aparte, ``externo``,
   que mide la generalización a condiciones reales (otra cámara, otro fondo).
5. Los recortes de Mixed aún sin etiquetar también reciben su subconjunto
   desde ya, para que al anotarlos como "regular" no cambie la partición.

Método (asignación voraz por déficit, dentro de cada clase):
    Sea N el número de recortes de la clase y p_s la proporción objetivo del
    subconjunto s (0,70, 0,15, 0,15). Los grupos se barajan con la semilla del
    proyecto y se ordenan de mayor a menor tamaño. Cada grupo g, de tamaño
    n_g, se asigna al subconjunto con mayor déficit relativo:

        s* = argmax_s ( p_s * N - n_s ) / ( p_s * N )

    donde n_s es lo ya asignado a s. Colocar primero los grupos grandes deja
    los pequeños para ajustar las proporciones al final.

Primero se probó ``StratifiedGroupKFold`` (scikit-learn, 20 pliegues), pero
con grupos de hasta ~20 % de una clase algunas clases quedaban muy
desequilibradas (por ejemplo, naranja mala con 51 recortes en test y 186 en
val), incluso eligiendo la mejor de 100 semillas.

Uso:
    python -m src.data.particion
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import PATHS, PROPORCIONES, SEED


def _asignar_clase(tamanos: pd.Series, rng: np.random.Generator) -> dict:
    """Asigna los grupos de una clase a train/val/test por mayor déficit."""
    nombres = list(PROPORCIONES)
    p = np.array([PROPORCIONES[s] for s in nombres])
    objetivo = p * tamanos.sum()
    asignado = np.zeros(len(nombres))

    orden = tamanos.sample(frac=1, random_state=rng.integers(1 << 31))
    orden = orden.sort_values(ascending=False, kind="stable")
    destino = {}
    for grupo, n in orden.items():
        k = int(np.argmax((objetivo - asignado) / objetivo))
        destino[grupo] = nombres[k]
        asignado[k] += n
    return destino


def asignar_particion(rec: pd.DataFrame, semilla: int = SEED) -> pd.Series:
    split = pd.Series(pd.NA, index=rec.index, dtype="object")
    ok = rec["estado"] == "ok"

    externo = ok & (rec["fuente"] == "propias")
    split[externo] = "externo"

    base = rec[ok & ~externo].copy()
    base["clase"] = base["fruta"] + "_" + base["calidad"]
    # Cada grupo pertenece a la clase mayoritaria de sus recortes
    clase_grupo = base.groupby("grupo")["clase"].agg(lambda s: s.mode().iloc[0])
    tam_grupo = base.groupby("grupo").size()

    rng = np.random.default_rng(semilla)
    destino = {}
    for clase in sorted(clase_grupo.unique()):
        grupos = clase_grupo.index[clase_grupo == clase]
        destino.update(_asignar_clase(tam_grupo[grupos], rng))
    split[base.index] = base["grupo"].map(destino)
    return split


def error_particion(rec: pd.DataFrame) -> float:
    """Suma de desviaciones absolutas respecto a 70/15/15 en cada clase."""
    r = rec[rec["split"].isin(list(PROPORCIONES))]
    prop = pd.crosstab(r["fruta"] + "_" + r["calidad"], r["split"], normalize="index")
    return float((prop[list(PROPORCIONES)] - pd.Series(PROPORCIONES)).abs().sum(axis=1).sum())


def verificar(rec: pd.DataFrame) -> None:
    """Comprueba que ningún grupo quede repartido entre subconjuntos."""
    con_split = rec[rec["split"].notna()]
    grupos_cruzados = con_split.groupby("grupo")["split"].nunique()
    n = int((grupos_cruzados > 1).sum())
    assert n == 0, f"{n} grupos aparecen en más de un subconjunto"
    print("Verificación: ningún grupo aparece en más de un subconjunto.")


def main() -> None:
    ruta = PATHS["annotations"] / "recortes.csv"
    rec = pd.read_csv(ruta)
    rec["split"] = asignar_particion(rec)
    verificar(rec)
    rec.to_csv(ruta, index=False)

    r = rec[rec["split"].notna()]
    print(f"Error de proporciones (suma por clase): {error_particion(rec):.3f}")
    print(f"\nRecortes con partición: {len(r)}")
    tot = r["split"].value_counts()
    print((100 * tot / tot[tot.index != "externo"].sum()).round(1).rename("% (sin externo)").to_string())
    print("\nRecortes por clase y subconjunto:")
    print(pd.crosstab([r["fruta"], r["calidad"]], r["split"], margins=True, margins_name="Total").to_string())
    print(f"\nPartición guardada en la columna 'split' de {ruta}")


if __name__ == "__main__":
    main()
