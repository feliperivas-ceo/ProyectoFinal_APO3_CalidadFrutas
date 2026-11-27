"""Reúne los resultados de A, B y C y compara todos los modelos.

Cada integrante guarda sus resultados en ``experiments/results/`` con este
formato (contrato común, el mismo que ya usa ``ml_clasico.json`` de A):

    <archivo>.json
    {
      "integrante": "A" | "B" | "C",
      "tipo": "descripción corta",
      "clases": ["buena", "mala", ...],
      "val":  {"<nombre del modelo>": {"exactitud": .., "exactitud_balanceada": .., "F1_macro": ..,
                                       "precision_macro": .., "recall_macro": .., "AUC": ..}},
      "test": {"<nombre del modelo>": {...mismas métricas...}},
      "test_por_fruta": {...},                       # opcional
      "historial": {"epoca": [...], "loss_train": [...], "loss_val": [...],
                    "f1_train": [...], "f1_val": [...]},   # opcional, solo redes
      "mejor_epoca": 12                               # opcional, solo redes
    }

    predicciones/<modelo>_test.csv  (opcional pero necesario para matrices de
    confusión, intervalos de confianza y la prueba de McNemar)
        id_recorte, calidad, pred, prob_<clase1>, prob_<clase2>, ...

Archivos que se buscan: ml_clasico.json (A), cnn.json y transfer.json (B),
mlp.json (C). Las métricas se calculan con ``src/evaluation/metricas.py``.

Los modelos clásicos de A no guardaron predicciones por recorte, así que se
recalculan aquí con sus modelos guardados (``experiments/checkpoints/ml_*.joblib``)
y las características de ``data/annotations/caracteristicas.csv.gz``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

from src.utils.config import FRUTAS, FUENTES_MODELO, PATHS, SEED

ARCHIVOS = {"ml_clasico.json": "A", "cnn.json": "B", "transfer.json": "B", "mlp.json": "C"}
NOMBRES_ML = {"regresión": "Regresión logística", "regresion": "Regresión logística", "svm": "SVM (RBF)",
              "random": "Random Forest", "xgboost": "XGBoost", "trivial": "Trivial (mayoritaria)", "mlp": "MLP"}
METRICAS = ["exactitud", "exactitud_balanceada", "F1_macro", "precision_macro", "recall_macro", "AUC"]
META_CARACT = ["id_recorte", "fruta", "calidad", "tamano", "split", "grupo", "fuente"]


# ---------------------------------------------------------------------------
# Resultados guardados por cada integrante
# ---------------------------------------------------------------------------

def cargar_resultados(dir_resultados: Path = PATHS["results"]) -> dict[str, dict]:
    """Lee los JSON de resultados que existan. Clave: nombre del archivo."""
    res = {}
    for archivo in ARCHIVOS:
        ruta = Path(dir_resultados) / archivo
        if ruta.exists():
            with open(ruta, encoding="utf-8") as f:
                res[archivo] = json.load(f)
    return res


def tabla_metricas(resultados: dict, conjunto: str = "test", incluir_trivial: bool = True) -> pd.DataFrame:
    """Una fila por modelo con sus métricas en ``conjunto`` (val o test)."""
    filas = []
    for archivo, r in resultados.items():
        for modelo, m in r.get(conjunto, {}).items():
            if not incluir_trivial and "trivial" in modelo.lower():
                continue
            filas.append({"modelo": modelo, "integrante": r.get("integrante", ARCHIVOS[archivo]),
                          "archivo": archivo, **{k: m.get(k, np.nan) for k in METRICAS}})
    return pd.DataFrame(filas).set_index("modelo")


def tabla_sobreajuste(resultados: dict) -> pd.DataFrame:
    """F1 en entrenamiento frente a validación para cada modelo.

    - Modelos clásicos: F1 promedio en los pliegues de entrenamiento y de
      validación de la validación cruzada (``validacion_cruzada`` de A).
    - Redes: F1 de train y de val en la época que se guardó.
    """
    filas = []
    for archivo, r in resultados.items():
        for cv in r.get("validacion_cruzada", []):
            filas.append({"modelo": cv["modelo"], "F1_train": cv["F1_train_cv"], "F1_val": cv["F1_valid_cv"],
                          "fuente": "validación cruzada"})
        h = r.get("historial")
        if h and "f1_val" in h:
            h = pd.DataFrame(h)
            i = int(h["f1_val"].idxmax())
            for modelo in r.get("test", {}):
                filas.append({"modelo": modelo, "F1_train": h.loc[i, "f1_train"], "F1_val": h.loc[i, "f1_val"],
                              "fuente": "mejor época"})
    t = pd.DataFrame(filas).set_index("modelo")
    t["brecha"] = t["F1_train"] - t["F1_val"]
    return t


def f1_por_fruta(resultados: dict) -> pd.DataFrame:
    """F1 macro en test por fruta (filas) y modelo (columnas)."""
    cols = {}
    for r in resultados.values():
        tpf = r.get("test_por_fruta", {})
        if not tpf:
            continue
        df = pd.DataFrame(tpf).T
        if "F1_macro" in df.columns:                           # formato de las redes
            cols[next(iter(r["test"]))] = df["F1_macro"]
        else:                                                  # formato de A: una columna por modelo
            for c in df.columns:
                if c != "n":
                    cols[c] = df[c]
    return pd.DataFrame(cols).astype(float)


# ---------------------------------------------------------------------------
# Predicciones por recorte
# ---------------------------------------------------------------------------

def predecir_ml_clasico(split: str = "test", dir_ck: Path = PATHS["checkpoints"]) -> dict[str, pd.DataFrame]:
    """Predicciones de los modelos de A sobre ``split`` a partir de sus .joblib."""
    import joblib

    rutas = sorted(Path(dir_ck).glob("ml_*.joblib"))
    if not rutas:
        return {}
    datos = pd.read_csv(PATHS["annotations"] / "caracteristicas.csv.gz", dtype={"id_recorte": str})
    salida = {}
    for ruta in rutas:
        d = joblib.load(ruta)
        clases, feats = d["clases"], d["caracteristicas"]
        sub = datos[(datos["split"] == split) & datos["calidad"].isin(clases) & datos["fruta"].isin(FRUTAS)
                    & datos["fuente"].isin(FUENTES_MODELO)]
        if sub.empty:
            continue
        prob = d["modelo"].predict_proba(sub[feats].to_numpy())
        nombre = NOMBRES_ML.get(ruta.stem.removeprefix("ml_"), ruta.stem)
        salida[nombre] = pd.DataFrame({
            "id_recorte": sub["id_recorte"].to_numpy(), "fruta": sub["fruta"].to_numpy(),
            "calidad": sub["calidad"].to_numpy(),
            # predict() y no argmax(predict_proba): en la SVM con probability=True pueden diferir
            "pred": [clases[int(v)] if isinstance(v, (int, np.integer)) else v
                     for v in d["modelo"].predict(sub[feats].to_numpy())],
            **{f"prob_{c}": prob[:, k] for k, c in enumerate(clases)},
        })
    return salida


def predecir_redes(split: str, dir_ck: Path = PATHS["checkpoints"]) -> dict[str, pd.DataFrame]:
    """Predicciones de la CNN simple y del transfer learning sobre los recortes
    etiquetados de ``split`` (por ejemplo "externo", las fotos propias)."""
    import torch
    from torch.utils.data import DataLoader

    from src.models.cnn import RecortesCNN, predecir

    salida = {}
    for nombre, archivo in [("CNN simple", "cnn_simple.pt"), ("Transfer ResNet18", "transfer_resnet18.pt")]:
        ruta = Path(dir_ck) / archivo
        if not ruta.exists():
            continue
        if archivo == "cnn_simple.pt":
            from src.data.aumentacion import transformaciones as tf
            from src.models.cnn import cargar_checkpoint
        else:
            from src.models.transfer import cargar_checkpoint, transformaciones_imagenet as tf
        modelo, ck = cargar_checkpoint(ruta, torch.device("cpu"))
        ds = RecortesCNN(split, ck["clases"], transform=tf(entrenamiento=False))
        if len(ds) == 0:
            continue
        prob, _, y, _ = predecir(modelo, DataLoader(ds, batch_size=128), torch.device("cpu"))
        salida[nombre] = pd.DataFrame({
            "id_recorte": ds.df["id_recorte"], "fruta": ds.df["fruta"], "calidad": ds.df["calidad"],
            "pred": [ck["clases"][k] for k in prob.argmax(1)],
            **{f"prob_{c}": prob[:, k] for k, c in enumerate(ck["clases"])},
        })
    return salida


def cargar_predicciones(resultados: dict, split: str = "test") -> dict[str, pd.DataFrame]:
    """Predicciones por recorte de todos los modelos disponibles.

    En test se leen los CSV que guardó cada notebook. En otro subconjunto
    (por ejemplo "externo") se vuelven a calcular con los modelos guardados.
    """
    preds = predecir_ml_clasico(split)
    if split != "test":
        preds.update(predecir_redes(split))
        return preds
    dir_pred = PATHS["results"] / "predicciones"
    for archivo, r in resultados.items():
        if archivo == "ml_clasico.json":
            continue
        ruta = dir_pred / f"{Path(archivo).stem}_{split}.csv"
        if ruta.exists():
            preds[next(iter(r["test"]))] = pd.read_csv(ruta, dtype={"id_recorte": str})
    return preds


def alinear(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Tabla con una fila por recorte común a todos los modelos y una columna
    ``pred_<modelo>`` por modelo. Las pruebas pareadas necesitan los mismos recortes."""
    base = None
    for nombre, p in preds.items():
        p = p[["id_recorte", "fruta", "calidad", "pred"]].rename(columns={"pred": f"pred_{nombre}"})
        base = p if base is None else base.merge(p.drop(columns=["fruta", "calidad"]), on="id_recorte")
    return base


# ---------------------------------------------------------------------------
# Estadística
# ---------------------------------------------------------------------------

def intervalo_bootstrap(y, pred, n: int = 1000, nivel: float = 0.95, semilla: int = SEED) -> tuple[float, float, float]:
    """Intervalo de confianza del F1 macro por bootstrap.

    Se remuestrea el conjunto de test con reemplazo ``n`` veces y se calcula el
    F1 en cada muestra. El intervalo son los percentiles (1 - nivel)/2 y
    (1 + nivel)/2 de esa distribución.
    """
    y, pred = np.asarray(y), np.asarray(pred)
    rng = np.random.default_rng(semilla)
    valores = np.empty(n)
    for b in range(n):
        i = rng.integers(0, len(y), len(y))
        valores[b] = f1_score(y[i], pred[i], average="macro")
    a = (1 - nivel) / 2
    return float(f1_score(y, pred, average="macro")), float(np.quantile(valores, a)), float(np.quantile(valores, 1 - a))


def mcnemar(y, pred_a, pred_b) -> dict:
    """Prueba de McNemar para comparar dos clasificadores sobre los mismos datos.

    b = casos que A acierta y B falla, c = casos que A falla y B acierta.
    Si los dos modelos fueran igual de buenos, b y c serían parecidos.

        chi2 = (|b - c| - 1)^2 / (b + c)      (corrección de continuidad, 1 g.l.)

    Con b + c < 25 se usa la prueba binomial exacta.
    """
    y, pa, pb = map(np.asarray, (y, pred_a, pred_b))
    ok_a, ok_b = pa == y, pb == y
    b = int(np.sum(ok_a & ~ok_b))
    c = int(np.sum(~ok_a & ok_b))
    if b + c == 0:
        return {"b": b, "c": c, "estadistico": 0.0, "p_valor": 1.0, "metodo": "sin desacuerdos"}
    if b + c < 25:
        p = stats.binomtest(min(b, c), b + c, 0.5).pvalue
        return {"b": b, "c": c, "estadistico": float(min(b, c)), "p_valor": float(p), "metodo": "binomial exacta"}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return {"b": b, "c": c, "estadistico": float(chi2), "p_valor": float(stats.chi2.sf(chi2, 1)), "metodo": "chi cuadrado"}
