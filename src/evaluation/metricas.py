"""Métricas comunes para comparar todos los modelos.

Usa los mismos nombres que el notebook 04a (A), para que la tabla comparativa
final junte los resultados de A, B y C sin traducir columnas.

    exactitud            = aciertos / N
    exactitud_balanceada = promedio del recall de cada clase
    precision_c          = VP_c / (VP_c + FP_c)
    recall_c             = VP_c / (VP_c + FN_c)
    F1_c                 = 2 P_c R_c / (P_c + R_c);   F1_macro = (1/K) sum_c F1_c
    AUC                  = área bajo la curva ROC (uno contra el resto si K > 2)
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)


def metricas_clasificacion(y_true, y_pred, prob: np.ndarray | None = None) -> dict:
    """Métricas de clasificación con promedio macro (todas las clases pesan igual)."""
    res = {
        "exactitud": accuracy_score(y_true, y_pred),
        "exactitud_balanceada": balanced_accuracy_score(y_true, y_pred),
        "F1_macro": f1_score(y_true, y_pred, average="macro"),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }
    if prob is not None:
        prob = np.asarray(prob)
        res["AUC"] = (roc_auc_score(y_true, prob[:, 1]) if prob.shape[1] == 2
                      else roc_auc_score(y_true, prob, multi_class="ovr"))
    return {k: float(v) for k, v in res.items()}
