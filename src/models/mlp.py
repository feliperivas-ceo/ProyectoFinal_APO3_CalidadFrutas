"""Red neuronal totalmente conectada (MLP) sobre las características manuales.

El enunciado (sección 3) permite un MLP "si se trabaja con características
extraídas manualmente". Aquí el MLP recibe el vector de 75 características que
calcula ``src/features/extraer.py`` (color, defectos, textura y forma) y
predice la clase de calidad. Es el contrapunto de la CNN: la CNN aprende sus
características desde los píxeles; el MLP aprende solo la *combinación* de
características que diseñamos a mano.

Formulación
-----------
Sea ``x`` en R^75 el vector de características de un recorte y ``y`` en
{1, ..., K} su calidad. El MLP con L capas ocultas calcula

    z_0 = (x - mu) / sigma                       (estandarización con train)
    a_l = ReLU(W_l a_(l-1) + b_l)                 l = 1, ..., L   (a_0 = z_0)
    p   = softmax(W_(L+1) a_L + b_(L+1))          p_k = P(y = k | x)

con softmax(s)_k = exp(s_k) / sum_j exp(s_j). Se minimiza la entropía cruzada
ponderada por clase, más la penalización L2 de los pesos (weight decay):

    J(theta) = -(1/N) sum_i w_(y_i) log p_(y_i)(x_i) + (lambda/2) ||theta||^2
    w_c = N / (K n_c)                      (compensa el desbalance de clases)

Decisiones y su justificación:

* **Estandarización**: los descensos por gradiente convergen mejor cuando
  todas las entradas tienen media 0 y varianza 1; las características tienen
  escalas muy distintas (un histograma en [0, 1] frente a la varianza del
  laplaciano, que llega a miles). mu y sigma salen *solo* de train.
* **ReLU + inicialización de He**: W ~ N(0, 2 / fan_in) mantiene la varianza
  de las activaciones entre capas con ReLU (He et al., 2015).
* **BatchNorm + Dropout**: BatchNorm estabiliza el entrenamiento; Dropout
  (Srivastava et al., 2014) apaga neuronas al azar y reduce el sobreajuste.
* **Adam** (Kingma y Ba, 2015) con ReduceLROnPlateau y early stopping sobre el
  F1 macro de validación: se guarda la época con mejor F1 de validación.
* **Pérdida ponderada**: sin ella, la clase mayoritaria (buena, ~62 %) domina
  el gradiente. Con w_c, cada clase aporta lo mismo a J.

Uso:
    from src.models.mlp import MLPClasificador, buscar_hiperparametros
    mlp = MLPClasificador(ocultas=(128, 64), dropout=0.3).fit(X_tr, y_tr, X_va, y_va)
    prob = mlp.predict_proba(X_te)     # acepta características sin estandarizar

El objeto se guarda con joblib como ``ml_mlp.joblib`` con el mismo formato de
los modelos de A, así que ``src/prediction/predictor.py`` lo carga con
``Predictor("mlp")`` sin cambios.
"""

from __future__ import annotations

import copy
import itertools
import time

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch import nn

from src.utils.config import SEED

torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


class RedMLP(nn.Module):
    """Capas densas Linear -> BatchNorm -> ReLU -> Dropout, y una capa de salida."""

    def __init__(self, n_entrada: int, n_clases: int, ocultas: tuple[int, ...], dropout: float):
        super().__init__()
        capas, d = [], n_entrada
        for n in ocultas:
            capas += [nn.Linear(d, n), nn.BatchNorm1d(n), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            d = n
        capas.append(nn.Linear(d, n_clases))   # logits; el softmax va dentro de la pérdida
        self.red = nn.Sequential(*capas)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")   # He: Var(W) = 2 / fan_in
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.red(x)


class MLPClasificador(BaseEstimator, ClassifierMixin):
    """MLP con la interfaz de scikit-learn (fit, predict, predict_proba).

    Incluye la estandarización, así que recibe las características tal como
    salen de ``extraer.py``. Si no se entrega un conjunto de validación, separa
    un 10 % de los datos (estratificado) para el early stopping.
    """

    def __init__(self, ocultas: tuple[int, ...] = (128, 64), dropout: float = 0.3, lr: float = 1e-3,
                 weight_decay: float = 1e-4, epocas: int = 120, batch: int = 128, paciencia: int = 12,
                 balanceado: bool = True, seed: int = SEED):
        self.ocultas = ocultas
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epocas = epocas
        self.batch = batch
        self.paciencia = paciencia
        self.balanceado = balanceado
        self.seed = seed

    # ------------------------------------------------------------------
    def _estandarizar(self, X: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(((np.asarray(X, np.float64) - self.mu_) / self.sigma_).astype(np.float32))

    def fit(self, X, y, X_val=None, y_val=None):
        X, y = np.asarray(X, np.float64), np.asarray(y)
        self.classes_ = np.unique(y)
        y = np.searchsorted(self.classes_, y)
        if X_val is None:
            X, X_val, y, y_val = train_test_split(X, y, test_size=0.1, stratify=y, random_state=self.seed)
        else:
            y_val = np.searchsorted(self.classes_, np.asarray(y_val))
            X_val = np.asarray(X_val, np.float64)

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.mu_ = X.mean(axis=0)
        self.sigma_ = X.std(axis=0)
        self.sigma_[self.sigma_ < 1e-8] = 1.0            # característica constante: no dividir por 0
        xt, xv = self._estandarizar(X), self._estandarizar(X_val)
        yt, yv = torch.from_numpy(y).long(), torch.from_numpy(y_val).long()

        K = len(self.classes_)
        n_c = np.bincount(y, minlength=K)
        pesos = torch.tensor(len(y) / (K * np.maximum(n_c, 1)), dtype=torch.float32) if self.balanceado else None
        perdida = nn.CrossEntropyLoss(weight=pesos)
        perdida_val = nn.CrossEntropyLoss(weight=pesos)

        self.red_ = RedMLP(X.shape[1], K, tuple(self.ocultas), self.dropout)
        opt = torch.optim.Adam(self.red_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4)

        mejor_f1, mejor_estado, sin_mejora = -1.0, None, 0
        hist = {"epoca": [], "loss_train": [], "f1_train": [], "loss_val": [], "f1_val": []}
        for ep in range(1, self.epocas + 1):
            self.red_.train()
            orden = rng.permutation(len(yt))
            tot, pred_tr = 0.0, []
            for i in range(0, len(orden), self.batch):
                idx = torch.from_numpy(orden[i:i + self.batch])
                if len(idx) < 2:                          # BatchNorm necesita al menos 2 ejemplos
                    continue
                s = self.red_(xt[idx])
                loss = perdida(s, yt[idx])
                opt.zero_grad()
                loss.backward()                           # retropropagación
                opt.step()
                tot += loss.item() * len(idx)
                pred_tr.append((idx, s.argmax(1)))
            self.red_.eval()
            with torch.no_grad():
                sv = self.red_(xv)
                loss_v = perdida_val(sv, yv).item()
                f1_v = f1_score(y_val, sv.argmax(1).numpy(), average="macro")
                f1_t = f1_score(yt[torch.cat([p[0] for p in pred_tr])].numpy(),
                                torch.cat([p[1] for p in pred_tr]).numpy(), average="macro")
            for k, v in zip(hist, (ep, tot / len(yt), f1_t, loss_v, f1_v)):
                hist[k].append(float(v))
            sched.step(f1_v)
            if f1_v > mejor_f1 + 1e-5:
                mejor_f1, mejor_estado, sin_mejora = f1_v, copy.deepcopy(self.red_.state_dict()), 0
                self.mejor_epoca_ = ep
            else:
                sin_mejora += 1
                if sin_mejora >= self.paciencia:
                    break
        self.red_.load_state_dict(mejor_estado)           # pesos de la mejor época
        self.red_.eval()
        self.historial_ = hist
        self.mejor_f1_val_ = mejor_f1
        return self

    @torch.no_grad()
    def predict_proba(self, X) -> np.ndarray:
        self.red_.eval()
        return torch.softmax(self.red_(self._estandarizar(X)), 1).numpy()

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(1)]

    def n_parametros(self) -> int:
        return sum(p.numel() for p in self.red_.parameters())


# ---------------------------------------------------------------------------
# Búsqueda de hiperparámetros
# ---------------------------------------------------------------------------

REJILLA = {
    "ocultas": [(64,), (128, 64), (256, 128), (256, 128, 64)],
    "dropout": [0.2, 0.4],
    "weight_decay": [1e-5, 1e-3],
    "lr": [1e-3],
}


def buscar_hiperparametros(X, y, grupos, rejilla: dict = REJILLA, n_pliegues: int = 3,
                           epocas: int = 60, verbose: bool = True) -> pd.DataFrame:
    """Búsqueda en rejilla con validación cruzada **agrupada** estratificada.

    Se agrupa por ráfaga de fotos (``grupo``) para que fotos casi idénticas no
    queden a la vez en el pliegue de entrenamiento y en el de validación, igual
    que en la partición del proyecto y en la búsqueda de A (04a).

    Devuelve una fila por combinación con el F1 macro medio en los pliegues de
    entrenamiento y de validación, ordenada de mejor a peor.
    """
    cv = StratifiedGroupKFold(n_splits=n_pliegues, shuffle=True, random_state=SEED)
    pliegues = list(cv.split(X, y, grupos))
    nombres = list(rejilla)
    filas = []
    for k, valores in enumerate(itertools.product(*rejilla.values()), 1):
        hp = dict(zip(nombres, valores))
        t0 = time.time()
        f1_tr, f1_va = [], []
        for tr, va in pliegues:
            m = MLPClasificador(epocas=epocas, **hp).fit(X[tr], y[tr], X[va], y[va])
            f1_tr.append(f1_score(y[tr], m.predict(X[tr]), average="macro"))
            f1_va.append(f1_score(y[va], m.predict(X[va]), average="macro"))
        filas.append({**hp, "F1_train_cv": np.mean(f1_tr), "F1_valid_cv": np.mean(f1_va),
                      "desv_cv": np.std(f1_va), "segundos": time.time() - t0})
        if verbose:
            print(f"[{k}] {hp} -> F1 val {filas[-1]['F1_valid_cv']:.4f} ({filas[-1]['segundos']:.0f} s)")
    return pd.DataFrame(filas).sort_values("F1_valid_cv", ascending=False).reset_index(drop=True)
