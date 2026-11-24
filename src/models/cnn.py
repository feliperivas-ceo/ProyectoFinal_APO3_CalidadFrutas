"""CNN simple para clasificar la calidad de un recorte de fruta.

Arquitectura basada en la vista en clase (notebook 02-CNN, ejemplo de
hymenoptera): tres bloques convolucionales Conv -> BatchNorm -> ReLU -> MaxPool
con 32, 64 y 128 filtros, seguidos de capas densas con Dropout. Se escribe en
PyTorch porque la carga de datos y la aumentación del proyecto
(``src/data/cargar.py`` y ``src/data/aumentacion.py``) ya están en PyTorch.

Cambios frente al modelo de clase, y por qué:

1. **Pooling adaptativo a 4x4 antes de aplanar.** Con entradas de 128x128 y tres
   MaxPool, la última capa queda de 16x16x128 = 32.768 valores. Una capa densa
   de 128 neuronas sobre eso tendría ~4,2 millones de pesos, casi todos los del
   modelo (lo mismo que se vio con VGG en la guía de clase). Promediando a 4x4
   quedan 2.048 entradas y ~262 mil pesos en la primera densa, lo que reduce
   el sobreajuste con solo ~8.300 imágenes de entrenamiento.
2. **Dos salidas (multitarea).** Una cabeza predice la calidad y otra la fruta.
   La fruta sirve después para estimar el tamaño, porque los umbrales de
   pequeño / mediano / grande dependen de la fruta (ver ``src/models/tamano.py``).
   La pérdida total es

       L = CE_w(calidad) + lambda * CE(fruta),   lambda = 1

   donde CE_w es la entropía cruzada ponderada por clase para compensar el
   desbalance (w_c = N / (K n_c)).

Uso:
    from src.models.cnn import CNNSimple, RecortesCNN, entrenar, predecir
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.data.cargar import cargar_recortes, leer_imagen
from src.evaluation.metricas import metricas_clasificacion
from src.utils.config import CLASES_CALIDAD, FRUTAS, TAMANO_IMAGEN


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------

def clases_presentes(df: pd.DataFrame) -> list[str]:
    """Clases de calidad que hay en los datos, en orden alfabético.

    Se usa el mismo orden que el LabelEncoder del notebook 04a (A), para que
    las matrices de confusión de todos los modelos queden alineadas.
    """
    return sorted(c for c in CLASES_CALIDAD if c in set(df["calidad"]))


class RecortesCNN(Dataset):
    """Recortes de un subconjunto con su calidad y su fruta.

    Es como ``RecortesDataset`` de A, pero además devuelve la fruta (para la
    segunda cabeza) y puede guardar las imágenes en memoria para que cada
    época no tenga que volver a leer los PNG del disco.

    Devuelve (imagen, calidad_id, fruta_id).
    """

    def __init__(self, split: str, clases: list[str], transform=None,
                 tamano: tuple[int, int] = TAMANO_IMAGEN, en_memoria: bool = True):
        self.df = cargar_recortes(split)
        self.df = self.df[self.df["calidad"].isin(clases)].reset_index(drop=True)
        self.clases = clases
        self.transform = transform
        self.tamano = tamano
        self.y_calidad = self.df["calidad"].map({c: i for i, c in enumerate(clases)}).to_numpy()
        self.y_fruta = self.df["fruta"].map({f: i for i, f in enumerate(FRUTAS)}).to_numpy()
        self.imagenes = None
        if en_memoria and len(self.df):
            # 8.300 imágenes de 128x128x3 en uint8 ocupan unos 400 MB
            self.imagenes = np.stack([leer_imagen(r, tamano) for r in self.df["ruta_abs"]])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = self.imagenes[i] if self.imagenes is not None else leer_imagen(self.df.loc[i, "ruta_abs"], self.tamano)
        if self.transform is not None:
            img = self.transform(img)
        else:
            img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return img, int(self.y_calidad[i]), int(self.y_fruta[i])


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------

def bloque_conv(c_in: int, c_out: int) -> nn.Sequential:
    """Conv 3x3 (padding same) -> BatchNorm -> ReLU -> MaxPool 2x2."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),  # BN ya tiene sesgo
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CNNSimple(nn.Module):
    """Tres bloques convolucionales + capas densas + dos cabezas de salida."""

    def __init__(self, n_clases: int, n_frutas: int = len(FRUTAS),
                 filtros: tuple[int, ...] = (32, 64, 128), densas: tuple[int, ...] = (128, 64),
                 dropout: tuple[float, ...] = (0.5, 0.3), pool_final: int = 4):
        super().__init__()
        capas, c = [], 3
        for f in filtros:
            capas.append(bloque_conv(c, f))
            c = f
        self.extractor = nn.Sequential(*capas)
        self.pool = nn.AdaptiveAvgPool2d(pool_final)

        densa, d = [nn.Flatten()], c * pool_final * pool_final
        for n, p in zip(densas, dropout):
            densa += [nn.Linear(d, n), nn.ReLU(inplace=True), nn.Dropout(p)]
            d = n
        self.densas = nn.Sequential(*densa)
        self.cabeza_calidad = nn.Linear(d, n_clases)
        self.cabeza_fruta = nn.Linear(d, n_frutas)

    def forward(self, x):
        h = self.densas(self.pool(self.extractor(x)))
        # Se devuelven logits: softmax va dentro de CrossEntropyLoss
        return self.cabeza_calidad(h), self.cabeza_fruta(h)


def resumen(modelo: nn.Module, entrada: tuple[int, int, int] = (3, *TAMANO_IMAGEN)) -> pd.DataFrame:
    """Tabla capa por capa con la forma de salida y el número de parámetros
    (equivalente a ``model.summary()`` de Keras)."""
    filas, ganchos = [], []

    def registrar(nombre):
        def gancho(m, _, salida):
            s = salida[0] if isinstance(salida, tuple) else salida
            filas.append({"capa": nombre, "tipo": type(m).__name__,
                          "salida": tuple(s.shape[1:]),
                          "parametros": sum(p.numel() for p in m.parameters(recurse=False))})
        return gancho

    for nombre, m in modelo.named_modules():
        if len(list(m.children())) == 0:
            ganchos.append(m.register_forward_hook(registrar(nombre)))
    estado = modelo.training
    modelo.eval()
    with torch.no_grad():
        modelo(torch.zeros(1, *entrada, device=next(modelo.parameters()).device))
    modelo.train(estado)
    for g in ganchos:
        g.remove()
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------

@dataclass
class Hiperparametros:
    epocas: int = 40
    batch: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    # Con 0,5 la fruta solo llegó a 0,75 de exactitud en test. Con 1 ambas tareas pesan igual.
    lambda_fruta: float = 1.0
    paciencia: int = 8            # early stopping sobre el F1 macro de val
    paciencia_lr: int = 3         # ReduceLROnPlateau
    factor_lr: float = 0.5


def dispositivo() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predecir(modelo: nn.Module, cargador: DataLoader, disp: torch.device | None = None):
    """Probabilidades de calidad y de fruta, y las etiquetas reales."""
    disp = disp or next(modelo.parameters()).device
    modelo.eval()
    pc, pf, yc, yf = [], [], [], []
    for x, c, f in cargador:
        lc, lf = modelo(x.to(disp))
        pc.append(torch.softmax(lc, 1).cpu())
        pf.append(torch.softmax(lf, 1).cpu())
        yc.append(c)
        yf.append(f)
    return (torch.cat(pc).numpy(), torch.cat(pf).numpy(),
            torch.cat(yc).numpy(), torch.cat(yf).numpy())


def _una_epoca(modelo, cargador, perdida_c, perdida_f, lam, opt, disp):
    """Recorre el cargador una vez. Si ``opt`` es None solo evalúa."""
    entrenando = opt is not None
    modelo.train(entrenando)
    total, n, aciertos, aciertos_f = 0.0, 0, 0, 0
    y_true, y_pred = [], []
    with torch.set_grad_enabled(entrenando):
        for x, c, f in cargador:
            x, c, f = x.to(disp), c.to(disp), f.to(disp)
            lc, lf = modelo(x)
            loss = perdida_c(lc, c) + lam * perdida_f(lf, f)
            if entrenando:
                opt.zero_grad()
                loss.backward()        # retropropagación
                opt.step()
            total += loss.item() * len(x)
            n += len(x)
            pred = lc.argmax(1)
            aciertos += (pred == c).sum().item()
            aciertos_f += (lf.argmax(1) == f).sum().item()
            y_true.append(c.cpu()); y_pred.append(pred.cpu())
    f1 = f1_score(torch.cat(y_true), torch.cat(y_pred), average="macro")
    return total / n, aciertos / n, f1, aciertos_f / n


def entrenar(modelo: nn.Module, dl_train: DataLoader, dl_val: DataLoader,
             pesos_clase: torch.Tensor, hp: Hiperparametros = Hiperparametros(),
             disp: torch.device | None = None, verbose: bool = True):
    """Entrena con Adam, reduce la tasa de aprendizaje cuando val se estanca y
    se detiene antes (early stopping) si el F1 macro de val no mejora.

    Devuelve el modelo con los pesos de la mejor época y el historial.
    """
    disp = disp or dispositivo()
    modelo.to(disp)
    perdida_c = nn.CrossEntropyLoss(weight=pesos_clase.to(disp))
    perdida_f = nn.CrossEntropyLoss()
    # Solo se optimizan los pesos entrenables (en transfer learning hay capas congeladas)
    entrenables = [p for p in modelo.parameters() if p.requires_grad]
    opt = torch.optim.Adam(entrenables, lr=hp.lr, weight_decay=hp.weight_decay)
    planificador = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=hp.factor_lr, patience=hp.paciencia_lr)

    historial = []
    mejor_f1, mejor_estado, sin_mejora = -1.0, None, 0
    for epoca in range(1, hp.epocas + 1):
        t0 = time.time()
        tr = _una_epoca(modelo, dl_train, perdida_c, perdida_f, hp.lambda_fruta, opt, disp)
        va = _una_epoca(modelo, dl_val, perdida_c, perdida_f, hp.lambda_fruta, None, disp)
        planificador.step(va[2])
        historial.append({"epoca": epoca,
                          "loss_train": tr[0], "acc_train": tr[1], "f1_train": tr[2],
                          "loss_val": va[0], "acc_val": va[1], "f1_val": va[2],
                          "acc_fruta_train": tr[3], "acc_fruta_val": va[3],
                          "lr": opt.param_groups[0]["lr"], "segundos": time.time() - t0})
        if verbose:
            print(f"Época {epoca:2d} | pérdida {tr[0]:.4f} / {va[0]:.4f} | "
                  f"acc {tr[1]:.3f} / {va[1]:.3f} | F1 {tr[2]:.3f} / {va[2]:.3f} | fruta {tr[3]:.3f} / {va[3]:.3f} | "
                  f"lr {opt.param_groups[0]['lr']:.0e} | {time.time() - t0:.0f} s")
        if va[2] > mejor_f1:
            mejor_f1, mejor_estado, sin_mejora = va[2], copy.deepcopy(modelo.state_dict()), 0
        else:
            sin_mejora += 1
            if sin_mejora >= hp.paciencia:
                if verbose:
                    print(f"Early stopping: {hp.paciencia} épocas sin mejorar el F1 de val.")
                break

    modelo.load_state_dict(mejor_estado)
    hist = pd.DataFrame(historial)
    return modelo, hist


def guardar_checkpoint(ruta, modelo: CNNSimple, clases: list[str], hp: Hiperparametros, historial: pd.DataFrame):
    torch.save({"estado": modelo.state_dict(), "clases": clases, "frutas": FRUTAS,
                "hiperparametros": asdict(hp), "historial": historial.to_dict(orient="list")}, ruta)


def cargar_checkpoint(ruta, disp: torch.device | None = None):
    """Carga una CNNSimple guardada con ``guardar_checkpoint``. Útil para la interfaz."""
    disp = disp or dispositivo()
    from src.utils.config import cargar_pesos
    ck = cargar_pesos(ruta, disp)
    modelo = CNNSimple(len(ck["clases"]), len(ck["frutas"])).to(disp)
    modelo.load_state_dict(ck["estado"])
    modelo.eval()
    return modelo, ck


def metricas_cnn(prob_calidad: np.ndarray, y_calidad: np.ndarray) -> dict:
    return metricas_clasificacion(y_calidad, prob_calidad.argmax(1), prob_calidad)
