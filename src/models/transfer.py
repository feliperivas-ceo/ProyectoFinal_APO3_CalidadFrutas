"""Transfer learning con ResNet18 preentrenada en ImageNet (comparación opcional).

El enunciado permite transfer learning **siempre que se congelen capas y se
añadan capas propias**. Aquí:

- La base es ResNet18 (He et al., 2016), la ResNet más pequeña de torchvision.
  Sus bloques residuales son los mismos vistos en la guía de clase
  (*CNN_VGG_ResNet_TL_GUIA*): y = F(x) + x.
- Se **congelan** todas las capas convolucionales y se reemplaza la capa final
  (``fc``, que clasificaba 1.000 clases de ImageNet) por capas propias:
  Dense 128 -> ReLU -> Dropout 0,5 y dos salidas (calidad y fruta), igual que
  en la CNN simple para que la comparación sea justa.
- Etapa 1, **extracción de características**: solo se entrenan las capas propias.
- Etapa 2, **fine-tuning parcial**: se descongela solo el último bloque
  (``layer4``) y se entrena con una tasa de aprendizaje 10 veces menor. El
  resto de la red sigue congelado.

Detalle importante (objetivo 4 de la guía de clase): las capas BatchNorm de la
parte congelada deben quedarse en modo evaluación. Si no, ``model.train()``
las pondría a actualizar sus medias y varianzas con nuestras frutas, y la red
dejaría de ser la que se entrenó en ImageNet aunque sus pesos estén congelados.

La red preentrenada espera imágenes normalizadas con la media y desviación de
ImageNet, no con las de nuestros recortes. Por eso se usan las mismas
transformaciones de A (``src/data/aumentacion.py``) cambiando solo el último
paso de normalización.

Referencia: K. He, X. Zhang, S. Ren y J. Sun, "Deep Residual Learning for
Image Recognition", CVPR 2016. Pesos: torchvision ``ResNet18_Weights.IMAGENET1K_V1``.
"""

from __future__ import annotations

from dataclasses import asdict

import torch
from torch import nn

from src.data.aumentacion import transformaciones
from src.models.cnn import Hiperparametros, dispositivo
from src.utils.config import FRUTAS, TAMANO_IMAGEN

MEDIA_IMAGENET = (0.485, 0.456, 0.406)
DESV_IMAGENET = (0.229, 0.224, 0.225)


def transformaciones_imagenet(entrenamiento: bool, tamano: tuple[int, int] = TAMANO_IMAGEN):
    """Las transformaciones de A, pero normalizando con las estadísticas de ImageNet."""
    from torchvision.transforms import v2

    base = transformaciones(entrenamiento, tamano)
    assert isinstance(base.transforms[-1], v2.Normalize)
    return v2.Compose([*base.transforms[:-1], v2.Normalize(MEDIA_IMAGENET, DESV_IMAGENET)])


def desnormalizar_imagenet(tensor):
    import numpy as np

    x = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    x = x * np.array(DESV_IMAGENET) + np.array(MEDIA_IMAGENET)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


class TransferResNet(nn.Module):
    """ResNet18 congelada + capas densas propias + dos cabezas (calidad y fruta)."""

    def __init__(self, n_clases: int, n_frutas: int = len(FRUTAS), preentrenada: bool = True,
                 densa: int = 128, dropout: float = 0.5):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        self.base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if preentrenada else None)
        n_caracteristicas = self.base.fc.in_features          # 512
        self.base.fc = nn.Identity()                           # se quita la capa de ImageNet
        self.cabeza = nn.Sequential(nn.Linear(n_caracteristicas, densa), nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.cabeza_calidad = nn.Linear(densa, n_clases)
        self.cabeza_fruta = nn.Linear(densa, n_frutas)
        self.congelar_base()

    # --- congelar y descongelar ------------------------------------------
    def congelar_base(self) -> None:
        for p in self.base.parameters():
            p.requires_grad = False

    def descongelar(self, bloques: tuple[str, ...] = ("layer4",)) -> None:
        """Permite entrenar solo los bloques indicados de la ResNet."""
        for nombre in bloques:
            for p in getattr(self.base, nombre).parameters():
                p.requires_grad = True

    def train(self, mode: bool = True):
        """Como ``nn.Module.train``, pero las BatchNorm congeladas siguen en eval."""
        super().train(mode)
        if mode:
            for m in self.base.modules():
                if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
                    m.eval()
        return self

    def forward(self, x):
        h = self.cabeza(self.base(x))
        return self.cabeza_calidad(h), self.cabeza_fruta(h)


def contar_parametros(modelo: nn.Module) -> dict:
    total = sum(p.numel() for p in modelo.parameters())
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    return {"total": total, "entrenables": entrenables, "congelados": total - entrenables}


def guardar_checkpoint(ruta, modelo: TransferResNet, clases: list[str], hp: dict, historial) -> None:
    torch.save({"arquitectura": "resnet18", "estado": modelo.state_dict(), "clases": clases,
                "frutas": FRUTAS, "normalizacion": "imagenet",
                "hiperparametros": {k: asdict(v) if isinstance(v, Hiperparametros) else v for k, v in hp.items()},
                "historial": historial.to_dict(orient="list")}, ruta)


def cargar_checkpoint(ruta, disp: torch.device | None = None):
    disp = disp or dispositivo()
    from src.utils.config import cargar_pesos
    ck = cargar_pesos(ruta, disp)
    modelo = TransferResNet(len(ck["clases"]), len(ck["frutas"]), preentrenada=False).to(disp)
    modelo.load_state_dict(ck["estado"])
    modelo.eval()
    return modelo, ck
