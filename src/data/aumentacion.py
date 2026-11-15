"""Aumentación de datos (data augmentation) para entrenar la CNN.

La aumentación genera, en cada época, versiones modificadas de los recortes de
entrenamiento. Así el modelo ve más variedad sin necesidad de nuevas fotos y se
reduce el sobreajuste.

Criterio: **solo se aplican transformaciones que no cambian la calidad de la
fruta**. Una fruta buena rotada sigue siendo buena; una fruta buena con el
color cambiado podría parecer mala. Por eso:

| Transformación | Se usa | Justificación |
|----------------|:------:|---------------|
| Rotación 0-360° | Sí | La fruta no tiene una orientación "correcta" en la foto |
| Volteo horizontal y vertical | Sí | Ídem |
| Recorte y escala leves (85-100 %) | Sí | Simula otra distancia de la cámara y errores de segmentación |
| Brillo y contraste (±20 %) | Sí | Simula otra iluminación (tienda, casa, exterior) |
| Saturación (±10 %) | Leve | Variación de cámara, sin borrar el color de la madurez |
| Matiz (hue) | **No** | Cambiaría una naranja verde en amarilla o una mancha parda en roja: altera la etiqueta |
| Borrado aleatorio (random erasing) | **No** | Podría tapar justo el defecto y dejar una fruta "mala" sin evidencia |
| Desenfoque fuerte | **No** | Los recortes ya son de baja resolución; borraría la textura de los defectos |

Después de aumentar, cada canal se normaliza con la media y desviación de los
píxeles de entrenamiento (calculadas una sola vez con ``calcular_estadisticas``):

    x' = (x - mu_c) / sigma_c

Esto centra los datos en cero, lo que facilita la optimización por descenso de
gradiente. Validación, test y la interfaz usan solo la normalización, sin
aumentación, para evaluar siempre la misma imagen.

Uso:
    from src.data.aumentacion import transformaciones
    from src.data.cargar import RecortesDataset

    ds_train = RecortesDataset("train", transform=transformaciones(entrenamiento=True))
    ds_val   = RecortesDataset("val",   transform=transformaciones(entrenamiento=False))
"""

from __future__ import annotations

import numpy as np

from src.utils.config import TAMANO_IMAGEN

# Media y desviación por canal (RGB, escala [0, 1]) de los recortes de train,
# incluido el fondo negro. Calculadas con calcular_estadisticas().
MEDIA_RGB = (0.2879, 0.2073, 0.1256)
DESV_RGB = (0.3560, 0.2827, 0.1905)

PARAMETROS = {
    "rotacion_grados": 180,
    "prob_volteo": 0.5,
    "escala_recorte": (0.85, 1.0),
    "brillo": 0.20,
    "contraste": 0.20,
    "saturacion": 0.10,
    "matiz": 0.0,
}


def transformaciones(entrenamiento: bool, tamano: tuple[int, int] = TAMANO_IMAGEN):
    """Devuelve la transformación de torchvision para entrenamiento o evaluación.

    Recibe la imagen como arreglo numpy (H, W, 3) uint8 en RGB, que es lo que
    entrega ``RecortesDataset``, y devuelve un tensor float (3, H, W).
    """
    import torch
    from torchvision.transforms import v2

    base = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]
    normalizar = v2.Normalize(MEDIA_RGB, DESV_RGB)
    if not entrenamiento:
        return v2.Compose([*base, v2.Resize(tamano, antialias=True), normalizar])

    p = PARAMETROS
    return v2.Compose([
        *base,
        v2.RandomRotation(p["rotacion_grados"], fill=0.0),  # el fondo sigue negro
        v2.RandomHorizontalFlip(p["prob_volteo"]),
        v2.RandomVerticalFlip(p["prob_volteo"]),
        v2.RandomResizedCrop(tamano, scale=p["escala_recorte"], ratio=(0.9, 1.1), antialias=True),
        v2.ColorJitter(brightness=p["brillo"], contrast=p["contraste"], saturation=p["saturacion"], hue=p["matiz"]),
        normalizar,
    ])


def desnormalizar(tensor) -> np.ndarray:
    """Convierte un tensor normalizado (3, H, W) en imagen RGB uint8 para verla."""
    x = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    x = x * np.array(DESV_RGB) + np.array(MEDIA_RGB)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def calcular_estadisticas() -> tuple[np.ndarray, np.ndarray]:
    """Media y desviación por canal de todos los píxeles de los recortes de train."""
    from src.data.cargar import cargar_recortes, leer_imagen

    suma, suma2, n = np.zeros(3), np.zeros(3), 0
    for ruta in cargar_recortes("train")["ruta_abs"]:
        x = leer_imagen(ruta).reshape(-1, 3).astype(np.float64) / 255
        suma += x.sum(0)
        suma2 += (x**2).sum(0)
        n += len(x)
    media = suma / n
    return media, np.sqrt(suma2 / n - media**2)


if __name__ == "__main__":
    m, s = calcular_estadisticas()
    print("MEDIA_RGB =", tuple(m.round(4)))
    print("DESV_RGB =", tuple(s.round(4)))
