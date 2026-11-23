"""Predicción completa sobre una foto: segmentación, calidad, fruta y tamaño.

Es el punto de entrada para la interfaz (``app/``): recibe una foto RGB tal
como sale de la cámara o de un archivo y aplica **los mismos pasos** con los
que se prepararon los datos de entrenamiento:

    foto RGB
      -> segmentación (src/data/segmentacion.py, de A) -> fruta más grande
      -> d_norm sobre la máscara -> tamaño con los umbrales de su fruta
      -> recorte con fondo negro, lado máximo 256 (como src/data/recortes.py)
      -> cuadrado con relleno negro y 128 x 128 (como src/data/cargar.leer_imagen)
      -> modelo de calidad (CNN, transfer learning o ML clásico de A)

Si el preprocesamiento de la interfaz no fuera idéntico al del
entrenamiento, el modelo recibiría imágenes distintas a las que conoce y sus
predicciones no serían confiables.

Modelos disponibles (deben estar entrenados en ``experiments/checkpoints``):

| nombre       | archivo                   | entrada                        |
|--------------|---------------------------|--------------------------------|
| "cnn"        | cnn_simple.pt             | recorte 128 x 128              |
| "transfer"   | transfer_resnet18.pt      | recorte 128 x 128 (ImageNet)   |
| "svm", "xgboost", "random", "regresión" | ml_<nombre>.joblib (A) | 75 características manuales |

Los modelos clásicos no predicen la fruta. Para el tamaño se usa la fruta que
predice la CNN si su checkpoint existe; si no, la que indique el usuario o,
por último, los umbrales de todas las frutas.

Uso desde Python:
    from src.prediction.predictor import Predictor
    p = Predictor("cnn")
    r = p.predecir(rgb)          # rgb: np.ndarray (H, W, 3) uint8
    print(r.calidad, r.confianza, r.fruta, r.tamano, r.diametro_norm)

Uso desde la terminal:
    python -m src.prediction.predictor ruta/foto.jpg --modelo cnn
    python -m src.prediction.predictor ruta/carpeta --modelo cnn --guardar ruta/resultados
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from src.data.recortes import LADO_RECORTE
from src.data.segmentacion import Fruta, recortar, segmentar
from src.models.tamano import cargar_umbrales, clasificar_tamano
from src.utils.config import PATHS, TAMANO_IMAGEN

MODELOS_RED = {"cnn": "cnn_simple.pt", "transfer": "transfer_resnet18.pt"}


@dataclass
class Prediccion:
    calidad: str
    confianza: float
    probabilidades: dict[str, float]
    fruta: str | None
    confianza_fruta: float | None
    tamano: str
    diametro_norm: float
    n_frutas: int
    modelo: str
    caja: tuple[int, int, int, int] = (0, 0, 0, 0)   # x, y, ancho, alto en la foto original
    recorte: np.ndarray | None = field(default=None, repr=False)

    def resumen(self) -> str:
        fruta = f"{self.fruta} ({self.confianza_fruta:.0%})" if self.fruta and self.confianza_fruta else (self.fruta or "?")
        return (f"Calidad: {self.calidad} ({self.confianza:.0%}) | Fruta: {fruta} | "
                f"Tamaño: {self.tamano} (d_norm = {self.diametro_norm:.3f}) | Modelo: {self.modelo}")


def preparar_recorte(img: np.ndarray, fruta: Fruta, tamano: tuple[int, int] = TAMANO_IMAGEN) -> np.ndarray:
    """Recorte de la fruta con el mismo proceso de los datos de entrenamiento."""
    rec = recortar(img, fruta)                                   # fondo negro y margen del 8 %
    escala = LADO_RECORTE / max(rec.shape[:2])
    if escala < 1:                                               # como src/data/recortes.py
        rec = cv2.resize(rec, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    h, w = rec.shape[:2]                                         # como src/data/cargar.leer_imagen
    lado = max(h, w)
    lienzo = np.zeros((lado, lado, 3), np.uint8)
    lienzo[(lado - h) // 2:(lado - h) // 2 + h, (lado - w) // 2:(lado - w) // 2 + w] = rec
    return cv2.resize(lienzo, tamano, interpolation=cv2.INTER_AREA)


class Predictor:
    """Carga un modelo de calidad una sola vez y predice sobre fotos nuevas."""

    def __init__(self, modelo: str = "cnn", ruta_checkpoints: Path = PATHS["checkpoints"],
                 dispositivo: str | None = None):
        self.nombre = modelo.lower()
        self.dir = Path(ruta_checkpoints)
        self.disp = torch.device(dispositivo) if dispositivo else torch.device("cpu")
        self.umbrales = cargar_umbrales()
        self.red = self.transform = None
        self.ml = None
        self.red_fruta = self.transform_fruta = None

        if self.nombre in MODELOS_RED:
            self.red, ck, self.transform = self._cargar_red(self.nombre)
            self.clases, self.frutas = ck["clases"], ck["frutas"]
            self.red_fruta, self.transform_fruta = self.red, self.transform
        else:
            self._cargar_ml()
            if (self.dir / MODELOS_RED["cnn"]).exists():   # la CNN aporta la fruta para el tamaño
                self.red_fruta, ck, self.transform_fruta = self._cargar_red("cnn")
                self.frutas = ck["frutas"]

    # --- carga de modelos -------------------------------------------------
    def _cargar_red(self, nombre: str):
        from src.data.aumentacion import transformaciones

        ruta = self.dir / MODELOS_RED[nombre]
        if not ruta.exists():
            raise FileNotFoundError(f"No está {ruta}. Entrena el modelo con el notebook 04b (cnn) o 04d (transfer).")
        if nombre == "cnn":
            from src.models.cnn import cargar_checkpoint
            return (*cargar_checkpoint(ruta, self.disp), transformaciones(entrenamiento=False))
        from src.models.transfer import cargar_checkpoint, transformaciones_imagenet
        return (*cargar_checkpoint(ruta, self.disp), transformaciones_imagenet(entrenamiento=False))

    def _cargar_ml(self) -> None:
        import joblib

        candidatos = sorted(self.dir.glob(f"ml_{self.nombre}*.joblib"))
        if not candidatos:
            disponibles = [p.stem for p in self.dir.glob("ml_*.joblib")]
            raise FileNotFoundError(f"No hay ml_{self.nombre}*.joblib en {self.dir}. "
                                    f"Disponibles: {disponibles or 'ninguno (ejecuta el notebook 04a)'}")
        datos = joblib.load(candidatos[0])
        self.ml, self.clases, self.feats = datos["modelo"], datos["clases"], datos["caracteristicas"]

    # --- predicción -------------------------------------------------------
    @torch.no_grad()
    def _red(self, red, transform, recorte):
        x = transform(recorte).unsqueeze(0).to(self.disp)
        lc, lf = red(x)
        return torch.softmax(lc, 1)[0].cpu().numpy(), torch.softmax(lf, 1)[0].cpu().numpy()

    def predecir(self, rgb: np.ndarray, fruta: str | None = None) -> Prediccion | None:
        """Predice sobre una foto RGB uint8. Devuelve None si no encuentra fruta.

        fruta: opcional, la fruta si el usuario la conoce. Si se indica, se usa
        para el tamaño en lugar de la fruta predicha.
        """
        img, frutas = segmentar(rgb, separar=False)   # la entrada es una sola fruta (enunciado 1.2)
        if not frutas:
            return None
        f = frutas[0]                                  # la más grande
        recorte = preparar_recorte(img, f)

        prob_fruta = None
        if self.red is not None:
            prob, prob_fruta = self._red(self.red, self.transform, recorte)
        else:
            from src.features.extraer import caracteristicas
            vector = caracteristicas(recorte)
            x = np.array([[vector[c] for c in self.feats]])
            prob = self.ml.predict_proba(x)[0]
            if self.red_fruta is not None:
                _, prob_fruta = self._red(self.red_fruta, self.transform_fruta, recorte)

        k = int(np.argmax(prob))
        conf_fruta = None
        if prob_fruta is not None and fruta is None:   # si el usuario indicó la fruta, se respeta
            j = int(np.argmax(prob_fruta))
            fruta, conf_fruta = self.frutas[j], float(prob_fruta[j])

        # la caja está en la imagen de trabajo (lado <= 512): se lleva a la foto original
        escala = rgb.shape[0] / img.shape[0]
        x, y, w, h = (int(round(v * escala)) for v in f.caja)
        return Prediccion(
            calidad=self.clases[k], confianza=float(prob[k]),
            probabilidades={c: float(p) for c, p in zip(self.clases, prob)},
            fruta=fruta, confianza_fruta=conf_fruta,
            tamano=clasificar_tamano(f.diametro_norm, fruta, self.umbrales),
            diametro_norm=float(f.diametro_norm), n_frutas=len(frutas), modelo=self.nombre,
            caja=(x, y, w, h), recorte=recorte,
        )

    def predecir_archivo(self, ruta: str | Path, fruta: str | None = None) -> Prediccion | None:
        from PIL import Image, ImageOps

        try:
            from pillow_heif import register_heif_opener   # fotos .heic de iPhone
            register_heif_opener()
        except ImportError:
            pass
        with Image.open(ruta) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        return self.predecir(rgb, fruta)


def dibujar(rgb: np.ndarray, r: Prediccion) -> np.ndarray:
    """Copia de la foto con la caja de la fruta y el resultado escrito encima."""
    colores = {"buena": (40, 170, 60), "regular": (230, 170, 20), "mala": (210, 40, 40)}
    salida = rgb.copy()
    x, y, w, h = r.caja
    color = colores.get(r.calidad, (60, 60, 200))
    grosor = max(2, rgb.shape[1] // 300)
    cv2.rectangle(salida, (x, y), (x + w, y + h), color, grosor)
    texto = f"{r.calidad} {r.confianza:.0%} | {r.tamano}"
    escala = max(0.6, rgb.shape[1] / 1200)
    cv2.putText(salida, texto, (x, max(30, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)
    return salida


EXTENSIONES = {".jpg", ".jpeg", ".png", ".heic", ".webp", ".bmp"}

# Nombres de carpeta aceptados para saber qué fruta hay en cada foto
CARPETA_A_FRUTA = {
    "apple": "manzana", "manzana": "manzana", "manzanas": "manzana",
    "banana": "banano", "bananas": "banano", "banano": "banano", "bananos": "banano",
    "guava": "guayaba", "guayaba": "guayaba", "guayabas": "guayaba",
    "lime": "lima", "lemon": "lima", "lima": "lima", "limas": "lima", "limon": "lima", "limón": "lima",
    "orange": "naranja", "naranja": "naranja", "naranjas": "naranja",
    "pomegranate": "granada", "granada": "granada", "granadas": "granada",
}


def predecir_carpeta(p: Predictor, carpeta: Path, salida: Path | None = None):
    """Predice todas las fotos de una carpeta (y sus subcarpetas).

    Si las subcarpetas tienen el nombre de la fruta (Apple, Banana, Manzana...),
    se usa como fruta esperada para medir si la CNN reconoce bien la fruta.
    Devuelve un DataFrame con una fila por foto.
    """
    import pandas as pd

    fotos = sorted(f for f in carpeta.rglob("*") if f.suffix.lower() in EXTENSIONES)
    if salida:
        salida.mkdir(parents=True, exist_ok=True)
    filas = []
    for k, f in enumerate(fotos, 1):
        esperada = CARPETA_A_FRUTA.get(f.parent.name.strip().lower())
        try:
            r = p.predecir_archivo(f)
        except Exception as err:                      # foto dañada o formato no soportado
            filas.append({"archivo": str(f.relative_to(carpeta)), "fruta_esperada": esperada, "error": str(err)[:80]})
            continue
        if r is None:
            filas.append({"archivo": str(f.relative_to(carpeta)), "fruta_esperada": esperada, "error": "sin fruta"})
            continue
        filas.append({"archivo": str(f.relative_to(carpeta)), "fruta_esperada": esperada,
                      "fruta_predicha": r.fruta, "confianza_fruta": r.confianza_fruta,
                      "calidad": r.calidad, "confianza": r.confianza, "tamano": r.tamano,
                      "diametro_norm": round(r.diametro_norm, 4), "n_frutas": r.n_frutas,
                      **{f"prob_{c}": round(v, 4) for c, v in r.probabilidades.items()}})
        if salida:
            from PIL import Image, ImageOps
            with Image.open(f) as im:
                rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
            destino = salida / f.relative_to(carpeta).with_suffix(".jpg")
            destino.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(destino), cv2.cvtColor(dibujar(rgb, r), cv2.COLOR_RGB2BGR))
        print(f"[{k}/{len(fotos)}] {f.name}: {r.resumen()}")
    return pd.DataFrame(filas)


def resumen_carpeta(df) -> None:
    """Imprime un resumen por fruta de las predicciones de ``predecir_carpeta``."""
    import pandas as pd

    ok = df[df["error"].isna()] if "error" in df.columns else df
    print(f"\nFotos procesadas: {len(df)} | con fruta detectada: {len(ok)} | con error: {len(df) - len(ok)}")
    if ok.empty:
        return
    grupo = ok["fruta_esperada"].fillna("(sin carpeta de fruta)")
    print("\nCalidad predicha por carpeta:")
    print(pd.crosstab(grupo, ok["calidad"], margins=True, margins_name="Total").to_string())
    print("\nTamaño predicho por carpeta:")
    print(pd.crosstab(grupo, ok["tamano"]).to_string())
    con_fruta = ok[ok["fruta_esperada"].notna() & ok["fruta_predicha"].notna()]
    if len(con_fruta):
        acierto = (con_fruta["fruta_esperada"] == con_fruta["fruta_predicha"]).groupby(con_fruta["fruta_esperada"]).mean()
        print("\nAcierto de la CNN en la fruta (según el nombre de la carpeta):")
        print(acierto.round(3).to_string())
        print(f"Total: {(con_fruta['fruta_esperada'] == con_fruta['fruta_predicha']).mean():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Predice calidad, fruta y tamaño en una foto o en una carpeta de fotos.")
    ap.add_argument("imagen", type=Path, help="una foto o una carpeta (se recorren sus subcarpetas)")
    ap.add_argument("--modelo", default="cnn", help="cnn, transfer, svm, xgboost, random o regresión")
    ap.add_argument("--fruta", default=None, help="fruta conocida (se usa para el tamaño en lugar de la predicha)")
    ap.add_argument("--guardar", type=Path, default=None,
                    help="foto: ruta de la imagen con el resultado dibujado | carpeta: carpeta donde guardar las imágenes")
    ap.add_argument("--csv", type=Path, default=None, help="solo carpetas: ruta del CSV con las predicciones")
    args = ap.parse_args()

    p = Predictor(args.modelo)
    if args.imagen.is_dir():
        df = predecir_carpeta(p, args.imagen, args.guardar)
        resumen_carpeta(df)
        ruta_csv = args.csv or (args.imagen / f"predicciones_{args.modelo}.csv")
        df.to_csv(ruta_csv, index=False, encoding="utf-8")
        print("\nPredicciones guardadas en", ruta_csv)
        return

    r = p.predecir_archivo(args.imagen, args.fruta)
    if r is None:
        print("No se encontró ninguna fruta en la imagen.")
        return
    print(r.resumen())
    print("Probabilidades:", {c: round(v, 3) for c, v in r.probabilidades.items()})
    if r.n_frutas > 1:
        print(f"Aviso: se detectaron {r.n_frutas} regiones; se usó la más grande.")
    if args.guardar:
        from PIL import Image, ImageOps
        with Image.open(args.imagen) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        cv2.imwrite(str(args.guardar), cv2.cvtColor(dibujar(rgb, r), cv2.COLOR_RGB2BGR))
        print("Imagen guardada en", args.guardar)


if __name__ == "__main__":
    main()
