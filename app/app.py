"""Interfaz gráfica (Streamlit) del clasificador de calidad y tamaño de frutas.

Fase CRISP-DM 6: Despliegue. Responsable: Integrante C.

Permite cargar una foto o capturarla con la cámara y muestra:
  - la clase de calidad (buena / mala, y regular cuando se integre) con su confianza,
  - el tamaño relativo (pequeño, mediano, grande) y el diámetro normalizado,
  - la fruta reconocida, la caja sobre la foto y el recorte que ve el modelo.

Toda la lógica de predicción está en ``src/prediction/predictor.py`` (B), que
aplica a la foto **el mismo preprocesamiento** con el que se entrenaron los
modelos. Esta interfaz solo la usa; no repite ningún paso.

Ejecución (desde la raíz del repositorio):
    streamlit run app/app.py

El modelo por defecto es el que B indica como mejor en
``experiments/results/evaluacion_final.json`` (hoy, Transfer ResNet18). Sus pesos
no están en Git: se descargan del Release ``modelos-v1`` y se copian a
``experiments/checkpoints/`` (ver docs/GUIA_EJECUCION.md).

Privacidad: la foto se procesa en memoria, en el computador donde corre la
aplicación. No se guarda en disco ni se envía a ningún servidor.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from src.prediction.predictor import Predictor, dibujar
from src.utils.config import PATHS

try:                                    # fotos .heic de iPhone
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

# clave del Predictor -> (nombre que ve el usuario, archivo que necesita)
MODELOS = {
    "transfer": ("Transfer ResNet18 (mejor modelo)", "transfer_resnet18.pt"),
    "cnn": ("CNN simple", "cnn_simple.pt"),
    "mlp": ("MLP sobre características manuales", "ml_mlp.joblib"),
    "svm": ("SVM (RBF)", "ml_svm.joblib"),
    "xgboost": ("XGBoost", "ml_xgboost.joblib"),
}
NOMBRE_A_CLAVE = {"transfer resnet18": "transfer", "cnn simple": "cnn", "mlp": "mlp",
                  "svm (rbf)": "svm", "xgboost": "xgboost"}
COLORES = {"buena": "#2ca02c", "regular": "#e0a500", "mala": "#d62728"}
UMBRAL_CONFIANZA = 0.70       # por debajo se pide revisión humana (ver docs/ETICA.md)


def mejor_modelo_de_b() -> str:
    """Modelo que B eligió como mejor en la evaluación (mayor F1 macro en validación)."""
    ruta = PATHS["results"] / "evaluacion_final.json"
    try:
        nombre = json.loads(ruta.read_text(encoding="utf-8"))["mejor_modelo"]
        return NOMBRE_A_CLAVE.get(nombre.lower(), "cnn")
    except (OSError, KeyError, ValueError):
        return "cnn"


def modelos_disponibles() -> dict[str, str]:
    """Modelos cuyo archivo está en experiments/checkpoints."""
    return {k: n for k, (n, f) in MODELOS.items() if (PATHS["checkpoints"] / f).exists()}


@st.cache_resource(show_spinner="Cargando el modelo...")
def cargar_predictor(clave: str) -> Predictor:
    return Predictor(clave)


def leer_foto(datos: bytes) -> np.ndarray:
    """Foto subida o capturada -> RGB uint8, con la orientación EXIF corregida."""
    with Image.open(io.BytesIO(datos)) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def imagen_ancha(img, **kw) -> None:
    """st.image a todo el ancho: `width="stretch"` en Streamlit nuevo, `use_container_width` en el viejo."""
    try:
        st.image(img, width="stretch", **kw)
    except Exception:
        st.image(img, use_container_width=True, **kw)


def mostrar_resultado(rgb: np.ndarray, r, umbral: float) -> None:
    color = COLORES.get(r.calidad, "#555")
    col_img, col_res = st.columns([3, 2], gap="large")
    with col_img:
        imagen_ancha(dibujar(rgb, r), caption="Fruta detectada")
    with col_res:
        st.markdown(
            f"<div style='border-left:8px solid {color};padding:6px 14px;background:rgba(128,128,128,.10)'>"
            f"<div style='font-size:.9rem;opacity:.7'>Calidad</div>"
            f"<div style='font-size:2.2rem;font-weight:700;color:{color}'>{r.calidad.capitalize()}</div>"
            f"<div>Confianza: <b>{r.confianza:.0%}</b></div></div>",
            unsafe_allow_html=True,
        )
        st.write("")
        c1, c2 = st.columns(2)
        c1.metric("Tamaño", r.tamano.capitalize())
        c2.metric("Diámetro normalizado", f"{r.diametro_norm:.3f}")
        if r.fruta:
            conf = f" ({r.confianza_fruta:.0%})" if r.confianza_fruta else ""
            st.write(f"**Fruta:** {r.fruta.capitalize()}{conf}")
        st.write("**Probabilidad por clase**")
        for clase, p in sorted(r.probabilidades.items(), key=lambda kv: -kv[1]):
            st.progress(float(p), text=f"{clase.capitalize()}: {p:.1%}")

    if r.confianza < umbral:
        st.warning(f"Confianza baja ({r.confianza:.0%} < {umbral:.0%}). La decisión **no debe tomarse "
                   "automáticamente**: que una persona revise la fruta.")
    if r.n_frutas > 1:
        st.info(f"Se detectaron {r.n_frutas} regiones; se analizó la más grande. El sistema espera una "
                "sola fruta sobre un fondo uniforme.")
    with st.expander("Ver el recorte que recibe el modelo"):
        st.image(r.recorte, width=192, caption="128 x 128 px, fondo negro (igual que en el entrenamiento)")


def main() -> None:
    st.set_page_config(page_title="Calidad de frutas", page_icon="🍎", layout="wide")
    st.title("Clasificación de calidad y tamaño de frutas")
    st.caption("Proyecto final de Algoritmos y Programación III (Universidad Icesi, 2026-2). "
               "Una fruta, sobre un fondo simple y uniforme.")

    disponibles = modelos_disponibles()
    with st.sidebar:
        st.header("Configuración")
        if not disponibles:
            st.error("No hay modelos en `experiments/checkpoints/`.")
            st.stop()
        claves = list(disponibles)
        defecto = mejor_modelo_de_b()
        modelo = st.selectbox("Modelo de calidad", claves, format_func=disponibles.get,
                              index=claves.index(defecto) if defecto in claves else 0)
        if defecto not in claves:
            st.warning(f"Falta el archivo del mejor modelo ({MODELOS[defecto][1]}). Descárgalo del Release "
                       "`modelos-v1` y cópialo a `experiments/checkpoints/`.")
        fruta = st.selectbox("Fruta (opcional)", ["(reconocerla automáticamente)", "banano", "granada", "guayaba",
                                                  "lima", "manzana", "naranja"],
                             help="Si la conoces, el tamaño se calcula con los umbrales de esa fruta.")
        umbral = st.slider("Umbral de confianza para revisión humana", 0.50, 0.95, UMBRAL_CONFIANZA, 0.05)
        st.divider()
        with st.expander("Privacidad y uso responsable"):
            st.markdown(
                "- La foto se procesa **en memoria**, en este equipo; no se guarda ni se envía a ningún servidor.\n"
                "- Evita fotografiar personas: si aparecen manos o rostros, recórtalos antes.\n"
                "- Es una **ayuda a la decisión**, no un veredicto: con confianza baja, decide una persona.\n"
                "- Se entrenó con 6 frutas y fondos simples; con otras frutas o escenas complejas puede fallar.\n"
                "- El tamaño es **relativo a la foto** (depende de la distancia de la cámara), no son centímetros."
            )

    try:
        predictor = cargar_predictor(modelo)
    except Exception as e:      # archivo dañado, versión de torch incompatible, etc.
        st.error(f"No se pudo cargar el modelo «{disponibles[modelo]}»: {e}")
        st.stop()

    tab_archivo, tab_camara = st.tabs(["Cargar imagen", "Usar la cámara"])
    with tab_archivo:
        archivo = st.file_uploader("Foto de una fruta", type=["jpg", "jpeg", "png", "webp", "bmp", "heic"])
    with tab_camara:
        captura = st.camera_input("Apunta la cámara a una fruta sobre fondo uniforme y toma la foto")

    fuente = captura or archivo     # la captura más reciente tiene prioridad
    if fuente is None:
        st.info("Carga una foto o toma una con la cámara para ver la calidad y el tamaño.")
        return
    try:
        rgb = leer_foto(fuente.getvalue())
    except Exception as e:
        st.error(f"No se pudo leer la imagen: {e}")
        return

    with st.spinner("Analizando..."):
        resultado = predictor.predecir(rgb, None if fruta.startswith("(") else fruta)
    if resultado is None:
        st.error("No se encontró ninguna fruta. Usa un fondo liso y que la fruta ocupe buena parte de la foto.")
        imagen_ancha(rgb)
        return
    mostrar_resultado(rgb, resultado, umbral)
    st.caption(f"Modelo: {disponibles[modelo]}")


main()
