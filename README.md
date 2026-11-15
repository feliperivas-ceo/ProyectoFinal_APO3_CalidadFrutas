# Clasificación automática de calidad y tamaño de frutas

Proyecto final del curso **Algoritmos y Programación III**, Universidad Icesi, Cali, periodo 2026-2.

#### Estado del proyecto: Activo

## Objetivo
Desarrollar un sistema de visión por computadora que, a partir de una imagen de **una fruta individual**, asigne una **clase de calidad** (Buena, Regular, Mala) y estime su **tamaño relativo** (pequeño, mediano, grande). Se comparan modelos de machine learning clásico, una red MLP y una red convolucional (CNN), siguiendo la metodología **CRISP-DM**. La solución se despliega en una interfaz gráfica que permite cargar una imagen o capturarla con la cámara.

## Integrantes

| Rol | Nombre | Responsabilidades |
|-----|--------|-------------------|
| Integrante A | Fabio Felipe Murillo R. ([@feliperivas-ceo](https://github.com/feliperivas-ceo)) | Repositorio, datos (EDA, segmentación, partición, características), ML clásico |
| Integrante B | Catalina Bernal Barbosa | CNN, evaluación comparativa de modelos |
| Integrante C | Wilder Garcia Muñoz | MLP, interfaz gráfica, ética e impactos, video |

**Profesor:** Uram Sosa Aguirre

## Estructura del repositorio (por fases de CRISP-DM)

```
├── app/                    # 6. Despliegue: interfaz gráfica (Streamlit/Tkinter)
├── data/                   # Datos (NO se suben a Git, ver data/README.md)
│   ├── raw/                #    Imágenes originales
│   ├── interim/            #    Recortes segmentados y máscaras
│   ├── processed/          #    Imágenes listas para entrenar
│   └── annotations/        #    manifest.csv, etiquetas, partición (sí se suben)
├── docs/                   # Informe IEEE, diagrama CRISP-DM, ética, impactos
├── experiments/
│   ├── results/            # Métricas de cada modelo (CSV/JSON)
│   ├── figures/            # Gráficas generadas
│   └── checkpoints/        # Modelos entrenados (no se suben si pesan mucho)
├── notebooks/              # Un notebook por fase; cada uno tiene un solo dueño
├── src/                    # Código reutilizable
│   ├── data/               #    Inventario, limpieza, segmentación, partición
│   ├── features/           #    Extracción de características manuales
│   ├── models/             #    Definición y entrenamiento de modelos
│   ├── evaluation/         #    Métricas y comparación
│   └── utils/              #    Configuración común (semilla, rutas, etiquetas)
├── tests/
├── requirements.txt
└── README.md
```

### Notebooks

| Notebook | Fase CRISP-DM | Responsable |
|----------|---------------|-------------|
| `01_comprension_negocio.ipynb` | 1. Comprensión del negocio | A / C |
| `02_eda.ipynb` | 2. Comprensión de los datos | A |
| `03_preparacion_datos.ipynb` | 3. Preparación (segmentación, partición, características) | A |
| `04a_ml_clasico.ipynb` | 4. Modelado: regresión logística, SVM, Random Forest/XGBoost | A |
| `04b_cnn.ipynb` | 4. Modelado: CNN | B |
| `04c_mlp.ipynb` | 4. Modelado: MLP | C |
| `05_evaluacion.ipynb` | 5. Evaluación comparativa | B |
| `app/app.py` | 6. Despliegue | C |

## Datos
Ver [data/README.md](data/README.md) para las fuentes, cómo descargarlas y dónde ubicarlas.

## Cómo empezar

> **Guía completa paso a paso:** [docs/GUIA_EJECUCION.md](docs/GUIA_EJECUCION.md). Explica cómo instalar, dónde poner las imágenes, cómo generar los recortes y cómo cargar los datos en los modelos.
>
> **Clases, frutas y criterios de anotación:** [docs/DEFINICION_ETIQUETAS.md](docs/DEFINICION_ETIQUETAS.md).

1. Clonar el repositorio:
   ```bash
   git clone <url-del-repositorio>
   cd ProyectoFinal_APO3_CalidadFrutas
   ```
2. Crear un entorno virtual e instalar dependencias:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   pip install -r requirements.txt
   ```
3. Descargar las imágenes originales e indicar su carpeta con la variable `APO3_DATA` (ver [data/README.md](data/README.md)).
4. Generar las imágenes recortadas:
   ```bash
   python -m src.data.recortes --raiz "D:/U/APO3" --solo-imagenes
   ```
5. Ejecutar los notebooks en orden numérico.

## Reglas de trabajo en equipo
- **Nunca** trabajar directamente en `main`. Cada integrante usa su propia rama: `a/<tarea>`, `b/<tarea>`, `c/<tarea>`.
- El trabajo se une a `main` **solo mediante Pull Request**, revisado por otro integrante.
- **Cada notebook tiene un solo dueño** (ver tabla) para evitar conflictos de Git.
- Commits pequeños y con mensajes claros (por ejemplo: `Agrega segmentación por umbral HSV`).
- La semilla y la partición train/val/test se toman **siempre** de `src/utils/config.py` y `data/annotations/`, para que todos los modelos se evalúen sobre los mismos datos.
- No subir imágenes ni modelos pesados: ya están excluidos en `.gitignore`.
- Todo dato o código de terceros se cita en este README y en el informe.

## Métodos y tecnologías
- Python, Jupyter, OpenCV, scikit-image, scikit-learn, XGBoost, PyTorch, Streamlit
- Segmentación por umbralización y contornos, extracción de características de color, textura y forma
- Regresión logística, SVM, Random Forest/XGBoost, MLP, CNN

## Referencias de datos y código de terceros
- Fruit Quality Classification (FruitNet: Indian Fruits Dataset with Quality). Kaggle: https://www.kaggle.com/datasets/ryandpark/fruit-quality-classification
- _Agregar aquí las demás fuentes de datos y código utilizadas._

## Licencia
Ver [LICENSE](LICENSE). Estructura basada en la plantilla del curso: https://github.com/miltonsarria/ETLInfrati
