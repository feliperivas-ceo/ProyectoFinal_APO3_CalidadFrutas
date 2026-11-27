# Clasificación automática de calidad y tamaño de frutas

Proyecto final del curso **Algoritmos y Programación III**, Universidad Icesi, Cali, periodo 2026-2.

**Autores:** Catalina Bernal Barbosa, Wilder García Muñoz y Felipe Rivas
**Profesor:** Uram Sosa Aguirre

| Entregable | Enlace |
|------------|--------|
| Informe final (plantilla IEEE) | [docs/informe/Informe.pdf](docs/informe/Informe.pdf) |
| Video de presentación | [youtu.be/pjFCR3mvopo](https://youtu.be/pjFCR3mvopo) |
| Datos (recortes e imágenes originales) | [Release datos-v1](https://github.com/feliperivas-ceo/ProyectoFinal_APO3_CalidadFrutas/releases/tag/datos-v1) |
| Modelos entrenados | [Release modelos-v1](https://github.com/feliperivas-ceo/ProyectoFinal_APO3_CalidadFrutas/releases/tag/modelos-v1) |

## Objetivo

Desarrollar un sistema de visión por computadora que, a partir de la foto de **una fruta**, asigne una **clase de calidad** (buena, regular o mala) y estime su **tamaño relativo** (pequeño, mediano o grande) junto con el diámetro normalizado. El sistema cubre seis frutas (banano, granada, guayaba, lima, manzana y naranja). Se comparan modelos de machine learning clásico, un MLP, una CNN entrenada desde cero y una ResNet18 con transfer learning, siguiendo la metodología **CRISP-DM**. La solución se despliega en una interfaz gráfica que permite cargar una foto o tomarla con la cámara.

## Resultados principales

Todos los modelos usan la misma partición, hecha por ráfaga de fotos para evitar fuga de datos (train 8.771, val 2.091 y test 1.906 recortes). El mejor modelo se eligió por el F1 macro de validación y test se usó una sola vez.

| Modelo | F1 macro val | F1 macro test | Exactitud test |
|--------|:------------:|:-------------:|:--------------:|
| Trivial (clase mayoritaria) | 0,252 | 0,252 | 0,608 |
| Regresión logística (línea base) | 0,683 | 0,646 | 0,811 |
| SVM (RBF) | 0,681 | 0,735 | 0,885 |
| Random Forest | 0,653 | 0,711 | 0,873 |
| XGBoost | 0,667 | 0,783 | 0,904 |
| MLP sobre 75 características | 0,691 | 0,726 | 0,877 |
| CNN simple desde cero | 0,653 | 0,590 | 0,752 |
| **ResNet18 con transfer learning** | **0,770** | **0,787** | **0,930** |

- La ResNet18 es el mejor modelo y la prueba de McNemar muestra que su diferencia con cada uno de los demás es significativa (p < 0,01). Es el modelo que usa la interfaz.
- La clase *regular* es la más difícil: tiene pocos ejemplos (133 en train) y el acuerdo entre anotadores fue bajo.
- El tamaño se estima con el diámetro equivalente de la máscara y los terciles de cada fruta. Con la fruta real coincide en el 96,5 % de los recortes de test con la referencia.
- En las fotos propias del grupo (otra cámara, otro fondo y otra luz) el F1 macro baja a 0,30–0,39, lo que muestra el límite de generalización del sistema.

El análisis completo está en el informe y en `notebooks/05_evaluacion.ipynb`.

## Estructura del repositorio

```
├── app/                    # 6. Despliegue: interfaz en Streamlit
├── data/                   # Datos (las imágenes no se suben a Git, ver data/README.md)
│   ├── raw/                #    Imágenes originales y fotos nuevas de prueba
│   ├── interim/            #    Recortes segmentados (una fruta por imagen, fondo negro)
│   └── annotations/        #    manifest.csv, recortes.csv (etiquetas y partición), características, anotaciones
├── docs/                   # Informe, ética, impactos, definición de etiquetas y figuras
├── experiments/
│   ├── results/            # Métricas de cada modelo (JSON/CSV) y predicciones por recorte
│   ├── figures/            # Gráficas generadas por los notebooks
│   └── checkpoints/        # Modelos entrenados
├── notebooks/              # Un notebook por fase de CRISP-DM
├── src/
│   ├── data/               #    Inventario, segmentación, recortes, partición, carga y anotación
│   ├── features/           #    Extracción de las 75 características manuales
│   ├── models/             #    CNN, transfer learning y estimación del tamaño
│   ├── evaluation/         #    Métricas, comparación de modelos y pruebas estadísticas
│   ├── prediction/         #    Predicción completa sobre una foto (segmentación + calidad + tamaño)
│   └── utils/              #    Configuración común (semilla, rutas, etiquetas)
├── tests/
└── requirements.txt
```

### Notebooks

| Notebook | Fase CRISP-DM | Contenido |
|----------|---------------|-----------|
| `01_comprension_negocio.ipynb` | 1. Comprensión del negocio | Problema, usuario, métricas de éxito y costo de los errores |
| `02_eda.ipynb` | 2. Comprensión de los datos | Fuentes, desbalance, imágenes en gris, duplicados y ráfagas |
| `03_preparacion_datos.ipynb` | 3. Preparación de los datos | Segmentación, recortes, partición por ráfaga y características |
| `04a_ml_clasico.ipynb` | 4. Modelado | Trivial, regresión logística, SVM, Random Forest y XGBoost |
| `04b_cnn.ipynb` | 4. Modelado | CNN desde cero con aumentación de datos (calidad y fruta) |
| `04c_mlp.ipynb` | 4. Modelado | MLP sobre las características manuales |
| `04d_transfer_learning.ipynb` | 4. Modelado | ResNet18 con capas congeladas y *fine-tuning* de `layer4` |
| `04e_tamano.ipynb` | 4. Modelado | Estimación del tamaño con el diámetro normalizado |
| `05_evaluacion.ipynb` | 5. Evaluación | Comparación de todos los modelos, intervalos bootstrap, McNemar y fotos propias |

### Documentos

| Documento | Contenido |
|-----------|-----------|
| [docs/DEFINICION_ETIQUETAS.md](docs/DEFINICION_ETIQUETAS.md) | Frutas incluidas, criterios de calidad y tamaño, proceso de anotación y acuerdo entre anotadores |
| [docs/ETICA.md](docs/ETICA.md) | Dilemas éticos, códigos de referencia y medidas adoptadas |
| [docs/IMPACTOS.md](docs/IMPACTOS.md) | Matriz de impactos social, económico, ambiental y global, con mitigación |
| [docs/figuras/diagrama_crispdm.svg](docs/figuras/diagrama_crispdm.svg) | Flujo de CRISP-DM aplicado al proyecto |
| [data/README.md](data/README.md) | Fuentes de datos, columnas de los archivos y partición |

## Cómo ejecutar el proyecto

**1. Entorno.** Con Python 3.10 o superior, desde la raíz del repositorio:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (en Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

**2. Datos.** Descargar `recortes.zip` del [Release datos-v1](https://github.com/feliperivas-ceo/ProyectoFinal_APO3_CalidadFrutas/releases/tag/datos-v1), descomprimirlo en `data\interim\` (debe quedar `data\interim\recortes\`) y comprobar:

```bash
python -m src.data.recortes --verificar
```

Debe decir "Imágenes que faltan: 0". Las imágenes originales (~3,4 GB) solo se necesitan para volver a ejecutar los notebooks 02 y 03 (ver [data/README.md](data/README.md)).

**3. Modelos.** `cnn_simple.pt` y los modelos clásicos (`ml_*.joblib`) ya están en `experiments/checkpoints/`. Los pesos de la ResNet18 (`transfer_resnet18.pt`) se descargan del [Release modelos-v1](https://github.com/feliperivas-ceo/ProyectoFinal_APO3_CalidadFrutas/releases/tag/modelos-v1) y se copian en esa misma carpeta.

**4. Notebooks.** Se pueden abrir en orden (01 → 05). Todos conservan sus salidas, así que no es necesario volver a entrenar para revisar los resultados. Si se ejecutan de nuevo, los notebooks 04b y 04d cargan el modelo guardado en lugar de reentrenarlo cuando el checkpoint ya existe.

**5. Predicción sobre fotos nuevas.** El predictor segmenta la foto, clasifica cada fruta y estima su tamaño:

```bash
python -m src.prediction.predictor ruta\a\foto.jpg --modelo transfer
python -m src.prediction.predictor data\raw\fotos_nuevas --modelo transfer --csv resultados.csv
```

**6. Interfaz gráfica.**

```bash
streamlit run app/app.py
```

Permite cargar una foto o usar la cámara y muestra la calidad con su confianza, el tamaño, la fruta reconocida y el recorte que ve el modelo. Si la confianza es menor al 70 % recomienda revisión humana. La foto se procesa en memoria y no se guarda.

## Métodos y tecnologías

- Python, Jupyter, OpenCV, scikit-image, scikit-learn, XGBoost, PyTorch, torchvision y Streamlit.
- Segmentación por modelo de fondo en CIELAB, umbral de Otsu, watershed y GrabCut.
- 75 características manuales de color, histogramas, defectos, textura (LBP, GLCM) y forma.
- Regresión logística, SVM, Random Forest, XGBoost, MLP, CNN desde cero con aumentación y ResNet18 con transfer learning.
- Evaluación con F1 macro, intervalos de confianza por bootstrap y prueba de McNemar.

## Referencias de datos y código de terceros

- FruitNet: Indian Fruits Dataset with Quality. Kaggle: https://www.kaggle.com/datasets/ryandpark/fruit-quality-classification
- Fotos propias del grupo y de la clase (prueba externa).
- Pesos de ResNet18 preentrenados en ImageNet, de torchvision.
- Estructura basada en la plantilla del curso: https://github.com/miltonsarria/ETLInfrati

## Licencia

Ver [LICENSE](LICENSE).
