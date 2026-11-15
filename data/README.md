# Datos

Las imágenes **no se suben a GitHub** por su tamaño. Cada integrante las descarga y las ubica en `data/raw/` con esta estructura. Solo se versionan los archivos de `data/annotations/` (manifiesto, etiquetas y partición).

```
data/raw/
├── fruitnet/            # FruitNet: Bad Quality_Fruits, Good Quality_Fruits, Mixed Qualit_Fruits
├── archive2/            # Durazno, granada y fresa: fresh_* / rotten_*
└── propias/             # Fotos tomadas por el grupo (y las compartidas por la clase)
```

## Fuentes

| Carpeta | Fuente | Contenido | Uso |
|---------|--------|-----------|-----|
| `fruitnet/` | [Fruit Quality Classification (Kaggle)](https://www.kaggle.com/datasets/ryandpark/fruit-quality-classification) | 6 frutas (manzana, banano, guayaba, lima, naranja, granada) en calidad buena y mala, más la carpeta Mixed | Base principal |
| `archive2/` | _Completar enlace y autor_ | Durazno, granada y fresa, frescas y podridas (imágenes de stock, fondo blanco) | Complemento |
| `propias/` | Recolección propia del grupo y de la clase | Fotos de mercado y hogar | Evaluación y enriquecimiento |

## Advertencias
- En la descarga original, `Processed Images_Fruits` es **un duplicado exacto** de `FruitNetDataset`. Usar solo `FruitNetDataset`.
- `archive1` es **un subconjunto duplicado** de FruitNet. No usar.
- Muchas imágenes contienen **varias frutas**; se segmentan en recortes individuales (`data/interim/`).
- Las fotos de FruitNet vienen en ráfagas (nombres con marcas de tiempo seguidas). La partición se hace **por grupos de ráfaga** para evitar fuga de datos entre train y test.
- Los archivos `.HEIC` se convierten a JPG antes de procesarlos.

## Si las imágenes están en otra carpeta
No hace falta copiarlas a `data/raw/`. Basta con indicar la ruta con la variable de entorno `APO3_DATA` (debe contener las carpetas `FruitNetIndian_Fruits`, `archive2` y `Photos of Fruits and Vegetables _ APO III`):

```bash
set APO3_DATA=D:\U\APO3
```

## Generar el manifiesto
Desde la raíz del repositorio:

```bash
python -m src.data.inventario --raiz "D:/U/APO3"
```

El script recorre las fuentes válidas, calcula metadatos y hashes de cada imagen, agrupa las ráfagas y escribe `data/annotations/manifest.csv`.

## Anotaciones (`data/annotations/`)
- `manifest.csv`: una fila por imagen, con estas columnas:

| Columna | Significado |
|---------|-------------|
| `ruta` | Ruta relativa a la carpeta raíz de datos |
| `fuente` | `fruitnet`, `archive2` o `propias` |
| `fruta` | Fruta en español |
| `calidad` | `buena`, `mala`, `mixta` (varias frutas sin etiqueta individual) o `sin_etiquetar` |
| `formato`, `archivo`, `ancho`, `alto` | Datos del archivo |
| `es_gris` | La imagen está en escala de grises |
| `md5`, `duplicado_exacto` | Hash del archivo y si es copia exacta de otra imagen |
| `phash` | Hash perceptual, para detectar imágenes visualmente casi iguales |
| `grupo` | Ráfaga de fotos (por hora de captura y similitud visual); la partición se hace por grupo |
| `tamano`, `diametro_norm`, `split` | Se llenan en la segmentación y la partición |

- `recortes.csv`: una fila por fruta segmentada (ver abajo).
- Calidad final del proyecto: `buena`, `regular`, `mala` (criterios en `docs/DEFINICION_ETIQUETAS.md`). Frutas del modelo: banano, granada, guayaba, lima, manzana y naranja; `archive2` queda fuera.

## Segmentación y recortes
Cada imagen se segmenta y cada fruta se guarda con el fondo en negro en `data/interim/recortes/<fuente>/` (no se sube a Git). Para regenerarlos:

```bash
python -m src.data.recortes --raiz "D:/U/APO3"
```

Columnas principales de `recortes.csv`:

| Columna | Significado |
|---------|-------------|
| `id_recorte`, `ruta_recorte` | Identificador y ruta del recorte (relativa a `data/interim/`) |
| `id_imagen`, `ruta`, `grupo` | Imagen de origen y su grupo de ráfaga |
| `fuente`, `fruta`, `calidad` | Heredadas de la imagen; Mixed y fotos propias quedan `sin_etiquetar` |
| `n_frutas_imagen` | Frutas detectadas en la misma imagen |
| `area_frac`, `diametro_norm`, `circularidad`, `solidez`, `toca_borde` | Descriptores de la máscara |
| `estado`, `motivos` | `ok` o `revisar`, y por qué (`gris`, `muy_grande`, `primer_plano`, `forma_irregular`, `posibles_varias`) |
| `tamano` | `pequeno`, `mediano` o `grande` por terciles de `diametro_norm` dentro de cada fruta (solo recortes ok) |

Los modelos deben entrenarse **solo con recortes `ok`**.

## Partición train / val / test
La columna `split` de `recortes.csv` tiene el subconjunto de cada recorte ok: `train` (70 %), `val` (15 %), `test` (15 %) o `externo` (fotos propias, prueba de generalización). Se reparte **por grupo de ráfaga** y estratificada por fruta y calidad (ver `src/data/particion.py`). Para regenerarla:

```bash
python -m src.data.particion
```

**No cambien la partición por su cuenta.** Para cargar los datos usen siempre `src/data/cargar.py`:

```python
from src.data.cargar import cargar_recortes, leer_imagen, RecortesDataset
train = cargar_recortes("train")
```

El subconjunto `test` se usa **solo para la evaluación final**. Para ajustar hiperparámetros se usa `val` o validación cruzada sobre `train`, siempre agrupando por la columna `grupo`.
- Tamaño: `pequeno`, `mediano`, `grande`, a partir del diámetro normalizado de la máscara.
