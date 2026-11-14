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

## Anotaciones (`data/annotations/`)
- `manifest.csv`: una fila por imagen o recorte, con columnas `ruta, fuente, fruta, calidad, tamano, diametro_norm, ancho, alto, es_gris, grupo, split`.
- Calidad: `buena`, `regular`, `mala`.
- Tamaño: `pequeno`, `mediano`, `grande`, a partir del diámetro normalizado de la máscara.
