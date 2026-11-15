# Guía de ejecución para el equipo

Esta guía explica cómo dejar el proyecto funcionando en tu computador y cómo generar las imágenes recortadas que usan los modelos. Está pensada para Catalina (CNN) y Wilder (MLP e interfaz), pero sirve para cualquiera que clone el repositorio.

Los comandos son para **Windows**. Se ejecutan desde la **carpeta raíz del repositorio**, la que contiene `README.md` y `src/`.

---

## 1. Requisitos
- **Python 3.11** (también sirve 3.10 o 3.12).
- Unos **5 GB libres** en disco: imágenes originales más recortes.

## 2. Clonar el repositorio y crear tu rama

```bash
git clone https://github.com/feliperivas-ceo/ProyectoFinal_APO3_CalidadFrutas.git
```
```bash
cd ProyectoFinal_APO3_CalidadFrutas
```

Trabaja siempre en tu propia rama, nunca en `main`:

```bash
git switch -c b/cnn
```

(Wilder: `c/mlp`, `c/interfaz`, etc.)

## 3. Crear el entorno e instalar dependencias

```bash
python -m venv .venv
```
```bash
.venv\Scripts\activate
```
```bash
pip install -r requirements.txt
```

Si `activate` da error de permisos en PowerShell, ejecuta una vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` o usa la terminal `cmd`.

## 4. Descargar los datos

Las imágenes **no están dentro del repositorio** porque pesan varios GB. Están adjuntas como archivos zip en el Release **`datos-v1`** del repositorio:

**https://github.com/feliperivas-ceo/ProyectoFinal_APO3_CalidadFrutas/releases/tag/datos-v1**

| Archivo | Tamaño | ¿Lo necesito? | Dónde se descomprime |
|---------|:------:|:-------------:|----------------------|
| `recortes.zip` | ~705 MB | ✅ **Sí**: para entrenar la CNN y para anotar | **Dentro del proyecto**, en `data\interim\` (paso 6) |
| `imagenes_originales_parte1.zip` | ~545 MB | Opcional | **Fuera del proyecto**, en cualquier carpeta |
| `imagenes_originales_parte2.zip` | ~1,4 GB | Opcional | En la **misma** carpeta que la parte 1 |
| `imagenes_originales_parte3.zip` | ~1,4 GB | Opcional | En la **misma** carpeta que la parte 1 |

**Las imágenes originales solo hacen falta** si quieres volver a correr la segmentación o los notebooks 02 y 03. Para entrenar modelos, para el MLP (que usa `caracteristicas.csv.gz`) y para anotar, **basta con `recortes.zip`**.

Puedes descargarlos desde la página del Release, o con GitHub CLI desde la raíz del repositorio:

```bash
gh release download datos-v1 -p "recortes.zip"
```
```bash
gh release download datos-v1 -p "imagenes_originales_*" -D D:\Datos
```

### Si descargas las imágenes originales
Descomprime **las tres partes en la misma carpeta**, por ejemplo `D:\Datos`. Cada zip trae una carpeta `APO3` y, al descomprimir las tres, se juntan en una sola `D:\Datos\APO3` completa (la parte 2 y la 3 son la granada buena, dividida porque GitHub solo acepta archivos de hasta 2 GB):

```bash
Expand-Archive D:\Datos\imagenes_originales_parte1.zip -DestinationPath D:\Datos
```
```bash
Expand-Archive D:\Datos\imagenes_originales_parte2.zip -DestinationPath D:\Datos
```
```bash
Expand-Archive D:\Datos\imagenes_originales_parte3.zip -DestinationPath D:\Datos
```

Debe quedar así, **con estos nombres exactos**:

```
D:\Datos\APO3\
├── FruitNetIndian_Fruits\FruitNetDataset\   (Bad Quality_Fruits, Good Quality_Fruits, Mixed Qualit_Fruits)
├── archive2\                                (fresh_*_done, rotten_*_done)
└── Photos of Fruits and Vegetables _ APO III\
```

> No cambies los nombres de carpetas ni de archivos. El manifiesto (`data/annotations/manifest.csv`) guarda las rutas relativas a esta carpeta.

## 5. Indicar dónde están las imágenes originales (solo si las descargaste)

Define la variable de entorno `APO3_DATA` con la ruta de la carpeta `APO3`. Hay que hacerlo **en cada terminal nueva**, o dejarla permanente.

PowerShell:
```bash
$env:APO3_DATA = "D:\Datos\APO3"
```

cmd:
```bash
set APO3_DATA=D:\Datos\APO3
```

Permanente (luego cierra y abre la terminal):
```bash
setx APO3_DATA "D:\Datos\APO3"
```

Si no descargaste las imágenes originales, salta este paso.

## 6. Poner las imágenes recortadas en el proyecto

Los modelos no usan las fotos originales, sino **un recorte por fruta con el fondo en negro**. Las etiquetas y la partición ya están en el repositorio (`data/annotations/recortes.csv`); solo faltan las imágenes.

**Opción A (recomendada): descomprimir `recortes.zip`** dentro de `data\interim\`. El zip ya trae la carpeta `recortes`, así que queda en `data\interim\recortes\`. Desde la raíz del repositorio:

```bash
Expand-Archive recortes.zip -DestinationPath data\interim
```

(También sirve clic derecho → *Extraer todo...* eligiendo la carpeta `data\interim`.) Debe quedar así:

```
ProyectoFinal_APO3_CalidadFrutas\
└── data\
    └── interim\
        └── recortes\
            ├── archive2\
            ├── fruitnet\
            └── propias\
```

Luego comprueba que no falte nada:

```bash
python -m src.data.recortes --verificar
```

Debe decir **"Imágenes que faltan: 0"**. Después puedes borrar `recortes.zip`. Aunque la carpeta queda dentro del proyecto, **no se sube a GitHub**: el `.gitignore` la excluye.

**Opción B: generarlas tú** a partir de las imágenes originales (pasos 4 y 5). Tarda unos 30 a 45 minutos y usa todos los núcleos del procesador:

```bash
python -m src.data.recortes --raiz "D:/Datos/APO3" --solo-imagenes
```

Al final debe decir **"Imágenes que faltan: 0"**.

> **Importante:** usa siempre `--solo-imagenes`. Sin esa opción el script **sobrescribe `recortes.csv`** y se borra la partición train/val/test. Si eso pasa, no hagas commit: recupera el archivo con `git checkout -- data/annotations/recortes.csv`.

Si tu computador tiene pocos núcleos, puedes bajar los procesos, por ejemplo con `--procesos 4`.

## 7. Comprobar que todo funciona

```bash
python -c "from src.data.cargar import cargar_recortes, RecortesDataset; print(len(cargar_recortes('train')), 'recortes de train'); x,c,t = RecortesDataset('val')[0]; print(x.shape)"
```

Debe imprimir `8309 recortes de train` y `torch.Size([3, 128, 128])`.

## 8. Cómo cargar los datos en tus notebooks

Usa **siempre** las funciones de `src/data/cargar.py`. Así los tres modelos se entrenan y evalúan con los mismos datos:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))   # si el notebook está en notebooks/

from src.utils.config import fijar_semilla
from src.data.cargar import cargar_recortes, leer_imagen, RecortesDataset, CALIDAD_A_ID, pesos_por_clase

fijar_semilla()
train = cargar_recortes("train")   # 8.309 recortes
val   = cargar_recortes("val")     # 1.905
test  = cargar_recortes("test")    # 1.793: SOLO para la evaluación final

img = leer_imagen(train.loc[0, "ruta_abs"])    # 128x128 RGB, fondo negro
y   = train["calidad"].map(CALIDAD_A_ID)       # buena = 0, regular = 1, mala = 2
w   = pesos_por_clase(train["calidad"])        # pesos para compensar el desbalance

ds = RecortesDataset("train", transform=None)  # PyTorch: (imagen, calidad, tamaño)
```

**Para la CNN (Catalina): aumentación de datos y normalización ya definidas** en `src/data/aumentacion.py`:

```python
from torch.utils.data import DataLoader
from src.data.aumentacion import transformaciones

ds_train = RecortesDataset("train", transform=transformaciones(entrenamiento=True))   # con aumentación
ds_val   = RecortesDataset("val",   transform=transformaciones(entrenamiento=False))  # solo normalización
ds_test  = RecortesDataset("test",  transform=transformaciones(entrenamiento=False))
dl_train = DataLoader(ds_train, batch_size=64, shuffle=True)
```

Incluye rotación, volteos, recorte leve y cambios de brillo, contraste y saturación. **No** cambia el matiz ni borra zonas, porque eso alteraría la calidad visible. La justificación está en el notebook 03. La interfaz de Wilder debe usar `transformaciones(entrenamiento=False)` para preparar la imagen antes de pasarla a la CNN.

Wilder: las 75 características manuales para el MLP ya están calculadas en `data/annotations/caracteristicas.csv.gz` (columnas `split` y `calidad` incluidas). No hace falta generar los recortes para entrenar el MLP.

**Reglas para que la comparación entre modelos sea justa:**
- No cambies la partición ni crees otra.
- Ajusta hiperparámetros con `val`, o con validación cruzada sobre `train` **agrupando por la columna `grupo`** (`GroupKFold`).
- Usa `test` una sola vez, al final, para el reporte.
- Guarda tus métricas en `experiments/results/` (Catalina las reúne para la comparación).

## 9. Anotar la clase Regular (Catalina y Wilder)

El dataset original solo trae frutas **buenas** y **malas**, y el enunciado pide 3 o más clases. La clase del medio, **Regular**, se construye a mano: cada integrante mira fotos de frutas sin etiqueta y presiona una tecla con su veredicto.

| Integrante | Comando | Recortes | Estado |
|------------|---------|:--------:|--------|
| Fabio (A) | `--anotador A` | 443 | ✅ Terminado |
| Catalina (B) | `--anotador B` | 443 | ⏳ Pendiente |
| Wilder (C) | `--anotador C` | 442 | ⏳ Pendiente |

Toma alrededor de **1 hora** (5 a 8 segundos por foto) y no tiene que hacerse de una sentada. **Se necesitan los recortes generados** (paso 6).

### Cómo se hace
Desde la raíz del repositorio, con el entorno activado:

```bash
python -m src.data.anotar --anotador B
```

(Wilder usa `--anotador C`.) Se abre una ventana con una fruta. Haz clic una vez sobre la ventana y responde con el teclado:

| Tecla | Clase | Cuándo |
|:-----:|-------|--------|
| `1` | 🟢 **Buena** | Sana, color parejo, sin manchas o con marcas mínimas. *"La compraría a precio normal."* |
| `2` | 🟡 **Regular** | Algunas manchas o pecas, un poco pasada de madura, un raspón, pero **no podrida**. *"La compraría en descuento o para comérmela hoy."* |
| `3` | 🔴 **Mala** | Podrida, con moho, hundida, piel rota o manchas negras grandes. *"La botaría."* |
| `0` | ⚫ **Descartar** | No se ve **una sola fruta** que se pueda juzgar (ver abajo) |
| `b` | ↩️ | Volver a la foto anterior para corregir |
| `q` | 💾 | Guardar y salir. Cada respuesta se guarda al instante; con el mismo comando sigues donde quedaste |

Para ver el avance de los tres:

```bash
python -m src.data.anotar --progreso
```

### Reglas
1. **Moho o podredumbre, aunque sea poca ⇒ Mala (3).**
2. **El color de madurez no es defecto.** Una lima amarilla o una naranja verde no son malas por eso.
3. **Si dudas entre dos clases, elige la peor.**
4. **No pienses demasiado:** la primera impresión suele ser la correcta.

### ¿Cuándo descartar (0)?
La pregunta es: **¿hay UNA fruta que pueda juzgar?** Si la respuesta es sí, anótala con 1, 2 o 3; si no, usa 0.

| Caso | Qué hacer |
|------|-----------|
| Fruta completa con **un pedazo de mano o dedos** al lado | ✅ Anota la fruta. La mano no importa |
| La mano **tapa buena parte** de la fruta, o solo se ve la mano | ⚫ 0 |
| **Una fruta principal** y un pedacito de otra en el borde | ✅ Anota la fruta principal |
| **Dos o más frutas completas**, aunque tengan la misma calidad | ⚫ 0 |
| Varias frutas con **calidades distintas** (por ejemplo, 2 buenas y 1 mala) | ⚫ 0: una imagen solo puede tener una etiqueta |
| Una hoja, un trozo de fondo, o tan pixelada que no se distingue | ⚫ 0 |

Es normal descartar bastantes (Fabio descartó cerca del 40 %): muchas fotos de la carpeta Mixed tienen frutas pegadas que la segmentación no logró separar. Es mejor tener menos ejemplos bien etiquetados que muchos dudosos. Muchas fotos se ven pixeladas porque las originales son pequeñas; juzga con lo que se alcance a ver.

### ⚠️ Fotos de calibración
**Las primeras 40 fotos son iguales para los tres** (dicen *CALIBRACION* arriba). Con ellas se mide cuánto coinciden los tres anotadores (kappa de Cohen), y ese dato va al informe. **No comenten esas fotos entre ustedes** hasta que todos terminen: cada uno debe responder con su propio criterio.

### Al terminar
Tus respuestas quedan en `data/annotations/anotaciones/anotador_B.csv` (o `anotador_C.csv`). Súbelo en tu rama:

```bash
git switch -c b/anotaciones
```
```bash
git add data/annotations/anotaciones/anotador_B.csv
```
```bash
git commit -m "Agrega anotaciones de calidad del anotador B"
```
```bash
git push -u origin b/anotaciones
```

Avísale a Fabio. **No ejecuten `--fusionar`:** Fabio junta las respuestas de los tres, calcula el acuerdo y reentrena los modelos con 3 clases cuando estén todos los archivos.

Los criterios completos están en [DEFINICION_ETIQUETAS.md](DEFINICION_ETIQUETAS.md).

## 10. Ejecutar los notebooks de Fabio (opcional)

Para ver o volver a correr el EDA y la preparación de datos:

```bash
jupyter notebook notebooks/
```

Los notebooks `02_eda.ipynb`, `03_preparacion_datos.ipynb` y `04a_ml_clasico.ipynb` ya están ejecutados, así que en GitHub se ven las gráficas sin correrlos. Para volver a ejecutarlos necesitas los pasos 4 a 6.

## 11. Flujo de trabajo con Git

```bash
git add <archivos>
```
```bash
git commit -m "Describe el cambio"
```
```bash
git push -u origin b/cnn
```

Luego, en GitHub, abre un **Pull Request** hacia `main` y pide que otro integrante lo revise.

**No subas imágenes, recortes ni modelos pesados.** El `.gitignore` ya los excluye; si `git status` muestra miles de archivos `.png`, algo está mal.

## Problemas comunes

| Problema | Solución |
|----------|----------|
| `ModuleNotFoundError: No module named 'src'` | Ejecuta los comandos desde la raíz del repositorio. En notebooks, agrega `sys.path.insert(0, str(Path.cwd().parent))`. |
| `No se pudo leer ...png. ¿Generaste los recortes?` | Falta el paso 6. |
| `[aviso] No existe la fuente ...` | `APO3_DATA` o `--raiz` apuntan a una carpeta equivocada, o los nombres de las carpetas no coinciden (paso 4). |
| Error leyendo archivos `.HEIC` | Falta `pillow-heif`: `pip install -r requirements.txt`. |
| El recorte de una fruta se ve mal | Es una limitación conocida de la segmentación clásica. Solo se usan los recortes con `estado = ok`; ver el notebook 03. |

## Qué hace cada script (referencia)

| Comando | Qué hace | ¿Quién lo corre? |
|---------|----------|------------------|
| `python -m src.data.inventario --raiz ...` | Recorre las imágenes y genera `manifest.csv` | Solo Fabio (ya está hecho) |
| `python -m src.data.recortes --raiz ...` | Segmenta y regenera `recortes.csv` | Solo Fabio |
| `python -m src.data.recortes --raiz ... --solo-imagenes` | Genera solo las imágenes recortadas | Todos |
| `python -m src.data.recortes --verificar` | Comprueba que estén todas las imágenes | Todos |
| `python -m src.data.particion` | Rehace la partición train/val/test | Solo Fabio |
| `python -m src.data.anotar --anotador X` | Abre la herramienta de anotación de calidad | Cada uno con su letra (A, B o C) |
| `python -m src.data.anotar --progreso` | Muestra cuánto lleva cada anotador | Todos |
| `python -m src.data.anotar --fusionar` | Junta las anotaciones en `recortes.csv` | Solo Fabio, al final |
