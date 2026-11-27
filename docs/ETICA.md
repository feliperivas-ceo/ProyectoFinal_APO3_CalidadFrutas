# Ética del proyecto: dilemas, código de ética y medidas

Este documento identifica las situaciones del proyecto donde surge un dilema o una responsabilidad ética, las relaciona con el código de ética profesional y registra la medida que se adoptó. La columna **Estado** indica si la medida ya está implementada en el repositorio y se puede verificar, o si es un compromiso del equipo.

## Códigos de ética de referencia

| Sigla | Código | Principios que se usan |
|-------|--------|------------------------|
| **ACM** | ACM Code of Ethics and Professional Conduct (2018) [R17] | 1.1 Contribuir al bienestar humano · 1.2 Evitar el daño · 1.3 Ser honesto · 1.4 Ser justo y no discriminar · 1.5 Respetar el trabajo ajeno (autoría, licencias) · 1.6 Respetar la privacidad · 2.1 Calidad · 2.5 Evaluar a fondo los sistemas y sus riesgos · 2.9 Seguridad · 3.1 El bien público |
| **IEEE** | IEEE Code of Ethics (Policy 7.8) [R18] | 1 Seguridad, salud y bienestar del público · 3 Afirmaciones honestas y realistas · 5 Comprender la tecnología y sus consecuencias · 7 Aceptar la crítica y reconocer el aporte ajeno · 8 Trato justo, sin discriminación |
| **COPNIA** | Ley 842 de 2003, código de ética de la ingeniería en Colombia [R19] | Responsabilidad social, veracidad, respeto a la propiedad intelectual |
| **Habeas data** | Ley 1581 de 2012, protección de datos personales [R20] | Finalidad, consentimiento y seguridad de los datos |

## Tabla de dilemas éticos

| # | Situación o decisión del proyecto | Dilema | Principio del código | Medida adoptada | Estado |
|---|-----------------------------------|--------|----------------------|-----------------|:------:|
| E1 | **Privacidad.** Las fotos propias se tomaron en plazas de mercado, supermercados y hogares (enunciado 2.2) y la app usa la cámara. | Una foto de una fruta puede mostrar sin querer manos, rostros, vendedores o metadatos (GPS, fecha en EXIF). | ACM 1.6 · Ley 1581 (finalidad y seguridad) · IEEE 1 | Los modelos se entrenan con **recortes** (solo la fruta sobre fondo negro, PNG sin metadatos), no con la foto completa. Las imágenes originales no están en Git: solo en un Release privado. La app procesa la foto **en memoria**, en el equipo del usuario, y no la guarda ni la envía (`app/app.py`). La barra lateral pide no fotografiar personas. | Implementada |
| E2 | **Consentimiento.** Se fotografiaron frutas en puestos de vendedores y se comparten entre grupos de la clase. | ¿Quién autoriza el uso de una imagen tomada en un negocio ajeno? ¿Para qué fin se puede usar? | ACM 1.6, 1.7 · Ley 1581 (consentimiento informado) | Compromiso: fotografiar solo frutas, pedir permiso verbal al vendedor, **no incluir personas**, usar las imágenes solo con fin académico y no publicarlas fuera del repositorio privado. Antes de entregar, revisar las fotos propias y retirar las que muestren personas. | Compromiso |
| E3 | **Licencias de los datos.** `archive2` tiene fotos de Alamy, Getty, Shutterstock y Vecteezy con marca de agua. | Usarlas mejoraría la granada, pero la licencia no está verificada. | ACM 1.5 · COPNIA (propiedad intelectual) · IEEE 7 | **Se excluyó `archive2` del modelo**, incluso para la granada (`docs/DEFINICION_ETIQUETAS.md`). FruitNet se cita con su fuente (README y `data/README.md`). El código y los pesos de terceros (ResNet18 de torchvision, scikit-learn, PyTorch) se citan en el informe. | Implementada |
| E4 | **Sesgo de los datos.** FruitNet reúne 6 frutas fotografiadas en un solo contexto; en train hay 60 % de buenas, 38 % de malas y solo 1,5 % de regulares. | Un modelo puede rendir bien en promedio y mal con una fruta, un fondo o una variedad que casi no vio. | ACM 1.4 · IEEE 8 · ACM 2.5 | La partición train/val/test se hace **por ráfaga de fotos** para que no haya fuga. Se usa **F1 macro** y pesos por clase $w_c=N/(Kn_c)$ en lugar de la exactitud. Se reporta el desempeño **por fruta** (la CNN falla más en guayaba, F1 0,43, y el MLP en naranja, 0,61) con intervalos de confianza. La aumentación no cambia el matiz, para no alterar la etiqueta. | Implementada |
| E5 | **Sesgo cultural de la definición de calidad.** Se define *buena*, *regular* y *mala* por la fracción de defecto $\rho$ (≤ 5 %, ≤ 25 %, > 25 %). | Un banano con pecas es *mala* para un mercado y *madura y dulce* para otro. | ACM 1.4 · ACM 3.1 | La definición es explícita, documentada y reproducible (`docs/DEFINICION_ETIQUETAS.md`), con la regla «el color de madurez no es defecto». Se advierte que los umbrales son decisiones comerciales que cada usuario debe ajustar a su contexto. | Implementada |
| E6 | **Uso responsable de las predicciones.** El sistema decide qué fruta se vende y cuál se descarta. | Un falso *buena* puede llegar al consumidor; un falso *mala* se desperdicia y cuesta dinero al productor. | IEEE 1 · IEEE 3 · ACM 1.2, 2.5 | La app muestra la **confianza** y, con confianza menor al umbral (70 %), exige **revisión humana**. Las etiquetas aplican la regla «ante la duda, la clase peor». Se aclara que el sistema juzga solo la **apariencia**: no detecta inocuidad microbiológica ni contaminantes. | Implementada |
| E7 | **Honestidad al reportar resultados.** | Es tentador elegir el modelo con el mejor F1 en test, o mostrar solo las frutas donde funciona. | ACM 1.3 · IEEE 3 · IEEE 7 | El mejor modelo se elige por **validación** y el test se usa **una sola vez**. Se reportan intervalos bootstrap, la prueba de McNemar, el sobreajuste y los errores. Se incluye el modelo trivial como piso. La semilla es única (`SEED = 42`). | Implementada |
| E8 | **Impacto laboral.** Automatizar la clasificación afecta a quienes la hacen a mano. | Beneficio económico frente a pérdida de empleos. | ACM 1.1 · ACM 3.1 · COPNIA (responsabilidad social) | El sistema se presenta como **herramienta de apoyo**, no de reemplazo; la decisión final con confianza baja es humana. Ver matriz de impactos (`docs/IMPACTOS.md`). | Compromiso |
| E9 | **Seguridad de los modelos compartidos.** Los pesos `.pt` se cargan con `torch.load(..., weights_only=False)`, que ejecuta código si el archivo es malicioso. | Descargar un `.pt` de una fuente no confiable compromete el computador del usuario. | ACM 2.9 · IEEE 1 | Los pesos se descargan **solo del Release del propio equipo**. Los cargadores usan `weights_only=True` (`cargar_pesos` en `src/utils/config.py`). `python -m src.utils.checksums` genera el SHA-256 de cada modelo; falta publicar `SHA256SUMS.txt` en el Release. | Implementada |
| E10 | **Atribución y trabajo en equipo.** Tres integrantes con código, datos y modelos de terceros. | Presentar como propio lo que no lo es se considera fraude (enunciado, sección 6). | ACM 1.5 · IEEE 7 · COPNIA | El historial de Git muestra quién hizo qué. Los datos y librerías de terceros están citados en README e informe. | Implementada |

## Cómo se aplican en el sistema

1. **Minimización de datos.** El modelo solo necesita la fruta; todo lo demás (fondo, personas, metadatos) se descarta en la segmentación.
2. **Humano en el circuito.** La salida es una recomendación con probabilidad, no una orden. Por debajo del umbral, la app pide revisión.
3. **Transparencia.** Definición de etiquetas, partición, hiperparámetros, métricas y errores están en el repositorio y se pueden reproducir.
4. **Equidad.** Se mide por fruta y se declara qué frutas y contextos **no** cubre el sistema.

## Limitaciones que se declaran al usuario

- Solo 6 frutas, una por foto, sobre fondo simple.
- La clase *regular* tiene pocos ejemplos (133 en train) y un acuerdo bajo entre anotadores, por eso es la que peor se clasifica.
- El tamaño es relativo a la foto, no son centímetros.
- En las fotos propias el F1 macro baja a 0,30–0,39, así que el desempeño en un mercado real es mucho menor que en test.
