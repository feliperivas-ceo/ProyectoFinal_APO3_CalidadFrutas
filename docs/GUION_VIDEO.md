# Guion del video (máximo 10 minutos)

El enunciado pide presentar **el proyecto, el contexto del problema, las técnicas, los resultados y los principales logros**. Este guion deja **9 min 30 s** de contenido y 30 s de margen. Cada sección indica qué se ve en pantalla y qué se dice. Los tiempos son de referencia; el texto está pensado para leerse con calma.

| Tiempo | Quién | Sección | En pantalla |
|:------:|:-----:|---------|-------------|
| 0:00–0:45 | C | 1. Contexto y problema | Diapositiva con las tres frutas y el costo del desperdicio |
| 0:45–2:15 | A | 2. Datos y preparación | Fig. 1 (CRISP-DM), conteo de clases, ejemplo de segmentación (`experiments/figures/preparacion/01_pasos_segmentacion.png`) |
| 2:15–4:00 | B | 3. CNN y transfer learning | Arquitectura de la CNN, curvas, ResNet18 con capas congeladas |
| 4:00–5:00 | C | 4. MLP y ML clásico | `04c_mlp.ipynb`: fórmula de J(θ), rejilla, importancia por grupos |
| 5:00–6:30 | B | 5. Resultados y análisis | Tabla II del informe, `01_comparacion_f1`, F1 por fruta, sobreajuste |
| 6:30–8:00 | C | 6. Demostración de la app | `streamlit run app/app.py`, en vivo |
| 8:00–9:00 | C | 7. Ética e impactos | Tablas de `docs/ETICA.md` y `docs/IMPACTOS.md` |
| 9:00–9:30 | A, B, C | 8. Conclusiones y trabajo futuro | Diapositiva final |

## 1. Contexto y problema (C, 45 s)
> «En mercados y empacadoras, clasificar frutas a mano por calidad y tamaño es lento, subjetivo y propenso a errores. La FAO estima que cerca del 14 % de los alimentos se pierde entre la cosecha y la venta. Construimos un sistema que recibe la foto de una fruta y dice qué calidad tiene y de qué tamaño es. Seguimos CRISP-DM y comparamos modelos de machine learning clásico, un MLP, una CNN y transfer learning.»

## 2. Datos y preparación (A, 1 min 30 s)
- Dataset Fruit Quality Classification (Kaggle): 6 frutas, buenas y malas, más fotos propias.
- **Qué decidimos y por qué:** partición **por ráfaga de fotos** para que fotos casi iguales no queden en entrenamiento y prueba; **excluimos `archive2`** por licencia no verificada.
- Segmentación: estimar el fondo con el borde, umbral de Otsu, *watershed*; un recorte por fruta con fondo negro.
- 75 características manuales (color, defectos, textura, forma) para los modelos clásicos y el MLP.
- Etiquetas: la calidad se define con la fracción de superficie con defecto ρ (≤ 5 %, ≤ 25 %, > 25 %).

## 3. CNN y transfer learning (B, 1 min 45 s)
- CNN de tres bloques Conv–BN–ReLU–MaxPool, 0,36 M de parámetros, con una segunda cabeza para la fruta (necesaria para el tamaño).
- Transfer learning: ResNet18 de ImageNet, capas **congeladas** + capas propias, y afinación del último bloque.
- Tamaño: diámetro normalizado $d_{norm}=2\sqrt{A/\pi}/\sqrt{HW}$ y terciles por fruta; **no** se usa una CNN porque el recorte pierde la escala.
- Mostrar las curvas de aprendizaje y la parada temprana.

## 4. MLP y ML clásico (C, 1 min)
- «Con las mismas 75 características, un MLP de tres capas llega a F1 0,905, igual que el SVM de A (0,904).»
- Mostrar la función de pérdida $J(\theta)$ con pesos por clase $w_c=N/(Kn_c)$ y por qué se usa (clases 62/38).
- Mostrar la **importancia por grupos**: el color pesa más que la forma.
- Mensaje: **el límite lo pone la representación, no el clasificador**.

## 5. Resultados y análisis (B, 1 min 30 s)
- Tabla: Transfer ResNet18 **0,966**; CNN, MLP y clásicos entre 0,89 y 0,91.
- McNemar: la ResNet18 es significativamente mejor (p < 10⁻¹³); MLP y CNN no se distinguen (p = 0,89).
- Sobreajuste: la brecha de validación a prueba es de ≈ 0,05 en los modelos de características y casi nula en la ResNet18.
- Por fruta: banano y lima > 0,98; granada y guayaba son las difíciles.
- **Decir con honestidad:** hoy el problema es binario (falta la clase *regular*) y no hemos medido todavía el desempeño en las fotos propias.

## 6. Demostración de la app (C, 1 min 30 s)
Guion de la demo (ensayar antes; tener 3 fotos listas: una buena, una mala, una con confianza baja):
1. Abrir `streamlit run app/app.py`; mostrar que el modelo por defecto es el mejor de B.
2. Subir una foto de **fruta buena**: calidad, confianza, tamaño y recorte.
3. Subir una **mala**.
4. Usar la **cámara** con una fruta real.
5. Mostrar un caso de **confianza baja**: sale el aviso de revisión humana.
6. Cambiar al modelo MLP en la barra lateral y mostrar que responde igual de rápido.
7. Abrir «Privacidad y uso responsable».

## 7. Ética e impactos (C, 1 min)
- Tres dilemas con su principio y su medida (de `docs/ETICA.md`): **privacidad** (recortes sin metadatos, procesamiento local), **sesgo** (partición por ráfaga, F1 por fruta), **uso responsable** (umbral de confianza, revisión humana). Mencionar ACM 1.6, 1.4 e IEEE 1.
- Matriz de impactos (de `docs/IMPACTOS.md`): **social** (empleo, vigilancia), **económica** (costo de los errores, punto de equilibrio), **ambiental** (menos desperdicio, ≈ 0,03 kWh por entrenamiento), **global** (otras culturas y normas). Una mitigación por cada una.

## 8. Conclusiones y trabajo futuro (A, B, C, 30 s)
- Qué se logró: sistema completo de captura a decisión, con el mejor modelo en F1 0,966.
- Qué se aprendió: la representación pesa más que el clasificador; la evaluación sin fuga es esencial.
- Qué sigue: clase *regular*, fotos propias etiquetadas, más frutas, calibración y Raspberry Pi.

## Producción y edición
- **Grabar:** OBS Studio (pantalla + voz), 1080p, micrófono cercano y sin eco. Grabar cada sección por separado y la demo en una toma.
- **Editar:** Clipchamp (incluido en Windows 11) o DaVinci Resolve. Cortar silencios, añadir los títulos de sección y el nombre de quien habla.
- **Letra:** subtítulos opcionales; fuente grande al mostrar tablas.
- **Duración:** comprobar que el archivo final dure **menos de 10:00**.
- **Entrega:** subir a Drive/YouTube (no listado) y poner el enlace en el README.

## Lista de verificación antes de exportar
- [ ] Menciona contexto, técnicas, resultados y logros (lo pide el enunciado).
- [ ] Se ve la app funcionando con foto y con cámara.
- [ ] Se explica al menos una fórmula (pérdida o $d_{norm}$) y por qué.
- [ ] Se dice que el sistema es binario hoy y que *regular* está pendiente (si ya se integró, quitar esta línea y actualizar las cifras).
- [ ] Se citan los datos de terceros (Kaggle, ResNet18).
- [ ] Dura menos de 10 minutos.
