# Auditoría frente a la rúbrica (nota perfecta = nivel 4, 4,5–5)

Revisión del repositorio y del informe contra `Rubrica_proyecto.xlsx`, la consigna del proyecto y la consigna de competencias. Estado: ✅ cumple nivel 4 · 🟡 casi, falta algo concreto · ❌ no cumple todavía.

## Por criterio

| # | Criterio | Estado | Evidencia | Qué falta para el nivel 4 |
|---|----------|:------:|-----------|---------------------------|
| 1 | Dilemas éticos (PI1) | ✅ | `docs/ETICA.md` (10 dilemas con ACM, IEEE, Ley 842 y Ley 1581, medida y estado) y Tabla IV del informe | Cerrar las filas 🟡: confirmar el consentimiento de las fotos propias (E2) y subir `SHA256SUMS.txt` al Release (E9) |
| 2 | Impactos (PI2) | ✅ | `docs/IMPACTOS.md` y Tabla V del informe: social, económico, ambiental y global, con mitigación y supuestos | Medir la energía real con un vatímetro si se quiere reemplazar la estimación |
| 3 | Formulación matemática (PI3) | ✅ | Informe, sección II: riesgo con costos asimétricos, ρ, $d_{norm}$, $J(\theta)$; por qué es complejo | Ninguna; si sobra espacio, añadir la formulación del tamaño por terciles |
| 4 | Estrategia y justificación | ✅ | Sección II («Estrategia y alternativas»): qué se descartó y por qué | A debe confirmar por qué no se usó k-NN, si se quiere nombrar |
| 5 | Fundamentos matemáticos | ✅ | Estandarización, He, softmax y gradiente, pesos de clase, F1 macro, bootstrap, McNemar; κ de Cohen definido en `docs/DEFINICION_ETIQUETAS.md` | `python -m src.data.anotar --fusionar` ya calcula κ y lo guarda en `acuerdo_kappa.csv`; reportarlo en el informe cuando los tres terminen |
| 6 | Análisis de resultados | 🟡 | Tablas, 7 figuras, sobreajuste, errores por fruta, McNemar, comparación con la literatura | **Evaluar en las fotos propias** (generalización externa) y con la clase *regular* |
| 7 | Conclusiones y coherencia | ✅ | Sección VIII; cada conclusión se ata a un resultado y a la formulación | Actualizar las cifras si se reentrena con *regular* |
| 8 | Calidad del informe | 🟡 | 5 páginas (máximo 7), formato IEEE, referencias IEEE, figuras, código documentado | Las refs. [15] y [16] se verificaron en línea; el equipo debe confirmar que leyó las 22 (solo citar lo leído); reemplazar los PNG por SVG en Word (el enunciado pide gráficos vectoriales); poner el enlace al video |

## Requisitos del enunciado que hoy **no** se cumplen

Estos puntos pesan más que cualquier mejora de redacción:

1. **Tres o más clases de calidad** (enunciado 1.3). El sistema es **binario** (buena y mala): la clase *regular* sigue sin anotar (1 110 recortes de Mixed y 142 de fotos propias).
2. **Complementar los datos con 30 a 50 fotos propias** (enunciado 2.2 y pregunta de evaluación «¿se complementaron los datos iniciales?»). Hay 142 recortes de fotos propias, pero **sin etiqueta**, así que no entran en ninguna métrica.
3. **Coherencia de anotaciones** (enunciado 2.3): el κ solo se calcula al fusionar, cuando los tres terminen de anotar.
4. **Ver «en tiempo real» la calidad ante la cámara** (fase 6). La app usa `st.camera_input`, que captura una foto por vez. Es válido para «capturarla en tiempo real» (1.4), pero no es video continuo.

### Orden recomendado

1. Cada uno anota su parte de *regular*: `python -m src.data.anotar --anotador C` (ver `docs/DEFINICION_ETIQUETAS.md`).
2. Cuando los tres terminen, quien integre: `python -m src.data.anotar --fusionar`.
3. Reentrenar en este orden: A (`04a`), B (`04b`, `04d`), C (`04c`, ya listo para 3 clases) y B (`05`).
4. Actualizar las cifras del informe y del video con los nuevos resultados.

## Cambios que se hicieron para esta auditoría

- Se agregó el MLP (`src/models/mlp.py`, `notebooks/04c_mlp.ipynb`) con el mismo contrato de resultados que los demás (`mlp.json`, `predicciones/mlp_test.csv`, `ml_mlp.joblib`).
- Se agregó la interfaz (`app/app.py`), la matriz de ética y de impactos, el notebook 01 de comprensión del negocio, el diagrama CRISP-DM y el informe en formato IEEE.
- No se pudo descargar nada de los Releases: el repositorio es privado y esta sesión no tiene acceso autenticado. Ver las instrucciones en el README de despliegue.
