# Matriz de impactos: social, económico, ambiental y global

**Competencia 1, indicador PI2** (rúbrica, criterio 2). Responsable: Integrante C.

Sistema evaluado: clasificador de calidad (CNN, transfer learning o MLP) y estimador de tamaño de frutas a partir de una foto, con interfaz en Streamlit. Se analizan los impactos **potenciales**, con argumentos técnicos y éticos, y se proponen estrategias de mitigación. Las cifras de energía son estimaciones con los supuestos indicados.

## Matriz

| Dimensión | Impacto positivo | Riesgo o impacto negativo | Argumento técnico / ético | Estrategia de mitigación |
|-----------|------------------|---------------------------|---------------------------|--------------------------|
| **Social** | Criterio de calidad **estandarizado y objetivo**: dos personas ya no clasifican la misma fruta distinto. Menos tarea repetitiva para el operario. | **Privacidad y percepción de vigilancia**: una cámara en una plaza de mercado puede captar personas. **Desplazamiento laboral** de clasificadores manuales. **Confianza excesiva** en la máquina. | El modelo solo necesita la fruta (recorte sobre fondo negro), por lo que no hay razón técnica para guardar rostros. Con F1 = 0,97 sigue habiendo ~3 % de errores: es una ayuda, no un juez (ACM 1.2, IEEE 1). | Procesar en el equipo y no guardar fotos. Avisar y pedir consentimiento a quien trabaje junto a la cámara. Capacitar al operario como supervisor: revisa los casos con confianza < 70 %. Pilotear con los trabajadores antes de instalar. |
| **Económica** | Menos pérdidas por clasificar mal; precio acorde con la calidad; clasificación rápida (2,7 a 8,7 ms por imagen en CPU, frente a segundos de una persona). **Bajo costo**: una cámara web y un computador corriente, sin GPU. | Costo de **errores asimétricos**: vender una fruta mala como buena (devolución, reputación) cuesta más que descartar una buena. Costo de cámara, adecuación del fondo y mantenimiento. Pequeños productores sin acceso a la tecnología. | El costo esperado por error es $C=C_{FP}\,\mathrm{FP}+C_{FN}\,\mathrm{FN}$. Se puede ajustar el umbral de decisión según estos costos. El notebook `01_comprension_negocio.ipynb` calcula a partir de qué tasa de error manual conviene el sistema. | Ajustar el umbral al costo real de cada error. Código abierto y hardware barato para pequeños productores. Medir el beneficio en un piloto antes de comprar equipos. |
| **Ambiental** | **Menos desperdicio de alimentos**: clasificar mejor evita descartar fruta aprovechable y dirige la regular a consumo inmediato o transformación. La FAO estima que cerca del 14 % de los alimentos se pierde entre la cosecha y la venta minorista [R21] y el PNUMA, que el 17 % se desperdicia en venta y consumo [R22]. | **Energía** del entrenamiento y de la inferencia continua. **Hardware** (cámara, computador, Raspberry Pi) que se vuelve residuo electrónico. | Entrenar la CNN tardó ~27 min en CPU. Con un procesador de ~65 W (supuesto) son ≈ 0,03 kWh, unos 5 g de CO₂ con 0,17 kg/kWh (supuesto de la red colombiana). Una predicción de 8,7 ms equivale a ≈ 0,6 J: despreciable. El modelo pequeño (CNN de 0,36 millones de parámetros, MLP de 0,06 millones) evita infraestructura en la nube. | Inferencia local en CPU, sin servidores. Elegir el modelo más pequeño que cumpla la métrica (el MLP o la CNN si no se exige el mejor F1). Reutilizar hardware existente y reciclar equipos. No reentrenar sin necesidad. |
| **Global** | Aplicable a **varias frutas** con el mismo flujo y a otros contextos (empacadoras, supermercados, exportación). Aporta a los ODS 2 (hambre cero) y 12 (producción y consumo responsables). | **Contextos culturales**: lo que es «buena» cambia entre mercados (banano con pecas, tamaños, variedades). **Regulación distinta**: datos personales (Ley 1581 en Colombia, GDPR en la UE), normas de calidad de frutas (NTC, UNECE). **Sesgo de datos**: FruitNet es un dataset indio y las fotos propias son de Cali. | La definición de calidad es una regla $y(\rho, m)$ con umbrales editables, no una verdad universal. El modelo no se ha probado con variedades, fondos ni cámaras de otros países, así que **no se puede asumir que generalice**. | Reetiquetar y reentrenar con datos locales antes de desplegar en otro país. Documentar qué frutas y condiciones cubre. Cumplir la norma de datos del lugar. Compartir el protocolo de anotación para que cada mercado defina sus umbrales. |

## Síntesis por riesgo

| Riesgo | Probabilidad | Severidad | Control principal |
|--------|:------------:|:---------:|-------------------|
| Captar personas con la cámara | Media | Alta | No guardar imágenes; recorte solo de la fruta; aviso al usuario |
| Fruta mala clasificada como buena | Baja (≈ 3 % de error global) | Alta | Umbral de confianza y revisión humana; regla «ante la duda, la peor» |
| Rendimiento desigual entre frutas | Alta | Media | Reportar F1 por fruta; mejorar con más datos de la fruta débil |
| Uso en un contexto no entrenado | Media | Media | Declarar el alcance; reentrenar con datos locales |
| Desplazamiento laboral | Media | Media | Presentarlo como apoyo; capacitar y pilotear con los trabajadores |
| Consumo energético | Baja | Baja | Modelo pequeño, inferencia local en CPU |

## Supuestos de las estimaciones

- Potencia de la CPU: 65 W durante el entrenamiento y la inferencia (supuesto; no se midió con vatímetro).
- Factor de emisión: 0,17 kg CO₂/kWh (orden de magnitud para la red eléctrica colombiana, predominantemente hidráulica).
- Tiempos: entrenamiento de la CNN, 26,8 min, y tiempo por imagen en CPU, de `experiments/results/cnn.json` y `comparacion_modelos.csv`.
