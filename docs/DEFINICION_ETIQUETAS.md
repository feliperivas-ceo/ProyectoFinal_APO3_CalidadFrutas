# Definición de etiquetas

Este documento fija **qué predice el sistema** y **con qué criterios se etiqueta**. Los tres anotadores lo siguieron para que las etiquetas fueran coherentes entre sí (sección 2.3 del enunciado).

## 1. Frutas incluidas

| Fruta | Incluida | Motivo |
|-------|:--------:|--------|
| Banano | Sí | Está en FruitNet, en Mixed y en las fotos propias |
| Granada | Sí | Está en FruitNet, en Mixed y en las fotos propias |
| Guayaba | Sí | Está en FruitNet, en Mixed y en las fotos propias |
| Lima | Sí | Está en FruitNet, en Mixed (carpeta *Lemon*) y en las fotos propias |
| Manzana | Sí | Está en FruitNet, en Mixed y en las fotos propias |
| Naranja | Sí | Está en FruitNet, en Mixed y en las fotos propias |
| Durazno | No | Solo aparece en `archive2`. No hay datos para la clase Regular ni fotos propias para evaluarlo |
| Fresa | No | Mismo motivo que el durazno |
| Mango | No | Solo 4 recortes válidos en las fotos propias |

**Tampoco se usa `archive2`, ni siquiera para la granada.** Son fotos de bancos de imágenes (Alamy, Getty, Shutterstock, Vecteezy) con marcas de agua, fondo de estudio y **licencia de uso no verificada**. Usarlas sin permiso sería un problema ético y legal; está registrado en la tabla de ética del informe. Además forman un dominio distinto, que el modelo podría aprender como atajo.

**Conjunto final:** 6 frutas, con imágenes de FruitNet (base) y fotos propias del grupo (prueba externa).

## 2. Clases de calidad

Se definen **tres clases**, pensadas como decisión comercial en una plaza de mercado o una empacadora:

| Clase | Decisión comercial | Criterio visual | Fracción de superficie visible con defecto |
|-------|--------------------|-----------------|:-----------------------------------------:|
| **Buena** | Venta a precio completo | Color uniforme y propio de la fruta madura. Sin manchas, o solo marcas mínimas de la cáscara. Forma firme, sin hundimientos | ≤ 5 % |
| **Regular** | Venta con descuento o consumo inmediato | Defectos **superficiales**: pecas o manchas pequeñas, sobremaduración incipiente (banano con pecas marrones), raspones, decoloración leve. **Sin** podredumbre, moho ni piel rota | > 5 % y ≤ 25 % |
| **Mala** | Descarte o compost | Podredumbre, moho, zonas blandas o hundidas, piel rota, manchas negras extensas, deformación por golpe | > 25 %, **o** cualquier podredumbre o moho |

Reglas para dudas:
1. **Moho o podredumbre visible ⇒ Mala**, aunque ocupe poco.
2. **El color de madurez no es defecto.** Una lima amarilla o una naranja verde no son malas solo por el color.
3. Ante la duda entre dos clases se elige la **peor**. En la empacadora es más costoso vender una fruta mala que descartar una regular.
4. Si el recorte no muestra una sola fruta reconocible (dos frutas, solo la mano, un trozo de fondo), se marca como **descartar**.

**Relación con las etiquetas existentes:**
- Las imágenes de FruitNet *Good Quality* conservan la etiqueta **Buena**, y las de *Bad Quality* la etiqueta **Mala**. Las dos carpetas originales corresponden a los extremos de esta escala.
- La clase **Regular** se construye anotando a mano los recortes sin etiqueta: 1.248 recortes de Mixed y de las fotos propias, sin contar el mango.

**Formulación.** Sea $\rho = A_{defecto} / A_{fruta}$ la fracción de la superficie visible con defecto y $m \in \{0,1\}$ un indicador de moho o podredumbre. La etiqueta es:

$$
y = \begin{cases}
\text{Mala} & \text{si } m = 1 \text{ o } \rho > 0{,}25\\
\text{Regular} & \text{si } 0{,}05 < \rho \le 0{,}25\\
\text{Buena} & \text{si } \rho \le 0{,}05
\end{cases}
$$

La persona que anota estima $\rho$ a ojo. Los modelos aprenden a aproximar esta función a partir de la imagen.

## 3. Tamaño

| Clase | Criterio |
|-------|----------|
| Pequeño | Diámetro normalizado en el tercio inferior de su fruta |
| Mediano | Tercio central |
| Grande | Tercio superior |

Con $d_{norm} = 2\sqrt{A/\pi}\,/\sqrt{HW}$, calculado automáticamente sobre la máscara de segmentación (ver el notebook 03). No se anota a mano. Es un tamaño **relativo a la foto**: depende de la distancia de la cámara.

## 4. Proceso de anotación

La herramienta está en `src/data/anotar.py`. Los recortes sin etiqueta se repartieron en tres partes iguales, una por anotador, y cada uno los clasificó con el teclado (`1` buena, `2` regular, `3` mala, `0` descartar). Las respuestas quedan en `data/annotations/anotaciones/anotador_<X>.csv` y se fusionan por voto de mayoría en `recortes.csv`:

```bash
python -m src.data.anotar --anotador A   # anotar (A, B o C)
python -m src.data.anotar --progreso     # ver el avance
python -m src.data.anotar --fusionar     # escribir las etiquetas en recortes.csv
```

Los recortes de Mixed son pequeños (las fotos originales son de ~256 px), así que se ven algo borrosos. Los que no se podían juzgar se descartaron.

**Acuerdo entre anotadores.** Los primeros 40 recortes fueron los **mismos para los tres** (muestra de calibración). Con ellos se calcula el kappa de Cohen entre cada par de anotadores:

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

donde $p_o$ es la proporción de acuerdo observada y $p_e$ la esperada por azar. Un κ mayor que 0,6 indica un acuerdo sustancial. Los resultados están en `data/annotations/anotaciones/acuerdo_kappa.csv`: el acuerdo fue sustancial entre un par de anotadores (κ = 0,62) y bajo entre los otros dos pares (0,35 y 0,28), lo que muestra que la frontera de la clase *regular* es subjetiva.
