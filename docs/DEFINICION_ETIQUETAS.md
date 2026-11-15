# Definición de etiquetas

Este documento fija **qué predice el sistema** y **con qué criterios se etiqueta**. Las tres personas que anoten deben seguirlo, para que las etiquetas sean coherentes entre sí (sección 2.3 del enunciado).

## 1. Frutas incluidas

| Fruta | Incluida | Motivo |
|-------|:--------:|--------|
| Banano | ✅ | Está en FruitNet, en Mixed y en las fotos propias |
| Granada | ✅ | Está en FruitNet, en Mixed y en las fotos propias |
| Guayaba | ✅ | Está en FruitNet, en Mixed y en las fotos propias |
| Lima | ✅ | Está en FruitNet, en Mixed (carpeta *Lemon*) y en las fotos propias |
| Manzana | ✅ | Está en FruitNet, en Mixed y en las fotos propias |
| Naranja | ✅ | Está en FruitNet, en Mixed y en las fotos propias |
| Durazno | ❌ | Solo aparece en `archive2`. No hay datos para la clase Regular ni fotos propias para evaluarlo |
| Fresa | ❌ | Mismo motivo que el durazno |
| Mango | ❌ | Solo 4 recortes válidos en las fotos propias |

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
3. Si dudas entre dos clases, elige la **peor**. En la empacadora es más costoso vender una fruta mala que descartar una regular.
4. Si el recorte no muestra una sola fruta reconocible (dos frutas, solo la mano, un trozo de fondo), márcalo como **descartar**.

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

## 4. Cómo anotar

Herramienta: `src/data/anotar.py`. Los recortes pendientes se reparten en tres partes iguales, una por integrante:

```bash
python -m src.data.anotar --anotador A
```

| Tecla | Acción |
|-------|--------|
| `1` | Buena |
| `2` | Regular |
| `3` | Mala |
| `0` | Descartar (no es una fruta sola) |
| `b` | Volver al recorte anterior |
| `q` | Guardar y salir |

Cada respuesta se guarda al instante en `data/annotations/anotaciones/anotador_<X>.csv`, así que se puede cerrar y seguir después. Cuando los tres terminen, quien integre ejecuta:

```bash
python -m src.data.anotar --fusionar
```

Esto escribe las etiquetas en `recortes.csv`. **Fusionen solo cuando los tres hayan terminado**: después de fusionar, los recortes dejan de estar pendientes y el reparto entre anotadores cambia. Para ver el avance sin fusionar:

```bash
python -m src.data.anotar --progreso
```

Cada anotador sube su archivo `anotador_<X>.csv` a su rama. Son archivos pequeños y no generan conflictos, porque cada uno tiene el suyo.

Los recortes de Mixed son pequeños (las fotos originales son de ~256 px), así que se verán algo borrosos. Anoten según lo que se alcance a distinguir; si no se puede juzgar, usen `0` (descartar).

**Acuerdo entre anotadores.** Los primeros 40 recortes de la lista son los **mismos para los tres** (muestra de calibración). Con ellos se calcula el kappa de Cohen entre cada par de anotadores, que se reporta en el informe como medida de la coherencia de las etiquetas:

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

donde $p_o$ es la proporción de acuerdo observada y $p_e$ la esperada por azar. Un κ mayor que 0,6 indica un acuerdo sustancial.
