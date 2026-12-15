# Similitud y distancias · Reel para Instagram

Reel vertical que resume la clase de similitud y distancias con un solo
ejemplo, pensado para verse **sin audio**: cada paso trae una explicación de
1–2 líneas que permanece en pantalla el tiempo de lectura (`read_time`:
0.6 s + 0.25 s por palabra, mínimo 1.6 s). Sigue la guía
[`lectures/MANIM-REDES.md`](../../../MANIM-REDES.md) (§8, Reels 9:16).

- Formato: 9:16, 1080 × 1920, 30 fps, h264 `yuv420p`, sin audio.
- Fuente: [`similitud_instagram.py`](similitud_instagram.py), escena `SimilitudInstagram`.
- Salida final: `similitud-instagram.mp4` (copia de `media/videos/similitud_instagram/1920p30/`).
- Ejemplo (**datos ilustrativos**, se rotulan así en pantalla): Ana y cuatro
  clientes en un plano de dos variables normalizadas. Euclidiana: gana C
  (0.85 contra 0.90 de B); Manhattan: gana B (0.90 contra 1.20); con el eje
  horizontal medido en otra unidad (× 0.5): gana B (0.45 contra 0.67).
  Los `assert` del inicio del script fijan esos resultados.
- Números que vienen del capítulo
  [`capitulo_clustering_intro.qmd`](../../../../unidades/clustering/capitulo_clustering_intro.qmd):
  bola/cubo 78.5 % (2D), 52.4 % (3D), 16.4 % (5D), 0.25 % (10D); contraste
  (d_max − d_min)/d_min = 82 en 2D y 0.12 en 1000D (500 puntos, semilla 0).
- UMAP sobre una espiral (64 puntos a paso constante, 3 vecinos): por el aire
  1.5, sobre la curva 13.4; un `assert` garantiza que ninguna arista salta
  entre vueltas. El desenrollado muestra el **objetivo** de UMAP, no una corrida
  de `umap-learn`.
- Colores: amarillo = Ana; turquesa = métrica / círculo euclidiano; naranja =
  taxi y escala; rojo = advertencia y dimensión; rosa = UMAP (como en la clase).
- Firma: solo "Diego Villalba · @diego_villalba06" (pie) y, al cierre, nombre
  y usuario en grande. **Sin** nombre de curso ni logo institucional.
- Zona segura: el contenido vive en y ∈ [−4.1, 5.6] del marco 8 × 14.22.

## Guion

| Acto | Transformación | Explicación en pantalla |
|---|---|---|
| Gancho | Ana y cuatro clientes en un plano | "¿Quién se parece más a Ana?" · todo empieza por medir… y depende de cómo |
| Medir | Triángulo Ana–B–C → se aplana en 0, 1, 2 con arcos 1, 1, 4 | Nunca negativa, simétrica, el rodeo nunca acorta · al cuadrado: 4 > 1 + 1, ya no es métrica |
| Forma | Un círculo crece desde Ana y toca a C; se vuelve rombo y toca a B | pájaro d₂ = 0.85 · taxi d₁(B) = 0.90 < d₁(C) = 1.20 |
| Escala | El plano se encoge a lo ancho; el círculo se vuelve elipse | d(B) = 0.45 < d(C) = 0.67 · la escala es un peso escondido |
| Dimensión | Cuadrado con círculo y esquinas → barras 2, 3, 5, 10, 20 variables → 82 → 0.12 | todo es esquina · el más lejano, apenas 12 % más lejos |
| UMAP | Espiral; aire contra curva; grafo de vecinos; se desenrolla | solo vecinos cercanos · conserva vecindarios, no tamaños ni distancias entre grupos |
| Cierre | Tarjetas Medir / Forma / Escala / Dimensión / UMAP | "El parecido no se observa: se define." · nombre y usuario |

## Compilar

Desde esta carpeta (las rutas relativas no funcionan desde la raíz):

```bash
# Vista rápida (dimensiones pares)
../../../../.venv-manim/bin/manim -r 540,960 --fps 15 similitud_instagram.py SimilitudInstagram

# Final 1080 × 1920
../../../../.venv-manim/bin/manim similitud_instagram.py SimilitudInstagram
cp media/videos/similitud_instagram/1920p30/SimilitudInstagram.mp4 similitud-instagram.mp4
```

## Texto de publicación

```text
🇲🇽

¿Quién se parece más a Ana? Depende de cómo midas.

Agrupar clientes, recomendar productos o buscar fraudes empieza por la misma pregunta: ¿qué tan lejos está un caso de otro? (Datos ilustrativos.)

• Medir: una distancia tiene reglas. La más importante: el rodeo nunca es más corto que ir directo. Si elevas la distancia al cuadrado, el rodeo cuesta 2 y lo directo 4: ya no es una métrica.

• Forma: en línea recta el vecino de Ana es C (0.85); como taxi, en cuadrícula, gana B (0.90 contra 1.20).

• Escala: si mides un eje en otra unidad, el vecino vuelve a cambiar. La escala es un peso escondido.

• Dimensión: en 2D el círculo ocupa 78.5% del cuadrado; en 10 dimensiones, 0.25%. Con 1000 variables, el punto más lejano está apenas 12% más lejos que el más cercano.

• UMAP: como las distancias lejanas dejan de servir, solo confía en los vecinos cercanos y "desenrolla" los datos.

El parecido no se observa: se define.

¿Con qué distancia medirías el parecido entre tus clientes?

Notas completas: link en mi bio.

#CienciaDeDatos #DataScience #MineríaDeDatos #MachineLearning #Manim

🇺🇸

Who is most similar to Ana? It depends on how you measure.

Clustering customers, recommending products or spotting fraud all start with the same question: how far is one case from another? (Illustrative data.)

• Measure: a distance has rules. The key one: a detour is never shorter than going straight. Square the distance and the detour costs 2 while going straight costs 4: it's no longer a metric.

• Shape: in a straight line, Ana's neighbor is C (0.85); like a taxi on a grid, B wins (0.90 vs 1.20).

• Scale: measure one axis in another unit and the neighbor changes again. Scale is a hidden weight.

• Dimension: in 2D the circle fills 78.5% of the square; in 10 dimensions, 0.25%. With 1000 variables, the farthest point is only 12% farther than the nearest.

• UMAP: since far distances stop being useful, it only trusts close neighbors and "unrolls" the data.

Similarity isn't observed: it's defined.

Which distance would you use to compare your customers?

Full notes (in Spanish): link in my bio.

#DataScience #CienciaDeDatos #DataMining #MachineLearning #Manim
```
