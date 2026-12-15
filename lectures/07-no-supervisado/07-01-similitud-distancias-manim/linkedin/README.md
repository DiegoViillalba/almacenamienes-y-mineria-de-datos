# Similitud y distancias · clip para LinkedIn (4:5)

Mismo video que el Reel de [`../instagram/`](../instagram/), solo
**reencuadrado** a 4:5: `SimilitudLinkedIn` hereda de `SimilitudInstagram` sin
cambiar la animación y mueve el centro de la cámara a y = 0.47, donde está
centrado el contenido del Reel.

- Formato: 4:5, 1080 × 1350, 30 fps, h264 `yuv420p`, sin audio.
- Marco 8.8 × 11 (≈123 px/unidad frente a 135 en 9:16): los textos quedan
  ≈9 % más chicos que en el Reel.
- Fuente: [`similitud_linkedin.py`](similitud_linkedin.py), escena `SimilitudLinkedIn`.
- Salida final: `similitud-linkedin.mp4`.
- Guion, ejemplo y números: ver [`../instagram/README.md`](../instagram/README.md).

## Compilar

```bash
../../../../.venv-manim/bin/manim -r 544,680 --fps 15 similitud_linkedin.py SimilitudLinkedIn   # vista rápida
../../../../.venv-manim/bin/manim similitud_linkedin.py SimilitudLinkedIn
cp media/videos/similitud_linkedin/1350p30/SimilitudLinkedIn.mp4 similitud-linkedin.mp4
```

## Texto de publicación

```text
🇲🇽

¿Quién se parece más a Ana? La respuesta cambia según cómo midas.

Antes de agrupar clientes, recomendar productos o detectar fraudes hay que decidir qué significa "estar cerca". Lo ilustré con Ana y cuatro clientes en un plano (datos ilustrativos):

• Medir: una distancia debe cumplir reglas. La clave es que el rodeo nunca sea más corto que ir directo. La distancia al cuadrado, la que minimiza k-medias, la rompe: rodeo 2, directo 4.

• Forma: en línea recta el vecino de Ana es C (0.85); con la distancia del taxi gana B (0.90 contra 1.20). Mismos datos, otra regla.

• Escala: al medir un eje en otra unidad, el vecino vuelve a cambiar. La escala es un peso que casi nadie decide a propósito.

• Dimensión: en 2D el círculo ocupa 78.5% del cuadrado; en 10 dimensiones, 0.25%. Con 1000 variables, el punto más lejano está apenas 12% más lejos que el más cercano.

• UMAP: como las distancias lejanas pierden sentido, solo confía en los vecinos cercanos. Conserva vecindarios, no tamaños ni distancias entre grupos.

El parecido no se observa: se define. Y esa definición condiciona todo lo que viene después.

¿Cómo eligen la distancia en sus proyectos: por costumbre o a propósito?

Las notas completas están en el primer comentario.

#CienciaDeDatos #DataScience #MineríaDeDatos #MachineLearning #DataMining

🇺🇸

Who is most similar to Ana? The answer changes depending on how you measure.

Before clustering customers, recommending products or detecting fraud, you have to decide what "being close" means. I illustrated it with Ana and four customers on a plane (illustrative data):

• Measure: a distance must follow rules. The key one: a detour is never shorter than going straight. Squared distance, the one k-means minimizes, breaks it: detour 2, straight 4.

• Shape: in a straight line Ana's neighbor is C (0.85); with taxicab distance, B wins (0.90 vs 1.20). Same data, different rule.

• Scale: measure one axis in another unit and the neighbor changes again. Scale is a weight almost nobody chooses on purpose.

• Dimension: in 2D the circle fills 78.5% of the square; in 10 dimensions, 0.25%. With 1000 variables, the farthest point is only 12% farther than the nearest.

• UMAP: since far distances lose meaning, it only trusts close neighbors. It preserves neighborhoods, not cluster sizes or distances between clusters.

Similarity isn't observed: it's defined. And that definition shapes everything that comes after.

How do you choose a distance in your projects: by habit or on purpose?

Full notes are in the first comment.

#DataScience #CienciaDeDatos #DataMining #MachineLearning #MineríaDeDatos
```

Primer comentario:

```text
🇲🇽 Notas completas (métricas, Minkowski, Mahalanobis, coseno, Gower y alta dimensión): https://diego-villalba.com/almacenamienes-y-mineria-de-datos/unidades/clustering/capitulo_clustering_intro.html

🇺🇸 Full notes (in Spanish): https://diego-villalba.com/almacenamienes-y-mineria-de-datos/unidades/clustering/capitulo_clustering_intro.html
```
