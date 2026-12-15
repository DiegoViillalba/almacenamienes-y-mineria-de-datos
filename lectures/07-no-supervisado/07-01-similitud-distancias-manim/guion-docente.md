# Guion docente · Aprendizaje no supervisado (serie de tres videos)

La presentación es una sola escena de Manim Slides con **102 estados**,
organizada en tres videos que también funcionan como tres sesiones de aula.
El [guion de grabación](guion-youtube.md) contiene la narración completa de
cada estado, los tiempos estimados y los capítulos de YouTube. `narracion.json`
es la fuente compartida con las notas del HTML (tecla `S`).

Complementa el capítulo [Similitud y distancias](../../../unidades/clustering/capitulo_clustering_intro.qmd)
y la sección de UMAP de [t-SNE y UMAP](../../../unidades/clustering/capitulo_tsne_umap.qmd),
y cubre los temas de la clase de referencia *CME 250, Lecture 7: Unsupervised
Learning* (Stanford): supervisado contra no supervisado, retos, tipos de
agrupamiento, k-medias, jerárquico, enlaces, reducción de dimensión y PCA.

## Idea que recorre la serie

> Sin etiquetas no hay respuesta correcta que nos guíe: todo depende de **cómo
> medimos el parecido**. Una distancia cumple cuatro axiomas y cambia cuando
> transformamos el espacio (video 1). Con esa distancia, k-medias minimiza la
> variación dentro de los grupos y el método jerárquico construye un árbol de
> fusiones (video 2). Con muchas variables las distancias se concentran; PCA
> busca la sombra de máxima varianza y UMAP confía sólo en lo local (video 3).

## Objetivos verificables

Al terminar la serie, el estudiante podrá:

1. Distinguir aprendizaje supervisado y no supervisado, y sus dos tareas
   (agrupar filas y comprimir columnas).
2. Enunciar los cuatro axiomas de métrica y dar, para cada uno, una medida
   usada en la práctica que lo viola.
3. Explicar con una transformación del plano por qué la escala es un peso
   implícito y por qué Mahalanobis es la euclidiana después de blanquear.
4. Ejecutar a mano una iteración de k-medias, justificar por qué J nunca sube
   y por qué hace falta repetir con varios inicios.
5. Construir, leer y cortar un dendrograma, y predecir cómo cambia con el enlace.
6. Derivar la primera componente principal como vector propio de la covarianza,
   leer cargas y decidir cuántas componentes conservar.
7. Explicar qué se puede y qué no se puede leer en un mapa de UMAP.

**Material:** proyector, pizarra, hojas para los retos y el ticket de salida.

## Sesión 1 · Video 1: Similitud y distancias (E01–E42, ~60 min con discusión)

| Estados | Actividad | Min. | Evidencia |
|---|---|---:|---|
| 01–02 | Portada y objetivos | 2 | — |
| 03–06 | Con y sin etiquetas; dos tareas; K = 2, 3, 4 igual de plausibles | 8 | Explican por qué no hay respuesta correcta |
| 07–10 | Cada quien escribe quién se parece más a Ana; tres reglas, tres respuestas | 6 | Aceptan que «parecido» es una decisión |
| 11–16 | Varas; tres reglas rotas; los cuatro axiomas | 10 | Asocian cada axioma con su regla rota |
| 17–21 | Poda con la triangular; medida, distancia, similitud, desempeño; núcleo gaussiano | 8 | Clasifican silueta, coseno, F1, Jaccard, área |
| 22–30 | Taxi, pájaro y rey; bola con p; escala; Mahalanobis | 12 | Predicen la forma de la bola; explican la elipse |
| 31–37 | Coseno en la esfera; proyectar crea vecinos falsos | 7 | Explican qué se pierde al normalizar y al proyectar |
| 38–41 | Gower con Ana; reto en parejas (90 s) | 6 | Eligen distancia por tipo de dato |
| 42 | Resumen | 1 | — |

## Sesión 2 · Video 2: Agrupamiento (E43–E69, ~60 min)

| Estados | Actividad | Min. | Evidencia |
|---|---|---:|---|
| 43–44 | Portada y objetivos | 2 | — |
| 45 | Votar A (franjas) o B (nubes) antes de ver J | 3 | Intuyen «poca variación dentro» |
| 46–47 | Identidad pares = 2 × rayos, a mano con cuatro puntos | 7 | Verifican 20 = 2 × 10 |
| 48 | Cuántas particiones hay | 3 | Entienden por qué se busca un mínimo local |
| 49–51 | Lloyd con regiones de Voronoi; seguir J | 8 | Ejecutan una iteración en papel |
| 52 | Por qué J nunca sube (la media minimiza) | 5 | Dan los dos argumentos |
| 53–54 | Seis inicios; k-means++ | 6 | Explican los paneles rojos |
| 55 | El codo | 4 | Predicen el codo antes de verlo |
| 56–57 | k-medias en 3D (giro) | 2 | — |
| 58–60 | Escala, lunas y mezclas gaussianas | 7 | Eligen método según la forma |
| 61–63 | Dendrograma que crece con el enlace completo | 6 | Predicen el siguiente par en fusionarse |
| 64–65 | Leer (altura, no orden) y cortar | 5 | Leen K a distintas alturas |
| 66–68 | Cuatro enlaces; lunas con simple y completo; comparación | 6 | Ordenan simple ≤ promedio ≤ completo |
| 69 | Resumen | 1 | — |

## Sesión 3 · Video 3: Reducción de dimensión (E70–E102, ~60 min)

| Estados | Actividad | Min. | Evidencia |
|---|---|---:|---|
| 70–71 | Portada y objetivos | 2 | — |
| 72–78 | Dardos, esfera en el cubo, cáscara, concentración, Beyer | 12 | Predicen la tendencia antes de verla |
| 79–81 | Una variable contra una dirección; la recta que gira; Pitágoras | 9 | Explican «máxima varianza = mínimo error» |
| 82–83 | Vector propio; segunda componente y rotación | 7 | Escriben Sφ = λφ |
| 84–86 | Plano en 3D, giro y aplanar | 5 | Leen el 98.1 % conservado |
| 87–89 | SVD, cargas de seis materias, sedimentación | 8 | Interpretan PC2 como contraste |
| 90–91 | Escala (metros contra kilos) y el rollo con PCA | 5 | Explican por qué estandarizar |
| 92–100 | UMAP: rollo, grafo k-NN, ρ y σ, unión difusa, dibujo | 9 | Explican por qué UMAP no es una métrica global |
| 101–102 | Mapa de la unidad y ticket | 3 | — |

Los números de estado (E##) coinciden con las notas del HTML y con el guion de
grabación.

## Respuestas y números clave

### Video 1

- **Ana, sólo edad e ingreso (rango, L2):** Daniel 0.118, Carla 0.890, Beto 0.962, Elena 1.157.
- **Gower, pesos iguales:** Carla 0.482, Beto 0.508, Daniel 0.538, Elena 0.909.
- **Gower, pesos (1, 1, ½, ½):** Daniel 0.384, Carla 0.477, Beto 0.511, Elena 0.878.
- **Ana ↔ Daniel:** d₁ = 0.152, d₂ = 0.118, d∞ = 0.111.
- **Poda:** 6.2 − 1.6 = 4.6 > 1.2.
- **Escala (x × 2.5):** el vecino pasa de (1, 0.3), a 1.04, a (0.3, 1.1), a 1.33.
- **Mahalanobis, ρ = 0.8:** a = (1, 1) → 1.05; b = (1, −1) → 3.16; ambos a 1.41 en euclidiana.
- **Coseno no métrico:** 0.293 + 0.293 = 0.59 < 1.

### Video 2

- **J de las franjas:** 111.7; **J de k-medias:** 47.4.
- **Cuatro puntos (1,1), (2,1), (1,3), (4,3):** pares 1, 4, 13, 5, 8, 9 (suma 40);
  W = ¼ · 2 · 40 = 20; rayos al centroide (2, 2): 2, 1, 2, 5 (suma 10); 20 = 2 × 10.
- **Particiones en 3 grupos:** n = 10 → 9 330; n = 48 → ≈ 1.3 × 10²²; n = 100 → ≈ 8.6 × 10⁴⁶.
- **Lloyd desde el inicio malo:** J = 367.8 → 200.4 → … → 47.4 en 5 iteraciones.
- **Media 1D de 1, 2, 2.5, 4, 6.5:** 3.2, suma de cuadrados mínima 18.3.
- **Mínimos locales:** 193.9 y 196.6 contra el óptimo 47.4.
- **k-means++ (primera semilla abajo):** arriba 0.44, derecha 0.54, abajo 0.02.
- **Codo:** J(K) = 462.9, 204.4, 47.4, 39.5, 31.9, 25.8, 21.6.
- **Escala × 8:** k-medias coincide sólo en 71 % con los grupos reales.
- **Lunas:** k-medias 75 %; corte en 2 con enlace simple 100 %, completo 77 %.
- **Mezcla gaussiana:** el punto dudoso tiene probabilidades 0.53 y 0.47.
- **Dendrograma (enlace completo):** 2–4 a 0.58; 3 a 1.06; 5–6 a 1.06; 7 a 1.22;
  8–9 a 2.62; 1 a 2.87; {5,6,7}–{8,9} a 3.49; raíz a 6.81. Cortes: 5 → K = 2;
  3.2 → 3; 2.7 → 4; 1.15 → 6.
- **Enlaces entre los dos grupos de tres:** completo 4.48, simple 2.24,
  promedio 3.38, centroide 3.30.

### Video 3

- **Bola/cubo:** 2D 78.5 %; 3D 52.4 %; 10D 0.25 %. **Cáscara del 5 %:** 2D 9.8 %, 50D 92.3 %, 100D 99.4 %.
- **Contraste (d_max − d_min)/d_min:** 82.0 (p = 2) → 0.12 (p = 1000).
- **PCA 2D:** sólo x₁ conserva 3.10 de 4.68 (66 %); PC1 a 33.9°, λ₁ = 4.33 (92.7 %), λ₂ = 0.34;
  φ₁ = (0.83, 0.56); correlación original 0.83 → 0 en los puntajes.
- **PCA 3D:** 54.4 % + 43.7 % + 1.9 %; dos componentes conservan 98.1 %; d = (10.2, 9.2, 1.9).
- **Seis materias:** PVE 60 %, 24 %; acumulada con dos, 84.5 %. PC1 ≈ 0.4 en todas;
  PC2 positiva en ciencias y negativa en humanidades.
- **Estatura (m) y peso (kg):** var 0.0078 contra 56.3; φ₁ sin escalar (0.007, 1.000);
  estandarizado (0.71, 0.71).
- **UMAP en la recta A–E, k = 3:** ρ_A = 1, σ_A = 2.27; pesos 1, 0.414, 0.171.

## Errores frecuentes que conviene provocar

- «No supervisado = clasificar sin etiquetas»: los grupos no son clases; no hay
  respuesta correcta guardada.
- «La euclidiana al cuadrado es una distancia más fuerte»: viola la triangular;
  k-medias la usa porque mide varianza.
- «J más bajo = mejor K»: J siempre baja con K; se busca el codo.
- «Si k-medias convergió, encontró el mejor agrupamiento»: puede ser un mínimo local.
- «En el dendrograma, las hojas contiguas se parecen»: sólo la altura de fusión mide.
- «Estandarizar es neutral»: cambia pesos; en k-medias y PCA cambia el resultado.
- «PCA encuentra los grupos»: maximiza varianza, no separación; los grupos pueden
  quedar encimados si la varianza está en otra dirección.
- «En UMAP, los grupos lejanos son más distintos»: UMAP sólo conserva vecindarios.

## Retos y ticket

**Reto del video 1 (en parejas, 90 s):** canastas → Jaccard; reseñas → coseno;
sensores correlacionados → Mahalanobis; clientes mixtos → Gower con pesos.

**Ticket de salida (final del video 3):**

1. Da una similitud que no sea métrica. ¿Qué axioma falla?
2. ¿Por qué el J de k-medias nunca sube, pero puede quedarse alto?
3. ¿Qué pasa con la primera componente si una variable está en metros y otra en kilómetros?
4. ¿Por qué no se leen las distancias entre grupos en un mapa de UMAP?

## Notas sobre las animaciones

- El inicio de Lloyd en E49 se eligió a propósito malo (tres centroides juntos)
  para que se vean varias iteraciones; con k-means++ converge más rápido.
- El desenrollado de UMAP muestra el **objetivo** (la hoja plana que conserva el
  grafo), no la salida de una corrida concreta de `umap-learn`.
- Los giros 3D (E33, E37, E57, E74, E85, E95) son estados en bucle: avanzan con `→`.
