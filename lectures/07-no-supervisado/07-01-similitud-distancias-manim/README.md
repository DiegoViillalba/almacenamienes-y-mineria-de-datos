# Aprendizaje no supervisado · serie de tres videos

Clase de Diego Villalba para **Almacenes y Minería de Datos**, Facultad de
Ciencias, UNAM. Empieza por la similitud y las distancias, y las usa para
agrupar y para reducir la dimensión. Sigue el estilo de
[Clasificadores lineales](../../06-clasificacion/06-08-clasificadores-lineales-manim/):
fondo carbón, DejaVu Sans, números y fórmulas en LaTeX, narración en
`narracion.json`, guion de YouTube generado y entrega verificada.

| Video | Título | Estados | Pregunta guía |
|---|---|---|---|
| 1/3 | Aprendizaje no supervisado (1/3): Similitud y distancias | 01–42 | Sin etiquetas, ¿qué significa que dos casos se parezcan? |
| 2/3 | Aprendizaje no supervisado (2/3): Agrupamiento: k-medias y jerárquico | 43–69 | ¿Cómo encontrar grupos que nadie etiquetó, y cuántos hay? |
| 3/3 | Aprendizaje no supervisado (3/3): Reducción de dimensión: PCA y UMAP | 70–102 | Con cientos de variables, ¿cómo ver los datos sin perder lo importante? |

Cada video abre con portada y objetivos, y cierra con un resumen que enlaza
con el siguiente; el video 3 cierra con el mapa de la unidad y el ticket.

## Entregas

- [HTML autónomo offline](../../../docs/lectures/_output/07-no-supervisado/07-01-similitud-distancias-manim/index.html), con animaciones y notas (tecla `S`).
- [Guion de grabación para YouTube](guion-youtube.md): narración completa de los 102 estados, capítulos y descripciones.
- [Guion docente](guion-docente.md): tres sesiones, respuestas, números clave y errores frecuentes.
- MP4 de animaciones (local, ignorado): `media/videos/presentacion/1080p30/AprendizajeNoSupervisado.mp4`.

El HTML y el MP4 **no tienen voz**: se graba la narración leyendo el guion
mientras se avanza el HTML.

## Contenido

**Video 1 · Similitud y distancias.** Con y sin etiquetas (los mismos puntos);
agrupar filas contra comprimir columnas; por qué no hay respuesta correcta
(K = 2, 3, 4). ¿Quién se parece más a Ana? Medir, tres reglas rotas y los
cuatro axiomas; poda con la triangular; medida, distancia, similitud y
desempeño; núcleo gaussiano; Minkowski y la bola unitaria; escala y
Mahalanobis; coseno en la esfera y proyecciones en 3D; Gower y reto.

**Video 2 · Agrupamiento.** Qué hace bueno a un agrupamiento (J); identidad
pares = 2 × rayos al centroide con cuatro puntos; número de particiones;
Lloyd con regiones de Voronoi y la gráfica de J; por qué J nunca sube (la
media minimiza la suma de cuadrados); mínimos locales con seis inicios;
k-means++; el codo; k-medias en 3D; supuestos de escala y forma (lunas);
mezclas gaussianas (agrupamiento suave). Jerárquico aglomerativo con un
dendrograma que crece a la par del plano; leerlo por la altura; cortarlo;
cuatro enlaces con números; simple contra completo en las lunas; comparación.

**Video 3 · Reducción de dimensión.** Dardos, esfera en el cubo, cáscara y
concentración de distancias (Beyer et al.). PCA: una variable contra una
dirección nueva; la recta que gira y la varianza de su sombra; máxima varianza
= mínimo error (Pitágoras); vector propio de la covarianza; segunda componente
y rotación que descorrelaciona; plano en 3D, giro y aplanado a puntajes; SVD;
cargas de seis materias; gráfico de sedimentación; escala (metros contra
kilos); el límite lineal en el rollo. UMAP: rollo, grafo k-NN, ρ y σ, unión
difusa y dibujo. Cierre y ticket.

### Cobertura de la clase de referencia (CME 250, Lecture 7)

| Tema de la referencia | Estados |
|---|---|
| Métodos de ML: supervisado contra no supervisado | 03–04 |
| Aplicaciones y retos del no supervisado | 05–06 |
| Clustering contra clasificación; tipos de agrupamiento | 04, 58–60 |
| k-medias: objetivo W(C_k), distancia euclidiana al cuadrado | 45–48 |
| Algoritmo, iteraciones y animación | 49–51 |
| J no sube; mínimos locales e inicios | 52–54 |
| Pros y contras de k-medias (escala, forma, elegir K) | 55, 58–59 |
| Otro ejemplo de k-medias (aquí en 3D) | 56–57 |
| Jerárquico, dendrogramas, eje vertical, obtener grupos | 61–65 |
| Algoritmo aglomerativo y enlaces | 62–63, 66 |
| Distinto enlace, distinto dendrograma; pros y contras | 67–68 |
| Reducción de dimensión y maldición de la dimensión | 72–79 |
| PCA: varianza, cargas, optimización, segunda componente | 80–83 |
| PCA con tres grupos en 3D | 84–86 |
| Vectores propios y SVD | 82, 87 |
| ¿Cuántas componentes? (sedimentación) | 89 |
| Centrar y escalar antes de PCA | 90 |

Lo que ya estaba en la clase y no está en la referencia (axiomas, Gower,
Mahalanobis, coseno, UMAP) se conserva. Se añadieron, además, la identidad
pares-centroide, k-means++, el codo, las mezclas gaussianas y el límite
lineal de PCA.

## Organización

- `presentacion.py`: escena `AprendizajeNoSupervisado` (`ThreeDSlide`) con 17 actos.
- `narracion.json`: título, narración y pauta de cada estado. `self.beat("clave")`
  inicia el estado; el número E## es la posición de la clave en este archivo.
- `sections/theme.py`, `sections/base.py`: paleta, tipografía (`safe_text`
  compone números y `$…$` en LaTeX), cintillo, notas y utilidades 3D.
- `sections/data.py` (video 1, mismos números que el capítulo) y
  `sections/data_cluster.py` (videos 2 y 3): todos los cálculos con semillas fijas.
- `sections/plot.py`: paneles 2D, regiones de Voronoi, envolventes y dendrogramas.
- `sections/part_series.py`: portadas, objetivos y resúmenes.
- `sections/part00_intro.py` … `part11_pca.py`: un archivo por acto.
- `validar_calculos.py`: contrasta los números con SciPy.
- `sincronizar_guion.py`: genera `guion-youtube.md` desde la narración y el render.
- `verificar_entrega.py`: resolución, notas, videos incrustados y ausencia de CDN.

Colores con significado fijo: azul = datos, dorado = consulta y foco, turquesa =
distancia y proyecciones, morado = similitud y cargas, naranja = la variación J,
rojo = error o axioma violado, verde = cumple, rosa = alta dimensión y UMAP. Los
grupos usan color **y** forma (círculo, cuadrado, triángulo, rombo).

## Entorno

Desde la raíz del repositorio, si aún no existe `.venv-manim`:

```bash
uv venv --python python3 .venv-manim
uv pip install --python .venv-manim/bin/python -r lectures/07-no-supervisado/07-01-similitud-distancias-manim/requirements.txt
```

Las fórmulas usan LaTeX (MacTeX o TinyTeX); `ffprobe` se usa para el guion.

## Compilar y presentar

Desde esta carpeta:

```bash
# Comprobación numérica independiente y sintaxis
../../../.venv-manim/bin/python validar_calculos.py
../../../.venv-manim/bin/python -m compileall -q presentacion.py sections

# Vista rápida (actos 1–17 de presentacion.py); nunca exportar un render parcial
SIM_PARTS=11,12 ../../../.venv-manim/bin/manim-slides render -ql presentacion.py AprendizajeNoSupervisado

# Entrega 1920 × 1080 a 30 fps (las escenas 3D tardan varios minutos)
../../../.venv-manim/bin/manim-slides render --resolution 1920,1080 --fps 30 --max-inflight-encoders 4 presentacion.py AprendizajeNoSupervisado

# HTML autónomo para la galería
../../../.venv-manim/bin/manim-slides convert --folder slides --offline --one-file -ccontrols=true -cprogress=true -cslide_number=true -chash=true '-ctitle=Aprendizaje no supervisado · Diego Villalba · UNAM' AprendizajeNoSupervisado ../../../docs/lectures/_output/07-no-supervisado/07-01-similitud-distancias-manim/index.html

# Guion y verificación contra el render completo
../../../.venv-manim/bin/python sincronizar_guion.py
../../../.venv-manim/bin/python verificar_entrega.py
```

En el HTML: `→` avanza, `←` retrocede, `S` abre notas y `O` la vista general.
Los giros 3D son estados en bucle: avanzan con `→`.

Después de modificar la tarjeta de la galería, desde la raíz:

```bash
quarto render presentaciones.qmd --to html --no-execute
```
