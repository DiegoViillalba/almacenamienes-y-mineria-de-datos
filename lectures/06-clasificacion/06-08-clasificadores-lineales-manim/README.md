# Clasificadores lineales · edición para video

Clase específica de Diego Villalba para **Almacenes y Minería de Datos**,
Facultad de Ciencias, UNAM. La pregunta «Dos rectas aciertan. ¿Cuál elegir?»
conecta geometría, perceptrón, mínimos cuadrados, Fisher, logística, softmax y
kernels. Es una clase posterior a la introducción «¿Pagará el préstamo?».

Es una **serie de tres videos** de unos 27–37 minutos cada uno (estimados; el 2 es el más denso y puede partirse en el estado 80), pensados como clase
completa (al estilo de un curso universitario en video) y como material de apoyo
para el aula. Los cálculos y derivaciones se reparten en **142 estados**, cada
uno con una sola operación nueva. En aula, con discusión y actividades, conviene
usar un video por sesión.

| Video | Título | Estados | Pregunta guía |
|---|---|---|---|
| 1/3 | Clasificadores lineales (1/3): Fronteras de decisión, perceptrón y mínimos cuadrados | 01–46 | ¿Cómo elegimos la mejor recta, y por qué la pérdida cuadrática se queda corta para clasificar? |
| 2/3 | Clasificadores lineales (2/3): Regresión logística, descenso de gradiente y SVM | 47–100 | ¿Qué pérdida sí sirve para clasificar, y cómo se optimiza en la práctica? |
| 3/3 | Clasificadores lineales (3/3): Clasificación multiclase, softmax y kernels | 101–142 | ¿Cómo pasamos de 2 clases a K, y qué hacemos cuando una recta no alcanza? |

Cada video abre con portada y objetivos («Al terminar podrás…») y cierra con un
resumen que enlaza con el siguiente; el video 3 cierra con las cinco ideas y el
ejercicio. El video 2 incluye una pausa «Predice antes de ver» antes de comparar
la parábola con la sigmoide. Los títulos, objetivos y preguntas guía se editan en
`sections/part_series.py`; capítulos y descripciones de YouTube (borrador, con
tiempos estimados) salen de `sincronizar_guion.py`. La duración estimada de cada
video está en [guion-youtube.md](guion-youtube.md).

## Entregas

- [HTML autónomo offline](../../../docs/lectures/_output/06-clasificacion/06-08-clasificadores-lineales-manim/index.html), con animaciones y notas.
- [Guion de grabación](guion-youtube.md), narración completa, notas y correspondencia E01–E142.
- [MP4 de animaciones](media/videos/presentacion/1080p30/ClasificadoresLineales.mp4), 1920 × 1080 y 30 fps.
- [Pauta para el aula](guion-docente.md).
- [Revisión editorial y supuestos](revision-youtube.md).

**El HTML y el MP4 no tienen voz. No son un video narrado terminado.** El HTML
permite mantener un fotograma mientras se explica; el MP4 conserva sólo las
animaciones y pausas breves. Para montar un video, grabar la narración y
prolongar los estados estables en edición, o capturar el HTML mientras se habla.
El MP4 es un artefacto local ignorado; el HTML final se versiona.

## Contenido y supuestos

1. Geometría: mismo conjunto de puntos, giros de w, desplazamientos de b,
   distancia con signo y perceptrón. Hiperplano con w≠0 y desempate declarado.
2. Marco: aprender es minimizar una pérdida empírica sobre una clase de
   hipótesis. Pérdida esperada (D desconocida) frente a empírica; 0–1 y
   cuadrática sobre los seis estudiantes (2/6 y 3.2/6); sesgo absorbido.
3. MCO: seis estudiantes, SSE 6→3.2, sumas manuales, ajuste (−1.4,0.4) y
   ecuaciones normales; forma matricial (‖Xw−y‖²), gradiente deducido línea
   por línea, convexidad y lectura como máxima verosimilitud con ruido normal.
   Inversa con rango completo; QR/SVD en implementación.
4. Fisher: sombras y J 4.22→5.64; S_W definida positiva. La dirección no fija
   el umbral; punto medio con previas/costos iguales e interpretación LDA con
   gaussianas de covarianza común.
5. Logística: puntaje, sigmoide y sus propiedades, pérdida con y=±1, descenso de
   gradiente y tamaño de paso, **parábola (1 paso, η=1/curvatura) contra
   sigmoide (12, 15 y 36 pasos desde w₀=−3, 2 y 6, con η=1/L_máx)**, mini-lotes
   y SGD, gradiente por dato, Newton y su límite lejos del mínimo. Convexidad,
   existencia, unicidad y convergencia se distinguen explícitamente. En los
   lejanos se usa pérdida promedio más λ||w||²/2, λ=0.01, sin penalizar b.
   La sigmoide como log-odds lineales (gaussianas de covarianza común).
6. Perceptrón como pérdida bisagra y su subgradiente; SVM: margen 1/‖w‖,
   problema convexo (con plano de pesos sin sesgo para dibujarlo), margen
   blando (λ=0.01 y λ=4 en un ejemplo) y SGD (Pegasos).
7. Receta general: pérdida de datos + regularización; L2 como decaimiento de
   pesos y L1 como esparsidad (ejemplo con pérdida isótropa).
8. Varias variables: niveles paralelos, proyección sobre w, plano y softmax.
   Sólo los empates entre puntajes máximos forman frontera activa.
9. Softmax: de puntajes a probabilidades, vínculo con la sigmoide, entropía
   cruzada, gradiente y actualización, perceptrón y SVM multiclase,
   bisagra contra entropía cruzada y los trucos (restar el máximo, temperatura).
10. Características y kernels: (x,x²), anillo, producto cuadrático 25 y campanas
    RBF. El último ejemplo es kernel ridge con λ=0.3 y sin intercepto, con objetivo
    ||y−Kα||²+λαᵀKα; no representa entrenamiento de una SVM.
11. Comparación (ahora con la SVM) y ejercicio con revelación individual de P, Q y R.

## Cobertura de la clase de referencia (lec03)

La edición incorpora el contenido y la línea argumental de la clase *Linear
Classifiers* (CS 444, S. Gupta; diapositivas de L. Lazebnik, con material de
Y. Liang y Stanford 231n): marco de pérdida empírica → regresión lineal →
logística → perceptrón → SVM → receta general (regularización) → softmax y
multiclase → interpretación probabilística y trucos de softmax. Cada tema de
ese guion tiene su correspondencia aquí, con las fórmulas y un ejemplo
numérico propio (los seis estudiantes casi siempre):

| Tema de la clase de referencia | Estados |
|---|---|
| Marco de aprendizaje; vecino más cercano contra lineal | 14–17 |
| Pérdida esperada y empírica, pérdidas 0–1 y cuadrática | 18–21 |
| Sesgo absorbido; 0–1 no se optimiza directamente (surrogate) | 22–23 |
| Regresión lineal: forma matricial, gradiente, ecuaciones normales, convexidad | 29–36 |
| MCO como máxima verosimilitud; ¿tiene sentido para clasificar? | 37–38 |
| Problema de la regresión lineal con puntos lejanos | 39–40 |
| Logística: sigmoide, sus propiedades, escalar w | 49–51, 54–56 |
| Pérdida logística (con y = ±1) | 52–53, 57–58 |
| Sin fórmula cerrada; descenso de gradiente, el gradiente, tamaño de paso | 59–63 |
| **Parábola: un paso; sigmoide: pasos según el inicio** | 65–67 (y el paisaje 2D 68–70) |
| Mini-lotes y SGD; derivación del gradiente; qué actualiza cada dato | 71–75 |
| Datos separables: la logística no converge | 76 |
| Interpretación de la sigmoide: posteriores, log-odds, gaussianas | 79–80 |
| Perceptrón: bisagra, subgradiente, regla de actualización | 10–12, 81–85 |
| SVM: margen, problema convexo, margen blando, SGD (Pegasos) | 86–93 |
| Receta general; regularización L2 (decaimiento) y L1 (esparsidad) | 94–99 |
| Softmax, softmax y sigmoide, entropía cruzada, gradiente | 109–114 |
| Perceptrón y SVM multiclase; bisagra contra entropía cruzada | 115–120 |
| Trucos de softmax: desbordamiento y temperatura | 121–124 |

Lo que ya estaba en la clase y no está en la de referencia (Fisher/LDA, regiones
softmax, kernels y el ejercicio) se conserva. La clase de referencia presenta
la regresión lineal como un punto de partida débil; aquí se mantiene ese
orden, pero con los mismos seis estudiantes de principio a fin.

Los aciertos son de entrenamiento. No se afirma robustez general frente a
atípicos ni superioridad de generalización. Cambiar umbrales, escalas o
regularización requiere validación independiente de la prueba final.

## Organización

`presentacion.py` ensambla trece actos (once de contenido y dos transiciones entre videos); `part_series.py` contiene portadas, objetivos, resúmenes y la pausa «Predice»; los de contenido nuevo viven en `part_erm.py` (marco), `part_ols_math.py` (MCO con matrices y verosimilitud), `part_logmath.py` (sigmoide, descenso, parábola contra sigmoide, SGD), `part_margin.py` (bisagra y SVM), `part_recipe.py` (regularización) y `part_softmax.py` (softmax formal). Todas las cifras de esos actos salen de `sections/data_extra.py` y se contrastan en `validar_calculos.py`. `sections/data.py` calcula los
números; `sections/plane.py` contiene geometría y capas; `sections/theme.py`
usa una paleta oscura inspirada en las infografías de tinta sobre crema: fondo
carbón #14191B, texto crema, círculos azules (periwinkle), cuadrados ocre, pesos
violeta, frontera crema y verde salvia para probabilidades. La terracota marca
el error y el énfasis; turquesa representa proyecciones; rosa, características
y tercera clase (con triángulos). La tipografía es DejaVu Sans y `safe_text`
compone el texto a 4× y lo reduce para evitar espaciado irregular entre letras.
La portada y el cintillo usan el logo blanco institucional sin recuadro.

`narracion.json` es la fuente de texto hablado y notas del presentador. Cada
`self.beat("NN")` señala el comienzo del estado E NN; la pausa anterior tiene
0.4 segundos de fotograma estable. `sincronizar_guion.py` comprueba el orden
contra el manifiesto y genera el Markdown con tiempos del MP4 sin voz.
`verificar_entrega.py` verifica resolución, streams, notas, autonomía del HTML
y que cada video incrustado sea idéntico al segmento renderizado.

## Entorno reproducible

Desde la raíz, si hace falta:

```bash
uv venv --python python3 .venv-manim
uv pip install --python .venv-manim/bin/python -r lectures/06-clasificacion/06-08-clasificadores-lineales-manim/requirements.txt
```

Las versiones están fijadas: Manim 0.21.0 y Manim Slides 5.6.0. Las fórmulas
necesitan LaTeX; no se requiere Qt para utilizar el HTML. `ffprobe` se usa para
sincronizar el guion. SciPy permite contrastar los cálculos independientemente.

## Compilar

Desde esta carpeta:

```bash
# Comprobación numérica independiente y sintaxis
../../../.venv-manim/bin/python validar_calculos.py
../../../.venv-manim/bin/python -m compileall -q presentacion.py sections

# Prueba visual
../../../.venv-manim/bin/manim-slides render -ql --max-inflight-encoders 4 presentacion.py ClasificadoresLineales

# Iteración parcial (actos 1–13 de presentacion.py); nunca exportar este resultado como entrega
CLS_PARTS=4,5 ../../../.venv-manim/bin/manim-slides render -ql presentacion.py ClasificadoresLineales

# Entrega Full HD explícita a 30 fps, sin CLS_PARTS
../../../.venv-manim/bin/manim-slides render --resolution 1920,1080 --fps 30 --max-inflight-encoders 4 presentacion.py ClasificadoresLineales

# Exportación de un solo archivo, sin recursos remotos
../../../.venv-manim/bin/manim-slides convert --folder slides --offline --one-file -ccontrols=true -cprogress=true -cslide_number=true -chash=true '-ctitle=Clasificadores lineales · Diego Villalba · UNAM' ClasificadoresLineales ../../../docs/lectures/_output/06-clasificacion/06-08-clasificadores-lineales-manim/index.html

# Generar y verificar el guion contra el render completo
../../../.venv-manim/bin/python sincronizar_guion.py
../../../.venv-manim/bin/python verificar_entrega.py
```

La conversión puede necesitar red para descargar e incrustar Reveal.js; el
resultado no necesita conexión. En el HTML, `→` avanza, `←` retrocede, `S` abre
notas y `O` muestra la vista general. Las notas contienen narración y pauta.

Después de modificar la tarjeta de la galería, desde la raíz:

```bash
quarto render presentaciones.qmd --to html --no-execute
```

No ejecutar ese comando sin `--to html`: podría limpiar recursos publicados y
compilar el PDF. Esta entrega no requiere el PDF del libro.

## Verificación

`validar_calculos.py` contrasta MCO con SVD, logística con BFGS y comprueba las
actualizaciones del perceptrón, Fisher, rayos de softmax, matriz kernel y
resultados del ejercicio; para los actos añadidos verifica además los gradientes por
diferencias finitas, la parábola de un paso y los 12/15/36 pasos de la logística, el SVM
duro y blando con otro optimizador (KKT), las formas cerradas de L1 y L2 y los gradientes de softmax. La inspección visual cubre todos los estados y
muestras intermedias de las transformaciones importantes, primero en prueba y
después en Full HD. El registro de la entrega está en `revision-youtube.md`.


## Entrega verificada · 23 de noviembre de 2026 (serie de tres videos, 142 estados)

142 estados y 142 notas a 1920 × 1080, 30 fps nominales; MP4 H.264 sin audio
(14 min 12 s de animaciones). El HTML autónomo pesa unos 73 MiB.
`verificar_entrega.py` comprobó que los bytes de sus 142 videos coinciden con los
del render, que las notas contienen la narración completa y que no hay recursos
remotos; `validar_calculos.py` contrastó todos los cálculos. El guion tiene
10 777 palabras sincronizadas con E01–E142; duración estimada de lectura:
30 min (video 1), 37 min (video 2) y 27 min (video 3).

Se agregaron siete estados: portada y objetivos de los videos 2 y 3, resumen de
los videos 1 y 2, y la pausa «Predice» del video 2 (los estados 01 y 02 se
reescribieron como portada y objetivos del video 1). Se revisaron sus fotogramas
a Full HD. No se repitió la prueba interactiva en navegador (avance, vista
general, ventana de notas): conviene hacerla antes de usar el HTML en una sesión.
Los IDs E## posteriores al 45 cambiaron respecto de la entrega de 135 estados.

La galería se renderizó sin ejecutar capítulos (`--to html --no-execute`). No se
usó freeze ni se regeneró el PDF del libro. La [revisión](revision-youtube.md) y
[metadatos de verificación](verificacion.json) documentan el alcance y las
comprobaciones.
