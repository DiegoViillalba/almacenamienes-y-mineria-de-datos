# Árboles y bosques · serie de dos videos

Clase de Diego Villalba para **Almacenes y Minería de Datos**, Facultad de Ciencias, UNAM.
Sigue el hilo argumental de la lección 6 de CME 250 (Stanford, *Decision Trees and Random
Forests*) y lo complementa con una introducción a XGBoost. Usa el mismo estilo que
[Clasificadores lineales](../06-08-clasificadores-lineales-manim/): paleta oscura, DejaVu
Sans, variables y números en LaTeX, logo blanco sin recuadro, narración en
`narracion.json` y guion sincronizado con el render. Cada ejemplo tiene una animación, y
los que viven en dos variables más una respuesta se muestran en 3D.

Complementa, sin repetir, a [Árboles de decisión](../06-06-arboles-decision-manim/) (ID3,
C4.5, CART con los ejemplos del libro) y a [Ensambles y XGBoost](../06-07-ensambles-xgboost-manim/).

| Video | Título | Estados | Pregunta guía |
|---|---|---|---|
| 1/2 | Árboles y bosques (1/2): Árboles de decisión: regiones, poda e impureza | 01–33 | ¿Cómo puede una pila de preguntas de sí o no aproximar una función? |
| 2/2 | Árboles y bosques (2/2): Bagging, bosques aleatorios e introducción a XGBoost | 34–63 | Si un árbol es inestable, ¿cómo convertimos muchos árboles inestables en un modelo estable? |

## Entregas

- [HTML autónomo offline](../../../docs/lectures/_output/06-clasificacion/06-10-arboles-bosques-xgboost-manim/index.html) con animaciones y notas (tecla `S`).
- [Guion de grabación para YouTube](guion-youtube.md): narración completa por estado, capítulos y descripciones.
- [Pauta para el aula](guion-docente.md): tiempos, números para el pizarrón y errores frecuentes.
- [Metadatos de verificación](verificacion.json).

El HTML y el MP4 (`media/videos/presentacion/1080p30/ArbolesBosques.mp4`, local e
ignorado) **no tienen voz**: se graba la narración del guion encima del HTML o se
prolongan los fotogramas estables en edición.

## Recorrido y animaciones

| Bloque | Estados | Animación principal | 3D |
|---|---|---|---|
| Mapa de métodos | 03 | el diagrama crece como un árbol; CART en ambas ramas | |
| Regiones | 04–07 | 40 jugadores; cortes que crecen junto con el árbol; un jugador cae por el árbol | |
| Escalones | 08–10 | las regiones suben a una superficie; giro con tallos; el plano lineal se transforma en escalones | ✔ |
| RSS y voracidad | 11–15 | residuos que se encogen; barridos con su curva de RSS; recursión | |
| Límites | 16–19 | molinete imposible; rascacielos del árbol sin freno; candados de paro; XOR | ✔ (17) |
| Poda | 20–23 | α encoge árbol y partición; ruta anidada; validación cruzada de 5 pliegues | |
| Clasificación | 24–31 | moda y proporciones; cortes A y B; Gini; entropía de la moneda; cuerdas; cúpula de tres clases; No/No; árbol contra logística | ✔ (29) |
| Inestabilidad | 32 | tres muestras bootstrap → tres particiones distintas | |
| Bootstrap y bagging | 36–44 | histogramas que se angostan; urna; $(1-1/n)^n$; superficies que se promedian; votación; OOB; importancia | ✔ (40–41) |
| Bosques | 45–52 | matriz de covarianzas; superficie de la varianza sobre $(B,\rho)$; sorteo de variables; curvas de error; MARS | ✔ (47, 52) |
| Boosting y XGBoost | 53–60 | residuos por ronda; superficies que se apilan; Taylor; vértice que encoge λ; cuenco de dos hojas; ganancia y γ | ✔ (55, 59) |
| Cierre | 61–63 | tabla comparativa; ejercicio con tres revelaciones; cinco ideas | |

## Datos y supuestos

- **Jugadores** (sintéticos, inspirados en el ejemplo de salarios de béisbol de ISL):
  años y hits → log salario con tres niveles verdaderos (5.1, 6.0, 6.7) y ruido normal de
  desviación 0.22. Cuarenta en pantalla y 2000 de prueba.
- **Nueve estadísticas**: años y una habilidad latente vista con ruido en hits, carreras,
  bases e impulsadas; tres variables de puro ruido. Sirve para importancia y bosques.
- **Dos mundos** de 120 puntos (frontera recta y frontera en caja) para árbol contra
  logística; los aciertos se miden en 4000 puntos nuevos.
- **Cinco casas** de `capitulo_xgboost.qmd` (las mismas de la clase 06-07) para XGBoost.
- Todos los números en pantalla salen de `sections/data.py` (CART de regresión y
  clasificación, poda, bagging, bosques y boosting en NumPy) y se contrastan en
  `validar_calculos.py` (fuerza bruta, enumeración exhaustiva de podas, simulación y SciPy).
- Los errores son de datos sintéticos; no se afirma superioridad general de un método.

## Organización

```text
presentacion.py            escena ArbolesBosques: diez actos (CLS_PARTS para iterar)
narracion.json             narración y nota del presentador de cada estado E01–E63
sections/
├── data.py                datos, CART en NumPy, poda, CV, bagging, bosques, boosting, XGBoost
├── theme.py base.py plane.py   estilo compartido con 06-08 (copiados sin cambios)
├── surface.py             escenario 3D: escalones, mallas y símplex con algoritmo del pintor
├── widgets.py             plano con escalas libres, diagrama de árbol y color del salario
├── part_series.py         portadas, objetivos y resumen de los dos videos
├── part01_regions.py      03–10      part05_bagging.py   36–44
├── part02_greedy.py       11–19      part06_forest.py    45–52
├── part03_pruning.py      20–23      part07_xgboost.py   53–60
└── part04_classify.py     24–32      part08_close.py     61–63
validar_calculos.py        contraste independiente de los números
sincronizar_guion.py       genera guion-youtube.md desde narracion.json y el manifiesto
verificar_entrega.py       resolución, notas, videos incrustados idénticos y sin CDN
```

## Compilar

Desde esta carpeta (el entorno `.venv-manim` se crea como indica `lectures/MANIM-SLIDES.md`;
se necesita LaTeX para las fórmulas y `ffprobe` para el guion):

```bash
../../../.venv-manim/bin/python validar_calculos.py
../../../.venv-manim/bin/python -m compileall -q presentacion.py sections
```

```bash
# Prueba rápida de algunos actos (no exportar este resultado)
CLS_PARTS=2,3 ../../../.venv-manim/bin/manim-slides render -ql presentacion.py ArbolesBosques
```

```bash
# Entrega Full HD a 30 fps
../../../.venv-manim/bin/manim-slides render --resolution 1920,1080 --fps 30 --max-inflight-encoders 4 presentacion.py ArbolesBosques
```

```bash
../../../.venv-manim/bin/manim-slides convert --folder slides --offline --one-file -ccontrols=true -cprogress=true -cslide_number=true -chash=true '-ctitle=Árboles y bosques · Diego Villalba · UNAM' ArbolesBosques ../../../docs/lectures/_output/06-clasificacion/06-10-arboles-bosques-xgboost-manim/index.html
```

```bash
../../../.venv-manim/bin/python sincronizar_guion.py
../../../.venv-manim/bin/python verificar_entrega.py
```

Después de cambiar la tarjeta de la galería, desde la raíz del repositorio:

```bash
quarto render presentaciones.qmd --to html --no-execute
```

En el HTML: `→` avanza, `←` retrocede, `S` abre notas y `O` la vista general.

## Entrega verificada · 27 de noviembre de 2026

63 estados y 66 cortes (el ejercicio revela tres respuestas), todos con notas, a
1920 × 1080 y 30 fps; MP4 H.264 sin audio de 8 min 46 s de animaciones. HTML autónomo de
unos 57 MiB sin recursos remotos; `verificar_entrega.py` comprobó que sus 66 videos son
idénticos al render. `validar_calculos.py`: 48 comprobaciones correctas. Guion: 5189
palabras; duración estimada con narración de 24:27 (video 1) y 20:54 (video 2).
Se revisaron fotogramas de todos los estados en prueba y en Full HD. No se probó la
navegación interactiva del HTML en un navegador (avance, vista general, ventana de notas).
La galería se renderizó con `--to html --no-execute`; no se usó freeze ni se regeneró el
PDF del libro.
