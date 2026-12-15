# Detección de anomalías · Manim Slides

Clase de Diego Villalba para **Almacenes y Minería de Datos**, Facultad de
Ciencias, UNAM. Acompaña al capítulo
[Detección de anomalías](../../../unidades/clustering/7-6-deteccion-anomalias.qmd)
y usa la misma identidad que «Clasificadores lineales»: fondo carbón, tinta
crema, DejaVu Sans, números en LaTeX, logo blanco sin recuadro, narración y
notas por estado desde `narracion.json`.

Pregunta guía: **¿raro respecto a qué?** Son 44 estados en un solo video.

## Entregas

- [HTML autónomo offline](../../../docs/lectures/_output/07-no-supervisado/07-06-deteccion-anomalias-manim/index.html), con animaciones y notas (tecla `S`).
- [Pauta para el aula](guion-docente.md), supuestos y respuestas del ejercicio.
- [Guion de grabación](guion-youtube.md), generado por `sincronizar_guion.py`.

El HTML no tiene voz: la narración está en las notas del presentador.

## Contenido

| Estados | Acto | Contenido |
|---|---|---|
| 01–10 | Motivación | Portada, objetivos, definición, motores de avión y $p(\mathbf{x}) < \varepsilon$, aplicaciones, tipos (puntual, contextual, colectiva), escenarios, anomalías contra clasificación y **por qué es difícil** |
| 11–22 | Sensor | z y Tukey no ven la lectura 10; gaussiana por variable y modelo de producto (ve más rara la lectura 1); gaussiana multivariada; producto contra multivariada; Mahalanobis con umbral χ²; enmascaramiento (2.76 → 12.17), cálculo a mano y pasos C del MCD |
| 23–25 | Evaluación | 10 000 + 20 motores, entrenamiento/validación/prueba, exactitud contra precisión, exhaustividad y F1, rasgos no gaussianos y análisis de errores |
| 26–34 | Local y aislamiento | Distancia al 2.º vecino, alcanzabilidad, lrd, LOF = 3.21; Isolation Forest: un árbol, profundidad promedio y $s = 2^{-\mathbb{E}[h]/c(n)}$ |
| 35–40 | Series de tiempo | Vista global (sólo ve el pico), valor esperado por hora, residuo robusto (ve la contextual), ventana de residuos (ve la colectiva), ventanas como vectores y recomendaciones |
| 41–44 | Cierre | Guía de elección con costo, ejercicio, solución y resumen |

El contenido de las diapositivas *Anomaly detection* (Andrew Ng) se integró en
E04–E06, E09, E13–E18 y E23–E25; el detalle está en
[guion-docente.md](guion-docente.md#origen-del-contenido).

## Organización del código

`presentacion.py` ensambla seis actos. `sections/data.py` calcula todas las
cifras; `validar_calculos.py` las contrasta con SciPy y scikit-learn (incluida
una nueva simulación de 20 000 árboles de aislamiento). `sections/theme.py` y
`sections/base.py` vienen de «Clasificadores lineales»; `sections/plot.py`
contiene ejes, puntos y elipses de Mahalanobis. Colores: azul + círculo =
normal; rojo + rombo = anomalía; turquesa = densidad; morado = covarianza;
naranja = vecinos/LOF; rosa = Isolation Forest y ventanas; crema = umbral.

## Entorno y compilación

Desde la raíz del repositorio, si hace falta:

```bash
uv venv --python python3 .venv-manim
uv pip install --python .venv-manim/bin/python -r lectures/07-no-supervisado/07-06-deteccion-anomalias-manim/requirements.txt
```

Desde esta carpeta:

```bash
python3 validar_calculos.py
```

```bash
../../../.venv-manim/bin/manim-slides render -ql presentacion.py DeteccionAnomalias
```

Para iterar sobre un acto: `ANO_PARTS=4 ../../../.venv-manim/bin/manim-slides render -ql presentacion.py DeteccionAnomalias`.

Entrega Full HD y exportación:

```bash
../../../.venv-manim/bin/manim-slides render --resolution 1920,1080 --fps 30 --max-inflight-encoders 4 presentacion.py DeteccionAnomalias
```

```bash
../../../.venv-manim/bin/manim-slides convert --folder slides --offline --one-file -ccontrols=true -cprogress=true -cslide_number=true -chash=true DeteccionAnomalias ../../../docs/lectures/_output/07-no-supervisado/07-06-deteccion-anomalias-manim/index.html
```

```bash
../../../.venv-manim/bin/python verificar_entrega.py && ../../../.venv-manim/bin/python sincronizar_guion.py
```
