# Introducción a los clasificadores · edición para video

Clase de Diego Villalba para **Almacenes y Minería de Datos**, Facultad de
Ciencias, UNAM. La pregunta «¿Pagará el préstamo?» y diez clientes de una
financiera conectan atributos, etiqueta, frontera, matriz de confusión, k
vecinos y regresión logística. Es la clase previa a
[Clasificadores lineales](../06-08-clasificadores-lineales-manim/) y usa su
mismo sistema visual, de notas y de verificación.

Un video de **54 estados** (unos 30 minutos narrados, estimados), pensado como
clase completa y como material de aula. Abre con portada y objetivos, plantea
la paradoja del 97 % y cierra con un resumen que enlaza con árboles de decisión.

## Entregas

- [HTML autónomo offline](../../../docs/lectures/_output/06-clasificacion/06-01-intro-clasificadores-manim/index.html), con animaciones y notas.
- [Guion de grabación](guion-youtube.md): narración completa, capítulos y descripción de YouTube (E01–E54).
- [Guion docente](guion-docente.md): uso en clase de 60 minutos y cálculos de referencia.
- MP4 de animaciones (local, ignorado): `media/videos/presentacion/1080p30/IntroClasificadores.mp4`.
- [Revisión editorial](revision-youtube.md) y [metadatos de verificación](verificacion.json).

**El HTML y el MP4 no tienen voz.** El HTML permite mantener un fotograma
mientras se explica; para montar un video, grabar la narración y prolongar los
estados estables en edición, o capturar el HTML mientras se habla.

## Estilo (igual que 06-08)

- `sections/theme.py`: fondo carbón #14191B, texto crema, DejaVu Sans compuesta
  a 4× (y recompuesta si Pango partiría la línea); números y variables en LaTeX
  (`$…$` dentro de `safe_text`). Círculo azul = paga; cuadrado ocre = no paga
  (positivo); rombo crema = consulta; violeta = puntaje; verde salvia =
  probabilidad; terracota = error; turquesa = distancias.
- Portada con título alineado a la izquierda, logo blanco sin recuadro y motivo
  de los diez clientes; objetivos con pregunta guía; resumen final
  (`sections/part00_frame.py`).
- `narracion.json` es la fuente del texto hablado, la pauta del presentador y la
  pauta de aula (`aula`). Cada `self.beat("clave")` abre un estado; las claves de
  video se numeran E01–E54 en el orden del archivo. Las entradas `solo_aula` sólo
  existen en `IntroClasificadoresClase`.

## Plots en 3D

`sections/space3d.py` proyecta el plano ingreso × deuda con azimut y elevación
(orden por profundidad). En vista cenital coincide punto a punto con el plano 2D,
así que la cámara inclina la misma gráfica sin cortes:

| Estados | Escena |
|---|---|
| E25–E26 | **Cono de distancia**: altura = distancia a B. Un plano horizontal lo corta y su sombra es el círculo de k-NN; los tallos bajo el corte son los vecinos. |
| E42 | **Puntaje como plano**: z = b + w₁x₁ + w₂x₂ es un plano inclinado; la frontera es donde cruza el piso. |
| E43 | **La sigmoide dobla el plano** en una lámina en S; sus curvas de nivel 0.1 y 0.9 se proyectan como bandas paralelas. |
| E46 | **Paisaje de la log-loss** sobre los dos pesos (intercepto fijo en su óptimo) con el camino del descenso de gradiente, sincronizado con la recta que se mueve en el plano. |

## Entorno

Desde la raíz, si hace falta:

```bash
uv venv --python python3 .venv-manim
uv pip install --python .venv-manim/bin/python -r lectures/06-clasificacion/06-01-intro-clasificadores-manim/requirements.txt
```

Manim 0.21.0 y Manim Slides 5.6.0 (fijados). Las fórmulas necesitan LaTeX;
`ffprobe` sincroniza el guion; SciPy contrasta los cálculos.

## Compilar

Desde esta carpeta:

```bash
# Comprobación numérica independiente y sintaxis
../../../.venv-manim/bin/python validar_calculos.py
../../../.venv-manim/bin/python -m compileall -q presentacion.py sections

# Prueba visual (o un acto: CLS_PARTS=3,4 …; nunca exportar un render parcial)
../../../.venv-manim/bin/manim-slides render -ql --max-inflight-encoders 4 presentacion.py IntroClasificadores

# Entrega Full HD a 30 fps
../../../.venv-manim/bin/manim-slides render --resolution 1920,1080 --fps 30 --max-inflight-encoders 4 presentacion.py IntroClasificadores

# HTML de un solo archivo, sin recursos remotos
../../../.venv-manim/bin/manim-slides convert --folder slides --offline --one-file -ccontrols=true -cprogress=true -cslide_number=true -chash=true '-ctitle=Introducción a los clasificadores · Diego Villalba · UNAM' IntroClasificadores ../../../docs/lectures/_output/06-clasificacion/06-01-intro-clasificadores-manim/index.html

# Guion y verificación contra el render completo
../../../.venv-manim/bin/python sincronizar_guion.py
../../../.venv-manim/bin/python verificar_entrega.py
```

Los estados 3D se redibujan cuadro a cuadro: el render Full HD tarda bastante
más que el de las clases planas. La versión de aula se compila igual con
`IntroClasificadoresClase`.

En el HTML: `→` avanza, `←` retrocede, `S` abre notas y `O` la vista general.

## Entrega verificada · 27 de noviembre de 2026

54 estados y 54 notas a 1920 × 1080 y 30 fps; MP4 H.264 sin audio (4 min 55 s de
animaciones). El HTML autónomo pesa unos 33 MiB, no tiene recursos remotos y
`verificar_entrega.py` comprobó que sus 54 videos son idénticos a los del render.
`validar_calculos.py` pasó sus 32 comprobaciones. El guion tiene 3 146 palabras
(unos 28 minutos estimados de narración). Se revisaron todos los fotogramas
finales y cuadros intermedios de los estados 3D, y se probó la navegación y las
notas en navegador. No se modificó la galería (la ruta del HTML no cambió), no se
usó freeze ni se regeneró el PDF del libro.
