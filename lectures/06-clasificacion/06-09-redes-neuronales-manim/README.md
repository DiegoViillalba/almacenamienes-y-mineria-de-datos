# Redes neuronales · serie de tres videos

Clase de Diego Villalba para **Almacenes y Minería de Datos**, Facultad de
Ciencias, UNAM. Continúa la serie «Clasificadores lineales» con el mismo estilo
(paleta oscura carbón y crema, DejaVu Sans con números y variables en LaTeX,
portada con logo sin recuadro, narración centralizada y guion de YouTube
generado). El hilo conductor es el mapa de **Baarle**: Baarle-Hertog (Bélgica)
hecho de enclaves dentro de Baarle-Nassau (Países Bajos), con un contraenclave.
Ninguna recta separa esa frontera; una red ReLU sí.

Es una **serie de tres videos** (≈ 22, 19 y 17 min de narración estimada; más con pausas y discusión en aula) pensada como
clase completa al estilo de un curso universitario en video y como material de
aula. Son **80 estados**, cada uno con narración y pauta del presentador.

| Video | Título | Estados | Pregunta guía |
|---|---|---|---|
| 1/3 | Redes neuronales (1/3): De la neurona a la red: activaciones, capas y aproximación universal | 01–30 | Ninguna recta separa Baarle. ¿Qué le falta a un clasificador lineal? |
| 2/3 | Redes neuronales (2/3): Aprender una red: salidas, pérdidas y retropropagación | 31–59 | ¿De dónde salen los 337 números de la red y cómo se calcula su gradiente? |
| 3/3 | Redes neuronales (3/3): Redes convolucionales y recurrentes | 60–80 | Si la entrada es una foto o una frase, ¿qué estructura debe respetar la red? |

Cada video abre con portada y objetivos («Al terminar podrás…»), tiene una
pausa «Predice antes de ver» y cierra con un resumen que enlaza con el
siguiente; el video 3 cierra con el ejercicio XOR y las seis ideas de la serie.

## Entregas

- [HTML autónomo offline](../../../docs/lectures/_output/06-clasificacion/06-09-redes-neuronales-manim/index.html), con animaciones y notas (`S`).
- [Guion de grabación para YouTube](guion-youtube.md): narración completa, capítulos, descripciones y correspondencia E01–E80.
- [Pauta para el aula](guion-docente.md): tiempos, números, respuestas y errores frecuentes.
- [Revisión editorial y supuestos](revision-youtube.md).
- MP4 de animaciones (local, ignorado): `media/videos/presentacion/1080p30/RedesNeuronales.mp4`.

**El HTML y el MP4 no tienen voz.** Para un video narrado, grabar la voz con el
guion y prolongar los estados estables en edición, o capturar el HTML mientras
se habla.

## Contenido

**Video 1.** Puente desde los modelos supervisados (lineal, logística, SVM con
kernel, árbol: todos aprenden una f(x; θ)) y la idea central: una red es un
clasificador lineal sobre características φ(x) que ella misma aprende. Neurona
biológica y artificial, un cálculo a mano (z = 1.25), cuatro activaciones y sus
derivadas (σ′ ≤ 0.25, tanh = 2σ(2z) − 1, ReLU′ ∈ {0, 1}, softplus′ = σ), el
hiperplano, la terminología de una red hacia adelante (composición, capas
ocultas, unidades, profundidad, ancho), Baarle, el colapso de las capas
lineales (75.2 %), ReLU como bisagra (escalón, enclave, receta, papel doblado),
aproximación universal (n ReLU interpolan una curva; error 0.45 → 0.0084) y
profundidad contra ancho (la sierra: 2k unidades contra 2^k − 1).

**Video 2.** La red 2 → 16 → 16 → 1 en forma matricial (48 + 272 + 17 = 337),
funciones de salida (lineal, sigmoide, softmax con 2, 1, −1 → 0.705, 0.259,
0.035), la red de Baarle por dentro (16 rectas, 100 → 455 regiones, 99.8 %,
representación interna), funciones de costo (cuadrática contra entropía
cruzada y sus gradientes), no convexidad (tabla de métodos, simetría 16!,
paisaje con tres inicios), entrenamiento época por época, descenso por
gradiente, retropropagación a mano (L: 0.826 → 0.028) y por capas (δ), gradiente
que se desvanece (0.25¹⁰ ≈ 9.5 × 10⁻⁷) e implementación en PyTorch y scikit-learn.

**Video 3.** Aplanar contra convolucionar (784 y 150 528 entradas; 150 millones
de pesos contra 1 728), convolución que detecta un borde, canales y varios
filtros (6×6×3 → 4×4×2, 56 parámetros), tamaño de salida ⌊(n + 2p − f)/s⌋ + 1,
pooling máximo y promedio, la pila de una CNN, LeNet-5 (61 706 parámetros),
AlexNet, VGG, ResNet (atajo residual) y U-Net; datos secuenciales, RNN
desplegada, memoria que se desvanece (0.762 → 0.090), esquemas uno/muchos,
LSTM, historia 1958–2017, ejercicio XOR y cierre.

El mapa es **estilizado**: cuatro enclaves y un contraenclave en lugar de los
20 y 7 reales, con la misma topología. Los porcentajes son de entrenamiento.

### Cobertura del material complementario (CME 250, lecture 8)

La serie incorpora el contenido de *Neural Networks* (S. Wang, CME 250,
Stanford, 2019), con ejemplos numéricos propios:

| Tema de la clase de referencia | Estados |
|---|---|
| Métodos supervisados como f(x); lineal → kernels → redes aprenden el kernel | 03–04 |
| Red hacia adelante, composición f⁽³⁾(f⁽²⁾(f⁽¹⁾(x))), MLP | 12 |
| Capas ocultas, unidades, profundidad, ancho, activaciones | 13 |
| Red lineal de una capa contra red no lineal de tres capas | 18–19 |
| Teorema de aproximación universal; peor caso exponencial | 26–27 |
| Más profundo en vez de más ancho | 28–29 |
| Transformaciones lineales y no lineales; sigmoide, tanh, ReLU (softplus) | 08–09 |
| Funciones de salida: lineal, sigmoide, softmax | 35 |
| Arquitectura h⁽¹⁾ = ReLU(W⁽¹⁾x + b⁽¹⁾)… | 33–34 |
| Aprendizaje por gradiente; convexidad; mínimos locales | 42–43, 51 |
| Funciones de costo (MSE y máxima verosimilitud) | 41 |
| Retropropagación | 52–56 |
| Imágenes como entrada; capas convolucionales; filtros; canales RGB | 62–65, 67 |
| Pooling máximo y promedio | 66 |
| LeNet-5, AlexNet, VGG-16, ResNet, U-Net | 68–70 |
| Datos secuenciales, RNN, desplegado, uno/muchos, LSTM | 71–76 |
| Bibliotecas (scikit-learn, PyTorch) y código | 58 |

Lo que ya estaba y no está en la referencia (Baarle, regiones lineales,
representación aprendida, papel doblado, XOR) se conserva.

## Organización

```text
presentacion.py            ensambla los 14 actos (11 de contenido y 3 de portadas/resúmenes)
narracion.json             título, narración y pauta de cada estado (fuente única de las notas)
sections/
├── theme.py               paleta, DejaVu + LaTeX (safe_text, numeral), pill, card, table, code_block
├── base.py                beat(clave) = pausa + notas desde narracion.json; cintillo; encabezados
├── part_series.py         portadas, objetivos, resúmenes y pausas «Predice» (títulos editables aquí)
├── data.py                neurona, escalón, enclave, mapa de Baarle, entrenamiento NumPy, backprop, convolución
├── data_extra.py          números de los actos añadidos (aproximación universal, sierra, costos, CNN, RNN)
├── baarle_mlp.json        pesos entrenados (se regeneran si se borra)
├── viz.py                 MapView: mapa, rásteres, rectas y contornos
├── part_bridge.py         modelos supervisados, φ aprendido, terminología
├── part01_neuron.py       neurona, activaciones y derivadas, hiperplano
├── part02_baarle.py       Baarle, logística, colapso lineal
├── part03_relu.py         ReLU: escalón, bisagras, enclave, receta, papel doblado
├── part_uat.py            aproximación universal, profundidad contra ancho
├── part04_network.py      arquitectura, capa 1, regiones, frontera, representación
├── part_learn.py          forma matricial, salidas, costo, convexidad, backprop por capas, desvanecimiento, código
├── part05_training.py     entrenamiento, descenso, retropropagación a mano
├── part06_cnn.py          aplanar, convolución, pila CNN, historia
├── part_cnn2.py           canales, tamaño, pooling, LeNet-5, arquitecturas, ResNet
├── part_rnn.py            secuencias, RNN, números, tipos, LSTM
└── part07_close.py        XOR y cierre
```

- **Cambiar un texto hablado o una nota:** `narracion.json`. Las claves siguen el
  orden de la presentación; `beat()` comprueba ese orden en un render completo.
- **Cambiar un número:** `sections/data.py` o `sections/data_extra.py`, y
  después `validar_calculos.py`.
- **Cambiar títulos u objetivos de un video:** `sections/part_series.py` y la
  lista `VIDEOS` de `sincronizar_guion.py` (el script comprueba que coincidan).

## Entorno

Desde la raíz, si hace falta:

```bash
uv venv --python python3 .venv-manim
uv pip install --python .venv-manim/bin/python -r lectures/06-clasificacion/06-09-redes-neuronales-manim/requirements.txt
```

Manim 0.21.0 y Manim Slides 5.6.0 (fijados). Se necesita LaTeX; SciPy para
`validar_calculos.py` y `ffprobe` para sincronizar el guion. No hace falta Qt
ni PyTorch: la red se entrena en NumPy.

## Compilar

Desde esta carpeta:

```bash
# Comprobación numérica independiente y sintaxis
../../../.venv-manim/bin/python validar_calculos.py
../../../.venv-manim/bin/python -m compileall -q presentacion.py sections

# Prueba visual rápida (854 × 480)
../../../.venv-manim/bin/manim-slides render -ql --max-inflight-encoders 4 presentacion.py RedesNeuronales

# Iteración parcial (actos 1–14 de presentacion.py); nunca exportar este resultado
CLS_PARTS=9,10 ../../../.venv-manim/bin/manim-slides render -ql presentacion.py RedesNeuronales

# Entrega Full HD explícita a 30 fps, sin CLS_PARTS
../../../.venv-manim/bin/manim-slides render --resolution 1920,1080 --fps 30 --max-inflight-encoders 4 presentacion.py RedesNeuronales

# HTML de un solo archivo, sin recursos remotos
../../../.venv-manim/bin/manim-slides convert --folder slides --offline --one-file -ccontrols=true -cprogress=true -cslide_number=true -chash=true '-ctitle=Redes neuronales · Diego Villalba · UNAM' RedesNeuronales ../../../docs/lectures/_output/06-clasificacion/06-09-redes-neuronales-manim/index.html

# Guion de YouTube y verificación de la entrega
../../../.venv-manim/bin/python sincronizar_guion.py
../../../.venv-manim/bin/python verificar_entrega.py
```

La conversión puede necesitar red para incrustar Reveal.js; el resultado no.
En el HTML, `→` avanza, `←` retrocede, `S` abre notas y `O` la vista general.

Después de modificar la tarjeta de la galería, desde la raíz:

```bash
quarto render presentaciones.qmd --to html --no-execute
```

Nunca sin `--to html`: compilaría el PDF del libro y limpiaría recursos publicados.

Nota: no usar pausas de un solo fotograma (`self.wait(0.1)` a 15 fps); rompen
la concatenación de Manim Slides. `beat()` ya deja 0.4 s estables antes de cada corte.

## Entrega verificada · 27 de noviembre de 2026

80 estados y 80 notas a 1920 × 1080, 30 fps; MP4 H.264 sin audio (8 min 30 s de
animaciones). HTML autónomo de unos 59 MiB. `verificar_entrega.py` comprobó que
los 80 videos incrustados son idénticos al render, que las notas contienen la
narración y que no hay recursos remotos; `validar_calculos.py` recalculó todos
los números. Guion: 6 517 palabras; duración estimada de lectura 21:55,
18:34 y 16:30. Se revisaron los fotogramas finales de los 80 estados en Full HD.
No se probó la navegación interactiva en el navegador ni se regeneró el PDF del libro.
