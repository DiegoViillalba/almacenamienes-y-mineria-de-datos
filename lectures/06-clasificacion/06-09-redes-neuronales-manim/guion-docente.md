# Guion docente · Redes neuronales (serie de tres videos)

Público: ya vio clasificadores lineales (logística, descenso de gradiente,
softmax, kernels), árboles y ensambles. Cada video sirve como una sesión de
clase de unos 50–60 minutos con discusión, o como video de 25–35 minutos. La
narración completa y la pauta de cada estado están en `narracion.json` y en
[guion-youtube.md](guion-youtube.md); aquí va lo que el docente necesita tener
a mano en el aula.

## Sesión 1 · De la neurona a la red (E01–E30)

| Estados | Idea que debe quedar | Pregunta para el grupo |
|---|---|---|
| 01–02 | Portada, objetivos, pregunta guía | ¿Qué usaron hoy que tenga una red? |
| 03–04 | Todos los modelos son f(x; θ); la red aprende φ(x) | ¿Qué tienen en común las cuatro fórmulas? |
| 05–07 | Recibe, pondera, suma, activa; z = 1.25 | ¿Cuánto vale z? |
| 08–09 | ReLU es lineal a trozos; σ′ ≤ 0.25 se apaga en los extremos | ¿Qué activación conserva el gradiente? |
| 10–11 | Una neurona = una frontera recta | ¿Qué hace b? ¿Y w? |
| 12–13 | Composición, capas ocultas, unidad, profundidad, ancho | ¿Cuál es la profundidad? ¿Y el ancho? |
| 14–16 | Baarle; la mejor recta acierta 75.2 % | ¿Cuántas rectas hacen falta? |
| 17–19 | Predice; lineal ∘ lineal = lineal | ¿Mejora con más capas lineales? |
| 20–25 | Codos, escalón, bisagras, enclave, receta, papel doblado | ¿Por qué se recortan las esquinas? |
| 26–27 | Aproximación universal y sus letras chicas | ¿El teorema dice cómo entrenar? |
| 28–29 | Profundidad: 2k unidades contra 2^k − 1 | ¿Cuántos dientes con tres capas? |
| 30 | Resumen | — |

## Sesión 2 · Aprender una red (E31–E59)

| Estados | Idea que debe quedar | Pregunta para el grupo |
|---|---|---|
| 31–32 | Portada, objetivos | — |
| 33–35 | 48 + 272 + 17 = 337; salida lineal, sigmoide o softmax | ¿Qué salida para predecir un precio? |
| 36–40 | 16 rectas, 100 → 455 regiones, 99.8 %, representación | ¿Qué rectas siguen un borde? |
| 41 | Entropía cruzada empuja con ŷ − y | ¿Por qué no usar cuadrática con sigmoide? |
| 42–43 | No convexo: simetrías 16!, tres inicios, tres valles | ¿Cuál de las dos redes permutadas es «el» mínimo? |
| 44–50 | Predice; primero el sur, luego enclaves, al final el hueco | ¿Qué apareció ahora? |
| 51 | w ← w − η ∂L/∂w | ¿Qué pasa con η enorme? |
| 52–55 | Hacia adelante y hacia atrás con números | ¿Subir w sube o baja L? |
| 56–57 | δ por capas; 0.25¹⁰ ≈ 10⁻⁶ | ¿Qué capas aprenden menos? |
| 58 | PyTorch: adelante, backward, paso | ¿Dónde está la sigmoide? |
| 59 | Resumen | — |

## Sesión 3 · Redes convolucionales y recurrentes (E60–E80)

| Estados | Idea que debe quedar | Pregunta para el grupo |
|---|---|---|
| 60–61 | Portada, objetivos | ¿Qué datos tienen estructura espacial o temporal? |
| 62–63 | Aplanar destruye la vecindad; un filtro compartido | ¿Qué se pierde al aplanar? |
| 64–65 | Filtros 3 × 3 × 3; 56 pesos; ⌊(n + 2p − f)/s⌋ + 1 | ¿Cambian los pesos con una imagen más grande? |
| 66 | Pooling máximo y promedio | Calcula un bloque |
| 67–70 | Bordes → partes → objetos; LeNet-5; arquitecturas; ResNet | ¿Dónde están casi todos los pesos de LeNet? |
| 71–76 | Secuencias, RNN desplegada, memoria que se borra, LSTM | ¿Cuánto queda del primer dato? |
| 77 | Historia 1958–2017 | ¿En qué video apareció cada idea? |
| 78–80 | XOR con dos ReLU y cierre | Completar la tabla |

## Números de la serie (verificados con `validar_calculos.py`)

**Neurona.** x = (2, 1, 3), w = (0.5, −1, 0.25), b = 0.5:
z = 1 − 1 + 0.75 + 0.5 = **1.25**; ReLU(z) = 1.25; σ(z) = 0.777.

**Activaciones.** σ′ = σ(1 − σ) ≤ 0.25; tanh z = 2σ(2z) − 1, tanh′ ≤ 1;
ReLU′ ∈ {0, 1}; softplus = log(1 + e^z), softplus′ = σ.

**Escalón 1D.** ReLU(x−3) − ReLU(x−4) − ReLU(x−6) + ReLU(x−7) > 0.5 en **[3.5, 6.5]**.

**Enclave cuadrado** [3, 7] × [2, 5]: s = 1 − 2[ReLU(3−x) + ReLU(x−7) +
ReLU(2−y) + ReLU(y−5)]; la frontera s = 0 queda a 0.5 unidades de cada lado.

**Baarle (estilizado, entrenamiento).** Siempre «Países Bajos» 65.5 %;
logística 75.2 %; red lineal 2-16-16-1 75.2 %; red ReLU 2-16-16-1 99.8 %
(337 parámetros). Regiones lineales: 100 con la capa 1 y 455 con las dos.
Entrenamiento (Adam, η = 0.01): época 0 → 59.8 %, 25 → 78.8 %, 100 → 84.2 %,
400 → 97.2 %, 1 500 → 99.2 %, 6 000 → 99.8 %; pérdida 0.667 → 0.008.

**Aproximación universal.** g(x) = 0.55 sen(2.1x) + 0.22x + 0.35 en [0, 4];
n ReLU equiespaciadas: error máximo 0.451 (3), 0.128 (6), 0.033 (12), 0.0084 (24).

**Sierra.** t(x) = 2ReLU(x) − 4ReLU(x − ½); t compuesta k veces: 2^k tramos con
2k unidades; con una capa hacen falta 2^k − 1 (k = 10: 20 contra 1 023).

**Softmax.** z = (2, 1, −1) → e^z = (7.389, 2.718, 0.368), suma 10.475 →
(0.705, 0.259, 0.035).

**Costos (y = 1, ŷ = σ(z)).** ŷ = 0.9: cuadrática 0.01, entropía 0.105;
ŷ = 0.1: 0.81 y 2.303. Gradientes respecto a z: cuadrática −0.018 y −0.162;
entropía −0.1 y −0.9.

**No convexidad.** 16! = 20 922 789 888 000 permutaciones equivalentes por capa;
(16!)² ≈ 4.4 × 10²⁶. Paisaje J(θ) = 0.12(θ + 0.3)² + 0.55 cos 2θ + 0.9 con
η = 0.6 desde −3.6, −0.4 y 3.4: mínimos con J = 2.44, 0.52 y 0.73.

**Retropropagación** (x = 2, y = 1, w = 0.5, b = −0.5, v = 1.5, c = −1, η = 0.5):
adelante z = 0.5, a = 0.5, s = −0.25, ŷ = 0.438, L = 0.826; atrás
∂L/∂s = −0.562, ∂L/∂v = −0.281, ∂L/∂a = ∂L/∂z = −0.843, ∂L/∂w = −1.687;
paso w = 1.343, b = −0.078, v = 1.641, c = −0.719 → ŷ = 0.972, L = 0.028.

**Desvanecimiento.** 0.25¹⁰ ≈ 9.5 × 10⁻⁷.

**Convoluciones.** Imagen 6 × 6 con borde vertical y filtro (−1, 0, 1): mapa
4 × 4 con columnas 0, 3, 3, 0. Densa sobre 224 × 224 × 3 con 1 000 neuronas:
150 528 000 pesos; 64 filtros 3 × 3 × 3: 1 728. Dos filtros 3 × 3 × 3 sobre
6 × 6 × 3: salida 4 × 4 × 2 y 56 parámetros. Tamaños: (6, 3, 0, 1) → 4;
(32, 5, 0, 1) → 28; (32, 5, 2, 1) → 32; (227, 11, 0, 4) → 55.
Pooling de [[3,1,2,4],[7,5,0,6],[2,8,1,3],[4,0,9,5]]: máximo 7, 6, 8, 9;
promedio 4, 3, 3.5, 4.5.

**LeNet-5.** 32×32×1 → 28×28×6 (156) → 14×14×6 → 10×10×16 (2 416) → 5×5×16 →
120 (48 120) → 84 (10 164) → 10 (850). Total 61 706.

**RNN escalar.** h_t = tanh(x_t + 0.5 h_{t−1}), x = (1, 0, 0, 0):
h = 0.762, 0.363, 0.180, 0.090; ∂h₄/∂h₁ ≈ 0.10; 0.5¹⁰ ≈ 0.001, 0.5²⁰ ≈ 9.5 × 10⁻⁷.

**XOR.** h₁ = ReLU(x₁ + x₂), h₂ = ReLU(x₁ + x₂ − 1), ŷ = h₁ − 2h₂:
(0,0) → 0; (0,1) → 1; (1,0) → 1; (1,1) → 2 − 2 = 0.

## Errores frecuentes

- **«Más capas = más poder» sin activación.** E17–E19 lo desmienten con álgebra
  y con un experimento.
- **Contar la capa de entrada en la profundidad.** La profundidad cuenta capas
  con pesos.
- **Confundir la recta de una neurona con la frontera de la red.** Las rectas
  de la capa 1 son candidatas; la frontera final se arma con trozos de ellas y
  de los pliegues de la capa 2.
- **Leer el teorema de aproximación universal como garantía de entrenamiento.**
  Asegura que la red existe; no que el descenso de gradiente la encuentre ni
  cuántas unidades hacen falta.
- **Cuadrática con salida sigmoide para clasificar.** Cuando la red se
  equivoca mucho, el gradiente casi desaparece; la entropía cruzada no.
- **Signo del gradiente.** ∂L/∂w < 0 significa que *subir* w baja la pérdida;
  el paso es w − η·(negativo), así que w sube.
- **ReLU muerta.** Si z < 0 para todos los datos, la derivada es 0 y esa
  neurona deja de aprender.
- **Pensar que la CNN no tiene hiperplanos.** La última capa es densa: separa
  con hiperplanos en el espacio de rasgos aprendido.
- **Creer que una RNN tiene pesos distintos en cada paso.** U, V y W son los
  mismos en todo el despliegue.

## Datos de Baarle para contar

- Baarle-Hertog (Bélgica) se compone de 24 parcelas: la principal (Zondereigen),
  20 enclaves dentro de Países Bajos y otras parcelas en la frontera.
- Dentro de los enclaves belgas hay 7 contraenclaves neerlandeses (y uno más
  cerca de Zondereigen).
- La frontera cruza casas y comercios; la nacionalidad de una casa la decide su
  puerta principal.

## Respuestas del ticket de salida

1. Porque la composición de funciones lineales es lineal: la red completa
   equivale a una sola neurona, y un semiplano no puede tener varias piezas ni
   huecos.
2. Tres: una por lado (un «y» de tres semiplanos), más la neurona de salida que
   suma y compara con un umbral.
