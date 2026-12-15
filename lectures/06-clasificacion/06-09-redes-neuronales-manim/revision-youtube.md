# Revisión y storyboard para YouTube

Edición del 27 de noviembre de 2026. La clase de una hora (43 estados, notas
escritas en el código) se convierte en una **serie de tres videos** con 80
estados, con el estilo de «Clasificadores lineales» y el contenido de la clase
de referencia *Neural Networks* (S. Wang, CME 250 *Introduction to Machine
Learning*, lecture 8, Stanford, invierno 2019), usada sólo como material de
consulta: ningún ejemplo numérico, figura o texto se copia; todos los ejemplos
son propios y se recalculan en `validar_calculos.py`.

## Cambios de estilo (iguales a la clase 06-08)

- Paleta oscura carbón #14191B con texto crema; azul (Bélgica, círculo) y
  ocre (Países Bajos, cuadrado); crema para fronteras; turquesa, morado, verde,
  terracota y rosa con función estable (ver `sections/theme.py`).
- DejaVu Sans compuesta a 4× y reducida; números sueltos y lo que va entre
  `$…$` en LaTeX (Computer Modern), también en valores que cambian cada cuadro.
- Portadas con logo blanco sin recuadro; cintillo con logo sin recuadro.
- Narración, título y pauta de cada estado en `narracion.json`; `beat(clave)`
  verifica el orden y genera las notas `E## · título`.
- Serie de tres videos con portada, objetivos («Al terminar podrás…»),
  pregunta guía, tira de la serie, pausa «Predice antes de ver» y resumen.
- Guion de YouTube con capítulos y descripciones generado por
  `sincronizar_guion.py`; `verificar_entrega.py` comprueba resolución, notas,
  videos incrustados y ausencia de recursos remotos.
- Corrección técnica: Pango cortaba en dos líneas los textos que no cabían en
  `config.pixel_width` y guardaba ese corte en caché. `_text` crea ahora el SVG
  en un lienzo fijo y amplio, de modo que la prueba rápida y el Full HD
  componen igual.

## Contenido añadido desde la clase de referencia

- **Puente (E03–E04).** Los modelos supervisados como f(x; θ) y la lectura
  «lineal → kernel elegido a mano → φ aprendido»: una red es un clasificador
  lineal sobre características que ella misma aprende.
- **Activaciones (E09).** Derivadas de sigmoide (≤ 0.25), tanh (= 2σ(2z) − 1),
  ReLU (0 o 1) y softplus (σ). Prepara el gradiente que se desvanece (E57).
- **Terminología (E12–E13).** Composición f⁽³⁾(f⁽²⁾(f⁽¹⁾(x))), red hacia
  adelante y MLP; capa oculta, unidad, activación fija, pesos entrenables,
  profundidad (capas con pesos) y ancho.
- **Aproximación universal (E26–E27).** Una capa de ReLU interpola una curva:
  error máximo 0.451, 0.128, 0.033 y 0.0084 con 3, 6, 12 y 24 unidades (cae
  como 1/n²). Enunciado con Cybenko (1989) y Hornik, Stinchcombe y White
  (1989); Leshno et al. (1993) para activaciones no polinomiales. Se
  explicitan las tres limitaciones: existencia, número de unidades y peor caso
  exponencial en la dimensión.
- **Profundidad contra ancho (E28–E29).** Ejemplo de Telgarsky (2016): la
  tienda t(x) = 2ReLU(x) − 4ReLU(x − ½) compuesta k veces tiene 2^k tramos
  con 2k unidades; una capa necesita 2^k − 1. Se cuentan los tramos
  numéricamente.
- **Forma matricial y salidas (E34–E35).** 48 + 272 + 17 = 337; convención
  Wx (con la nota sobre Wᵀx); salida lineal, sigmoide y softmax.
- **Costo (E41).** Cuadrática contra entropía cruzada con salida sigmoide,
  con valores y gradientes respecto a z verificados por diferencias finitas.
- **No convexidad (E42–E43).** Tabla de métodos (cerrada, convexos, voraz, no
  convexo); simetría por permutación de unidades (16!); paisaje 1D con tres
  inicios que llegan a tres mínimos locales distintos (J = 2.44, 0.52, 0.73).
  Se dice «en redes grandes muchos mínimos son casi igual de buenos» como
  observación empírica, no como teorema.
- **Retropropagación por capas y desvanecimiento (E56–E57).** Fórmulas de δ
  con la red mínima como caso escalar; 0.25¹⁰ ≈ 9.5 × 10⁻⁷ como cota del factor
  de activación (las matrices de pesos también influyen; se dice «∝»).
- **Implementación (E58).** PyTorch (`BCEWithLogitsLoss`, `backward`, `step`)
  y scikit-learn (`MLPClassifier`). Código ilustrativo, no ejecutado en el render.
- **CNN (E62–E70).** Dígito 28 × 28 = 784; canales RGB y dos filtros 3 × 3 × 3
  (56 parámetros); tamaño ⌊(n + 2p − f)/s⌋ + 1 con cuatro casos; pooling máximo
  y promedio sobre un mapa propio; LeNet-5 con su traza de dimensiones y
  61 706 parámetros; AlexNet (≈ 60 M), VGG-16 (≈ 138 M), ResNet (152 capas) y
  U-Net; el bloque residual a⁽ˡ⁺²⁾ = ReLU(z⁽ˡ⁺²⁾ + a⁽ˡ⁾).
- **RNN (E71–E76).** Datos secuenciales; recurrencia hₜ = tanh(Uxₜ + Vhₜ₋₁ + b)
  plegada y desplegada; RNN escalar (U = 1, V = 0.5) con
  h = 0.762, 0.363, 0.180, 0.090 y ∂h₄/∂h₁ ≈ 0.10; esquemas uno/muchos; LSTM
  (Hochreiter y Schmidhuber, 1997) con cinta de memoria y tres compuertas.
- **Historia (E77).** Se añadieron 1989 (aproximación universal) y 1997 (LSTM);
  se retiró ViT para no saturar la línea.

## Secuencia de la serie

1. Video 1: f(x; θ) → φ aprendido → neurona → activaciones y pendientes →
   hiperplano → composición y nombres → Baarle → predicción → colapso lineal →
   ReLU (codos, bisagras, enclave, receta, papel) → aproximación universal →
   profundidad contra ancho → resumen.
2. Video 2: arquitectura → matrices → salidas → capa 1 → regiones → frontera →
   representación → costo → no convexidad → predicción → entrenamiento →
   descenso → retropropagación a mano → por capas → desvanecimiento → código →
   resumen.
3. Video 3: aplanar → convolución → canales → tamaño → pooling → pila →
   LeNet-5 → arquitecturas → ResNet → secuencias → RNN → predicción → números →
   esquemas → LSTM → historia → XOR → cierre.

## Supuestos y advertencias

- El mapa de Baarle es estilizado (cuatro enclaves y un contraenclave en
  lugar de 20 y 7); conserva la topología. Las cifras históricas del pueblo se
  citan como dato divulgativo.
- Todas las exactitudes de Baarle son de entrenamiento con 4 000 puntos
  uniformes; no se afirma generalización.
- El número de regiones lineales (100 y 455) se cuenta en una rejilla de
  500 × 350; regiones más pequeñas que una celda podrían no contarse.
- Los parámetros de AlexNet, VGG-16 y ResNet se dan con «≈»: varían según la
  variante y la implementación.
- El teorema de aproximación universal se enuncia para funciones continuas en
  un dominio compacto; no dice nada sobre aprendibilidad ni generalización.

## Pendiente antes de publicar

- Grabar la voz con `guion-youtube.md` y reemplazar los tiempos estimados de
  los capítulos por los reales.
- Probar el HTML en el navegador (avance, retroceso, vista general, notas)
  antes de usarlo en una sesión.
- El PDF del libro no se regeneró: esta entrega no toca capítulos del libro.
