# Guion de grabación · Redes neuronales

Serie de **tres videos** para YouTube y para clase · Diego Villalba · Facultad de Ciencias, UNAM.

**80 estados**, con narración completa y notas generadas desde `narracion.json`.
El orden se verifica contra `slides/RedesNeuronales.json`. Las notas del HTML
contienen este mismo texto y las indicaciones del presentador. Los títulos,
objetivos y preguntas guía de cada video viven en `sections/part_series.py`.

| Video | Título de YouTube | Estados | Duración estimada |
|---|---|---|---|
| 1/3 | **Redes neuronales (1/3): De la neurona a la red: activaciones, capas y aproximación universal** | 01–30 | 21:55 |
| 2/3 | **Redes neuronales (2/3): Aprender una red: salidas, pérdidas y retropropagación** | 31–59 | 18:34 |
| 3/3 | **Redes neuronales (3/3): Redes convolucionales y recurrentes** | 60–80 | 16:30 |

Cada video se puede ver por separado: abre con portada y objetivos, y cierra
con un resumen que enlaza con el siguiente (el video 3 cierra con el ejercicio
XOR y las seis ideas de la serie). Cada video tiene una pausa «Predice antes de
ver». El texto hablado completo contiene 6517 palabras.

**Tiempos estimados**: cada estado dura lo mayor entre su animación y su narración
a 120 palabras por minuto (más dos segundos de transición). Son una guía para el
ensayo y para armar los capítulos; **reemplázalos por los reales tras grabar**.

## Preparar la grabación

- Abrir el HTML, usar `S` para notas y grabar únicamente la presentación.
- Grabar cada video por separado: empezar en su portada y terminar en su resumen.
- Avanzar al estado indicado, dejar que termine la construcción y explicar
  su fotograma estable. Durante las transformaciones, acompañar el objeto que cambia.
- En las pausas «Predice» dejar 3–20 segundos; no insertar minutos de silencio.
- Si se usa el MP4 en un editor, prolongar sus fotogramas estables hasta cubrir
  la narración. El archivo sólo contiene animaciones, sin pista de voz ni música.
- Mantener libres los gráficos y la columna derecha al colocar cámara o subtítulos.

## Video 1/3 · Redes neuronales (1/3): De la neurona a la red: activaciones, capas y aproximación universal

**Pregunta guía:** Ninguna recta separa Baarle. ¿Qué le falta a un clasificador lineal para lograrlo?

**Estados:** 01–30 · **duración estimada:** 21:55

### Capítulos (estimados; pegar en la descripción tras grabar)

```text
0:00 Portada y objetivos
1:16 De los modelos lineales a las redes
3:14 La neurona
5:20 Funciones de activación
7:12 Una neurona es un hiperplano
8:28 Capas, profundidad y ancho
10:20 Baarle: una frontera imposible
12:12 Capas lineales: lineal ∘ lineal = lineal
14:12 ReLU: doblar el plano
17:50 Aproximación universal
19:32 Profundidad contra ancho
21:09 Resumen
```

### Descripción de YouTube (borrador)

```text
Redes neuronales (1/3): De la neurona a la red: activaciones, capas y aproximación universal

Qué aprenderás en este video:
• Calcular la salida de una neurona y leerla como un hiperplano
• Nombrar capas, unidades, profundidad y ancho de una red hacia adelante
• Demostrar que sin activación cualquier red profunda es lineal
• Explicar cómo ReLU dobla el plano y por qué la profundidad multiplica regiones

Pregunta guía: Ninguna recta separa Baarle. ¿Qué le falta a un clasificador lineal para lograrlo?

Necesitas: el video de clasificadores lineales: el puntaje wᵀx + b y la sigmoide.

Capítulos:
0:00 Portada y objetivos
1:16 De los modelos lineales a las redes
3:14 La neurona
5:20 Funciones de activación
7:12 Una neurona es un hiperplano
8:28 Capas, profundidad y ancho
10:20 Baarle: una frontera imposible
12:12 Capas lineales: lineal ∘ lineal = lineal
14:12 ReLU: doblar el plano
17:50 Aproximación universal
19:32 Profundidad contra ancho
21:09 Resumen

Lecturas: Goodfellow, Bengio y Courville, Deep Learning, cap. 6 (redes hacia adelante); Bishop, Pattern Recognition and Machine Learning, cap. 5; S. Wang, CME 250 Lecture 8 «Neural Networks» (Stanford, 2019).

Almacenes y Minería de Datos · Facultad de Ciencias, UNAM.
```

## Video 2/3 · Redes neuronales (2/3): Aprender una red: salidas, pérdidas y retropropagación

**Pregunta guía:** ¿De dónde salen los 337 números de la red, y cómo se calcula el gradiente de cada uno?

**Estados:** 31–59 · **duración estimada:** 18:34

### Capítulos (estimados; pegar en la descripción tras grabar)

```text
0:00 Portada y objetivos
0:56 La red en forma matricial
2:34 Funciones de salida
3:20 La red de Baarle por dentro
5:28 Representación aprendida
6:12 Funciones de costo
7:17 No convexidad
9:01 Entrenamiento época por época
11:00 Descenso por gradiente
11:48 Retropropagación a mano
14:45 Retropropagación por capas
16:03 Gradiente que se desvanece
16:57 PyTorch y scikit-learn
17:46 Resumen
```

### Descripción de YouTube (borrador)

```text
Redes neuronales (2/3): Aprender una red: salidas, pérdidas y retropropagación

Qué aprenderás en este video:
• Escribir una red en forma matricial y contar sus parámetros
• Elegir la salida y la pérdida: lineal, sigmoide o softmax
• Calcular a mano un paso hacia adelante y uno hacia atrás
• Reconocer la no convexidad y el gradiente que se desvanece

Pregunta guía: ¿De dónde salen los 337 números de la red, y cómo se calcula el gradiente de cada uno?

Necesitas: el video 1/3 y el descenso de gradiente de clasificadores lineales.

Capítulos:
0:00 Portada y objetivos
0:56 La red en forma matricial
2:34 Funciones de salida
3:20 La red de Baarle por dentro
5:28 Representación aprendida
6:12 Funciones de costo
7:17 No convexidad
9:01 Entrenamiento época por época
11:00 Descenso por gradiente
11:48 Retropropagación a mano
14:45 Retropropagación por capas
16:03 Gradiente que se desvanece
16:57 PyTorch y scikit-learn
17:46 Resumen

Lecturas: Goodfellow et al., caps. 6.2–6.5 (salidas, costos y retropropagación) y 8 (optimización); Nielsen, Neural Networks and Deep Learning, caps. 2 y 5; CME 250 Lecture 8.

Almacenes y Minería de Datos · Facultad de Ciencias, UNAM.
```

## Video 3/3 · Redes neuronales (3/3): Redes convolucionales y recurrentes

**Pregunta guía:** Si la entrada es una foto o una frase, ¿qué estructura debe respetar la red?

**Estados:** 60–80 · **duración estimada:** 16:30

### Capítulos (estimados; pegar en la descripción tras grabar)

```text
0:00 Portada y objetivos
0:51 Imágenes como entrada
1:42 Convolución
2:33 Canales, filtros y tamaño de salida
4:14 Pooling
5:02 La pila de una CNN
5:43 LeNet-5
6:40 AlexNet, VGG, ResNet y U-Net
8:34 Datos secuenciales
9:08 Redes recurrentes
11:58 LSTM
13:08 Historia breve
13:56 Ejercicio: XOR
15:32 Cierre de la serie
```

### Descripción de YouTube (borrador)

```text
Redes neuronales (3/3): Redes convolucionales y recurrentes

Qué aprenderás en este video:
• Calcular una convolución, el tamaño de su salida y su pooling
• Contar los pesos de una CNN y compararlos con una red densa
• Seguir las dimensiones de LeNet-5 y la idea de ResNet
• Desplegar una red recurrente en el tiempo y explicar por qué existe la LSTM

Pregunta guía: Si la entrada es una foto o una frase, ¿qué estructura debe respetar la red?

Necesitas: los videos 1/3 y 2/3: capas, ReLU y retropropagación.

Capítulos:
0:00 Portada y objetivos
0:51 Imágenes como entrada
1:42 Convolución
2:33 Canales, filtros y tamaño de salida
4:14 Pooling
5:02 La pila de una CNN
5:43 LeNet-5
6:40 AlexNet, VGG, ResNet y U-Net
8:34 Datos secuenciales
9:08 Redes recurrentes
11:58 LSTM
13:08 Historia breve
13:56 Ejercicio: XOR
15:32 Cierre de la serie

Lecturas: Goodfellow et al., caps. 9 (redes convolucionales) y 10 (modelos secuenciales); notas de Stanford CS231n; C. Olah, «Understanding LSTM Networks» (2015); CME 250 Lecture 8.

Almacenes y Minería de Datos · Facultad de Ciencias, UNAM.
```

## Narración por estado

### Video 1/3

#### E01 · Redes neuronales (1/3)

**Inicio estimado:** 0:00 del video 1. **Animación (MP4 sin voz):** 1.2 s. **Pausa del HTML:** 1.

Hola, soy Diego Villalba, de la Facultad de Ciencias de la UNAM. Este es el primer video de tres sobre redes neuronales. Hoy vamos de una sola neurona a una red completa: activaciones, capas y el teorema de aproximación universal. Los tres videos forman una clase completa, pero cada uno puede verse por separado.

**Presentador:** Portada. Saluda, di el título con la numeración 1/3 y pregunta al grupo quién usó hoy algo que funcione con una red neuronal: el filtro de fotos, el traductor o el desbloqueo facial.

#### E02 · Objetivos del video 1

**Inicio estimado:** 0:29 del video 1. **Animación (MP4 sin voz):** 5.2 s. **Pausa del HTML:** 2.

Al terminar este video podrás calcular la salida de una neurona y leerla como un hiperplano; nombrar las partes de una red: capas, unidades, profundidad y ancho; demostrar que, sin función de activación, cualquier red profunda es lineal; y explicar cómo ReLU dobla el plano y por qué la profundidad multiplica las regiones. La pregunta guía es esta: ninguna recta separa el pueblo de Baarle. ¿Qué le falta a un clasificador lineal para lograrlo? Necesitas lo que vimos en clasificadores lineales: el puntaje w transpuesta x más b y la sigmoide.

**Presentador:** Lee la pregunta guía en voz alta y déjala abierta. Señala la tira de la serie: este es el video 1 de 3.

#### E03 · Todos los modelos aprenden una f

**Inicio estimado:** 1:16 del video 1. **Animación (MP4 sin voz):** 5.8 s. **Pausa del HTML:** 3.

Empecemos donde nos quedamos. En aprendizaje supervisado buscamos una función que asocie una entrada x con una salida y. La regresión lineal propone una suma ponderada de las variables; la logística pasa esa misma suma por una sigmoide; una máquina de soporte vectorial con kernel suma comparaciones K entre x y los vectores de soporte; un árbol asigna una constante a cada región rectangular. Una red neuronal es otra forma de escribir f: una composición de funciones, f tres de f dos de f uno de x. En todos los casos hay una función verdadera f estrella que no conocemos, tenemos datos x i, y i, y elegimos los parámetros theta para que f se parezca a f estrella.

**Presentador:** Recorre las cuatro fórmulas de arriba abajo y pide que digan qué tienen en común (todas son f de x con parámetros). Revela la fila de la red como «una más de la familia».

#### E04 · ¿Quién elige las características?

**Inicio estimado:** 2:18 del video 1. **Animación (MP4 sin voz):** 4.9 s. **Pausa del HTML:** 4.

Comparemos tres formas de clasificar. El modelo lineal usa x tal cual: es fácil de ajustar, interpretable y de baja varianza, pero sólo traza fronteras rectas, es decir, tiene sesgo alto. Con un kernel transformamos primero x en características phi de x y luego separamos con un hiperplano; la frontera se curva, pero alguien tuvo que elegir el kernel a mano. Una red neuronal hace lo mismo con una diferencia crucial: las capas ocultas aprenden phi de x a partir de los datos. Por eso podemos leer una red como un clasificador lineal sobre características que ella misma construye. Esa frase es el hilo de toda la serie.

**Presentador:** Pregunta antes de revelar la tercera fila: si el kernel curva la frontera, ¿qué ganaríamos si phi se aprendiera? Subraya la frase final; volverá en la representación interna del video 2.

#### E05 · La neurona biológica, en caricatura

**Inicio estimado:** 3:14 del video 1. **Animación (MP4 sin voz):** 9.5 s. **Pausa del HTML:** 5.

La palabra neuronal viene de una inspiración muy libre en el sistema nervioso. En caricatura, una neurona recibe señales de otras por las dendritas; algunas conexiones son fuertes, otras débiles y otras inhibidoras. El cuerpo celular acumula esas señales y, si superan un umbral, dispara un pulso por el axón. No vamos a hacer biología: sólo nos quedamos con tres verbos. Recibe, pondera y decide.

**Presentador:** Acompaña los pulsos que viajan al cuerpo y el disparo por el axón. Aclara que las redes artificiales no son un modelo fiel del cerebro.

#### E06 · La neurona artificial

**Inicio estimado:** 3:48 del video 1. **Animación (MP4 sin voz):** 7.6 s. **Pausa del HTML:** 6.

La neurona artificial traduce esos tres verbos a cuentas. Cada entrada x i se multiplica por su peso w i, que juega el papel de la fuerza de la sinapsis y puede ser negativo. Se suma todo y se agrega un sesgo b, que es el umbral movido al otro lado de la desigualdad. El resultado es el puntaje z, igual a w punto x más b. Después, z pasa por una función de activación f, que decide cuánto dispara la neurona. Si f es la sigmoide, esta neurona es exactamente una regresión logística.

**Presentador:** Señala, en orden, entradas, pesos, suma, sesgo y activación. Pregunta: si f es la sigmoide, ¿qué modelo conocido es esta neurona?

#### E07 · Una neurona con números

**Inicio estimado:** 4:38 del video 1. **Animación (MP4 sin voz):** 4.4 s. **Pausa del HTML:** 7.

Pongamos números. Las entradas son dos, uno y tres; los pesos, 0.5, menos uno y 0.25; el sesgo, 0.5. Antes de seguir, calcula z. Queda 0.5 por dos, que es uno; menos uno por uno, menos uno; más 0.25 por tres, 0.75; más el sesgo 0.5. En total, z igual a 1.25. Con ReLU, el máximo entre cero y z, la salida es 1.25. Con la sigmoide, la salida es 0.78. Fíjate en el peso negativo: la segunda entrada resta, inhibe.

**Presentador:** Da diez segundos para calcular z antes de revelar. Señala el peso negativo en rojo: es la sinapsis inhibidora.

#### E08 · Cuatro funciones de activación

**Inicio estimado:** 5:20 del video 1. **Animación (MP4 sin voz):** 4.8 s. **Pausa del HTML:** 8.

Estas son las activaciones más comunes. El escalón es el del perceptrón original de 1958: vale cero o uno, y su derivada no sirve para aprender con gradientes. La sigmoide, uno entre uno más e a la menos z, aplasta cualquier número al intervalo de cero a uno. La tangente hiperbólica lo aplasta entre menos uno y uno. Y ReLU, la unidad lineal rectificada, es simplemente el máximo entre cero y z. Es la más sencilla y la más usada hoy, y tiene una propiedad que será la clave de este video: es lineal a trozos. Son dos rectas pegadas en cero.

**Presentador:** Pide que comparen las cuatro formas. Quédate en ReLU: «lineal a trozos» es la frase que hay que recordar.

#### E09 · Las pendientes de las activaciones

**Inicio estimado:** 6:13 del video 1. **Animación (MP4 sin voz):** 6.8 s. **Pausa del HTML:** 9.

Para aprender, la red usará derivadas, así que miremos la pendiente de cada activación, en terracota abajo. La derivada de la sigmoide es sigma por uno menos sigma, y nunca pasa de 0.25. La tangente hiperbólica es una sigmoide reescalada, dos sigma de dos z menos uno; su pendiente llega a uno en el centro. En los extremos, ambas se aplanan y su pendiente es casi cero: cuando una unidad se satura, el gradiente se apaga. La derivada de ReLU es cero o uno: o bloquea o deja pasar intacto. Softplus, el logaritmo de uno más e a la z, es una versión suave de ReLU, y su derivada es justamente la sigmoide.

**Presentador:** Señala los recuadros en los extremos de sigmoide y tanh. Anticipa: este 0.25 explicará en el video 2 por qué las redes profundas con sigmoides aprendían tan mal.

#### E10 · Una neurona es un hiperplano

**Inicio estimado:** 7:12 del video 1. **Animación (MP4 sin voz):** 5.8 s. **Pausa del HTML:** 10.

Ahora la lectura geométrica que usaremos toda la serie. Con dos entradas, z igual a w uno x uno más w dos x dos más b es un plano inclinado, y donde z vale cero hay una recta. El vector w es perpendicular a esa recta y apunta hacia donde z crece. De un lado, z es positivo; del otro, negativo; y el valor absoluto de z entre la norma de w es la distancia a la recta. Una neurona sólo pregunta: ¿de qué lado estás y qué tan lejos?

**Presentador:** Señala w y su perpendicularidad. Es la misma geometría de la clase de clasificadores lineales: recuérdalo explícitamente.

#### E11 · Girar w, deslizar b

**Inicio estimado:** 7:58 del video 1. **Animación (MP4 sin voz):** 6.4 s. **Pausa del HTML:** 11.

Movamos los parámetros. Cambiar w gira la recta; cambiar b la desliza sin girarla. Los puntos cambian de color según el lado en que quedan. Con d entradas ocurre lo mismo en d dimensiones: la frontera es un hiperplano. La conclusión es incómoda: una neurona sola, con cualquier activación, sólo sabe trazar fronteras rectas.

**Presentador:** Mientras gira la recta, pregunta qué parámetro se está moviendo. Remata con la conclusión: una neurona = una frontera recta.

#### E12 · Una red es una composición de funciones

**Inicio estimado:** 8:28 del video 1. **Animación (MP4 sin voz):** 10.7 s. **Pausa del HTML:** 12.

Si una neurona traza una recta, conectemos muchas. Esta es una red hacia adelante. Cada columna es una capa, y cada capa es una función: f uno transforma la entrada x, f dos transforma el resultado de f uno, y f tres produce la salida. La red completa es la composición f tres de f dos de f uno de x. Se llama hacia adelante porque la información fluye en un solo sentido, de x a y gorro, sin ciclos. También se le dice perceptrón multicapa. El objetivo es el mismo de siempre: aproximar la función desconocida f estrella eligiendo bien los parámetros theta.

**Presentador:** Sigue el pulso de izquierda a derecha. Escribe la composición en el pizarrón con paréntesis para que se vea el orden.

#### E13 · Capas, unidades, profundidad y ancho

**Inicio estimado:** 9:22 del video 1. **Animación (MP4 sin voz):** 6.6 s. **Pausa del HTML:** 13.

Pongamos nombres. La primera columna es la capa de entrada: sólo recibe x. La última es la capa de salida: su valor debe parecerse a y. Las de en medio son capas ocultas, porque los datos de entrenamiento no dicen cuánto deben valer; la red tiene que inventarlo. Cada círculo es una unidad, y cada unidad calcula una activación f aplicada a una suma ponderada. La profundidad es el número de capas con pesos, aquí tres. El ancho es el tamaño de la capa más grande, aquí cuatro. Las activaciones se fijan al diseñar la red y no se entrenan; lo que se entrena son las matrices de pesos y los sesgos.

**Presentador:** Pide que identifiquen profundidad y ancho antes de mostrarlos. Error frecuente: contar la capa de entrada en la profundidad.

#### E14 · Baarle, la frontera más rara de Europa

**Inicio estimado:** 10:20 del video 1. **Animación (MP4 sin voz):** 6.0 s. **Pausa del HTML:** 14.

Ahora el ejemplo de este video. Baarle es un pueblo en la frontera entre Bélgica y Países Bajos. Baarle-Nassau es neerlandés y Baarle-Hertog es belga, pero Baarle-Hertog está hecho de veinte enclaves belgas dentro de territorio neerlandés, y dentro de algunos de ellos hay siete contraenclaves neerlandeses. La frontera cruza calles, cafés y hasta casas; la nacionalidad de una casa la decide su puerta principal. Este mapa es estilizado: tiene menos pedazos, pero conserva la rareza que importa. Bélgica está partida en piezas y una de ellas tiene un hueco.

**Presentador:** Cuenta la anécdota de la puerta. Aclara que el mapa es estilizado: misma topología, menos pedazos.

#### E15 · Baarle como problema de clasificación

**Inicio estimado:** 11:06 del video 1. **Animación (MP4 sin voz):** 5.4 s. **Pausa del HTML:** 15.

Lo convertimos en un problema de clasificación. Cada punto es una coordenada x, y, y su etiqueta es el país. Es un clasificador como los de clases pasadas, sólo que con una frontera endiablada. El 65 por ciento del territorio es neerlandés, así que decir siempre Países Bajos ya acierta 65 por ciento. Ese es el piso. Antes de seguir, piensa: ¿cuántas rectas harían falta para separar este mapa?

**Presentador:** Deja la pregunta abierta y anota en el pizarrón dos o tres respuestas del grupo.

#### E16 · Primer intento: una neurona

**Inicio estimado:** 11:43 del video 1. **Animación (MP4 sin voz):** 6.7 s. **Pausa del HTML:** 16.

Primer intento: una sola neurona con sigmoide, es decir, una regresión logística. Entrenada con cuatro mil puntos encuentra la mejor recta posible: corta el sur y acierta 75.2 por ciento. Pero mira los enclaves, marcados en terracota: todos quedan del lado neerlandés. No es un problema de optimización; ninguna recta puede hacerlo mucho mejor.

**Presentador:** Señala los enclaves uno por uno. Insiste: el límite es del modelo, no del algoritmo de ajuste.

#### E17 · Predice: capas sin activación

**Inicio estimado:** 12:12 del video 1. **Animación (MP4 sin voz):** 4.8 s. **Pausa del HTML:** 17.

Pausa para predecir. Apilamos capas: dos entradas, dieciséis unidades, dieciséis unidades y una salida, con 337 parámetros, pero sin función de activación entre ellas. ¿Qué exactitud tendrá en Baarle? Opción A: casi cien por ciento, porque más capas dan más poder. Opción B: la misma que la regresión logística, cerca de 75. Opción C: menos que decir siempre Países Bajos. Pausa el video, piensa veinte segundos y elige.

**Presentador:** Pide votación a mano alzada por A, B o C y anota los conteos. No reveles la respuesta.

#### E18 · Lineal compuesto con lineal es lineal

**Inicio estimado:** 12:48 del video 1. **Animación (MP4 sin voz):** 4.8 s. **Pausa del HTML:** 18.

Hagamos el álgebra. La primera capa calcula h uno igual a W uno x más b uno. La segunda, h dos igual a W dos h uno más b dos. La salida, W tres h dos más b tres. Sustituye una en otra: queda W tres W dos W uno por x, más un vector constante. El producto de las tres matrices es otra matriz W, y la suma de los términos constantes es otro sesgo b prima. Por profunda que sea, una red sin no linealidad es una sola neurona disfrazada.

**Presentador:** Haz la sustitución en el pizarrón paso a paso. Pregunta: ¿cuántas capas habría que agregar para escapar de esto? Respuesta: ninguna cantidad basta.

#### E19 · La prueba: otra recta, 75.2 %

**Inicio estimado:** 13:36 del video 1. **Animación (MP4 sin voz):** 4.4 s. **Pausa del HTML:** 19.

Lo comprobamos con datos. Entrenamos la red lineal profunda, con sus 337 parámetros. Su frontera es otra recta, casi encima de la de la logística, y acierta exactamente lo mismo: 75.2 por ciento. La respuesta correcta era la B. Hay también un argumento topológico: un semiplano es una sola pieza sin huecos, y Bélgica en Baarle tiene cinco piezas y un hueco. Necesitamos una operación que doble el plano.

**Presentador:** Revela la respuesta B y compárala con la votación. Cierra con la frase: necesitamos una no linealidad.

#### E20 · ReLU en una recta: sumar codos

**Inicio estimado:** 14:12 del video 1. **Animación (MP4 sin voz):** 12.8 s. **Pausa del HTML:** 20.

Empecemos en una sola dimensión. Bélgica está en el centro de la recta y Países Bajos a los lados: ningún umbral único los separa. Construyamos una función con ReLU, una a la vez. Cada ReLU agrega un codo en su umbral: más ReLU de x menos tres, menos ReLU de x menos cuatro, menos ReLU de x menos seis y más ReLU de x menos siete. Antes del último término, predice la forma de la suma.

**Presentador:** Pausa antes del cuarto término y pide que dibujen la suma en el aire o en su cuaderno.

#### E21 · Cuatro ReLU forman un intervalo

**Inicio estimado:** 14:52 del video 1. **Animación (MP4 sin voz):** 3.4 s. **Pausa del HTML:** 21.

La suma es un escalón: vale cero fuera de tres y siete, uno entre cuatro y seis, y es una rampa en medio. Con umbral 0.5, la suma supera 0.5 exactamente entre 3.5 y 6.5. Cuatro neuronas ReLU y una suma lograron lo que ninguna recta podía: aislar un intervalo. La función es lineal a trozos, y los codos están donde cada neurona se enciende.

**Presentador:** Señala la franja azul y relaciónala con los cuatro codos.

#### E22 · En el plano, cada ReLU es una bisagra

**Inicio estimado:** 15:27 del video 1. **Animación (MP4 sin voz):** 4.4 s. **Pausa del HTML:** 22.

Pasemos al plano. Una neurona ReLU es una bisagra: vale cero de un lado de su recta y crece linealmente del otro. Aquí hay cuatro, una por cada lado de un cuadrado. Cada una mide qué tanto me salí por este lado. Fíjate en que sus normales apuntan hacia afuera del cuadrado.

**Presentador:** Recorre los cuatro paneles y pide que digan hacia dónde crece cada uno.

#### E23 · Cuatro bisagras forman un enclave

**Inicio estimado:** 15:55 del video 1. **Animación (MP4 sin voz):** 7.3 s. **Pausa del HTML:** 23.

Sumamos las cuatro bisagras, multiplicamos por dos y restamos de uno. Dentro del cuadrado todas valen cero, así que s vale uno: Bélgica. Al salir por cualquier lado, s baja y se vuelve negativa: Países Bajos. Una capa de ReLU más una suma produce un polígono: es un «y» lógico de cuatro semiplanos. Observa que las esquinas quedan recortadas en diagonal. ¿Por qué? Porque ahí se suman dos bisagras a la vez.

**Presentador:** Pregunta por las esquinas antes de explicarlas. La respuesta: en la esquina se encienden dos neuronas y s baja el doble de rápido.

#### E24 · La receta para Baarle

**Inicio estimado:** 16:33 del video 1. **Animación (MP4 sin voz):** 12.6 s. **Pausa del HTML:** 24.

Con eso ya se ve la receta para Baarle. Capa uno: muchas rectas, cada una un semiplano. Capa dos: cada neurona combina algunas y forma un polígono, un enclave. Salida: suma los polígonos belgas y resta el contraenclave. Es una construcción a mano para entender; la red entrenada encontrará la suya, pero con las mismas piezas: rectas, polígonos y uniones con huecos.

**Presentador:** Insiste en que es una construcción didáctica. Las piezas son las mismas que usará la red entrenada del video 2.

#### E25 · La intuición del papel doblado

**Inicio estimado:** 17:06 del video 1. **Animación (MP4 sin voz):** 13.5 s. **Pausa del HTML:** 25.

Otra forma de verlo: cada capa dobla el espacio, como una hoja de papel. El valor absoluto de x es ReLU de x más ReLU de menos x, y dobla la recta en el origen: los puntos de ambos lados quedan encimados. Separar los azules en la recta original exige cuatro cortes. Después de un doblez bastan dos; después de dos dobleces, un solo corte. Un corte en el papel doblado son varios cortes en el original. Por eso la profundidad multiplica las regiones.

**Presentador:** Si puedes, dobla una hoja de verdad y córtala una vez frente al grupo. Pide contar cuántos cortes aparecen al desdoblar.

#### E26 · Sumar ReLU para dibujar cualquier curva

**Inicio estimado:** 17:50 del video 1. **Animación (MP4 sin voz):** 10.6 s. **Pausa del HTML:** 26.

¿Hasta dónde llega esta idea? En verde está una función suave g que queremos imitar. Con n neuronas ReLU podemos escribir una función lineal a trozos: un sesgo más la suma de c k por ReLU de x menos x k. Si ponemos los codos en puntos equiespaciados y elegimos bien los coeficientes, la función pasa por esos puntos de la curva. Con tres ReLU el error máximo es 0.45; con seis, 0.13; con doce, 0.033; con veinticuatro, menos de una centésima. Cada vez que duplicamos las unidades, el error se divide aproximadamente entre cuatro.

**Presentador:** Pide que predigan el error con doce unidades antes de verlo, usando la regla de dividir entre cuatro.

#### E27 · El teorema de aproximación universal

**Inicio estimado:** 18:40 del video 1. **Animación (MP4 sin voz):** 6.1 s. **Pausa del HTML:** 27.

Esto tiene un teorema detrás. Cybenko, y por separado Hornik, Stinchcombe y White, demostraron en 1989 que una red con una sola capa oculta y salida lineal aproxima cualquier función continua en un dominio acotado, con el error que se quiera, si tiene suficientes unidades. Leshno y colaboradores mostraron en 1993 que basta cualquier activación que no sea un polinomio, ReLU incluida. Pero lean las letras chicas: el teorema dice que la red existe, no cómo encontrarla con descenso de gradiente; no dice cuántas unidades harán falta; y en el peor caso el número crece exponencialmente con la dimensión de la entrada.

**Presentador:** Lee el enunciado completo y después las tres advertencias. Error frecuente: creer que el teorema garantiza que el entrenamiento encuentra la red.

#### E28 · Componer la misma capa multiplica los tramos

**Inicio estimado:** 19:32 del video 1. **Animación (MP4 sin voz):** 10.0 s. **Pausa del HTML:** 28.

Si el ancho garantiza, ¿para qué sirve la profundidad? Tomemos una capa pequeña: t de x igual a dos ReLU de x menos cuatro ReLU de x menos un medio. En el intervalo de cero a uno dibuja una tienda: sube y baja. Son dos unidades. Si aplicamos la misma capa otra vez, la tienda se dobla sobre sí misma y aparecen cuatro tramos. Con tres capas, ocho tramos. Con k capas, dos a la k tramos usando sólo dos k unidades. Es el papel doblado otra vez: cada capa dobla el intervalo y duplica los pliegues.

**Presentador:** Pide que predigan cuántos dientes aparecerán con la tercera capa antes de animarla.

#### E29 · ¿Cuántas unidades cuesta la misma sierra?

**Inicio estimado:** 20:23 del video 1. **Animación (MP4 sin voz):** 6.4 s. **Pausa del HTML:** 29.

Comparemos costos. Con una sola capa oculta, m neuronas ReLU en una recta producen a lo más m más un tramos, así que para dos a la k tramos hacen falta dos a la k menos una unidades. Con diez capas, la red profunda usa veinte unidades; la ancha, mil veintitrés. Con veinte capas, cuarenta contra más de un millón. Este es el mensaje práctico: en lugar de hacer la red más ancha, hazla más profunda. Las composiciones de funciones simples aproximan funciones complicadas con muchos menos parámetros.

**Presentador:** Haz notar el salto entre las columnas profunda y una capa en las últimas filas. Cita a Telgarsky (2016) para quien quiera leer la prueba.

#### E30 · Resumen del video 1

**Inicio estimado:** 21:09 del video 1. **Animación (MP4 sin voz):** 4.6 s. **Pausa del HTML:** 30.

Resumamos. Una neurona calcula f de w transpuesta x más b, y sin f sólo traza una frontera recta. Una red hacia adelante es una composición de capas, con profundidad, ancho y unidades. Sin activación, el producto de matrices colapsa a otra recta: 75.2 por ciento en Baarle. ReLU dobla el plano: rectas, polígonos y uniones con huecos. Y una capa basta en teoría, pero la profundidad ahorra muchísimas neuronas. En el siguiente video veremos cómo se encuentran los 337 números de la red: salidas, pérdidas y retropropagación.

**Presentador:** Recorre las cinco tarjetas. Si es clase presencial, cierra aquí la primera sesión.

### Video 2/3

#### E31 · Redes neuronales (2/3)

**Inicio estimado:** 0:00 del video 2. **Animación (MP4 sin voz):** 1.7 s. **Pausa del HTML:** 31.

Este es el segundo video de tres sobre redes neuronales. Hoy aprendemos a entrenar una red: la escribimos en forma matricial, elegimos su salida y su pérdida, y calculamos gradientes con retropropagación.

**Presentador:** Portada del video 2. Recuerda en una frase el cierre del video 1: ReLU dobla el plano.

#### E32 · Objetivos del video 2

**Inicio estimado:** 0:18 del video 2. **Animación (MP4 sin voz):** 5.2 s. **Pausa del HTML:** 32.

Al terminar este video podrás escribir una red en forma matricial y contar sus parámetros; elegir la salida y la pérdida adecuadas: lineal, sigmoide o softmax; calcular a mano un paso hacia adelante y uno hacia atrás; y reconocer dos dificultades del entrenamiento: la no convexidad y el gradiente que se desvanece. La pregunta guía: ¿de dónde salen los 337 números de la red, y cómo se calcula el gradiente de cada uno?

**Presentador:** Lee la pregunta guía. Recuerda que el descenso de gradiente ya apareció en clasificadores lineales.

#### E33 · La red de Baarle: 2 → 16 → 16 → 1

**Inicio estimado:** 0:56 del video 2. **Animación (MP4 sin voz):** 6.3 s. **Pausa del HTML:** 33.

Esta es la red que vamos a mirar por dentro. Dos entradas, las coordenadas x y y; dos capas ocultas de dieciséis neuronas ReLU; y una salida sigmoide. Cada línea gris es un peso. En total son 337 parámetros. Se entrenó con cuatro mil puntos del mapa, durante seis mil épocas, con el optimizador Adam y la entropía cruzada como pérdida.

**Presentador:** Pide que estimen cuántos pesos hay antes de mostrar el número 337.

#### E34 · La red en forma matricial

**Inicio estimado:** 1:29 del video 2. **Animación (MP4 sin voz):** 6.5 s. **Pausa del HTML:** 34.

Escribámosla con matrices. La primera capa: h uno igual a ReLU de W uno x más b uno. W uno tiene dieciséis filas y dos columnas, y b uno dieciséis entradas: 48 parámetros. La segunda: h dos igual a ReLU de W dos h uno más b dos, con una matriz de dieciséis por dieciséis y otro sesgo: 272 parámetros. La salida: y gorro igual a sigma de w tres transpuesta h dos más b tres: 17 parámetros. En total, 337. Con n datos a la vez, X es una matriz de n por dos y cada capa es un producto de matrices; por eso las redes corren tan bien en una GPU. Algunos textos escriben W transpuesta x: es la misma red con la matriz transpuesta.

**Presentador:** Haz la suma 48 + 272 + 17 en voz alta. Aclara la convención de transpuestas si el grupo usa otro libro.

#### E35 · La capa de salida

**Inicio estimado:** 2:34 del video 2. **Animación (MP4 sin voz):** 7.2 s. **Pausa del HTML:** 35.

La última activación depende de qué queremos predecir. Para un número real, como un precio, la salida es lineal y la pérdida suele ser la cuadrática. Para dos clases, como en Baarle, la salida es una sigmoide que da una probabilidad, con entropía cruzada binaria. Para K clases usamos softmax, que convierte K puntajes en un vector de probabilidades que suma uno. Un ejemplo: con puntajes dos, uno y menos uno, las exponenciales son 7.389, 2.718 y 0.368; suman 10.475; y las probabilidades quedan 0.705, 0.259 y 0.035.

**Presentador:** Conecta con softmax de clasificadores lineales: es la misma función, ahora aplicada a la última capa de la red.

#### E36 · Capa 1: dieciséis rectas aprendidas

**Inicio estimado:** 3:20 del video 2. **Animación (MP4 sin voz):** 6.8 s. **Pausa del HTML:** 36.

Entremos a la red entrenada. Cada una de las dieciséis neuronas de la primera capa es una recta, w punto x más b igual a cero, exactamente como al inicio de la serie. Estas son las dieciséis rectas que la red aprendió. Cada una enciende su neurona de un lado y la apaga del otro. ¿Ves rectas que siguen bordes de los enclaves? Varias pasan muy cerca de lados de los polígonos.

**Presentador:** Pide que señalen una recta que coincida con un borde. No todas lo hacen: algunas sirven para combinarse después.

#### E37 · Las rectas parten el mapa en polígonos

**Inicio estimado:** 3:58 del video 2. **Animación (MP4 sin voz):** 3.6 s. **Pausa del HTML:** 37.

Las dieciséis rectas parten el mapa en polígonos. Dentro de cada uno, el conjunto de neuronas encendidas es el mismo, así que la red es una función lineal, o mejor dicho afín, distinta en cada polígono. Con la primera capa hay cien regiones lineales.

**Presentador:** Explica por qué el patrón encendido o apagado es constante dentro de cada región.

#### E38 · La capa 2 agrega pliegues

**Inicio estimado:** 4:22 del video 2. **Animación (MP4 sin voz):** 6.4 s. **Pausa del HTML:** 38.

La segunda capa no agrega rectas: agrega pliegues. Cada neurona de la capa dos corta a lo largo de una línea quebrada, en morado, que se dobla cada vez que cruza una recta de la capa uno. Con las dos capas hay 455 regiones lineales. En cada región, la red es A r por x más c r. La profundidad multiplica las regiones; el ancho sólo las suma.

**Presentador:** Compara 100 contra 455. Conecta con el papel doblado del video 1.

#### E39 · La frontera aprendida

**Inicio estimado:** 4:58 del video 2. **Animación (MP4 sin voz):** 6.5 s. **Pausa del HTML:** 39.

La salida decide, polígono por polígono, de qué lado está cada punto. La frontera crema está hecha de segmentos rectos, porque la red es lineal a trozos, y reproduce los enclaves y el contraenclave. La exactitud es 99.8 por ciento, contra 75.2 de la mejor recta. Mira el hueco dentro del enclave grande: también lo encontró.

**Presentador:** Señala el hueco y compara con la frontera real punteada.

#### E40 · La red deforma el plano hasta que una recta basta

**Inicio estimado:** 5:28 del video 2. **Animación (MP4 sin voz):** 8.7 s. **Pausa del HTML:** 40.

Ahora la idea central del aprendizaje profundo. Tomamos cada punto y lo llevamos a lo que ve la última capa oculta. En el eje horizontal va la salida antes de la sigmoide; en el vertical, la dirección principal restante, en escala logarítmica. Mira cómo los enclaves salen de su lugar y se juntan con el sur. En el espacio aprendido, una recta basta. La red aprendió una representación, las características phi de x del primer video, en la que el problema es lineal.

**Presentador:** Deja correr la animación en silencio una vez. Después repite la frase: aprender es encontrar una representación donde basta un hiperplano.

#### E41 · Función de costo: cuadrática contra entropía cruzada

**Inicio estimado:** 6:12 del video 2. **Animación (MP4 sin voz):** 8.2 s. **Pausa del HTML:** 41.

¿Cómo medimos qué tan mal lo hace la red? Con una función de costo: el promedio de una pérdida sobre los datos. Para regresión es común el error cuadrático; para clasificación, la entropía cruzada, que es menos el logaritmo de la verosimilitud de las etiquetas. Comparemos ambas cuando la etiqueta real es uno. Si la red dice 0.9, la cuadrática vale 0.01 y la entropía 0.105. Si dice 0.1, la cuadrática vale 0.81 y la entropía 2.303. La diferencia importante está en el gradiente respecto al puntaje z: con sigmoide y pérdida cuadrática, cuando la red está muy equivocada el gradiente es apenas menos 0.162; con entropía cruzada es y gorro menos y, menos 0.9. La entropía cruzada empuja más fuerte justo cuando más hace falta.

**Presentador:** Señala la fila de 0.1: ahí está el argumento. Error frecuente: usar pérdida cuadrática con salida sigmoide para clasificar.

#### E42 · Una red no es un problema convexo

**Inicio estimado:** 7:17 del video 2. **Animación (MP4 sin voz):** 8.8 s. **Pausa del HTML:** 42.

¿Cómo se encuentran los pesos? Comparemos con lo que ya conocemos. Mínimos cuadrados tiene fórmula cerrada y es convexo. La regresión logística y las máquinas de soporte vectorial son problemas convexos: cualquier mínimo local es el global. Los árboles se construyen con un algoritmo voraz. Optimizar una red neuronal es un problema no convexo. Un argumento sencillo: intercambia dos unidades ocultas junto con sus pesos y la red calcula exactamente la misma función. Con dieciséis unidades hay dieciséis factorial, unos veinte billones, copias de cada mínimo; con dos capas, del orden de diez a la veintiséis. Una superficie con tantos mínimos separados no puede ser un solo cuenco.

**Presentador:** Acompaña el intercambio de las unidades A y B. Pregunta: si las dos redes calculan lo mismo, ¿cuál de los dos vectores de pesos es el mínimo?

#### E43 · El punto de partida decide el valle

**Inicio estimado:** 8:13 del video 2. **Animación (MP4 sin voz):** 10.2 s. **Pausa del HTML:** 43.

Esto es lo que significa en la práctica. Esta curva de pérdida tiene varios valles. Soltamos tres pelotas desde tres inicios distintos y todas siguen la misma regla de descenso. Cada una termina en un valle diferente, con pérdidas de 2.44, 0.52 y 0.73. En un problema convexo el descenso garantiza el mínimo global; en uno no convexo sólo garantiza uno local. La buena noticia empírica es que, en redes grandes, muchos mínimos locales son casi igual de buenos. Por eso la inicialización aleatoria importa y a veces conviene entrenar varias veces.

**Presentador:** Antes de animar, pide que predigan a qué valle llega cada pelota.

#### E44 · Predice: ¿qué aprende primero?

**Inicio estimado:** 9:01 del video 2. **Animación (MP4 sin voz):** 4.8 s. **Pausa del HTML:** 44.

Pausa para predecir. Empezamos con pesos al azar, los cuatro mil puntos de Baarle, entropía cruzada y Adam. ¿Qué parte del mapa aprenderá primero la red? Opción A: los enclaves pequeños, porque son los errores más llamativos. Opción B: el sur, porque es casi una recta y abarca muchos puntos. Opción C: todo a la vez, al mismo ritmo. Pausa el video y elige.

**Presentador:** Votación rápida. Deja la respuesta para la película del entrenamiento.

#### E45 · Entrenamiento: época 0

**Inicio estimado:** 9:35 del video 2. **Animación (MP4 sin voz):** 3.2 s. **Pausa del HTML:** 45.

Empezamos. Con pesos al azar, la red acierta 59.8 por ciento, menos que decir siempre Países Bajos. A la derecha está la pérdida, la misma entropía cruzada de la regresión logística, que en la época cero vale 0.667. Vamos a avanzar época por época.

**Presentador:** Señala la pérdida inicial y la frontera casi arbitraria.

#### E46 · Época 25

**Inicio estimado:** 9:59 del video 2. **Animación (MP4 sin voz):** 1.6 s. **Pausa del HTML:** 46.

Época 25: 78.8 por ciento. Lo primero que aparece es el sur, casi una recta. La respuesta correcta era la B: la red aprende primero lo fácil y lo frecuente.

**Presentador:** Revela la respuesta B y compárala con la votación.

#### E47 · Época 100

**Inicio estimado:** 10:16 del video 2. **Animación (MP4 sin voz):** 1.6 s. **Pausa del HTML:** 47.

Época 100: 84.2 por ciento. Empiezan a formarse los enclaves grandes.

**Presentador:** Pide que digan qué pedazo del mapa apareció ahora.

#### E48 · Época 400

**Inicio estimado:** 10:24 del video 2. **Animación (MP4 sin voz):** 1.6 s. **Pausa del HTML:** 48.

Época 400: 97.2 por ciento. Ya están casi todos los enclaves.

**Presentador:** Señala qué piezas faltan todavía.

#### E49 · Época 1 500

**Inicio estimado:** 10:31 del video 2. **Animación (MP4 sin voz):** 1.6 s. **Pausa del HTML:** 49.

Época mil quinientos: 99.2 por ciento. Aparece el contraenclave, el detalle más fino del mapa.

**Presentador:** Señala el hueco que acaba de aparecer.

#### E50 · Época 6 000

**Inicio estimado:** 10:40 del video 2. **Animación (MP4 sin voz):** 1.6 s. **Pausa del HTML:** 50.

Época seis mil: 99.8 por ciento, y la pérdida bajó de 0.667 a 0.008. Fíjate en la forma de la curva: cae rápido al principio y después muy despacio, mientras la red pule detalles.

**Presentador:** Relaciona la forma de la curva con lo que se aprende en cada etapa.

#### E51 · Descenso por gradiente

**Inicio estimado:** 11:00 del video 2. **Animación (MP4 sin voz):** 13.2 s. **Pausa del HTML:** 51.

La regla que movió los pesos es el descenso por gradiente: mira la pendiente de la pérdida respecto a cada peso y da un paso cuesta abajo, de tamaño eta, la tasa de aprendizaje. Si la pendiente es positiva, el peso baja; si es negativa, sube. Con 337 pesos es lo mismo, pero en 337 dimensiones. En la práctica se usan mini lotes y variantes como Adam, que adaptan el paso de cada peso. ¿Qué pasa si eta es enorme? La pelota rebota de un lado al otro y puede no converger.

**Presentador:** Pregunta por una eta enorme antes de responder. Conecta con el descenso de gradiente de clasificadores lineales.

#### E52 · Retropropagación: hacia adelante

**Inicio estimado:** 11:48 del video 2. **Animación (MP4 sin voz):** 9.2 s. **Pausa del HTML:** 52.

¿Cómo se calcula la derivada de la pérdida respecto a un peso enterrado dentro de la red? Con retropropagación: la regla de la cadena aplicada de atrás hacia adelante. Usemos una red mínima: una entrada x igual a dos, una neurona oculta ReLU y una salida sigmoide; la etiqueta es y igual a uno. Primero, hacia adelante. z es 0.5 por dos menos 0.5, que da 0.5; la ReLU deja pasar 0.5; s es 1.5 por 0.5 menos uno, menos 0.25; la sigmoide da y gorro igual a 0.438; y la pérdida, menos el logaritmo de y gorro, vale 0.826.

**Presentador:** Calcula cada caja con el grupo antes de revelarla. Pide que guarden los valores: el paso hacia atrás los reutiliza.

#### E53 · Hacia atrás: la regla de la cadena

**Inicio estimado:** 12:40 del video 2. **Animación (MP4 sin voz):** 6.6 s. **Pausa del HTML:** 53.

Ahora hacia atrás. Empezamos por el final: la derivada de la pérdida respecto a s es y gorro menos y, menos 0.562. La sigmoide con entropía cruzada da esa resta tan limpia. Cada caja multiplica por su derivada local. En la suma, por v: menos 0.843. En la ReLU, por uno, porque z es positivo; sería por cero si estuviera apagada. Y para llegar a w, por x igual a dos: menos 1.687. El signo negativo dice que subir w baja la pérdida. También obtenemos la derivada respecto a v: a por menos 0.562, menos 0.281.

**Presentador:** Haz que el grupo diga el factor local de cada caja antes de multiplicar. Error frecuente: confundir el signo del gradiente con la dirección del paso.

#### E54 · Un paso de descenso

**Inicio estimado:** 13:30 del video 2. **Animación (MP4 sin voz):** 3.8 s. **Pausa del HTML:** 54.

Actualizamos con eta igual a 0.5. w pasa de 0.5 a 1.343; b, de menos 0.5 a menos 0.078; v, de 1.5 a 1.641; c, de menos uno a menos 0.719. Volvemos a pasar hacia adelante: y gorro sube de 0.438 a 0.972, y la pérdida baja de 0.826 a 0.028. Eso, repetido miles de veces con miles de puntos, es entrenar una red.

**Presentador:** Verifica w en voz alta: 0.5 − 0.5 · (−1.687) = 1.343.

#### E55 · Lo que hay que llevarse de la retropropagación

**Inicio estimado:** 14:04 del video 2. **Animación (MP4 sin voz):** 4.8 s. **Pausa del HTML:** 55.

Resumamos la idea. El gradiente de cualquier peso es un producto de derivadas locales a lo largo del camino hasta la pérdida. Hacia adelante se guardan z, a, s y y gorro de cada capa; hacia atrás se multiplican derivadas locales. Las ReLU actúan como compuertas: dejan pasar el gradiente multiplicado por uno o lo bloquean multiplicándolo por cero. Y un solo recorrido hacia atrás calcula todos los gradientes con un costo parecido al de un recorrido hacia adelante.

**Presentador:** Recorre las cuatro tarjetas. Menciona la ReLU muerta: si z es negativo para todos los datos, esa unidad deja de aprender.

#### E56 · Retropropagación por capas

**Inicio estimado:** 14:45 del video 2. **Animación (MP4 sin voz):** 8.4 s. **Pausa del HTML:** 56.

Escribamos lo mismo para una red con muchas capas. Hacia adelante, cada capa calcula z l igual a W l por h de l menos uno más b l, y h l igual a f de z l. Hacia atrás definimos delta l, el gradiente de la pérdida respecto a z l. En la salida, con sigmoide o softmax y entropía cruzada, delta es y gorro menos y. Para las capas anteriores, delta l es W de l más uno transpuesta por delta de l más uno, multiplicado componente a componente por la derivada de la activación. Con delta, los gradientes salen directos: el de W l es delta l por h de l menos uno transpuesta, y el del sesgo es delta l. En nuestra red mínima son los mismos números: menos 0.56, menos 0.84 y menos 1.69. Cada capa reutiliza el delta de la siguiente: por eso basta un recorrido.

**Presentador:** Señala la correspondencia escalar de la tarjeta derecha con las fórmulas matriciales.

#### E57 · El gradiente que se desvanece

**Inicio estimado:** 16:03 del video 2. **Animación (MP4 sin voz):** 9.9 s. **Pausa del HTML:** 57.

La fórmula de delta esconde un problema. El gradiente que llega a la primera capa es un producto de derivadas de activación y matrices, una por capa. Con sigmoides, cada derivada es a lo más 0.25. Diez capas multiplican por 0.25 a la diez, menos de una millonésima. Las barras están en escala logarítmica: cada capa baja el gradiente casi un orden de magnitud. Las primeras capas prácticamente no aprenden. Por eso durante años no se podían entrenar redes profundas. Los remedios: ReLU, cuya pendiente es uno cuando está activa; inicializar bien los pesos; y las conexiones residuales que veremos en el video tres.

**Presentador:** Recuerda el 0.25 de las derivadas del video 1. Cuenta la historia: la combinación ReLU + buena inicialización + GPU desbloqueó las redes profundas.

#### E58 · La red de Baarle en código

**Inicio estimado:** 16:57 del video 2. **Animación (MP4 sin voz):** 5.4 s. **Pausa del HTML:** 58.

Así se ve la red de Baarle en código. En PyTorch, nn Sequential apila dos capas lineales con ReLU y una salida de un número, el logit. La pérdida BCEWithLogitsLoss aplica la sigmoide por dentro, que es numéricamente más estable. En cada época: borrar los gradientes, calcular la pérdida hacia adelante, llamar a backward, que es la retropropagación completa, y dar un paso con el optimizador. En scikit-learn, MLPClassifier con dos capas ocultas de dieciséis hace todo eso en una línea. Si quieres practicarlo, revisa la clase de PyTorch y JAX del curso.

**Presentador:** Señala las tres líneas del ciclo: adelante, atrás, paso. Remite al notebook de PyTorch y JAX.

#### E59 · Resumen del video 2

**Inicio estimado:** 17:46 del video 2. **Animación (MP4 sin voz):** 4.6 s. **Pausa del HTML:** 59.

Resumamos. En forma matricial, cada capa es ReLU de W por h más b, y la red de Baarle tiene 337 parámetros. La salida puede ser lineal, sigmoide o softmax, con su pérdida correspondiente; para clasificar, entropía cruzada. La pérdida de una red no es convexa: el punto de partida importa. La retropropagación calcula todos los gradientes de una vez con la regla de la cadena. Y con sigmoides el gradiente se desvanece capa tras capa. En el siguiente video cambiamos el tipo de entrada: imágenes y secuencias, con redes convolucionales y recurrentes.

**Presentador:** Recorre las cinco tarjetas. Si es clase presencial, cierra aquí la segunda sesión.

### Video 3/3

#### E60 · Redes neuronales (3/3)

**Inicio estimado:** 0:00 del video 3. **Animación (MP4 sin voz):** 1.7 s. **Pausa del HTML:** 60.

Este es el tercer y último video sobre redes neuronales. Hoy vemos redes convolucionales, para imágenes, y redes recurrentes, para secuencias.

**Presentador:** Portada del video 3. Recuerda que la idea geométrica de los videos anteriores sigue debajo de todo.

#### E61 · Objetivos del video 3

**Inicio estimado:** 0:12 del video 3. **Animación (MP4 sin voz):** 5.2 s. **Pausa del HTML:** 61.

Al terminar este video podrás calcular una convolución, el tamaño de su salida y un pooling; contar los pesos de una red convolucional y compararlos con una red densa; seguir las dimensiones de LeNet-5 y explicar la idea de ResNet; y desplegar una red recurrente en el tiempo y explicar por qué existe la LSTM. La pregunta guía: si la entrada es una foto o una frase, ¿qué estructura debe respetar la red?

**Presentador:** Lee la pregunta guía y pide dos ejemplos de datos con estructura espacial o temporal.

#### E62 · ¿Y si la entrada es una imagen?

**Inicio estimado:** 0:51 del video 3. **Animación (MP4 sin voz):** 9.0 s. **Pausa del HTML:** 62.

Baarle tenía dos entradas. ¿Y una imagen? Una imagen es una matriz de números: un dígito escrito a mano de veintiocho por veintiocho tiene 784 píxeles. Una red densa necesita un vector, así que hay que aplanar la imagen fila por fila. ¿Qué se pierde? Los vecinos de arriba y abajo quedan lejos en el vector. Y el costo crece rápido: una foto a color de 224 por 224 tiene 150 528 números; una sola capa densa de mil neuronas ya necesita más de 150 millones de pesos. Además, un gato movido diez píxeles es un vector completamente distinto.

**Presentador:** Señala los dos píxeles vecinos que quedan a ocho posiciones. Pregunta qué se pierde antes de decirlo.

#### E63 · Convolución: un filtro pequeño que se desliza

**Inicio estimado:** 1:42 del video 3. **Animación (MP4 sin voz):** 13.8 s. **Pausa del HTML:** 63.

La convolución resuelve ambos problemas. En lugar de un peso por píxel, usa un filtro pequeño, de tres por tres, nueve pesos, que se desliza por toda la imagen. En cada posición hace lo mismo que una neurona: una suma ponderada de los píxeles que cubre. Este filtro tiene columnas menos uno, cero y uno, y detecta bordes verticales: vale cero en zonas planas y tres donde la imagen pasa de oscuro a claro. Calcula la primera casilla antes de que se anime. Los mismos nueve pesos se usan en todas partes: eso se llama compartir pesos.

**Presentador:** Pide que calculen la primera casilla y una del borde. Subraya: conexiones locales y pesos compartidos.

#### E64 · Convolución con varios canales y filtros

**Inicio estimado:** 2:33 del video 3. **Animación (MP4 sin voz):** 6.2 s. **Pausa del HTML:** 64.

Una foto a color tiene tres canales: rojo, verde y azul. Entonces cada filtro también tiene tres capas: es de tres por tres por tres, y en cada posición suma veintisiete productos más un sesgo. Una entrada de seis por seis por tres, convolucionada con un filtro, da un mapa de cuatro por cuatro. Con dos filtros obtenemos dos mapas, que se apilan en una salida de cuatro por cuatro por dos. Los filtros se convierten en los canales de la siguiente capa. ¿Cuántos parámetros? Dos filtros por veintisiete pesos más un sesgo: 56, sin importar el tamaño de la imagen.

**Presentador:** Haz la cuenta 2 × (27 + 1) = 56. Pregunta: ¿cambia el número de pesos si la imagen fuera de 600 × 600?

#### E65 · Tamaño de la salida

**Inicio estimado:** 3:26 del video 3. **Animación (MP4 sin voz):** 8.2 s. **Pausa del HTML:** 65.

¿De qué tamaño sale cada mapa? Si la entrada mide n, el filtro f, el relleno p y el paso s, la salida mide el piso de n más dos p menos f, entre s, más uno. En nuestro ejemplo, seis menos tres más uno: cuatro. La primera capa de LeNet: treinta y dos menos cinco más uno, veintiocho. Si rellenamos con un borde de dos ceros, la salida conserva el tamaño: treinta y dos. Esa es la convolución same. Y la primera capa de AlexNet: 227 menos once, entre cuatro, más uno: 55.

**Presentador:** Haz una fila de la tabla con el grupo antes de revelarla. Explica que el relleno evita que los bordes se encojan capa tras capa.

#### E66 · Pooling

**Inicio estimado:** 4:14 del video 3. **Animación (MP4 sin voz):** 8.0 s. **Pausa del HTML:** 66.

La otra capa nueva es el pooling. Toma cada bloque de dos por dos y lo resume en un número: el máximo o el promedio. En este mapa de cuatro por cuatro, los máximos son siete, seis, ocho y nueve; los promedios, cuatro, tres, 3.5 y 4.5. El resultado es de dos por dos: una cuarta parte del tamaño. El pooling no tiene pesos que aprender, acelera los cálculos y hace a los rasgos más robustos: si un rasgo se mueve un píxel dentro del bloque, el máximo es el mismo.

**Presentador:** Pide que calculen un máximo y un promedio antes de animarlos.

#### E67 · Una CNN: rasgos cada vez más abstractos

**Inicio estimado:** 5:02 del video 3. **Animación (MP4 sin voz):** 6.7 s. **Pausa del HTML:** 67.

Una red convolucional apila estas piezas: convolución más ReLU, con muchos filtros, cada uno con su mapa de rasgos; pooling, que reduce el tamaño; y repetir. Las primeras capas detectan bordes; las siguientes, texturas y partes; las últimas, objetos completos. Al final hay capas densas y una softmax: hiperplanos, como en Baarle, pero en un espacio de rasgos aprendido. La primera capa, con 64 filtros de tres por tres por tres, tiene 1 728 pesos, no 150 millones.

**Presentador:** Conecta con la representación interna del video 2: la parte convolucional aprende phi de x y la densa separa.

#### E68 · LeNet-5 (1998)

**Inicio estimado:** 5:43 del video 3. **Animación (MP4 sin voz):** 9.2 s. **Pausa del HTML:** 68.

Sigamos las dimensiones de LeNet-5, la red de Yann LeCun que leía dígitos en cheques. Entra una imagen de 32 por 32. Seis filtros de cinco por cinco dan 28 por 28 por 6, con 156 pesos. El pooling la reduce a 14 por 14 por 6. Dieciséis filtros de cinco por cinco por seis dan 10 por 10 por 16, con 2 416 pesos. Otro pooling: 5 por 5 por 16, es decir, 400 números. Después vienen capas densas de 120 y 84 unidades y una softmax de diez dígitos. En total, 61 706 parámetros. Fíjate dónde están: casi todos en la primera capa densa; las convoluciones son baratas.

**Presentador:** Pide que calculen con la fórmula del tamaño cada transición antes de revelarla.

#### E69 · Arquitecturas célebres

**Inicio estimado:** 6:40 del video 3. **Animación (MP4 sin voz):** 4.8 s. **Pausa del HTML:** 69.

Algunas arquitecturas famosas. LeNet-5, en 1998, con unos sesenta mil pesos. AlexNet, en 2012, ganó la competencia ImageNet por mucho margen con unos sesenta millones de pesos, ReLU, GPU y dropout. VGG-16, en 2014, usa sólo filtros de tres por tres apilados: dos filtros de tres por tres ven la misma región que uno de cinco por cinco con dieciocho pesos en vez de veinticinco. ResNet, en 2015, llegó a 152 capas. Y U-Net, para segmentar imágenes, baja la resolución con pooling y luego la vuelve a subir para dar una etiqueta por píxel. Un consejo práctico: antes de diseñar una arquitectura propia, prueba las que ya existen.

**Presentador:** Haz la cuenta 2 · 9 = 18 contra 25. Menciona que hoy se suele partir de redes preentrenadas.

#### E70 · ResNet: un atajo para el gradiente

**Inicio estimado:** 7:36 del video 3. **Animación (MP4 sin voz):** 6.6 s. **Pausa del HTML:** 70.

Las redes más profundas se vuelven más difíciles de entrenar. ResNet agrega atajos: la salida de una capa se suma, tal cual, a la de dos capas más adelante. a de l más dos es ReLU de z de l más dos más a de l. Dos ventajas. Primera: si esas dos capas no ayudan, basta con que aprendan cero, y el bloque se vuelve la identidad; agregar capas ya no empeora la red. Segunda: hacia atrás, la suma reparte el gradiente y el atajo lo lleva directo a las capas tempranas, sin multiplicarlo por pendientes pequeñas. Es el remedio al gradiente que se desvanece que vimos en el video dos.

**Presentador:** Conecta explícitamente con la diapositiva del gradiente que se desvanece.

#### E71 · Datos secuenciales

**Inicio estimado:** 8:34 del video 3. **Animación (MP4 sin voz):** 6.8 s. **Pausa del HTML:** 71.

Cambiemos de tipo de dato. Una secuencia es un flujo de datos, finito o infinito, de longitud fija o variable, cuyos elementos dependen entre sí: texto, voz, cualquier serie de tiempo. En la frase la película no fue buena, el sentido depende de la palabra no, que llegó dos palabras antes. Queremos una red que recuerde lo que ya vio cuando procesa el siguiente elemento.

**Presentador:** Pide otros ejemplos de secuencias: transacciones de un cliente, lecturas de un sensor, notas musicales.

#### E72 · Redes recurrentes: la misma celda en cada instante

**Inicio estimado:** 9:08 del video 3. **Animación (MP4 sin voz):** 8.4 s. **Pausa del HTML:** 72.

Una red recurrente hace exactamente eso. En cada instante t recibe la entrada x t y su propio estado anterior, h de t menos uno, y calcula el nuevo estado: tangente hiperbólica de U x t más V h de t menos uno más b. La salida es W h t. Plegada, la red tiene un ciclo, así que no es una red hacia adelante. Si la desplegamos en el tiempo, se ve como una red muy profunda en la que todas las capas comparten los mismos pesos U, V y W. Por eso se entrena con la misma retropropagación, aplicada a lo largo del tiempo.

**Presentador:** Insiste en que U, V y W son los mismos en cada paso: es compartir pesos en el tiempo, como la convolución comparte en el espacio.

#### E73 · Predice: ¿cuánto recuerda?

**Inicio estimado:** 10:03 del video 3. **Animación (MP4 sin voz):** 4.8 s. **Pausa del HTML:** 73.

Pausa para predecir. Una red recurrente escalar: h t igual a tangente hiperbólica de x t más 0.5 por h de t menos uno, empezando en cero. La entrada es un solo pulso al inicio: uno, cero, cero, cero. ¿Cuánto valdrá h cuatro comparado con h uno? Opción A: lo mismo, la red guarda el pulso intacto. Opción B: cerca de la mitad en cada paso, casi se borra. Opción C: crece, la recurrencia lo amplifica. Pausa y elige.

**Presentador:** Votación rápida antes de revelar los números.

#### E74 · Una RNN con números

**Inicio estimado:** 10:44 del video 3. **Animación (MP4 sin voz):** 8.0 s. **Pausa del HTML:** 74.

Calculemos. h uno es tangente hiperbólica de uno: 0.762. h dos es tangente hiperbólica de 0.5 por 0.762: 0.363. h tres: 0.180. h cuatro: 0.090. La respuesta era la B: la huella del primer dato se reduce más o menos a la mitad en cada paso. Y el gradiente hacia atrás sufre lo mismo: la derivada de h cuatro respecto a h uno es apenas 0.10. Con secuencias largas, la red simple olvida el principio y tampoco puede aprender de él.

**Presentador:** Calcula h2 con el grupo. Conecta con el gradiente que se desvanece: ahora el producto es a lo largo del tiempo.

#### E75 · Uno o muchos, a la entrada y a la salida

**Inicio estimado:** 11:27 del video 3. **Animación (MP4 sin voz):** 4.6 s. **Pausa del HTML:** 75.

Una red hacia adelante asocia una entrada con una salida. Una red recurrente puede asociar una entrada con muchas salidas, como al describir una foto con una frase; muchas entradas con una salida, como al clasificar el sentimiento de una reseña; o muchas con muchas, como al etiquetar cada palabra de una oración o traducir un texto.

**Presentador:** Pide un ejemplo propio para cada esquema.

#### E76 · LSTM: una cinta de memoria con compuertas

**Inicio estimado:** 11:58 del video 3. **Animación (MP4 sin voz):** 8.6 s. **Pausa del HTML:** 76.

En una red recurrente simple, el gradiente se multiplica por V en cada paso: con V igual a 0.5, después de diez pasos queda una milésima; después de veinte, menos de una millonésima. La LSTM, memoria de largo y corto plazo, propuesta por Hochreiter y Schmidhuber en 1997, agrega una cinta de memoria c t. Tres compuertas, sigmoides entre cero y uno, controlan el flujo: la de olvido decide qué borrar de la cinta, la de entrada qué escribir, y la de salida qué mostrar en h t. La cinta se actualiza con una suma: f t por c de t menos uno más i t por un candidato. Si la compuerta de olvido vale casi uno, la memoria viaja por la cinta casi sin desgaste. Es la misma idea del atajo de ResNet, ahora en el tiempo.

**Presentador:** Compara la suma de la cinta con el atajo de ResNet. No hace falta memorizar las fórmulas de las compuertas.

#### E77 · Setenta años en una recta

**Inicio estimado:** 13:08 del video 3. **Animación (MP4 sin voz):** 5.2 s. **Pausa del HTML:** 77.

Una historia corta. En 1958, el perceptrón: una neurona, una recta. En 1969, Minsky y Papert muestran que no resuelve XOR y el campo se enfría. En 1986 se populariza la retropropagación. En 1989, el teorema de aproximación universal. En 1997, la LSTM. En 1998, LeNet lee dígitos. En 2012, AlexNet combina CNN, GPU y ReLU. En 2015, ResNet entrena 152 capas con atajos. Y en 2017 llega el Transformer, basado en atención, que hoy está detrás de los modelos de lenguaje. La idea geométrica de esta serie sigue debajo de todo.

**Presentador:** Relaciona cada hito con el video donde apareció su idea.

#### E78 · Tu turno: XOR con dos neuronas ReLU

**Inicio estimado:** 13:56 del video 3. **Animación (MP4 sin voz):** 4.2 s. **Pausa del HTML:** 78.

Tu turno. XOR es el problema que frenó al perceptrón: ninguna recta separa los puntos cero uno y uno cero de los puntos cero cero y uno uno. Con dos neuronas ReLU sí se puede: h uno es ReLU de x uno más x dos; h dos es ReLU de x uno más x dos menos uno; y la salida es h uno menos dos h dos. Pausa el video, completa la tabla y di qué recta representa cada neurona.

**Presentador:** Ejercicio individual de dos minutos. Circula por el salón y revisa la fila (1, 1).

#### E79 · Solución del XOR

**Inicio estimado:** 14:38 del video 3. **Animación (MP4 sin voz):** 2.4 s. **Pausa del HTML:** 79.

La solución. En cero cero, todo vale cero. En cero uno y en uno cero, h uno vale uno, h dos vale cero y la salida es uno. En uno uno, h uno vale dos, h dos vale uno y la salida es dos menos dos, cero. Las dos neuronas son dos rectas paralelas, x uno más x dos igual a cero y x uno más x dos igual a uno. La segunda dobla la función y le quita al punto uno uno lo que la primera le dio. Con umbral 0.5, la región naranja es la franja entre 0.5 y 1.5.

**Presentador:** Pide que alguien explique por qué h2 sólo se enciende en (1, 1). Es el mismo truco de doblar del video 1.

#### E80 · Cierre de la serie

**Inicio estimado:** 15:32 del video 3. **Animación (MP4 sin voz):** 4.7 s. **Pausa del HTML:** 80.

Cerremos la serie con seis ideas. Una neurona es una suma ponderada más una activación: un hiperplano. Sin no linealidad, cualquier red es una recta. La profundidad combina rectas y pliegues en polígonos, y multiplica las regiones. Aprender es bajar una pérdida con gradientes, y la retropropagación es la regla de la cadena hacia atrás. Las redes convolucionales usan filtros locales con pesos compartidos y pooling. Y las recurrentes aplican la misma celda en cada instante; la LSTM conserva la memoria. Te dejo dos preguntas: ¿por qué una red de cien capas sin activación no puede aprender Baarle? ¿Y cuántas neuronas ReLU necesitarías, como mínimo, para un enclave triangular? Gracias por acompañarme.

**Presentador:** Ticket de salida. Respuestas: (1) la composición de funciones lineales es lineal: un semiplano no tiene piezas ni huecos; (2) tres neuronas, una por lado, más la neurona de salida que suma y compara con un umbral.

## Supuestos y fuentes para preparar respuestas

La [revisión editorial](revision-youtube.md) recoge los supuestos del mapa
estilizado, del entrenamiento, del teorema de aproximación universal y de las
arquitecturas, con sus fuentes. `validar_calculos.py` recalcula todos los números
que aparecen en pantalla de forma independiente. Los porcentajes de Baarle son
de entrenamiento; no se afirma capacidad de generalización.
