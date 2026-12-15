# Guion de grabación · Aprendizaje no supervisado

Serie de **tres videos** para YouTube y para clase · Diego Villalba · Facultad de Ciencias, UNAM.

**102 estados**, con narración completa y notas generadas desde `narracion.json`.
El orden se verifica contra `slides/AprendizajeNoSupervisado.json`. Las notas del
HTML contienen este mismo texto y las indicaciones del presentador. Los títulos,
objetivos y preguntas guía de cada video viven en `sections/part_series.py`.

| Video | Título de YouTube | Estados | Duración estimada |
|---|---|---|---|
| 1/3 | **Aprendizaje no supervisado (1/3): Similitud y distancias** | 01–42 | 23:07 |
| 2/3 | **Aprendizaje no supervisado (2/3): Agrupamiento: k-medias y jerárquico** | 43–69 | 16:32 |
| 3/3 | **Aprendizaje no supervisado (3/3): Reducción de dimensión: PCA y UMAP** | 70–102 | 18:52 |

Cada video se puede ver por separado: abre con portada y objetivos, y cierra
con un resumen que enlaza con el siguiente (el video 3 cierra con el mapa de la
unidad y el ticket de salida). El texto hablado completo contiene 6611 palabras.

**Tiempos estimados**: cada estado dura lo mayor entre su animación y su narración
a 120 palabras por minuto (más dos segundos de transición). Son una guía para el
ensayo y para armar los capítulos; **reemplázalos por los reales tras grabar**.

## Preparar la grabación

- Abrir el HTML, usar `S` para notas y grabar únicamente la presentación.
- Grabar cada video por separado: empezar en su portada y terminar en su resumen.
- Avanzar al estado indicado, dejar que termine la construcción y explicar su
  fotograma estable. Durante los giros 3D (estados en bucle), acompañar el objeto
  que cambia y avanzar cuando se haya visto.
- Las invitaciones a pausar («pausa y escribe…», «predice…») dejan 3–20 segundos;
  no insertar minutos de silencio.
- Si se usa el MP4 en un editor, prolongar sus fotogramas estables hasta cubrir
  la narración. El archivo sólo contiene animaciones, sin pista de voz ni música.

## Video 1/3 · Aprendizaje no supervisado (1/3): Similitud y distancias

**Pregunta guía:** Sin etiquetas, ¿qué significa que dos casos se parezcan?

**Estados:** 01–42 · **duración estimada:** 23:07

### Capítulos (estimados; pegar en la descripción tras grabar)

```text
0:00 Portada y objetivos
1:17 Supervisado contra no supervisado
2:43 Dos tareas: agrupar y reducir
4:16 ¿Quién se parece más a Ana?
6:33 Qué significa medir
7:42 Tres reglas rotas
9:24 Los cuatro axiomas de una métrica
10:06 Para qué sirven los axiomas
11:12 Medida, distancia, similitud y desempeño
13:02 Minkowski y la bola unitaria
15:08 Escala y Mahalanobis
17:39 Coseno en 3D
19:34 Proyectar crea vecinos falsos
20:24 Gower y el reto
22:28 Resumen
```

### Descripción de YouTube (borrador)

```text
Aprendizaje no supervisado (1/3): Similitud y distancias

Qué aprenderás en este video:
• Distinguir aprendizaje supervisado y no supervisado, y sus dos tareas
• Enunciar los cuatro axiomas de métrica y la regla rota que motiva cada uno
• Separar medida, distancia, similitud y desempeño
• Explicar cómo la escala, la correlación y la dirección cambian quién es vecino

Pregunta guía: Sin etiquetas, ¿qué significa que dos casos se parezcan?

Necesitas: vectores, normas y estadística descriptiva.

Capítulos:
0:00 Portada y objetivos
1:17 Supervisado contra no supervisado
2:43 Dos tareas: agrupar y reducir
4:16 ¿Quién se parece más a Ana?
6:33 Qué significa medir
7:42 Tres reglas rotas
9:24 Los cuatro axiomas de una métrica
10:06 Para qué sirven los axiomas
11:12 Medida, distancia, similitud y desempeño
13:02 Minkowski y la bola unitaria
15:08 Escala y Mahalanobis
17:39 Coseno en 3D
19:34 Proyectar crea vecinos falsos
20:24 Gower y el reto
22:28 Resumen

Lecturas: James, Witten, Hastie y Tibshirani, An Introduction to Statistical Learning, cap. 12 (aprendizaje no supervisado); Aggarwal, Data Mining: The Textbook, cap. 3 (similitud y distancias); capítulo «Similitud y distancias» del libro del curso.

Almacenes y Minería de Datos · Facultad de Ciencias, UNAM.
```

## Video 2/3 · Aprendizaje no supervisado (2/3): Agrupamiento: k-medias y jerárquico

**Pregunta guía:** ¿Cómo encontrar grupos que nadie etiquetó, y cuántos hay?

**Estados:** 43–69 · **duración estimada:** 16:32

### Capítulos (estimados; pegar en la descripción tras grabar)

```text
0:00 Portada y objetivos
0:56 Qué hace bueno a un agrupamiento
1:38 La variación dentro de un grupo
3:06 Por qué no se prueban todas las particiones
3:50 Algoritmo de Lloyd
5:12 Por qué converge
6:00 Mínimos locales y k-means++
7:22 Cuántos grupos: el codo
8:10 k-medias en 3D
8:54 Supuestos: escala y forma
10:16 Agrupamiento suave: mezclas gaussianas
11:00 Agrupamiento jerárquico
12:41 Leer y cortar un dendrograma
13:50 Tipos de enlace
15:08 Comparación
15:48 Resumen
```

### Descripción de YouTube (borrador)

```text
Aprendizaje no supervisado (2/3): Agrupamiento: k-medias y jerárquico

Qué aprenderás en este video:
• Formular k-medias como minimizar la variación dentro de los grupos
• Ejecutar el algoritmo de Lloyd a mano y explicar por qué converge
• Construir y cortar un dendrograma con distintos enlaces
• Elegir entre k-medias, jerárquico y mezclas según la forma de los datos

Pregunta guía: ¿Cómo encontrar grupos que nadie etiquetó, y cuántos hay?

Necesitas: el video 1: distancia euclidiana y escala.

Capítulos:
0:00 Portada y objetivos
0:56 Qué hace bueno a un agrupamiento
1:38 La variación dentro de un grupo
3:06 Por qué no se prueban todas las particiones
3:50 Algoritmo de Lloyd
5:12 Por qué converge
6:00 Mínimos locales y k-means++
7:22 Cuántos grupos: el codo
8:10 k-medias en 3D
8:54 Supuestos: escala y forma
10:16 Agrupamiento suave: mezclas gaussianas
11:00 Agrupamiento jerárquico
12:41 Leer y cortar un dendrograma
13:50 Tipos de enlace
15:08 Comparación
15:48 Resumen

Lecturas: James et al., An Introduction to Statistical Learning, sec. 12.4 (k-medias y jerárquico); Hastie, Tibshirani y Friedman, The Elements of Statistical Learning, sec. 14.3; Arthur y Vassilvitskii (2007), k-means++.

Almacenes y Minería de Datos · Facultad de Ciencias, UNAM.
```

## Video 3/3 · Aprendizaje no supervisado (3/3): Reducción de dimensión: PCA y UMAP

**Pregunta guía:** Con cientos de variables, ¿cómo ver los datos sin perder lo importante?

**Estados:** 70–102 · **duración estimada:** 18:52

### Capítulos (estimados; pegar en la descripción tras grabar)

```text
0:00 Portada y objetivos
0:50 La maldición de la dimensión
2:40 Las distancias se concentran
4:00 PCA: la sombra más extendida
5:21 Máxima varianza, mínimo error
6:02 Formalización: vectores propios
7:50 PCA en 3D
9:13 SVD
10:04 Cargas y gráfico de sedimentación
11:22 Escalar antes de PCA
12:08 El límite lineal de PCA
12:50 UMAP: vecindarios locales
15:04 El grafo difuso y el dibujo
17:15 Mapa de la unidad y ticket
```

### Descripción de YouTube (borrador)

```text
Aprendizaje no supervisado (3/3): Reducción de dimensión: PCA y UMAP

Qué aprenderás en este video:
• Explicar por qué las distancias se concentran en alta dimensión
• Derivar la primera componente principal como la dirección de máxima varianza
• Leer cargas, puntajes y el gráfico de sedimentación (SVD)
• Contrastar PCA (lineal, global) con UMAP (vecindarios locales)

Pregunta guía: Con cientos de variables, ¿cómo ver los datos sin perder lo importante?

Necesitas: los videos 1 y 2: distancias y k-medias.

Capítulos:
0:00 Portada y objetivos
0:50 La maldición de la dimensión
2:40 Las distancias se concentran
4:00 PCA: la sombra más extendida
5:21 Máxima varianza, mínimo error
6:02 Formalización: vectores propios
7:50 PCA en 3D
9:13 SVD
10:04 Cargas y gráfico de sedimentación
11:22 Escalar antes de PCA
12:08 El límite lineal de PCA
12:50 UMAP: vecindarios locales
15:04 El grafo difuso y el dibujo
17:15 Mapa de la unidad y ticket

Lecturas: James et al., An Introduction to Statistical Learning, sec. 12.2 (PCA); Beyer et al. (1999), When is «nearest neighbor» meaningful?; McInnes, Healy y Melville (2018), UMAP; capítulo «t-SNE y UMAP» del libro del curso.

Almacenes y Minería de Datos · Facultad de Ciencias, UNAM.
```

## Narración por estado

### Video 1/3

#### E01 · Aprendizaje no supervisado (1/3)

**Inicio estimado:** 0:00 del video 1. **Animación (MP4 sin voz):** 1.2 s. **Pausa del HTML:** 1.

Hola, soy Diego Villalba, de la Facultad de Ciencias de la UNAM. Este es el primero de tres videos sobre aprendizaje no supervisado. Hoy empezamos por la pregunta que está debajo de todo lo demás: cuando no hay etiquetas, ¿qué significa que dos casos se parezcan? Hablaremos de similitud y distancias. Cada video se puede ver por separado, pero juntos forman una clase completa.

**Presentador:** Portada. Saluda, di el título completo con la numeración 1/3 y deja dos segundos antes de pasar a los objetivos.

#### E02 · Objetivos del video 1

**Inicio estimado:** 0:34 del video 1. **Animación (MP4 sin voz):** 5.2 s. **Pausa del HTML:** 2.

Al terminar este video podrás distinguir el aprendizaje supervisado del no supervisado y nombrar sus dos tareas principales. Podrás enunciar los cuatro axiomas de una métrica y decir qué regla rota motiva cada uno. Vas a separar cuatro ideas que en el software se llaman igual: medida, distancia, similitud y desempeño. Y vas a explicar, con transformaciones del plano, por qué la escala, la correlación y la dirección cambian quién es el vecino de quién. Sólo necesitas vectores, normas y estadística descriptiva.

**Presentador:** Lee los verbos en voz alta. Señala la pregunta guía y la franja de los tres videos.

#### E03 · Con etiquetas: aprender a predecir

**Inicio estimado:** 1:17 del video 1. **Animación (MP4 sin voz):** 6.9 s. **Pausa del HTML:** 3.

Empecemos por ubicarnos. Hasta ahora trabajamos con datos que traen una respuesta: para cada cliente sabemos si compró o no. Eso es aprendizaje supervisado. Tenemos pares x, y, y la meta es aprender una función f que, dado un caso nuevo, prediga su y. La línea que ves separa a quienes compraron de quienes no. Lo importante es que siempre podemos evaluar: comparamos la predicción con la respuesta correcta. Si y es una categoría, clasificamos; si es una cantidad, hacemos regresión.

**Presentador:** Recuerda el árbol de métodos: ¿hay datos etiquetados? Sí → supervisado. Pregunta qué métodos de clasificación conocen ya (k-NN, logística, árboles).

#### E04 · Sin etiquetas: descubrir estructura

**Inicio estimado:** 2:00 del video 1. **Animación (MP4 sin voz):** 7.0 s. **Pausa del HTML:** 4.

Ahora quitemos la columna y. Nos quedan los mismos puntos, pero en gris: sólo tenemos x. ¿Qué podemos aprender así? Mira la nube un momento. Probablemente ves tres grupos. Eso es aprendizaje no supervisado: descubrir patrones, grupos o ejes en los datos sin una respuesta que nos guíe. Nota algo importante: los grupos que aparecen no son las etiquetas de antes. La estructura que encontramos depende de cómo miramos los datos, y no hay una respuesta correcta guardada en algún lado para compararnos.

**Presentador:** Pide que digan cuántos grupos ven antes de que aparezcan los contornos. Subraya que los grupos no coinciden con «compró / no compró».

#### E05 · Dos tareas: agrupar y reducir

**Inicio estimado:** 2:43 del video 1. **Animación (MP4 sin voz):** 11.0 s. **Pausa del HTML:** 5.

Hay dos tareas grandes. Piensa en la matriz de datos X, con n filas, una por caso, y p columnas, una por variable. Agrupar es trabajar con las filas: reunir los casos parecidos en un mismo grupo. Eso es el agrupamiento, o clustering, y lo veremos en el video dos con k-medias y el método jerárquico. Reducir la dimensión es trabajar con las columnas: resumir p variables en unas pocas que conserven lo importante, por ejemplo para poder dibujar los datos. Eso es PCA y UMAP, en el video tres.

**Presentador:** Señala el reordenamiento de filas (izquierda) y la compresión de columnas (derecha). Menciona aplicaciones: subtipos de pacientes, documentos por tema, compresión de imágenes.

#### E06 · Por qué es difícil

**Inicio estimado:** 3:30 del video 1. **Animación (MP4 sin voz):** 10.5 s. **Pausa del HTML:** 6.

¿Por qué es más difícil que el supervisado? Mira el mismo conjunto agrupado con dos, tres y cuatro grupos. Las tres versiones son razonables y nadie nos dice cuál es la correcta. Primero, el objetivo es difuso: muchas veces es análisis exploratorio. Segundo, no hay respuesta correcta para evaluar el resultado. Y tercero, con muchas variables ni siquiera podemos dibujar los datos para revisar a ojo. Pero hay algo que todos los métodos comparten, y por ahí empezamos hoy: todos necesitan decidir qué significa que dos casos sean parecidos.

**Presentador:** Deja que comparen K = 2, 3 y 4. No resuelvas cuál es mejor: eso vuelve en el video 2 con el codo.

#### E07 · ¿Quién se parece más a Ana?

**Inicio estimado:** 4:16 del video 1. **Animación (MP4 sin voz):** 4.1 s. **Pausa del HTML:** 7.

Hagamos esto concreto. Una tienda quiere recomendarle a Ana lo que compran los clientes más parecidos a ella. Tenemos cinco clientes con edad, ingreso en miles, el canal por el que compran y si tienen tarjeta de la tienda. Dos variables son numéricas, una es categórica y otra binaria. Pausa un momento y escribe un nombre: ¿quién se parece más a Ana?

**Presentador:** Pide a cada estudiante que escriba un nombre en papel. No comentes todavía.

#### E08 · Tres reglas, tres respuestas

**Inicio estimado:** 4:50 del video 1. **Animación (MP4 sin voz):** 5.1 s. **Pausa del HTML:** 8.

Veamos tres reglas razonables. Si sólo usamos edad e ingreso, normalizados por su rango, gana Daniel, a 0.118. Si usamos la distancia de Gower, que también cuenta canal y tarjeta, gana Carla, con 0.482. Y si el negocio decide que canal y tarjeta pesen la mitad, vuelve a ganar Daniel, con 0.384. ¿Cuál es la correcta? Ninguna en abstracto. El parecido no se observa: se define.

**Presentador:** Revela las tres columnas una a una. Pregunta quién había escrito Daniel y quién Carla.

#### E09 · Todo algoritmo consume una distancia

**Inicio estimado:** 5:24 del video 1. **Animación (MP4 sin voz):** 5.6 s. **Pausa del HTML:** 9.

Esto importa porque todos los métodos de esta unidad empiezan por una distancia. k-medias usa la euclidiana al cuadrado. El agrupamiento jerárquico y DBSCAN aceptan cualquier matriz de distancias. k vecinos más cercanos y los métodos de anomalías como LOF comparan vecindarios. t-SNE y UMAP construyen un grafo de vecinos. Si la regla de parecido está mal elegida, todo lo que se construye encima hereda el error.

**Presentador:** Señala cada nodo del mapa. Anuncia que k-medias y el jerárquico son el tema del video 2.

#### E10 · Ruta del video 1

**Inicio estimado:** 6:00 del video 1. **Animación (MP4 sin voz):** 3.5 s. **Pausa del HTML:** 10.

Esta es la ruta de hoy. Primero, qué significa medir. Después, por qué una distancia debe cumplir ciertos axiomas. Luego distinguimos conceptos que suelen confundirse: similitud no es lo mismo que distancia. Veremos cómo cambia la distancia cuando transformamos el espacio, en dos y en tres dimensiones. Y al final volvemos con Ana y la distancia de Gower para decidir con argumentos.

**Presentador:** Recorre las seis tarjetas de izquierda a derecha.

#### E11 · Medir: números que respetan la estructura

**Inicio estimado:** 6:33 del video 1. **Animación (MP4 sin voz):** 9.2 s. **Pausa del HTML:** 11.

Antes de hablar de distancias, preguntémonos qué hacemos cuando medimos una vara. Le asignamos un número, pero no cualquier número. Si una vara es más larga, su número debe ser mayor. Y si pegamos dos varas, sus números deben sumarse: 1.5 más 2.5 da 4. Medir es copiar la estructura de los objetos, su orden y su forma de combinarse, en los números.

**Presentador:** Señala la recta numérica y la llave de la concatenación. La tarjeta de la derecha resume las dos reglas.

#### E12 · Medir pares: ¿qué le exigirías a una regla?

**Inicio estimado:** 7:06 del video 1. **Animación (MP4 sin voz):** 6.4 s. **Pausa del HTML:** 12.

Una distancia no mide un objeto: mide la separación de un par. Imagina tres ciudades, A, B y C. Si inventaras una regla de separación, ¿qué condiciones le exigirías para confiar en ella? Pausa y piénsalo. Quizá que nunca sea negativa, que valga cero sólo entre un punto y sí mismo, que ir y volver cueste lo mismo, y que dar un rodeo nunca acorte el camino.

**Presentador:** Pide propuestas al grupo y anótalas en el pizarrón antes de que aparezcan las cuatro preguntas.

#### E13 · Regla rota 1: distancia cero entre casos distintos

**Inicio estimado:** 7:42 del video 1. **Animación (MP4 sin voz):** 8.0 s. **Pausa del HTML:** 13.

Veamos reglas que fallan. Primera: medir a los clientes sólo por su edad. Ana y Fernanda tienen 34 años pero ingresos muy distintos. Esta regla dice que su distancia es cero, así que no puede distinguirlas. Fíjate que lo que hicimos fue aplastar el plano sobre un eje: una proyección. Una regla así se llama pseudométrica. Volveremos a la idea de proyectar.

**Presentador:** Señala cómo ambos puntos caen en el mismo lugar del eje. Anticipa: la proyección reaparece en el video 3 con PCA.

#### E14 · Regla rota 2: ida y vuelta no cuestan lo mismo

**Inicio estimado:** 8:15 del video 1. **Animación (MP4 sin voz):** 6.8 s. **Pausa del HTML:** 14.

Segunda regla rota: medir la distancia con el tiempo de caminata en un cerro. Subir del valle a la cima toma 30 minutos; bajar, 10. La regla depende del sentido, así que no es simétrica. Se llama cuasimétrica. Y no es un ejemplo raro: la divergencia de Kullback-Leibler, que usa t-SNE, tampoco es simétrica.

**Presentador:** Pregunta si conocen otra medida asimétrica antes de mencionar KL.

#### E15 · Regla rota 3: un rodeo más corto

**Inicio estimado:** 8:44 del video 1. **Animación (MP4 sin voz):** 6.8 s. **Pausa del HTML:** 15.

Tercera regla rota, y ésta es importante: elevar al cuadrado la distancia euclidiana, que es justo lo que minimiza k-medias. Tres puntos en una recta: 0, 1 y 2. Ir directo del 0 al 2 cuesta 2 al cuadrado, 4. Dar el rodeo por el 1 cuesta 1 más 1, 2. ¡El rodeo es más corto que el camino directo! Para una regla de separación eso es absurdo. Esta regla es una semimétrica, o simplemente una disimilitud.

**Presentador:** Deja que el grupo diga en voz alta por qué es absurdo. Aclara que k-medias la usa por otra razón (varianza), lo verán en el video 2.

#### E16 · Los cuatro axiomas de una métrica

**Inicio estimado:** 9:24 del video 1. **Animación (MP4 sin voz):** 8.1 s. **Pausa del HTML:** 16.

Ahora sí, la definición. Una métrica cumple cuatro axiomas. Uno: nunca es negativa. Dos: vale cero sólo si los dos puntos son el mismo; eso es lo que violaba la regla de la edad. Tres: es simétrica; eso violaba el cerro. Cuatro: la desigualdad triangular, el rodeo nunca acorta; eso violaba la euclidiana al cuadrado. Cada axioma nace de una regla rota. Las funciones que fallan alguno no son inútiles, pero no podemos pedirles lo que sólo una métrica garantiza.

**Presentador:** Señala cada fila con su regla rota en rojo. Insiste: cumplir los cuatro = métrica.

#### E17 · ¿Para qué tanto rigor?

**Inicio estimado:** 10:06 del video 1. **Animación (MP4 sin voz):** 3.2 s. **Pausa del HTML:** 17.

¿Para qué tanto rigor? Un ejemplo práctico. Buscamos el vecino más cercano de un punto q entre miles de puntos. Ya encontramos uno a distancia 1.2. A la derecha hay una bola con 30 puntos, con centro c y radio 1.6. ¿Hace falta calcular esas 30 distancias? Piénsalo antes de seguir.

**Presentador:** Pregunta al grupo si hace falta calcular las 30 distancias.

#### E18 · Descartar sin calcular

**Inicio estimado:** 10:34 del video 1. **Animación (MP4 sin voz):** 6.2 s. **Pausa del HTML:** 18.

Basta una sola distancia: la de q al centro c, que vale 6.2. Para cualquier punto x dentro de la bola, la desigualdad triangular dice que la distancia de q a x es al menos 6.2 menos 1.6, es decir 4.6. Y 4.6 ya es mayor que 1.2. Descartamos los 30 puntos sin tocarlos. Así funcionan los árboles de bolas y los árboles KD de scikit-learn. Sin el cuarto axioma, darían respuestas equivocadas.

**Presentador:** Escribe la cadena d(q,x) ≥ d(q,c) − d(c,x) ≥ 6.2 − 1.6 = 4.6 > 1.2.

#### E19 · Cuatro objetos que se llaman «métrica»

**Inicio estimado:** 11:12 del video 1. **Animación (MP4 sin voz):** 4.0 s. **Pausa del HTML:** 19.

En el software todo se llama metric, pero son cuatro objetos matemáticos distintos. Una medida asigna tamaño a conjuntos, como el área o la probabilidad, y es aditiva. Una distancia asigna separación a pares y cumple los axiomas. Una similitud asigna parecido a pares: más alto significa más parecido, y no tiene axiomas obligatorios. Y una medida de desempeño evalúa un modelo completo. Intenta clasificar: la silueta, el coseno, el F1, el índice de Jaccard y el área.

**Presentador:** Pide que clasifiquen silueta, coseno, F1, Jaccard y área antes de revelar.

#### E20 · Desempeño no es distancia

**Inicio estimado:** 11:54 del video 1. **Animación (MP4 sin voz):** 2.4 s. **Pausa del HTML:** 20.

La silueta usa distancias entre casos, pero califica una partición completa. El F1 compara predicciones con la verdad. Ninguno responde qué tan lejos están dos casos. Distancia y similitud sí están emparentadas: son las dos caras de comparar pares. ¿Cómo pasar de una a otra?

**Presentador:** Atenúa medida y desempeño; deja visibles distancia y similitud.

#### E21 · De distancia a similitud: el núcleo gaussiano

**Inicio estimado:** 12:18 del video 1. **Animación (MP4 sin voz):** 11.7 s. **Pausa del HTML:** 21.

El puente más usado es el núcleo gaussiano. Convierte una distancia en una similitud: vale 1 cuando la distancia es cero y decae hacia cero cuando los puntos se alejan. El parámetro sigma es el alcance de la vecindad. Si sigma crece, un punto a distancia 2 todavía parece similar; si sigma es pequeño, ya no. Esta campana reaparece en t-SNE y, con otra forma, en UMAP. El camino inverso, uno menos la similitud, no garantiza la desigualdad triangular. Lo veremos con el coseno.

**Presentador:** Mueve σ y pregunta qué pasa con el punto a distancia 2.

#### E22 · Tres maneras honestas de medir

**Inicio estimado:** 13:02 del video 1. **Animación (MP4 sin voz):** 6.0 s. **Pausa del HTML:** 22.

Pasemos a la geometría. Para ir de A a B avanzando 4 cuadras al este y 3 al norte, el taxi recorre 7, el pájaro vuela 5 y el rey del ajedrez, que se mueve en diagonal, necesita 4 movimientos. Las tres son métricas, cumplen los cuatro axiomas, y dicen cosas distintas sobre el mismo par.

**Presentador:** Señala las tres trayectorias: Manhattan, euclidiana y Chebyshev.

#### E23 · La bola unitaria cambia con p

**Inicio estimado:** 13:32 del video 1. **Animación (MP4 sin voz):** 9.7 s. **Pausa del HTML:** 23.

Dibujemos todos los puntos a distancia 1 del centro: la bola unitaria. Con la euclidiana, p igual a 2, es un círculo. Antes de que se mueva, predice: ¿qué forma tendrá con la distancia del taxi, p igual a 1? Es un rombo. Y con p muy grande, la del rey, es un cuadrado.

**Presentador:** Pide la predicción del rombo antes de mover p.

#### E24 · Con p < 1 la bola deja de ser convexa

**Inicio estimado:** 14:01 del video 1. **Animación (MP4 sin voz):** 7.1 s. **Pausa del HTML:** 24.

¿Y con p menor que 1? La bola se vuelve una estrella: deja de ser convexa. Toma u igual a (1, 0) y v igual a (0, 1), los dos dentro de la bola. Con p igual a un medio, su suma mide 4, más que 1 más 1. Falla la desigualdad triangular. La convexidad de la bola y el cuarto axioma son la misma propiedad vista desde dos lados.

**Presentador:** Marca u, v y u + v. Conecta con la regla rota 3.

#### E25 · La familia de Minkowski

**Inicio estimado:** 14:38 del video 1. **Animación (MP4 sin voz):** 7.4 s. **Pausa del HTML:** 25.

Formalicemos. La familia de Minkowski eleva cada diferencia a la p, suma y saca raíz p. Volvamos a Ana y Daniel con edad e ingreso normalizados por rango: las diferencias son 0.111 y 0.041. Manhattan suma: 0.152. La euclidiana compone: 0.118. Chebyshev se queda con la mayor: 0.111. Al crecer p, manda la variable con más diferencia.

**Presentador:** Verifica las tres cuentas en el pizarrón.

#### E26 · Cambiar unidades estira el espacio

**Inicio estimado:** 15:08 del video 1. **Animación (MP4 sin voz):** 4.2 s. **Pausa del HTML:** 26.

Primera transformación: cambiar unidades. Tenemos seis clientes y una consulta q. Con estas unidades, el más cercano es el de la derecha, en verde. Pregunta: si medimos el eje horizontal en una unidad 2.5 veces más chica, ¿sigue siendo el más cercano?

**Presentador:** Pide la predicción antes de estirar el eje.

#### E27 · La escala es un peso implícito

**Inicio estimado:** 15:32 del video 1. **Animación (MP4 sin voz):** 6.6 s. **Pausa del HTML:** 27.

Estiramos el eje x por 2.5. Es una transformación lineal del plano. El círculo verde se vuelve una elipse, el vecino anterior se aleja hasta 2.52 y el nuevo más cercano es el de arriba, a 1.33. Misma fórmula euclidiana, otra respuesta. La escala de cada variable es un peso implícito. Por eso, antes de medir, hay que decidir la escala; lo veremos de nuevo con k-medias y con PCA.

**Presentador:** Subraya: cambiar unidades = dar pesos. Anticipa estandarizar.

#### E28 · Una nube correlacionada

**Inicio estimado:** 16:08 del video 1. **Animación (MP4 sin voz):** 5.4 s. **Pausa del HTML:** 28.

Segunda transformación. Esta nube tiene correlación 0.8. Los puntos a igual a (1, 1) y b igual a (1, menos 1) están a la misma distancia euclidiana del centro, raíz de 2, 1.41: el círculo pasa por los dos. Mirando la nube, ¿cuál de los dos te parece más raro?

**Presentador:** Deja que respondan: b va contra la correlación.

#### E29 · Blanquear: la distancia de Mahalanobis

**Inicio estimado:** 16:36 del video 1. **Animación (MP4 sin voz):** 4.8 s. **Pausa del HTML:** 29.

Aplicamos la transformación sigma a la menos un medio: comprime la dirección larga de la nube y estira la corta hasta dejarla redonda. Ahora a queda cerca, a 1.05, y b queda muy lejos, a 3.16. Esa distancia euclidiana después de transformar es la distancia de Mahalanobis. Toma en cuenta la escala y la correlación de los datos.

**Presentador:** Señala cómo la nube se vuelve redonda.

#### E30 · La bola de Mahalanobis es una elipse

**Inicio estimado:** 17:06 del video 1. **Animación (MP4 sin voz):** 3.6 s. **Pausa del HTML:** 30.

Regresemos al espacio original con la transformación inversa. El círculo verde se convierte en una elipse alineada con la nube: ésa es la bola de Mahalanobis. Formalmente, la distancia de Mahalanobis es la euclidiana de sigma a la menos un medio por x menos y. Esta idea de cambiar cómo miramos explica estandarizar, PCA y Mahalanobis. Guárdala para el video tres.

**Presentador:** Escribe d_M(x, y) = ‖Σ^(−1/2)(x − y)‖.

#### E31 · Tres documentos en el espacio de palabras

**Inicio estimado:** 17:39 del video 1. **Animación (MP4 sin voz):** 5.8 s. **Pausa del HTML:** 31.

Subamos a tres dimensiones. Tres textos contados por palabras: datos, minería y fútbol. d1 es (3, 2, 0). d2 es (6, 4, 0): es d1 escrito dos veces. Y d3 es (0, 1, 3): habla de fútbol. ¿Qué par debería estar más cerca? En euclidiana, d1 y d2 están a 3.61, y d1 y d3 a 4.36. La euclidiana confunde la longitud del texto con su tema.

**Presentador:** Pregunta qué par debería estar más cerca antes de mostrar las distancias.

#### E32 · Mirar sólo la dirección: la esfera

**Inicio estimado:** 18:14 del video 1. **Animación (MP4 sin voz):** 5.4 s. **Pausa del HTML:** 32.

Cambiemos la manera de mirar. Nos quedamos sólo con la dirección de cada vector y lo llevamos a la esfera unitaria. d1 y d2 caen en el mismo punto: son el mismo tema. El ángulo entre d1 y d3 es de 80 grados. Lo que perdimos es la longitud del texto, que aquí no nos interesa.

**Presentador:** Pide que describan qué se perdió al normalizar.

#### E33 · Giro de la esfera

**Inicio estimado:** 18:44 del video 1. **Animación (MP4 sin voz):** 8.4 s. **Pausa del HTML:** 33. **Estado en bucle (giro).**

Demos una vuelta completa a la escena para ver los tres vectores y su proyección sobre la esfera desde todos los ángulos.

**Presentador:** Giro completo en bucle. Deja que la vista haga el trabajo; avanza cuando quieras.

#### E34 · Coseno: similitud, no métrica

**Inicio estimado:** 18:58 del video 1. **Animación (MP4 sin voz):** 9.0 s. **Pausa del HTML:** 34.

Formalicemos. El coseno compara direcciones. Sobre la esfera, la distancia euclidiana entre vectores unitarios y el coseno están atados: el cuadrado de la distancia es 2 por uno menos el coseno. Pero uno menos coseno no es una métrica. Con tres direcciones a 0, 45 y 90 grados, el rodeo cuesta 0.29 más 0.29, unos 0.59, y el camino directo cuesta 1. El ángulo sí cumple los cuatro axiomas.

**Presentador:** Escribe el contraejemplo 0.293 + 0.293 < 1.

#### E35 · ¿Cuántos grupos ves?

**Inicio estimado:** 19:34 del video 1. **Animación (MP4 sin voz):** 2.2 s. **Pausa del HTML:** 35.

Ahora el caso contrario: mirar menos. Desde arriba vemos una sola nube. ¿Cuántos grupos hay?

**Presentador:** Casi todos dirán uno. No los corrijas todavía.

#### E36 · Proyectar nunca aleja

**Inicio estimado:** 19:44 del video 1. **Animación (MP4 sin voz):** 3.8 s. **Pausa del HTML:** 36.

Giramos y aparecen dos grupos separados en la tercera dimensión. Lo que veíamos era una proyección, y proyectar nunca aleja: la distancia entre las proyecciones es menor o igual que la distancia original. Al reducir dimensión las distancias sólo pueden encogerse, y aparecen vecinos falsos. Ya lo vimos con la regla de la edad, y volverá en el video tres.

**Presentador:** Escribe ‖Px − Py‖ ≤ ‖x − y‖.

#### E37 · Giro de los dos grupos

**Inicio estimado:** 20:16 del video 1. **Animación (MP4 sin voz):** 8.4 s. **Pausa del HTML:** 37. **Estado en bucle (giro).**

Una vuelta lenta para ver la separación desde varios ángulos.

**Presentador:** Giro en bucle. Señala los ángulos en que los grupos se enciman.

#### E38 · Volver con Ana: Gower

**Inicio estimado:** 20:24 del video 1. **Animación (MP4 sin voz):** 6.4 s. **Pausa del HTML:** 38.

Volvemos con Ana. Para variables mixtas, la distancia de Gower promedia contribuciones entre 0 y 1: para las numéricas, la diferencia entre el rango; para las categóricas, 0 si coinciden y 1 si no. Con pesos iguales gana Carla, con 0.482, seguida de Beto con 0.508 y Daniel con 0.538. Pero Gower tomó una decisión implícita: un desacuerdo de canal pesa lo mismo que 27 años de diferencia de edad.

**Presentador:** Pregunta qué decisión implícita tomó Gower.

#### E39 · Medir es decidir

**Inicio estimado:** 21:01 del video 1. **Animación (MP4 sin voz):** 4.2 s. **Pausa del HTML:** 39.

El negocio decide que canal y tarjeta pesen la mitad. Con pesos 1, 1, un medio y un medio, las barras se mueven y ahora gana Daniel con 0.384. Ninguna respuesta es la correcta en abstracto: medir es decidir, y la decisión debe ser explícita y estar justificada con el problema.

**Presentador:** Subraya: los pesos se escriben y se justifican.

#### E40 · Reto: ¿con qué medirías el parecido?

**Inicio estimado:** 21:28 del video 1. **Animación (MP4 sin voz):** 2.8 s. **Pausa del HTML:** 40.

Un reto para ti. Para cada conjunto de datos, elige una distancia o similitud y di qué axioma o qué transformación te preocupa: canastas de compra con sí o no, reseñas de texto, sensores correlacionados y clientes con variables mixtas. Pausa el video y escribe tus cuatro respuestas.

**Presentador:** En clase: parejas, 90 segundos. No reveles hasta que cada pareja escriba sus cuatro respuestas.

#### E41 · Respuestas del reto

**Inicio estimado:** 21:54 del video 1. **Animación (MP4 sin voz):** 2.8 s. **Pausa del HTML:** 41.

Para las canastas, Jaccard: que dos clientes no compren lo mismo no informa. Para las reseñas, el coseno: la longitud no es el tema. Para los sensores correlacionados, Mahalanobis: corrige escala y correlación. Y para clientes mixtos, Gower con pesos explícitos. Dos errores frecuentes: usar la euclidiana sobre conteos de texto y usar la coincidencia simple en canastas, donde las coausencias inflan la similitud.

**Presentador:** Pide a una pareja distinta que justifique cada respuesta.

#### E42 · Resumen del video 1

**Inicio estimado:** 22:28 del video 1. **Animación (MP4 sin voz):** 4.6 s. **Pausa del HTML:** 42.

Resumamos. En el aprendizaje no supervisado sólo hay X, no hay y, y las dos tareas son agrupar filas y comprimir columnas. Una métrica cumple cuatro axiomas, y cada uno nace de una regla rota. Medida, distancia, similitud y desempeño son objetos distintos. La escala, la correlación y la dirección cambian quién es vecino de quién. Y medir es decidir. En el siguiente video usamos estas distancias para encontrar grupos: k-medias y agrupamiento jerárquico.

**Presentador:** Cierre del video 1. Lee los cinco renglones y anuncia el video 2.

### Video 2/3

#### E43 · Aprendizaje no supervisado (2/3)

**Inicio estimado:** 0:00 del video 2. **Animación (MP4 sin voz):** 1.7 s. **Pausa del HTML:** 43.

Video dos de tres: agrupamiento, con k-medias y el método jerárquico. Si no viste el primer video, lo mínimo que necesitas es la distancia euclidiana y la idea de que la escala de cada variable funciona como un peso.

**Presentador:** Portada del video 2. Si grabas por separado, empieza aquí con un saludo breve y repite el título completo.

#### E44 · Objetivos del video 2

**Inicio estimado:** 0:22 del video 2. **Animación (MP4 sin voz):** 5.2 s. **Pausa del HTML:** 44.

Al terminar podrás formular k-medias como un problema de optimización: minimizar la variación dentro de los grupos. Podrás ejecutar a mano el algoritmo de Lloyd y explicar por qué converge, y por qué puede quedarse en un mínimo local. Vas a construir y cortar un dendrograma con distintos enlaces. Y podrás elegir entre k-medias, jerárquico y mezclas gaussianas según la forma de los datos.

**Presentador:** Lee los verbos. Señala la pregunta guía: ¿cómo encontrar grupos que nadie etiquetó, y cuántos hay?

#### E45 · ¿Qué hace bueno a un agrupamiento?

**Inicio estimado:** 0:56 del video 2. **Animación (MP4 sin voz):** 9.4 s. **Pausa del HTML:** 45.

Tenemos 48 puntos y queremos tres grupos. Primera propuesta, A: tres franjas verticales. Cada grupo tiene su centroide, la estrella, y cada punto un rayo hacia él. Si sumamos los rayos al cuadrado obtenemos J igual a 111.7. Segunda propuesta, B: tres nubes compactas. Ahora J vale 47.4. Intuitivamente B es mejor, y J lo confirma: un buen agrupamiento tiene poca variación dentro de cada grupo. Los puntos de un grupo se parecen entre sí y se distinguen de los demás grupos.

**Presentador:** Pide que voten A o B antes de mostrar J. Señala que los rayos de B son más cortos.

#### E46 · Medir la variación de un grupo

**Inicio estimado:** 1:38 del video 2. **Animación (MP4 sin voz):** 9.6 s. **Pausa del HTML:** 46.

¿Cómo medimos esa variación? Tomemos un grupo pequeño de cuatro puntos con coordenadas enteras, para hacer las cuentas a mano. Una manera natural es comparar todos los pares: hay seis, y sus distancias al cuadrado son 1, 4, 13, 5, 8 y 9. Suman 40. La definición clásica, W de C k, suma sobre todos los pares ordenados y divide entre el tamaño del grupo. Cada par aparece dos veces, así que W vale un cuarto por 2 por 40: 20.

**Presentador:** Verifica dos distancias en el pizarrón, por ejemplo (1,1)–(4,3): 9 + 4 = 13.

#### E47 · Es lo mismo que mirar al centro

**Inicio estimado:** 2:21 del video 2. **Animación (MP4 sin voz):** 9.5 s. **Pausa del HTML:** 47.

Ahora mira al centro. La media de los cuatro puntos es el centroide, mu igual a (2, 2). Las distancias al cuadrado de cada punto al centroide son 2, 1, 2 y 5: suman 10. Y 20 es exactamente 2 por 10. No es casualidad: en general, la variación por pares es el doble de la suma de cuadrados al centroide. Comparar todos los pares equivale a medir contra el centro, y eso es mucho más barato: n operaciones en vez de n al cuadrado.

**Presentador:** Escribe la identidad W(C_k) = 2 Σ ‖x_i − μ_k‖² y comprueba 20 = 2 × 10.

#### E48 · Minimizar sobre todas las particiones

**Inicio estimado:** 3:06 del video 2. **Animación (MP4 sin voz):** 7.2 s. **Pausa del HTML:** 48.

Entonces k-medias busca la partición en K grupos que minimice la suma de cuadrados dentro de los grupos. ¿Por qué no probamos todas? Mira cuántas formas hay de partir n casos en tres grupos: con 5 casos, 25; con 10, 9 330; con 20, unas 580 millones; con nuestros 48, del orden de 10 a la 22; y con 100 casos, del orden de 10 a la 46. Es un problema discreto y enorme. En la práctica usamos un algoritmo que encuentra un mínimo local.

**Presentador:** Señala que el número crece aproximadamente como K^n / K!.

#### E49 · Lloyd, paso 1: asignar

**Inicio estimado:** 3:50 del video 2. **Animación (MP4 sin voz):** 7.9 s. **Pausa del HTML:** 49.

El algoritmo de Lloyd alterna dos pasos. Empezamos con tres centroides; aquí los puse a propósito mal, juntos en el centro. Paso uno: asignar. Cada punto se va con el centroide más cercano. Las regiones sombreadas muestran quién gana en cada zona del plano: son las regiones de Voronoi, y sus fronteras son las mediatrices entre centroides. Con esta asignación, J vale 367.8.

**Presentador:** Señala una frontera y explica que es la mediatriz entre dos estrellas.

#### E50 · Lloyd, paso 2: actualizar

**Inicio estimado:** 4:24 del video 2. **Animación (MP4 sin voz):** 6.0 s. **Pausa del HTML:** 50.

Paso dos: actualizar. Cada centroide se mueve a la media de los puntos que se le asignaron. Las flechas muestran el salto. Con los mismos grupos pero centroides en la media, J baja de 367.8 a 200.4.

**Presentador:** Señala la gráfica de J a la derecha: un punto por cada medio paso.

#### E51 · Repetir hasta que nada cambie

**Inicio estimado:** 4:44 del video 2. **Animación (MP4 sin voz):** 10.6 s. **Pausa del HTML:** 51.

Ahora repetimos: asignar, actualizar, asignar, actualizar. Mira la gráfica de J: baja poco al principio, porque los centroides todavía compiten por el mismo grupo, y luego cae de golpe cuando cada centroide encuentra su nube. Después de cinco iteraciones la asignación ya no cambia, y J se queda en 47.4. El algoritmo convergió.

**Presentador:** Deja correr la animación. Pide que noten que J nunca sube.

#### E52 · Por qué J nunca sube

**Inicio estimado:** 5:12 del video 2. **Animación (MP4 sin voz):** 9.5 s. **Pausa del HTML:** 52.

¿Por qué J nunca sube? Por los dos pasos. En el paso de asignar, cada punto elige su centroide más cercano, así que ningún rayo puede crecer. En el paso de actualizar, usamos un hecho de estadística: la media es el punto que minimiza la suma de cuadrados. Míralo en una dimensión con cinco puntos: la suma de cuadrados es una parábola en c, y su mínimo está justo en la media, 3.2, donde vale 18.3. Como hay un número finito de particiones y J nunca sube, el algoritmo tiene que detenerse.

**Presentador:** Mueve c y muestra que cualquier otro valor da una suma mayor.

#### E53 · Distinto inicio, distinto resultado

**Inicio estimado:** 6:00 del video 2. **Animación (MP4 sin voz):** 4.4 s. **Pausa del HTML:** 53.

Pero detenerse no significa encontrar el mejor agrupamiento. Aquí están seis corridas desde inicios distintos. Cuatro llegan a J igual a 47.4. Dos se atascan: en ellas un centroide se quedó con dos nubes y otros dos se repartieron una sola, con J de 193.9 y 196.6. Son mínimos locales: ningún paso de Lloyd los mejora. La solución práctica es repetir con varios inicios y quedarse con el menor J.

**Presentador:** Pide que identifiquen qué pasó en los paneles rojos.

#### E54 · k-means++: sembrar lejos

**Inicio estimado:** 6:38 del video 2. **Animación (MP4 sin voz):** 9.0 s. **Pausa del HTML:** 54.

Una mejora muy usada es k-means++. Elige la primera semilla al azar; aquí cayó en el grupo de abajo. Cada semilla siguiente se elige con probabilidad proporcional a la distancia al cuadrado a la semilla más cercana. Los halos muestran esas probabilidades. La siguiente semilla cae arriba con probabilidad 0.44, a la derecha con 0.54, y en el mismo grupo de abajo sólo con 0.02. Sembrar lejos hace muy improbables los mínimos locales que vimos. Es la opción por omisión en scikit-learn, junto con varios inicios.

**Presentador:** Señala que los halos más grandes están lejos de la primera semilla.

#### E55 · ¿Cuántos grupos? El codo

**Inicio estimado:** 7:22 del video 2. **Animación (MP4 sin voz):** 10.4 s. **Pausa del HTML:** 55.

Falta una decisión: K. Corramos k-medias con K de 1 a 7 y grafiquemos el mejor J. De 1 a 2 baja de 463 a 204; de 2 a 3, a 47.4; y después apenas se mueve: 39.5, 31.9, 25.8. Ese quiebre es el codo, y sugiere K igual a 3. Cuidado: J siempre baja al aumentar K; con un grupo por punto valdría cero. Por eso no se elige el K con menor J, sino el punto donde agregar grupos deja de ayudar. Otras herramientas, como la silueta, ayudan a confirmar.

**Presentador:** Pide que predigan dónde estará el codo antes de K = 4.

#### E56 · k-medias en 3D

**Inicio estimado:** 8:10 del video 2. **Animación (MP4 sin voz):** 6.8 s. **Pausa del HTML:** 56.

Las mismas reglas funcionan con más variables. Aquí hay tres variables y tres grupos. Cada punto se asigna al centroide más cercano en el espacio de tres dimensiones, y los centroides son las esferas. Los rayos muestran la asignación. J vale 22.4. Con diez o cien variables el algoritmo es idéntico; lo único que perdemos es la posibilidad de verlo.

**Presentador:** Señala los rayos hacia cada esfera.

#### E57 · Giro de k-medias en 3D

**Inicio estimado:** 8:42 del video 2. **Animación (MP4 sin voz):** 9.4 s. **Pausa del HTML:** 57. **Estado en bucle (giro).**

Demos una vuelta para ver que, desde algunos ángulos, los grupos parecen encimarse, aunque en tres dimensiones están separados.

**Presentador:** Giro en bucle. Conecta con «proyectar nunca aleja» del video 1.

#### E58 · Supuesto 1: la escala decide

**Inicio estimado:** 8:54 del video 2. **Animación (MP4 sin voz):** 8.4 s. **Pausa del HTML:** 58.

k-medias tiene supuestos. El primero es la escala. A la izquierda, dos grupos claros, uno arriba y otro abajo. Ahora medimos la variable horizontal en una unidad ocho veces más chica, por ejemplo una medida más fina. Los mismos datos se estiran a lo ancho, y k-medias, que usa la euclidiana, ahora corta a la mitad en x. Coincide sólo en 71 por ciento con los grupos reales. La variable con números más grandes manda. Por eso casi siempre se estandariza antes de agrupar.

**Presentador:** Recuerda el estiramiento del video 1: la escala es un peso implícito.

#### E59 · Supuesto 2: grupos redondos

**Inicio estimado:** 9:38 del video 2. **Animación (MP4 sin voz):** 5.5 s. **Pausa del HTML:** 59.

El segundo supuesto es la forma. k-medias asigna cada punto al centroide más cercano, así que la frontera entre dos grupos es siempre una recta: la mediatriz. Con estas dos lunas entrelazadas, k-medias corta en diagonal y acierta en 75 por ciento de los puntos. Funciona bien con grupos redondos y de tamaño parecido. Para formas como éstas conviene el agrupamiento jerárquico con enlace simple, DBSCAN, o mezclas con covarianzas libres.

**Presentador:** Señala la frontera recta entre las dos regiones.

#### E60 · Agrupamiento suave: mezclas gaussianas

**Inicio estimado:** 10:16 del video 2. **Animación (MP4 sin voz):** 6.9 s. **Pausa del HTML:** 60.

Hasta ahora cada punto pertenece a un solo grupo: es agrupamiento duro. Una alternativa es el agrupamiento basado en modelos. Suponemos que los datos vienen de una mezcla de distribuciones, aquí dos gaussianas, cada una con su propia elipse. Así, cada punto tiene una probabilidad de pertenecer a cada grupo. El punto marcado está en la zona de traslape: 0.53 para el grupo uno y 0.47 para el dos. El color de cada punto mezcla los dos colores según esas probabilidades. Es agrupamiento suave.

**Presentador:** Señala que las elipses tienen orientaciones distintas: algo que k-medias no puede representar.

#### E61 · Un árbol en vez de una partición

**Inicio estimado:** 11:00 del video 2. **Animación (MP4 sin voz):** 4.9 s. **Pausa del HTML:** 61.

Pasemos al agrupamiento jerárquico. En vez de una partición con K fijo, construye un árbol llamado dendrograma. Tenemos nueve puntos numerados, y a la derecha el árbol vacío. Cada hoja del árbol es un caso. El eje vertical será la distancia a la que se fusionan los grupos.

**Presentador:** Pide que adivinen qué par se fusionará primero.

#### E62 · Fusionar el par más cercano

**Inicio estimado:** 11:26 del video 2. **Animación (MP4 sin voz):** 8.6 s. **Pausa del HTML:** 62.

El algoritmo aglomerativo empieza con cada caso como su propio grupo y fusiona, una y otra vez, los dos grupos más cercanos. La altura de la unión en el dendrograma es su distancia. Primero se unen 2 y 4, a 0.58. Luego el 3 se une a ese grupo, a 1.06. Después 5 y 6, también a 1.06, y el 7 se les une a 1.22. Fíjate cómo crecen a la vez el contorno en el plano y las ramas del árbol.

**Presentador:** Señala la línea punteada: la distancia que define la fusión.

#### E63 · Enlace completo: el par más lejano

**Inicio estimado:** 12:08 del video 2. **Animación (MP4 sin voz):** 7.4 s. **Pausa del HTML:** 63.

¿Cómo medimos la distancia entre dos grupos? Aquí usamos el enlace completo: la distancia entre sus dos puntos más lejanos. Esa es la línea punteada. Siguen 8 y 9 a 2.62; el 1 se une al grupo de abajo a 2.87; los grupos de la derecha se unen a 3.49; y al final todo se une en la raíz, a 6.81.

**Presentador:** Repite el ciclo en voz alta: buscar el par más cercano, fusionar, registrar la altura.

#### E64 · La altura mide; el orden horizontal no

**Inicio estimado:** 12:41 del video 2. **Animación (MP4 sin voz):** 8.0 s. **Pausa del HTML:** 64.

Un error muy común al leer dendrogramas: mirar la cercanía horizontal. Las hojas 4 y 7 están juntas en el dibujo, pero sólo se unen en la raíz, a 6.81: son de los casos más distintos. Lo que mide la similitud es la altura a la que se fusionan dos ramas. De hecho, podemos girar cualquier rama sin cambiar el árbol: el orden de izquierda a derecha es arbitrario.

**Presentador:** Señala los puntos 4 y 7 en el plano: están lejos.

#### E65 · Un corte horizontal = una partición

**Inicio estimado:** 13:18 del video 2. **Animación (MP4 sin voz):** 12.2 s. **Pausa del HTML:** 65.

¿Cómo obtenemos grupos? Con un corte horizontal. Los grupos son las ramas separadas por debajo del corte. Cortando a 5 obtenemos dos grupos; a 3.2, tres; a 2.7, cuatro; y a 1.15, seis. Un solo árbol nos da todos los valores de K, y no hay que fijarlo antes de correr el algoritmo. Pero sí hay que decidir dónde cortar.

**Presentador:** Pregunta dónde cortarían ellos y por qué: un salto grande de altura sugiere un buen corte.

#### E66 · Cuatro maneras de enlazar

**Inicio estimado:** 13:50 del video 2. **Animación (MP4 sin voz):** 5.0 s. **Pausa del HTML:** 66.

La distancia entre dos grupos, el enlace, se puede definir de varias maneras. Con estos dos grupos de tres puntos: el enlace completo usa el par más lejano, 4.48. El simple usa el par más cercano, 2.24. El promedio promedia los nueve pares, 3.38. Y el de centroide mide entre las medias, 3.30. El simple siempre es el menor y el completo el mayor, con el promedio en medio.

**Presentador:** Pide que verifiquen el orden simple ≤ promedio ≤ completo.

#### E67 · Distinto enlace, distintos grupos

**Inicio estimado:** 14:26 del video 2. **Animación (MP4 sin voz):** 6.2 s. **Pausa del HTML:** 67.

La elección del enlace cambia los grupos. Volvamos a las lunas. Con enlace simple, el árbol se arma uniendo vecinos encadenados, y al cortarlo en dos recupera las dos lunas perfectamente. Con enlace completo, que prefiere grupos compactos, el corte en dos acierta sólo en 77 por ciento. Mira también la forma de los dendrogramas: el simple tiende a escalonarse. El enlace simple sigue cadenas, lo que aquí ayuda, pero con ruido puede encadenar grupos que deberían estar separados.

**Presentador:** Advierte el efecto cadena del enlace simple con datos ruidosos.

#### E68 · ¿Cuál usar?

**Inicio estimado:** 15:08 del video 2. **Animación (MP4 sin voz):** 5.0 s. **Pausa del HTML:** 68.

Comparemos. k-medias necesita K antes, supone grupos redondos, usa la euclidiana al cuadrado, asigna de forma dura y es rápido. El jerárquico no necesita K antes, la forma de los grupos depende del enlace, acepta cualquier matriz de distancias, incluso Gower, pero guarda n al cuadrado distancias en memoria. Las mezclas gaussianas necesitan K, modelan elipses y asignan de forma suave. En los tres, la distancia y la escala se deciden antes, como vimos en el video uno.

**Presentador:** Pregunta qué método usarían para 10 000 clientes con variables mixtas (Gower + jerárquico en una muestra, o k-prototipos).

#### E69 · Resumen del video 2

**Inicio estimado:** 15:48 del video 2. **Animación (MP4 sin voz):** 4.6 s. **Pausa del HTML:** 69.

Resumamos. k-medias minimiza la suma de cuadrados de cada punto a su centroide. El algoritmo de Lloyd alterna asignar al centroide más cercano y mover el centroide a la media. J nunca sube, pero el mínimo puede ser local, así que usamos k-means++ y varios inicios. El jerárquico fusiona de abajo hacia arriba, y la altura del dendrograma es la distancia. Y el enlace y la escala cambian los grupos. En el siguiente video, la otra tarea: reducir la dimensión, con PCA y UMAP.

**Presentador:** Cierre del video 2. Anuncia el video 3.

### Video 3/3

#### E70 · Aprendizaje no supervisado (3/3)

**Inicio estimado:** 0:00 del video 3. **Animación (MP4 sin voz):** 1.7 s. **Pausa del HTML:** 70.

Video tres de tres: reducción de dimensión, con PCA y UMAP. Si no viste los anteriores, necesitas la distancia euclidiana, la idea de proyectar y el algoritmo de k-medias.

**Presentador:** Portada del video 3. Si grabas por separado, empieza aquí con un saludo breve y repite el título completo.

#### E71 · Objetivos del video 3

**Inicio estimado:** 0:16 del video 3. **Animación (MP4 sin voz):** 5.2 s. **Pausa del HTML:** 71.

Al terminar podrás explicar por qué las distancias se concentran cuando hay muchas variables. Podrás derivar la primera componente principal como la dirección de máxima varianza. Vas a leer cargas, puntajes y el gráfico de sedimentación, y a conectar todo con la descomposición en valores singulares. Y podrás contrastar PCA, que es lineal y global, con UMAP, que confía en vecindarios locales.

**Presentador:** Lee los verbos. Pregunta guía: con cientos de variables, ¿cómo ver los datos sin perder lo importante?

#### E72 · Dardos sobre un cuadrado

**Inicio estimado:** 0:50 del video 3. **Animación (MP4 sin voz):** 6.1 s. **Pausa del HTML:** 72.

Empecemos con un experimento mental. Lanzamos dardos al azar sobre un cuadrado que tiene un círculo inscrito. ¿Qué fracción cae dentro del círculo? Haz tu estimación antes de ver los dardos. Cae cerca de 80 por ciento; el valor exacto es pi cuartos, 78.5 por ciento.

**Presentador:** Pide la estimación antes de lanzar los dardos.

#### E73 · Una esfera dentro de un cubo

**Inicio estimado:** 1:14 del video 3. **Animación (MP4 sin voz):** 6.6 s. **Pausa del HTML:** 73.

Ahora en tres dimensiones: una esfera dentro de un cubo. ¿La fracción sube o baja? Baja: ahora hay ocho esquinas, y la esfera ocupa sólo 52.4 por ciento del cubo.

**Presentador:** Señala el espacio entre la esfera y cada vértice.

#### E74 · Giro de la esfera en el cubo

**Inicio estimado:** 1:32 del video 3. **Animación (MP4 sin voz):** 8.4 s. **Pausa del HTML:** 74. **Estado en bucle (giro).**

Una vuelta completa: la esfera parece llenar el cubo, pero cada vértice queda lejísimos de ella.

**Presentador:** Giro en bucle. Avanza cuando el grupo lo haya visto.

#### E75 · ¿Cuánto del cubo ocupa la bola?

**Inicio estimado:** 1:42 del video 3. **Animación (MP4 sin voz):** 7.1 s. **Pausa del HTML:** 75.

Sigamos sin poder dibujar. En p dimensiones el cubo tiene 2 a la p esquinas, y la bola ocupa una fracción que se desploma: en 10 dimensiones, 0.25 por ciento; en 20, dos cienmillonésimas. Casi todo el volumen del cubo está en las esquinas, lejos del centro.

**Presentador:** Muestra la fórmula sólo después de las barras.

#### E76 · Casi todo es cáscara

**Inicio estimado:** 2:07 del video 3. **Animación (MP4 sin voz):** 7.1 s. **Pausa del HTML:** 76.

Segundo efecto, dentro de la propia bola. ¿Qué fracción del volumen está en la cáscara exterior, del 95 al 100 por ciento del radio? En dos dimensiones, menos del 10 por ciento. En 50 dimensiones, 92 por ciento. En 100, 99.4 por ciento. Es como una naranja que es casi pura cáscara: en alta dimensión todos los puntos están en el borde.

**Presentador:** Pide una predicción para p = 50 antes de mostrar la barra.

#### E77 · Las distancias se concentran

**Inicio estimado:** 2:40 del video 3. **Animación (MP4 sin voz):** 9.2 s. **Pausa del HTML:** 77.

La consecuencia para nosotros: las distancias se concentran. Tomemos las distancias de un punto a 500 puntos al azar, divididas entre su promedio. En dos dimensiones hay vecinos cercanos y lejanos. En mil dimensiones, todos están casi a la misma distancia. El cociente entre la diferencia del más lejano y el más cercano y la distancia del más cercano pasa de 82 a 0.12: el más lejano está apenas 12 por ciento más lejos que el más cercano.

**Presentador:** Señala cómo se estrechan los histogramas.

#### E78 · Cuando el más cercano deja de serlo

**Inicio estimado:** 3:21 del video 3. **Animación (MP4 sin voz):** 6.8 s. **Pausa del HTML:** 78.

Esto tiene un nombre y una demostración: Beyer y colaboradores, 1999. Si la dispersión relativa de las distancias tiende a cero, el cociente entre el vecino más lejano y el más cercano tiende a uno. ¿Qué hacemos? Elegir variables, reducir la dimensión y, sobre todo, notar que los datos reales no llenan el cubo: suelen vivir cerca de una superficie de pocas dimensiones. Encontrar esa superficie es la idea de PCA y de UMAP.

**Presentador:** Conecta con k-medias: con distancias concentradas, todos los centroides están casi igual de lejos.

#### E79 · ¿Con una sola variable alcanza?

**Inicio estimado:** 4:00 del video 3. **Animación (MP4 sin voz):** 8.6 s. **Pausa del HTML:** 79.

Empecemos con dos variables y preguntemos si una sola alcanza. Si conservamos sólo x1, las sombras de los puntos sobre ese eje tienen varianza 3.10 de un total de 4.68: guardamos 66 por ciento. Pero si proyectamos sobre una dirección nueva, inclinada, la varianza sube a 4.33, 93 por ciento. La selección de variables, como el lasso, elige columnas usando una respuesta y. PCA no necesita y: combina las columnas en direcciones nuevas.

**Presentador:** Señala que la varianza total es la suma de las varianzas de x1 y x2.

#### E80 · Buscar la sombra más extendida

**Inicio estimado:** 4:38 del video 3. **Animación (MP4 sin voz):** 10.0 s. **Pausa del HTML:** 80.

¿Cuál es la mejor dirección? Giremos la recta y miremos la varianza de las sombras. A la derecha graficamos esa varianza contra el ángulo. Con 0 grados es 3.10; al girar sube, llega a un máximo y vuelve a bajar. El máximo está en 33.9 grados, con varianza 4.33. Esa dirección es la primera componente principal: la sombra más extendida de la nube. Si viste el video de Fisher, es la misma idea de buscar la mejor sombra, pero sin etiquetas.

**Presentador:** Pide que predigan el ángulo del máximo mirando la nube.

#### E81 · Máxima varianza = mínimo error

**Inicio estimado:** 5:21 del video 3. **Animación (MP4 sin voz):** 8.4 s. **Pausa del HTML:** 81.

Hay otra forma de verlo. Para cada punto, el cuadrado de su distancia al origen se parte, por Pitágoras, en el cuadrado de su sombra más el cuadrado del error perpendicular, las líneas rojas. La varianza total, 4.68, es fija. Así que cuando la varianza conservada sube, el error baja, y viceversa. En el óptimo conservamos 4.33 y el error es apenas 0.34. La recta que más conserva es la misma que menos se equivoca al reconstruir los datos.

**Presentador:** Mueve el ángulo y muestra cómo las barras intercambian longitud.

#### E82 · La primera componente principal

**Inicio estimado:** 6:02 del video 3. **Animación (MP4 sin voz):** 8.8 s. **Pausa del HTML:** 82.

Formalicemos. La primera componente es la combinación lineal Z1 igual a phi 11 por X1 más phi 21 por X2, y así hasta phi p1 por Xp. Los coeficientes phi son las cargas, y les pedimos que sus cuadrados sumen uno; si no, la varianza crecería sin límite. Con datos centrados, buscamos las cargas que maximizan la varianza de Z1. Eso es phi transpuesta S phi, con S la matriz de covarianzas, y con multiplicadores de Lagrange llegamos a S phi igual a lambda phi: la primera carga es el vector propio de mayor valor propio. Aquí phi 1 es (0.83, 0.56), lambda 1 es 4.33, lambda 2 es 0.34, y la primera componente explica 92.7 por ciento.

**Presentador:** Deriva el lagrangiano en el pizarrón si hay tiempo: ∇(φᵀSφ − λ(φᵀφ − 1)) = 0.

#### E83 · La segunda componente

**Inicio estimado:** 7:04 del video 3. **Animación (MP4 sin voz):** 11.4 s. **Pausa del HTML:** 83.

La segunda componente es la combinación de máxima varianza entre todas las que no están correlacionadas con la primera. Eso equivale a pedir que su dirección sea perpendicular a phi 1. Si rotamos la nube para alinear phi 1 con el eje horizontal, la correlación, que era 0.83, desaparece. En los nuevos ejes, Z1 y Z2, la covarianza es diagonal: 4.33 y 0.34. Y si además dividimos cada Z entre la raíz de su valor propio, blanqueamos la nube: eso es la distancia de Mahalanobis del video uno.

**Presentador:** Señala que PCA es una rotación: no deforma la nube.

#### E84 · El plano que mejor resume la nube

**Inicio estimado:** 7:50 del video 3. **Animación (MP4 sin voz):** 7.6 s. **Pausa del HTML:** 84.

Ahora en tres dimensiones. Estos puntos forman tres grupos y viven cerca de un plano inclinado. PCA encuentra ese plano: lo generan las dos primeras componentes, en turquesa y morado. La tercera, en rojo, es perpendicular. Las líneas grises son los errores, las distancias de cada punto al plano. La primera componente explica 54.4 por ciento de la varianza, la segunda 43.7, y la tercera sólo 1.9: casi puro ruido.

**Presentador:** Señala el plano y las tres flechas.

#### E85 · Giro del plano

**Inicio estimado:** 8:26 del video 3. **Animación (MP4 sin voz):** 9.4 s. **Pausa del HTML:** 85. **Estado en bucle (giro).**

Una vuelta completa: desde un lado el plano se ve como una línea, y desde arriba se ven los tres grupos.

**Presentador:** Giro en bucle. Pide que noten el ángulo en que el plano se ve de canto.

#### E86 · De tres variables a dos puntajes

**Inicio estimado:** 8:39 del video 3. **Animación (MP4 sin voz):** 6.6 s. **Pausa del HTML:** 86.

Proyectemos cada punto sobre el plano y luego giremos el plano hasta la pantalla. Lo que queda son los puntajes, Z1 y Z2: dos números por caso en vez de tres. Los tres grupos siguen separados y conservamos 98.1 por ciento de la varianza. Con cien variables haríamos lo mismo: proyectar sobre las primeras componentes para poder ver, y para agrupar con menos ruido.

**Presentador:** Conecta con el video 2: k-medias sobre los puntajes.

#### E87 · La descomposición en valores singulares

**Inicio estimado:** 9:13 del video 3. **Animación (MP4 sin voz):** 7.8 s. **Pausa del HTML:** 87.

¿Cómo se calcula en la práctica? Con la descomposición en valores singulares. La matriz centrada X, de n por p, se escribe como U por D por V transpuesta. Las columnas de V son las cargas, los ejes. U por D son los puntajes Z de cada caso. Y los valores d en la diagonal de D dicen cuánto se estira cada eje. Además, X transpuesta X es V D cuadrada V transpuesta, así que los valores propios de la covarianza son d al cuadrado entre n. En nuestro ejemplo 3D, d vale 10.2, 9.2 y 1.9.

**Presentador:** Señala qué bloque es cada objeto. Menciona que la SVD es numéricamente más estable que diagonalizar XᵀX.

#### E88 · Interpretar las cargas

**Inicio estimado:** 10:04 del video 3. **Animación (MP4 sin voz):** 7.2 s. **Pausa del HTML:** 88.

Las cargas dicen qué resume cada componente. Tomemos calificaciones de 120 estudiantes en seis materias, estandarizadas. En la primera componente, que explica 60 por ciento, todas las cargas son positivas y parecidas, alrededor de 0.4: es un rendimiento general. En la segunda, con 24 por ciento, las ciencias tienen cargas positivas y las humanidades negativas: es un contraste entre perfiles. Un puntaje alto en Z2 significa mejor en ciencias que en humanidades.

**Presentador:** Pregunta qué significaría un puntaje Z2 muy negativo.

#### E89 · ¿Cuántas componentes?

**Inicio estimado:** 10:42 del video 3. **Animación (MP4 sin voz):** 10.7 s. **Pausa del HTML:** 89.

¿Cuántas componentes conservar? La proporción de varianza explicada por la componente m es su valor propio entre la suma de todos. A la izquierda, el gráfico de sedimentación: 60, 24 y luego valores pequeños. El codo está en dos. A la derecha, la proporción acumulada: con dos componentes conservamos 84.5 por ciento. No hay una regla única; se combina el codo con un umbral razonable de varianza acumulada y con lo que se quiera hacer después.

**Presentador:** Compara con el codo de k-medias del video 2.

#### E90 · Antes de PCA: la escala

**Inicio estimado:** 11:22 del video 3. **Animación (MP4 sin voz):** 10.2 s. **Pausa del HTML:** 90.

Un cuidado esencial: centrar y poner las variables en la misma escala. Aquí hay estatura en metros y peso en kilos. La varianza de la estatura es 0.0078; la del peso, 56.3. Sin escalar, la primera componente es casi sólo peso: (0.007, 1.000). No porque el peso sea más importante, sino porque sus números son más grandes. Si estandarizamos, la primera componente pasa a (0.71, 0.71): las dos variables, que tienen correlación 0.62, pesan igual. Lo mismo pasa si una variable está en kilómetros y otra en metros.

**Presentador:** Conecta con el supuesto de escala de k-medias.

#### E91 · El límite de PCA

**Inicio estimado:** 12:08 del video 3. **Animación (MP4 sin voz):** 6.1 s. **Pausa del HTML:** 91.

PCA tiene un límite: es lineal. Tomemos el rollo de papel que veremos en seguida y apliquemos PCA con dos componentes. PCA elige el plano de la espiral, así que la hoja sigue enrollada: vueltas vecinas parecen cercanas aunque sobre la hoja estén lejos, y la altura de la hoja se pierde por completo; en cada trazo hay ocho puntos encimados. Una sombra plana no puede desenrollar. PCA es lineal y global. Para esto necesitamos algo no lineal y local: UMAP.

**Presentador:** Señala que los colores van del centro al borde: el orden se conserva en la espiral, pero no se desenrolla.

#### E92 · Una hoja enrollada en 3D

**Inicio estimado:** 12:50 del video 3. **Animación (MP4 sin voz):** 5.0 s. **Pausa del HTML:** 92.

Los datos reales suelen vivir sobre una superficie doblada dentro de un espacio grande. Este rollo de papel tiene puntos coloreados desde el centro, en azul, hasta el borde, en dorado. Los dos puntos marcados, ¿son vecinos?

**Presentador:** Pregunta si los dos puntos marcados son vecinos.

#### E93 · Por el aire contra sobre la hoja

**Inicio estimado:** 13:10 del video 3. **Animación (MP4 sin voz):** 4.4 s. **Pausa del HTML:** 93.

Por el aire, la línea roja, están cerca: a 6.3. Pero caminando sobre la hoja, en verde, están a 68.6, porque hay que dar una vuelta completa. La distancia euclidiana en tres dimensiones mezcla capas distintas. La que importa es la que se recorre sobre la hoja. Y fíjate en algo clave: en distancias cortas, el aire y la hoja casi coinciden.

**Presentador:** Subraya: en lo local la euclidiana sí es confiable.

#### E94 · Sólo creer en las distancias cortas

**Inicio estimado:** 13:44 del video 3. **Animación (MP4 sin voz):** 3.4 s. **Pausa del HTML:** 94.

Ésa es la idea central de UMAP: sólo creer en las distancias cortas. Cada punto se conecta con sus cinco vecinos más cercanos. Las aristas siguen la hoja y ninguna salta a la otra capa. El grafo ya sabe que los dos puntos marcados están lejos.

**Presentador:** Señala que ninguna arista cruza entre capas.

#### E95 · Giro del grafo

**Inicio estimado:** 14:08 del video 3. **Animación (MP4 sin voz):** 9.4 s. **Pausa del HTML:** 95. **Estado en bucle (giro).**

Una vuelta al grafo: las aristas sólo unen puntos de la misma capa.

**Presentador:** Giro en bucle.

#### E96 · Cada punto con su propia regla

**Inicio estimado:** 14:18 del video 3. **Animación (MP4 sin voz):** 8.8 s. **Pausa del HTML:** 96.

¿Qué tan fuerte es cada arista? Cada punto usa su propia regla. Un ejemplo pequeño: cinco puntos en una recta, en 0, 1, 3, 5 y 6, con tres vecinos. Para A, rho es 1, la distancia a su vecino más cercano: ese vecino recibe peso 1, sin importar qué tan lejos esté. Después el peso decae con un ritmo sigma, elegido para que la suma de los pesos sea logaritmo base 2 de 3, 1.585. Aquí sigma vale 2.27 y los pesos son 1, 0.414 y 0.171.

**Presentador:** Verifica 1 + 0.414 + 0.171 ≈ 1.585.

#### E97 · El grafo difuso de UMAP

**Inicio estimado:** 15:04 del video 3. **Animación (MP4 sin voz):** 6.8 s. **Pausa del HTML:** 97.

Formalicemos el grafo. Restar rho i garantiza que nadie quede aislado, incluso en zonas dispersas. Sigma i se ajusta para que todos tengan el mismo número efectivo de vecinos. Como el peso de i a j puede ser distinto del de j a i, se combinan como una unión difusa: la probabilidad de que exista al menos una de las dos aristas.

**Presentador:** Escribe la unión difusa w_ij + w_ji − w_ij·w_ji.

#### E98 · Desenrollar conservando vecinos

**Inicio estimado:** 15:37 del video 3. **Animación (MP4 sin voz):** 8.1 s. **Pausa del HTML:** 98.

Ahora el dibujo. UMAP busca posiciones en dos dimensiones cuyo grafo se parezca al grafo difuso: los vecinos se atraen y los no vecinos se repelen. Aquí mostramos el objetivo ideal: la hoja desenrollada, con el color en orden. En datos reales el resultado es aproximado y depende de la semilla y de los parámetros.

**Presentador:** Aclara que la animación muestra el objetivo, no una corrida real de umap-learn.

#### E99 · Atraer vecinos, repeler al resto

**Inicio estimado:** 16:06 del video 3. **Animación (MP4 sin voz):** 7.2 s. **Pausa del HTML:** 99.

Formalicemos el dibujo. En dos dimensiones, la similitud usa una curva de cola pesada con parámetros a y b, que fija min dist. El costo es una entropía cruzada: el primer término atrae a los vecinos, donde v es alto, y el segundo repele a los no vecinos, donde uno menos v es alto. El parámetro n neighbors controla qué tan local es la regla.

**Presentador:** Señala qué término atrae y cuál repele.

#### E100 · UMAP no mide: dibuja vecindarios

**Inicio estimado:** 16:41 del video 3. **Animación (MP4 sin voz):** 3.1 s. **Pausa del HTML:** 100.

Cerremos la idea con los axiomas del video uno. UMAP no construye una métrica global: cada punto tiene su propia regla, y el dibujo sólo promete conservar vecindarios. Por eso los tamaños de los grupos y las distancias entre grupos de un mapa de UMAP no se interpretan. Si quieres agrupar con UMAP, reduce a 5 o 10 dimensiones y usa un método de densidad.

**Presentador:** Muestra qué sí y qué no se lee en un mapa de UMAP.

#### E101 · Mapa de la unidad

**Inicio estimado:** 17:15 del video 3. **Animación (MP4 sin voz):** 4.9 s. **Pausa del HTML:** 101.

Juntemos los tres videos. Antes de cualquier algoritmo hay que representar los datos, con sus tipos de variable, y escalarlos con pesos explícitos. Luego medir, preguntándonos si la medida es una métrica. Si hay muchas variables, reducir con PCA o UMAP. Después agrupar, con k-medias o un árbol. Y al final evaluar, con una medida de desempeño como la silueta, que no es una distancia. Cuatro ideas para llevarte: el parecido es una decisión; k-medias minimiza la variación interna y el jerárquico da todos los K; PCA busca la sombra de máxima varianza; y en alta dimensión, UMAP confía en lo local.

**Presentador:** Recorre las seis tarjetas y lee las cuatro ideas.

#### E102 · Ticket de salida

**Inicio estimado:** 18:08 del video 3. **Animación (MP4 sin voz):** 4.6 s. **Pausa del HTML:** 102.

Antes de irte, responde cuatro preguntas. Uno: da una similitud que no sea métrica y di qué axioma falla. Dos: ¿por qué el J de k-medias nunca sube, pero puede quedarse alto? Tres: ¿qué pasa con la primera componente si una variable está en metros y otra en kilómetros? Y cuatro: ¿por qué no se leen las distancias entre grupos en un mapa de UMAP? Gracias por acompañarme en esta serie; nos vemos en la siguiente, con DBSCAN y cómo evaluar un agrupamiento.

**Presentador:** Ticket en una hoja. Despídete y anuncia la siguiente clase.

## Supuestos y fuentes para preparar respuestas

Los números de los ejemplos salen de `sections/data.py` (video 1, mismos valores
que el capítulo del libro) y `sections/data_cluster.py` (videos 2 y 3), con
semillas fijas. `validar_calculos.py` los contrasta con SciPy: k-medias contra
`kmeans2` con k-means++, alturas y cortes del dendrograma contra `linkage` y
`fcluster`, y valores propios contra la SVD. El desenrollado de UMAP muestra el
objetivo ideal, no una corrida concreta de `umap-learn`.
