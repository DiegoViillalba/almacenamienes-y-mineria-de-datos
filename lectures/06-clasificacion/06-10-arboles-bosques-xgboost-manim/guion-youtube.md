# Guion de grabación · Árboles y bosques

Serie de **dos videos** para YouTube y para clase · Diego Villalba · Facultad de Ciencias, UNAM.
Sigue el hilo argumental de la lección 6 de CME 250 (Stanford): árboles de regresión y
clasificación, poda, bagging y bosques aleatorios; agrega una introducción a XGBoost.

**63 estados** (66 cortes del HTML: el ejercicio revela tres respuestas),
con narración completa y notas generadas desde `narracion.json`. El orden se verifica
contra `slides/ArbolesBosques.json`. Las notas del HTML (tecla `S`) contienen este mismo
texto y las indicaciones del presentador.

| Video | Título de YouTube | Estados | Duración estimada |
|---|---|---|---|
| 1/2 | **Árboles y bosques (1/2): Árboles de decisión: regiones, poda e impureza** | 01–33 | 24:27 |
| 2/2 | **Árboles y bosques (2/2): Bagging, bosques aleatorios e introducción a XGBoost** | 34–63 | 20:54 |

Cada video se puede ver por separado: abre con portada y objetivos y cierra con un
resumen (video 1) o con comparación, ejercicio y cierre (video 2). El texto hablado
completo tiene 5189 palabras.

**Tiempos estimados**: cada estado dura lo mayor entre su animación y su narración a
120 palabras por minuto (más dos segundos de transición). Son una guía para el ensayo y
para los capítulos; **reemplázalos por los reales tras grabar**.

## Preparar la grabación

- Abrir el HTML, usar `S` para notas y grabar sólo la presentación.
- Grabar cada video por separado: del estado de portada a su último estado.
- Avanzar, dejar que termine la construcción y explicar el fotograma estable. Durante los
  giros de cámara en 3D, acompañar con la voz el objeto que cambia.
- Las invitaciones a pausar (estados 04, 19, 25 y 62) dejan de 3 a 20 segundos; en el
  ejercicio, avanzar tres veces para revelar las respuestas.
- Si se usa el MP4 en un editor, prolongar los fotogramas estables hasta cubrir la
  narración: el archivo sólo contiene animaciones, sin voz ni música.

## Video 1/2 · Árboles y bosques (1/2): Árboles de decisión: regiones, poda e impureza

**Pregunta guía:** ¿Cómo puede una pila de preguntas de sí o no aproximar una función?

**Estados:** 01–33 · **duración estimada:** 24:27

### Capítulos (estimados; pegar en la descripción tras grabar)

```text
0:00 Portada y objetivos
1:30 Dónde viven los árboles
2:20 Estratificar el espacio
5:26 Un árbol es una superficie en escalones
6:56 Árbol contra plano
7:46 El objetivo: RSS por cajas
9:02 Partición binaria recursiva (voraz)
10:56 Particiones imposibles
11:30 Sobreajuste y criterios de paro
13:39 Poda de costo-complejidad
15:06 Validación cruzada para α
16:32 Árboles de clasificación
17:18 Error, Gini y entropía
20:28 La cúpula con tres clases
22:08 Árbol contra logística
22:54 Ventajas, desventajas e inestabilidad
23:42 Resumen
```

### Descripción de YouTube (borrador)

```text
Árboles y bosques (1/2): Árboles de decisión: regiones, poda e impureza

Qué aprenderás en este video:
• Leer un árbol como partición en cajas y como superficie en escalones
• Construir un árbol de regresión con el algoritmo voraz que minimiza el RSS
• Podar con costo-complejidad y elegir α por validación cruzada
• Explicar por qué clasificar con Gini o entropía y no con el error

Pregunta guía: ¿Cómo puede una pila de preguntas de sí o no aproximar una función?

Necesitas: media, varianza y la idea de sobreajuste.

Capítulos:
0:00 Portada y objetivos
1:30 Dónde viven los árboles
2:20 Estratificar el espacio
5:26 Un árbol es una superficie en escalones
6:56 Árbol contra plano
7:46 El objetivo: RSS por cajas
9:02 Partición binaria recursiva (voraz)
10:56 Particiones imposibles
11:30 Sobreajuste y criterios de paro
13:39 Poda de costo-complejidad
15:06 Validación cruzada para α
16:32 Árboles de clasificación
17:18 Error, Gini y entropía
20:28 La cúpula con tres clases
22:08 Árbol contra logística
22:54 Ventajas, desventajas e inestabilidad
23:42 Resumen

Lecturas: James, Witten, Hastie y Tibshirani, An Introduction to Statistical Learning, cap. 8; Hastie, Tibshirani y Friedman, The Elements of Statistical Learning, sec. 9.2; CME 250 (Stanford), lección 6.

Los datos de jugadores son sintéticos, inspirados en el ejemplo de salarios de béisbol de ISL.

Almacenes y Minería de Datos · Facultad de Ciencias, UNAM.
```

## Video 2/2 · Árboles y bosques (2/2): Bagging, bosques aleatorios e introducción a XGBoost

**Pregunta guía:** Si un árbol es inestable, ¿cómo convertimos muchos árboles inestables en un modelo estable?

**Estados:** 34–63 · **duración estimada:** 20:54

### Capítulos (estimados; pegar en la descripción tras grabar)

```text
0:00 Portada y objetivos
1:16 Promediar reduce la varianza
2:26 Bootstrap y fuera de la bolsa
3:49 Bagging: la superficie se suaviza
5:10 Votación y error fuera de la bolsa
6:28 Importancia de variables
7:10 Correlación y el piso ρσ²
9:04 Bosques aleatorios
11:11 Bosques en Python
11:55 MARS: suavidad y aditividad
12:40 Boosting: ajustar residuos
14:32 XGBoost: objetivo, Taylor y pesos
16:55 El cuenco de dos hojas
17:38 Ganancia de un corte
18:26 Comparación
19:08 Ejercicio
20:06 Cierre
```

### Descripción de YouTube (borrador)

```text
Árboles y bosques (2/2): Bagging, bosques aleatorios e introducción a XGBoost

Qué aprenderás en este video:
• Explicar por qué promediar reduce la varianza y cómo ayuda el bootstrap
• Calcular la varianza de un promedio correlacionado y su piso ρσ²
• Estimar el error fuera de la bolsa y la importancia de cada variable
• Escribir la primera ronda de XGBoost: g, h, peso de hoja y ganancia

Pregunta guía: Si un árbol es inestable, ¿cómo convertimos muchos árboles inestables en un modelo estable?

Necesitas: el video 1: árboles, RSS, Gini y poda.

Capítulos:
0:00 Portada y objetivos
1:16 Promediar reduce la varianza
2:26 Bootstrap y fuera de la bolsa
3:49 Bagging: la superficie se suaviza
5:10 Votación y error fuera de la bolsa
6:28 Importancia de variables
7:10 Correlación y el piso ρσ²
9:04 Bosques aleatorios
11:11 Bosques en Python
11:55 MARS: suavidad y aditividad
12:40 Boosting: ajustar residuos
14:32 XGBoost: objetivo, Taylor y pesos
16:55 El cuenco de dos hojas
17:38 Ganancia de un corte
18:26 Comparación
19:08 Ejercicio
20:06 Cierre

Lecturas: James et al., ISL, cap. 8.2; Breiman (1996) «Bagging predictors» y (2001) «Random forests»; Chen y Guestrin (2016) «XGBoost: A scalable tree boosting system»; Friedman (1991) «Multivariate adaptive regression splines».

Los datos de jugadores son sintéticos, inspirados en el ejemplo de salarios de béisbol de ISL.

Almacenes y Minería de Datos · Facultad de Ciencias, UNAM.
```

## Narración por estado

### Video 1/2

#### E01 · Árboles y bosques (1/2)

**Inicio estimado:** 0:00 del video 1. **Animación (MP4 sin voz):** 1.2 s. **Corte del HTML:** 1.

Hola, soy Diego Villalba, de la Facultad de Ciencias de la UNAM. Este es el primer video de dos sobre métodos basados en árboles. En este video construimos árboles de decisión para regresión y para clasificación: cómo parten el espacio, cómo se eligen los cortes, cuándo detenerse y cómo podarlos. En el segundo video combinaremos muchos árboles: bagging, bosques aleatorios y una introducción a XGBoost.

**Presentador:** Portada. Saluda, di el título con la numeración 1/2 y deja dos segundos antes de pasar a los objetivos.

#### E02 · Objetivos del video 1

**Inicio estimado:** 0:34 del video 1. **Animación (MP4 sin voz):** 5.2 s. **Corte del HTML:** 2.

Al terminar este video podrás hacer cuatro cosas. Leer un árbol como una partición del espacio en cajas y como una superficie en escalones. Construir un árbol de regresión con el algoritmo voraz que minimiza la suma de residuos al cuadrado. Podar el árbol con costo-complejidad y elegir el parámetro alfa por validación cruzada. Y explicar por qué un árbol de clasificación usa Gini o entropía en lugar del error. Nos guía una pregunta: ¿cómo puede una pila de preguntas de sí o no aproximar una función? Si viste la clase de árboles de decisión, aquí ganarás una vista geométrica y en tres dimensiones de lo mismo.

**Presentador:** Lee los objetivos como verbos de acción. Señala el mapa de la serie: dos videos que se complementan con las clases 06-06 y 06-07.

#### E03 · Dónde viven los árboles

**Inicio estimado:** 1:30 del video 1. **Animación (MP4 sin voz):** 9.6 s. **Corte del HTML:** 3.

Ubiquemos el método. Primera pregunta: ¿tenemos datos etiquetados? Si sí, estamos en aprendizaje supervisado. Segunda pregunta: ¿queremos predecir una categoría o una cantidad? Una categoría es clasificación; una cantidad es regresión. Vecinos cercanos, regresión logística y máquinas de soporte vectorial viven del lado de la clasificación; regresión lineal, ridge y lasso, del lado de la regresión. Los árboles, llamados CART por classification and regression trees, aparecen en ambas ramas. Fíjate en algo curioso: este mismo diagrama ya es un árbol de decisión. Cada caja hace una pregunta y cada respuesta nos lleva a una rama.

**Presentador:** Pregunta al grupo de qué lado pondrían los árboles antes de revelar que van en ambos. Remata con que el propio diagrama es un árbol.

#### E04 · Estratificar el espacio

**Inicio estimado:** 2:20 del video 1. **Animación (MP4 sin voz):** 6.0 s. **Corte del HTML:** 4.

Nuestro ejemplo: cuarenta jugadores de béisbol. El eje horizontal son los años en la liga y el vertical los hits de la temporada. El color de cada punto es el logaritmo de su salario: más claro, mejor pagado. Usamos el logaritmo porque los salarios son muy asimétricos. Los datos son sintéticos, inspirados en el ejemplo clásico del libro de James y colaboradores. La idea de un árbol es estratificar este plano en regiones y, para predecir, usar la media de los jugadores de entrenamiento que caen en la región. Antes de seguir, observa los colores: ¿dónde trazarías una primera línea?

**Presentador:** Pausa de predicción. La mayoría señalará una línea vertical cerca de 4 o 5 años: los novatos ganan menos.

#### E05 · El primer corte

**Inicio estimado:** 3:12 del video 1. **Animación (MP4 sin voz):** 5.4 s. **Corte del HTML:** 5.

Este es el primer corte: años menor o igual que 4.5. A la izquierda quedan catorce novatos; a la derecha, veintiséis veteranos. El árbol ya predice: a todo novato le asigna la media de los catorce, 5.14 en logaritmo del salario. Un corte es una pregunta de sí o no sobre una sola variable, y por eso la línea es paralela a un eje. Esta restricción, cajas alineadas con los ejes, es la que vuelve al problema manejable y al modelo fácil de leer.

**Presentador:** Señala que el corte es vertical porque sólo usa una variable. Insiste: la predicción de una región es la media de sus jugadores.

#### E06 · Segundo corte y terminología

**Inicio estimado:** 3:56 del video 1. **Animación (MP4 sin voz):** 6.4 s. **Corte del HTML:** 6.

Ahora cortamos sólo la región de los veteranos: hits menor o igual que 120. Así quedan tres regiones, R1, R2 y R3, con predicciones 5.14, 6.06 y 6.69. A la derecha el árbol crece al mismo tiempo. Los óvalos con preguntas son nodos internos: cada uno parte el espacio. Los extremos son nodos terminales u hojas: cada hoja es una región y guarda su predicción. Las ramas de la izquierda son el sí y las de la derecha el no. Observa que el segundo corte sólo vive dentro de su rectángulo: no atraviesa a los novatos.

**Presentador:** Haz que el grupo empareje cada hoja con su región. Error frecuente: creer que el segundo corte cruza todo el plano.

#### E07 · Un jugador nuevo

**Inicio estimado:** 4:46 del video 1. **Animación (MP4 sin voz):** 5.4 s. **Corte del HTML:** 7.

Llega un jugador nuevo con siete años en la liga y ciento cincuenta hits. Bajamos por el árbol. ¿Años menor o igual que 4.5? No, vamos a la derecha. ¿Hits menor o igual que 120? No, otra vez a la derecha. Cae en la hoja de 6.69. En el plano, el mismo recorrido es simplemente localizar el punto dentro de la región R3. Predecir con un árbol cuesta tan poco como contestar unas cuantas preguntas, una por nivel.

**Presentador:** Pide que el grupo diga sí o no en voz alta antes de cada paso de la animación.

#### E08 · De regiones a escalones

**Inicio estimado:** 5:26 del video 1. **Animación (MP4 sin voz):** 8.0 s. **Corte del HTML:** 8.

Ahora levantamos el plano a tres dimensiones. Sobre cada región ponemos un bloque cuya altura es la predicción de esa hoja. Lo que obtenemos es una superficie en escalones: plana dentro de cada caja y con saltos en las fronteras. Escrito en fórmulas, el árbol es una suma de constantes multiplicadas por indicadoras: efe de equis es la suma, sobre las M regiones, de c sub m por el indicador de que equis pertenezca a R sub m. Cada c sub m es una media, y cada indicador vale uno en su caja y cero fuera.

**Presentador:** Deja que la superficie suba sin hablar dos segundos. Luego señala un escalón y su término c·1(x∈R) en la fórmula.

#### E09 · La superficie desde todos los ángulos

**Inicio estimado:** 6:16 del video 1. **Animación (MP4 sin voz):** 10.4 s. **Corte del HTML:** 9.

Giremos la cámara. Cada tallo es un jugador: sale del piso y termina en su salario real. Los escalones pasan por en medio de cada grupo de tallos, porque cada altura es la media de su región. Desde este ángulo se nota lo que el árbol no puede hacer: dentro de una caja la predicción no cambia aunque el jugador tenga un año o un hit más. Un árbol aproxima una función con piezas constantes.

**Presentador:** Mientras gira, pregunta qué pasaría con un jugador justo en la frontera 4.5: un salto, no una transición suave.

#### E10 · Árbol contra plano

**Inicio estimado:** 6:56 del video 1. **Animación (MP4 sin voz):** 9.8 s. **Corte del HTML:** 10.

Comparemos con la regresión lineal. Un modelo lineal es beta cero más la suma de beta jota por equis jota: en dos variables es un plano inclinado. Un árbol es una suma de constantes por indicadoras: una superficie en escalones. Mira cómo el plano se transforma en los escalones. El plano no puede representar el salto de los novatos ni que los hits sólo importen a los veteranos; el árbol sí. A cambio, si la verdad fuera un plano, el árbol tendría que imitarlo con muchos escalones. Ninguno gana siempre: depende de la forma del problema.

**Presentador:** Escribe las dos fórmulas lado a lado en el pizarrón. Anticipa que lo retomaremos con clasificación al final del video.

#### E11 · El objetivo: RSS por cajas

**Inicio estimado:** 7:46 del video 1. **Animación (MP4 sin voz):** 11.9 s. **Corte del HTML:** 11.

¿Cómo se eligen las cajas? Buscamos las regiones que minimizan la suma de residuos al cuadrado, RSS: para cada caja, restamos a cada jugador la media de su caja, elevamos al cuadrado y sumamos sobre todas las cajas. Con una sola caja, la media de todos, el RSS es 18.66. Con las tres regiones del árbol baja a 1.73. Cada cuadrado rojo es el error de un jugador; observa cómo se encogen cuando la media se adapta a su región.

**Presentador:** Subraya que ŷ de R_j es la media de la caja: dentro de una caja, la media es la constante que minimiza la suma de cuadrados.

#### E12 · ¿Por qué no probarlas todas?

**Inicio estimado:** 8:28 del video 1. **Animación (MP4 sin voz):** 7.2 s. **Corte del HTML:** 12.

¿Por qué no probar todas las particiones y quedarnos con la mejor? Cuenta cuántas formas hay de agrupar diez jugadores: ciento quince mil novecientas setenta y cinco. Con cuarenta jugadores son del orden de diez a la treinta y cinco. Aun limitándonos a cajas alineadas con los ejes, el número de árboles posibles crece de forma explosiva. Revisarlos todos es computacionalmente imposible. Necesitamos un atajo.

**Presentador:** El número de Bell cuenta particiones sin restricción; las cajas son un subconjunto, pero igualmente astronómico. No entres en la combinatoria exacta.

#### E13 · Barrido voraz: años

**Inicio estimado:** 9:02 del video 1. **Animación (MP4 sin voz):** 9.4 s. **Corte del HTML:** 13.

El atajo es la partición binaria recursiva. Empezamos con todos los jugadores en una sola región y probamos cada corte posible en una variable. La línea amarilla recorre los años y abajo dibujamos el RSS que deja cada corte. Al principio baja, toca un mínimo y vuelve a subir. El mejor corte en años es 4.5, con RSS de 4.34. Probar todos los umbrales de una variable es barato: basta ordenar los valores y revisar los puntos medios.

**Presentador:** Pide que predigan dónde estará el mínimo antes de que termine el barrido.

#### E14 · Barrido voraz: hits

**Inicio estimado:** 9:44 del video 1. **Animación (MP4 sin voz):** 9.3 s. **Corte del HTML:** 14.

Hacemos lo mismo con los hits. Ahora la línea es horizontal y la curva de RSS es mucho más alta: el mejor corte en hits es 123.5 y deja un RSS de 14.10. Comparamos el mejor de cada variable y gana años, 4.34 contra 14.10. Esa es la primera pregunta del árbol: una variable jota y un punto de corte ese que, juntos, reducen más el RSS.

**Presentador:** Muestra que la decisión compara mínimos de curvas distintas. El algoritmo elige variable y umbral a la vez.

#### E15 · Repetir en cada región

**Inicio estimado:** 10:19 del video 1. **Animación (MP4 sin voz):** 10.1 s. **Corte del HTML:** 15.

Repetimos el mismo procedimiento dentro de cada región. Del lado de los veteranos, el mejor corte es hits igual a 120, y el RSS total baja a 1.73. El algoritmo se llama voraz porque en cada paso toma el mejor corte inmediato sin mirar hacia adelante: nunca deshace una decisión ni prueba combinaciones de cortes futuros. Es rápido y casi siempre razonable, pero no garantiza el mejor árbol global.

**Presentador:** Define «voraz» con un ejemplo cotidiano: elegir siempre la fila del supermercado más corta en ese instante.

#### E16 · Particiones imposibles

**Inicio estimado:** 10:56 del video 1. **Animación (MP4 sin voz):** 12.2 s. **Corte del HTML:** 16.

La partición recursiva limita las formas posibles. Cada corte atraviesa completa la región que divide. Mira este molinete: cinco rectángulos que se enciman como aspas. Ninguna línea puede cruzar todo el cuadrado sin partir uno de ellos, así que ningún árbol binario lo produce. Las particiones de un árbol siempre se pueden obtener cortando, y volviendo a cortar cada pedazo, de lado a lado.

**Presentador:** Pregunta: ¿por dónde harían el primer corte del molinete? Deja que lo intenten; la respuesta es que no existe.

#### E17 · Un árbol sin freno

**Inicio estimado:** 11:30 del video 1. **Animación (MP4 sin voz):** 8.8 s. **Corte del HTML:** 17.

¿Qué pasa si nunca nos detenemos? El árbol sigue cortando hasta dejar un jugador por hoja: treinta y nueve hojas, porque dos jugadores comparten exactamente los mismos números. En tres dimensiones la superficie se vuelve una ciudad de rascacielos: cada torre persigue a un jugador. El RSS de entrenamiento es cero, pero en dos mil jugadores nuevos el error cuadrático medio es 0.107, casi el doble que el árbol de tres hojas, que obtiene 0.056. Memorizar el ruido no es aprender.

**Presentador:** Contrasta el horizonte de torres con los tres escalones. El ruido de estos datos tiene varianza 0.048: ningún modelo puede bajar de ahí.

#### E18 · Criterios de paro

**Inicio estimado:** 12:12 del video 1. **Animación (MP4 sin voz):** 12.4 s. **Corte del HTML:** 18.

Para limitar el tamaño se usan criterios de paro. Uno: no partir un nodo con menos de cierto número de ejemplos. Dos: no partir un nodo que ya es suficientemente puro. Tres: no pasar de cierta profundidad. Y cuatro: detenerse si todas las respuestas del nodo son idénticas. Cada criterio aparece como un candado en el árbol. Son baratos y evitan árboles gigantes, pero tienen un problema que veremos ahora mismo.

**Presentador:** Relaciona cada criterio con su hiperparámetro de scikit-learn: min_samples_split, min_impurity_decrease, max_depth.

#### E19 · La miopía de detenerse temprano

**Inicio estimado:** 12:50 del video 1. **Animación (MP4 sin voz):** 10.1 s. **Corte del HTML:** 19.

Imagina la regla: detente si el siguiente corte casi no mejora. Mira estos doce puntos en forma de tablero, un patrón de o exclusivo. El primer corte en equis uno deja cada lado mitad y mitad: el Gini ponderado se queda en 0.5, no mejora nada. Con esa regla nos detendríamos. Pero si cortamos de todos modos, el segundo corte en equis dos deja cuatro hojas puras y el Gini cae a cero. Un corte que no sirve hoy puede habilitar uno excelente mañana. Por eso es mejor crecer un árbol grande y después podarlo.

**Presentador:** Pausa: pide que propongan un primer corte que mejore algo. No existe; ningún corte por eje separa el tablero en un paso.

#### E20 · Podar: crecer y recortar

**Inicio estimado:** 13:39 del video 1. **Animación (MP4 sin voz):** 10.2 s. **Corte del HTML:** 20.

La poda de costo-complejidad sigue esa idea. Primero crecemos un árbol grande, te cero. Después, para cada valor de un parámetro alfa mayor o igual que cero, buscamos el subárbol que minimiza el RSS más alfa por el número de hojas. Alfa es el precio de cada hoja. Con alfa cero gana el árbol completo; al subir alfa, cada hoja cuesta más y las ramas débiles desaparecen. Observa el contador: treinta y nueve hojas, luego quince, nueve, cinco, tres y al final la raíz sola.

**Presentador:** Escribe RSS + α|T| y subraya |T|: número de hojas. Compara con la regularización de los modelos lineales.

#### E21 · Una ruta anidada

**Inicio estimado:** 14:24 del video 1. **Animación (MP4 sin voz):** 9.4 s. **Corte del HTML:** 21.

Lo sorprendente es que no hay que probar todos los subárboles. Al crecer alfa, las ramas se podan en orden y de forma anidada: cada subárbol es el anterior con una rama menos. Primero cae el eslabón más débil, el corte que menos RSS ahorra por cada hoja que agrega. Para nuestros jugadores, el árbol de tres hojas sobrevive hasta alfa 2.61 y el de dos hasta 14.32. Así obtenemos una secuencia corta de candidatos, de te cero hasta la raíz.

**Presentador:** Señala la recta numérica de α: cada marca es un punto donde el mejor subárbol cambia. Por eso la poda también se llama del eslabón más débil.

#### E22 · Elegir alfa por validación cruzada

**Inicio estimado:** 15:06 del video 1. **Animación (MP4 sin voz):** 12.8 s. **Corte del HTML:** 22.

¿Qué alfa elegimos? No usamos el error de entrenamiento: siempre premia al árbol más grande. Usamos validación cruzada con cinco pliegues. Separamos un pliegue, crecemos y podamos con los otros cuatro, medimos el error en el pliegue separado y repetimos con cada pliegue. La curva negra es el error de entrenamiento, que sólo baja. La curva verde es la validación cruzada: mínima con cinco hojas, 0.109. La naranja es el error en datos nuevos, que en esta muestra prefiere tres hojas. Las dos curvas coinciden en lo importante: un árbol pequeño generaliza mucho mejor que uno gigante.

**Presentador:** Honestidad con los datos: la CV elige 5 hojas y la prueba favorece 3; con 40 jugadores la CV es ruidosa. La regla de un error estándar suele elegir el árbol más simple.

#### E23 · El algoritmo completo

**Inicio estimado:** 15:56 del video 1. **Animación (MP4 sin voz):** 4.6 s. **Corte del HTML:** 23.

Juntemos todo en el algoritmo para construir un árbol de regresión. Uno: crecer un árbol grande con partición binaria recursiva, deteniéndose sólo cuando las hojas tienen muy pocos ejemplos. Dos: aplicar poda de costo-complejidad para obtener la secuencia de mejores subárboles en función de alfa. Tres: usar validación cruzada de K pliegues para elegir alfa. Cuatro: devolver el subárbol del paso dos que corresponde al alfa elegido.

**Presentador:** Este es el algoritmo 8.1 de James y colaboradores. Pide al grupo que señale en qué paso entra cada animación anterior.

#### E24 · Árboles de clasificación

**Inicio estimado:** 16:32 del video 1. **Animación (MP4 sin voz):** 7.8 s. **Corte del HTML:** 24.

Para clasificar, el árbol es casi idéntico. Partimos el espacio en regiones, y en cada región predecimos la clase más frecuente, la moda, en lugar de la media. Además, la proporción de cada clase en la hoja se puede leer como una probabilidad. En este ejemplo hay ciento veinte puntos de dos clases. Los cuadrados naranjas son una clase y los círculos azules la otra. Una hoja con veintiocho puntos, todos naranjas, predice naranja con probabilidad uno; otra con cinco puntos, cuatro naranjas, predice naranja con probabilidad 0.8.

**Presentador:** Pregunta: ¿qué probabilidad darías en una hoja con 8 puntos y 2 de la clase positiva? 0.25, y la predicción es la clase negativa.

#### E25 · ¿Por qué no el error?

**Inicio estimado:** 17:18 del video 1. **Animación (MP4 sin voz):** 7.2 s. **Corte del HTML:** 25.

Para regresión usamos el RSS. Para clasificación lo natural sería la tasa de error, pero no es suficientemente sensible. Mira este nodo con cuarenta y cuarenta. El corte A deja treinta contra diez y diez contra treinta. El corte B deja veinte contra cuarenta y veinte contra cero. Ambos cometen veinte errores de ochenta: tasa de 0.25 los dos. Sin embargo, el corte B produjo una hoja completamente pura, y eso vale mucho para los cortes siguientes. El error no ve esa diferencia; necesitamos medir la pureza.

**Presentador:** Antes de revelar, vota a mano alzada: ¿A o B? Muchos prefieren B intuitivamente. El error los empata.

#### E26 · El índice de Gini

**Inicio estimado:** 18:04 del video 1. **Animación (MP4 sin voz):** 7.8 s. **Corte del HTML:** 26.

El índice de Gini de un nodo es la suma, sobre las clases, de p por uno menos p, donde p es la proporción de la clase en el nodo. Vale cero si el nodo es puro y es máximo cuando las clases están mezcladas por igual. Para el padre, con mitad y mitad, vale 0.5. Ponderando por el tamaño de cada hijo, el corte A deja un Gini de 0.375 y el corte B de 0.333. Gini prefiere B. Por cierto, el mismo nombre se usa en economía para medir la desigualdad del ingreso.

**Presentador:** Haz el cálculo de B en el pizarrón: 60/80 · (1 − (1/3)² − (2/3)²) + 20/80 · 0 = 0.333.

#### E27 · La entropía

**Inicio estimado:** 18:53 del video 1. **Animación (MP4 sin voz):** 10.6 s. **Corte del HTML:** 27.

La segunda medida es la entropía: menos la suma de p por el logaritmo de p. Es no negativa; vale cero si una clase tiene proporción uno y es máxima con las clases igual de mezcladas. Para una moneda, la entropía sube desde cero, llega a un bit cuando la probabilidad es un medio y vuelve a cero. En nuestro ejemplo, el corte A deja 0.811 bits y el corte B 0.689. También prefiere B. Buscamos el corte con la mayor caída de entropía, que es la ganancia de información.

**Presentador:** Conecta con ID3 de la clase de árboles: la ganancia de información es exactamente esta caída.

#### E28 · Error, Gini y entropía

**Inicio estimado:** 19:40 del video 1. **Animación (MP4 sin voz):** 9.3 s. **Corte del HTML:** 28.

Dibujemos las tres medidas para dos clases, con la entropía escalada para que todas valgan 0.5 en el centro. El error es un pico triangular: dos rectas. Gini y entropía son curvas cóncavas. Esa curvatura es la clave. El padre está en 0.5; sus hijos en 0.25 y 0.75. Con impureza cóncava, el promedio ponderado de los hijos, sobre la cuerda, queda por debajo del padre: hay ganancia. Con el error, si los dos hijos quedan del mismo lado del pico, la cuerda cae sobre la recta y la ganancia es cero.

**Presentador:** Esta es la razón geométrica de la sensibilidad: concavidad estricta. Gini y entropía casi siempre eligen el mismo corte.

#### E29 · Tres clases: la cúpula

**Inicio estimado:** 20:28 del video 1. **Animación (MP4 sin voz):** 13.7 s. **Corte del HTML:** 29.

Con tres clases, las proporciones viven en un triángulo: cada esquina es un nodo puro y el centro es la mezcla perfecta. Encima del triángulo dibujamos el índice de Gini: es una cúpula. Vale cero en las tres esquinas y alcanza dos tercios en el centro. La entropía da una cúpula parecida, más redonda, con máximo en logaritmo de tres, 1.58 bits. Partir un nodo es pasar de un punto de la cúpula a varios puntos más bajos; por la concavidad, el promedio de los hijos nunca queda por encima del padre.

**Presentador:** Gira la cámara despacio. Pregunta dónde está un nodo con proporciones (1/2, 1/2, 0): en el punto medio de un borde.

#### E30 · Cortes que no cambian la clase

**Inicio estimado:** 21:16 del video 1. **Animación (MP4 sin voz):** 7.2 s. **Corte del HTML:** 30.

En árboles reales verás cortes cuyas dos hojas predicen lo mismo, por ejemplo no y no. ¿Para qué sirven? Mira este nodo con ocho no y dos sí: predice no y su error es 0.2. El corte deja una hoja con cinco no y otra con tres no y dos sí. Ambas predicen no, y el error ponderado sigue en 0.2. Pero el Gini baja de 0.32 a 0.24: la primera hoja es pura y la segunda queda más incierta. Ahora sabemos qué jugadores son un no seguro y cuáles son dudosos, y esa diferencia importa para las probabilidades.

**Presentador:** Esta es la pregunta del ejemplo del corazón en el libro: ¿por qué hay hojas No | No? Porque mejora la pureza aunque no la clase.

#### E31 · Árbol contra logística

**Inicio estimado:** 22:08 del video 1. **Animación (MP4 sin voz):** 9.2 s. **Corte del HTML:** 31.

¿Árbol o modelo lineal? Depende del problema. Arriba, un mundo cuya frontera verdadera es una recta inclinada. La regresión logística la encuentra directamente y acierta 88.1 por ciento en datos nuevos; el árbol la imita con una escalera y acierta 86.0. Abajo, un mundo cuya frontera es una caja alineada con los ejes. La logística sólo puede trazar una recta y acierta 78.7 por ciento; el árbol encuentra la caja con unos cuantos cortes y acierta 94.3. Cada modelo gana en el mundo que se parece a su forma.

**Presentador:** Pregunta antes de revelar los porcentajes: ¿quién gana en cada mundo? Recalca que son aciertos en 4000 datos de prueba.

#### E32 · Ventajas, desventajas e inestabilidad

**Inicio estimado:** 22:54 del video 1. **Animación (MP4 sin voz):** 6.3 s. **Corte del HTML:** 32.

Ventajas: un árbol es fácil de interpretar, incluso más que una regresión lineal; captura interacciones, como que los hits sólo importen a los veteranos; y acepta variables cualitativas sin convertirlas a números. Desventajas: la superficie no es suave, le cuesta representar efectos aditivos simples y, sobre todo, es inestable. Mira tres árboles de cinco hojas, cada uno entrenado con una muestra ligeramente distinta de los mismos cuarenta jugadores. La raíz se parece, pero los cortes siguientes cambian de variable y de lugar. Pequeños cambios en los datos, árboles muy distintos: alta varianza.

**Presentador:** Cierra el bloque con la palabra clave: varianza. El siguiente video ataca exactamente ese problema.

#### E33 · Resumen del video 1

**Inicio estimado:** 23:42 del video 1. **Animación (MP4 sin voz):** 4.6 s. **Corte del HTML:** 33.

Resumamos. Un árbol parte el espacio en cajas y predice una constante en cada una: una superficie en escalones. Se construye de forma voraz, eligiendo en cada paso la variable y el corte que más reducen el RSS, o el Gini o la entropía al clasificar. Se crece grande y se poda con costo-complejidad, eligiendo alfa por validación cruzada. Y su gran debilidad es la varianza. En el siguiente video la atacamos promediando muchos árboles: bagging, bosques aleatorios y una introducción a XGBoost. Nos vemos ahí.

**Presentador:** Lee las cuatro ideas y anuncia el video 2. Si es clase presencial, este es un buen punto para un descanso.

### Video 2/2

#### E34 · Árboles y bosques (2/2)

**Inicio estimado:** 0:00 del video 2. **Animación (MP4 sin voz):** 1.7 s. **Corte del HTML:** 34.

Hola de nuevo. Este es el segundo video de dos sobre métodos basados en árboles. En el anterior vimos que un árbol es fácil de leer pero inestable. Hoy combinamos muchos árboles para reducir esa varianza: bagging, bosques aleatorios y una introducción a XGBoost, el método de boosting que domina muchas competencias con datos tabulares.

**Presentador:** Portada del video 2. Recuerda en una frase la debilidad con la que cerró el video 1: alta varianza.

#### E35 · Objetivos del video 2

**Inicio estimado:** 0:30 del video 2. **Animación (MP4 sin voz):** 5.2 s. **Corte del HTML:** 35.

Al terminar este video podrás hacer cuatro cosas. Explicar por qué promediar reduce la varianza y cómo el bootstrap fabrica muchos conjuntos de entrenamiento. Calcular la varianza de un promedio de predicciones correlacionadas y por qué el bosque aleatorio sortea variables. Estimar el error fuera de la bolsa y la importancia de cada variable. Y escribir la primera ronda de XGBoost: gradientes, hessianos, peso de cada hoja y ganancia de un corte. La pregunta guía es: si un árbol es inestable, ¿cómo convertimos muchos árboles inestables en un modelo estable?

**Presentador:** Señala el mapa: video 1 árboles, video 2 ensambles. Pide papel y calculadora para la ronda de XGBoost.

#### E36 · Promediar reduce la varianza

**Inicio estimado:** 1:16 del video 2. **Animación (MP4 sin voz):** 7.8 s. **Corte del HTML:** 36.

Empecemos con una idea de estadística. Si tomas n observaciones independientes, cada una con varianza sigma cuadrada, su promedio tiene varianza sigma cuadrada entre n. Mira el histograma: cuatro mil repeticiones de una sola observación tienen varianza cercana a uno. Promediando cuatro, la varianza baja a 0.243; promediando dieciséis, a 0.060. El histograma se angosta alrededor del mismo centro. Promediar no mueve el centro, pero reduce la dispersión.

**Presentador:** Escribe Var(x̄) = σ²/n. Pregunta: ¿cuántas observaciones necesito para dividir la desviación estándar entre 4? Dieciséis.

#### E37 · Promediar modelos

**Inicio estimado:** 1:52 del video 2. **Animación (MP4 sin voz):** 7.4 s. **Corte del HTML:** 37.

Apliquemos la misma idea a modelos. Si pudiéramos sacar B conjuntos de entrenamiento independientes de la población, entrenaríamos un modelo con cada uno, efe uno, efe dos, hasta efe B, y promediaríamos sus predicciones. El promedio tendría menos varianza que cada modelo. El problema es práctico: casi nunca tenemos B conjuntos de datos. Tenemos uno solo. ¿Cómo fabricamos muchos a partir de uno?

**Presentador:** Deja la pregunta abierta unos segundos antes de avanzar al bootstrap.

#### E38 · Bootstrap: muestrear con reemplazo

**Inicio estimado:** 2:26 del video 2. **Animación (MP4 sin voz):** 12.4 s. **Corte del HTML:** 38.

La respuesta es el bootstrap. Ponemos los ocho ejemplos en una urna, sacamos uno, lo anotamos y lo regresamos. Repetimos ocho veces. Esta muestra salió E, D, C, H, D, C, H, A: D, C y H se repiten, y B, F y G nunca salieron. Cada muestra bootstrap tiene el mismo tamaño que los datos originales, pero con repeticiones y huecos. Los que no salieron forman el conjunto fuera de la bolsa de esa muestra.

**Presentador:** Haz el experimento con papelitos si es clase presencial. Remarca: con reemplazo, si no, obtendríamos siempre los mismos ocho.

#### E39 · ¿Cuántos quedan fuera?

**Inicio estimado:** 3:06 del video 2. **Animación (MP4 sin voz):** 8.8 s. **Corte del HTML:** 39.

¿Qué fracción de los ejemplos queda fuera de una muestra? Un ejemplo no sale en un sorteo con probabilidad uno menos uno sobre n, y no sale en ninguno de los n sorteos con probabilidad uno menos uno sobre n, elevado a la n. Con ocho ejemplos es 0.344; con cuarenta, 0.363; y cuando n crece se acerca a uno sobre e, 0.368. Así, cada árbol deja fuera aproximadamente un tercio de los datos. Ese tercio será un conjunto de validación gratuito.

**Presentador:** Recuerda el límite (1 − 1/n)ⁿ → e⁻¹. Anticipa que lo usaremos para estimar el error sin separar datos de prueba.

#### E40 · Bagging

**Inicio estimado:** 3:49 del video 2. **Animación (MP4 sin voz):** 5.6 s. **Corte del HTML:** 40.

Bagging viene de bootstrap aggregation. Sacamos B muestras bootstrap, entrenamos un árbol en cada una y promediamos: efe bag de equis es uno sobre B por la suma de los B árboles. Los árboles se dejan crecer sin podar: cada uno tiene poco sesgo y mucha varianza, y el promedio se encarga de la varianza. Aquí ves tres árboles completos de nuestros jugadores, cada uno con su propia ciudad de torres. Cada uno es ruidoso a su manera.

**Presentador:** Insiste: en bagging no se podan los árboles. La poda reduciría varianza a costa de sesgo; el promedio lo hace mejor.

#### E41 · La superficie se suaviza

**Inicio estimado:** 4:30 del video 2. **Animación (MP4 sin voz):** 10.0 s. **Corte del HTML:** 41.

Ahora promediamos las superficies. Con un árbol, la superficie es irregular. Con dos, los picos individuales se compensan; con cinco, aparece la forma de los tres escalones; con cien, la superficie es casi la verdad con bordes suavizados. El error en dos mil jugadores nuevos baja de 0.155 con un árbol a 0.091 con cinco y 0.080 con cien. El árbol completo entrenado con todos los datos tenía 0.107. Promediar árboles inestables produce un modelo estable.

**Presentador:** Destaca que los bordes se suavizan: los cortes de cada árbol caen en lugares distintos, y el promedio crea rampas.

#### E42 · Clasificar por votación

**Inicio estimado:** 5:10 del video 2. **Animación (MP4 sin voz):** 9.3 s. **Corte del HTML:** 42.

Para clasificar, en lugar de promediar se vota. Un nuevo ejemplo baja por cada árbol del ensamble; cada árbol emite su clase, y la predicción final es la clase con más votos. Aquí cinco árboles votan: dos dicen clase A y tres dicen clase B. El ensamble predice B. También se pueden promediar las probabilidades de cada árbol, que suele funcionar un poco mejor.

**Presentador:** Conecta con el jurado de Condorcet de la clase 06-07: muchos votantes mejores que el azar y poco correlacionados.

#### E43 · Error fuera de la bolsa

**Inicio estimado:** 5:44 del video 2. **Animación (MP4 sin voz):** 7.8 s. **Corte del HTML:** 43.

Recuerda que cada árbol deja fuera un tercio de los jugadores. Tomemos al jugador cinco: tres años, ciento cincuenta y cinco hits y log salario 5.34. De los cien árboles, treinta y nueve no lo vieron al entrenar. Promediamos sólo esos treinta y nueve: predicen 5.354. Haciendo esto con cada jugador obtenemos el error fuera de la bolsa, 0.110: una estimación del error en datos nuevos sin apartar un conjunto de prueba. Es algo pesimista porque cada jugador usa sólo unos cuarenta árboles.

**Presentador:** Explica por qué es honesto: el jugador nunca participó en el entrenamiento de los árboles que lo predicen.

#### E44 · Importancia de las variables

**Inicio estimado:** 6:28 del video 2. **Animación (MP4 sin voz):** 6.4 s. **Corte del HTML:** 44.

Al promediar cien árboles perdemos el diagrama fácil de leer. Pero podemos medir qué variables importan: sumamos, en todos los árboles, cuánto bajó el RSS cada vez que se cortó con una variable. Agregamos siete estadísticas más a los jugadores. Años domina con 100, después hits con 19, impulsadas con 15 y bases con 12. Estatura, errores o asistencias, que son ruido, apenas aparecen. Ojo: esta importancia mide uso en el modelo, no causalidad, y se reparte entre variables correlacionadas.

**Presentador:** Las barras están normalizadas a 100 para la más importante. Menciona la alternativa por permutación para comparar.

#### E45 · Un predictor dominante

**Inicio estimado:** 7:10 del video 2. **Animación (MP4 sin voz):** 6.1 s. **Corte del HTML:** 45.

Mira las raíces de los árboles del bagging: los doce primeros cortan por años. Cuando una variable es mucho más fuerte que las demás, casi todos los árboles la usan arriba y terminan pareciéndose. Sus predicciones quedan correlacionadas: medimos una correlación promedio de 0.80 entre árboles. Y promediar cosas correlacionadas no reduce la varianza tanto como promediar cosas independientes.

**Presentador:** Pide que adivinen la correlación entre árboles antes de mostrar el 0.80.

#### E46 · Varianza con correlación

**Inicio estimado:** 7:41 del video 2. **Animación (MP4 sin voz):** 11.4 s. **Corte del HTML:** 46.

Hagamos la cuenta. La varianza de una suma es la suma de todas las covarianzas: las varianzas en la diagonal más dos veces las covarianzas fuera de ella. Si cada árbol tiene varianza sigma cuadrada y cada par tiene correlación rho, el promedio de B árboles tiene varianza rho sigma cuadrada más uno menos rho, por sigma cuadrada, sobre B. Al crecer B, el segundo término desaparece, pero el primero no. Rho sigma cuadrada es un piso: ningún número de árboles lo atraviesa.

**Presentador:** Deriva en el pizarrón: B términos de varianza σ² y B(B−1) covarianzas ρσ², todo dividido entre B².

#### E47 · El piso en tres dimensiones

**Inicio estimado:** 8:24 del video 2. **Animación (MP4 sin voz):** 9.2 s. **Corte del HTML:** 47.

Dibujemos esa varianza como superficie: un eje es el número de árboles B, el otro la correlación rho, y la altura es la varianza del promedio. Con rho igual a cero, la superficie cae como uno sobre B hasta casi cero. Con rho igual a 0.8, cae rapidísimo y luego se aplana en 0.8: el piso. Para bajar el piso no basta agregar árboles: hay que bajar la correlación. Esa es la idea del bosque aleatorio.

**Presentador:** Gira la superficie y recorre los cortes rho = 0 y rho = 0.8. Pregunta qué palanca mueve el piso: rho, no B.

#### E48 · Bosques aleatorios

**Inicio estimado:** 9:04 del video 2. **Animación (MP4 sin voz):** 8.1 s. **Corte del HTML:** 48.

Un bosque aleatorio es bagging con un giro: en cada corte, el árbol sólo puede elegir entre m variables sorteadas de las p disponibles. Con nueve variables y m igual a tres, en este nodo salieron hits, errores y partidos: años ni siquiera es candidata. En el siguiente nodo se sortean otras tres. Si m es igual a p, el bosque es simplemente bagging. Valores típicos son raíz de p para clasificar y alrededor de p entre tres para regresión.

**Presentador:** Subraya: el sorteo es en cada corte, no una vez por árbol. Así cada árbol puede usar todas las variables, pero no siempre las mejores.

#### E49 · Árboles más distintos

**Inicio estimado:** 9:46 del video 2. **Animación (MP4 sin voz):** 6.4 s. **Corte del HTML:** 49.

Comparemos las raíces. Con m igual a p, los doce árboles empiezan en años. Con m igual a raíz de p, las raíces se reparten: años, hits, impulsadas, bases, partidos. Los árboles se vuelven más diversos y la correlación promedio baja de 0.80 a 0.69. Cada árbol individual es peor, porque a veces no le dejan usar la mejor variable, pero el promedio mejora porque el piso de varianza bajó.

**Presentador:** El intercambio es sesgo individual contra correlación. Esto es lo que se ajusta con max_features.

#### E50 · Error contra número de árboles

**Inicio estimado:** 10:24 del video 2. **Animación (MP4 sin voz):** 9.6 s. **Corte del HTML:** 50.

Aquí está el error en datos nuevos contra el número de árboles, para tres valores de m. Las tres curvas caen rápido en las primeras decenas de árboles y después se estabilizan: agregar árboles no produce sobreajuste. Con m igual a p, es decir bagging, el error se queda en 0.112. Con m igual a cuatro, baja a 0.105, y con m igual a tres a 0.106. En estos datos, sortear variables gana alrededor de siete por ciento. La ganancia depende del problema; por eso m se elige con validación cruzada.

**Presentador:** Los números son de 2000 jugadores de prueba con 150 árboles. El ruido tiene varianza 0.0625: el piso inalcanzable.

#### E51 · Bosques en Python

**Inicio estimado:** 11:11 del video 2. **Animación (MP4 sin voz):** 6.1 s. **Corte del HTML:** 51.

En Python, el bosque vive en sklearn punto ensemble: RandomForestRegressor y RandomForestClassifier. Cada hiperparámetro corresponde a una idea del video. n_estimators es B, el número de árboles. criterion es la impureza, Gini o entropía. max_depth, min_samples_split y min_samples_leaf son criterios de paro. max_features es m: en versiones recientes el valor por omisión es raíz de p para clasificar. bootstrap igual a True activa el remuestreo, y oob_score igual a True calcula el error fuera de la bolsa. Como siempre, se ajustan con validación cruzada.

**Presentador:** Advierte que max_features='auto' ya no existe en scikit-learn reciente; usa 'sqrt' o una fracción.

#### E52 · Suavidad y aditividad: MARS

**Inicio estimado:** 11:55 del video 2. **Animación (MP4 sin voz):** 9.2 s. **Corte del HTML:** 52.

Dos desventajas de los árboles siguen ahí: no son suaves y les cuesta lo aditivo. Una alternativa clásica es MARS, regresión multivariada adaptativa con splines, de Jerome Friedman, 1991. En lugar de escalones usa bisagras: funciones que valen cero hasta un nudo y después crecen en línea recta. Una bisagra en cada variable, multiplicadas, forman una superficie con pliegues en vez de saltos. Mira cómo el escalón se convierte en rampa. MARS también elige sus nudos de forma voraz, como un árbol, pero produce superficies continuas.

**Presentador:** Es un desvío breve: ubícalo como «el primo suave de CART». No se evalúa en el ejercicio.

#### E53 · De paralelo a secuencial

**Inicio estimado:** 12:40 del video 2. **Animación (MP4 sin voz):** 8.5 s. **Corte del HTML:** 53.

Bagging y bosques entrenan sus árboles en paralelo e independientes, y luego promedian. Boosting hace lo contrario: entrena los árboles en secuencia, y cada uno se concentra en lo que los anteriores hicieron mal. Bagging ataca la varianza con árboles grandes; boosting ataca el sesgo con árboles pequeños que se van sumando poco a poco. XGBoost es la implementación más popular de esta idea.

**Presentador:** Dibuja dos diagramas: árboles en columna que se promedian contra una cadena de árboles que se suman.

#### E54 · Boosting: ajustar los residuos

**Inicio estimado:** 13:14 del video 2. **Animación (MP4 sin voz):** 10.2 s. **Corte del HTML:** 54.

Así funciona el boosting con pérdida cuadrática. Empezamos con una constante: la media de los salarios, 5.96. Calculamos los residuos, lo que falta a cada jugador. Entrenamos un árbol pequeño, de profundidad dos, para predecir esos residuos, y lo sumamos multiplicado por una tasa de aprendizaje eta igual a 0.3. Volvemos a calcular residuos y repetimos. El RSS baja de 18.66 a 9.90, luego a 5.61, 3.50, 2.45. Cada árbol corrige un poco al anterior.

**Presentador:** Remarca que el árbol se entrena sobre residuos, no sobre y. Y que eta pequeña significa pasos prudentes.

#### E55 · La suma de árboles en 3D

**Inicio estimado:** 13:54 del video 2. **Animación (MP4 sin voz):** 10.0 s. **Corte del HTML:** 55.

Veámoslo en tres dimensiones. La superficie empieza plana, a la altura de la media. Con el primer árbol aparece el escalón de los novatos. Con dos y cinco árboles se forma el escalón de los hits. Con treinta, la superficie reproduce los tres niveles. A diferencia del bagging, aquí no promediamos superficies parecidas: sumamos superficies pequeñas y distintas, cada una hecha para corregir. El error en jugadores nuevos con treinta árboles es 0.098.

**Presentador:** Contrasta con el estado 41: allá las capas se promedian; aquí se apilan. El residuo de la pérdida cuadrática es el gradiente negativo.

#### E56 · XGBoost: un objetivo regularizado

**Inicio estimado:** 14:32 del video 2. **Animación (MP4 sin voz):** 8.2 s. **Corte del HTML:** 56.

XGBoost escribe el boosting como optimización. En la ronda t agregamos un árbol f t que minimice la pérdida de todos los ejemplos más un término de regularización omega. Omega castiga la complejidad del árbol: gamma por el número de hojas T, más lambda medios por la suma de los pesos de las hojas al cuadrado. Gamma se parece a la poda de costo-complejidad; lambda encoge las predicciones de cada hoja hacia cero.

**Presentador:** Pide que identifiquen el pariente del video 1: γT es el α|T| de la poda.

#### E57 · Taylor de segundo orden

**Inicio estimado:** 15:10 del video 2. **Animación (MP4 sin voz):** 7.8 s. **Corte del HTML:** 57.

La pérdida puede ser cualquiera, por ejemplo la log-loss de clasificación. Para que todas se traten igual, XGBoost la aproxima con un polinomio de Taylor de segundo orden alrededor de la predicción actual: valor, más g por el paso, más un medio de h por el paso al cuadrado. Ge es la primera derivada, el gradiente, y hache es la segunda, el hessiano. La curva verde es la log-loss y la parábola amarilla su aproximación en F cero igual a menos 0.3. Cerca del punto son casi idénticas.

**Presentador:** Para la log-loss: g = p − y y h = p(1 − p). Para la cuadrática ½(y − F)²: g = F − y y h = 1.

#### E58 · El peso óptimo de una hoja

**Inicio estimado:** 15:56 del video 2. **Animación (MP4 sin voz):** 11.8 s. **Corte del HTML:** 58.

Con esa parábola, el mejor peso de una hoja se obtiene derivando: w estrella es menos G entre H más lambda, donde G y H suman los gradientes y hessianos de los ejemplos de la hoja. Usemos las cinco casas de la clase anterior, precios 2, 4, 9, 10 y 15, con predicción inicial 8. Los gradientes son 6, 4, menos 1, menos 2 y menos 7. Si cortamos entre la segunda y la tercera, la hoja izquierda tiene G igual a 10 y H igual a 2. Sin regularización su peso sería menos 5; con lambda igual a uno es menos 3.33. La hoja derecha pasa de 3.33 a 2.5. Lambda encoge.

**Presentador:** Haz las cuentas con el grupo: −10/(2+1) = −3.33 y 10/(3+1) = 2.5. El vértice de la parábola se acerca a cero.

#### E59 · El cuenco de dos hojas

**Inicio estimado:** 16:55 del video 2. **Animación (MP4 sin voz):** 10.2 s. **Corte del HTML:** 59.

Con dos hojas, el objetivo depende de dos pesos y es un cuenco en tres dimensiones. El fondo del cuenco son los pesos óptimos. Con lambda igual a cero, el fondo está en menos 5 y 3.33. Al subir lambda a uno, el cuenco se vuelve más empinado y su fondo se desliza hacia el origen, a menos 3.33 y 2.5. La regularización no cambia la forma del árbol: mueve sus predicciones hacia cero para que ningún árbol individual corrija demasiado.

**Presentador:** Gira el cuenco. Señala la estrella del mínimo y su sombra en el piso moviéndose hacia (0, 0).

#### E60 · La ganancia de un corte

**Inicio estimado:** 17:38 del video 2. **Animación (MP4 sin voz):** 11.3 s. **Corte del HTML:** 60.

Al sustituir el peso óptimo en el objetivo, cada hoja aporta menos un medio de G cuadrada entre H más lambda. Así, la ganancia de un corte es un medio de la suma de las calificaciones de las hojas hijas, menos la del padre, menos gamma. Probemos los cuatro cortes posibles de las casas: 12.6, 29.17, 23.62 y 17.15. Gana el corte entre la casa dos y la tres. Si gamma fuera mayor que 29.17, ni siquiera ese corte valdría la pena y el árbol se quedaría con una hoja: gamma poda.

**Presentador:** Es el mismo esquema voraz del video 1: probar todos los cortes y quedarse con la mayor reducción. Sólo cambió la fórmula.

#### E61 · Comparar los métodos

**Inicio estimado:** 18:26 del video 2. **Animación (MP4 sin voz):** 6.0 s. **Corte del HTML:** 61.

Comparemos. Un árbol solo es interpretable pero inestable. Bagging promedia árboles grandes entrenados con muestras bootstrap y reduce la varianza. El bosque aleatorio además sortea variables para bajar la correlación. Boosting y XGBoost suman árboles pequeños en secuencia, reducen el sesgo y necesitan cuidar la tasa de aprendizaje, el número de rondas y la regularización. Bagging y bosques casi no sobreajustan al agregar árboles; el boosting sí puede, y por eso se usa parada temprana con un conjunto de validación.

**Presentador:** Lee la tabla por columnas. Pregunta cuál elegirían para una primera prueba rápida: un bosque aleatorio, casi sin ajuste.

#### E62 · Ejercicio

**Inicio estimado:** 19:08 del video 2. **Animación (MP4 sin voz):** 8.0 s. **Corte del HTML:** 62–65.

Te toca. Pausa el video y resuelve tres preguntas. Uno: un nodo con seis no y seis sí se parte en cinco no y un sí, y un no y cinco sí. ¿Cuánto baja el índice de Gini? Dos: cincuenta árboles con varianza cuatro y correlación 0.3. ¿Cuál es la varianza del promedio, y cuál su piso con infinitos árboles? Tres: una hoja con G igual a menos seis y H igual a tres, con lambda igual a uno. ¿Cuál es su peso, y cuál sería sin regularización? Respuestas: el Gini baja de 0.5 a 0.278; la varianza es 1.256 y el piso 1.2; el peso es 1.5 y sin lambda sería 2.

**Presentador:** Da al menos dos minutos antes de revelar. Las respuestas aparecen una por una al avanzar dentro del estado.

#### E63 · Cierre

**Inicio estimado:** 20:06 del video 2. **Animación (MP4 sin voz):** 5.0 s. **Corte del HTML:** 66.

Cinco ideas para llevarte. Uno: un árbol es una superficie en escalones construida con preguntas de sí o no. Dos: se crece de forma voraz y se poda con costo-complejidad y validación cruzada. Tres: Gini y entropía son sensibles a la pureza porque son cóncavas. Cuatro: promediar árboles reduce la varianza, y sortear variables reduce la correlación que pone el piso. Cinco: el boosting suma árboles pequeños que corrigen residuos, y XGBoost lo convierte en una optimización con gradientes, hessianos y regularización. Gracias por ver; nos vemos en la siguiente clase.

**Presentador:** Cierra con las cinco ideas. Ticket de salida: ¿por qué un bosque aleatorio puede mejorar a bagging si cada árbol es peor?

## Supuestos y fuentes para preparar respuestas

- Los 40 jugadores son **sintéticos**: log salario = 5.1 para menos de 4.5 años; si no,
  6.0 o 6.7 según los hits (corte verdadero en 117.5), más ruido normal con desviación
  0.22. Los 2000 jugadores de prueba salen del mismo modelo.
- La versión de nueve estadísticas agrega una habilidad latente observada con ruido en
  hits, carreras, bases y carreras impulsadas; el ruido de la respuesta tiene varianza 0.0625.
- Los árboles, la poda, el bagging, los bosques y el boosting se calculan con el CART en
  NumPy de `sections/data.py`; `validar_calculos.py` contrasta cortes por fuerza bruta, la
  poda por enumeración exhaustiva, la varianza por simulación y XGBoost con SciPy.
- Los errores reportados son de datos de prueba sintéticos; no deben leerse como una
  afirmación general sobre qué método es mejor.
