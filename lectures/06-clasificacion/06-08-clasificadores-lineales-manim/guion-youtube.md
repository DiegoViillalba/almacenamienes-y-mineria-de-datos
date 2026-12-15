# Guion de grabación · Clasificadores lineales

Serie de **tres videos** para YouTube y para clase · Diego Villalba · Facultad de Ciencias, UNAM.

**142 estados**, con narración completa y notas generadas desde `narracion.json`.
El orden se verifica contra `slides/ClasificadoresLineales.json`. Las notas del
HTML contienen este mismo texto y las indicaciones del presentador. Los títulos,
objetivos y preguntas guía de cada video viven en `sections/part_series.py`.

| Video | Título de YouTube | Estados | Duración estimada |
|---|---|---|---|
| 1/3 | **Clasificadores lineales (1/3): Fronteras de decisión, perceptrón y mínimos cuadrados** | 01–46 | 30:26 |
| 2/3 | **Clasificadores lineales (2/3): Regresión logística, descenso de gradiente y SVM** | 47–100 | 37:06 |
| 3/3 | **Clasificadores lineales (3/3): Clasificación multiclase, softmax y kernels** | 101–142 | 27:01 |

Cada video se puede ver por separado: abre con portada y objetivos, y cierra
con un resumen que enlaza con el siguiente (el video 3 cierra con las cinco ideas
y el ejercicio). El texto hablado completo contiene 10777 palabras.

**Tiempos estimados**: cada estado dura lo mayor entre su animación y su narración
a 120 palabras por minuto (más dos segundos de transición). Son una guía para el
ensayo y para armar los capítulos; **reemplázalos por los reales tras grabar**.

## Preparar la grabación

- Abrir el HTML, usar `S` para notas y grabar únicamente la presentación.
- Grabar cada video por separado: empezar en el estado indicado (portada) y terminar en su resumen.
- Avanzar al estado indicado, dejar que termine la construcción y explicar
  su fotograma estable. Durante los giros, acompañar el objeto que cambia.
- Las invitaciones a pausar (estados «Predice» y las de cada bloque) dejan 3–20 segundos; no insertar minutos de silencio.
- Si se usa el MP4 en un editor, prolongar sus fotogramas estables hasta cubrir
  la narración. El archivo sólo contiene animaciones, sin pista de voz ni música.
- Mantener libres los gráficos y la columna derecha al colocar cámara o subtítulos.

## Video 1/3 · Clasificadores lineales (1/3): Fronteras de decisión, perceptrón y mínimos cuadrados

**Pregunta guía:** ¿Cómo elegimos la mejor recta, y por qué la pérdida cuadrática se queda corta para clasificar?

**Estados:** 01–46 · **duración estimada:** 30:26

### Capítulos (estimados; pegar en la descripción tras grabar)

```text
0:00 Portada y objetivos
1:16 Geometría de un clasificador lineal
5:48 El perceptrón
8:23 Minimización del riesgo empírico
15:00 Mínimos cuadrados en forma matricial
23:29 Máxima verosimilitud y su límite al clasificar
24:49 Cuando mínimos cuadrados falla
26:07 Discriminante de Fisher
29:36 Resumen
```

### Descripción de YouTube (borrador)

```text
Clasificadores lineales (1/3): Fronteras de decisión, perceptrón y mínimos cuadrados

Qué aprenderás en este video:
• Interpretar w y b como dirección y desplazamiento de la frontera
• Formular el aprendizaje como minimizar una pérdida empírica
• Derivar mínimos cuadrados y leerlos como máxima verosimilitud
• Explicar por qué cuadrados falla al clasificar y qué propone Fisher

Pregunta guía: ¿Cómo elegimos la mejor recta, y por qué la pérdida cuadrática se queda corta para clasificar?

Necesitas: producto punto, matrices y derivadas básicas.

Capítulos:
0:00 Portada y objetivos
1:16 Geometría de un clasificador lineal
5:48 El perceptrón
8:23 Minimización del riesgo empírico
15:00 Mínimos cuadrados en forma matricial
23:29 Máxima verosimilitud y su límite al clasificar
24:49 Cuando mínimos cuadrados falla
26:07 Discriminante de Fisher
29:36 Resumen

Lecturas: Bishop, Pattern Recognition and Machine Learning, cap. 4 (funciones discriminantes: cuadrados, Fisher, perceptrón); Hastie, Tibshirani y Friedman, The Elements of Statistical Learning, cap. 4.

Almacenes y Minería de Datos · Facultad de Ciencias, UNAM.
```

## Video 2/3 · Clasificadores lineales (2/3): Regresión logística, descenso de gradiente y SVM

**Pregunta guía:** ¿Qué pérdida sí sirve para clasificar, y cómo se optimiza en la práctica?

**Estados:** 47–100 · **duración estimada:** 37:06

### Capítulos (estimados; pegar en la descripción tras grabar)

```text
0:00 Portada y objetivos
1:04 La función sigmoide
6:21 Pérdida logística
8:55 Descenso de gradiente
10:54 Parábola contra sigmoide: pasos según el inicio
15:38 Descenso de gradiente estocástico
19:04 Datos separables e interpretación probabilística
22:32 Perceptrón y pérdida bisagra
25:58 Máquinas de soporte vectorial (SVM)
31:42 Regularización L1 y L2
35:58 Resumen
```

### Descripción de YouTube (borrador)

```text
Clasificadores lineales (2/3): Regresión logística, descenso de gradiente y SVM

Qué aprenderás en este video:
• Calcular probabilidades con la sigmoide y escribir la pérdida logística
• Predecir cuántos pasos de gradiente necesita una pérdida según su curvatura
• Distinguir descenso de gradiente, mini-lotes y SGD
• Comparar perceptrón, SVM y regularización L1/L2 como cambios de pérdida

Pregunta guía: ¿Qué pérdida sí sirve para clasificar, y cómo se optimiza en la práctica?

Necesitas: el video 1: pérdida empírica y mínimos cuadrados.

Capítulos:
0:00 Portada y objetivos
1:04 La función sigmoide
6:21 Pérdida logística
8:55 Descenso de gradiente
10:54 Parábola contra sigmoide: pasos según el inicio
15:38 Descenso de gradiente estocástico
19:04 Datos separables e interpretación probabilística
22:32 Perceptrón y pérdida bisagra
25:58 Máquinas de soporte vectorial (SVM)
31:42 Regularización L1 y L2
35:58 Resumen

Lecturas: Bishop, cap. 4 (modelos probabilísticos discriminativos) y cap. 7 (SVM); Hastie et al., caps. 4 y 12; notas de Stanford CS231n sobre clasificación lineal.

Almacenes y Minería de Datos · Facultad de Ciencias, UNAM.
```

## Video 3/3 · Clasificadores lineales (3/3): Clasificación multiclase, softmax y kernels

**Pregunta guía:** ¿Cómo pasamos de 2 clases a K, y qué hacemos cuando una recta no alcanza?

**Estados:** 101–142 · **duración estimada:** 27:01

### Capítulos (estimados; pegar en la descripción tras grabar)

```text
0:00 Portada y objetivos
0:59 Más variables y regiones de decisión
3:42 Más de dos clases
5:00 Softmax y entropía cruzada
8:50 Perceptrón y SVM multiclase
12:47 Estabilidad numérica y temperatura
15:20 Kernels: fronteras curvas
23:02 Comparación de métodos y ejercicio
26:10 Cierre
```

### Descripción de YouTube (borrador)

```text
Clasificadores lineales (3/3): Clasificación multiclase, softmax y kernels

Qué aprenderás en este video:
• Extender el clasificador a K clases con softmax y entropía cruzada
• Derivar el gradiente de softmax y compararlo con perceptrón y SVM multiclase
• Evitar desbordamientos numéricos y controlar la temperatura
• Explicar por qué un kernel curva la frontera en x y es lineal en φ(x)

Pregunta guía: ¿Cómo pasamos de 2 clases a K, y qué hacemos cuando una recta no alcanza?

Necesitas: los videos 1 y 2: pérdida logística y descenso de gradiente.

Capítulos:
0:00 Portada y objetivos
0:59 Más variables y regiones de decisión
3:42 Más de dos clases
5:00 Softmax y entropía cruzada
8:50 Perceptrón y SVM multiclase
12:47 Estabilidad numérica y temperatura
15:20 Kernels: fronteras curvas
23:02 Comparación de métodos y ejercicio
26:10 Cierre

Lecturas: Bishop, cap. 4 (regresión logística multiclase) y cap. 6 (métodos de kernel); Hastie et al., cap. 12; notas de Stanford CS231n sobre softmax.

Almacenes y Minería de Datos · Facultad de Ciencias, UNAM.
```

## Narración por estado

### Video 1/3

#### E01 · Clasificadores lineales (1/3)

**Inicio estimado:** 0:00 del video 1. **Animación (MP4 sin voz):** 1.2 s. **Pausa del HTML:** 1.

Hola, soy Diego Villalba, de la Facultad de Ciencias de la UNAM. Este es el primer video de tres sobre clasificadores lineales. Hoy estudiamos fronteras de decisión, el perceptrón y mínimos cuadrados. Los tres videos forman una clase completa, pero cada uno puede verse por separado.

**Presentador:** Portada. Saluda, di el título completo con la numeración 1/3 y deja dos segundos antes de pasar a los objetivos.

#### E02 · Objetivos del video 1

**Inicio estimado:** 0:25 del video 1. **Animación (MP4 sin voz):** 5.2 s. **Pausa del HTML:** 2.

Al terminar este video podrás hacer cuatro cosas. Interpretar el vector de pesos y el intercepto como la dirección y el desplazamiento de la frontera. Formular aprender como minimizar una pérdida empírica. Derivar mínimos cuadrados y leerlos como máxima verosimilitud. Y explicar por qué cuadrados falla al clasificar y qué propone Fisher. Nos guía una pregunta: si dos rectas aciertan igual, ¿cuál elegir? Necesitas producto punto, matrices y derivadas básicas; explicaremos cada paso. Abajo ves el mapa de la serie: hoy estamos en el primer video. Cuando te pida pausar, intenta responder antes de continuar. Ten papel y calculadora.

**Presentador:** Lee los objetivos como verbos de acción. Señala el mapa de la serie: tres videos que se estudian por separado y se complementan.

#### E03 · Dos nubes

**Inicio estimado:** 1:16 del video 1. **Animación (MP4 sin voz):** 5.0 s. **Pausa del HTML:** 3.

Cada círculo azul pertenece a la clase menos uno y cada cuadrado naranja a la clase más uno. La forma acompaña al color durante toda la clase. Cada punto es una observación y sus coordenadas son dos atributos. Imagina una recta que deje cada clase de un lado. Pausa e intenta describir su inclinación. Estamos mirando datos de entrenamiento: con ellos construiremos el modelo; después necesitaremos otros datos para evaluar sus predicciones.

**Presentador:** Pide pausar el video dos segundos antes de continuar; no avances la recta mientras el alumno imagina su respuesta.

#### E04 · Muchas soluciones

**Inicio estimado:** 1:54 del video 1. **Animación (MP4 sin voz):** 9.0 s. **Pausa del HTML:** 4.

La recta gira y el contador muestra cuándo aparecen errores. En este conjunto hay varias orientaciones que separan las dos clases. Observa una posición con cero errores: ningún punto toca la recta y queda espacio para moverla un poco sin cambiar las decisiones. Por eso hay infinitas rectas separadoras en esta muestra. Ya encontramos el problema de la pregunta inicial: acertar todos estos puntos todavía no nos dice qué recta elegir.

**Presentador:** Señala el contador durante el giro. La pausa termina con margen estricto.

#### E05 · El vector de pesos

**Inicio estimado:** 2:32 del video 1. **Animación (MP4 sin voz):** 7.6 s. **Pausa del HTML:** 5.

La flecha morada representa el vector de pesos, w: un número por atributo. Es perpendicular a la frontera y apunta hacia el lado que predecimos como más uno. El puntaje g es el producto punto de w con x, más un intercepto b. El producto punto multiplica las coordenadas correspondientes y suma los resultados. Al cambiar la dirección de w cambia la inclinación de la frontera. La flecha y la recta giran juntas conservando el ángulo recto.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E06 · Mover el intercepto

**Inicio estimado:** 3:12 del video 1. **Animación (MP4 sin voz):** 6.3 s. **Pausa del HTML:** 6.

Ahora mantenemos w fijo y cambiamos sólo b, el intercepto. La frontera se desplaza paralela a sí misma. Si b aumenta, el puntaje de cualquier posición aumenta y la región predicha como más uno gana terreno. Después regresamos a la posición inicial. Retén esta diferencia: cambiar la dirección de w gira la frontera; cambiar b la desplaza. Aquí las escalas de ambos ejes son iguales para interpretar correctamente los ángulos y las distancias.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E07 · Puntaje y distancia

**Inicio estimado:** 3:51 del video 1. **Animación (MP4 sin voz):** 3.7 s. **Pausa del HTML:** 7.

El signo del puntaje indica el lado, pero su magnitud depende del tamaño de w. Para obtener la distancia euclidiana con signo dividimos el puntaje entre la norma de w. La norma es la longitud del vector y debe ser distinta de cero. En este dibujo vale uno: el cuadrado está a unas más 2.3 unidades y el círculo a unas menos 4.2. Las líneas punteadas muestran el camino perpendicular más corto hasta la frontera.

**Presentador:** Señala primero el segmento perpendicular y después el denominador.

#### E08 · La regla de decisión

**Inicio estimado:** 4:30 del video 1. **Animación (MP4 sin voz):** 3.4 s. **Pausa del HTML:** 8.

La regla de decisión queda así: calcular w transpuesta por x más b y decidir por su signo. La transpuesta sólo permite escribir el producto punto como multiplicación de matrices. Si el puntaje es positivo elegimos más uno; si es negativo, menos uno. Si vale cero, la observación está en la frontera. Para devolver siempre una de las dos clases debemos fijar un desempate, por ejemplo asignar más uno cuando el puntaje sea cero.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E09 · Qué es un hiperplano

**Inicio estimado:** 5:10 del video 1. **Animación (MP4 sin voz):** 4.8 s. **Pausa del HTML:** 9.

Con w distinto de cero, la ecuación de puntaje cero define un hiperplano. En una variable es un punto; en dos, una recta; en tres, un plano. En d variables tiene dimensión d menos uno. Comprueba algo antes de seguir: si duplicamos w y b, ¿cambia la decisión? Pausa. El puntaje se duplica, pero conserva su signo: la frontera y las decisiones permanecen. Más adelante veremos que las probabilidades estimadas sí pueden cambiar.

**Presentador:** Invita a pausar antes de responder sobre duplicar los coeficientes. Mantén el hiperplano visible al explicar la invariancia.

#### E10 · Primera corrección del perceptrón

**Inicio estimado:** 5:48 del video 1. **Animación (MP4 sin voz):** 6.5 s. **Pausa del HTML:** 10.

Ya sabemos leer una frontera. Ahora veremos cómo aprenderla. El perceptrón revisa un punto cada vez y calcula su margen: la etiqueta y multiplicada por el puntaje. Un margen positivo significa que acertó; uno negativo, que falló; cero significa empate. Si el margen es menor o igual a cero, suma eta por y por x a w, y eta por y a b. Eta controla el tamaño de la corrección. Aquí vale 0.2. Sigue el cuadrado marcado durante la primera actualización.

**Presentador:** Define el margen antes de leer la indicadora. Sigue el punto marcado; explica por separado la corrección de w y de b.

#### E11 · Segunda corrección

**Inicio estimado:** 6:30 del video 1. **Animación (MP4 sin voz):** 3.1 s. **Pausa del HTML:** 11.

La actualización anterior dejó un círculo del lado incorrecto. Como su etiqueta es menos uno, ahora la corrección resta eta por x a los pesos y eta al intercepto. Mira cómo cambian la frontera y sus regiones. Arreglar un punto puede desacomodar otros: el perceptrón atiende un caso por actualización. Por eso el orden en que recorremos los datos influye en el camino y puede influir en la recta final.

**Presentador:** Sigue el círculo marcado sin adelantar la tercera actualización.

#### E12 · Tercera corrección

**Inicio estimado:** 7:08 del video 1. **Animación (MP4 sin voz):** 4.1 s. **Pausa del HTML:** 12.

El tercer punto marcado provoca otra actualización. Después de este paso la frontera separa los dieciséis puntos. Tres correcciones bastaron con estos datos, este orden y esta inicialización. La garantía del perceptrón clásico es más general: si la muestra finita es linealmente separable, con una tasa fija positiva termina encontrando un separador en un número finito de correcciones. Si las clases se mezclan y ninguna recta las separa, esa garantía deja de aplicar.

**Presentador:** Espera a ver cero errores. La garantía supone la regla clásica y tasa fija positiva; no promete tres pasos.

#### E13 · ¿Por qué esta recta?

**Inicio estimado:** 7:46 del video 1. **Animación (MP4 sin voz):** 2.9 s. **Pausa del HTML:** 13.

La recta punteada también separa los datos y es distinta. Pausa y explica qué aprendimos: ¿el perceptrón encontró la única solución? No; encontró una que satisface su regla de corrección, y el inicio y el orden pueden cambiarla. Para preferir una frontera necesitamos un criterio. Mínimos cuadrados ajustará etiquetas numéricas; Fisher separará proyecciones; logística modelará probabilidades; SVM buscará margen. Vamos a comparar qué pide cada uno a los mismos datos.

**Presentador:** Deja tres segundos tras la pregunta. Resuelve tú mismo: hay varias soluciones. Recapitula signo, frontera y criterio antes del nuevo bloque.

#### E14 · Aprender es ajustar con datos etiquetados

**Inicio estimado:** 8:23 del video 1. **Animación (MP4 sin voz):** 5.2 s. **Pausa del HTML:** 14.

Antes de comparar criterios, distingamos entrenamiento y predicción. En el entrenamiento recibimos observaciones con sus etiquetas y construimos un modelo. En la predicción usamos ese modelo con una observación nueva cuya etiqueta queremos estimar. Un vecino más cercano guarda los ejemplos de entrenamiento y sus etiquetas. Para predecir busca el ejemplo más parecido y copia su etiqueta. Aquí aprender consiste principalmente en conservar la muestra; en un modelo lineal estimaremos parámetros.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E15 · Un modelo paramétrico

**Inicio estimado:** 9:00 del video 1. **Animación (MP4 sin voz):** 1.4 s. **Pausa del HTML:** 15.

Un modelo paramétrico resume la información en una cantidad fija de números. En nuestro caso son los pesos w y el intercepto b. Durante el entrenamiento los ajustamos usando observaciones etiquetadas; durante la predicción calculamos el puntaje y aplicamos la regla de decisión. En las fórmulas abreviadas podemos escribir sólo w transpuesta por x: pronto veremos cómo incluir también b dentro de ese producto. El modelo ya no necesita guardar cada ejemplo para evaluar su función.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E16 · Vecino más cercano

**Inicio estimado:** 9:40 del video 1. **Animación (MP4 sin voz):** 8.0 s. **Pausa del HTML:** 16.

El rombo claro es una observación nueva. La línea punteada lo conecta con el ejemplo de entrenamiento más cercano: su etiqueta será la predicción. Necesitamos elegir una distancia que tenga sentido para esos atributos. El vecino más cercano admite fronteras complicadas y cualquier número de clases, sin ajustar pesos. Cuando aquí decimos sin entrenamiento, significa sin ese ajuste: sí hay preparación y almacenamiento. En la búsqueda directa, cada predicción calcula distancias a todos los ejemplos guardados.

**Presentador:** Aclara que sin entrenamiento significa sin ajuste paramétrico. La comparación de costo usa búsqueda directa, sin índices de vecinos.

#### E17 · Clasificador lineal

**Inicio estimado:** 10:20 del video 1. **Animación (MP4 sin voz):** 3.2 s. **Pausa del HTML:** 17.

El clasificador lineal resume los datos en w y b, y predice calculando un producto punto y su signo. Eso permite una representación compacta y predicciones rápidas. Pero hemos restringido las fronteras disponibles: para dos atributos sólo consideramos rectas. Quedan dos preguntas: cómo elegimos sus parámetros y qué hacemos si ninguna recta separa los datos. La primera nos lleva a las pérdidas; la segunda, más adelante, a ampliar las características.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E18 · ¿Qué significa predecir bien?

**Inicio estimado:** 10:58 del video 1. **Animación (MP4 sin voz):** 5.2 s. **Pausa del HTML:** 18.

Llamemos x sub i a los atributos de la observación i, y sub i a su etiqueta, y n al número de observaciones. Supondremos que los pares se obtienen independientemente de una misma distribución D: un mecanismo que genera datos. Buscamos un predictor f dentro de una clase de hipótesis, el conjunto de funciones permitidas; por ejemplo, clasificadores lineales. La meta es predecir bien observaciones nuevas de ese mismo mecanismo. Falta precisar cómo medimos bien.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E19 · Pérdida esperada

**Inicio estimado:** 11:37 del video 1. **Animación (MP4 sin voz):** 5.8 s. **Pausa del HTML:** 19.

Elegimos una pérdida: un número que mide cuánto cuesta una predicción para una observación. La pérdida cero-uno vale cero al acertar y uno al fallar. Su valor esperado, el promedio ideal sobre todos los datos que podría generar D, es la probabilidad de error. Otra pérdida es la diferencia cuadrática entre un puntaje numérico y la etiqueta. Cambiar la pérdida cambia lo que premiamos. Como D es desconocida, necesitamos aproximar ese promedio ideal con la muestra disponible.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E20 · Pérdida empírica

**Inicio estimado:** 12:18 del video 1. **Animación (MP4 sin voz):** 6.1 s. **Pausa del HTML:** 20.

La pérdida empírica es el promedio de las pérdidas de nuestros n ejemplos. Empírica significa calculada con los datos observados. Entrenar consiste en buscar parámetros que reduzcan ese promedio dentro de la familia elegida. Más adelante agregaremos una preferencia por modelos menos complejos: la regularización. Comprueba la distinción: ¿cero errores de entrenamiento garantiza cero errores nuevos? Pausa. No: hemos medido los ejemplos usados para aprender. La evaluación fuera de muestra es otra etapa.

**Presentador:** Deja tres segundos antes de responder. Separa explícitamente promedio de entrenamiento y desempeño nuevo.

#### E21 · Dos pérdidas, una misma recta

**Inicio estimado:** 12:56 del video 1. **Animación (MP4 sin voz):** 8.4 s. **Pausa del HTML:** 21.

Presentemos el ejemplo que reutilizaremos: seis estudiantes que estudiaron una, dos, tres, cuatro, cinco y seis horas. Reprobaron los de una, dos y cuatro horas; aprobaron los de tres, cinco y seis. Codificamos reprobó como menos uno y aprobó como más uno. Sobre ellos, la recta de puntajes z igual a menos 1.4 más 0.4 por las horas comete dos errores: su pérdida cero-uno promedio es dos sextos. Su pérdida cuadrática promedio es 3.2 entre seis. Enseguida construiremos ese ajuste.

**Presentador:** Presenta las seis etiquetas antes de nombrar sus pérdidas; señala las filas de tres y cuatro horas. El cálculo de coeficientes viene después.

#### E22 · El sesgo se absorbe

**Inicio estimado:** 13:38 del video 1. **Animación (MP4 sin voz):** 9.2 s. **Pausa del HTML:** 22.

Para simplificar la escritura podemos incorporar b a w y agregar un uno a x. Así el producto ampliado contiene tanto los pesos por atributos como el intercepto por uno. Con w igual a 2, menos 1, b igual a menos 3 y x igual a 3, 1, el puntaje es seis menos uno menos tres: dos. El margen es la etiqueta por ese puntaje. Si es positivo, acertamos. En cero debemos conservar la convención de desempate que elegimos.

**Presentador:** Distingue el margen firmado de la distancia geométrica. Conserva el mismo orden de coeficientes y coordenadas en cada producto.

#### E23 · Por qué no se optimiza directamente

**Inicio estimado:** 14:20 del video 1. **Animación (MP4 sin voz):** 4.0 s. **Pausa del HTML:** 23.

La pérdida cero-uno es un escalón. Mover un poco los parámetros puede no cambiar ninguna decisión: la pérdida queda igual y su pendiente no nos orienta. Encontrar la recta con menos errores es además un problema computacional difícil en general. Usamos pérdidas sustitutas que permiten optimizar con herramientas más manejables: cuadrados, logística y bisagra. No todas son suaves, pero las que veremos son convexas en los parámetros lineales. Cada una penaliza los puntajes de una manera distinta.

**Presentador:** No prometas aquí el detalle de cada curva: la receta general las compara más adelante.

#### E24 · Seis estudiantes y cuadrados

**Inicio estimado:** 15:00 del video 1. **Animación (MP4 sin voz):** 4.7 s. **Pausa del HTML:** 24.

Volvamos a los seis estudiantes para construir el ajuste anunciado. El eje horizontal son horas y el vertical son etiquetas menos uno y más uno. Una recta asignará un puntaje a cada hora. El residuo es la diferencia entre ese puntaje y la etiqueta observada; los cuadrados rojos representan residuos al cuadrado. Si predecimos cero para todos, cada residuo tiene magnitud uno. Seis cuadrados de área uno suman seis: ésa es nuestra pérdida total inicial.

**Presentador:** Recuerda las etiquetas del ejemplo. Distingue etiqueta observada, puntaje y residuo antes de hablar de áreas.

#### E25 · El ajuste de mínimos cuadrados

**Inicio estimado:** 15:40 del video 1. **Animación (MP4 sin voz):** 4.0 s. **Pausa del HTML:** 25.

Al ajustar la recta, la suma de cuadrados baja de seis a 3.2. Obtenemos z igual a menos 1.4 más 0.4 por las horas. Para convertir puntajes en clases buscamos dónde z cambia de signo: ocurre en 3.5 horas. El modelo falla con quien aprobó a las tres horas y quien reprobó a las cuatro. Observa la diferencia entre objetivo y evaluación: minimizamos residuos cuadrados; después contamos errores al aplicar el signo.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E26 · Centrar los datos

**Inicio estimado:** 16:18 del video 1. **Animación (MP4 sin voz):** 3.4 s. **Pausa del HTML:** 26.

Vamos a calcular esos coeficientes a mano. La media de las horas es 3.5 y la media de las etiquetas es cero: hay tres menos unos y tres más unos. Centramos las horas restando 3.5 a cada valor. Eso separa la variación respecto a la media del nivel general. La tabla multiplica cada desviación de horas por su etiqueta. Por ejemplo, para una hora: menos 2.5 por menos uno da 2.5.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E27 · Sumar dos cantidades

**Inicio estimado:** 16:55 del video 1. **Animación (MP4 sin voz):** 1.4 s. **Pausa del HTML:** 27.

Sumamos los productos de desviación por etiqueta y obtenemos siete: lo llamamos S sub x y. Sumamos los cuadrados de las desviaciones de las horas y obtenemos 17.5: S sub x x. El primer número mide cómo varían juntas horas y etiquetas; el segundo, cuánto varían las horas. Pausa y verifica una fila y ambas sumas. Usaremos las sumas sin dividir entre n porque ese factor se cancelaría al formar su cociente.

**Presentador:** Invita a pausar y verificar una fila; deja tres segundos. Señala las dos sumas y explica qué resume cada una.

#### E28 · Pendiente e intercepto

**Inicio estimado:** 17:33 del video 1. **Animación (MP4 sin voz):** 2.4 s. **Pausa del HTML:** 28.

La pendiente es S sub x y entre S sub x x: siete entre 17.5 da 0.4. El intercepto hace que la recta pase por las medias: media de y menos pendiente por media de x. Es cero menos 0.4 por 3.5, igual a menos 1.4. Comprueba el corte con cero: pausa y resuelve menos 1.4 más 0.4 por x igual a cero. Sale 3.5. Ya calculamos el modelo; ahora veremos cómo generalizar ese cálculo a muchos atributos.

**Presentador:** Pide pausar antes de resolver el cruce. Anuncia que la forma matricial generaliza el cálculo manual ya terminado.

#### E29 · El plano de parámetros

**Inicio estimado:** 18:14 del video 1. **Animación (MP4 sin voz):** 12.2 s. **Pausa del HTML:** 29.

Cambiamos de dibujo: cada punto representa ahora una pareja de parámetros, intercepto y pendiente. Ya no representa a un estudiante. Las curvas de nivel unen parámetros con la misma suma de cuadrados. El centro corresponde a la menor pérdida. Son elipses porque la pérdida es cuadrática en los parámetros; al derivarla obtenemos ecuaciones lineales. Ése es el puente entre el tazón de la imagen y el sistema que resolveremos.

**Presentador:** Aclara que los ejes ahora representan parámetros, no atributos.

#### E30 · Resolver un sistema

**Inicio estimado:** 18:50 del video 1. **Animación (MP4 sin voz):** 6.4 s. **Pausa del HTML:** 30.

X reúne los datos en una matriz: una fila por estudiante, una columna de unos para el intercepto y otra para las horas. Las ecuaciones normales forman el sistema de dos por dos de la pantalla. Sus columnas son independientes, así que este ejemplo tiene una solución única. La inversa resume cómo despejarla algebraicamente. En una implementación se resuelve el sistema con métodos numéricos como QR o SVD; lo esencial aquí es que resolvemos ecuaciones lineales.

**Presentador:** Explica qué representa cada columna. Conserva QR/SVD sólo como recomendación de implementación; la actividad es interpretar el sistema.

#### E31 · Qué significa un salto

**Inicio estimado:** 19:30 del video 1. **Animación (MP4 sin voz):** 3.4 s. **Pausa del HTML:** 31.

Las flechas hacia el centro representan resolver directamente ese sistema. Un salto significa que no seguimos una búsqueda de pequeños pasos desde una estimación inicial; el cálculo directo sí requiere operaciones. La condición importante es que las columnas sean independientes. Si una columna repitiera la información de otra, varios coeficientes podrían representar el mismo ajuste y la inversa escrita no existiría. Conserva por ahora esta conexión: pérdida cuadrática, derivada lineal y sistema de ecuaciones.

**Presentador:** Usa un salto sólo para contrastar solución directa e iteraciones. La pseudoinversa queda como ampliación en el guion de estudio.

#### E32 · Mínimos cuadrados con matrices

**Inicio estimado:** 20:10 del video 1. **Animación (MP4 sin voz):** 7.2 s. **Pausa del HTML:** 32.

Escribamos lo mismo para cualquier cantidad de atributos. Cada fila de X es una observación y cada entrada de w un coeficiente. En este bloque ponemos primero el intercepto: w es menos 1.4, 0.4 y cada fila es uno, horas. Antes agregamos el uno al final; cambiar el orden de ambas listas conserva el producto. X por w calcula los seis puntajes juntos. Restar y produce los residuos; elevar su norma al cuadrado suma sus cuadrados. Dividir entre n da la pérdida promedio.

**Presentador:** Señala el orden (intercepto, pendiente). En E22 el uno se agregó al final; aquí está al principio y también cambia el orden de w.

#### E33 · La norma de los residuos

**Inicio estimado:** 20:53 del video 1. **Animación (MP4 sin voz):** 5.4 s. **Pausa del HTML:** 33.

Los residuos de los estudiantes de una y seis horas son cero. Los otros son 0.4, menos 1.2, más 1.2 y menos 0.4. Al elevar al cuadrado se pierde el signo: sumamos cero, 0.16, 1.44, 1.44, 0.16 y cero. El total es 3.2; el promedio es aproximadamente 0.53. Es la misma cuenta de las áreas rojas, escrita con matrices. Pausa y verifica que reconoces cada residuo en su estudiante.

**Presentador:** Relaciona cada entrada del vector con su estudiante; invita a pausar antes de proseguir a la derivación.

#### E34 · El gradiente, línea por línea

**Inicio estimado:** 21:30 del video 1. **Animación (MP4 sin voz):** 6.2 s. **Pausa del HTML:** 34.

Para derivar trabajaremos con la suma de cuadrados, sin dividir entre n. Suma y promedio tienen el mismo mínimo porque n es una constante positiva. Expandimos el producto del vector de residuos por sí mismo. Los dos términos cruzados son iguales y se reúnen con factor menos dos. El término y transpuesta por y es constante respecto a w: su derivada es cero. Resulta dos X transpuesta X por w menos dos X transpuesta y. Para el gradiente del promedio dividimos todo entre n.

**Presentador:** Declara antes de derivar que se usa la suma. Para el promedio, tanto gradiente como Hessiano llevan 1/n.

#### E35 · Igualar a cero

**Inicio estimado:** 22:14 del video 1. **Animación (MP4 sin voz):** 4.4 s. **Pausa del HTML:** 35.

En el mínimo, el gradiente es cero. Dividimos la ecuación entre dos y pasamos el término conocido al otro lado: X transpuesta X por w igual a X transpuesta y. Son las ecuaciones normales. Fíjate en qué desconocemos: sólo w; las matrices restantes se calculan con los datos. Si las columnas de X son independientes, podemos despejar con la inversa escrita. Con suma o promedio obtenemos exactamente esta misma ecuación.

**Presentador:** Recuerda que en software se resuelve con QR o SVD, sin formar la inversa explícitamente.

#### E36 · Comprobar con números

**Inicio estimado:** 22:50 del video 1. **Animación (MP4 sin voz):** 6.4 s. **Pausa del HTML:** 36.

En nuestro ejemplo, X transpuesta X contiene 6, 21, 21 y 91; X transpuesta y contiene cero y siete. Resolver devuelve menos 1.4 y 0.4. La matriz de segundas derivadas, llamada Hessiano, mide la curvatura. Para la suma es dos X transpuesta X; para el promedio se divide entre n. Es semidefinida positiva: la pérdida es convexa y cualquier punto crítico es mínimo global. Con estas columnas independientes, el mínimo además es único.

**Presentador:** En pantalla el Hessiano se refiere explícitamente a la suma. El gradiente numérico mostrado con sombrero corresponde al promedio.

#### E37 · Cuadrados y verosimilitud

**Inicio estimado:** 23:29 del video 1. **Animación (MP4 sin voz):** 4.2 s. **Pausa del HTML:** 37.

Hay otra lectura del mismo objetivo. Imagina una respuesta numérica que fluctúa alrededor de la recta con ruido normal de varianza fija. La campana representa qué respuestas serían más probables para unas horas dadas: su centro está sobre la recta. Al alejarnos del centro, la densidad disminuye. Elegir los parámetros que hacen más verosímiles las respuestas observadas equivale a minimizar cuadrados. Vamos a ver por qué aparece exactamente esa pérdida.

**Presentador:** Explica la campana y el supuesto de respuesta continua. La derivación de verosimilitud se revela en E38; no la adelantes visualmente.

#### E38 · ¿Tiene sentido para clasificar?

**Inicio estimado:** 24:06 del video 1. **Animación (MP4 sin voz):** 9.4 s. **Pausa del HTML:** 38.

Multiplicamos las densidades de las observaciones y tomamos logaritmos: el producto se convierte en suma. Al cambiar de signo para minimizar, lo que depende de los parámetros es la suma de residuos cuadrados multiplicada por una constante positiva. De ahí sale mínimos cuadrados. Pero nuestras etiquetas sólo admiten dos valores: una distribución normal no representa esa respuesta binaria. Cuadrados sigue siendo un criterio posible para clasificar; lo que no corresponde aquí es esa interpretación probabilística. Para modelar probabilidades binarias usaremos otra distribución.

**Presentador:** Acompaña las seis líneas de verosimilitud. Aclara que falla la interpretación normal de la etiqueta binaria, no la posibilidad de usar cuadrados.

#### E39 · Una predicción antes de cambiar datos

**Inicio estimado:** 24:49 del video 1. **Animación (MP4 sin voz):** 4.2 s. **Pausa del HTML:** 39.

Antes, probemos qué exige ajustar etiquetas como números exactos. Volvemos al plano de dos atributos y a otra muestra: trece observaciones que mínimos cuadrados separa sin errores. Llegarán cinco cuadrados nuevos, lejos de la nube y del lado correcto. ¿Esperarías que agregarlos cambiara mucho la frontera? Pausa y escribe tu predicción. Al continuar mantendremos los puntos originales y veremos cómo cambia el ajuste al incorporar los nuevos.

**Presentador:** Deja tres segundos para invitar a pausar antes de incorporar los puntos lejanos en E40.

#### E40 · El costo de estar muy lejos

**Inicio estimado:** 25:24 del video 1. **Animación (MP4 sin voz):** 7.0 s. **Pausa del HTML:** 40.

Los cinco puntos llegan y el ajuste cambia hasta cometer tres errores. Con la recta anterior, el primer lejano tenía puntaje cercano a 5.2 aunque su etiqueta era más uno. Su residuo al cuadrado era aproximadamente 17.8, calculado sin redondear. Para cuadrados no basta estar del lado correcto: quiere puntajes cercanos a más uno o menos uno. Un acierto con puntaje muy grande también cuesta. Al reducir ese costo, el ajuste puede sacrificar otras decisiones. Ésa es una consecuencia del objetivo.

**Presentador:** Relaciona el puntaje 5.2 con la meta numérica +1. Concluye por qué un acierto puede tener pérdida alta.

#### E41 · Fisher: mirar las sombras

**Inicio estimado:** 26:07 del video 1. **Animación (MP4 sin voz):** 5.7 s. **Pausa del HTML:** 41.

Fisher propone otro criterio. En lugar de acercar cada puntaje a una etiqueta numérica, busca una dirección para proyectar las clases. Imagina observar sus sombras sobre una recta: queremos centros separados y poca dispersión dentro de cada clase. La dirección que une las medias es una primera idea, pero puede funcionar mal si las nubes se alargan en esa dirección. Mantendremos los puntos y giraremos sólo la dirección desde la que miramos.

**Presentador:** Explica que las sombras están centradas en el punto medio.

#### E42 · Girar la dirección

**Inicio estimado:** 26:45 del video 1. **Animación (MP4 sin voz):** 7.2 s. **Pausa del HTML:** 42.

Al girar cambian tanto la separación de los centros como la dispersión de las sombras. J divide la separación de medias al cuadrado entre la dispersión interna. Así compara separación relativa: dos centros alejados ayudan menos si sus clases también están muy extendidas. En la dirección de las medias J vale aproximadamente 4.22; cerca de ochenta grados alcanza 5.64. Mirar en la dirección opuesta da el mismo cociente: cambia el signo de las proyecciones, no su separación.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E43 · Escribir el cociente

**Inicio estimado:** 27:26 del video 1. **Animación (MP4 sin voz):** 3.4 s. **Pausa del HTML:** 43.

La fórmula describe esas sombras. La media proyectada de una clase es w transpuesta por su media original. El numerador mide la diferencia entre ambas medias proyectadas al cuadrado. El denominador suma la dispersión de las observaciones alrededor de la media de su propia clase, después de proyectarlas. Las matrices guardan esas cantidades de forma compacta. Multiplicar w por una constante no nula multiplica arriba y abajo por su cuadrado: J no cambia. Estamos eligiendo dirección, todavía no un umbral.

**Presentador:** Lee primero el significado de numerador y denominador; después los símbolos. La dirección aún no determina el umbral.

#### E44 · Las matrices de Fisher

**Inicio estimado:** 28:08 del video 1. **Animación (MP4 sin voz):** 2.4 s. **Pausa del HTML:** 44.

Llamamos delta m a la diferencia entre las dos medias. S sub B es delta m por su transpuesta: permite expresar la separación entre clases como una forma cuadrática. S sub W suma, dentro de cada clase, los productos de las desviaciones respecto a su media: resume la dispersión interna. Al poner w a ambos lados de cada matriz obtenemos la separación y dispersión proyectadas. Este criterio usa medias y dispersiones; para definirlo no hace falta suponer distribuciones gaussianas.

**Presentador:** S_B resume separación de medias y S_W dispersión dentro de clases. La referencia al criterio no supone gaussianidad.

#### E45 · Dirección y umbral

**Inicio estimado:** 28:49 del video 1. **Animación (MP4 sin voz):** 5.4 s. **Pausa del HTML:** 45.

Si S sub W es definida positiva, la dirección óptima es proporcional a su inversa por la diferencia de medias. En pantalla dibujamos el signo que apunta hacia B; ambos signos dan el mismo J. Después falta decidir dónde cortar la proyección. Aquí elegimos el punto medio. Bajo clases gaussianas con covarianza común y previas y costos iguales, coincide con LDA. Comprueba: ¿Fisher entrega automáticamente una probabilidad? Pausa. No: entrega una dirección; para clasificar añadimos un umbral. Aquí termina la primera parte. Antes de continuar, explica qué optimizan cuadrados y Fisher.

**Presentador:** Deja tres segundos antes de responder la comprobación. Ofrece un corte de estudio al terminar E45 y remite al repaso de la parte 1.

#### E46 · Resumen del video 1

**Inicio estimado:** 29:36 del video 1. **Animación (MP4 sin voz):** 4.6 s. **Pausa del HTML:** 46.

Resumamos. Un clasificador lineal decide con el signo de w transpuesta x más b: w gira la frontera y b la desliza. Aprender es minimizar la pérdida empírica, el promedio de la pérdida sobre los datos. Con pérdida cuadrática la solución tiene fórmula cerrada, X transpuesta X inversa por X transpuesta y, y coincide con máxima verosimilitud si el ruido es gaussiano. Fisher elige la proyección que mejor separa las sombras. Pero vimos el defecto: cuadrados castiga un acierto muy lejano, y necesitamos una pérdida pensada para clasificar. Eso nos lleva al siguiente video.

**Presentador:** Deja un respiro tras cada línea del resumen. Cierra con la tensión que abre el video 2: la pérdida cuadrática no está hecha para clasificar.

### Video 2/3

#### E47 · Clasificadores lineales (2/3)

**Inicio estimado:** 0:00 del video 2. **Animación (MP4 sin voz):** 1.7 s. **Pausa del HTML:** 47.

Video dos de tres: regresión logística, descenso de gradiente y SVM. Si no viste el primer video, lo mínimo que necesitas es la idea de pérdida empírica y la forma matricial de mínimos cuadrados.

**Presentador:** Portada del video 2. Si grabas por separado, empieza aquí con un saludo breve y repite el título completo.

#### E48 · Objetivos del video 2

**Inicio estimado:** 0:19 del video 2. **Animación (MP4 sin voz):** 5.2 s. **Pausa del HTML:** 48.

Al terminar este video podrás calcular probabilidades con la sigmoide y escribir la pérdida logística; predecir cuántos pasos de gradiente necesita una pérdida según su curvatura; distinguir descenso de gradiente, mini-lotes y SGD; y comparar perceptrón, SVM y regularización como cambios de pérdida. La pregunta guía es: ¿qué pérdida sí sirve para clasificar y cómo se optimiza en la práctica? Hay un contraste que conviene guardar desde ahora: una parábola se resuelve en un paso, una sigmoide necesita muchos, y el número depende de dónde empieces.

**Presentador:** Lee los objetivos como verbos de acción. Remite al video 1 para pérdida empírica y mínimos cuadrados; marca en el mapa dónde estamos.

#### E49 · ¿Una probabilidad de 1.2?

**Inicio estimado:** 1:04 del video 2. **Animación (MP4 sin voz):** 6.7 s. **Pausa del HTML:** 49.

Comenzamos la segunda parte. Ya sabemos que una recta puede aprenderse con criterios distintos; ahora queremos modelar probabilidades. Volvemos a los seis estudiantes y cambiamos sólo la codificación: reprobó es cero y aprobó es uno. Una recta ajustada por cuadrados puede salir del intervalo permitido: aquí llega a menos 0.2 y 1.2. Necesitamos una función que convierta cualquier puntaje en un valor entre cero y uno, y un objetivo adecuado para aprender sus parámetros.

**Presentador:** Abre como una parte que se puede retomar: recupera puntaje y criterio y anuncia probabilidades. Aclara el cambio de etiquetas a 0/1.

#### E50 · Puntaje y sigmoide

**Inicio estimado:** 1:43 del video 2. **Animación (MP4 sin voz):** 4.2 s. **Pausa del HTML:** 50.

La sigmoide recibe un puntaje z y devuelve uno entre uno más exponencial de menos z. Para un puntaje muy negativo da una probabilidad cercana a cero; para uno muy positivo, cercana a uno. En cero da un medio. El puntaje sigue siendo afín en las horas: intercepto más pendiente por x. La animación conecta una recta con una curva, pero los coeficientes logísticos se aprenden con otro objetivo. No basta transformar los coeficientes de mínimos cuadrados.

**Presentador:** La transformación visual no es un procedimiento para ajustar logística.

#### E51 · Probabilidad y decisión

**Inicio estimado:** 2:24 del video 2. **Animación (MP4 sin voz):** 3.4 s. **Pausa del HTML:** 51.

Para decidir aprobó elegimos, por ahora, una probabilidad mayor o igual a 0.5. Como la sigmoide es creciente y en cero vale 0.5, eso equivale a un puntaje mayor o igual a cero. En este ejemplo el corte vuelve a ser 3.5 horas por su simetría. Pausa: ¿usar sigmoide hace curva la frontera en los atributos originales? No; transforma el puntaje en probabilidad, pero el cambio de clase sigue en z igual a cero. Otros costos pueden justificar otro umbral.

**Presentador:** Mantén la curva y el corte visibles al preguntar por la frontera; deja tres segundos antes de dar la respuesta.

#### E52 · La multa de cada observación

**Inicio estimado:** 3:06 del video 2. **Animación (MP4 sin voz):** 2.8 s. **Pausa del HTML:** 52.

Para cada estudiante asignamos probabilidad p a aprobar y uno menos p a reprobar. La verosimilitud usa la probabilidad de lo que realmente ocurrió. Tomamos su logaritmo negativo como pérdida: si aprobó, menos logaritmo de p; si reprobó, menos logaritmo de uno menos p. Una probabilidad pequeña para la etiqueta observada produce una multa grande. Al iniciar con parámetros cero, todos reciben un medio y cada pérdida vale aproximadamente 0.693. Entrenaremos reduciendo el promedio.

**Presentador:** Define la pérdida para ambas etiquetas; no afirmes que todas las barras bajan.

#### E53 · Entrenar con Newton

**Inicio estimado:** 3:44 del video 2. **Animación (MP4 sin voz):** 7.8 s. **Pausa del HTML:** 53.

Ahora el ajuste avanza con Newton, un método iterativo que explicaremos más adelante. Al cambiar los coeficientes cambian la curva y las seis pérdidas. El promedio baja hasta aproximadamente 0.413. Algunas barras crecen: un mejor ajuste total puede aceptar más pérdida en ciertos casos. Los estudiantes de tres y cuatro horas contradicen una tendencia creciente y siguen siendo difíciles de explicar. Ya vimos el modelo funcionar; ahora abriremos el cálculo para entender cómo se aprende.

**Presentador:** Muestra Newton como anticipo; su explicación viene en E67 y E69. El alumnado debe identificar aquí qué promedio disminuye.

#### E54 · Las propiedades de la sigmoide

**Inicio estimado:** 4:24 del video 2. **Animación (MP4 sin voz):** 9.2 s. **Pausa del HTML:** 54.

Antes de derivar, repasemos la sigmoide. Escribiremos el puntaje como w transpuesta por x, incluyendo el intercepto mediante la coordenada constante. Su exponencial siempre es positiva: el resultado queda estrictamente entre cero y uno para puntajes finitos. Si el puntaje vale cero, la exponencial vale uno y la probabilidad es un medio. Estas dos propiedades conectan una fórmula con nuestra regla de decisión.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E55 · Simetría de la sigmoide

**Inicio estimado:** 4:58 del video 2. **Animación (MP4 sin voz):** 5.4 s. **Pausa del HTML:** 55.

La probabilidad de la clase negativa es uno menos la probabilidad de la positiva. Si llamamos a al puntaje, uno menos sigma de a es uno menos uno entre uno más exponencial de menos a. Al reunir el numerador y multiplicar por exponencial de a, obtenemos uno entre uno más exponencial de a: sigma de menos a. Cambiar el signo del puntaje intercambia las probabilidades. Por eso 0.88 para una clase corresponde a 0.12 para la otra.

**Presentador:** Lee la fracción en grupos de numerador y denominador; evita dictar símbolos sin explicar la igualdad.

#### E56 · Escalar w

**Inicio estimado:** 5:38 del video 2. **Animación (MP4 sin voz):** 11.5 s. **Pausa del HTML:** 56.

Multipliquemos todos los coeficientes, incluido el intercepto, por una constante k positiva. Los signos se conservan y la frontera no cambia. Si k es mayor que uno, los puntajes no nulos se alejan de cero y las probabilidades se hacen más extremas: la curva es más empinada. En x igual a 0.3, la probabilidad parte de 0.82 y se acerca a uno. Si el modelo ya separa correctamente todos los datos, este crecimiento puede seguir reduciendo la pérdida. Volveremos a esa consecuencia.

**Presentador:** Especifica k positiva y escala conjunta de pesos e intercepto. Una k negativa invierte signos.

#### E57 · La pérdida logística

**Inicio estimado:** 6:21 del video 2. **Animación (MP4 sin voz):** 14.0 s. **Pausa del HTML:** 57.

Recuperamos etiquetas menos uno y más uno para escribir ambos casos juntos. La probabilidad de la etiqueta correcta es sigma de y por el puntaje: para y positiva usa sigma de z; para y negativa, sigma de menos z. Llamamos margen m al producto y por z. La pérdida es menos logaritmo de sigma de m, equivalente a logaritmo de uno más exponencial de menos m. En margen cero vale 0.693. Con margen negativo grande cuesta mucho; con margen positivo grande se acerca a cero.

**Presentador:** Recuerda las etiquetas ±1 antes de introducir m. Distingue pérdida de un dato y promedio de entrenamiento.

#### E58 · Con los seis estudiantes

**Inicio estimado:** 7:06 del video 2. **Animación (MP4 sin voz):** 5.4 s. **Pausa del HTML:** 58.

La tabla vuelve a los mismos seis estudiantes con la logística ajustada. Para cada uno calculamos puntaje, margen y pérdida. La pérdida promedio es 0.413, la misma que con etiquetas cero y uno: cambió la escritura, no el modelo. Pausa: ¿una observación bien clasificada tiene necesariamente pérdida logística cero? No. Tiene margen positivo, pero conserva una pérdida positiva que disminuye al aumentar ese margen. Esta diferencia será importante al comparar con la SVM.

**Presentador:** Invita a pausar antes de responder sobre pérdida cero. Usa esa respuesta como preparación para bisagra.

#### E59 · Dos condiciones de óptimo

**Inicio estimado:** 7:44 del video 2. **Animación (MP4 sin voz):** 5.2 s. **Pausa del HTML:** 59.

Comparemos cómo encontrar los parámetros. En mínimos cuadrados, al igualar el gradiente a cero queda un sistema lineal: w aparece multiplicando matrices conocidas. En logística w también está dentro de una sigmoide; la ecuación resultante es no lineal en los parámetros. Una cosa es la forma de la frontera y otra la ecuación para aprenderla. Podemos tener una frontera recta cuyo entrenamiento necesite muchas iteraciones.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E60 · Por qué recurrimos a iteraciones

**Inicio estimado:** 8:18 del video 2. **Animación (MP4 sin voz):** 3.4 s. **Pausa del HTML:** 60.

Al expandir la suma logística, distintas observaciones introducen distintas exponenciales de los parámetros. En general no podemos despejar todos los coeficientes con una fórmula como la de mínimos cuadrados. Por eso usamos métodos numéricos iterativos: partimos de unos valores, medimos cómo mejorar y repetimos. En las expresiones, cada x incluye la coordenada uno del intercepto. La pregunta siguiente es cómo decidir la dirección y el tamaño de cada paso.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E61 · Descenso de gradiente

**Inicio estimado:** 8:55 del video 2. **Animación (MP4 sin voz):** 6.9 s. **Pausa del HTML:** 61.

El gradiente reúne las derivadas parciales de la pérdida: indica cómo cambia al mover cada parámetro. Apunta hacia el máximo aumento local. Para reducirla avanzamos en sentido contrario: eso es descenso de gradiente. En la imagen, cada eje es un parámetro y cada curva une ajustes con la misma pérdida. La flecha es perpendicular a esa curva. Nos sirve como orientación local; aún debemos decidir cuánto avanzar.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E62 · Paso a paso

**Inicio estimado:** 9:30 del video 2. **Animación (MP4 sin voz):** 7.4 s. **Pausa del HTML:** 62.

La actualización es w nuevo igual a w actual menos eta por el gradiente. Eta, una cantidad positiva, es la tasa de aprendizaje. La resta invierte la dirección de aumento; eta decide la longitud del movimiento. Aquí usamos 0.35 y vemos bajar la pérdida paso a paso. Un gradiente calculado correctamente no basta para asegurar una buena trayectoria: un paso demasiado grande puede alejarnos del mínimo. Vamos a aislar ese efecto en una dimensión.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E63 · El tamaño de paso

**Inicio estimado:** 10:10 del video 2. **Animación (MP4 sin voz):** 9.7 s. **Pausa del HTML:** 63.

En una parábola de un solo parámetro, llamemos c a su curvatura, que es constante y positiva. Después de cada paso, la distancia con signo al óptimo se multiplica por uno menos eta por c. Con eta igual a 0.5 entre c se reduce a la mitad. Con uno entre c se vuelve cero: llegamos en un paso. Con 1.9 entre c cambia de signo y disminuye; con 2.1 entre c cambia de signo y aumenta. El tamaño de paso debe corresponder a la curvatura.

**Presentador:** Explica error como diferencia del parámetro al óptimo, no como etiqueta mal clasificada. Relaciona cada factor con su rebote.

#### E64 · Predice: pasos de gradiente

**Inicio estimado:** 10:54 del video 2. **Animación (MP4 sin voz):** 4.8 s. **Pausa del HTML:** 64.

Pausa. Con los seis estudiantes y un solo parámetro, la pendiente w, usamos descenso de gradiente con paso igual a uno sobre la curvatura. ¿Cuántos pasos necesita cada pérdida para llegar al mínimo? Opción A: ambas, un paso. Opción B: la parábola un paso, la sigmoide varios, según el punto de partida. Opción C: ambas unas doce iteraciones. Pausa y decide; si dudas, piensa qué ocurre con una parábola cuya curvatura es constante.

**Presentador:** Deja unos 20 segundos con la pregunta visible y no adelantes la respuesta; los dos paneles de pérdida aparecen en el estado siguiente.

#### E65 · La parábola: un paso

**Inicio estimado:** 11:32 del video 2. **Animación (MP4 sin voz):** 9.6 s. **Pausa del HTML:** 65.

Simplificamos el ejemplo de estudiantes para comparar pérdidas con un solo parámetro. Centramos las horas restando 3.5 y fijamos el intercepto centrado en cero: sólo aprendemos la pendiente. La pérdida cuadrática es una parábola de curvatura 5.83. Con eta igual a uno entre esa curvatura, los inicios menos tres, dos y seis llegan al mínimo en un paso. Es una propiedad de esta cuadrática de una dimensión con ese paso exacto; no de cualquier problema de mínimos cuadrados con una tasa escalar.

**Presentador:** Declara las horas centradas y el intercepto fijado: sólo se compara una pendiente. No generalices un paso a cuadráticas multidimensionales.

#### E66 · La sigmoide: depende del inicio

**Inicio estimado:** 12:16 del video 2. **Animación (MP4 sin voz):** 10.4 s. **Pausa del HTML:** 66.

Con las mismas horas centradas, la pérdida logística tiene curvatura variable. Usamos una cota de curvatura, aproximadamente 0.73, para fijar eta en uno entre esa cota. Desde menos tres necesitamos 12 pasos; desde dos, 15; desde seis, 36. Paramos al quedar a menos de 0.02 del parámetro óptimo. No compares sólo esos conteos: observa que el mismo algoritmo y la misma tasa recorren distancias distintas según el inicio y la forma de la pérdida.

**Presentador:** Explica cota como límite superior de la curvatura y tolerancia como criterio de parada. Los conteos sólo describen este experimento.

#### E67 · Por qué cambia el número de pasos

**Inicio estimado:** 12:54 del video 2. **Animación (MP4 sin voz):** 2.4 s. **Pausa del HTML:** 67.

En la parábola, una sola curvatura describe todo el valle. En logística cambia según la posición; con este paso fijo el avance puede ser lento lejos del mínimo. Newton usa la curvatura local para ajustar el paso. Aquí converge en cuatro pasos desde dos, pero desde cuatro salta demasiado lejos y se dispara. Amortiguarlo significa acortar ese movimiento cuando hace falta. Pausa: ¿menos pasos garantiza menos tiempo de cómputo? No; un paso de Newton requiere calcular y resolver más información que uno de gradiente.

**Presentador:** Deja tres segundos antes de responder sobre tiempo de cómputo. Explica amortiguar como acortar el paso.

#### E68 · Comparar los valles

**Inicio estimado:** 13:38 del video 2. **Animación (MP4 sin voz):** 10.4 s. **Pausa del HTML:** 68.

Regresamos a dos parámetros: intercepto y pendiente. Cuadrados tiene niveles elípticos; logística, niveles no cuadráticos. Ambas pérdidas son convexas en estos parámetros: no tienen valles locales de pérdida mayor que el mínimo global. Sin embargo, convexa no significa que el mínimo se alcance con parámetros finitos ni que esos parámetros sean únicos. Vamos a distinguir tres preguntas: si existe una solución, si es única y si el algoritmo llega a ella.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E69 · Gradiente y Newton

**Inicio estimado:** 14:16 del video 2. **Animación (MP4 sin voz):** 7.4 s. **Pausa del HTML:** 69.

La trayectoria gris resume unos tres mil pasos de gradiente con tasa 0.5 y las horas sin reescalar. La amarilla muestra Newton: usa el gradiente y el Hessiano, la matriz de curvatura, para resolver una corrección local. Queda muy cerca en cuatro o cinco pasos. Son resultados de este ejemplo. Reescalar atributos, cambiar la tasa o exigir otra tolerancia cambia el recorrido. Lo que comparamos aquí es el comportamiento de los pasos, no un tiempo universal de entrenamiento.

**Presentador:** Los 4–5 pasos son una aproximación visual, no la tolerancia final del solver.

#### E70 · Existencia, unicidad y convergencia

**Inicio estimado:** 14:57 del video 2. **Animación (MP4 sin voz):** 1.4 s. **Pausa del HTML:** 70.

En esta muestra existe un óptimo logístico finito y es único. ¿Por qué? Las columnas de X son independientes, y ninguna dirección separa las clases perfectamente ni deja todas bien orientadas con algunas empatadas y otras estrictamente separadas. Esa última situación se llama cuasi separación. Después, para llegar al óptimo necesitamos un algoritmo bien configurado. Pausa y distingue: convexidad describe la pérdida; existencia y unicidad describen su solución; convergencia describe la trayectoria del algoritmo. Son preguntas relacionadas, pero diferentes.

**Presentador:** Pronuncia despacio la definición de cuasi separación. Termina con la comprobación existencia/solución/algoritmo y deja tiempo para pausar.

#### E71 · Gradiente con pocos datos

**Inicio estimado:** 15:38 del video 2. **Animación (MP4 sin voz):** 12.2 s. **Pausa del HTML:** 71.

Hasta ahora, un paso de gradiente usa todos los datos. Como la pérdida es un promedio, su gradiente también es el promedio de los gradientes individuales. Si n es enorme, calcularlo completo en cada paso resulta costoso. Podemos estimarlo con un grupo pequeño elegido al azar: un mini-lote. Con un solo ejemplo obtenemos descenso de gradiente estocástico, o SGD. Las flechas muestran la contribución de cada estudiante cuando los parámetros son cero.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E72 · Promedio completo y mini-lote

**Inicio estimado:** 16:16 del video 2. **Animación (MP4 sin voz):** 4.4 s. **Pausa del HTML:** 72.

El promedio de las seis flechas es cero, menos 0.58. Usando sólo los estudiantes dos y cinco obtenemos cero, menos 0.75. Es una estimación distinta, pero aquí apunta en un sentido parecido y usa menos datos. Elegir mini-lotes al azar evita depender siempre del mismo par. Cada paso puede ser ruidoso y no tiene que reducir la pérdida completa; la idea es acumular muchas correcciones con una tasa adecuada.

**Presentador:** El par de estudiantes ilustra un mini-lote; el muestreo aleatorio se explica como parte del algoritmo, no como propiedad de ese par fijo.

#### E73 · El gradiente de un dato

**Inicio estimado:** 16:53 del video 2. **Animación (MP4 sin voz):** 9.2 s. **Pausa del HTML:** 73.

Derivemos la contribución de un estudiante. Su pérdida es menos logaritmo de sigma de m, con m igual a y por w transpuesta x. La derivada del logaritmo aporta uno entre sigma de m. La derivada de la sigmoide aporta sigma de m por uno menos sigma de m. Esos factores sigma se cancelan. La regla de la cadena agrega y por x. Queda menos uno menos sigma de m, por y x; usando la simetría, es menos sigma de menos m por y x.

**Presentador:** Señala la cancelación del factor sigma; al decir menos uno menos sigma, precisa el agrupamiento: negativo de (1−sigma(m)).

#### E74 · La actualización de SGD

**Inicio estimado:** 17:38 del video 2. **Animación (MP4 sin voz):** 3.4 s. **Pausa del HTML:** 74.

Restar ese gradiente produce w nuevo igual a w más eta por sigma de menos m por y x. La etiqueta decide el sentido de la corrección; x decide su dirección; sigma de menos m modula cuánto pesa ese dato. Para el estudiante de seis horas, x ampliado es uno, seis y la etiqueta es positiva. En w igual a cero, sigma vale un medio, así que su gradiente es menos 0.5, menos 3. Actualizar consiste en restar ese vector multiplicado por eta.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E75 · Cuánto se mueve cada dato

**Inicio estimado:** 18:21 del video 2. **Animación (MP4 sin voz):** 9.2 s. **Pausa del HTML:** 75.

Si el dato está muy mal clasificado, m es muy negativo y sigma de menos m se acerca a uno: recibe una corrección fuerte. Si está bien clasificado con margen grande, ese peso se acerca a cero: la corrección es pequeña. En margen cero pesa un medio. Pausa: ¿todos los errores contribuyen igual? No; logística distingue por el puntaje, y la contribución también depende del tamaño de x. Eso explica tanto su aprendizaje gradual como sus posibles dificultades con atributos de gran magnitud.

**Presentador:** Deja tres segundos antes de responder. La norma de x también interviene en la contribución del dato.

#### E76 · La trampa de los datos separables

**Inicio estimado:** 19:04 del video 2. **Animación (MP4 sin voz):** 9.3 s. **Pausa del HTML:** 76.

Ahora cambiamos las etiquetas centrales para hacer separable la muestra. Una vez encontrada una dirección correcta, podemos multiplicar sus coeficientes por números cada vez mayores y reducir la pérdida sin alcanzar cero con valores finitos. Por eso la logística sin penalización no tiene aquí un minimizador finito. Una penalización L2 positiva frena el crecimiento de los pesos. En este ejemplo no penalizamos el intercepto y aparecen ambas clases. Volveremos a explicar esa penalización con detalle.

**Presentador:** Distingue seguir bajando la pérdida de alcanzar un mínimo finito. Conserva ambas clases y el intercepto sin penalizar del ejemplo.

#### E77 · Volver a los lejanos

**Inicio estimado:** 19:44 del video 2. **Animación (MP4 sin voz):** 8.1 s. **Pausa del HTML:** 77.

Regresamos al experimento de los puntos lejanos. Aquí entrenamos logística con regularización, porque la muestra original es separable. Su frontera cambia poco y mantiene cero errores de entrenamiento. Los puntos lejanos correctos reciben una probabilidad cercana a uno y contribuyen poco a la pérdida y, en este ejemplo, al gradiente. La recta gris recuerda el cambio de mínimos cuadrados. Ahora puedes relacionar el resultado con la diferencia entre pedir un puntaje cercano a uno y pedir una alta probabilidad de la etiqueta observada.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E78 · El alcance de la comparación

**Inicio estimado:** 20:28 del video 2. **Animación (MP4 sin voz):** 1.4 s. **Pausa del HTML:** 78.

Los dos ajustes logísticos usan pérdida promedio más lambda medios por la norma de los pesos al cuadrado, con lambda 0.01; el intercepto queda fuera de la penalización. Decirlo permite reproducir la comparación. Un punto mal clasificado y con atributos grandes sí puede influir mucho: este experimento no demuestra resistencia general a atípicos. Para elegir lambda o comparar modelos usamos validación; reservamos otros datos para la evaluación final. Los aciertos vistos aquí siguen siendo de entrenamiento.

**Presentador:** Da la fórmula exacta y aclara que lambda se interpreta con promedio. Esta comparación no es una evaluación final.

#### E79 · Posteriores, densidades y log-odds

**Inicio estimado:** 21:08 del video 2. **Animación (MP4 sin voz):** 9.2 s. **Pausa del HTML:** 79.

Otra pregunta: ¿por qué una sigmoide puede representar una probabilidad? Bayes combina la densidad de x en cada clase con la probabilidad previa de esa clase, antes de observar x. La razón entre las probabilidades posteriores de las clases es p entre uno menos p: los odds. Su logaritmo se llama log-odds. Si llamamos a a ese logaritmo y despejamos p, obtenemos sigma de a. Logística hace una elección concreta: modelar esos log-odds como una función afín de los atributos.

**Presentador:** Define previa, posterior, odds y log-odds con su significado antes de usar el modelo lineal.

#### E80 · Gaussianas con la misma covarianza

**Inicio estimado:** 21:50 del video 2. **Animación (MP4 sin voz):** 4.4 s. **Pausa del HTML:** 80.

Una manera de obtener log-odds lineales es suponer clases gaussianas con la misma covarianza: al restar sus logaritmos se cancelan los términos cuadráticos. Por eso aparece una dirección relacionada con Fisher. Con medias menos uno y uno, varianza uno y previas iguales, los log-odds son dos por x. En x igual a 0.5 valen uno y la probabilidad es sigma de uno, aproximadamente 0.73. Pausa: ¿logística necesita asumir gaussianas? No; podemos modelar directamente los log-odds lineales. Las gaussianas son una justificación posible.

**Presentador:** Deja tres segundos antes de responder: logística puede modelar directamente log-odds sin suponer gaussianas.

#### E81 · El perceptrón como pérdida

**Inicio estimado:** 22:32 del video 2. **Animación (MP4 sin voz):** 7.2 s. **Pausa del HTML:** 81.

Volvamos al perceptrón para conectarlo con las pérdidas. Una bisagra sin margen requerido se escribe máximo entre cero y menos m, donde m es la etiqueta por el puntaje. Es cero con margen positivo y crece al equivocarse. También vale cero en el empate: incluso w igual a cero anula todas estas pérdidas. Por eso minimizar esta función sin explicar la regla no basta para describir el algoritmo. El perceptrón clásico elige corregir también los empates; veremos cómo expresarlo con un subgradiente.

**Presentador:** Señala la degeneración en w=0. No presentes minimizar esta pérdida por sí solo como una descripción completa del perceptrón.

#### E82 · Los seis estudiantes

**Inicio estimado:** 23:16 del video 2. **Animación (MP4 sin voz):** 4.9 s. **Pausa del HTML:** 82.

Con la recta de mínimos cuadrados sobre los seis estudiantes, los de tres y cuatro horas tienen margen menos 0.2. Cada uno aporta pérdida de perceptrón 0.2; los otros cuatro aportan cero. El promedio es 0.4 entre seis, aproximadamente 0.067. Ese número mide esta pérdida, no la tasa de errores: seguimos teniendo dos errores entre seis. Cada pérdida utiliza su propia escala y no debemos comparar sus valores como si fueran la misma medida.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E83 · Subgradiente

**Inicio estimado:** 23:54 del video 2. **Animación (MP4 sin voz):** 6.2 s. **Pausa del HTML:** 83.

La esquina de la bisagra no tiene una sola derivada. Usamos un subgradiente: una pendiente cuya recta de apoyo queda debajo de toda la función. Eso es lo que expresa la desigualdad de la pantalla para cualquier punto z. En margen cero, las pendientes entre menos uno y cero sirven. Elegiremos menos uno para corregir el empate; elegir cero lo dejaría quieto. La elección permite recuperar exactamente la regla del perceptrón del inicio.

**Presentador:** Relaciona la desigualdad con las rectas de apoyo. Selecciona pendiente −1 en m=0 para recuperar la regla clásica.

#### E84 · La regla del perceptrón

**Inicio estimado:** 24:33 del video 2. **Animación (MP4 sin voz):** 5.4 s. **Pausa del HTML:** 84.

Con esa convención, un subgradiente respecto a w es menos y por x cuando el margen es menor o igual a cero, y cero cuando es positivo. La indicadora de la fórmula vale uno si se cumple esa condición y cero en otro caso. Al restar eta por el subgradiente recuperamos w más eta y x para errores o empates. Para aciertos estrictos no cambia nada. Aquí x incluye el uno del intercepto; también se actualiza su coeficiente.

**Presentador:** La indicadora usa margen menor o igual que cero. Corrige empates, igual que E10; se escribe un subgradiente, no una derivada única en el pico.

#### E85 · Qué le pasa a la respuesta

**Inicio estimado:** 25:14 del video 2. **Animación (MP4 sin voz):** 5.4 s. **Pausa del HTML:** 85.

Veamos qué cambia en el puntaje del propio dato corregido. El nuevo producto agrega eta por y por la norma de x al cuadrado. Para el estudiante de tres horas, x ampliado es uno, tres: su norma al cuadrado es diez. Con eta 0.2, el puntaje pasa de menos 0.2 a 1.8. Para el de cuatro, la norma al cuadrado es 17 y pasa de 0.2 a menos 3.2. Son correcciones separadas desde el mismo ajuste inicial. Pausa y verifica una de ellas.

**Presentador:** Son dos correcciones independientes desde la recta de MCO; no presentarlas como una trayectoria secuencial. Deja tres segundos para pausar.

#### E86 · ¿Cuál solución preferir?

**Inicio estimado:** 25:58 del video 2. **Animación (MP4 sin voz):** 7.8 s. **Pausa del HTML:** 86.

El perceptrón busca un separador, pero no prefiere por sí mismo el de mayor margen geométrico. La SVM de margen duro añade ese criterio: maximiza la distancia desde la frontera al ejemplo más cercano. Esa franja libre permite pequeños movimientos sin cambiar las etiquetas de entrenamiento. Los puntos que la tocan son vectores de soporte. En este dibujo la distancia de la frontera al borde más cercano es 1.26. Hablaremos de ese margen de un lado, y del ancho total cuando sumemos ambos lados.

**Presentador:** Define margen de un lado antes de dar 1.26. Distingue esta muestra del ejemplo sin sesgo que comienza en E88.

#### E87 · Medir el margen

**Inicio estimado:** 26:42 del video 2. **Animación (MP4 sin voz):** 5.4 s. **Pausa del HTML:** 87.

Para calcular el margen dividimos el valor absoluto del puntaje entre la norma de w. Como escalar w y b no cambia las decisiones, elegimos una escala donde el margen funcional de los puntos más cercanos sea uno: y por el puntaje vale uno en ellos y al menos uno en los demás. Entonces la distancia mínima a la frontera es uno entre la norma de w. La franja completa, de un borde al otro, mide dos entre esa norma.

**Presentador:** Señala frontera y dos bordes: 1/||w|| por lado y 2/||w|| para toda la franja.

#### E88 · Un problema convexo

**Inicio estimado:** 27:24 del video 2. **Animación (MP4 sin voz):** 10.8 s. **Pausa del HTML:** 88.

Maximizar uno entre la norma equivale a minimizar la mitad de la norma al cuadrado, manteniendo todas las restricciones de margen. Para dibujarlo usamos otro ejemplo con dos pesos y fijamos b en cero: sólo aquí la frontera pasa por el origen. Cada observación exige que su etiqueta por el puntaje sea al menos uno y produce un semiplano en el espacio de pesos. La zona verde es su intersección. Buscamos su punto más cercano al origen: el círculo de menor radio que la toca.

**Presentador:** Anuncia el cambio de datos y b=0. Diferencia el plano de pesos de la región de clasificación.

#### E89 · El óptimo en el plano de los datos

**Inicio estimado:** 28:08 del video 2. **Animación (MP4 sin voz):** 3.4 s. **Pausa del HTML:** 89.

Llevamos esos pesos de regreso al plano de los datos. Con w estrella igual a 0.4, 0.4, la frontera separa las clases y las líneas punteadas marcan los niveles más uno y menos uno. Dos observaciones tocan esos bordes: son vectores de soporte. El margen de un lado es 1.77. Cambió respecto al ejemplo anterior porque son otros datos. La optimización tiene un objetivo cuadrático y restricciones lineales: es un problema convexo.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E90 · Margen blando

**Inicio estimado:** 28:46 del video 2. **Animación (MP4 sin voz):** 4.2 s. **Pausa del HTML:** 90.

El margen duro exige que todos los puntos cumplan las restricciones. El margen blando permite violaciones y las penaliza; funciona aunque no exista separación perfecta, y también puede usarse si existe. En esta nueva muestra movimos un punto azul hacia la nube naranja. Con lambda 0.01 la solución casi de margen duro tiene una franja de ancho total 1.25 y ningún punto viola el margen. Pregúntate qué puede pasar si damos más importancia a reducir la norma de los pesos.

**Presentador:** El valor 1.25 es ancho total 2/||w||, como dice la pantalla; no llamarlo margen de un solo lado.

#### E91 · Penalizar las violaciones

**Inicio estimado:** 29:28 del video 2. **Animación (MP4 sin voz):** 5.2 s. **Pausa del HTML:** 91.

Con lambda igual a cuatro la franja se ensancha hasta casi tres. Dos puntos entran en ella, aunque siguen del lado correcto: violar el margen no siempre significa clasificar mal. El objetivo suma una penalización de la norma y las pérdidas bisagra. En esta fórmula usamos suma de pérdidas. Si la escribimos como promedio debemos dividir también lambda entre n para conservar el mismo problema. Por eso el valor de lambda sólo se interpreta junto con la fórmula del objetivo.

**Presentador:** El ancho casi 3 es total. Conserva la suma usada para calcular lambda=4; al pasar a promedio también cambia la penalización.

#### E92 · La bisagra de la SVM

**Inicio estimado:** 30:10 del video 2. **Animación (MP4 sin voz):** 4.4 s. **Pausa del HTML:** 92.

La bisagra de la SVM es máximo entre cero y uno menos m. A diferencia de la del perceptrón, pide margen funcional de al menos uno. En m igual a cero vale uno; en m igual a uno vale cero. Pausa: si m vale 0.4, ¿acertamos y aun así pagamos pérdida? Sí: el signo es correcto, pero faltó margen; pagamos 0.6. Ésta es la distinción entre acertar y satisfacer la exigencia de la SVM.

**Presentador:** Deja tres segundos antes de resolver m=0.4. Un acierto puede violar el margen.

#### E93 · SGD para la SVM

**Inicio estimado:** 30:49 del video 2. **Animación (MP4 sin voz):** 12.2 s. **Pausa del HTML:** 93.

Para una actualización estocástica repartimos la penalización del objetivo anterior entre los n datos. El subgradiente tiene una parte lambda entre n por w, que encoge los pesos, y una corrección menos y por x si el margen es menor que uno. Por eso, si cumple el margen sólo encogemos; si lo viola, además sumamos eta y x. Con los valores de la pantalla obtenemos 0.95, 0.95 para el primer caso y 0.45, menos 0.05 para el segundo. Éste es el paso básico de SGD para SVM; Pegasos lo acompaña de una programación específica de la tasa y, según la variante, una proyección.

**Presentador:** Llama al procedimiento paso básico de SGD para SVM. No identificar un paso de tasa fija con todo el algoritmo Pegasos.

#### E94 · La receta general

**Inicio estimado:** 31:42 del video 2. **Animación (MP4 sin voz):** 12.2 s. **Pausa del HTML:** 94.

Ya podemos reunir las ideas: elegimos una representación, una pérdida y una regularización. La pérdida expresa qué pedimos a cada dato; la regularización añade una preferencia por ciertos parámetros. La fórmula general usa promedio de pérdidas. Cuando otra fórmula use suma, hay que ajustar también el coeficiente de regularización. La tabla compara las pérdidas contra el margen m: cuadrados quiere acercarlo a uno; logística premia hacerlo crecer; perceptrón deja de penalizar al superar cero; SVM, al llegar a uno.

**Presentador:** Recupera representación, pérdida y regularización. La receta usa promedio; E91 y E96 escriben suma y reparten la penalización entre n.

#### E95 · Elegir pérdida y regularizador

**Inicio estimado:** 32:24 del video 2. **Animación (MP4 sin voz):** 1.4 s. **Pausa del HTML:** 95.

Los cuatro métodos comparten esta receta, aunque necesitan reglas y algoritmos adecuados para optimizarla. En el gráfico la logística usa logaritmo en base dos para pasar por cero, uno; la tabla usa logaritmo natural. Cambia su escala, no su forma; al combinarla con regularización también importa esa escala. Comprueba la fórmula de cuadrados con y igual a menos uno o más uno: el cuadrado de y menos el puntaje equivale al cuadrado de uno menos el margen. Pausa y verifica uno de los dos casos.

**Presentador:** Deja tres segundos para verificar la identidad con y=−1. Señala la diferencia de base logarítmica y su escala.

#### E96 · Regularización L2

**Inicio estimado:** 33:08 del video 2. **Animación (MP4 sin voz):** 11.7 s. **Pausa del HTML:** 96.

L2 penaliza la mitad de la norma al cuadrado multiplicada por lambda. En esta pantalla usamos suma de pérdidas; al dividir todo entre n, la fuerza de regularización por dato es lambda entre n. Su gradiente aporta esa fuerza por w. El paso estocástico multiplica w por uno menos eta lambda entre n y después resta el gradiente del dato por eta. Ese primer efecto se llama decaimiento de pesos. Con eta 0.1 y lambda entre n 0.5, el factor es 0.95. El intercepto puede dejarse fuera de esta penalización.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E97 · El efecto geométrico

**Inicio estimado:** 33:56 del video 2. **Animación (MP4 sin voz):** 3.4 s. **Pausa del HTML:** 97.

El plano vuelve a representar pesos, no observaciones. Sin regularización llegamos al centro de la pérdida de datos. Con L2 elegimos otro punto, de menor norma, porque ahora también cuesta alejarnos del origen. No se trata simplemente de detener antes el mismo entrenamiento: cambió el objetivo y su solución. La regularización permite intercambiar ajuste a la muestra por una preferencia sobre los coeficientes. Su intensidad se elige con validación.

**Presentador:** Explica que L2 cambia el óptimo. No confundir regularización con parar antes una trayectoria sin regularización.

#### E98 · Regularización L1

**Inicio estimado:** 34:32 del video 2. **Animación (MP4 sin voz):** 12.8 s. **Pausa del HTML:** 98.

L1 penaliza la suma de los valores absolutos de los pesos. Para un peso distinto de cero, un subgradiente es su signo: la penalización empuja cada coordenada hacia cero con magnitud constante. En cero hay un intervalo de subgradientes posibles. Esto puede producir soluciones con pesos exactamente cero: esparsidad. El paso de subgradiente mostrado no garantiza caer exactamente en cero; para calcular soluciones dispersas suelen usarse métodos como el umbral suave que veremos en el ejemplo. El diamante representa niveles de penalización L1.

**Presentador:** Usa subgradiente, no gradiente, para L1 en cero. La regla de signos no garantiza ceros exactos; E99 muestra la solución por umbral suave.

#### E99 · L1 contra L2

**Inicio estimado:** 35:16 del video 2. **Animación (MP4 sin voz):** 4.4 s. **Pausa del HTML:** 99.

En este ejemplo, la pérdida de datos es la mitad de la distancia al cuadrado a 2, 0.4. Con lambda 0.6, L1 aplica umbral suave: reduce cada magnitud en 0.6 y la deja en cero si era menor. Resulta 1.4, cero. L2 divide cada coordenada entre 1.6 y da 1.25, 0.25. Pausa: ¿qué característica deja de contribuir con L1? La segunda, porque su peso es cero. Cierra aquí la segunda parte: ya puedes distinguir pérdida, algoritmo de ajuste y regularización.

**Presentador:** Lee y aplica el umbral suave a 2 y 0.4 antes de comparar L2. Ofrece corte de estudio al terminar E99.

#### E100 · Resumen del video 2

**Inicio estimado:** 35:58 del video 2. **Animación (MP4 sin voz):** 4.6 s. **Pausa del HTML:** 100.

Resumen del segundo video. La logística aplica la sigmoide a un puntaje afín; su pérdida es el logaritmo de uno más e a la menos y por z, y no tiene fórmula cerrada, así que se optimiza con descenso de gradiente. Con paso uno sobre la curvatura, la parábola llega en un solo paso desde cualquier inicio; la sigmoide necesitó doce, quince o treinta y seis según el inicio. SGD estima el gradiente con un dato o un mini-lote: es barato y ruidoso. El perceptrón y la SVM cambian la pérdida por la bisagra, y la SVM suma la norma de w para maximizar el margen. La regularización L2 encoge los pesos y la L1 anula algunos. Falta lo más general: más de dos clases y fronteras curvas, que son el tercer video.

**Presentador:** Repasa los cinco renglones sin releer fórmulas completas. Recuerda la comparación parábola contra sigmoide y abre el tercer video.

### Video 3/3

#### E101 · Clasificadores lineales (3/3)

**Inicio estimado:** 0:00 del video 3. **Animación (MP4 sin voz):** 1.7 s. **Pausa del HTML:** 101.

Video tres de tres: clasificación multiclase, softmax y kernels. Aquí usamos todo lo anterior, pérdida, gradiente y regularización, ahora con K clases y con coordenadas nuevas.

**Presentador:** Portada del video 3. Si grabas por separado, empieza aquí con un saludo breve y repite el título completo.

#### E102 · Objetivos del video 3

**Inicio estimado:** 0:15 del video 3. **Animación (MP4 sin voz):** 5.2 s. **Pausa del HTML:** 102.

Al terminar este video podrás extender el clasificador a K clases con softmax y entropía cruzada; derivar el gradiente de softmax y compararlo con perceptrón y SVM multiclase; evitar desbordamientos numéricos y controlar la temperatura; y explicar por qué un kernel curva la frontera en x pero es lineal en phi de x. La pregunta guía es: ¿cómo pasamos de dos clases a K, y qué hacemos cuando una recta no alcanza? Necesitas la pérdida logística y el descenso de gradiente del video anterior.

**Presentador:** Lee los objetivos como verbos de acción. Remite al video 2 para la pérdida logística y el gradiente.

#### E103 · Dos variables, niveles paralelos

**Inicio estimado:** 0:59 del video 3. **Animación (MP4 sin voz):** 6.4 s. **Pausa del HTML:** 103.

Comenzamos la tercera parte. Ya sabemos aprender un puntaje y convertirlo en probabilidad; ahora ampliaremos el número de atributos y de clases. Con dos atributos, cada franja reúne posiciones con la misma probabilidad estimada, de 0.1 a 0.9. La amarilla marca 0.5. Dos observaciones cruzadas impiden separar perfectamente esta muestra. Antes de ver la ecuación, pausa: ¿por qué las líneas de probabilidad son paralelas? Piensa en qué comparten los puntajes de todas esas posiciones.

**Presentador:** Abre la tercera parte recuperando puntaje, sigmoide y representación. Deja tres segundos para pausar antes de explicar las paralelas en E104.

#### E104 · Deshacer la sigmoide

**Inicio estimado:** 1:38 del video 3. **Animación (MP4 sin voz):** 3.0 s. **Pausa del HTML:** 104.

Despejar la sigmoide permite fijar un nivel de probabilidad: w transpuesta por x más b debe ser igual al logaritmo de p entre uno menos p. Para un p fijo, el lado derecho es una constante. Todas esas ecuaciones comparten el mismo w: por eso las líneas son paralelas y perpendiculares a él. Con el modelo fijo, el puntaje es la norma de w por la distancia con signo. Así, la probabilidad depende del lado y de la distancia a la frontera.

**Presentador:** Di distancia con signo, con pesos y unidades fijos.

#### E105 · Toda la nube se resume en z

**Inicio estimado:** 2:21 del video 3. **Animación (MP4 sin voz):** 9.6 s. **Pausa del HTML:** 105.

Proyectamos los puntos sobre la dirección de w. Cada uno se mueve a lo largo de su línea de nivel y conserva el puntaje: cambiar en una dirección perpendicular a w no altera el producto punto. Después ponemos ese puntaje z en el eje horizontal de la gráfica derecha. La altura del marcador es su etiqueta observada; la curva es la probabilidad que estima el modelo. El modelo resume todos los atributos en un solo puntaje antes de aplicar la sigmoide.

**Presentador:** Señala etiqueta y curva como objetos distintos. La proyección conserva el puntaje, no convierte etiquetas en probabilidades.

#### E106 · Tres variables y más

**Inicio estimado:** 3:04 del video 3. **Animación (MP4 sin voz):** 9.9 s. **Pausa del HTML:** 106.

Con tres atributos, la frontera de puntaje cero es un plano. El cubo gira para que reconozcas su forma. Con cincuenta atributos hacemos el mismo cálculo: sumamos cincuenta productos y el intercepto, y aplicamos la sigmoide. Si w es distinto de cero, el hiperplano tiene dimensión cuarenta y nueve. No podemos dibujarlo completo, pero su regla de decisión no cambia. Aumentar atributos cambia el tamaño de w, no la idea del producto punto.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E107 · Más de dos clases

**Inicio estimado:** 3:42 del video 3. **Animación (MP4 sin voz):** 5.6 s. **Pausa del HTML:** 107.

Para tres clases, asignamos un puntaje afín a cada una: un vector de pesos y un intercepto por clase. Elegimos la clase con el puntaje mayor. Softmax transforma esos puntajes en probabilidades y conserva el orden, así que la mayor probabilidad elige la misma clase. La tercera clase usa triángulos rosas. Cada región reúne las posiciones donde una clase gana frente a todas las demás; ya no buscamos una sola recta con únicamente dos lados.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E108 · Los empates que sí son frontera

**Inicio estimado:** 4:22 del video 3. **Animación (MP4 sin voz):** 2.4 s. **Pausa del HTML:** 108.

Dos clases empatan cuando la diferencia de sus puntajes vale cero: eso define un hiperplano. Pero sólo es frontera de decisión donde ambas superan a las demás. Por eso aparecen tres rayos, no tres rectas completas. Pausa: si dos clases empatan, pero una tercera tiene mayor puntaje, ¿cruzar ese empate cambia la predicción? No: sigue ganando la tercera. Cada región ganadora es una intersección de semiplanos; sus bordes son porciones de hiperplanos.

**Presentador:** Deja tres segundos antes de resolver el caso de empate bajo una tercera clase ganadora.

#### E109 · Softmax: de puntajes a exponenciales

**Inicio estimado:** 5:00 del video 3. **Animación (MP4 sin voz):** 5.2 s. **Pausa del HTML:** 109.

Construyamos softmax con tres puntajes: menos 2.85, 0.86 y 0.28. Primero aplicamos exponencial a cada uno: obtenemos aproximadamente 0.06, 2.36 y 1.32. Son valores positivos y conservan el orden de los puntajes. Cada puntaje puede escribirse como w de su clase transpuesta por x; incluimos su intercepto en la coordenada constante. Todavía falta normalizar: esos tres exponenciales no suman uno.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E110 · Normalizar

**Inicio estimado:** 5:32 del video 3. **Animación (MP4 sin voz):** 2.4 s. **Pausa del HTML:** 110.

Dividimos cada exponencial entre la suma de los tres. Obtenemos aproximadamente 0.015, 0.631 y 0.353; con los valores sin redondear suman exactamente uno. La segunda clase tiene la mayor probabilidad porque también tenía el mayor puntaje. Si un puntaje supera mucho a todos los demás, su fracción se acerca a uno. Interpretamos estas salidas como probabilidades del modelo; su calibración con datos reales requiere evaluación.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E111 · Softmax y sigmoide

**Inicio estimado:** 6:06 del video 3. **Animación (MP4 sin voz):** 12.7 s. **Pausa del HTML:** 111.

Con dos clases podemos restar el mismo puntaje a ambos y escribirlos como cero y f, donde f es la diferencia entre el segundo y el primero. Softmax devuelve uno entre uno más e a la f para la primera clase, y e a la f entre uno más e a la f para la segunda. Son uno menos sigma de f y sigma de f. Así recuperamos la logística binaria: para decidir entre dos clases importa la diferencia de sus puntajes.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E112 · Entropía cruzada

**Inicio estimado:** 6:49 del video 3. **Animación (MP4 sin voz):** 8.2 s. **Pausa del HTML:** 112.

Si la etiqueta correcta es la tercera, la pérdida es menos logaritmo de su probabilidad. Con 0.353 obtenemos aproximadamente 1.04. Es la entropía cruzada con la etiqueta representada por cero, cero, uno: un vector que pone toda la masa en la clase observada. Al multiplicar por ese vector, sólo queda el logaritmo de la clase correcta. Pausa: ¿qué ocurre si su probabilidad sube? La pérdida baja, porque estamos asignando más probabilidad a lo que ocurrió.

**Presentador:** Usa vector objetivo o etiqueta one-hot por observación; no sugerir que es toda la distribución condicional de la población. Deja tres segundos para pausar.

#### E113 · El gradiente de softmax

**Inicio estimado:** 7:28 del video 3. **Animación (MP4 sin voz):** 7.2 s. **Pausa del HTML:** 113.

Guardamos los pesos en una matriz W, una fila por clase. La pérdida es menos el puntaje correcto más el logaritmo de la suma de exponenciales. Al derivar respecto a la fila correcta, el primer término aporta menos x y el segundo aporta su probabilidad por x. Queda probabilidad menos uno, por x. Para otra fila sólo aparece probabilidad por x. Es la versión multiclase de corregir según la diferencia entre lo predicho y lo observado.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E114 · La actualización

**Inicio estimado:** 8:08 del video 3. **Animación (MP4 sin voz):** 9.8 s. **Pausa del HTML:** 114.

Para dibujar las actualizaciones cambiamos de ejemplo: ahora x es uno, uno y los tres vectores de pesos son los de las flechas. La tercera clase sigue siendo la correcta, pero su probabilidad inicial es aproximadamente 0.04, distinta del 0.353 anterior. Restar el gradiente suma a su fila eta por uno menos esa probabilidad por x; a las otras les resta eta por su probabilidad por x. Observa cómo aumenta el puntaje correcto y disminuyen los demás para este dato.

**Presentador:** Anuncia explícitamente el ejemplo nuevo: x=(1,1), pesos de flechas y probabilidad de tercera clase ≈0.04. No es el ejemplo numérico de E104.

#### E115 · Perceptrón multiclase

**Inicio estimado:** 8:50 del video 3. **Animación (MP4 sin voz):** 11.2 s. **Pausa del HTML:** 115.

También podemos entrenar puntajes multiclase con una pérdida de perceptrón. Aquí usamos la variante que suma, para cada clase incorrecta, máximo entre cero y su puntaje menos el correcto. Sólo penaliza clases que superan a la correcta. Por cada una, la actualización suma eta x a la fila correcta y resta eta x a la fila incorrecta. En los empates hay varias elecciones de subgradiente; la fórmula mostrada elige cero. Una implementación debe fijar también el desempate de la predicción.

**Presentador:** Se trata de la variante que suma violaciones. La indicadora estricta elige subgradiente cero en el empate; esa convención no es la de E84.

#### E116 · ¿Es lo mismo que uno contra todos?

**Inicio estimado:** 9:32 del video 3. **Animación (MP4 sin voz):** 7.2 s. **Pausa del HTML:** 116.

Comparemos con entrenar clasificadores binarios independientes, uno contra todos. Para una imagen de gato, los puntajes son gato 65.1, perro 101.4 y barco 24.9. Con perceptrones binarios independientes, gato ya tiene el signo correcto; perro y barco deberían ser negativos y se corrigen. En la variante multiclase, perro supera a gato: subimos gato y bajamos perro. Barco no supera a gato y queda quieto. La diferencia es qué exigimos: signos binarios independientes u orden relativo entre clases.

**Presentador:** La comparación uno contra todos usa perceptrones binarios independientes; con otras pérdidas cambiarían las correcciones.

#### E117 · SVM multiclase

**Inicio estimado:** 10:13 del video 3. **Animación (MP4 sin voz):** 7.2 s. **Pausa del HTML:** 117.

La SVM multiclase añade una separación requerida de uno entre el puntaje correcto y cada incorrecto. Usamos la variante que suma todas las violaciones. Si llamamos m a puntaje correcto menos puntaje incorrecto, cada contribución es máximo entre cero y uno menos m. Con m igual a cero cuesta uno; con m igual a uno cuesta cero. El margen de esta fórmula es una diferencia de puntajes, no una distancia euclidiana automática en el plano de datos.

**Presentador:** El margen multiclase es diferencia de puntajes. Se usa suma de bisagras, una de varias formulaciones de SVM multiclase.

#### E118 · Actualización de la SVM multiclase

**Inicio estimado:** 10:54 del video 3. **Animación (MP4 sin voz):** 6.4 s. **Pausa del HTML:** 118.

Volvemos a los puntajes menos 2.85, 0.86 y 0.28, con la tercera clase correcta. Frente a la primera, su ventaja supera uno y no hay pérdida. Frente a la segunda, su margen es menos 0.58: la pérdida es 1.58. La actualización corrige las clases que violan el margen y añade el encogimiento de los pesos por regularización. Como antes, el factor lambda entre n corresponde a repartir entre los datos la penalización del objetivo escrito con suma.

**Presentador:** Anuncia el regreso a los puntajes de E101. Distingue el ejemplo de vectores de E106.

#### E119 · Bisagra contra entropía cruzada

**Inicio estimado:** 11:34 del video 3. **Animación (MP4 sin voz):** 11.2 s. **Pausa del HTML:** 119.

Sobre esos mismos puntajes, la bisagra multiclase vale 1.58 y la entropía cruzada 1.04. Sus magnitudes usan escalas diferentes: que una sea menor no significa que el modelo sea mejor. Ambas penalizan que la clase correcta no destaque, pero hacen exigencias distintas. Vamos a aumentar sólo su puntaje y observar en qué momento deja de contribuir cada pérdida.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E120 · Cuando el puntaje correcto sube

**Inicio estimado:** 12:05 del video 3. **Animación (MP4 sin voz):** 8.9 s. **Pausa del HTML:** 120.

La segunda clase tiene puntaje 0.86. Cuando el correcto llega a 1.86, ya la supera por uno y también satisface el margen frente a la primera: la bisagra llega a cero. La entropía cruzada sigue disminuyendo y sólo se aproxima a cero cuando la probabilidad correcta se aproxima a uno. Pausa: ¿qué pérdida deja de corregir este dato al cumplir una ventaja finita? La bisagra. Eso no detiene todo el entrenamiento: quedan otros datos y puede seguir actuando la regularización.

**Presentador:** Deja tres segundos antes de responder. Dejar de contribuir a la pérdida de datos no impide la acción de la regularización.

#### E121 · Evitar el desbordamiento

**Inicio estimado:** 12:47 del video 3. **Animación (MP4 sin voz):** 6.2 s. **Pausa del HTML:** 121.

Para calcular softmax hay que cuidar la aritmética. Los exponenciales de puntajes grandes pueden desbordar el rango de la computadora. Sumar la misma constante K a todos los puntajes multiplica cada exponencial por e a la K; ese factor aparece arriba y abajo y se cancela. Elegimos K igual a menos el máximo. Así el mayor puntaje es cero, su exponencial es uno y los demás exponenciales son menores o iguales a uno.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E122 · Un ejemplo

**Inicio estimado:** 13:26 del video 3. **Animación (MP4 sin voz):** 2.4 s. **Pausa del HTML:** 122.

Con puntajes 1000, 1001 y 1002, calcular directamente los exponenciales desborda la aritmética usual de doble precisión. Restamos 1002 a todos y quedan menos dos, menos uno y cero. Las probabilidades son aproximadamente 0.090, 0.245 y 0.665. Es exactamente la misma transformación matemática calculada de manera estable. Para entrenar también conviene calcular el logaritmo de softmax de forma estable, conservando el efecto de restar el máximo.

**Presentador:** Los valores grandes se refieren a la aritmética usual de doble precisión; restar el máximo conserva el resultado matemático.

#### E123 · Temperatura

**Inicio estimado:** 14:00 del video 3. **Animación (MP4 sin voz):** 6.2 s. **Pausa del HTML:** 123.

La temperatura T es una constante positiva por la que dividimos todos los puntajes antes de aplicar softmax. Si T es pequeña, las diferencias relativas se amplifican y domina el mayor puntaje. Al acercarse T a cero, una clase ganadora única concentra la probabilidad en uno; si hay empate en el máximo, la masa se reparte entre las empatadas. La animación sube T de 0.3 a uno y muestra cómo la distribución se vuelve menos concentrada.

**Presentador:** T debe ser positiva. El límite de un solo uno supone un máximo único.

#### E124 · Temperatura alta

**Inicio estimado:** 14:40 del video 3. **Animación (MP4 sin voz):** 7.7 s. **Pausa del HTML:** 124.

Con T grande, las diferencias se reducen y las probabilidades se acercan a una distribución uniforme. En este nuevo ejemplo de temperatura, con T 0.5 la primera clase tiene 0.864; con T cinco obtenemos aproximadamente 0.40, 0.33 y 0.27. Pausa: ¿cambia la clase de mayor probabilidad al variar una T positiva? No, porque conserva el orden de los puntajes. Sí cambia su concentración. Ajustar temperatura puede servir para calibrar probabilidades usando datos de validación.

**Presentador:** La tabla usa otro conjunto de puntajes. Deja tres segundos antes de responder sobre argmax invariante.

#### E125 · Cuando un umbral no alcanza

**Inicio estimado:** 15:20 del video 3. **Animación (MP4 sin voz):** 7.8 s. **Pausa del HTML:** 125.

Hasta ahora cambiamos objetivos y número de clases. Ahora cambiaremos las características. Los cuadrados están en el centro de un eje y los círculos en ambos extremos. Un umbral sólo puede dejar una clase a la izquierda y otra a la derecha. Pausa e intenta ambas orientaciones. Ninguna separa las etiquetas; el mejor corte comete tres errores entre diez. No basta optimizar mejor ese único umbral: necesitamos una representación que permita otras fronteras.

**Presentador:** Deja tres segundos para invitar a pausar y probar ambas orientaciones del umbral antes de elevar los puntos.

#### E126 · Agregar una coordenada

**Inicio estimado:** 15:58 del video 3. **Animación (MP4 sin voz):** 8.6 s. **Pausa del HTML:** 126.

Agregamos una característica: cada x se transforma en el par x, x al cuadrado. Esos puntos viven sobre una parábola. Los del centro tienen poca altura y los de ambos extremos mucha. Ahora la recta horizontal de altura dos separa las clases. El puntaje dos menos x al cuadrado es un intercepto dos más cero por la primera característica y menos uno por la segunda. Es afín en las características nuevas, aunque no lo sea en x original.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E127 · Regresar al eje original

**Inicio estimado:** 16:39 del video 3. **Animación (MP4 sin voz):** 4.9 s. **Pausa del HTML:** 127.

La recta horizontal corta la parábola en menos raíz de dos y más raíz de dos, aproximadamente menos 1.41 y más 1.41. Al regresar al eje original, el puntaje es positivo dentro del intervalo y negativo fuera. Tenemos dos umbrales, algo que antes no permitía una función afín de x. La frontera sigue siendo lineal en el espacio ampliado. Para interpretar la palabra lineal debemos decir siempre respecto a qué características.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E128 · Elevar un anillo

**Inicio estimado:** 17:16 del video 3. **Animación (MP4 sin voz):** 6.0 s. **Pausa del HTML:** 128.

La misma idea funciona en dos atributos con un centro naranja y una corona azul. Añadimos una tercera coordenada: x uno al cuadrado más x dos al cuadrado, la distancia al origen al cuadrado. Los puntos centrales tienen poca altura y los exteriores mucha. El paraboloide muestra dónde quedan las nuevas posiciones. La altura del dibujo está comprimida para verlo completo; las decisiones usan los valores originales de esa nueva coordenada.

**Presentador:** La altura se comprime visualmente; no es una escala isotrópica en 3D.

#### E129 · Del plano al círculo

**Inicio estimado:** 17:54 del video 3. **Animación (MP4 sin voz):** 8.4 s. **Pausa del HTML:** 129.

Un plano horizontal a altura 1.8 separa las clases ampliadas. Al volver al plano original, su intersección con el paraboloide da x uno al cuadrado más x dos al cuadrado igual a 1.8: un círculo de radio raíz de 1.8, aproximadamente 1.34. Pausa: ¿se volvió curvo el plano separador? No. La frontera circular resulta de expresar en los atributos originales una separación plana entre las nuevas características.

**Presentador:** Deja tres segundos antes de responder sobre el plano. Señala el círculo al volver a los atributos originales.

#### E130 · Preparar el kernel cuadrático

**Inicio estimado:** 18:30 del video 3. **Animación (MP4 sin voz):** 3.2 s. **Pausa del HTML:** 130.

Construir muchas características puede ser costoso. Un kernel permite calcular ciertos productos punto del espacio ampliado directamente desde las entradas originales. Usaremos otro mapa, distinto del paraboloide anterior: phi de x contiene x uno al cuadrado, raíz de dos por x uno por x dos, y x dos al cuadrado. Tomemos x igual a uno, dos y z igual a tres, uno. Vamos a calcular el producto ampliado de dos maneras.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E131 · Construir las coordenadas

**Inicio estimado:** 19:07 del video 3. **Animación (MP4 sin voz):** 2.4 s. **Pausa del HTML:** 131.

Las características de x son uno, dos raíz de dos y cuatro. Las de z son nueve, tres raíz de dos y uno. El producto punto ampliado será uno por nueve, más dos raíz de dos por tres raíz de dos, más cuatro por uno. El factor raíz de dos aparece en ambos vectores: al multiplicarlos produce un dos en el término cruzado. Ése es el coeficiente que necesitamos para reconocer el cuadrado de un producto punto.

**Presentador:** Los valores intermedios se redondean sólo en pantalla. Explica el factor raíz de dos por la expansión algebraica.

#### E132 · Dos caminos al mismo número

**Inicio estimado:** 19:48 del video 3. **Animación (MP4 sin voz):** 2.4 s. **Pausa del HTML:** 132.

El producto ampliado da nueve más doce más cuatro: veinticinco. Pausa y calcula ahora el producto original. Uno por tres más dos por uno da cinco; su cuadrado también da veinticinco. La igualdad se cumple para cualquier par de vectores con este mapa, por expansión algebraica. Por eso definimos el kernel cuadrático como el producto punto original elevado al cuadrado: devuelve el producto ampliado sin construir explícitamente esas coordenadas.

**Presentador:** Deja tres segundos para calcular el producto original antes de decir cinco y veinticinco.

#### E133 · El atajo en una función de decisión

**Inicio estimado:** 20:24 del video 3. **Animación (MP4 sin voz):** 3.4 s. **Pausa del HTML:** 133.

Un kernel válido representa un producto interno en algún espacio de características. Cuando el algoritmo admite una decisión como suma de productos internos, podemos sustituirlos por el kernel. Cada término compara x con un centro y lleva un coeficiente alfa; después sumamos un posible intercepto. Con centros y parámetros del kernel fijos, aprendemos esos coeficientes. La curva resultante puede ser no lineal en x y representar una frontera lineal en las características implícitas.

**Presentador:** Deja terminar la animación y señala el objeto o término nuevo; conserva la pausa para explicar antes de avanzar.

#### E134 · Campanas del kernel RBF

**Inicio estimado:** 21:02 del video 3. **Animación (MP4 sin voz):** 8.4 s. **Pausa del HTML:** 134.

En el eje de diez puntos, cada observación será un centro de una campana RBF. Este kernel disminuye exponencialmente con la distancia al cuadrado: es mayor cerca del centro y menor lejos. Gamma controla su anchura; aquí vale 0.9 y queda fijo. Aprendemos las amplitudes alfa, que pueden ser negativas. Los colores indican la clase del centro, no el signo del coeficiente. Las campanas son contribuciones a un puntaje, no probabilidades.

**Presentador:** El color de cada campana identifica su centro; alfa puede tener otro signo.

#### E135 · Qué optimiza kernel ridge

**Inicio estimado:** 21:40 del video 3. **Animación (MP4 sin voz):** 1.4 s. **Pausa del HTML:** 135.

Para aprender las amplitudes usamos kernel ridge sin intercepto, con lambda 0.3. K contiene las similitudes kernel de cada par de observaciones: su fila i permite calcular el puntaje del dato i como K por alfa. El objetivo suma residuos cuadrados y penaliza alfa transpuesta K alfa, que mide la norma al cuadrado del modelo en el espacio de características. Resolver da alfa igual a la inversa de K más lambda I, por y. Lambda positiva hace invertible esa matriz para un kernel semidefinido positivo.

**Presentador:** Declara kernel ridge sin intercepto, suma de residuos y penalización de norma en características: alfa transpuesta K alfa. I es la matriz identidad.

#### E136 · Sumar y decidir

**Inicio estimado:** 22:24 del video 3. **Animación (MP4 sin voz):** 4.8 s. **Pausa del HTML:** 136.

La curva gruesa suma las campanas ponderadas. Puntaje positivo predice naranja; negativo, azul. Aquí clasifica bien los diez puntos de entrenamiento y recupera el grupo central. Pausa: ¿el kernel eligió la pérdida? No; nosotros elegimos cuadrados y regularización al usar kernel ridge. Otro criterio, como logística, puede usar kernels y requerir otro ajuste. Gamma y lambda se eligen con validación: separar esta muestra no demuestra que las predicciones nuevas serán correctas.

**Presentador:** Deja tres segundos antes de responder. Kernel es representación; ridge fija aquí la pérdida y la regularización.

#### E137 · Comparar criterios

**Inicio estimado:** 23:02 del video 3. **Animación (MP4 sin voz):** 6.4 s. **Pausa del HTML:** 137.

Reunamos tres preguntas. Primera: ¿qué representación usamos, atributos originales o características ampliadas? Segunda: ¿qué objetivo elegimos, con qué pérdida y regularización? Tercera: ¿cómo lo optimizamos? Cuadrados admite resolver un sistema; logística usa iteraciones; Fisher optimiza una proyección; SVM combina bisagra y penalización de norma. Kernel describe una representación, no una pérdida por sí mismo. Después evaluamos con datos nuevos y métricas adecuadas. La tabla es un mapa para volver al bloque que necesites repasar.

**Presentador:** Da tiempo a usar la tabla como mapa de repaso. Vincula criterios con bloques, sin prometer que una familia generaliza mejor.

#### E138 · Ejercicio para pausar

**Inicio estimado:** 23:41 del video 3. **Animación (MP4 sin voz):** 4.2 s. **Pausa del HTML:** 138.

Ahora aplica el recorrido completo a un modelo dado. Los pesos son dos, menos uno y el intercepto es menos tres. Para cada punto de la tabla calcula z igual a dos por x uno menos x dos menos tres. Después calcula sigma de z y decide más uno si la probabilidad es mayor o igual a 0.5. Ésa será nuestra convención de desempate. Pausa y resuelve P, Q y R antes de continuar. Revelaremos una fila a la vez.

**Presentador:** Di pausa el video y deja tres segundos. Fija aquí la convención p≥0.5 → +1 y conserva esa regla al resolver R.

#### E139 · Resolver P

**Inicio estimado:** 24:23 del video 3. **Animación (MP4 sin voz):** 2.8 s. **Pausa del HTML:** 139.

Para P, que es tres, uno, calculamos dos por tres menos uno menos tres. El puntaje es dos y sigma de dos vale aproximadamente 0.88. Como supera 0.5, predecimos más uno. Son tres pasos: combinar atributos y pesos, sumar el intercepto y transformar el puntaje en probabilidad. Para esta decisión bastaba el signo; la sigmoide agrega la probabilidad estimada por el modelo.

**Presentador:** Revela sólo P. Separa puntaje, probabilidad estimada y etiqueta predicha.

#### E140 · Resolver Q

**Inicio estimado:** 24:56 del video 3. **Animación (MP4 sin voz):** 3.8 s. **Pausa del HTML:** 140.

Para Q, que es uno, dos, tenemos dos por uno menos dos menos tres. El puntaje es menos tres y sigma de menos tres vale aproximadamente 0.047, que redondeamos a 0.05. Con el mismo umbral predecimos menos uno. El modelo asigna poca probabilidad a la clase positiva. Eso describe su estimación; para saber si está calibrada tendríamos que contrastar muchas predicciones con resultados observados.

**Presentador:** Revela sólo Q. Aclara que 0.05 es un redondeo y que calibración requiere datos adicionales.

#### E141 · Resolver R y el empate

**Inicio estimado:** 25:30 del video 3. **Animación (MP4 sin voz):** 2.8 s. **Pausa del HTML:** 141.

Para R, que es dos, uno, el puntaje es cuatro menos uno menos tres: cero. Su probabilidad es 0.5 y está en la frontera. Con la convención mayor o igual que elegimos, predecimos más uno. Pausa y duplica todos los pesos y el intercepto. P pasa a puntaje cuatro y probabilidad cercana a 0.982; Q, a menos seis y aproximadamente 0.0025. Conservan sus clases; R sigue en 0.5. La misma frontera puede expresar probabilidades diferentes.

**Presentador:** Resuelve R con la convención ya declarada. Deja tres segundos para duplicar coeficientes antes de dar los resultados de P y Q.

#### E142 · Cerrar la pregunta inicial

**Inicio estimado:** 26:10 del video 3. **Animación (MP4 sin voz):** 4.4 s. **Pausa del HTML:** 142.

Volvamos a las dos rectas iniciales: ambas pueden acertar y responder a criterios distintos. Para compararlas pregunta qué representación usan, qué objetivo optimizan y cómo se evalúan fuera de muestra. Comprueba que puedes explicar tres cosas: por qué cuadrados puede penalizar un acierto lejano, por qué logística conserva una frontera recta y por qué una SVM con kernel RBF puede tener una frontera curva en x. Pausa. Cuadrados persigue etiquetas numéricas; logística aplica sigmoide a un puntaje afín; el kernel cambia las características. Si alguna explicación aún no sale, vuelve a ese bloque y resuelve de nuevo su comprobación.

**Presentador:** Invita a pausar para formular las tres explicaciones y da después las respuestas. Remite al guion de estudio para retomar el bloque necesario.

## Supuestos y fuentes para preparar respuestas

La [revisión editorial](revision-youtube.md) recoge los supuestos de rango,
separación, Fisher/LDA, regularización y kernels, con referencias a los capítulos
del libro y fuentes técnicas. `validar_calculos.py` contrasta los ejemplos con
SVD y un optimizador independiente de Newton. No se deduce capacidad de
generalización de los aciertos de entrenamiento mostrados.
