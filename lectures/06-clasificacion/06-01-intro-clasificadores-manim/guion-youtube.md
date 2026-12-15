# Guion de grabación · Introducción a los clasificadores

Un video para YouTube y para clase · Diego Villalba · Facultad de Ciencias, UNAM.

**54 estados** con narración completa y notas generadas desde `narracion.json`.
El orden se verifica contra `slides/IntroClasificadores.json`. Las notas del HTML
contienen este mismo texto y las indicaciones del presentador. Portada, objetivos
y resumen viven en `sections/part00_frame.py`.

| Título de YouTube | Estados | Duración estimada | Palabras |
|---|---|---|---|
| **Introducción a los clasificadores: ¿Pagará el préstamo? k vecinos, regresión logística y matriz de confusión** | 01–54 | 28:01 | 3146 |

**Tiempos estimados**: cada estado dura lo mayor entre su animación y su narración
a 120 palabras por minuto (más dos segundos de transición). Son una guía para el
ensayo y para armar los capítulos; **reemplázalos por los reales tras grabar**.

## Preparar la grabación

- Abrir el HTML, usar `S` para notas y grabar únicamente la presentación.
- Avanzar al estado indicado, dejar que termine la construcción y explicar su
  fotograma estable. Durante los giros de cámara 3D, acompañar el objeto que cambia
  (el cono, el plano del puntaje, la lámina sigmoide y el cuenco de la log-loss).
- Las invitaciones a pausar dejan 3–20 segundos; no insertar minutos de silencio.
- Si se usa el MP4 en un editor, prolongar sus fotogramas estables hasta cubrir
  la narración. El archivo sólo contiene animaciones, sin pista de voz ni música.
- Mantener libres los gráficos y la columna derecha al colocar cámara o subtítulos.

**Pregunta guía:** Un modelo acierta el 97 %: ¿basta para confiar en él? ¿Cómo se equivoca?

### Capítulos (estimados; pegar en la descripción tras grabar)

```text
0:00 Portada y objetivos
1:20 ¿Basta un 97 % de aciertos?
2:15 Atributos, etiqueta y predicción
3:52 Primeras reglas y frontera de decisión
5:44 Matriz de confusión
7:24 Exactitud, precisión y sensibilidad
8:18 Mover el corte
10:00 k vecinos más cercanos
11:43 La distancia como un cono (3D)
13:56 Regiones de decisión y elección de k
15:07 Unidades y estandarización
16:09 Tu turno, entrenamiento y prueba
17:54 Regresión logística: la recta y el puntaje
19:26 La sigmoide
20:08 Puntaje y sigmoide en 3D
21:48 Entrenar: log-loss y descenso de gradiente
24:06 Comparar en clientes nuevos
25:05 Mover el umbral
25:43 Ejercicio
26:57 Resumen
```

### Descripción de YouTube (borrador)

```text
Introducción a los clasificadores: ¿Pagará el préstamo? k vecinos, regresión logística y matriz de confusión

Qué aprenderás en este video:
• Distinguir atributos, etiqueta, predicción y frontera de decisión
• Leer una matriz de confusión: exactitud, precisión y sensibilidad
• Clasificar a mano con k vecinos y explicar el efecto de k y de las unidades
• Interpretar una regresión logística: puntaje, sigmoide, umbral y pesos

Pregunta guía: Un modelo acierta el 97 %: ¿basta para confiar en él? ¿Cómo se equivoca?

Necesitas: tablas, coordenadas y el teorema de Pitágoras.

Capítulos:
0:00 Portada y objetivos
1:20 ¿Basta un 97 % de aciertos?
2:15 Atributos, etiqueta y predicción
3:52 Primeras reglas y frontera de decisión
5:44 Matriz de confusión
7:24 Exactitud, precisión y sensibilidad
8:18 Mover el corte
10:00 k vecinos más cercanos
11:43 La distancia como un cono (3D)
13:56 Regiones de decisión y elección de k
15:07 Unidades y estandarización
16:09 Tu turno, entrenamiento y prueba
17:54 Regresión logística: la recta y el puntaje
19:26 La sigmoide
20:08 Puntaje y sigmoide en 3D
21:48 Entrenar: log-loss y descenso de gradiente
24:06 Comparar en clientes nuevos
25:05 Mover el umbral
25:43 Ejercicio
26:57 Resumen

Lecturas: capítulo 6 del libro del curso (introducción a la clasificación, k vecinos y métricas); James, Witten, Hastie y Tibshirani, An Introduction to Statistical Learning, caps. 2 y 4.

Siguiente clase: árboles de decisión.

Almacenes y Minería de Datos · Facultad de Ciencias, UNAM.
```

## Narración por estado

#### E01 · Portada

**Inicio estimado:** 0:00. **Animación (MP4 sin voz):** 1.2 s. **Pausa del HTML:** 1.

Hola, soy Diego Villalba, de la Facultad de Ciencias de la UNAM. Esta es la clase introductoria de clasificadores para Almacenes y Minería de Datos. La pregunta es sencilla: ¿pagará el préstamo? Con diez clientes de una financiera vamos a construir dos clasificadores, k vecinos más cercanos y regresión logística, y aprenderemos a medir cómo se equivocan.

**Presentador:** Saluda y di el título. Deja dos segundos de portada antes de pasar a los objetivos.

#### E02 · Objetivos

**Inicio estimado:** 0:30. **Animación (MP4 sin voz):** 5.2 s. **Pausa del HTML:** 2.

Al terminar podrás hacer cuatro cosas. Distinguir los atributos, la etiqueta, la predicción y la frontera de decisión. Leer una matriz de confusión con exactitud, precisión y sensibilidad. Clasificar a mano con k vecinos y explicar el efecto de k y de las unidades. E interpretar una regresión logística: su puntaje, la sigmoide, el umbral y los pesos. Nos guía una pregunta: si un modelo acierta el noventa y siete por ciento, ¿basta para confiar en él? Sólo necesitas tablas, coordenadas y el teorema de Pitágoras. Cuando te pida pausar, intenta responder antes de continuar.

**Presentador:** Lee los objetivos como verbos de acción. Señala la ruta de cinco paradas en la franja inferior.

#### E03 · Un 97 % de aciertos

**Inicio estimado:** 1:20. **Animación (MP4 sin voz):** 4.0 s. **Pausa del HTML:** 3.

Empecemos con la pregunta. Un modelo acierta el noventa y siete por ciento de sus decisiones. ¿Le confiarías tu dinero? Antes de responder, mira estos cien clientes: noventa y siete pagan y tres no. ¿Qué crees que hace el modelo con los que no pagan?

**Presentador:** Muestra primero la exactitud. Espera dos segundos antes de revelar que dice «paga» para todos.

#### E04 · La alarma que nunca suena

**Inicio estimado:** 1:44. **Animación (MP4 sin voz):** 1.1 s. **Pausa del HTML:** 4.

El modelo dice exactamente lo mismo para todos: «sí paga». Acierta noventa y siete veces, pero no detecta a ninguno de los tres clientes que no pagan. Si lo que necesitábamos era una alarma, esta alarma nunca suena. Una cifra de aciertos no describe cómo se equivoca un modelo. Ese es el hilo de toda la clase.

**Presentador:** Señala los tres anillos rojos. No calcules todavía la sensibilidad: se formaliza en el acto 2.

#### E05 · Diez clientes que ya conocemos

**Inicio estimado:** 2:15. **Animación (MP4 sin voz):** 5.4 s. **Pausa del HTML:** 5.

Una financiera tiene el registro de diez clientes. De cada uno conocemos dos atributos: su ingreso mensual, en miles de pesos, y su deuda como porcentaje del ingreso. También sabemos si pagó. Hay una diferencia de tiempo importante: el ingreso y la deuda se conocen antes de prestar; si pagó, lo sabemos después. A los atributos los llamamos x. A lo que ocurrió, la etiqueta, la llamamos y. Esa última columna es la que queremos anticipar para un cliente nuevo.

**Presentador:** Señala las dos llaves: atributos x (antes) y etiqueta y (después).

#### E06 · De filas a puntos

**Inicio estimado:** 2:57. **Animación (MP4 sin voz):** 5.0 s. **Pausa del HTML:** 6.

Cada fila se vuelve un punto. Hacia la derecha crece el ingreso; hacia arriba, la deuda. Los círculos azules son clientes que pagaron y los cuadrados naranjas, clientes que no pagaron. La forma acompaña al color en toda la clase. ¿Ves ya un patrón? Los que no pagan tienden a estar arriba: deuda alta.

**Presentador:** Acompaña con el cursor la transformación de una fila en su punto.

#### E07 · Un cliente nuevo

**Inicio estimado:** 3:26. **Animación (MP4 sin voz):** 4.0 s. **Pausa del HTML:** 7.

Llega un cliente nuevo, el rombo: ingreso dieciocho, deuda treinta y cinco por ciento. Todavía no sabemos su etiqueta. Lo que el modelo responda es la predicción, que escribimos y con un sombrero. Es una apuesta: cuando llegue la verdad, la compararemos con y. Pausa y decide: ¿pagará?

**Presentador:** Deja tres segundos para que quien mira vote antes de seguir.

#### E08 · Primera regla: no mirar nada

**Inicio estimado:** 3:52. **Animación (MP4 sin voz):** 4.7 s. **Pausa del HTML:** 8.

Empecemos con la regla más simple posible: ignorar los atributos y decir siempre «paga», la clase más frecuente. Seis de estos diez clientes pagaron, así que acertamos seis veces sin mirar nada. Ese sesenta por ciento es nuestra referencia. Cualquier modelo que valga la pena debe hacer algo que esta regla no hace; y no sólo en aciertos, también en el tipo de errores.

**Presentador:** Señala los cuatro anillos rojos: son los impagos que la referencia nunca detecta.

#### E09 · Segunda regla: un corte

**Inicio estimado:** 4:26. **Animación (MP4 sin voz):** 11.6 s. **Pausa del HTML:** 9.

Ahora sí usemos los datos. Ponemos una línea horizontal: si la deuda supera cierto valor, predecimos «no paga»; si no, «paga». Al subir la línea cambia el contador de errores. Un corte en cuarenta y cuatro deja un solo error: el cliente seis, que tenía deuda alta y aun así pagó. Cualquier valor entre cuarenta y cuarenta y ocho da esta misma separación; cuarenta y cuatro es el punto medio.

**Presentador:** Deja que se lea el contador en cada paso. Detente en 44 y señala al cliente 6.

#### E10 · Formalizar lo que vimos

**Inicio estimado:** 5:03. **Animación (MP4 sin voz):** 5.1 s. **Pausa del HTML:** 10.

Formalicemos lo que acabamos de hacer. Un clasificador es una función f que recibe los atributos x y devuelve una clase: y gorro igual a f de x. La aprendemos con ejemplos etiquetados, el conjunto de entrenamiento. La recta es la frontera de decisión: el lugar donde f cambia de respuesta. Nueve aciertos de diez suenan bien, pero son los mismos clientes con los que elegimos el corte. ¿Basta con contar aciertos? ¿Todos los errores cuestan lo mismo?

**Presentador:** Señala la recta al decir «frontera». Deja la pregunta abierta: es el puente al acto 2.

#### E11 · Dos maneras de equivocarse

**Inicio estimado:** 5:44. **Animación (MP4 sin voz):** 8.7 s. **Pausa del HTML:** 11.

Para contar errores fijemos una convención: la clase positiva será «no paga». Positivo no significa bueno; significa que se enciende la alarma que queremos estudiar. Si decimos «no paga» y el cliente sí pagó, es una falsa alarma: perdimos un buen cliente. Si decimos «paga» y no paga, la alarma no sonó: perdimos el dinero prestado. ¿Cuál le duele más al banco?

**Presentador:** Señala al cliente 6 al hablar de la falsa alarma.

#### E12 · La matriz de confusión

**Inicio estimado:** 6:17. **Animación (MP4 sin voz):** 6.6 s. **Pausa del HTML:** 12.

La matriz de confusión organiza dos preguntas por cliente. Las filas dicen qué pasó en realidad; las columnas, qué predijo la regla. Mira cómo viaja cada cliente a su celda. ¿Dónde caerá el cliente seis? Pagó, pero la regla dijo «no paga»: fila de los que pagan, columna de la alarma. Con el corte en cuarenta y cuatro detectamos a los cuatro que no pagaron y acusamos sólo al seis.

**Presentador:** Pausa antes de que llegue el cliente 6 para que quien mira prediga su celda.

#### E13 · Leer los nombres

**Inicio estimado:** 6:54. **Animación (MP4 sin voz):** 8.1 s. **Pausa del HTML:** 13.

Los nombres se leen en dos partes. La segunda palabra es lo que dijo el modelo: positivo o negativo. La primera, si acertó: verdadero o falso. Un falso positivo encendió la alarma y se equivocó. La diagonal son los aciertos: cuatro verdaderos positivos y cinco verdaderos negativos. Nueve entre diez: exactitud de cero punto noventa.

**Presentador:** Señala primero la segunda palabra de cada nombre y después la primera.

#### E14 · Exactitud

**Inicio estimado:** 7:24. **Animación (MP4 sin voz):** 1.1 s. **Pausa del HTML:** 14.

Cada métrica hace una pregunta distinta sobre la misma matriz. La exactitud pregunta: del total, ¿cuántos aciertos hubo? Mira la diagonal: cuatro más cinco, entre diez. Cero punto noventa.

**Presentador:** Resalta sólo la diagonal.

#### E15 · Precisión

**Inicio estimado:** 7:40. **Animación (MP4 sin voz):** 1.4 s. **Pausa del HTML:** 15.

La precisión pregunta otra cosa: cuando suena la alarma, ¿cuántas veces tiene razón? Mira la columna de la alarma: cinco alarmas y cuatro correctas. Cero punto ochenta.

**Presentador:** Recorre la columna de arriba abajo.

#### E16 · Sensibilidad

**Inicio estimado:** 7:56. **Animación (MP4 sin voz):** 1.4 s. **Pausa del HTML:** 16.

La sensibilidad mira a quienes realmente no pagaron: de esos cuatro, ¿cuántos detectamos? Los cuatro. Uno punto cero. Ahora se entiende el modelo del inicio: tenía noventa y siete por ciento de exactitud y sensibilidad cero. Cada métrica responde una pregunta diferente.

**Presentador:** Conecta con el 97 %: aquel modelo tenía sensibilidad 0.

#### E17 · Mover el corte

**Inicio estimado:** 8:18. **Animación (MP4 sin voz):** 5.1 s. **Pausa del HTML:** 17.

Si movemos el corte, los clientes cambian de celda. Empecemos más abajo, en treinta y siete punto cinco. Detectamos a los cuatro, pero hay dos falsas alarmas: los clientes cinco y seis. Exactitud cero punto ochenta, precisión cero punto sesenta y siete, sensibilidad uno. Antes de avanzar, predice: si exigimos más deuda para encender la alarma, ¿qué barra baja?

**Presentador:** Pide la predicción antes de pasar al siguiente corte.

#### E18 · Corte en 44

**Inicio estimado:** 8:50. **Animación (MP4 sin voz):** 2.4 s. **Pausa del HTML:** 18.

Subimos a cuarenta y cuatro. El cliente cinco, con deuda cuarenta, sale de la alarma: una falsa alarma menos. La precisión sube a cero punto ochenta y la sensibilidad sigue en uno.

**Presentador:** Sigue con la mirada al cliente 5 cuando cambia de celda.

#### E19 · Corte en 51.5

**Inicio estimado:** 9:08. **Animación (MP4 sin voz):** 2.4 s. **Pausa del HTML:** 19.

En cincuenta y uno punto cinco se escapa el cliente diez, con deuda cuarenta y ocho: aparece un falso negativo y la sensibilidad baja a cero punto setenta y cinco. La precisión baja un poco: no tiene por qué subir en cada paso; depende de qué clientes salen de la alarma.

**Presentador:** Señala que la precisión no es monótona.

#### E20 · Corte en 59: nada es gratis

**Inicio estimado:** 9:36. **Animación (MP4 sin voz):** 3.4 s. **Pausa del HTML:** 20.

En cincuenta y nueve ya no hay falsas alarmas: precisión uno. Pero sólo detectamos a la mitad de quienes no pagan. Subir el corte enciende menos alarmas y deja escapar impagos. No hay un corte gratis: se elige según cuánto cuesta cada tipo de error.

**Presentador:** Cierra el acto con el intercambio precisión–sensibilidad.

#### E21 · Preguntar a los vecinos

**Inicio estimado:** 10:00. **Animación (MP4 sin voz):** 4.2 s. **Pausa del HTML:** 21.

Podemos clasificar de otra manera. En lugar de trazar una línea, busquemos clientes parecidos a la persona nueva: dime con quién andas. Llega B, con ingreso treinta y uno y deuda sesenta. Si sólo pudieras consultar a un cliente conocido, ¿a cuál elegirías?

**Presentador:** Pausa dos segundos para que quien mira elija un vecino.

#### E22 · El vecino más cercano

**Inicio estimado:** 10:24. **Animación (MP4 sin voz):** 4.0 s. **Pausa del HTML:** 22.

Un círculo crece desde B. El primer cliente que toca es su vecino más cercano: el seis. Como pagó, un clasificador de un vecino predice «paga». Pero justamente el seis era nuestra excepción. Quizá convenga escuchar a más de una persona antes de decidir.

**Presentador:** Deja crecer el círculo sin hablar; nombra al 6 cuando lo toque.

#### E23 · ¿Qué significa «cerca»?

**Inicio estimado:** 10:48. **Animación (MP4 sin voz):** 8.4 s. **Pausa del HTML:** 23.

Primero aclaremos qué significa cerca. Abramos una lupa. Entre B y el seis hay una diferencia de uno en ingreso y de dos en deuda. En el plano forman dos catetos. La distancia es la hipotenusa: raíz de uno al cuadrado más dos al cuadrado, raíz de cinco, aproximadamente dos punto veinticuatro. Pausa y calcula la distancia de B al cliente nueve: las diferencias son cuatro y dos.

**Presentador:** Construye un solo triángulo. Pide el cálculo de B a 9 antes de revelarlo.

#### E24 · Pitágoras con atributos

**Inicio estimado:** 11:24. **Animación (MP4 sin voz):** 6.3 s. **Pausa del HTML:** 24.

Para el nueve, raíz de dieciséis más cuatro: raíz de veinte, aproximadamente cuatro punto cuarenta y siete. Es Pitágoras aplicado a los atributos. Con más atributos, simplemente se agregan más cuadrados dentro de la raíz.

**Presentador:** Escribe la fórmula general sólo después del segundo ejemplo.

#### E25 · La distancia como altura

**Inicio estimado:** 11:43. **Animación (MP4 sin voz):** 7.2 s. **Pausa del HTML:** 25.

Veamos la distancia de otra forma. Inclinemos el plano y, sobre cada punto, levantemos una altura igual a su distancia a B. La superficie que aparece es un cono con B en el fondo. Cada cliente tiene un tallo que llega hasta el cono: el seis apenas se levanta, dos punto veinticuatro; el nueve, cuatro punto cuarenta y siete; el ocho, nueve. Buscar vecinos es buscar los puntos más bajos del cono.

**Presentador:** Acompaña el giro de la cámara. Señala los tallos de 6, 9 y 8 y lee sus alturas en la tabla.

#### E26 · Cortar el cono

**Inicio estimado:** 12:21. **Animación (MP4 sin voz):** 7.4 s. **Pausa del HTML:** 26.

Ahora sube un plano horizontal. Donde corta al cono queda un círculo, y su sombra en el piso es exactamente el círculo que crecía alrededor de B. Los tallos que quedan por debajo del corte se encienden: son los clientes a menor distancia. Detenemos el corte cuando contiene a tres: seis, nueve y ocho. Al volver a la vista desde arriba, el cono desaparece y queda el círculo de los tres vecinos.

**Presentador:** Detén la explicación cuando el tercer tallo se encienda. Vuelve a la vista cenital sin cortar.

#### E27 · Tres vecinos votan

**Inicio estimado:** 12:59. **Animación (MP4 sin voz):** 5.4 s. **Pausa del HTML:** 27.

Con tres vecinos aparecen el seis, el nueve y el ocho. El seis pagó; el nueve y el ocho no. La votación es dos contra uno: ahora predecimos «no paga». Con tres votantes, la excepción queda en minoría. ¿Por qué conviene que k sea impar cuando hay dos clases? Para que no haya empates.

**Presentador:** Pregunta por qué k impar antes de mostrar el veredicto.

#### E28 · El algoritmo k-NN

**Inicio estimado:** 13:28. **Animación (MP4 sin voz):** 4.8 s. **Pausa del HTML:** 28.

Eso es k vecinos más cercanos: medir la distancia del caso nuevo a todos, quedarse con los k más cercanos y votar. La predicción es la moda de las etiquetas de esos vecinos. No ajustamos una fórmula con parámetros; guardamos los ejemplos. La distancia, el preprocesamiento y k forman parte del modelo.

**Presentador:** Lee los tres pasos y después la fórmula; no al revés.

#### E29 · Pintar el plano

**Inicio estimado:** 13:56. **Animación (MP4 sin voz):** 4.4 s. **Pausa del HTML:** 29.

Podemos hacer esa consulta en todos los puntos del plano y colorear la respuesta. Así vemos la frontera de k vecinos. Con k igual a uno aparece una isla azul alrededor del cliente seis: el modelo memorizó la excepción. Pausa y predice: ¿qué le pasará a la isla con k igual a tres?

**Presentador:** Deja la pregunta de la isla abierta dos segundos.

#### E30 · k = 3: la isla desaparece

**Inicio estimado:** 14:24. **Animación (MP4 sin voz):** 2.6 s. **Pausa del HTML:** 30.

Con tres vecinos la isla desaparece y la frontera se suaviza. La excepción ya no decide por sí sola. Un k muy pequeño sigue demasiado las particularidades de los ejemplos.

**Presentador:** Señala dónde estaba la isla.

#### E31 · k = 9: gana la mayoría

**Inicio estimado:** 14:42. **Animación (MP4 sin voz):** 2.6 s. **Pausa del HTML:** 31.

Con nueve vecinos, en este conjunto siempre gana «paga»: sólo hay cuatro clientes de la otra clase entre los diez, así que nunca pueden ser mayoría. El modelo se vuelve la referencia. k pequeño memoriza; k grande ignora los datos. El valor adecuado se elige con validación.

**Presentador:** Conecta con la referencia del acto 1: 6 de 10.

#### E32 · Cuidado con las unidades

**Inicio estimado:** 15:07. **Animación (MP4 sin voz):** 8.8 s. **Pausa del HTML:** 32.

Hay otra decisión escondida: las unidades. Si escribimos sesenta por ciento como cero punto sesenta y dejamos igual el ingreso, los clientes no cambiaron, pero sí los números con los que medimos la distancia. El eje de la deuda se aplasta y la deuda deja de pesar: ahora los vecinos de B son seis, tres y diez, y la votación cambia a «paga».

**Presentador:** Pide predecir si cambia la respuesta para B antes de aplastar el eje.

#### E33 · Estandarizar antes de medir

**Inicio estimado:** 15:40. **Animación (MP4 sin voz):** 1.4 s. **Pausa del HTML:** 33.

Por eso el preprocesamiento forma parte del modelo. Una opción común es estandarizar cada variable: restar su media y dividir entre su desviación estándar. Esos valores se calculan con los datos de entrenamiento y se reutilizan con los casos nuevos. Así las unidades no deciden por accidente qué atributo manda en la distancia.

**Presentador:** Subraya: media y desviación del entrenamiento, no de todos los datos.

#### E34 · Tu turno: el cliente C

**Inicio estimado:** 16:09. **Animación (MP4 sin voz):** 8.2 s. **Pausa del HTML:** 34.

Tu turno. El cliente C tiene ingreso veintiséis y deuda cuarenta y cinco. Encuentra sus tres vecinos más cercanos y vota. Pausa el video y decide antes de continuar.

**Presentador:** Deja la pausa visible tres segundos; no avances el círculo.

#### E35 · Solución: falla

**Inicio estimado:** 16:26. **Animación (MP4 sin voz):** 5.4 s. **Pausa del HTML:** 35.

Sus tres vecinos son el diez, a tres punto seis; el cinco, a doce punto uno; y el seis, a trece punto seis. Uno no pagó y dos pagaron: el modelo responde «paga». Pero C no pagó. La votación se ejecutó correctamente y aun así la predicción fue incorrecta. ¿Cómo sabríamos de antemano cuánto falla?

**Presentador:** Revela la verdad de C después de leer la predicción.

#### E36 · Entrenamiento contra prueba

**Inicio estimado:** 16:55. **Animación (MP4 sin voz):** 7.8 s. **Pausa del HTML:** 36.

Para estimar los errores necesitamos datos nuevos. Con un vecino acertábamos a los diez clientes de entrenamiento, porque cada uno era su propio vecino a distancia cero. En cinco clientes nuevos, que no usamos para construir nada, acierta tres: sesenta por ciento, igual que la referencia. Memorizar no es aprender: el error que importa es el de prueba.

**Presentador:** Lee la tabla por columnas: entrenamiento y después prueba.

#### E37 · Tres tareas, datos separados

**Inicio estimado:** 17:26. **Animación (MP4 sin voz):** 4.9 s. **Pausa del HTML:** 37.

En un trabajo real separamos tres tareas. Entrenamiento construye el modelo. Validación ayuda a elegir k, el preprocesamiento y los umbrales. Prueba queda para evaluar la configuración final, una sola vez. Aquí usamos un conjunto diminuto para poder seguir cada cálculo a mano; cinco casos no permiten elegir al mejor modelo en general.

**Presentador:** Recalca que la prueba no se usa para ajustar decisiones.

#### E38 · Del corte a una recta

**Inicio estimado:** 17:54. **Animación (MP4 sin voz):** 3.2 s. **Pausa del HTML:** 38.

Volvamos a la línea horizontal de cuarenta y cuatro. Ya era una frontera lineal: una recta que parte el plano en dos. Pero sólo usaba la deuda. ¿Qué ganaríamos si la recta pudiera inclinarse? Podría usar también el ingreso: con más ingreso, se tolera más deuda.

**Presentador:** Pregunta qué ganaríamos al inclinarla antes de girarla.

#### E39 · La recta gira

**Inicio estimado:** 18:20. **Animación (MP4 sin voz):** 5.9 s. **Pausa del HTML:** 39.

La recta gira hasta la que encuentra la regresión logística; en un momento veremos cómo la encuentra. La logística calcula un puntaje z: una constante más un peso por el ingreso y otro por la deuda. La frontera está donde z vale cero. Más deuda sube el puntaje; más ingreso lo baja.

**Presentador:** No te detengas en los decimales de los pesos; importa su signo.

#### E40 · El puntaje indica el lado

**Inicio estimado:** 18:48. **Animación (MP4 sin voz):** 8.8 s. **Pausa del HTML:** 40.

No todos los clientes del mismo lado están igual de seguros. El signo de z dice de qué lado de la frontera cae cada cliente, y su tamaño, qué tan lejos: el puntaje es proporcional a la distancia con signo. Si llevamos a cada cliente a una recta numérica de puntajes, a la derecha quedan los que el modelo ve como «no paga». ¿Quién es el más seguro? ¿Y el más dudoso?

**Presentador:** Pide señalar el «no paga» más seguro (8) y el más dudoso (10) en la recta de z.

#### E41 · Del puntaje a la probabilidad

**Inicio estimado:** 19:26. **Animación (MP4 sin voz):** 10.0 s. **Pausa del HTML:** 41.

Un puntaje puede ser cualquier número. Para convertirlo en una probabilidad entre cero y uno usamos la sigmoide: uno entre uno más e a la menos z. Si z vale cero, obtenemos cero punto cinco. Si es muy positivo, se acerca a uno; si es muy negativo, a cero. Para el cliente seis, z vale uno punto quince y la probabilidad de impago es cero punto setenta y seis. Pero pagó: es una estimación del modelo, no una certeza sobre esa persona.

**Presentador:** Lee al cliente 6 en la curva. Aclara que p no es una certeza.

#### E42 · El puntaje como altura

**Inicio estimado:** 20:08. **Animación (MP4 sin voz):** 7.9 s. **Pausa del HTML:** 42.

Veamos lo mismo en tres dimensiones. Inclinamos el plano de clientes y, sobre cada punto, levantamos su puntaje z como altura. Como z es una suma de pesos por atributos, la superficie es un plano inclinado. Cada cliente tiene un tallo hasta su puntaje: arriba del piso los que el modelo ve como «no paga», abajo los que ve como «paga». La frontera es justo la línea donde el plano cruza el piso.

**Presentador:** Acompaña el giro de la cámara. Señala la línea donde el plano corta el piso.

#### E43 · La sigmoide dobla el plano

**Inicio estimado:** 20:47. **Animación (MP4 sin voz):** 11.0 s. **Pausa del HTML:** 43.

Ahora aplicamos la sigmoide a cada altura. El plano se dobla en una lámina con forma de S: plana cerca de cero y de uno, y empinada cerca de la frontera, donde vale cero punto cinco. Sus curvas de nivel, por ejemplo cero punto uno y cero punto nueve, son rectas. Al proyectarlas al piso quedan paralelas a la frontera.

**Presentador:** Deja que la lámina termine de doblarse antes de hablar de las curvas de nivel.

#### E44 · Bandas de probabilidad

**Inicio estimado:** 21:19. **Animación (MP4 sin voz):** 5.5 s. **Pausa del HTML:** 44.

De vuelta al plano, esas rectas paralelas son bandas de probabilidad. Lejos de la frontera el modelo está seguro; cerca, duda. Esta es la gran diferencia con el corte duro: el modelo dice cuánto cree lo que dice. Para pasar de probabilidad a clase usamos un umbral; con cero punto cinco, recuperamos la frontera.

**Presentador:** Lee la tabla: el 10 (0.36) y el 6 (0.76) están cerca de la frontera.

#### E45 · Entrenar: reducir la sorpresa

**Inicio estimado:** 21:48. **Animación (MP4 sin voz):** 11.2 s. **Pausa del HTML:** 45.

¿Cómo elige la recta? Cada cliente cobra una multa según la probabilidad que el modelo le dio a lo que realmente pasó: menos el logaritmo de esa probabilidad. Si el modelo estaba seguro y acertó, la multa es casi cero; si estaba seguro y falló, es enorme. Partimos de una recta mala, casi vertical, y la vamos acomodando: la multa promedio, llamada log-loss, baja de cero punto setenta y siete a cero punto treinta y dos. El seis y el diez nunca llegan a cero.

**Presentador:** Sigue la multa promedio; señala las barras de 6 y 10 al final.

#### E46 · Entrenar es bajar por un paisaje

**Inicio estimado:** 22:32. **Animación (MP4 sin voz):** 12.3 s. **Pausa del HTML:** 46.

El mismo entrenamiento, visto como un paisaje. Cada punto del piso de la derecha es una pareja de pesos, es decir, una recta; su altura es la log-loss de esa recta. La superficie es un cuenco. Para poder dibujarlo, fijamos la constante en su valor óptimo y movemos sólo los dos pesos. El descenso de gradiente da pasos cuesta abajo: a la izquierda, la recta se acomoda; a la derecha, el punto baja hasta el fondo del cuenco, donde la log-loss vale cero punto treinta y dos.

**Presentador:** Señala la correspondencia: cada posición del punto amarillo es la recta de la izquierda.

#### E47 · Probabilidades y aciertos

**Inicio estimado:** 23:18. **Animación (MP4 sin voz):** 3.2 s. **Pausa del HTML:** 47.

Un detalle importante: la logística acierta ocho de diez en entrenamiento y el corte sencillo acertaba nueve. ¿Por qué? Porque minimizar la log-loss no equivale a minimizar el número de errores con un umbral de cero punto cinco. Son objetivos distintos. Y ningún resultado de entrenamiento demuestra que el modelo generalice.

**Presentador:** Compara las dos filas; no declares un ganador.

#### E48 · Leer los pesos

**Inicio estimado:** 23:46. **Animación (MP4 sin voz):** 2.9 s. **Pausa del HTML:** 48.

Los pesos se leen manteniendo fijo el otro atributo. Con el ingreso fijo, más deuda aumenta el puntaje de impago. Con la deuda fija, más ingreso lo reduce. Son asociaciones aprendidas con estos datos, no efectos causales.

**Presentador:** Insiste en «manteniendo fijo el otro atributo».

#### E49 · Cinco clientes nuevos

**Inicio estimado:** 24:06. **Animación (MP4 sin voz):** 7.7 s. **Pausa del HTML:** 49.

El examen real: cinco clientes que ningún modelo vio. Antes de ver la tabla, predice qué modelo acertará más. Recorremos fila por fila: lo que pasó, lo que dijo tres vecinos y la probabilidad de la logística. Tres vecinos acierta tres de cinco; la logística, con umbral cero punto cinco, cuatro.

**Presentador:** Revela una fila a la vez.

#### E50 · ¿En qué se equivoca cada uno?

**Inicio estimado:** 24:34. **Animación (MP4 sin voz):** 2.9 s. **Pausa del HTML:** 50.

Mira la diferencia concreta en las matrices. Ambos dejan escapar a C: predicen «paga» y no pagó. Tres vecinos además da una falsa alarma con E. La logística evita esa falsa alarma. En estos cinco casos acertó más la logística, pero eso no demuestra que sea mejor en general: una sola persona cambia la exactitud en veinte puntos porcentuales.

**Presentador:** Señala la celda FN de ambas matrices y la FP de 3-NN.

#### E51 · Mover el umbral

**Inicio estimado:** 25:05. **Animación (MP4 sin voz):** 4.4 s. **Pausa del HTML:** 51.

Como la logística da probabilidades, podemos mover el umbral. Si el banco teme más al impago, bajemos a cero punto dos. C, con probabilidad cero punto veintisiete, enciende la alarma; pero E, con cero punto veinticinco, también, aunque pagó. Detectamos los dos impagos y aparece una falsa alarma. La exactitud no cambia; cambia el tipo de error. En la práctica el umbral se elige con validación y costos, no mirando la prueba.

**Presentador:** Insiste: esto ilustra el efecto del umbral; no es un umbral óptimo.

#### E52 · Tu turno: clasifica a mano

**Inicio estimado:** 25:43. **Animación (MP4 sin voz):** 8.2 s. **Pausa del HTML:** 52.

Te dejo un ejercicio. Un cliente nuevo tiene ingreso veinte y deuda cincuenta. Primero, tres vecinos con las distancias de la tabla. Segundo, otro modelo con pesos sencillos, sólo para practicar: z igual a menos ocho, menos cero punto diez por el ingreso, más cero punto veinticinco por la deuda. Calcula z y lee la probabilidad en la tabla de la sigmoide. Tercero: si el cliente sí pagó, ¿qué tipo de error cometió cada modelo? Pausa el video y resuelve.

**Presentador:** Mantén el ejercicio limpio cuatro segundos antes de avanzar.

#### E53 · Solución

**Inicio estimado:** 26:25. **Animación (MP4 sin voz):** 2.4 s. **Pausa del HTML:** 53.

Los vecinos diez, siete y ocho no pagaron: tres votos, «no paga». En el modelo para practicar, z es menos ocho, menos dos, más doce punto cinco: dos punto cinco, y la sigmoide da cerca de cero punto noventa y dos: «no paga». Si en realidad pagó, ambos cometieron un falso positivo: le negaríamos el crédito a un buen cliente.

**Presentador:** Revela (a), (b) y (c) en orden.

#### E54 · Resumen

**Inicio estimado:** 26:57. **Animación (MP4 sin voz):** 5.8 s. **Pausa del HTML:** 54.

Recapitulemos. Clasificar es usar atributos para asignar una categoría: una frontera parte el plano. La matriz de confusión dice cómo se equivoca un modelo. Los vecinos comparan ejemplos: la distancia es un cono y k controla cuánto memorizamos. La logística aprende un puntaje lineal, lo convierte en probabilidad con la sigmoide y se entrena bajando por el paisaje de la log-loss. Y toda comparación necesita datos que no usamos para elegir el modelo. La pregunta inicial ya tiene respuesta: un noventa y siete por ciento no basta; hay que saber qué detecta un modelo, qué deja escapar y cuánto cuesta. Cuéntame en los comentarios un caso donde un falso negativo cueste más que un falso positivo. En la siguiente clase veremos árboles de decisión.

**Presentador:** Lee una idea por renglón. Termina con la pregunta para comentar.

## Supuestos para preparar respuestas

- Todos los aciertos de entrenamiento son eso: de entrenamiento. Los cinco clientes
  de prueba ilustran cálculos; un solo cliente mueve la exactitud 20 puntos.
- El cono, el plano del puntaje y la lámina sigmoide están dibujados sobre el mismo
  plano ingreso × deuda, con la misma escala en ambos ejes.
- El paisaje de la log-loss fija el intercepto (estandarizado) en su valor óptimo para
  poder dibujarse en 3D; el descenso se hace sobre los dos pesos.
- El umbral 0.2 ilustra el efecto de moverlo; no es un umbral óptimo elegido con prueba.
- El modelo del ejercicio es otro, con pesos sencillos; no es el ajuste de la clase.

`validar_calculos.py` rehace las cifras con SciPy (distancias, BFGS) y comprueba
la trayectoria del paisaje.
