# Guion de grabación · Detección de anomalías

Generado por `sincronizar_guion.py` desde `narracion.json` y el manifiesto del render final.
Estados: 44. Animación sin voz: 4:41. Duración estimada con voz (150 palabras/min, cada estado dura lo que dure lo más largo): **22:44**.

## Capítulos (estimados)

- 0:00 Portada y objetivos
- 0:52 Qué es una anomalía y aplicaciones
- 2:40 Tipos y escenarios
- 4:05 Por qué es difícil
- 4:50 Una variable a la vez
- 5:58 Densidad gaussiana y modelo de producto
- 7:28 Gaussiana multivariada
- 8:54 Mahalanobis y enmascaramiento
- 10:45 Covarianza robusta (MCD)
- 11:22 Evaluar con pocas etiquetas
- 12:32 Elegir rasgos
- 13:00 Vecinos y LOF
- 15:44 Isolation Forest
- 17:24 Series de tiempo
- 20:22 Guía, ejercicio y cierre

## Estados

### E01 · Detección de anomalías

*Animación: 1.2 s · voz estimada: 22 s*

**Narración.** Hola, soy Diego Villalba, de la Facultad de Ciencias de la UNAM. En esta clase de Almacenes y Minería de Datos estudiamos la detección de anomalías: cómo encontrar, sin etiquetas, los casos que no se parecen al resto. Veremos densidades, la distancia de Mahalanobis, LOF, Isolation Forest y cómo vigilar una serie de tiempo.

**Presentador.** Portada. Di el título y la pregunta guía «¿raro respecto a qué?». Deja dos segundos antes de avanzar.

### E02 · Objetivos

*Animación: 4.4 s · voz estimada: 31 s*

**Narración.** Al terminar podrás hacer cinco cosas. Modelar lo normal con una densidad y marcar como anómalo lo que tenga probabilidad menor que un umbral épsilon. Explicar por qué Mahalanobis necesita una covarianza robusta. Distinguir anomalías globales y locales con LOF e Isolation Forest. Evaluar un detector cuando casi no hay etiquetas. Y aplicar residuos y ventanas a una serie de tiempo. Nos guía una pregunta: si nadie etiquetó los datos, ¿qué significa que un caso sea raro?

**Presentador.** Lee los objetivos como verbos de acción. Pide a dos estudiantes una definición espontánea de «raro» y anótalas: se retoman en E10.

### E03 · ¿Qué es una anomalía?

*Animación: 7.9 s · voz estimada: 26 s*

**Narración.** Una anomalía, o valor atípico, es un caso que se aparta tanto del resto que hace sospechar que lo generó otro mecanismo. Así la definió Hawkins en 1980. Puede ser un fraude entre miles de compras legítimas, una falla incipiente en un sensor, un error de captura o un intruso en una red. Casi nunca vienen etiquetadas, así que la tarea suele ser no supervisada.

**Presentador.** Señala el rombo rojo y pregunta por qué lo vemos raro sin hacer cuentas. La respuesta intuitiva (lejos de los demás) es la primera de varias definiciones.

### E04 · Motores de avión

*Animación: 7.0 s · voz estimada: 24 s*

**Narración.** Un ejemplo clásico del curso de aprendizaje automático de Andrew Ng. De cada motor que sale de la línea medimos dos rasgos: el calor que genera y la intensidad de su vibración. Tenemos m motores que salieron bien. Llega un motor nuevo, x de prueba. Si cae en medio de la nube, parece normal. Si cae lejos, como este, sospechamos.

**Presentador.** Pregunta: ¿qué haríamos con el segundo motor? Anticipa que «lejos» necesita una medida: eso es lo que construimos a continuación.

### E05 · Estimar la densidad

*Animación: 7.0 s · voz estimada: 27 s*

**Narración.** La idea es estimar, con los datos, una densidad p de x. La probabilidad es alta en el centro de la nube y baja hacia afuera, como muestran estos contornos. Para un motor nuevo calculamos p de x de prueba: si es menor que un umbral pequeño épsilon, lo marcamos como anomalía; si no, como normal. El umbral no se adivina: se elige al validar, como veremos.

**Presentador.** Insiste en que el modelo describe lo normal, no lo anómalo. Las anomalías se definen por exclusión.

### E06 · Aplicaciones

*Animación: 3.2 s · voz estimada: 30 s*

**Narración.** La misma receta aparece en muchos dominios. En fraude, cada usuario se describe con rasgos de su actividad, se modela p de x y se revisan los usuarios con probabilidad baja. En manufactura, se busca la pieza que no se parece a las demás. En un centro de datos, cada máquina se describe con la memoria usada, los accesos a disco por segundo, la carga de CPU y el cociente entre CPU y tráfico de red.

**Presentador.** Pide a los estudiantes un ejemplo de su área. Retén el del centro de datos: el cociente x4 reaparece en E25.

### E07 · Tres tipos de anomalía

*Animación: 3.6 s · voz estimada: 24 s*

**Narración.** Hay tres tipos. Una anomalía puntual es un caso raro frente al resto. Una contextual es rara sólo en su contexto: treinta grados son normales en mayo y anómalos en enero en la misma ciudad. Una colectiva es un conjunto de casos que sólo es anómalo junto: aquí cada valor del tramo rojo es normal, pero la señal dejó de oscilar.

**Presentador.** Señala que el punto rojo del panel central tiene la misma altura que un punto azul normal: lo que cambia es el contexto. Volveremos a los tres tipos en la serie de tiempo.

### E08 · Tres escenarios

*Animación: 5.0 s · voz estimada: 29 s*

**Narración.** Según la información disponible hay tres escenarios. Si tenemos etiquetas de casos normales y anómalos, es un problema de clasificación con clases muy desbalanceadas. Si sólo tenemos casos que sabemos normales, aprendemos lo normal y medimos qué tanto se aleja lo nuevo: es la detección de novedades. Y si los datos vienen mezclados y sin etiquetas, suponemos que las anomalías son pocas y diferentes. Esta clase se centra en los dos últimos.

**Presentador.** Pregunta en qué escenario estaban los motores de E04: semisupervisado, porque sabemos que esos motores salieron bien.

### E09 · ¿Anomalías o clasificación?

*Animación: 3.2 s · voz estimada: 32 s*

**Narración.** ¿Cuándo usar detección de anomalías y cuándo un clasificador? Detección de anomalías, cuando hay muy pocos positivos, de cero a veinte, y muchísimos negativos, y cuando hay muchos tipos de anomalía: las futuras pueden no parecerse a ninguna de las que vimos. Aprendizaje supervisado, cuando hay suficientes positivos para saber cómo lucen y los futuros se parecerán a los de entrenamiento. Fraude, manufactura y centros de datos suelen caer a la izquierda; spam, clima o diagnóstico de cáncer, a la derecha.

**Presentador.** Matiza: el spam es masivo y bien etiquetado, por eso es supervisado. Un mismo dominio puede cambiar de columna cuando se acumulan etiquetas.

### E10 · ¿Por qué es difícil?

*Animación: 4.6 s · voz estimada: 45 s*

**Narración.** Detectar anomalías es una tarea difícil por varias razones. Son raras, así que hay pocas o ninguna etiqueta. Lo normal depende del contexto y cambia con el tiempo. Las anomalías también cambian: el fraude se adapta, y lo próximo no se parece a lo visto. La frontera entre ruido y anomalía es difusa y la decide el negocio. En muchas dimensiones las distancias se parecen entre sí y una anomalía puede enmascararse. Y los costos son asimétricos: no cuesta lo mismo una falsa alarma que una omisión; además, comparar cada caso con todos sus vecinos cuesta n al cuadrado. Por eso no hay una sola definición de raro: cada método elige la suya.

**Presentador.** Mención breve, no te detengas en cada tarjeta. Regresa a las definiciones de «raro» que anotaste en E02 y muestra que cada una corresponde a un método distinto.

### E11 · El sensor

*Animación: 8.9 s · voz estimada: 29 s*

**Narración.** Pasemos a un ejemplo guiado. Una máquina registra la temperatura y la presión de un proceso. Estas nueve lecturas muestran la relación habitual: si sube la temperatura, sube la presión. Esta mañana llegó una décima lectura: sesenta y nueve grados y ciento veintiséis kilopascales. Ninguno de los dos valores está fuera de rango. Pero a sesenta y nueve grados se esperan unos ciento treinta y siete kilopascales. ¿Es rara? ¿Qué regla la detecta?

**Presentador.** Pide una predicción antes de avanzar: ¿la detectará una puntuación z? Recoge la respuesta a mano alzada.

### E12 · Una variable a la vez

*Animación: 5.1 s · voz estimada: 38 s*

**Narración.** Primer intento: una variable a la vez. La puntuación z mide a cuántas desviaciones estándar está un valor de la media de su variable. Con las diez lecturas, la temperatura de la lectura diez tiene z igual a cero punto diecisiete y la presión, menos cero punto ochenta y cuatro. La regla habitual marca un valor absoluto mayor que tres. Las cercas de Tukey tampoco la marcan. De hecho, las lecturas uno y nueve tienen puntuaciones más extremas. Ningún método de una variable puede ver una anomalía que sólo existe en la relación entre variables.

**Presentador.** Señala las marcas en los ejes: la lectura 10 cae en medio de ambas distribuciones marginales. Esta es la idea clave del acto.

### E13 · Una gaussiana por variable

*Animación: 6.8 s · voz estimada: 31 s*

**Narración.** Segundo intento, el de las diapositivas de Ng: estimar una densidad. Entrenamos con las nueve lecturas que sabemos buenas, como los motores. Para cada variable ajustamos una gaussiana: estimamos la media y la varianza. La temperatura tiene media sesenta y ocho y varianza treinta; la presión, media ciento treinta y seis y varianza ciento diecisiete. Usamos el divisor m menos uno, como en el libro; Ng usa uno sobre m, y con muchos datos la diferencia es despreciable.

**Presentador.** Señala las dos campanas sobre los ejes. Pregunta qué valor de la campana obtiene la lectura 10 en cada eje: alto en ambos.

### E14 · El modelo de producto

*Animación: 5.8 s · voz estimada: 28 s*

**Narración.** El algoritmo multiplica las densidades: p de x es el producto de p de x jota para cada variable. Los pasos son cuatro. Elegir rasgos que puedan delatar anomalías. Ajustar la media y la varianza de cada uno con datos normales. Para un caso nuevo, calcular p de x. Y marcarlo como anomalía si p de x es menor que épsilon. Multiplicar densidades equivale a suponer que las variables son independientes.

**Presentador.** Subraya la última línea en amarillo: el supuesto de independencia es justo lo que este sensor viola.

### E15 · El producto falla

*Animación: 7.1 s · voz estimada: 31 s*

**Narración.** Veamos sus contornos: son elipses paralelas a los ejes. Calculemos. La lectura uno, que sigue la tendencia, tiene p igual a tres punto uno por diez a la menos cuatro. La lectura diez, la sospechosa, tiene uno punto siete por diez a la menos tres. ¡El modelo considera más rara a la lectura uno! Ignora la correlación: la lectura diez está cerca de cada media por separado, y eso es todo lo que el modelo puede ver.

**Presentador.** Pide que verifiquen el orden: 3.1e−4 es menor que 1.7e−3. El error no es numérico, es del supuesto. Ng resuelve esto con rasgos manuales o con la gaussiana multivariada.

### E16 · Gaussiana multivariada

*Animación: 9.3 s · voz estimada: 25 s*

**Narración.** La solución es no modelar cada variable por separado, sino todas a la vez con una gaussiana multivariada. Sus parámetros son el vector de medias mu y la matriz de covarianza sigma. Mira cómo cambian los contornos con sigma: la identidad da círculos; varianzas distintas estiran la elipse en un eje; una covarianza positiva la inclina hacia arriba y una negativa hacia abajo.

**Presentador.** Haz que predigan la forma antes de cada transformación. La covarianza fuera de la diagonal es la que inclina la elipse.

### E17 · Ajuste al sensor

*Animación: 6.4 s · voz estimada: 32 s*

**Narración.** Ajustamos la gaussiana multivariada a las nueve lecturas buenas. La media es sesenta y ocho, ciento treinta y seis, y la covarianza tiene treinta y ciento diecisiete en la diagonal y cincuenta y nueve fuera de ella. Los contornos ahora siguen la nube. La lectura uno tiene probabilidad nueve punto ocho por diez a la menos tres. La diez, dos por diez a la menos treinta y cuatro. Ahora sí, la lectura diez es por mucho la menos probable.

**Presentador.** Compara con E15: misma lectura, mismos datos, otro modelo. El cambio de orden lo produjo la covarianza 59.

### E18 · Producto contra multivariada

*Animación: 5.9 s · voz estimada: 29 s*

**Narración.** El modelo de producto es un caso particular: es la gaussiana multivariada con una covarianza diagonal. ¿Cuál usar? El producto no captura correlaciones: hay que crear rasgos a mano, como un cociente. A cambio, es barato y escala a muchas variables, y funciona con pocos datos. La multivariada captura las correlaciones sola, pero invertir sigma cuesta del orden de n al cubo, y requiere más casos que variables para que sigma sea invertible.

**Presentador.** Conecta con E10: el costo de cómputo es parte de la complejidad. En la práctica, con cientos de variables se prefiere el producto o métodos sin covarianza.

### E19 · Mahalanobis sin etiquetas

*Animación: 7.2 s · voz estimada: 43 s*

**Narración.** Hasta ahora sabíamos cuáles lecturas eran buenas. ¿Y si no lo sabemos? El logaritmo de la densidad es una constante menos la mitad de la distancia de Mahalanobis al cuadrado, así que p menor que épsilon equivale a una distancia de Mahalanobis mayor que un umbral. Si los datos son normales, esa distancia al cuadrado sigue una ji cuadrada con dos grados de libertad, y el percentil noventa y siete punto cinco da un umbral de dos punto setenta y dos. Con las diez lecturas, la diez tiene distancia dos punto setenta y seis: apenas por encima. Algo no cuadra: en la gráfica salta a la vista.

**Presentador.** Pregunta por qué el detector duda si la gráfica es tan clara. No reveles todavía la respuesta.

### E20 · Enmascaramiento

*Animación: 8.4 s · voz estimada: 32 s*

**Narración.** El problema es que la lectura diez entró en el cálculo de la covarianza. Al estar fuera de la tendencia, ensancha la nube justo en su dirección y baja la correlación de cero punto nueve nueve seis a cero punto nueve tres. La anomalía se esconde a sí misma: a esto se le llama enmascaramiento. Si estimamos lo normal sin la sospechosa, su distancia pasa de dos punto setenta y seis a doce punto diecisiete, más de cuatro veces el umbral.

**Presentador.** Haz notar cómo se angosta la elipse al quitar la lectura. Con varias anomalías juntas el efecto se acumula.

### E21 · Cálculo a mano

*Animación: 7.4 s · voz estimada: 36 s*

**Narración.** Verifiquemos el doce punto diecisiete. La diferencia con la media es uno, menos diez. El determinante de la covarianza es treinta por ciento diecisiete menos cincuenta y nueve al cuadrado, que da veintinueve. La distancia al cuadrado es ciento diecisiete más mil ciento ochenta más tres mil, entre veintinueve: ciento cuarenta y ocho punto dos. Su raíz es doce punto diecisiete. El término que domina es el cruzado, mil ciento ochenta: la temperatura sube un poco mientras la presión baja mucho, justo lo contrario de lo que dice la correlación.

**Presentador.** Pide que hagan la cuenta del término cruzado en papel: −2·59·1·(−10) = +1180. El signo es el corazón del ejemplo.

### E22 · Covarianza robusta: MCD

*Animación: 8.3 s · voz estimada: 36 s*

**Narración.** Sin etiquetas no sabemos a quién quitar. El estimador de determinante de covarianza mínimo, MCD, busca las h lecturas cuya nube es más compacta, la de menor determinante. Su algoritmo alterna pasos C: ajustar la media y la covarianza, ordenar todas las lecturas por su distancia de Mahalanobis y quedarse con las h más cercanas. Con h igual a ocho, el determinante baja de cuatrocientos cinco a veintiséis en un paso, y la lectura diez queda a once punto cinco. Es la misma lógica que el algoritmo de Lloyd en k-medias.

**Presentador.** Señala que el paso C descartó también la lectura 1, que es normal: MCD sacrifica algunos casos para proteger la estimación. En scikit-learn: MinCovDet y EllipticEnvelope.

### E23 · Evaluar con pocas etiquetas

*Animación: 4.3 s · voz estimada: 31 s*

**Narración.** ¿Cómo sabemos si el detector funciona? Supongamos, como en el ejemplo de Ng, que tenemos diez mil motores buenos y veinte defectuosos. Entrenamos con seis mil buenos, sólo para ajustar p de x. En validación usamos dos mil buenos y diez defectuosos para elegir épsilon y los rasgos. Y reservamos otros dos mil buenos y diez defectuosos para estimar el desempeño final. Las pocas anomalías etiquetadas no se usan para ajustar: sólo para elegir y para medir.

**Presentador.** Advierte el error común: reutilizar los mismos 4000 motores para validación y prueba. Así el desempeño reportado es optimista.

### E24 · La exactitud engaña

*Animación: 8.6 s · voz estimada: 40 s*

**Narración.** Un detector que dice «todo es normal» tiene una exactitud de noventa y nueve punto cinco por ciento en validación, sin detectar un solo motor defectuoso. Por eso se usan la precisión, la exhaustividad y F uno. En este ejemplo ilustrativo, un umbral produce doce alertas, ocho verdaderas: la precisión es cero punto sesenta y siete, la exhaustividad cero punto ocho y F uno cero punto setenta y tres. Elegimos el épsilon que maximice F uno en validación. Si el detector sólo ordena, conviene la precisión en los primeros N y el área bajo la curva de precisión y exhaustividad.

**Presentador.** La matriz es ilustrativa, no sale de datos reales. Pregunta qué umbral pondrían si el equipo sólo puede revisar 50 alertas al día.

### E25 · Elegir rasgos

*Animación: 6.2 s · voz estimada: 27 s*

**Narración.** Dos consejos para los rasgos. Si un rasgo no es gaussiano, transfórmalo: un logaritmo, una raíz cuadrada o cúbica suelen volverlo más simétrico. Y haz análisis de errores: si una anomalía conocida obtiene probabilidad alta, pregúntate qué la distingue y crea un rasgo que lo capture. En el centro de datos, una máquina atascada tiene CPU alta y tráfico de red bajo; el cociente entre ambos la delata.

**Presentador.** Conecta con E18: crear x5 es la forma manual de capturar la correlación que la multivariada captura sola.

### E26 · Dos grupos y un punto

*Animación: 6.0 s · voz estimada: 20 s*

**Narración.** Mahalanobis supone una sola nube elíptica. ¿Qué pasa con grupos de densidades distintas? Consideremos siete valores en una recta: un grupo denso, cero, cero punto dos y cero punto cuatro; un grupo disperso, cinco, siete y nueve; y un punto p en uno punto cuatro. ¿Cuál es el punto más raro?

**Presentador.** Vota a mano alzada: 9, 5 o p. Anota el resultado; lo retomamos al ver LOF.

### E27 · Distancia al k-ésimo vecino

*Animación: 6.2 s · voz estimada: 29 s*

**Narración.** Una primera medida es la distancia al k-ésimo vecino: lejos de todos, raro. Con k igual a dos, el punto p está a uno punto dos de su segundo vecino; el nueve, a cuatro. En la tabla, los más raros son nueve, cinco y siete, y p queda cuarto. Pero cinco, siete y nueve forman un grupo normal, sólo que disperso. La distancia usa una escala global y confunde dispersión con rareza.

**Presentador.** Pregunta si están de acuerdo con el ranking. Normalmente no: esa incomodidad motiva LOF.

### E28 · La idea local

*Animación: 4.8 s · voz estimada: 22 s*

**Narración.** En el vecindario de p, los puntos están a cero punto dos unos de otros, y p está a uno de su vecino más cercano. Es raro para su zona, no para todo el conjunto. La idea del factor de anomalía local, LOF, es comparar la densidad de cada punto con la de sus vecinos.

**Presentador.** Dibuja en el pizarrón la analogía: una casa a 1 km del pueblo es rara; una casa a 1 km de la siguiente en el campo, no.

### E29 · Distancia de alcanzabilidad

*Animación: 5.8 s · voz estimada: 36 s*

**Narración.** Primer paso de LOF: la distancia de alcanzabilidad de p a un vecino o es el máximo entre la distancia k de o y la distancia de p a o. Para p y sus dos vecinos: hasta cero punto cuatro es el máximo de cero punto cuatro y uno, que es uno; hasta cero punto dos es el máximo de cero punto dos y uno punto dos, que es uno punto dos. Usar la distancia k de o suaviza: los puntos muy cercanos a o reciben la misma alcanzabilidad.

**Presentador.** Es la misma idea que en OPTICS. Que calculen ellos el segundo máximo antes de mostrarlo.

### E30 · Densidad local

*Animación: 5.8 s · voz estimada: 27 s*

**Narración.** Segundo paso: la densidad local de alcanzabilidad es el inverso de la alcanzabilidad promedio. Para p: uno entre el promedio de uno y uno punto dos, que da cero punto novecientos nueve. Para el cero, con vecinos a cero punto dos y cero punto cuatro, la densidad es tres punto treinta y tres. En la tabla ves todas: el grupo denso tiene densidades altas y el disperso, bajas.

**Presentador.** Haz notar que las densidades bajas del grupo disperso no lo vuelven anómalo todavía: falta compararlas con las de sus vecinos.

### E31 · Factor LOF

*Animación: 6.8 s · voz estimada: 30 s*

**Narración.** Tercer paso: el LOF es el promedio de las densidades de los vecinos dividido entre la densidad propia. Para p: tres punto treinta y tres más dos punto cinco, entre dos, sobre cero punto novecientos nueve, da tres punto veintiuno. Un LOF cercano a uno significa tan denso como mis vecinos: normal, sea cual sea la densidad de la zona. Ahora p es, con diferencia, el más anómalo, y el grupo disperso queda cerca de uno.

**Presentador.** Compara con la votación de E26. Valores entre 1.5 y 2 suelen considerarse sospechosos, pero el umbral depende de los datos; k entre 10 y 50 es habitual en la práctica.

### E32 · Isolation Forest: aislar

*Animación: 5.8 s · voz estimada: 28 s*

**Narración.** Isolation Forest parte de otra observación: las anomalías son pocas y diferentes, así que son fáciles de aislar. Un árbol de aislamiento corta al azar, con un punto uniforme entre el mínimo y el máximo. Para que el nueve quede solo en el primer corte, el corte debe caer entre siete y nueve: probabilidad dos novenos, cerca de cero punto veintidós. En este árbol, el nueve quedó aislado a profundidad uno.

**Presentador.** Pregunta qué punto creen que costará más aislar. Deja que justifiquen con la densidad.

### E33 · Aislar lo denso cuesta más

*Animación: 9.6 s · voz estimada: 24 s*

**Narración.** Aislar el cero punto dos, en cambio, requiere cortes muy precisos. En este árbol fueron cuatro: el primero deja el grupo denso y a p, el segundo separa a p, el tercero separa al cero punto cuatro y el cuarto separa al cero. Repetimos con muchos árboles al azar y promediamos la profundidad a la que se aísla cada punto.

**Presentador.** Los cortes de este árbol son un ejemplo concreto; otro árbol daría otros. Lo que importa es el promedio.

### E34 · Puntuación de Isolation Forest

*Animación: 8.8 s · voz estimada: 48 s*

**Narración.** La profundidad promedio se normaliza con c de n, la longitud promedio de una búsqueda fallida en un árbol binario: para siete puntos vale tres punto cero dos, y para la submuestra habitual de doscientos cincuenta y seis, diez punto veinticuatro. La puntuación es dos elevado a menos la profundidad promedio sobre c de n. Cerca de uno es anómalo; debajo de cero punto cinco, normal. Con veinte mil árboles simulados, el nueve obtiene cero punto sesenta y uno, el más alto. El punto p, cero punto cincuenta y uno, apenas se distingue del grupo disperso. Isolation Forest es más bien global, como la distancia a los vecinos; a cambio no calcula distancias y su costo crece linealmente con n.

**Presentador.** Cierra el contraste: LOF ve lo local, Isolation Forest y k vecinos ven lo global. En 2D sus contornos son rectangulares porque corta en paralelo a los ejes.

### E35 · Una serie de tiempo

*Animación: 6.8 s · voz estimada: 21 s*

**Narración.** Último escenario: series de tiempo. Esta es una semana de tráfico de un sitio, en miles de visitas por hora. Seis días de historia y el séptimo, sombreado, que queremos vigilar. Cada día tiene el mismo ciclo: poco tráfico de madrugada y mucho por la tarde. ¿Dónde están las anomalías del día siete?

**Presentador.** Deja diez segundos para que señalen. Casi todos ven el pico; pocos notan la madrugada del día 7.

### E36 · La vista global

*Animación: 4.8 s · voz estimada: 31 s*

**Narración.** Si tratamos todas las horas como una sola bolsa de números, la media más tres desviaciones da noventa y cinco punto siete. El pico de las trece horas, con cien, queda por encima: z de tres punto veintitrés, detectado. Pero a las tres de la mañana hubo cincuenta y dos mil visitas, y su z global es cero punto sesenta y tres. Para la vista global es normal: es el nivel típico de mediodía. Es una anomalía contextual.

**Presentador.** Vuelve a E07: el contexto aquí es la hora del día. La vista global equivale a ignorar el tiempo.

### E37 · ¿Qué se espera a esta hora?

*Animación: 8.0 s · voz estimada: 27 s*

**Narración.** La solución es comparar cada hora con lo que se espera a esa hora. Una línea base sencilla es la mediana del mismo horario en los seis días anteriores: la curva punteada. Luego calculamos el residuo, lo observado menos lo esperado. A las tres de la mañana se esperaban doce punto nueve y se observaron cincuenta y dos. A las trece horas, sesenta punto dos contra cien.

**Presentador.** La mediana hace robusta la línea base frente a un día raro del historial. Cualquier pronóstico sirve como valor esperado.

### E38 · Residuos

*Animación: 7.4 s · voz estimada: 35 s*

**Narración.** Al residuo le aplicamos la puntuación robusta: lo dividimos entre sigma gorro, que estimamos como uno punto cuatro ocho dos seis por la desviación absoluta mediana de los residuos del historial; aquí da uno punto ochenta y cinco. Alertamos si el valor absoluto pasa de tres punto cinco. Ahora las tres de la mañana y las trece horas destacan con puntuaciones de veintiuno. Pero mira las barras naranjas de las diecisiete a las veintidós horas: todas entre uno punto nueve y dos punto cuatro. Ninguna dispara una alerta.

**Presentador.** Pregunta si esas barras naranjas son preocupantes. Que noten que todas tienen el mismo signo.

### E39 · Anomalía colectiva

*Animación: 10.2 s · voz estimada: 31 s*

**Narración.** Para lo colectivo usamos ventanas. Promediamos los residuos de las últimas seis horas, excluyendo las puntuales ya marcadas. El promedio tiene menos ruido: si los residuos son independientes, su desviación es sigma entre raíz de seis, cero punto setenta y seis. Deslizamos la ventana. Mientras cubre horas normales, la puntuación es cercana a cero. Al llegar a las diecisiete a veintidós horas, sube a cinco punto cuatro: seis desvíos pequeños del mismo signo forman una anomalía colectiva.

**Presentador.** El supuesto de independencia es una simplificación: con residuos autocorrelacionados conviene estimar la escala de la ventana con el historial.

### E40 · Ventanas como vectores

*Animación: 8.2 s · voz estimada: 33 s*

**Narración.** Una ventana de seis horas es un vector de seis números. Así, cualquier detector de esta clase, Mahalanobis, LOF o Isolation Forest, puede aplicarse a series de tiempo. Cuatro recomendaciones prácticas. El valor esperado puede venir de cualquier pronóstico: media móvil, modelo estacional, ARIMA o una red. Valida en el tiempo: ajusta con el pasado y evalúa con el futuro, sin barajar. Lo normal deriva, así que reajusta la línea base y el umbral. Y agrupa alertas consecutivas en un solo evento.

**Presentador.** Barajar una serie mete información del futuro en el entrenamiento: es el error más común en proyectos de series.

### E41 · Guía de elección

*Animación: 5.6 s · voz estimada: 35 s*

**Narración.** Recapitulemos qué detector usar. Para una variable y una explicación sencilla, la z robusta o las cercas de Tukey. Para pocas variables con una nube elíptica, Mahalanobis robusta. Para grupos de densidades distintas, LOF u HDBSCAN. Para muchos casos o muchas variables, Isolation Forest, cuyo costo crece linealmente. Si sólo tienes datos normales de referencia, detección de novedades. Y para series de tiempo, residuos de un pronóstico más ventanas. En la práctica conviene combinar detectores y revisar a mano: una anomalía es una hipótesis que un experto confirma.

**Presentador.** Pide que relacionen cada fila con un estado de la clase. La columna de costo completa la mención a la complejidad de E10.

### E42 · Ejercicio

*Animación: 5.5 s · voz estimada: 28 s*

**Narración.** Ahora tú. Con la referencia limpia de las nueve lecturas buenas, la media es sesenta y ocho, ciento treinta y seis, y conoces la inversa de la covarianza. Llegan dos lecturas: A, setenta y dos grados y ciento cincuenta kilopascales; B, sesenta y cinco grados y ciento treinta. Calcula la distancia de Mahalanobis de cada una. ¿Cuál es anómala? ¿La detectaría una puntuación z por variable? Pausa y resuélvelo.

**Presentador.** Da tres minutos en papel. Sugiere seguir la plantilla de E21: delta, tres términos, entre 29.

### E43 · Solución

*Animación: 6.2 s · voz estimada: 43 s*

**Narración.** Para A, la diferencia es cuatro, catorce. Los tres términos son mil ochocientos setenta y dos, menos seis mil seiscientos ocho y cinco mil ochocientos ochenta; suman mil ciento cuarenta y cuatro, que entre veintinueve da treinta y nueve punto cuatro. La distancia es seis punto veintiocho: anómala. Para B, la diferencia es menos tres, menos seis, la distancia al cuadrado es nueve entre veintinueve y la distancia cero punto cincuenta y seis: normal. Por variable, A tiene z de cero punto setenta y tres y uno punto veintinueve: ninguna regla univariada la ve. A setenta y dos grados se esperan unos ciento cuarenta y cuatro kilopascales.

**Presentador.** Destaca que en B el término cruzado es negativo: B sigue la correlación. En A, la presión está por encima de lo que dicta la temperatura.

### E44 · Cierre

*Animación: 5.0 s · voz estimada: 36 s*

**Narración.** Lo esencial. Una anomalía parece venir de otro mecanismo y puede ser puntual, contextual o colectiva. Con una densidad, marcamos p de x menor que épsilon, y la gaussiana multivariada ve correlaciones. Mahalanobis sufre enmascaramiento, que se corrige con MCD. La distancia a los vecinos e Isolation Forest son globales; LOF es local. Evaluamos con precisión, exhaustividad y F uno, nunca con exactitud. Y en series de tiempo, comparamos con lo esperado a esa hora y usamos ventanas para lo colectivo. ¿Raro respecto a qué? Cada detector responde distinto. Gracias.

**Presentador.** Cierra con la pregunta guía. Tarea sugerida: el laboratorio interactivo del capítulo de detección de anomalías del libro.
