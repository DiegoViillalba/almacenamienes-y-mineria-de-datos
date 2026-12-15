# Guion docente · Introducción a los clasificadores

La edición compilada (`IntroClasificadores`) es la de grabación, con el mismo
sistema que «Clasificadores lineales»: el [guion completo](guion-youtube.md)
contiene la narración de sus 54 estados, las notas del presentador y los tiempos
referidos al MP4 sin voz. `narracion.json` es la fuente compartida con las notas
del HTML (tecla `S`); `sincronizar_guion.py` verifica su correspondencia con el
render. Cada entrada conserva además la pauta de aula con minutos (`aula`).

**Fuente conceptual:** `unidades/clasificadores/6-0-introduccion-clasificacion.qmd`
(los diez clientes, el corte, 1-NN y 3-NN, los clientes de prueba A–E) y
`6-0b-vecinos-cercanos.qmd` (escalamiento). Las métricas se profundizan en
`6-2-metricas_clasificacion.qmd` y la regresión logística en
`capitulo_regresion_logistica.qmd`. Todos los números salen de `sections/data.py`
(`python -m sections.data`) y se contrastan en `validar_calculos.py`.

## Idea que recorre la clase

> Clasificar es partir el espacio de atributos en regiones. Hay muchas
> maneras de partirlo —un corte, los vecinos, una recta inclinada— y la
> matriz de confusión, medida en clientes que el modelo **no vio**, dice cuál
> se equivoca menos y **cómo** se equivoca.

Positivo = **no paga**, la alarma que el banco quiere encender.

## Objetivos verificables

1. Distinguir atributos `x`, etiqueta `y` y predicción `ŷ`, y explicar qué es
   una frontera de decisión.
2. Construir una matriz de confusión y calcular exactitud, precisión y
   sensibilidad, explicando qué pregunta responde cada una.
3. Clasificar un caso a mano con k-NN y explicar el efecto de k y de las
   unidades; leer la distancia como un cono.
4. Interpretar una regresión logística: puntaje como plano, sigmoide como
   lámina doblada, umbral, pesos y entrenamiento como bajar por un paisaje.
5. Comparar dos clasificadores en datos de prueba y argumentar cuál conviene
   según el costo de cada error.

## Uso en clase (60 minutos, con participación)

| Estados | Actividad | Minutos | Evidencia de aprendizaje |
|---|---|---:|---|
| 01–04 | Portada, objetivos y la paradoja del 97 % | 4 | Predicen qué hace el modelo con los impagos. |
| 05–10 | Tabla → puntos; cliente nuevo; referencia 6/10; barrido del corte; `ŷ = f(x)` | 7 | Votan por el cliente nuevo; gritan «¡alto!» cerca de 44. |
| 11–16 | Dos errores; clientes que viajan a la matriz; diagonal, columna y fila | 8 | Predicen la celda del cliente 6 (FP). |
| 17–20 | Mover el corte 37.5 → 44 → 51.5 → 59 | 4 | Predicen qué barra baja. |
| 21–24 | Cliente B; círculo; lupa con Pitágoras | 5 | Calculan √20 ≈ 4.47. |
| **25–26** | **Cono de distancia (3D) y su corte horizontal** | 3 | Dicen qué forma tendrá la superficie; cuentan los tallos bajo el corte. |
| 27–31 | Votación 3-NN; algoritmo; regiones k = 1, 3, 9 | 6 | Predicen qué pasa con la isla del 6. |
| 32–37 | Unidades; estandarizar; tu turno con C; entrenamiento contra prueba | 7 | 10, 5, 6 → «paga» (falla); 1-NN 1.00 vs 0.60. |
| 38–41 | Recta inclinada; puntaje con signo; sigmoide | 5 | Señalan el «no paga» más seguro (8) y el más dudoso (10). |
| **42–44** | **Puntaje como plano 3D; la sigmoide lo dobla; bandas** | 4 | Explican por qué la frontera es donde el plano cruza el piso. |
| **45–48** | Multas −log p; **paisaje 3D de la log-loss**; objetivos distintos; pesos | 5 | Explican por qué 6 y 10 conservan multa. |
| 49–54 | Prueba A–E; matrices; umbral 0.2; ejercicio; resumen | 7 | Resuelven el ejercicio; argumentan qué error cuesta más. |

En los estados 3D conviene detenerse: pedir la predicción **antes** de que gire
la cámara (¿qué forma tendrá la superficie?) y señalar después la conexión con la
vista plana (el corte del cono es el círculo; el cruce del plano con el piso es la
frontera; las curvas de nivel de la lámina son las bandas).

### Si el tiempo apremia

- Saltar E15–E16 (recorrer sólo la exactitud y regresar al decir «sensibilidad»).
- Recorrer sólo los cortes 44 y 59 (E18, E20).
- Omitir k = 9 (E31) y mencionarlo verbalmente.
- Omitir el paisaje (E46): el estado anterior ya muestra la multa bajando.

### Material adicional de la edición de aula

`IntroClasificadoresClase` conserva la ruta, tres decisiones cotidianas, F1, la
paradoja del 97 % en su versión de aula, el ejercicio de fraude, la formalización
con momios y el límite XOR. Comparte los estados 3D; no se recompiló en esta
entrega. Sus notas son el campo `aula` de `narracion.json`.

## Cálculos de referencia

### Regla de un corte (deuda > t ⇒ no paga)

| t | errores | quiénes |
|---:|---:|---|
| 22.5 | 5 | 2, 3, 4, 5, 6 |
| 32.5 | 3 | 4, 5, 6 |
| 37.5 | 2 | 5, 6 |
| **44.0** | **1** | **6** |
| 51.5 | 2 | 6, 10 |
| 59.0 | 2 | 7, 10 |

### Matrices al mover el corte (entrenamiento, positivo = no paga)

| t | TP | FN | FP | TN | exactitud | precisión | sensibilidad |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 37.5 | 4 | 0 | 2 | 4 | 0.80 | 0.67 | 1.00 |
| 44.0 | 4 | 0 | 1 | 5 | 0.90 | 0.80 | 1.00 |
| 51.5 | 3 | 1 | 1 | 5 | 0.80 | 0.75 | 0.75 |
| 59.0 | 2 | 2 | 0 | 6 | 0.80 | 1.00 | 0.50 |

F1 en t = 44: 2(0.80)(1.00)/1.80 ≈ 0.89.

**Tu turno (fraude):** TP 8, FN 2, FP 4, TN 86 → exactitud 0.94, precisión
8/12 ≈ 0.67, sensibilidad 0.80.

### k-NN

- Cliente B (31, 60): 6 a 2.24 (paga), 9 a 4.47, 8 a 9.00 (no pagan) →
  1-NN «paga», 3-NN «no paga».
- Deuda como proporción: vecinos de B pasan a 6, 3, 10 → 3-NN «paga».
- Cliente C (26, 45): 10 a 3.61 (no paga), 5 a 12.08, 6 a 13.60 (pagan) →
  3-NN «paga»; en realidad no pagó.
- Exactitud: k = 1 → 1.00 / 0.60 (entrenamiento / prueba); k = 3 → 0.90 /
  0.60; k = 9 → 0.60 / 0.60.

### Regresión logística (ajustada por máxima verosimilitud)

z = −7.57 − 0.073·ingreso + 0.188·deuda; frontera deuda ≈ 40.2 + 0.39·ingreso.

| cliente | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| z | −5.27 | −3.76 | −5.21 | −3.76 | −1.14 | 1.15 | 1.90 | 2.11 | 1.54 | −0.59 |
| p(no paga) | 0.01 | 0.02 | 0.01 | 0.02 | 0.24 | 0.76 | 0.87 | 0.89 | 0.82 | 0.36 |

Exactitud de entrenamiento 0.80 (fallan 6 y 10); log-loss 0.324.

**Descenso de gradiente (E45–E46).** Con el intercepto estandarizado fijo en su
óptimo, la log-loss baja 0.777 → 0.656 → 0.568 → 0.457 → 0.381 → 0.338 → 0.324
(paso 1.0; cada punto agrupa 1, 1, 2, 3, 6 y 30 pasos). La recta inicial es casi
vertical: z = 2.89 − 0.186·ingreso + 0.014·deuda. Momios:
e^0.188 ≈ 1.21 por punto de deuda; e^−0.073 ≈ 0.93 por mil de ingreso.

### Prueba (A–E)

| cliente | real | 3-NN | p logística | logística |
|---|---|---|---:|---|
| A (18, 35) | paga | paga ✓ | 0.09 | paga ✓ |
| B (31, 60) | no paga | no paga ✓ | 0.81 | no paga ✓ |
| C (26, 45) | no paga | paga ✗ | 0.27 | paga ✗ |
| D (36, 30) | paga | paga ✓ | 0.01 | paga ✓ |
| E (40, 50) | paga | no paga ✗ | 0.25 | paga ✓ |

- 3-NN: TP 1, FN 1, FP 1, TN 2 → 0.60 / 0.50 / 0.50.
- Logística (0.5): TP 1, FN 1, FP 0, TN 3 → 0.80 / 1.00 / 0.50.
- Logística (0.2): TP 2, FN 0, FP 1, TN 2 → 0.80 / 0.67 / 1.00.

### Ejercicio final: cliente (20, 50)

(a) Vecinos 10 (8.25), 7 (9.43), 8 (10.20): tres «no paga» → no paga.
(b) Con el modelo simplificado, z = −8 − 0.10·20 + 0.25·50 = 2.5 → p ≈ 0.92 → no paga.
(c) Si pagó, ambos cometen un **falso positivo**.

## Errores frecuentes que conviene anticipar

- **«Positivo» = bueno.** Aquí positivo es «no paga»: la clase que se quiere
  detectar. Repetirlo cada vez que se nombre una celda.
- **Confundir precisión con sensibilidad.** Precisión: columna (lo que dijo el
  modelo); sensibilidad: fila (lo que pasó en realidad).
- **Creer que entrenamiento perfecto es buen modelo.** 1-NN acierta 10/10 en
  entrenamiento y 3/5 en prueba.
- **Medir distancias con unidades distintas.** La variable de mayor escala
  domina; estandarizar antes de k-NN.
- **Leer la salida de la logística como clase.** Es una probabilidad; la clase
  depende del umbral, que se elige según el costo de los errores.
- **Sacar conclusiones con cinco casos de prueba.** Un solo cliente cambia la
  exactitud en 0.20; en la práctica se usa validación cruzada.

## Ticket de salida

Da un ejemplo donde un falso negativo cueste más que un falso positivo. ¿Qué
métrica vigilarías y hacia dónde moverías el umbral? (Respuesta esperada:
p. ej., detección de una enfermedad o de fraude; vigilar la sensibilidad y
bajar el umbral.)
