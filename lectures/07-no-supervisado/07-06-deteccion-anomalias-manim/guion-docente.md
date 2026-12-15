# Guion docente · Detección de anomalías

`narracion.json` es la fuente de la narración y de las notas del presentador
(tecla `S` en el HTML). El [guion de grabación](guion-youtube.md) se genera con
`sincronizar_guion.py` a partir del render final.

## Uso en clase (una sesión, unos 60 minutos con participación)

| Estados | Actividad | Minutos |
|---|---|---:|
| 01–06 | Definir «raro»; motores de avión; densidad y ε | 8 |
| 07–10 | Tipos, escenarios, anomalías contra clasificación y **por qué es difícil** | 7 |
| 11–12 | **Predecir** si una z detecta la lectura 10 | 5 |
| 13–18 | Gaussiana por variable, el producto falla, gaussiana multivariada | 10 |
| 19–22 | Mahalanobis, enmascaramiento, cálculo a mano y MCD | 9 |
| 23–25 | Separar entrenamiento/validación/prueba; F1; rasgos | 6 |
| 26–31 | **Votar** el punto más raro; vecinos contra LOF | 7 |
| 32–34 | Isolation Forest: cortes, profundidad y puntuación | 4 |
| 35–40 | Serie de tiempo: global, contexto, residuo, ventana | 8 |
| 41–44 | Guía, ejercicio en papel (3 min), solución y cierre | 6 |

Pausas de predicción: E11 (¿la detecta una z?), E19 (¿por qué duda el detector?),
E26 (¿cuál es el más raro?), E32 (¿cuál cuesta más aislar?), E35 (¿dónde están
las anomalías?) y E42 (ejercicio).

## Supuestos que deben decirse

- E13–E17 entrenan con las nueve lecturas buenas (escenario semisupervisado,
  como los motores de Ng); E19 vuelve al caso sin etiquetas. Las varianzas
  usan divisor $m-1$, como el libro.
- E19: el umbral χ² supone datos aproximadamente normales; con diez datos es
  sólo una aproximación.
- E24: la matriz de confusión es **ilustrativa**, no sale de datos reales.
- E33: los cortes son de un árbol concreto; la tabla de E34 promedia 20 000
  árboles simulados (`validar_calculos.py` la vuelve a simular).
- E37–E39: la serie es sintética (seis días con semilla fija y residuos del
  día 7 fijados a mano). $\hat\sigma$ se estima comparando cada día del
  historial con la mediana de los otros cinco; la ventana supone residuos
  independientes ($\hat\sigma/\sqrt{w}$) y excluye las alertas puntuales.

## Respuestas del ejercicio (E42–E43)

- A = (72, 150): $\delta = (4, 14)$, $d_M^2 = 1144/29 = 39.4$, $d_M = 6.28 > 2.72$:
  anómala. Sus z con la referencia son 0.73 y 1.29: ninguna regla univariada
  la marca. A 72 °C se esperan unos 144 kPa.
- B = (65, 130): $\delta = (-3, -6)$, $d_M^2 = 9/29 = 0.31$, $d_M = 0.56$: normal.

## Origen del contenido

- Capítulo del libro `unidades/clustering/7-6-deteccion-anomalias.qmd`:
  sensor, z y Tukey, Mahalanobis, enmascaramiento, MCD, LOF, Isolation Forest,
  evaluación y guía de elección (mismos números).
- Diapositivas *Anomaly detection* del curso de aprendizaje automático de
  Andrew Ng: motores de avión, estimar $p(\mathbf{x})$ y comparar con ε,
  aplicaciones, gaussiana por variable y modelo de producto, división
  6000/2000/2000 con 10 + 10 anómalos, F1, anomalías contra aprendizaje
  supervisado, rasgos no gaussianos y análisis de errores, gaussiana
  multivariada y su relación con el modelo de producto.
- Añadidos de esta clase: por qué la tarea es difícil (E10, con su costo de
  cómputo en E18 y E41) y detección en series de tiempo (E35–E40).
