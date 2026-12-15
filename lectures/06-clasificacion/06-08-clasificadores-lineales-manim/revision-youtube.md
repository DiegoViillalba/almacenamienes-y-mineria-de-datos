# Revisión y storyboard para YouTube

Edición española, 20 de noviembre de 2026; ampliada el 23 de noviembre de 2026
con el contenido y la línea argumental de la clase de referencia *Linear
Classifiers* (lec03). Clase específica 06-08; la introducción 06-01 se consulta
como referencia visual y no se modifica.

## Ampliación del 23 de noviembre de 2026 (135 estados)

Se añadieron 70 estados a los 65 anteriores, sin reescribir los existentes
(salvo la agenda, la tabla comparativa y el cierre, que ahora incluyen SVM,
pérdida y regularización). Hilo: marco de pérdida empírica (14–23) →
MCO con matrices y verosimilitud (32–38) → sigmoide, pérdida
logística, descenso de gradiente, **parábola contra sigmoide** (61–63),
SGD y log-odds (51–55, 58–60, 67–76) → perceptrón como
pérdida y SVM (77–89) → receta general y regularización (90–95) →
softmax, entropía cruzada, multiclase y trucos numéricos (102–117).
La tabla de cobertura tema por tema está en el README.

Decisiones de contenido:

- **Parábola contra sigmoide.** Un parámetro (la pendiente de los seis
  estudiantes centrados). MCO es una parábola de curvatura constante 5.83;
  con η = 1/curvatura, un paso cae en w* = 0.4 desde cualquier inicio. La
  logística tiene curvatura variable (cota 0.729); con η = 1/L_máx, el descenso
  tarda 12, 15 y 36 pasos desde w₀ = −3, 2 y 6 (a 0.02 del mínimo). Se
  itera de verdad en `data_extra.py`. Newton se menciona con su límite: desde
  w₀ = 2 converge en cuatro pasos, desde w₀ = 4 se dispara.
- **Mismos seis estudiantes.** Los ejemplos numéricos de pérdida 0–1, matrices,
  bisagra y pérdida logística reutilizan la recta de MCO y la logística
  ajustada; el promedio de la pérdida con y = ±1 (0.413) coincide con el de
  y ∈ {0, 1} y se verifica.
- **Plano de los pesos de la SVM.** Sin sesgo, sólo para poder dibujar en 2D las
  restricciones y el círculo que toca la región factible. El margen blando usa
  λ = 0.01 y λ = 4 en un ejemplo dado; en la práctica λ se elige por validación.
- **L1 y L2.** Se ilustran con una pérdida cuadrática (isótropa para L1, de
  forma cerrada); no se afirma que L1 anule pesos en general.
- **Softmax.** Los puntajes (−2.85, 0.86, 0.28) con tercera clase correcta
  conducen softmax, entropía cruzada (1.04) y bisagra multiclase (1.58); a
  partir de 1.86 la bisagra llega a 0 y la entropía cruzada no.

## Secuencia que se implementa

1. Pregunta concreta: si varias rectas aciertan, ¿cuál elegimos? Geometría antes de notación.
2. Separar, girar w y deslizar b; distancia con signo; perceptrón con tres correcciones.
3. Los seis estudiantes: residuos → ajuste → cálculo manual → ecuaciones normales.
4. Contraejemplo: observaciones correctas y lejanas cambian MCO.
5. Fisher: proyección → giro → criterio → dirección → supuesto del umbral.
6. Logística: puntaje → sigmoide → pérdida individual → entrenamiento → optimización.
7. Existencia del óptimo y regularización; volver al contraejemplo sin prometer robustez general.
8. Niveles paralelos → proyección sobre w → tres variables → softmax y empates activos.
9. Dos cortes en una variable → elevar → volver; anillo; kernel numérico; RBF y su objetivo.
10. Comparación por criterios; ejercicio con tres revelaciones; cierre con transferencia.

Cada derivación se reparte en pausas con una sola operación nueva. Los puntos y
sus formas se conservan en las transformaciones. Las notas y el guion distinguen
predicción, animación y explicación del estado estable.

## Correcciones conceptuales

- Hiperplano con w distinto de cero; d+1 coeficientes con redundancia de escala.
- Infinitos separadores para esta muestra finita con margen estricto; no afirmar que casi todos los ángulos separan.
- MCO: inversa sólo con rango completo; en práctica resolver con QR/SVD.
- Fisher: S_W definida positiva; S_B = Δm Δmᵀ. La dirección no fija por sí sola el umbral.
  Punto medio con probabilidades previas y costos iguales; interpretación LDA con gaussianas y covarianza común.
- Logística: convexidad no garantiza unicidad ni existencia; rango completo y ausencia de separación completa/cuasi completa.
  Newton puede requerir amortiguación y gradiente una tasa adecuada; los conteos son de este ejemplo.
- Log-loss promedio con penalización λ||w||²/2 y λ=0.01 en el ejemplo separable de puntos lejanos.
  Menor influencia de puntos correctos muy confiados no implica resistencia general a atípicos.
- Softmax: los empates entre clases sólo forman frontera visible si superan a las demás; son porciones de hiperplanos.
- Kernel ridge: minimizar ||y−Kα||² + λ αᵀKα, sin intercepto en este ejemplo.
  Lineal en φ no significa frontera lineal en x ni que cualquier algoritmo acepte sustituir productos punto.
- Las cifras son de entrenamiento e ilustran criterios; no establecen cuál método generaliza mejor.

## Fuentes de contraste

Fuentes del libro: capítulos de clasificadores lineales, logística y SVM.
Además: [modelos lineales](https://scikit-learn.org/stable/modules/linear_model.html),
[LDA](https://scikit-learn.org/stable/modules/lda_qda.html) y
[kernel ridge](https://scikit-learn.org/stable/modules/kernel_ridge.html).
Estas fuentes apoyan la distinción entre objetivo, supuestos y forma de la frontera.

## Registro de validación (entrega del 20 de noviembre de 2026, 65 estados)

Entrega previa a la ampliación; el registro de la ampliación está al final.

- Tres iteraciones de prueba a 854 × 480 y 15 fps, seguidas de render completo
  a 1920 × 1080 y 30 fps. El pase editorial final reutilizó caché de Manim;
  no se reutilizó freeze del libro.
- 65 estados y 65 notas; guion de 4.220 palabras sincronizado con IDs E01–E65
  y los tiempos de los segmentos finales. Duración narrada propuesta: 36–42 min.
- MP4 H.264 de 319.18 s, sin pista de audio. FPS nominal 30; el promedio que
  reporta ffprobe es 30.002 por las marcas temporales de concatenación de Manim.
- HTML único de 29.781.698 bytes (unos 28.4 MiB), con los 65 segmentos idénticos
  al render, notas completas y sin referencias remotas en recursos HTML/CSS.
  `verificacion.json` conserva metadatos y SHA-256 de ambas entregas.
- Inspección de los 65 fotogramas finales y 63 muestras de 21 transiciones:
  giro y desplazamiento de fronteras, tres correcciones del perceptrón, MCO,
  llegada de lejanos, Fisher, sigmoide, entrenamiento, optimizadores, proyección,
  cubo, elevación, anillo y campanas RBF. Se repitió el pase de los estados
  modificados al cerrar la edición.
- Se corrigieron recortes de texto, rótulos superpuestos, una pausa redundante,
  curvas de nivel deformadas por recorte artificial, polígonos que se deformaban
  al interpolar vértices y un aumento transitorio de SSE. Ahora las fronteras y
  regiones se reconstruyen desde los coeficientes en cada fotograma; MCO se mueve
  directamente hacia el mínimo. Los marcadores permanecen sobre las regiones.
- Verificación independiente: MCO/SVD, logística/BFGS, actualizaciones del
  perceptrón, criterio de Fisher, fronteras activas de softmax, productos y
  sistema kernel ridge, y ejercicio. Compilación Python y `git diff --check`.
- En navegador local se comprobó avance, retroceso, vista general, reproducción
  y presencia de 65 notas en el DOM, sin errores de consola. El navegador
  integrado no mostró una ventana adicional con S: se verificó el texto
  incrustado; la ventana del presentador queda sin confirmar en ese navegador.
  El guion separado permite narrar sin depender de esa ventana.
- Galería actualizada y renderizada con `--to html --no-execute`. No se ejecutaron
  capítulos, no se actualizó freeze ni se regeneró el PDF del libro. No hubo push
  ni publicación. Se comprobaron por SHA-256 los cambios preexistentes ajenos;
  siguen intactos. La edición previa de la tarjeta 06-01 en la galería se conserva.

Evidencia local reproducible (ignorada por Git): `media/qa/fullhd/` contiene
fotogramas y hojas de contacto; `media/qa/transitions/` conserva muestras
intermedias y el pase de correcciones. El HTML y el MP4 contienen animaciones
sin voz: no constituyen un video narrado terminado.

## Registro de validación de la ampliación (23 de noviembre de 2026)

- Todas las cifras de los actos añadidos salen de `sections/data_extra.py` y se
  contrastan en `validar_calculos.py`: gradientes por diferencias finitas, la
  parábola de un paso y los 12/15/36 pasos de la logística, SVM duro y blando con
  un segundo optimizador (KKT en el plano de pesos), formas cerradas de L1/L2,
  gradiente de softmax y estabilidad numérica de sus trucos.
- Pruebas por acto a 854 × 480 y 15 fps (seis actos nuevos o tocados) y varias
  rondas de correcciones de composición: títulos que se envolvían, columnas que
  se salían del cuadro, rótulos superpuestos, curvas recortadas por la ventana,
  `$…$` dentro de etiquetas LaTeX, y un cuadro que mostraba el inicio de la
  logística fuera de la gráfica.
- Render completo a 1920 × 1080 y 30 fps: 135 estados, MP4 de 821.61 s sin audio,
  HTML de 71 318 096 bytes con los 135 videos idénticos al render y sin recursos
  remotos. Guion de 8 313 palabras sincronizado con E01–E135.
- Inspección de los fotogramas finales de los 70 estados nuevos en Full HD y de
  E02, E130 y E135. Las notas del HTML se contrastaron contra `narracion.json`.
- Sin freeze, sin PDF del libro, sin push. La prueba interactiva en navegador no
  se repitió en esta ampliación.

## Registro de la serie de tres videos (23 de noviembre de 2026)

- La clase se organiza como tres videos con título temático, pregunta guía,
  objetivos («Al terminar podrás…»), resumen y adelanto del siguiente. Títulos:
  «Clasificadores lineales (1/3): Fronteras de decisión, perceptrón y mínimos
  cuadrados», «(2/3): Regresión logística, descenso de gradiente y SVM» y
  «(3/3): Clasificación multiclase, softmax y kernels». Se editan en
  `sections/part_series.py`.
- Siete estados nuevos (142 en total). Ya existían pausas de predicción antes de
  los puntos lejanos (E39) y de los umbrales en una dimensión (E125), de modo que
  sólo se añadió una antes de comparar la parábola con la sigmoide (E64).
- Capítulos y descripciones de YouTube (borrador) generados por
  `sincronizar_guion.py` con tiempos estimados a 120 palabras por minuto; deben
  sustituirse por los tiempos reales tras grabar. Las lecturas sugeridas citan
  Bishop (PRML), Hastie–Tibshirani–Friedman (ESL) y las notas de Stanford CS231n a
  nivel de capítulo; conviene confirmar las secciones exactas antes de publicar.
- Render completo Full HD, HTML autónomo con 142 videos idénticos al render y
  guion sincronizado. Sin freeze, sin PDF, sin push; sin prueba interactiva en
  navegador.
