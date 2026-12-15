# Guion docente · Clasificadores lineales

La edición compilada es la de grabación. El [guion completo](guion-youtube.md)
contiene la narración de sus 142 estados, organizados en tres videos, las notas del presentador y los tiempos
referidos al MP4 sin voz. `narracion.json` es la fuente compartida con las notas
del HTML; `sincronizar_guion.py` verifica su correspondencia con el render.

## Uso en clase (un video por sesión, con participación)

| Estados | Actividad | Minutos sugeridos |
|---|---|---:|
| 01–13 | Predecir una recta; leer w y b; seguir el perceptrón | 12 |
| 14–23 | Distinguir pérdida esperada y empírica; por qué el 0–1 no se optimiza | 10 |
| 24–40 | Verificar sumas y derivación matricial; verosimilitud; efecto de lejanos | 20 |
| 41–45 | Proponer dirección y distinguirla del umbral de Fisher | 7 |
| 46–48 | Resumen del video 1; portada y objetivos del video 2 | 3 |
| 49–58 | Sigmoide, su simetría y la pérdida logística con y=±1 | 12 |
| 59–67 | **Predecir cuántos pasos necesita cada pérdida desde cada inicio** | 15 |
| 68–80 | Paisaje 2D, ruido de mini-lotes, derivar el gradiente, trampa separable, log-odds | 18 |
| 81–93 | Bisagra, margen y SVM: ¿qué cambia al ensanchar el margen? | 18 |
| 94–99 | Elegir pérdida y regularizador; ¿cuándo L1 anula un peso? | 10 |
| 100–102 | Resumen del video 2; portada y objetivos del video 3 | 3 |
| 103–108 | Derivar niveles de p y reconocer empates activos de softmax | 7 |
| 109–124 | Softmax, entropía cruzada, multiclase y trucos numéricos | 18 |
| 125–136 | Regresar desde φ; verificar el producto kernel | 10 |
| 137–142 | Resolver P, Q y R y recuperar el criterio de elección | 6 |

La serie está pensada en tres videos: «Fronteras de decisión, perceptrón y mínimos
cuadrados» (01–46), «Regresión logística, descenso de gradiente y SVM» (47–100) y
«Clasificación multiclase, softmax y kernels» (101–142). Funcionan como sesiones de
aula (los alumnos ven el video antes y la clase se dedica a discutir) o como una
clase completa en tres tiempos.

En el aula puede dejarse más tiempo en E27, E39, E65–E66 (parábola contra sigmoide) y E138. Para grabar, invitar a
pausar el video y continuar tras unos segundos. Conservar todos los supuestos
de E09, E30, E45, E70, E78, E135, E67 y E88: no son ampliaciones prescindibles.

## Respuestas del ejercicio

Con w=(2,−1), b=−3: P=(3,1) da z=2 y p≈0.88; Q=(1,2) da z=−3 y p≈0.05;
R=(2,1) da z=0 y p=0.5. El último está sobre la frontera y requiere una
convención binaria de desempate. Duplicar w y b conserva la frontera y hace más
extremas las probabilidades de P y Q; R permanece en 0.5.

## Aclaraciones que conviene anticipar

- Convexidad sola no garantiza existencia ni unicidad del óptimo logístico.
- MCO usa una inversa sólo con rango completo; resolver numéricamente con QR/SVD.
- Fisher define una dirección; el umbral medio supone previas y costos iguales.
- Softmax tiene porciones activas de hiperplanos, no un único hiperplano global.
- RBF es no lineal en los atributos originales; especificar el espacio al decir lineal.
- El ejemplo RBF es kernel ridge sin intercepto, no una SVM entrenada ni probabilidades.
- Parábola contra sigmoide: η=1/curvatura sólo anula el error en la parábola. Los
  12/15/36 pasos de la logística son de este ejemplo (η=1/L_máx, tolerancia 0.02);
  Newton puro desde w₀=4 se dispara.
- El plano de los pesos de la SVM usa un ejemplo sin sesgo (sólo para poder dibujarlo).
- La regularización L1/L2 se ilustra con una pérdida cuadrática; en general el efecto depende de la forma.
- Los aciertos son de entrenamiento; no justifican una recomendación de generalización.

La [revisión editorial](revision-youtube.md) detalla los cambios y sus fuentes.
