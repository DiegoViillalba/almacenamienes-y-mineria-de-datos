# Pauta para el aula · Árboles y bosques (dos sesiones)

Complementa [Árboles de decisión](../06-06-arboles-decision-manim/) (ID3, C4.5, CART) y
[Ensambles y XGBoost](../06-07-ensambles-xgboost-manim/). Aquí se sigue el hilo de la
lección 6 de CME 250 (Stanford): árboles de **regresión** antes que de clasificación, la
superficie en escalones, la búsqueda voraz, la poda con validación cruzada, la impureza,
bagging y bosques aleatorios; se agrega una introducción a XGBoost. Cada idea tiene una
animación, y las que viven en dos variables más una respuesta se muestran en 3D.

La narración completa está en [guion-youtube.md](guion-youtube.md); las notas del HTML
(tecla `S`) traen la narración y la indicación para el presentador de cada estado.

## Sesión 1 · Árboles (estados 01–33, ≈ 45 min con discusión)

| Min | Estados | Qué hacer | Números para el pizarrón |
|---|---|---|---|
| 0–4 | 01–03 | Objetivos; preguntar de qué lado del mapa van los árboles | CART en clasificación y regresión |
| 4–10 | 04–07 | Pedir la primera línea antes de revelarla; emparejar hojas y regiones | 5.14 (14) · 6.06 (12) · 6.69 (14); nuevo (7, 150) → 6.69 |
| 10–15 | 08–10 | Dejar subir la superficie en silencio; escribir las dos fórmulas | $f(X)=\sum_m c_m\mathbf 1(X\in R_m)$ |
| 15–24 | 11–15 | Predecir el mínimo del barrido; definir «voraz» | RSS 18.66 → 4.34 (años 4.5) contra 14.10 (hits 123.5) → 1.73 |
| 24–30 | 16–19 | Intentar cortar el molinete; votar un corte del XOR | 39 hojas: 0.107 contra 0.056; XOR: 0.5 → 0.5 → 0 |
| 30–37 | 20–23 | Relacionar $\alpha\lvert T\rvert$ con la regularización; leer la curva de CV | 3 hojas en [0.281, 2.61); CV: 5 hojas (0.109) |
| 37–45 | 24–33 | Votar A o B; calcular Gini de B a mano; predecir quién gana en cada mundo | Gini 0.375/0.333; entropía 0.811/0.689; No/No: 0.32 → 0.24; 88.1/86.0 y 78.7/94.3 % |

## Sesión 2 · Ensambles (estados 34–63, ≈ 50 min con discusión)

| Min | Estados | Qué hacer | Números |
|---|---|---|---|
| 0–8 | 34–39 | Sorteo con papelitos A–H; deducir $(1-1/n)^n$ | var 1.006 / 0.243 / 0.060; E D C H D C H A; fuera: B F G; 0.344 → 0.368 |
| 8–16 | 40–44 | Comparar una torre con el promedio; explicar OOB | 0.155 → 0.091 → 0.080 (árbol completo 0.107); OOB 0.110; jugador 5: 39 árboles, 5.354 |
| 16–26 | 45–50 | Derivar la varianza en el pizarrón; girar la superficie | $\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$; ρ 0.80 → 0.69; error 0.112 / 0.105 / 0.106 |
| 26–30 | 51–52 | Mapear hiperparámetros; MARS como desvío breve | `max_features`: ya no existe `'auto'` |
| 30–44 | 53–60 | Residuos que se encogen; Taylor; pesos a mano | RSS 18.66 → 9.90 → 5.61; $g$ = 6, 4, −1, −2, −7; −5 → −3.33; 3.33 → 2.5; ganancia 29.17 |
| 44–50 | 61–63 | Tabla comparativa, ejercicio y ticket de salida | Gini 0.5 → 0.278; varianza 1.256 (piso 1.2); $w$ = 1.5 (2 sin λ) |

## Errores frecuentes que conviene anticipar

- Creer que el segundo corte cruza todo el plano (estado 06): sólo vive en su región.
- Pensar que el error de entrenamiento sirve para elegir α (estado 22): siempre prefiere
  el árbol más grande.
- Confundir «la clase no cambia» con «el corte no sirve» (estado 30).
- Suponer que más árboles en bagging sobreajustan (estado 50); en boosting sí puede pasar.
- Leer la importancia de variables como causalidad (estado 44).
- Olvidar que el sorteo del bosque es por corte, no por árbol (estado 48).

## Ticket de salida

¿Por qué un bosque aleatorio puede mejorar al bagging aunque cada uno de sus árboles sea
peor? Respuesta esperada: baja la correlación ρ entre árboles y con ella el piso
$\rho\sigma^2$ de la varianza del promedio; el aumento de sesgo individual es menor que la
reducción de varianza.
