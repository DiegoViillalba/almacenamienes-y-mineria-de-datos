"""Contraste independiente de los números que aparecen en pantalla y en el guion.

Cada bloque recalcula con otra ruta (fuerza bruta, enumeración, simulación u
optimizador de SciPy) lo que ``sections/data.py`` obtiene con su propio código.
"""
from __future__ import annotations

import itertools
import sys
from math import comb, exp, log, log2
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sections import data as D  # noqa: E402

ok = 0


def check(cond, msg):
    global ok
    assert cond, msg
    ok += 1


def close(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol


# 1. Mejor corte de la raíz: fuerza bruta sobre todos los umbrales posibles ------------------
def brute_best(X, y, idx):
    best = (np.inf, None, None)
    for f in range(X.shape[1]):
        vals = np.unique(X[idx, f])
        for a, b in zip(vals, vals[1:]):
            t = (a + b) / 2
            L, R = idx[X[idx, f] <= t], idx[X[idx, f] > t]
            r = sum(((y[s] - y[s].mean()) ** 2).sum() for s in (L, R))
            if r < best[0] - 1e-12:
                best = (r, f, t)
    return best


r, f, t = brute_best(D.PX, D.PY, D.ALL)
check(f == 0 and close(t, D.BEST_YEARS[0]) and close(r, D.BEST_YEARS[1]), "corte raíz")
r2, f2, t2 = brute_best(D.PX, D.PY, D.RIGHT)
check(f2 == 1 and close(t2, D.PLAYER_TREE3.right.threshold), "corte derecho")
check(close(D.RSS_ROOT, ((D.PY - D.PY.mean()) ** 2).sum()), "RSS raíz")

# 2. El árbol de 3 hojas: medias por región y RSS --------------------------------------------
masks = [D.PX[:, 0] <= 4.5, (D.PX[:, 0] > 4.5) & (D.PX[:, 1] <= t2), (D.PX[:, 0] > 4.5) & (D.PX[:, 1] > t2)]
means = [D.PY[m].mean() for m in masks]
check(np.allclose(means, [l.value for l in D.leaves(D.PLAYER_TREE3)]), "medias de hojas")
check(close(sum(((D.PY[m] - D.PY[m].mean()) ** 2).sum() for m in masks), D.tree_rss(D.PLAYER_TREE3)),
      "RSS 3 hojas")
check(close(D.predict(D.PLAYER_TREE3, [D.NEW_PLAYER])[0], means[2]), "jugador nuevo")

# 3. Números de Bell por Stirling de segunda especie ------------------------------------------
def stirling2(n, k):
    return sum((-1) ** j * comb(k, j) * (k - j) ** n for j in range(k + 1)) // __import__("math").factorial(k)


for n in (3, 5, 10, 20, 40):
    check(sum(stirling2(n, k) for k in range(n + 1)) == D.bell_number(n), f"Bell {n}")

# 4. Poda: la ruta da el subárbol óptimo (enumeración exhaustiva desde 9 hojas) ---------------
T9 = D.tree_with_leaves(9)


def prunings(node):
    """Todos los subárboles podados que conservan la raíz: lista de (RSS, hojas)."""
    if node.is_leaf:
        return [(node.impurity, 1)]
    out = [(node.impurity, 1)]
    for (ra, la), (rb, lb) in itertools.product(prunings(node.left), prunings(node.right)):
        out.append((ra + rb, la + lb))
    return out


subs = prunings(T9)
path9 = D.pruning_path(T9)
for alpha in (0.0, 0.05, 0.15, 0.25, 0.3, 1.0, 3.0, 20.0):
    best = min(r + alpha * l for r, l in subs)
    t = None
    for a, tr in path9:
        if a <= alpha + 1e-12:
            t = tr
    check(close(D.tree_rss(t) + alpha * len(D.leaves(t)), best, 1e-9), f"poda α={alpha}")
alphas = [a for a, _ in D.PLAYER_PATH]
check(all(b >= a - 1e-12 for a, b in zip(alphas, alphas[1:])), "α crecientes")
sizes = [len(D.leaves(t)) for _, t in D.PLAYER_PATH]
check(all(b < a for a, b in zip(sizes, sizes[1:])), "ruta anidada")
check(sizes[0] == 39 and sizes[-1] == 1, "39 hojas → raíz")

# 5. Impurezas ---------------------------------------------------------------------------------
def g(c):
    n = sum(c)
    return 1 - sum((x / n) ** 2 for x in c)


def h(c):
    n = sum(c)
    return -sum(x / n * log2(x / n) for x in c if x)


wa = lambda s, fn: sum(sum(c) / 80 * fn(c) for c in s)
check(close(wa(D.SPLIT_A, g), 0.375) and close(wa(D.SPLIT_B, g), 1 / 3), "Gini A/B")
check(close(wa(D.SPLIT_A, h), D.weighted(D.SPLIT_A, D.entropy)) and
      round(wa(D.SPLIT_B, h), 3) == 0.689, "entropía A/B")
check(close(D.weighted(D.SAME_SPLIT, D.gini), 0.24) and close(D.gini(D.SAME_PARENT), 0.32), "No|No")
check(close(D.weighted(D.SAME_SPLIT, D.miscls), 0.2), "No|No error")
check(D.XOR_GINI[0] == 0.5 and close(D.XOR_GINI[1], 0.5) and close(D.XOR_GINI[2], 0.0), "XOR")
check(close(D.gini3(1 / 3, 1 / 3), 2 / 3) and close(D.entropy3(1 / 3, 1 / 3), log2(3)), "cúpula")

# 6. Logística: gradiente nulo en la solución de Newton ----------------------------------------
for k, W in D.WORLDS.items():
    A = np.column_stack([np.ones(len(W["X"])), W["X"]])
    p = 1 / (1 + np.exp(-A @ W["w"]))
    grad = A.T @ (p - W["y"]) + 1e-3 * W["w"]
    check(np.linalg.norm(grad) < 1e-6, f"logística {k}")

# 7. Varianza de un promedio correlacionado: simulación ---------------------------------------
rng = np.random.default_rng(0)
B, rho = 10, 0.3
C = rho * np.ones((B, B)) + (1 - rho) * np.eye(B)
Z = rng.multivariate_normal(np.zeros(B), C, 200_000)
check(abs(Z.mean(1).var() - D.var_mean(B, rho)) < 0.01, "varianza correlacionada")
check(close(D.var_mean(50, 0.3, 4.0), 1.2 + 0.7 * 4 / 50), "ejercicio varianza")
check(abs(D.oob_fraction(10 ** 6) - exp(-1)) < 1e-6, "límite e^-1")
check(set(D.BOOT_DRAW) | set(D.BOOT_OOB) == set(D.URN) and not set(D.BOOT_DRAW) & set(D.BOOT_OOB),
      "bootstrap")

# 8. Bagging y fuera de la bolsa: recálculo directo ------------------------------------------
pred100 = np.mean([D.predict(t, D.PXT) for t, _ in D.PLAYER_BAG], axis=0)
check(close(np.mean((pred100 - D.PYT) ** 2), D.MSE_BAG[100]), "bagging 100")
i = D.OOB_PLAYER
oob = [D.predict(t, D.PX[i:i + 1])[0] for t, used in D.PLAYER_BAG if i not in used]
check(len(oob) == len(D.oob_prediction(i)) and close(np.mean(oob), np.mean(D.oob_prediction(i))), "OOB")

# 9. XGBoost: pesos y ganancias con un optimizador ---------------------------------------------
for lam in (0.0, 1.0):
    res = minimize(lambda w: D.leaf_objective(w[0], w[1], lam), x0=[0.0, 0.0])
    check(np.allclose(res.x, [-D.XGB_GL / (D.XGB_HL + lam), -D.XGB_GR / (D.XGB_HR + lam)], atol=1e-4),
          f"cuenco λ={lam}")
gy, G = D.GB_Y, D.F0 - D.GB_Y


def gain_direct(k, lam=1.0):
    def best(idx):
        r = minimize_scalar(lambda w: sum(0.5 * (gy[j] - (D.F0 + w)) ** 2 for j in idx) + 0.5 * lam * w * w)
        return r.fun
    allx = range(5)
    return best(allx) - best(range(k)) - best(range(k, 5))


for c, *_, gval in D.XGB_GAINS:
    k = int(c - 0.5)
    check(close(gain_direct(k), gval, 1e-5), f"ganancia {c}")
check(round(D.XGB_BEST[-1], 2) == 29.17, "mejor ganancia")
eps = 1e-5
F0 = D.TAYLOR_F0
gnum = (D.logloss(F0 + eps) - D.logloss(F0 - eps)) / (2 * eps)
hnum = (D.logloss(F0 + eps) - 2 * D.logloss(F0) + D.logloss(F0 - eps)) / eps ** 2
p = 1 / (1 + exp(-F0))
check(abs(gnum - (p - 1)) < 1e-6 and abs(hnum - p * (1 - p)) < 1e-4, "g y h de la log-loss")
ex = D.exercise()
check(close(ex["w"], 1.5) and close(ex["w0"], 2.0) and round(ex["g_split"], 3) == 0.278, "ejercicio")

# 10. Boosting: RSS no creciente y bosques con los valores del guion ----------------------------
check(all(b <= a + 1e-12 for a, b in zip(D.BOOST["rss"], D.BOOST["rss"][1:])), "boosting RSS")
check(D.FOREST["p/2"]["err"][-1] < D.FOREST["p"]["err"][-1], "bosque mejora a bagging")
check(D.FOREST["√p"]["rho"] < D.FOREST["p"]["rho"], "correlación baja con m")

print(f"validar_calculos: {ok} comprobaciones correctas")
