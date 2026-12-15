"""Contrasta de forma independiente las cifras que aparecen en pantalla y en el guion.

No reutiliza las rutinas de ``sections/data.py`` para calcular: rehace cada
resultado con NumPy/SciPy (distancias con ``cdist``, logística con BFGS en
unidades originales) y lo compara con lo que la clase muestra.
"""
from math import exp, log

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

import sections.data as D

ok = 0


def check(cond, msg):
    global ok
    assert cond, msg
    ok += 1


X = np.array([[r[1], r[2]] for r in D.TRAIN], float)
y = np.array([r[3] for r in D.TRAIN])
XT = np.array([[r[1], r[2]] for r in D.TEST], float)
yT = np.array([r[3] for r in D.TEST])
ids = [r[0] for r in D.TRAIN]

# --- acto 1: referencia y corte ------------------------------------------------
check(np.mean(y == 0) == 0.6, 'referencia 6/10')
errs = {t: int(np.sum((X[:, 1] > t).astype(int) != y)) for t in (22.5, 32.5, 37.5, 44, 51.5, 59)}
check(errs == {22.5: 5, 32.5: 3, 37.5: 2, 44: 1, 51.5: 2, 59: 2}, errs)
check(all(int(np.sum((X[:, 1] > t).astype(int) != y)) == 1 for t in np.arange(40.1, 48, 0.5)),
      'cualquier corte entre 40 y 48 deja un error')

# --- acto 2: matrices -----------------------------------------------------------
def cm(yy, pp):
    return (int(np.sum((yy == 1) & (pp == 1))), int(np.sum((yy == 1) & (pp == 0))),
            int(np.sum((yy == 0) & (pp == 1))), int(np.sum((yy == 0) & (pp == 0))))


expected = {37.5: (4, 0, 2, 4), 44: (4, 0, 1, 5), 51.5: (3, 1, 1, 5), 59: (2, 2, 0, 6)}
for t, e in expected.items():
    check(cm(y, (X[:, 1] > t).astype(int)) == e, f'matriz en {t}')
tp, fn, fp, tn = expected[44]
check(round((tp + tn) / 10, 2) == 0.90 and round(tp / (tp + fp), 2) == 0.80 and tp / (tp + fn) == 1,
      'métricas en 44')
check(round((8 + 86) / 100, 2) == 0.94 and round(8 / 12, 2) == 0.67 and 8 / 10 == 0.8, 'fraude')

# --- acto 3: vecinos y cono -----------------------------------------------------
dB = cdist([[31, 60]], X)[0]
order = np.argsort(dB, kind='stable')
check([ids[i] for i in order[:4]] == [6, 9, 8, 10], 'vecinos de B')
check(np.allclose(np.round(dB[order[:4]], 2), [2.24, 4.47, 9.00, 12.37]), 'alturas del cono')
check(dB[order[3]] < 12.8, 'el cono (RMAX 12.8) cubre al cliente 10')
dBp = cdist([[31, 0.60]], X * [1, 0.01])[0]
check([ids[i] for i in np.argsort(dBp, kind='stable')[:3]] == [6, 3, 10], 'B con deuda en proporción')
dC = cdist([[26, 45]], X)[0]
oC = np.argsort(dC)
check([ids[i] for i in oC[:3]] == [10, 5, 6] and np.allclose(np.round(dC[oC[:3]], 1), [3.6, 12.1, 13.6]),
      'vecinos de C')
dE = cdist([[20, 50]], X)[0]
oE = np.argsort(dE)
check([ids[i] for i in oE[:3]] == [10, 7, 8] and y[oE[:3]].sum() == 3, 'vecinos del ejercicio')


def knn(Q, k):
    d = cdist(Q, X)
    return np.array([int(y[np.argsort(r, kind='stable')[:k]].sum() * 2 > k) for r in d])


check([np.mean(knn(X, k) == y) for k in (1, 3, 9)] == [1.0, 0.9, 0.6], 'k-NN entrenamiento')
check([np.mean(knn(XT, k) == yT) for k in (1, 3, 9)] == [0.6, 0.6, 0.6], 'k-NN prueba')
check(cm(yT, knn(XT, 3)) == (1, 1, 1, 2), '3-NN en prueba')

# --- acto 4: logística en unidades originales (BFGS) ----------------------------
A = np.column_stack([np.ones(10), X])


def nll(beta):
    z = A @ beta
    return float(np.mean(np.logaddexp(0, z) - y * z))


res = minimize(nll, np.zeros(3), method='BFGS', options={'gtol': 1e-10})
b, w1, w2 = res.x
check(np.allclose([b, w1, w2], D.raw_coefs(), atol=2e-3), (res.x, D.raw_coefs()))
check(round(res.fun, 3) == 0.324, 'log-loss mínima')
p = 1 / (1 + np.exp(-(A @ res.x)))
check(np.allclose(np.round(p, 2), [0.01, 0.02, 0.01, 0.02, 0.24, 0.76, 0.87, 0.89, 0.82, 0.36]),
      'probabilidades de entrenamiento')
check(np.mean((p >= 0.5) == y) == 0.8, 'logística 8/10')
z6 = b + w1 * 30 + w2 * 58
check(round(z6, 2) == 1.15 and round(1 / (1 + exp(-z6)), 2) == 0.76, 'cliente 6')
pT = 1 / (1 + np.exp(-(np.column_stack([np.ones(5), XT]) @ res.x)))
check(np.allclose(np.round(pT, 2), [0.09, 0.81, 0.27, 0.01, 0.25]), 'probabilidades de prueba')
check(cm(yT, (pT >= 0.5).astype(int)) == (1, 1, 0, 3), 'logística 0.5 en prueba')
check(cm(yT, (pT >= 0.2).astype(int)) == (2, 0, 1, 2), 'logística 0.2 en prueba')
check(round(log(9), 2) == 2.20 and abs(1 / (1 + exp(-log(9))) - 0.9) < 1e-12, 'nivel p = 0.9')

# --- paisaje 3D: trayectoria con el intercepto fijo -----------------------------
path = D.gd_path()
L = [D.loss_w(q[1:]) for q in path]
check(round(L[0], 3) == 0.777 and round(L[-1], 3) == 0.324, 'log-loss inicial y final')
check(all(a >= c - 1e-12 for a, c in zip(L, L[1:])), 'la log-loss baja en cada punto del camino')
check(L[0] < D.LOSS_LEVELS[-1], 'la curva de nivel externa encierra el inicio')
g = np.array([(D.loss_w(path[-1][1:] + h) - D.loss_w(path[-1][1:] - h)) / 2e-6
              for h in (np.array([1e-6, 0]), np.array([0, 1e-6]))])
check(np.linalg.norm(g) < 1e-5, 'gradiente nulo en el mínimo')

# --- acto 5: ejercicio ----------------------------------------------------------
z = D.EX_B + D.EX_W1 * 20 + D.EX_W2 * 50
check(abs(z - 2.5) < 1e-12 and round(1 / (1 + exp(-z)), 2) == 0.92, 'ejercicio')

print(f'{ok} comprobaciones independientes correctas.')
