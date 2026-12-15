"""Todos los números de la clase. Se calculan aquí y se contrastan en ``validar_calculos.py``.

1. Sensor (capítulo 7-6 del libro): diez lecturas de temperatura y presión; la
   décima está dentro de rango en cada variable pero rompe la correlación.
2. Recta de siete puntos: distancia al 2.º vecino, LOF (k = 2) e Isolation Forest.
3. Serie de tiempo horaria: siete días de tráfico; el día 7 se vigila. Tiene una
   anomalía contextual (3 h), una puntual (13 h) y una colectiva (17–22 h).
"""
from __future__ import annotations

from math import exp, log, pi, sqrt

import numpy as np

# ---------------------------------------------------------------- 1 · sensor
TEMP = np.array([60, 62, 64, 66, 68, 70, 72, 74, 76, 69], dtype=float)
PRES = np.array([120, 125, 127, 133, 135, 141, 143, 149, 151, 126], dtype=float)
SENSOR = np.c_[TEMP, PRES]
SUS = 9                     # índice de la lectura 10 (la sospechosa)
CHI2_975 = 7.377758908227872  # percentil 97.5 de ji cuadrada con 2 g.l.
D_CUT = sqrt(CHI2_975)        # 2.72


def mean_cov(rows: np.ndarray):
    return rows.mean(axis=0), np.cov(rows.T, ddof=1)


def maha(x, m, S) -> float:
    d = np.asarray(x, float) - m
    return float(sqrt(d @ np.linalg.inv(S) @ d))


MU_ALL, S_ALL = mean_cov(SENSOR)          # (68.1, 135), con las diez
MU_REF, S_REF = mean_cov(SENSOR[:9])      # (68, 136), [[30, 59], [59, 117]]
R_ALL = float(np.corrcoef(SENSOR.T)[0, 1])        # 0.93
R_REF = float(np.corrcoef(SENSOR[:9].T)[0, 1])    # 0.996
D_ALL = [maha(x, MU_ALL, S_ALL) for x in SENSOR]  # lectura 10: 2.76
D_REF = [maha(x, MU_REF, S_REF) for x in SENSOR]  # lectura 10: 12.17
SD_ALL = SENSOR.std(axis=0, ddof=1)               # (5.17, 10.68)
Z_ALL = (SENSOR - MU_ALL) / SD_ALL                # lectura 10: (0.17, −0.84)


def tukey(v):
    q1, q3 = np.percentile(v, [25, 75])
    return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


TUKEY_T = tukey(TEMP)      # (54, 82)
TUKEY_P = tukey(PRES)      # (101.9, 166.9)

# Modelo de producto (variables independientes), ajustado con las nueve de referencia.
SD_REF = np.sqrt(np.diag(S_REF))                  # (5.48, 10.82)


def p_indep(x) -> float:
    z = (np.asarray(x, float) - MU_REF) / SD_REF
    return float(np.prod(np.exp(-z ** 2 / 2) / (sqrt(2 * pi) * SD_REF)))


def p_multi(x) -> float:
    d2 = maha(x, MU_REF, S_REF) ** 2
    return exp(-d2 / 2) / (2 * pi * sqrt(np.linalg.det(S_REF)))


P_IND_1 = p_indep(SENSOR[0])     # 3.1e-4  (lectura 1)
P_IND_10 = p_indep(SENSOR[SUS])  # 1.7e-3  (lectura 10): ¡más probable que la 1!
Z_REF_1 = (SENSOR[0] - MU_REF) / SD_REF      # (−1.46, −1.48)
Z_REF_10 = (SENSOR[SUS] - MU_REF) / SD_REF   # (0.18, −0.92)
DET_REF = float(np.linalg.det(S_REF))        # 29
D2_TERMS = (117, 1180, 3000)                 # 117·1² − 2·59·1·(−10) + 30·(−10)²
D2_REF_10 = sum(D2_TERMS) / 29               # 148.2

# Ejercicio: dos lecturas nuevas contra la referencia limpia.
EX_A = (72, 150)   # d² = 1144/29 = 39.4 → d = 6.28, anómala
EX_B = (65, 130)   # d² = 9/29 = 0.31 → d = 0.56, normal

# ---------------------------------------------------------------- 2 · recta
LINE = [0.0, 0.2, 0.4, 1.4, 5.0, 7.0, 9.0]
P_IDX = 3                  # p = 1.4
K = 2


def knn(points, k=K):
    pts = np.asarray(points, float)
    out = []
    for i, a in enumerate(pts):
        d = sorted((abs(a - b), j) for j, b in enumerate(pts) if j != i)
        out.append(d[:k])
    return out


NN = knn(LINE)
KDIST = [r[-1][0] for r in NN]                                   # 0.4 0.2 0.4 1.2 3.6 2 4
LRD = [1 / np.mean([max(KDIST[j], d) for d, j in r]) for r in NN]
LOF = [np.mean([LRD[j] for _, j in r]) / LRD[i] for i, r in enumerate(NN)]  # p: 3.21

# Isolation Forest: profundidad promedio con 20 000 árboles completos simulados
# (tabla del capítulo del libro; ``validar_calculos.py`` la vuelve a simular).
IF_DEPTH = [3.43, 4.10, 3.81, 2.93, 2.80, 2.86, 2.14]


def c_n(n: int) -> float:
    return 2 * (log(n - 1) + 0.5772156649) - 2 * (n - 1) / n


C7 = c_n(7)                                    # 3.02
IF_SCORE = [2 ** (-h / C7) for h in IF_DEPTH]  # 9: 0.61
C256 = c_n(256)                                # 10.24

# Un árbol de ejemplo: cortes elegidos al azar (semilla fija, se muestran tal cual).
TREE_CUTS_9 = [8.1]                        # 9 queda solo al primer corte
TREE_CUTS_02 = [3.3, 0.9, 0.31, 0.12]      # 0.2 necesita cuatro cortes

# ---------------------------------------------------------------- 3 · serie
DAYS = 7
_rng = np.random.default_rng(7)
_h = np.arange((DAYS - 1) * 24) % 24
HIST = np.round(40 + 25 * np.sin(2 * pi * (_h - 9) / 24)
                + _rng.normal(0, 2, (DAYS - 1) * 24), 1).reshape(DAYS - 1, 24)
BASE = np.median(HIST, axis=0)               # valor esperado por hora (días 1–6)
# Dispersión típica de los residuos: cada día del historial contra la mediana de los otros cinco.
_loo = np.concatenate([HIST[d] - np.median(np.delete(HIST, d, 0), 0) for d in range(DAYS - 1)])
SIGMA = float(1.4826 * np.median(np.abs(_loo - np.median(_loo))))   # 1.85
CTX_H, SPIKE_H = 3, 13
COL_A, COL_B = 17, 22                        # cambio colectivo de las 17 a las 22 h
# Residuos del día 7 fijados a mano para que la historia sea legible.
R7 = np.array([-0.6, 1.1, -1.4, 0.0, 0.8, -0.3, 1.2, -0.9, 0.4, -1.5, 0.7, 1.0,
               -0.8, 0.0, 0.5, -1.2, 0.3, 4.2, 3.8, 4.5, 3.6, 4.0, 4.4, -0.2])
DAY7 = np.round(BASE + R7, 1)
DAY7[CTX_H] = 52.0      # a las 3 h: valor normal a mediodía, raro de madrugada
DAY7[SPIKE_H] = 100.0   # pico
SERIES = np.r_[HIST.ravel(), DAY7]
G_MEAN = float(SERIES.mean())
G_SD = float(SERIES.std(ddof=1))
GZ_CTX = (52.0 - G_MEAN) / G_SD      # 0.63: la vista global no la ve
GZ_SPIKE = (100.0 - G_MEAN) / G_SD   # 3.23: la vista global sí ve el pico
RES7 = DAY7 - BASE
Z7 = RES7 / SIGMA
Z_CUT = 3.5
W = 6
SIGMA_W = SIGMA / sqrt(W)
_clean = np.where(np.abs(Z7) > Z_CUT, 0.0, RES7)    # las puntuales ya marcadas se sustituyen
ZW7 = np.array([_clean[i:i + W].mean() for i in range(24 - W + 1)]) / SIGMA_W

# ---------------------------------------------------------------- 4 · evaluación (Ng)
ENGINES = dict(good=10000, bad=20, train=6000, cv_good=2000, cv_bad=10, test_good=2000, test_bad=10)
ACC_ALL_NORMAL = ENGINES["cv_good"] / (ENGINES["cv_good"] + ENGINES["cv_bad"])  # 0.995
# Ejemplo ilustrativo en validación: 12 alertas, 8 verdaderas.
EV_TP, EV_FP, EV_FN = 8, 4, 2
EV_PREC = EV_TP / (EV_TP + EV_FP)
EV_REC = EV_TP / (EV_TP + EV_FN)
EV_F1 = 2 * EV_PREC * EV_REC / (EV_PREC + EV_REC)

# ---------------------------------------------------------------- MCD: pasos C con h = 8
MCD_H = 8


def c_steps(h: int = MCD_H, max_iter: int = 6):
    """Parte de todas las lecturas; cada paso conserva las h más cercanas al modelo actual."""
    idx = list(range(len(SENSOR)))
    out = []
    for _ in range(max_iter):
        mu, S = mean_cov(SENSOR[idx])
        out.append((tuple(idx), mu, S, float(np.linalg.det(S))))
        d = [maha(x, mu, S) for x in SENSOR]
        new = sorted(sorted(range(len(SENSOR)), key=lambda i: d[i])[:h])
        if new == idx:
            break
        idx = new
    return out


MCD_STEPS = c_steps()
