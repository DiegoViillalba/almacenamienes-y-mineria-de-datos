"""Contrasta las cifras que muestra la clase con cálculos independientes.

Usa SciPy y scikit-learn (entorno Python normal del repositorio, no el de Manim):

    python3 validar_calculos.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2, multivariate_normal, norm
from sklearn.neighbors import LocalOutlierFactor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sections import data as D  # noqa: E402

ok = 0


def check(name, got, want, tol=0.006):
    global ok
    got_a, want_a = np.atleast_1d(np.asarray(got, float)), np.atleast_1d(np.asarray(want, float))
    assert got_a.shape == want_a.shape, (name, got_a, want_a)
    assert np.allclose(got_a, want_a, atol=tol, rtol=0), f"{name}: {got_a} ≠ {want_a}"
    ok += 1


# ---------------------------------------------------------------- sensor
X = D.SENSOR
check("media (10)", X.mean(0), [68.1, 135])
check("desv. (10)", X.std(0, ddof=1), [5.17, 10.68])
check("z lectura 10", (X[9] - X.mean(0)) / X.std(0, ddof=1), [0.17, -0.84], 0.006)
check("Tukey T", D.TUKEY_T, [54, 82])
check("Tukey P", D.TUKEY_P, [101.875, 166.875])
check("umbral χ²", math.sqrt(chi2.ppf(0.975, 2)), 2.72)
check("χ² 97.5", chi2.ppf(0.975, 2), 7.38)
S9 = np.cov(X[:9].T)
check("S referencia", S9.ravel(), [30, 59, 59, 117])
check("det S referencia", np.linalg.det(S9), 29, 1e-6)
check("d_M con 10", D.D_ALL[9], 2.76)
check("d_M referencia", D.D_REF[9], 12.17)
check("d² a mano", (117 + 1180 + 3000) / 29, 148.17)
check("corr 10", np.corrcoef(X.T)[0, 1], 0.93)
check("corr 9", np.corrcoef(X[:9].T)[0, 1], 0.996, 0.0006)
m9, s9 = X[:9].mean(0), X[:9].std(0, ddof=1)
p_ind = lambda x: norm.pdf(x[0], m9[0], s9[0]) * norm.pdf(x[1], m9[1], s9[1])
check("producto lectura 1", p_ind(X[0]) * 1e4, 3.1, 0.06)
check("producto lectura 10", p_ind(X[9]) * 1e3, 1.7, 0.06)
assert p_ind(X[0]) < p_ind(X[9]), "el modelo de producto debe ver más rara la lectura 1"
mvn = multivariate_normal(m9, S9)
check("multivariada lectura 1", mvn.pdf(X[0]) * 1e3, 9.8, 0.06)
check("multivariada lectura 10 (log10)", np.log10(mvn.pdf(X[9])), np.log10(2.0e-34), 0.03)
idx0, _, S0, det0 = D.MCD_STEPS[0]
idx1, mu1, S1, det1 = D.MCD_STEPS[1]
check("|S| inicio", det0, 404.9, 0.06)
check("|S| paso C", det1, 26.1, 0.06)
assert set(range(10)) - set(idx1) == {0, 9}, "el paso C descarta las lecturas 1 y 10"
check("d_M tras paso C", D.maha(X[9], mu1, S1), 11.5, 0.06)
assert len(D.MCD_STEPS) == 2, "el MCD debe estabilizarse tras un paso"
check("ejercicio A", D.maha(D.EX_A, m9, S9), 6.28)
check("ejercicio B", D.maha(D.EX_B, m9, S9), 0.56, 0.006)
check("ejercicio A d²", D.maha(D.EX_A, m9, S9) ** 2 * 29, 1144, 1e-6)
check("ejercicio B d²", D.maha(D.EX_B, m9, S9) ** 2 * 29, 9, 1e-6)
check("z de A", (np.array(D.EX_A) - m9) / s9, [0.73, 1.29])

# ---------------------------------------------------------------- recta: LOF
line = np.array(D.LINE).reshape(-1, 1)
lof = LocalOutlierFactor(n_neighbors=2).fit(line)
check("LOF (sklearn)", -lof.negative_outlier_factor_, D.LOF, 1e-9)
check("LOF p", D.LOF[3], 3.21)
check("lrd", D.LRD, [3.33, 2.5, 3.33, 0.909, 0.36, 0.26, 0.33], 0.006)
check("dist. al 2.º vecino", D.KDIST, [0.4, 0.2, 0.4, 1.2, 3.6, 2.0, 4.0], 1e-9)

# ---------------------------------------------------------------- Isolation Forest
rng = np.random.default_rng(0)


def depth(pts, target, d=0):
    if len(pts) <= 1:
        return d
    lo, hi = pts.min(), pts.max()
    s = rng.uniform(lo, hi)
    side = pts[pts < s] if target < s else pts[pts >= s]
    return depth(side, target, d + 1)


pts = np.array(D.LINE)
sim = [np.mean([depth(pts, t) for _ in range(20000)]) for t in pts]
check("E[h] simulada (20 000 árboles)", sim, D.IF_DEPTH, 0.06)
check("c(7)", D.C7, 3.02)
check("c(256)", D.C256, 10.24)
check("s del 9", D.IF_SCORE[6], 0.61)
check("s de p", D.IF_SCORE[3], 0.51)
# árbol de ejemplo: el 9 se aísla con el primer corte, el 0.2 con cuatro
assert 7 < D.TREE_CUTS_9[0] < 9
lo, hi, live = 0.0, 9.0, pts
for c in D.TREE_CUTS_02:
    assert lo < c < hi
    live = live[live < c] if 0.2 < c else live[live >= c]
    lo, hi = (lo, c) if 0.2 < c else (c, hi)
assert list(live) == [0.2]

# ---------------------------------------------------------------- serie de tiempo
check("media global", D.G_MEAN, 40.29, 0.006)
check("media + 3s", D.G_MEAN + 3 * D.G_SD, 95.7, 0.06)
check("z global pico", D.GZ_SPIKE, 3.23)
check("z global 3 h", D.GZ_CTX, 0.63)
check("esperado 3 h", D.BASE[3], 12.9, 0.06)
check("esperado 13 h", D.BASE[13], 60.2, 0.06)
check("sigma robusta", D.SIGMA, 1.85, 0.006)
check("z 3 h", D.Z7[3], 21.1, 0.06)
check("z 13 h", D.Z7[13], 21.4, 0.06)
flags = set(np.where(np.abs(D.Z7) > D.Z_CUT)[0])
assert flags == {3, 13}, flags
seg = D.Z7[D.COL_A:D.COL_B + 1]
check("z colectiva mín.", seg.min(), 1.9, 0.06)
check("z colectiva máx.", seg.max(), 2.4, 0.06)
check("sigma ventana", D.SIGMA_W, 0.76, 0.006)
check("z ventana 17–22", D.ZW7[D.COL_A], 5.4, 0.06)
assert np.all(D.ZW7[:14] < D.Z_CUT), "ninguna ventana antes de las 14 h debe alertar"
assert D.ZW7[D.COL_A] == D.ZW7.max()

# ---------------------------------------------------------------- evaluación
check("exactitud todo normal", D.ACC_ALL_NORMAL * 100, 99.5, 0.006)
check("precisión", D.EV_PREC, 0.67)
check("exhaustividad", D.EV_REC, 0.80)
check("F1", D.EV_F1, 0.73)

print(f"{ok} comprobaciones correctas")
