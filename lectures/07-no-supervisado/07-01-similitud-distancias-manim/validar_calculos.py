"""Contrasta los números de la serie con cálculos independientes (SciPy).

Ejecutar desde esta carpeta:  ../../../.venv-manim/bin/python validar_calculos.py
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import pdist

from sections import data as D1
from sections import data_cluster as D

ok = []


def check(name: str, cond: bool) -> None:
    assert cond, name
    ok.append(name)


# ── Video 1 (valores del capítulo) ───────────────────────────────────────
check("Gower Carla 0.482", abs(D1.GOWER_EQ["Carla"] - 0.482) < 5e-4)
check("Gower ponderado Daniel 0.384", abs(D1.GOWER_W["Daniel"] - 0.384) < 5e-4)
check("Mahalanobis 1.05 / 3.16", abs(D1.MAHA_DA - 1.054) < 1e-3 and abs(D1.MAHA_DB - 3.162) < 1e-3)
check("coseno d1–d3 0.825", abs(D1.COS_D13 - 0.825) < 5e-4)
check("esfera en el cubo 52.4 %", abs(D1.BALL_FRAC[3] - 0.5236) < 1e-4)

# ── k-medias ─────────────────────────────────────────────────────────────
X = D.KM_X
check("identidad pares = 2 × rayos", abs(D.SMALL_W - 2 * D.SMALL_SPOKES.sum()) < 1e-12)
pairs = pdist(D.SMALL, "sqeuclidean")
check("pares del ejemplo suman 40", abs(pairs.sum() - 40) < 1e-12)
# identidad general sobre los grupos finales
for k in range(3):
    G = X[D.KM_FINAL_LABELS == k]
    lhs = 2 * pdist(G, "sqeuclidean").sum() / len(G)
    rhs = 2 * ((G - G.mean(0)) ** 2).sum()
    check(f"identidad en el grupo {k}", abs(lhs - rhs) < 1e-9)
# particiones: Stirling por recurrencia
S = {(0, 0): 1}
for n in range(1, 101):
    for k in range(0, 4):
        S[(n, k)] = (k * S.get((n - 1, k), 0) + S.get((n - 1, k - 1), 0)) if k else 0
check("Stirling S(10,3) = 9330", S[(10, 3)] == 9330 == D.PARTITIONS[10])
check("Stirling S(100,3)", S[(100, 3)] == D.PARTITIONS[100])
# J monótona y óptimo contra SciPy desde muchos inicios
check("J de Lloyd no sube", all(b <= a + 1e-9 for a, b in zip(D.KM_J_SEQ, D.KM_J_SEQ[1:])))
best = np.inf
for seed in range(40):
    c, lab = kmeans2(X, 3, minit="++", seed=seed)
    best = min(best, D.sse(X, lab, c))
check("óptimo k-medias = SciPy", abs(best - D.KM_FINAL_J) < 1e-6)
check("J final 47.4", abs(D.KM_FINAL_J - 47.43) < 0.01)
check("mínimos locales > óptimo", sorted(round(r[2], 1) for r in D.KM_SIX)[-1] > 190)
check("media minimiza la suma 1D",
      all(((D.MEAN_1D - c) ** 2).sum() >= D.MEAN_1D_SSE - 1e-12 for c in np.linspace(0, 7, 701)))
check("k-means++ suma 1", abs(sum(D.KMPP_P_BY_GROUP) - 1) < 1e-12)
check("codo: J(1) = suma total", abs(D.ELBOW_J[0] - ((X - X.mean(0)) ** 2).sum()) < 1e-9)

# ── jerárquico contra SciPy ──────────────────────────────────────────────
for method in ("complete", "single", "average"):
    Z = linkage(D.HIER_X, method)
    mine = sorted(m[2] for m in D.agglomerate(D.HIER_X, method))
    check(f"alturas {method} = SciPy", np.allclose(sorted(Z[:, 2]), mine))
Zc = linkage(D.HIER_X, "complete")
for h, K in ((5.0, 2), (3.2, 3), (2.7, 4), (1.15, 6)):
    lab = D.cut_labels(D.HIER_MERGES, len(D.HIER_X), h)
    ref = fcluster(Zc, t=h, criterion="distance")
    same = all((lab[i] == lab[j]) == (ref[i] == ref[j])
               for i, j in itertools.combinations(range(len(lab)), 2))
    check(f"corte a {h} da K = {K}", same and lab.max() + 1 == K)
for method in ("single", "complete"):
    Z = linkage(D.MOONS, method)
    ref = fcluster(Z, 2, criterion="maxclust")
    lab = D.MOONS_CUT[method]
    same = all((lab[i] == lab[j]) == (ref[i] == ref[j])
               for i, j in itertools.combinations(range(len(lab)), 2))
    check(f"lunas {method} = SciPy", same)
check("enlaces simple ≤ promedio ≤ completo",
      D.LINK_VALUES["simple"] <= D.LINK_VALUES["promedio"] <= D.LINK_VALUES["completo"])

# ── PCA: valores propios contra SVD ──────────────────────────────────────
_, s, vt = np.linalg.svd(D.PCA2_X, full_matrices=False)
check("PCA 2D λ = d²/n", np.allclose(s ** 2 / len(D.PCA2_X), D.PCA2_L))
check("ángulo de máxima varianza", abs(D.ANGLES[np.argmax(D.VAR_CURVE)] - D.PCA2_ANGLE) <= 0.5)
check("Pitágoras: var + error = total",
      abs(D.var_along(D.PCA2_ANGLE) + D.PCA2_L[1] - D.PCA2_TOTAL) < 1e-9)
Zs = D.PCA2_X @ D.PCA2_V
check("puntajes descorrelacionados", abs(np.corrcoef(Zs.T)[0, 1]) < 1e-9)
check("PCA 3D: UD = XV", np.allclose(D.PCA3_SCORES, D.PCA3_X @ D.PCA3_V))
check("PCA 3D PVE suma 1", abs(D.PCA3_PVE.sum() - 1) < 1e-12)
check("PVE acumulada con 2 = 84.5 %", abs(D.GRADES_CUM[1] - 0.845) < 5e-4)
check("PC1 sin escalar ≈ sólo peso", abs(D.BODY_PC1_RAW[1]) > 0.999)
check("PC1 estandarizado diagonal", np.allclose(np.abs(D.BODY_PC1_Z), 1 / math.sqrt(2), atol=1e-9))

print(f"{len(ok)} comprobaciones correctas.")
