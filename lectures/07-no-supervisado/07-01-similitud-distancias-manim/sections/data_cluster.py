"""Datos y cálculos de los videos 2 y 3: k-medias, jerárquico, GMM y PCA.

Todo con NumPy y semillas fijas; ``validar_calculos.py`` contrasta los
resultados con SciPy. ``python -m sections.data_cluster`` imprime un resumen.
"""
from __future__ import annotations

import math

import numpy as np

# ═══ Video 0 · Con y sin etiquetas ══════════════════════════════════════════
_rng = np.random.default_rng(21)
INTRO_A = _rng.normal([3.0, 6.2], [0.75, 0.6], size=(12, 2))
INTRO_B = _rng.normal([6.8, 3.0], [0.8, 0.65], size=(12, 2))
INTRO_C = _rng.normal([7.4, 7.0], [0.55, 0.55], size=(10, 2))
INTRO_X = np.vstack([INTRO_A, INTRO_B, INTRO_C])
INTRO_GROUP = np.array([0] * 12 + [1] * 12 + [2] * 10)
# Las etiquetas del problema supervisado (p. ej. «compró / no compró») no
# coinciden con los grupos: lo que se aprende depende de la pregunta.
INTRO_LABEL = (INTRO_X[:, 0] + 0.35 * INTRO_X[:, 1] > 7.4).astype(int)

# ═══ Video 2 · k-medias ═════════════════════════════════════════════════════
# Tres grupos: A arriba a la izquierda, B abajo, C a la derecha.
_rng = np.random.default_rng(4)
KM_CENTERS = np.array([[2.4, 7.0], [3.4, 2.6], [8.0, 5.0]])
KM_X = np.vstack([_rng.normal(c, [0.75, 0.65], size=(16, 2)) for c in KM_CENTERS])
KM_TRUE = np.repeat(np.arange(3), 16)
KM_N = len(KM_X)


def sse(X: np.ndarray, labels: np.ndarray, cents: np.ndarray) -> float:
    """Suma de cuadrados dentro de los grupos: Σ_k Σ_{i∈C_k} ||x_i − μ_k||²."""
    return float(sum(((X[labels == k] - cents[k]) ** 2).sum() for k in range(len(cents))))


def assign(X: np.ndarray, cents: np.ndarray) -> np.ndarray:
    d = ((X[:, None, :] - cents[None]) ** 2).sum(-1)
    return d.argmin(1)


def lloyd(X: np.ndarray, cents0: np.ndarray, max_iter: int = 50):
    """Algoritmo de Lloyd. Devuelve la historia [(etiquetas, centroides, J)]
    registrando cada media iteración: tras asignar y tras actualizar."""
    cents = np.array(cents0, float)
    hist = []
    labels = assign(X, cents)
    hist.append(("asignar", labels.copy(), cents.copy(), sse(X, labels, cents)))
    for _ in range(max_iter):
        new = np.array([X[labels == k].mean(0) if np.any(labels == k) else cents[k]
                        for k in range(len(cents))])
        hist.append(("actualizar", labels.copy(), new.copy(), sse(X, labels, new)))
        cents = new
        nl = assign(X, cents)
        hist.append(("asignar", nl.copy(), cents.copy(), sse(X, nl, cents)))
        if np.array_equal(nl, labels):
            break
        labels = nl
    return hist


# Inicio deliberadamente malo: los tres centroides juntos en la parte media.
KM_INIT = np.array([[5.5, 4.5], [5.5, 5.5], [4.5, 5.0]])
KM_HIST = lloyd(KM_X, KM_INIT)
KM_FINAL_LABELS = KM_HIST[-1][1]
KM_FINAL_CENTS = KM_HIST[-1][2]
KM_FINAL_J = KM_HIST[-1][3]
KM_J_SEQ = [h[3] for h in KM_HIST]
assert all(b <= a + 1e-9 for a, b in zip(KM_J_SEQ, KM_J_SEQ[1:])), "J debe bajar"

# Dos particiones del mismo conjunto: la buena (k-medias) y una «a rayas».
KM_STRIPES = np.digitize(KM_X[:, 0], np.quantile(KM_X[:, 0], [1 / 3, 2 / 3]))
KM_STRIPES_CENTS = np.array([KM_X[KM_STRIPES == k].mean(0) for k in range(3)])
KM_STRIPES_J = sse(KM_X, KM_STRIPES, KM_STRIPES_CENTS)

# ── Identidad: variación por pares = 2 × suma de cuadrados al centroide ──
SMALL = np.array([[1.0, 1.0], [2.0, 1.0], [1.0, 3.0], [4.0, 3.0]])
SMALL_MEAN = SMALL.mean(0)                                         # (2, 2)
SMALL_SPOKES = ((SMALL - SMALL_MEAN) ** 2).sum(1)                  # 2, 1, 2, 5
SMALL_PAIRS = [(i, j, float(((SMALL[i] - SMALL[j]) ** 2).sum()))
               for i in range(4) for j in range(i + 1, 4)]         # suma 40
SMALL_PAIR_SUM = sum(p[2] for p in SMALL_PAIRS)
SMALL_W = 2 * SMALL_PAIR_SUM / len(SMALL)                          # (1/|C|) Σ_{i,i'} = 20
assert abs(SMALL_W - 2 * SMALL_SPOKES.sum()) < 1e-12


def stirling2(n: int, k: int) -> int:
    """Particiones de n objetos en k grupos no vacíos."""
    return sum((-1) ** j * math.comb(k, j) * (k - j) ** n for j in range(k + 1)) // math.factorial(k)


PARTITIONS = {n: stirling2(n, 3) for n in (5, 10, 20, 48, 100)}

# ── Media: el punto que minimiza la suma de cuadrados (1D) ──
MEAN_1D = np.array([1.0, 2.0, 2.5, 4.0, 6.5])
MEAN_1D_M = float(MEAN_1D.mean())                                  # 3.2
MEAN_1D_SSE = float(((MEAN_1D - MEAN_1D_M) ** 2).sum())


# ── Mínimos locales: seis inicios ──
def run_from(seed_idx) -> tuple[np.ndarray, np.ndarray, float]:
    h = lloyd(KM_X, KM_X[list(seed_idx)])
    return h[-1][1], h[-1][2], h[-1][3]


_rng = np.random.default_rng(10)
_runs = []
for _ in range(400):
    idx = tuple(_rng.choice(KM_N, 3, replace=False))
    lab, cen, j = run_from(idx)
    _runs.append((round(j, 2), idx, lab, cen, j))
KM_BEST_J = min(r[4] for r in _runs)
_local = sorted({r[0] for r in _runs if r[4] > KM_BEST_J + 1})
# Seis corridas: cuatro al óptimo y dos atrapadas en mínimos locales distintos.
_good = [r for r in _runs if r[4] < KM_BEST_J + 1e-6]
_bad = []
for jv in _local[:2]:
    _bad.append(next(r for r in _runs if r[0] == jv))
KM_SIX = [_bad[0], _good[0], _good[1], _good[2], _good[3], _bad[1 if len(_bad) > 1 else 0]]
KM_SIX = [(lab, cen, j) for (_, _, lab, cen, j) in KM_SIX]


def relabel(lab: np.ndarray, cen: np.ndarray):
    """Ordena los grupos para colorear igual que la solución final (por cercanía)."""
    order = [int(np.argmin(((cen - c) ** 2).sum(1))) for c in KM_FINAL_CENTS]
    if len(set(order)) < 3:                    # mínimo local: orden por x del centroide
        order = list(np.argsort(cen[:, 0]))
    m = {o: k for k, o in enumerate(order)}
    return np.array([m[l] for l in lab]), cen[order]


# ── k-means++: probabilidades ∝ D² con la primera semilla fija ──
KMPP_FIRST = int(np.argmin(((KM_X - KM_CENTERS[1]) ** 2).sum(1)))  # dentro del grupo B
KMPP_D2 = ((KM_X - KM_X[KMPP_FIRST]) ** 2).sum(1)
KMPP_P = KMPP_D2 / KMPP_D2.sum()
KMPP_P_BY_GROUP = [float(KMPP_P[KM_TRUE == k].sum()) for k in range(3)]


def kmeans_best(X: np.ndarray, K: int, n_init: int = 30, seed: int = 0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        idx = rng.choice(len(X), K, replace=False)
        h = lloyd(X, X[idx])
        if best is None or h[-1][3] < best[2]:
            best = (h[-1][1], h[-1][2], h[-1][3])
    return best


# ── El codo: J(K) para K = 1…7 ──
ELBOW_K = list(range(1, 8))
ELBOW = {K: kmeans_best(KM_X, K, seed=K) for K in ELBOW_K}
ELBOW_J = [ELBOW[K][2] for K in ELBOW_K]
assert all(b <= a + 1e-9 for a, b in zip(ELBOW_J, ELBOW_J[1:]))

# ── Lunas: donde k-medias falla y el enlace simple acierta ──
_rng = np.random.default_rng(8)
_t = np.linspace(0, math.pi, 22)
MOON_A = np.c_[np.cos(_t), np.sin(_t)] + _rng.normal(0, 0.05, (22, 2))
MOON_B = np.c_[1 - np.cos(_t), 0.45 - np.sin(_t)] + _rng.normal(0, 0.05, (22, 2))
MOONS = np.vstack([MOON_A, MOON_B])
MOONS_TRUE = np.repeat([0, 1], 22)
MOONS_KM = kmeans_best(MOONS, 2, seed=3)

# ── Escala: el mismo conjunto con x en otra unidad ──
_rng = np.random.default_rng(13)
SCALE_X = np.vstack([_rng.normal([1.0, 1.2], [0.28, 0.35], (14, 2)),
                     _rng.normal([1.0, 3.4], [0.28, 0.35], (14, 2))])
SCALE_K = 8.0                      # el eje x se mide en una unidad 8 veces más chica
SCALE_KM0 = kmeans_best(SCALE_X, 2, seed=1)
SCALE_KM1 = kmeans_best(SCALE_X * [SCALE_K, 1.0], 2, seed=1)
SCALE_TRUE = np.repeat([0, 1], 14)

# ── k-medias en 3D ──
_rng = np.random.default_rng(31)
KM3_CENTERS = np.array([[-1.6, -1.1, -0.8], [1.5, -0.9, 0.9], [0.0, 1.6, -0.2]])
KM3_X = np.vstack([_rng.normal(c, 0.42, size=(18, 3)) for c in KM3_CENTERS])
KM3 = kmeans_best(KM3_X, 3, seed=5)

# ── Agrupamiento suave: mezcla de dos gaussianas (EM) ──
_rng = np.random.default_rng(17)
GMM_X = np.vstack([_rng.multivariate_normal([3.0, 4.0], [[0.9, 0.5], [0.5, 0.8]], 22),
                   _rng.multivariate_normal([5.3, 4.6], [[0.7, -0.35], [-0.35, 0.9]], 22)])


def _gauss(X, m, S):
    d = X - m
    Si = np.linalg.inv(S)
    q = np.einsum("ij,jk,ik->i", d, Si, d)
    return np.exp(-q / 2) / (2 * math.pi * math.sqrt(np.linalg.det(S)))


def gmm_em(X, iters=60):
    m = np.array([[2.5, 4.8], [6.0, 4.0]])
    S = np.array([np.eye(2), np.eye(2)])
    pi = np.array([0.5, 0.5])
    for _ in range(iters):
        dens = np.c_[pi[0] * _gauss(X, m[0], S[0]), pi[1] * _gauss(X, m[1], S[1])]
        r = dens / dens.sum(1, keepdims=True)
        nk = r.sum(0)
        pi = nk / len(X)
        m = (r.T @ X) / nk[:, None]
        S = np.array([((r[:, k, None] * (X - m[k])).T @ (X - m[k])) / nk[k] + 1e-6 * np.eye(2)
                      for k in range(2)])
    return r, m, S, pi


GMM_R, GMM_M, GMM_S, GMM_PI = gmm_em(GMM_X)
GMM_AMBIG = int(np.argmin(np.abs(GMM_R[:, 0] - 0.5)))     # el punto más dudoso

# ═══ Video 2 · Jerárquico ═══════════════════════════════════════════════════
HIER_X = np.array([[0.6, 2.9], [1.5, 0.7], [2.3, 1.4], [2.0, 0.4], [6.9, 3.6],
                   [6.2, 2.8], [7.4, 2.6], [4.3, 4.2], [4.6, 1.6]])
HIER_NAMES = [str(i + 1) for i in range(len(HIER_X))]


def agglomerate(X: np.ndarray, linkage: str = "complete"):
    """Aglomerativo ingenuo. Devuelve la lista de fusiones
    [(grupo_a, grupo_b, altura, miembros)] con grupos como tuplas de índices."""
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    groups = [(i,) for i in range(len(X))]
    merges = []

    def link(a, b):
        sub = D[np.ix_(a, b)]
        if linkage == "complete":
            return float(sub.max())
        if linkage == "single":
            return float(sub.min())
        if linkage == "average":
            return float(sub.mean())
        return float(np.linalg.norm(X[list(a)].mean(0) - X[list(b)].mean(0)))   # centroide

    while len(groups) > 1:
        best = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                h = link(groups[i], groups[j])
                if best is None or h < best[0] - 1e-12:
                    best = (h, i, j)
        h, i, j = best
        a, b = groups[i], groups[j]
        merges.append((a, b, h, tuple(sorted(a + b))))
        groups = [g for k, g in enumerate(groups) if k not in (i, j)] + [tuple(sorted(a + b))]
    return merges


def leaf_order(merges) -> list[int]:
    """Orden de hojas: se despliega el árbol desde la raíz (hijo a a la izquierda)."""
    children = {m[3]: (m[0], m[1]) for m in merges}

    def walk(g):
        if len(g) == 1:
            return [g[0]]
        a, b = children[g]
        return walk(a) + walk(b)

    return walk(merges[-1][3])


HIER_MERGES = agglomerate(HIER_X, "complete")
HIER_ORDER = leaf_order(HIER_MERGES)
HIER_D = np.sqrt(((HIER_X[:, None] - HIER_X[None]) ** 2).sum(-1))


def cut_labels(merges, n: int, height: float) -> np.ndarray:
    """Etiquetas al cortar el dendrograma a cierta altura."""
    groups = {(i,): None for i in range(n)}
    for a, b, h, ab in merges:
        if h <= height:
            groups.pop(a, None)
            groups.pop(b, None)
            groups[ab] = None
    lab = np.empty(n, int)
    ordered = sorted(groups, key=lambda g: min(g))
    for k, g in enumerate(ordered):
        lab[list(g)] = k
    return lab


# ── Cuatro enlaces entre dos grupos pequeños ──
LINK_A = np.array([[1.0, 3.2], [2.2, 3.6], [1.5, 4.3]])
LINK_B = np.array([[2.6, 1.4], [3.9, 1.0], [3.3, 0.2]])
_DAB = np.sqrt(((LINK_A[:, None] - LINK_B[None]) ** 2).sum(-1))
LINK_VALUES = {
    "completo": float(_DAB.max()),
    "simple": float(_DAB.min()),
    "promedio": float(_DAB.mean()),
    "centroide": float(np.linalg.norm(LINK_A.mean(0) - LINK_B.mean(0))),
}
LINK_MAX_PAIR = np.unravel_index(_DAB.argmax(), _DAB.shape)
LINK_MIN_PAIR = np.unravel_index(_DAB.argmin(), _DAB.shape)

# ── Distintos enlaces, distintos árboles: lunas ──
MOONS_MERGES = {lk: agglomerate(MOONS, lk) for lk in ("single", "complete", "average")}
MOONS_CUT = {lk: cut_labels(m, len(MOONS), m[-2][2] + 1e-9) for lk, m in MOONS_MERGES.items()}

# ═══ Video 3 · PCA ══════════════════════════════════════════════════════════
# 2D: nube correlacionada (centrada)
_rng = np.random.default_rng(23)
PCA2_X = _rng.multivariate_normal([0, 0], [[2.2, 1.35], [1.35, 1.25]], 40)
PCA2_X -= PCA2_X.mean(0)
PCA2_COV = PCA2_X.T @ PCA2_X / len(PCA2_X)
_l, _v = np.linalg.eigh(PCA2_COV)
PCA2_L = _l[::-1]
PCA2_V = _v[:, ::-1] * np.sign(_v[0, ::-1])                       # primera carga positiva
PCA2_ANGLE = math.degrees(math.atan2(PCA2_V[1, 0], PCA2_V[0, 0]))
PCA2_TOTAL = float(np.trace(PCA2_COV))
ANGLES = np.linspace(0, 180, 181)


def var_along(theta_deg: float, X: np.ndarray = PCA2_X) -> float:
    u = np.array([math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg))])
    return float(((X @ u) ** 2).mean())


VAR_CURVE = np.array([var_along(a) for a in ANGLES])

# 3D: tres grupos cerca de un plano inclinado
_rng = np.random.default_rng(41)
_basis = np.array([[0.80, 0.25, 0.55], [-0.35, 0.92, 0.12]])
_basis[1] -= (_basis[1] @ _basis[0]) / (_basis[0] @ _basis[0]) * _basis[0]
_basis = _basis / np.linalg.norm(_basis, axis=1, keepdims=True)
_n3 = np.cross(_basis[0], _basis[1])
_lat = np.vstack([_rng.normal([-1.7, 0.9], [0.45, 0.35], (18, 2)),
                  _rng.normal([1.6, 1.1], [0.5, 0.35], (18, 2)),
                  _rng.normal([0.1, -1.4], [0.55, 0.3], (18, 2))])
PCA3_GROUP = np.repeat(np.arange(3), 18)
PCA3_X = _lat @ _basis + _rng.normal(0, 0.28, (54, 1)) * _n3
PCA3_X -= PCA3_X.mean(0)
_U, _D, _Vt = np.linalg.svd(PCA3_X, full_matrices=False)
_Vt = _Vt * np.sign(_Vt[:, :1])
_U = PCA3_X @ _Vt.T / _D
PCA3_V = _Vt.T                                    # cargas (columnas)
PCA3_D = _D
PCA3_SCORES = PCA3_X @ PCA3_V                     # = U D
PCA3_PVE = _D ** 2 / (_D ** 2).sum()
PCA3_PROJ = PCA3_SCORES[:, :2] @ PCA3_V[:, :2].T  # sobre el plano PC1–PC2

# Seis materias: dos factores latentes (cuantitativo y verbal)
SUBJECTS = ["Álgebra", "Cálculo", "Física", "Literatura", "Historia", "Filosofía"]
_rng = np.random.default_rng(5)
_q = _rng.normal(0, 1, 120)
_v = 0.45 * _q + np.sqrt(1 - 0.45 ** 2) * _rng.normal(0, 1, 120)
_load = np.array([[0.9, 0.05], [0.85, 0.1], [0.8, 0.0], [0.1, 0.85], [0.0, 0.8], [0.2, 0.75]])
GRADES = np.c_[_q, _v] @ _load.T + _rng.normal(0, 0.45, (120, 6))
GRADES_Z = (GRADES - GRADES.mean(0)) / GRADES.std(0)
_l, _v6 = np.linalg.eigh(GRADES_Z.T @ GRADES_Z / len(GRADES_Z))
GRADES_L = _l[::-1]
GRADES_V = _v6[:, ::-1] * np.sign(_v6[:, ::-1].sum(0))           # PC1 con cargas positivas
if GRADES_V[0, 1] < 0:                                            # PC2: ciencias positivas
    GRADES_V[:, 1] *= -1
GRADES_PVE = GRADES_L / GRADES_L.sum()
GRADES_CUM = np.cumsum(GRADES_PVE)

# Escala: estatura en metros contra peso en kilos
_rng = np.random.default_rng(9)
_h = _rng.normal(1.68, 0.09, 60)
_w = 70 + 55 * (_h - 1.68) + _rng.normal(0, 5.5, 60)
BODY = np.c_[_h, _w]
BODY_C = BODY - BODY.mean(0)


def pc1(X: np.ndarray) -> np.ndarray:
    C = X.T @ X / len(X)
    l, v = np.linalg.eigh(C)
    u = v[:, -1]
    return u * np.sign(u[0]) if abs(u[0]) > 1e-12 else u * np.sign(u[1])


BODY_PC1_RAW = pc1(BODY_C)                                    # casi sólo el peso
BODY_Z = BODY_C / BODY_C.std(0)
BODY_PC1_Z = pc1(BODY_Z)                                      # diagonal: (1, 1)/√2
BODY_CORR = float(np.corrcoef(BODY.T)[0, 1])


if __name__ == "__main__":
    print("k-medias J por media iteración:", [round(j, 1) for j in KM_J_SEQ])
    print("iteraciones:", (len(KM_HIST) - 1) // 2, " J final", round(KM_FINAL_J, 2),
          " a rayas", round(KM_STRIPES_J, 2))
    print("identidad 4 puntos: rayos", SMALL_SPOKES, "pares", SMALL_PAIR_SUM, "W", SMALL_W)
    print("particiones en 3 grupos:", {n: f"{v:.3g}" for n, v in PARTITIONS.items()})
    print("media 1D:", MEAN_1D_M, "SSE", MEAN_1D_SSE)
    print("seis corridas J:", [round(r[2], 2) for r in KM_SIX], " óptimo", round(KM_BEST_J, 2),
          " locales", _local[:4])
    print("k-means++ prob. por grupo (primera semilla en B):", [round(p, 3) for p in KMPP_P_BY_GROUP])
    print("codo:", [round(j, 1) for j in ELBOW_J])
    print("lunas, k-medias acierta:", max((MOONS_KM[0] == MOONS_TRUE).mean(),
                                          (MOONS_KM[0] != MOONS_TRUE).mean()))
    print("lunas, corte en 2:", {k: max((v == MOONS_TRUE).mean(), (v != MOONS_TRUE).mean())
                                 for k, v in MOONS_CUT.items()})
    print("escala: grupos antes", np.bincount(SCALE_KM0[0]), "después", np.bincount(SCALE_KM1[0]))
    print("GMM medias", GMM_M.round(2), "pesos", GMM_PI.round(2), "dudoso",
          GMM_AMBIG, GMM_R[GMM_AMBIG].round(2))
    print("jerárquico (completo):", [(m[0], m[1], round(m[2], 2)) for m in HIER_MERGES])
    print("orden de hojas:", [i + 1 for i in HIER_ORDER])
    print("enlaces:", {k: round(v, 2) for k, v in LINK_VALUES.items()})
    print("PCA 2D: λ", PCA2_L.round(3), "ángulo", round(PCA2_ANGLE, 1), "total", round(PCA2_TOTAL, 3))
    print("PCA 3D: PVE", PCA3_PVE.round(3), "cargas PC1", PCA3_V[:, 0].round(2))
    print("materias: PVE", GRADES_PVE.round(3), "acum", GRADES_CUM.round(3))
    print("  PC1", GRADES_V[:, 0].round(2), " PC2", GRADES_V[:, 1].round(2))
    print("cuerpo: PC1 sin escalar", BODY_PC1_RAW.round(3), " estandarizado", BODY_PC1_Z.round(3),
          " r", round(BODY_CORR, 2))
