"""Datos y cálculos de la clase. Todo número que aparece en pantalla sale de aquí.

Ejemplos:

- **jugadores** (sintéticos, inspirados en el ejemplo clásico de salarios de
  béisbol): años en la liga y hits de la temporada → log del salario. Con ellos
  se construye el árbol de regresión, su superficie en escalones, la búsqueda
  voraz, la poda con validación cruzada, el bagging y el boosting en 3D;
- **jugadores con nueve estadísticas** (las dos anteriores y siete más, varias
  correlacionadas): importancia de variables y bosques aleatorios;
- nodos de conteos pequeños para comparar error, Gini y entropía;
- dos mundos de clasificación (frontera lineal y frontera en caja) para
  comparar un árbol con la regresión logística;
- las cinco casas de ``capitulo_xgboost.qmd`` (las mismas de la clase 06-07)
  para la primera ronda de XGBoost.

Incluye un CART de regresión y de clasificación en NumPy (crecimiento voraz,
submuestreo de variables, poda de costo-complejidad) y una regresión logística
por Newton. ``python -m sections.data`` imprime el resumen del guion docente.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb, exp, log, log2

import numpy as np

# ============================================================================
# 0. Utilidades
# ============================================================================


def rss(y) -> float:
    y = np.asarray(y, float)
    return float(np.sum((y - y.mean()) ** 2)) if len(y) else 0.0


def gini(counts) -> float:
    n = sum(counts)
    return float(1 - sum((c / n) ** 2 for c in counts)) if n else 0.0


def entropy(counts) -> float:
    n = sum(counts)
    return float(-sum(c / n * log2(c / n) for c in counts if c)) if n else 0.0


def miscls(counts) -> float:
    n = sum(counts)
    return float(1 - max(counts) / n) if n else 0.0


# ============================================================================
# 1. Árbol (regresión con RSS o clasificación con Gini)
# ============================================================================
@dataclass
class Node:
    idx: np.ndarray
    value: float                 # media (regresión) o proporción de clase 1
    impurity: float              # RSS del nodo (regresión) o n·Gini (clasificación)
    depth: int
    feature: int | None = None
    threshold: float | None = None
    left: "Node | None" = None
    right: "Node | None" = None
    gain: float = 0.0            # reducción de impureza de su corte

    @property
    def is_leaf(self) -> bool:
        return self.left is None

    @property
    def n(self) -> int:
        return len(self.idx)


def _imp(y, kind):
    if kind == "reg":
        return rss(y)
    k1 = int(np.sum(y == 1))
    return len(y) * gini((len(y) - k1, k1))


def best_split(X, y, idx, features, kind="reg", min_leaf=1):
    """Mejor (variable, umbral, reducción) entre ``features``; umbral = punto medio."""
    parent = _imp(y[idx], kind)
    best = None
    for f in features:
        vals = X[idx, f]
        o = np.argsort(vals, kind="stable")
        v, yy = vals[o], y[idx][o]
        n = len(v)
        if kind == "reg":
            cs, cs2 = np.cumsum(yy), np.cumsum(yy ** 2)
        else:
            c1 = np.cumsum(yy == 1)
        for k in range(min_leaf, n - min_leaf + 1):
            if k >= n or v[k] <= v[k - 1] + 1e-9:
                continue
            if kind == "reg":
                sl, sl2 = cs[k - 1], cs2[k - 1]
                sr, sr2 = cs[-1] - sl, cs2[-1] - sl2
                child = (sl2 - sl * sl / k) + (sr2 - sr * sr / (n - k))
            else:
                l1 = c1[k - 1]
                r1 = c1[-1] - l1
                child = k * gini((k - l1, l1)) + (n - k) * gini((n - k - r1, r1))
            g = parent - child
            if best is None or g > best[2] + 1e-12:
                best = (int(f), float((v[k - 1] + v[k]) / 2), float(g))
    return best


def grow(X, y, *, kind="reg", idx=None, depth=0, max_depth=None, min_leaf=1,
         max_features=None, rng=None) -> Node:
    idx = np.arange(len(y)) if idx is None else idx
    yy = y[idx]
    node = Node(idx, float(yy.mean()), _imp(yy, kind), depth)
    if (max_depth is not None and depth >= max_depth) or node.impurity <= 1e-12 \
            or len(idx) < 2 * min_leaf:
        return node
    p = X.shape[1]
    feats = list(range(p))
    if max_features is not None and max_features < p:
        feats = sorted(rng.choice(p, max_features, replace=False))
    s = best_split(X, y, idx, feats, kind, min_leaf)
    if s is None or s[2] <= 1e-12:
        return node
    node.feature, node.threshold, node.gain = s
    li, ri = idx[X[idx, s[0]] <= s[1]], idx[X[idx, s[0]] > s[1]]
    kw = dict(kind=kind, max_depth=max_depth, min_leaf=min_leaf, max_features=max_features,
              rng=rng)
    node.left = grow(X, y, idx=li, depth=depth + 1, **kw)
    node.right = grow(X, y, idx=ri, depth=depth + 1, **kw)
    return node


def leaves(node: Node) -> list[Node]:
    return [node] if node.is_leaf else leaves(node.left) + leaves(node.right)


def internal(node: Node) -> list[Node]:
    return [] if node.is_leaf else [node] + internal(node.left) + internal(node.right)


def predict(node: Node, X) -> np.ndarray:
    X = np.atleast_2d(X)
    out = np.empty(len(X))
    for i, x in enumerate(X):
        t = node
        while not t.is_leaf:
            t = t.left if x[t.feature] <= t.threshold else t.right
        out[i] = t.value
    return out


def copy_tree(node: Node) -> Node:
    c = Node(node.idx, node.value, node.impurity, node.depth, node.feature, node.threshold,
             gain=node.gain)
    if not node.is_leaf:
        c.left, c.right = copy_tree(node.left), copy_tree(node.right)
    return c


def tree_rss(node: Node) -> float:
    return sum(l.impurity for l in leaves(node))


def pruning_path(root: Node):
    """Ruta anidada [(α, árbol)] del eslabón más débil con costo RSS + α|T|."""
    tree = copy_tree(root)
    path = [(0.0, copy_tree(tree))]
    while not tree.is_leaf:
        links = [((t.impurity - tree_rss(t)) / (len(leaves(t)) - 1), t) for t in internal(tree)]
        a = min(g for g, _ in links)
        for g, t in links:
            if g <= a + 1e-9:
                t.left = t.right = None
                t.feature = t.threshold = None
        path.append((float(a), copy_tree(tree)))
    return path


def prune_at(root: Node, alpha: float) -> Node:
    best = None
    for a, t in pruning_path(root):
        if a <= alpha + 1e-12:
            best = t
    return best


def boxes(node: Node, box) -> list[tuple]:
    """Hojas como (x0, x1, y0, y1, valor) para un árbol sobre dos variables."""
    if node.is_leaf:
        return [(*box, node.value)]
    x0, x1, y0, y1 = box
    t = node.threshold
    if node.feature == 0:
        return boxes(node.left, (x0, t, y0, y1)) + boxes(node.right, (t, x1, y0, y1))
    return boxes(node.left, (x0, x1, y0, t)) + boxes(node.right, (x0, x1, t, y1))


# ============================================================================
# 2. Jugadores: años y hits → log(salario)
# ============================================================================
YEARS_RANGE = (0.0, 20.0)
HITS_RANGE = (0.0, 240.0)
BOX = (*YEARS_RANGE, *HITS_RANGE)
T_YEARS, T_HITS = 4.5, 117.5
LEVELS = (5.1, 6.0, 6.7)
NOISE = 0.22


def salary_truth(a, h):
    a, h = np.asarray(a, float), np.asarray(h, float)
    return np.where(a < T_YEARS, LEVELS[0], np.where(h < T_HITS, LEVELS[1], LEVELS[2]))


def make_players(n, seed):
    rng = np.random.default_rng(seed)
    years = rng.integers(1, 20, n).astype(float)
    years[: n // 4] = rng.integers(1, 5, n // 4)          # muchos novatos, como en la liga
    hits = np.clip(rng.normal(115, 45, n), 20, 225).round()
    y = salary_truth(years, hits) + rng.normal(0, NOISE, n)
    return np.column_stack([years, hits]), y.round(2)


PX, PY = make_players(40, 11)           # los 40 jugadores que se ven en pantalla
PXT, PYT = make_players(2000, 99)       # prueba (sólo para medir el error)
NEW_PLAYER = (7.0, 150.0)

PLAYER_FULL = grow(PX, PY)               # árbol sin freno: una hoja por jugador
PLAYER_PATH = pruning_path(PLAYER_FULL)


def tree_with_leaves(k: int) -> Node:
    """Subárbol de la ruta de poda con k hojas (o el primero con menos)."""
    for a, t in PLAYER_PATH:
        if len(leaves(t)) <= k:
            return t
    return PLAYER_PATH[-1][1]


PLAYER_TREE3 = tree_with_leaves(3)


def scan_rss(X, y, idx, f):
    """RSS de cada umbral posible de la variable f sobre los ejemplos ``idx``."""
    vals = np.unique(X[idx, f])
    out = []
    for a, b in zip(vals, vals[1:]):
        t = (a + b) / 2
        L, R = idx[X[idx, f] <= t], idx[X[idx, f] > t]
        out.append((float(t), rss(y[L]) + rss(y[R])))
    return out


ALL = np.arange(len(PY))
RSS_ROOT = rss(PY)
SCAN_YEARS = scan_rss(PX, PY, ALL, 0)
SCAN_HITS = scan_rss(PX, PY, ALL, 1)
BEST_YEARS = min(SCAN_YEARS, key=lambda s: s[1])
BEST_HITS = min(SCAN_HITS, key=lambda s: s[1])
RIGHT = ALL[PX[:, 0] > BEST_YEARS[0]]
SCAN_RIGHT_HITS = scan_rss(PX, PY, RIGHT, 1)


def bell_number(n: int) -> int:
    """Número de particiones de un conjunto de n elementos (sin restricción)."""
    row = [1]
    for _ in range(n - 1):
        new = [row[-1]]
        for v in row:
            new.append(new[-1] + v)
        row = new
    return row[-1]


# --- Miopía voraz: un XOR de doce puntos ------------------------------------
XOR_PTS = [(0.8, 0.9, 0), (1.3, 1.4, 0), (1.1, 0.5, 0), (2.8, 2.7, 0), (3.3, 3.2, 0),
           (2.6, 3.4, 0), (0.7, 3.1, 1), (1.4, 2.6, 1), (1.0, 3.5, 1), (2.7, 0.6, 1),
           (3.4, 1.2, 1), (3.0, 1.5, 1)]
XOR_X = np.array([[a, b] for a, b, _ in XOR_PTS])
XOR_Y = np.array([c for *_, c in XOR_PTS], float)


def xor_gini_after(t1=2.0, t2=2.0):
    """Gini ponderado: raíz, tras cortar x₁ = t1 y tras cortar además x₂ = t2."""
    def counts(mask):
        k = int(XOR_Y[mask].sum())
        return (int(mask.sum()) - k, k)
    n = len(XOR_Y)
    allm = np.ones(n, bool)
    L, R = XOR_X[:, 0] <= t1, XOR_X[:, 0] > t1
    g0 = gini(counts(allm))
    g1 = sum(m.sum() / n * gini(counts(m)) for m in (L, R))
    g2 = sum(m.sum() / n * gini(counts(m)) for side in (L, R)
             for m in (side & (XOR_X[:, 1] <= t2), side & (XOR_X[:, 1] > t2)))
    return g0, g1, g2


XOR_GINI = xor_gini_after()


# --- Validación cruzada para α (algoritmo 8.1) ------------------------------
K_FOLDS = 5


def cv_curve(X, y, k=K_FOLDS, seed=3):
    """Errores de entrenamiento, validación cruzada y prueba por tamaño del árbol."""
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(y)), k)
    path = pruning_path(grow(X, y))
    alphas = [a for a, _ in path]
    # α representativo de cada intervalo: media geométrica de extremos consecutivos
    reps = [np.sqrt(max(a, 1e-6) * max(b, 1e-6)) for a, b in zip(alphas, alphas[1:])]
    reps.append(alphas[-1] * 1.5 + 1e-6)
    sizes = [len(leaves(prune_at(grow(X, y), r))) for r in reps]
    cv = np.zeros(len(reps))
    for f in folds:
        tr = np.setdiff1d(np.arange(len(y)), f)
        full = grow(X[tr], y[tr])
        for j, r in enumerate(reps):
            t = prune_at(full, r)
            cv[j] += np.sum((predict(t, X[f]) - y[f]) ** 2)
    cv /= len(y)
    train = [float(np.mean((predict(prune_at(grow(X, y), r), X) - y) ** 2)) for r in reps]
    test = [float(np.mean((predict(prune_at(grow(X, y), r), PXT) - PYT) ** 2)) for r in reps]
    return dict(sizes=sizes, alphas=reps, cv=cv.tolist(), train=train, test=test, folds=folds)


CV = cv_curve(PX, PY)
CV_BEST = int(np.argmin(CV["cv"]))

# ============================================================================
# 3. Clasificación: error, Gini y entropía
# ============================================================================
PARENT = (40, 40)
SPLIT_A = ((30, 10), (10, 30))
SPLIT_B = ((20, 40), (20, 0))


def weighted(split, f):
    n = sum(sum(c) for c in split)
    return sum(sum(c) / n * f(c) for c in split)


SAME_PARENT = (8, 2)                    # (No, Sí): predice No
SAME_SPLIT = ((5, 0), (3, 2))           # ambas hojas predicen No


def gini3(p1, p2):
    p3 = 1 - p1 - p2
    return 1 - p1 ** 2 - p2 ** 2 - p3 ** 2


def entropy3(p1, p2):
    p3 = 1 - p1 - p2
    return -sum(p * log2(p) for p in (p1, p2, p3) if p > 1e-12)


# ============================================================================
# 4. Árbol contra modelo lineal: dos mundos
# ============================================================================


def logistic_fit(X, y, iters=40, lam=1e-3):
    A = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-A @ w))
        g = A.T @ (p - y) + lam * w
        H = A.T @ (A * (p * (1 - p))[:, None]) + lam * np.eye(len(w))
        w -= np.linalg.solve(H, g)
    return w


def world(kind, n, seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, (n, 2)).round(2)
    if kind == "lineal":
        y = (X[:, 1] > 0.5 * X[:, 0] - 0.5).astype(int)
    else:
        y = ((X[:, 0] < -1) | (X[:, 1] > 1)).astype(int)
    flip = rng.uniform(size=n) < 0.05
    y[flip] = 1 - y[flip]
    return X, y


WORLDS = {}
for _kind, _seed in (("lineal", 5), ("caja", 8)):
    _X, _y = world(_kind, 120, _seed)
    _Xt, _yt = world(_kind, 4000, _seed + 100)
    _w = logistic_fit(_X, _y)
    _t = grow(_X, _y.astype(float), kind="clf", max_depth=4, min_leaf=5)
    _pl = (np.column_stack([np.ones(len(_Xt)), _Xt]) @ _w > 0).astype(int)
    _pt = (predict(_t, _Xt) > 0.5).astype(int)
    WORLDS[_kind] = dict(X=_X, y=_y, w=_w, tree=_t, acc_lin=float(np.mean(_pl == _yt)),
                         acc_tree=float(np.mean(_pt == _yt)))

# ============================================================================
# 5. Varianza de la media, bootstrap y bagging
# ============================================================================


def mean_sampling(n, reps=4000, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, (reps, n)).mean(1)


def var_mean(B: float, rho: float, sigma2: float = 1.0) -> float:
    return rho * sigma2 + (1 - rho) * sigma2 / B


URN = list("ABCDEFGH")
URN_SEED = 19


def bootstrap_draw(seed=URN_SEED, n=8):
    rng = np.random.default_rng(seed)
    return [URN[i] for i in rng.integers(0, n, n)]


BOOT_DRAW = bootstrap_draw()
BOOT_OOB = [c for c in URN if c not in BOOT_DRAW]


def oob_fraction(n: int) -> float:
    return (1 - 1 / n) ** n


BAG_B = 100
BAG_SEED = 21


def bagged(X, y, B=BAG_B, seed=BAG_SEED, max_features=None, kind="reg", min_leaf=1):
    """Árboles de un ensamble con remuestreo bootstrap; guarda los índices usados."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        idx = rng.integers(0, len(y), len(y))
        t = grow(X[idx], y[idx], kind=kind, max_features=max_features, rng=rng,
                 min_leaf=min_leaf)
        out.append((t, np.unique(idx)))
    return out


PLAYER_BAG = bagged(PX, PY)


def bag_predict(trees, X, B=None):
    trees = trees[:B] if B else trees
    return np.mean([predict(t, X) for t, _ in trees], axis=0)


def test_mse(pred) -> float:
    return float(np.mean((pred - PYT) ** 2))


MSE_ONE_FULL = test_mse(predict(PLAYER_FULL, PXT))
MSE_BAG = {B: test_mse(bag_predict(PLAYER_BAG, PXT, B)) for B in (1, 2, 5, 10, 25, 100)}


def oob_prediction(i: int, trees=PLAYER_BAG):
    preds = [float(predict(t, PX[i:i + 1])[0]) for t, used in trees if i not in used]
    return preds


def oob_mse(trees=PLAYER_BAG):
    err = []
    for i in range(len(PY)):
        p = oob_prediction(i, trees)
        if p:
            err.append((np.mean(p) - PY[i]) ** 2)
    return float(np.mean(err))


OOB_MSE = oob_mse()
OOB_PLAYER = 5

# Inestabilidad: tres muestras bootstrap → tres árboles de 5 hojas distintos.


def bootstrap_trees3(seeds=(1, 2, 3)):
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        idx = rng.integers(0, len(PY), len(PY))
        full = grow(PX[idx], PY[idx])
        path = pruning_path(full)
        t3 = next(t for a, t in path if len(leaves(t)) <= 5)
        out.append((idx, t3))
    return out


BOOT3 = bootstrap_trees3((2, 4, 6))

# ============================================================================
# 6. Nueve estadísticas: importancia de variables y bosques aleatorios
# ============================================================================
STATS = ["años", "hits", "carreras", "bases", "impulsadas", "partidos", "asistencias",
         "errores", "estatura"]


SKILL_NOISE = 1.0


def make_stats(n, seed):
    """Años y una habilidad latente que se ve a través de cuatro estadísticas ruidosas
    (hits, carreras, bases por bolas, impulsadas): predictores fuertes y correlacionados."""
    rng = np.random.default_rng(seed)
    years = rng.integers(1, 20, n).astype(float)
    years[: n // 4] = rng.integers(1, 5, n // 4)
    skill = rng.normal(0, 1, n)
    k = np.sqrt(1 + SKILL_NOISE ** 2)

    def proxy(mu, sd):
        return mu + sd * (skill + SKILL_NOISE * rng.normal(0, 1, n)) / k

    hits = np.clip(proxy(115, 45), 20, 225).round()
    runs, walks, rbi = proxy(52, 14), proxy(30, 12), proxy(46, 15)
    games = 8 * years + rng.normal(0, 20, n)
    assists, errors, height = rng.normal(80, 40, n), rng.normal(8, 4, n), rng.normal(185, 6, n)
    y = 5.2 + 0.9 * (years > 4.5) + 0.5 * np.tanh(skill) + rng.normal(0, 0.25, n)
    X = np.column_stack([years, hits, runs, walks, rbi, games, assists, errors, height])
    return X.round(1), y


SX, SY = make_stats(150, 31)
SXT, SYT = make_stats(2000, 77)
P_STATS = SX.shape[1]


def importance(trees, p=P_STATS):
    imp = np.zeros(p)
    for t, _ in trees:
        for node in internal(t):
            imp[node.feature] += node.gain
    return 100 * imp / imp.max()


def forest_curve(m, B=150, seed=5):
    trees = bagged(SX, SY, B=B, seed=seed, max_features=m, min_leaf=3)
    preds = np.array([predict(t, SXT) for t, _ in trees])
    cum = np.cumsum(preds, axis=0) / np.arange(1, B + 1)[:, None]
    err = np.mean((cum - SYT) ** 2, axis=1)
    single = np.mean((preds - SYT) ** 2, axis=1)
    # correlación media entre predicciones de árboles distintos (en los datos de prueba)
    c = np.corrcoef(preds[:40])
    rho = float((c.sum() - 40) / (40 * 39))
    return dict(err=err.tolist(), single=float(single.mean()), rho=rho, trees=trees)


FOREST_M = {"p": P_STATS, "p/2": P_STATS // 2, "√p": 3}
FOREST = {k: forest_curve(m) for k, m in FOREST_M.items()}
IMPORTANCE = importance(FOREST["p"]["trees"])
ROOT_FEATURES = {k: [t.feature for t, _ in v["trees"][:12]] for k, v in FOREST.items()}

# ============================================================================
# 7. Boosting y la primera ronda de XGBoost
# ============================================================================
ETA = 0.3


def boost_players(rounds=30, eta=ETA, depth=2):
    F = np.full(len(PY), PY.mean())
    hist = [float(np.sum((PY - F) ** 2))]
    trees = []
    for _ in range(rounds):
        r = PY - F
        t = grow(PX, r, max_depth=depth)
        trees.append(t)
        F = F + eta * predict(t, PX)
        hist.append(float(np.sum((PY - F) ** 2)))
    return dict(f0=float(PY.mean()), trees=trees, rss=hist)


BOOST = boost_players()


def boost_predict(X, m, b=BOOST, eta=ETA):
    out = np.full(len(np.atleast_2d(X)), b["f0"])
    for t in b["trees"][:m]:
        out = out + eta * predict(t, X)
    return out


# Las cinco casas de la clase 06-07
GB_X = np.array([1, 2, 3, 4, 5], float)
GB_Y = np.array([2, 4, 9, 10, 15], float)
LAMBDA = 1.0
F0 = float(GB_Y.mean())
G_I = F0 - GB_Y          # g_i = F − y con pérdida ½(y − F)²
H_I = np.ones(5)         # h_i = 1


def leaf_weight(G, H, lam=LAMBDA):
    return -G / (H + lam)


def leaf_score(G, H, lam=LAMBDA):
    """Reducción del objetivo de una hoja óptima: G²/(H+λ) (sin el ½)."""
    return G * G / (H + lam)


def xgb_gain(k, lam=LAMBDA, gamma=0.0):
    GL, GR = float(G_I[:k].sum()), float(G_I[k:].sum())
    HL, HR = float(H_I[:k].sum()), float(H_I[k:].sum())
    g = 0.5 * (leaf_score(GL, HL, lam) + leaf_score(GR, HR, lam)
               - leaf_score(GL + GR, HL + HR, lam)) - gamma
    return GL, GR, HL, HR, g


XGB_GAINS = [(k + 0.5, *xgb_gain(k)) for k in range(1, 5)]
XGB_BEST = max(XGB_GAINS, key=lambda z: z[-1])
XGB_GL, XGB_GR = XGB_BEST[1], XGB_BEST[2]
XGB_HL, XGB_HR = XGB_BEST[3], XGB_BEST[4]


def leaf_objective(wl, wr, lam=LAMBDA):
    return (XGB_GL * wl + 0.5 * (XGB_HL + lam) * wl ** 2
            + XGB_GR * wr + 0.5 * (XGB_HR + lam) * wr ** 2)


def logloss(F, y=1):
    p = 1 / (1 + exp(-F))
    return -(y * log(p) + (1 - y) * log(1 - p))


def logloss_taylor(F, F0=-0.3, y=1):
    p = 1 / (1 + exp(-F0))
    g, h = p - y, p * (1 - p)
    d = F - F0
    return logloss(F0, y) + g * d + 0.5 * h * d * d


TAYLOR_F0 = -0.3

# ============================================================================
# 8. Ejercicio final
# ============================================================================
EX_NODE = (6, 6)                         # (No, Sí)
EX_SPLIT = ((5, 1), (1, 5))
EX_RHO, EX_S2, EX_B = 0.3, 4.0, 50
EX_G, EX_H = -6.0, 3.0


def exercise():
    g_parent = gini(EX_NODE)
    g_split = weighted(EX_SPLIT, gini)
    v = var_mean(EX_B, EX_RHO, EX_S2)
    w = leaf_weight(EX_G, EX_H)
    return dict(g_parent=g_parent, g_split=g_split, drop=g_parent - g_split, var=v,
                var_inf=EX_RHO * EX_S2, w=w, w0=-EX_G / EX_H)


# ============================================================================
def summary() -> None:
    print(f"Jugadores: n={len(PY)}  RSS raíz={RSS_ROOT:.2f}  media={PY.mean():.2f}")
    print(f"  mejor corte años  {BEST_YEARS}  mejor corte hits {BEST_HITS}")
    print(f"  derecha: mejor hits {min(SCAN_RIGHT_HITS, key=lambda s: s[1])}")
    t3 = PLAYER_TREE3
    print("  árbol 3 hojas:", [(n.feature, n.threshold) for n in internal(t3)],
          [round(l.value, 2) for l in leaves(t3)], [l.n for l in leaves(t3)],
          f"RSS={tree_rss(t3):.2f}")
    print(f"  árbol completo: {len(leaves(PLAYER_FULL))} hojas, RSS={tree_rss(PLAYER_FULL):.3f}"
          f"  MSE prueba {MSE_ONE_FULL:.3f}")
    print("  ruta de poda:", [(round(a, 3), len(leaves(t))) for a, t in PLAYER_PATH])
    print("  CV:", [(s, round(c, 3), round(tr, 3), round(te, 3)) for s, c, tr, te in
                    zip(CV["sizes"], CV["cv"], CV["train"], CV["test"])], "mejor", CV_BEST)
    print("  Bell(40)=", f"{bell_number(40):.3e}", " Bell(10)=", bell_number(10))
    print("Error/Gini/entropía A:", [round(weighted(SPLIT_A, f), 3) for f in (miscls, gini, entropy)],
          " B:", [round(weighted(SPLIT_B, f), 3) for f in (miscls, gini, entropy)],
          " padre", [round(f(PARENT), 3) for f in (miscls, gini, entropy)])
    print("XOR Gini:", [round(v, 3) for v in XOR_GINI])
    print("Mismo voto:", [round(f(SAME_PARENT), 3) for f in (miscls, gini)],
          [round(weighted(SAME_SPLIT, f), 3) for f in (miscls, gini)])
    for k, w in WORLDS.items():
        print(f"Mundo {k}: logística {w['acc_lin']:.3f}  árbol {w['acc_tree']:.3f}  "
              f"hojas {len(leaves(w['tree']))}")
    print("Var media:", {n: round(float(np.var(mean_sampling(n))), 3) for n in (1, 4, 16)})
    print("Bootstrap:", BOOT_DRAW, "OOB", BOOT_OOB,
          {n: round(oob_fraction(n), 3) for n in (8, 40, 1000)})
    print("Bagging MSE:", {k: round(v, 3) for k, v in MSE_BAG.items()}, " un árbol completo",
          round(MSE_ONE_FULL, 3), " OOB", round(OOB_MSE, 3), " ruido²", NOISE ** 2)
    print("  OOB jugador", OOB_PLAYER, PX[OOB_PLAYER], PY[OOB_PLAYER],
          len(oob_prediction(OOB_PLAYER)), round(float(np.mean(oob_prediction(OOB_PLAYER))), 3))
    for idx, t in BOOT3:
        print("  bootstrap árbol:", [(STATS[n.feature], n.threshold) for n in internal(t)])
    print("Importancia:", dict(zip(STATS, np.round(IMPORTANCE, 1))))
    for k, v in FOREST.items():
        e = v["err"]
        print(f"Bosque m={k}: 1 árbol {e[0]:.3f}  10 {e[9]:.3f}  50 {e[49]:.3f}  200 {e[-1]:.3f}"
              f"  ρ={v['rho']:.2f}  raíces {[STATS[f] for f in ROOT_FEATURES[k]]}")
    print("Boosting RSS:", [round(v, 2) for v in BOOST["rss"][:6]], "…", round(BOOST["rss"][-1], 2),
          " MSE prueba 30 rondas", round(test_mse(boost_predict(PXT, 30)), 3))
    print("XGB casas g =", G_I, " ganancias", [(c, round(g, 2)) for c, *_, g in XGB_GAINS])
    print("  hojas λ=1:", leaf_weight(XGB_GL, XGB_HL), leaf_weight(XGB_GR, XGB_HR),
          " λ=0:", leaf_weight(XGB_GL, XGB_HL, 0), leaf_weight(XGB_GR, XGB_HR, 0))
    print("  log-loss en F0:", round(logloss(TAYLOR_F0), 4))
    print("Ejercicio:", {k: round(v, 4) for k, v in exercise().items()})


if __name__ == "__main__":
    summary()
