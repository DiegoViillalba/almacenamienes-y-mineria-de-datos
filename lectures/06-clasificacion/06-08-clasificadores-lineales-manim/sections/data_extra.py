"""Números de los actos añadidos: marco de pérdida, descenso de gradiente, SVM,
regularización y softmax.

Todo lo que aparece en pantalla sale de aquí (y se contrasta en
``validar_calculos.py``), de modo que ninguna cifra se escribe a mano en las
escenas. Se reutilizan los seis estudiantes de ``data.py``.
"""
from __future__ import annotations

from math import exp, log

import numpy as np
from scipy.optimize import minimize

from sections.data import (HX, HYPM, LOG0, LOG1, OLS0, OLS1, TWO, XH, sigma)

# ---------------------------------------------------------------------------
# Marco: pérdida 0–1 y cuadrática de los seis estudiantes con la recta de MCO
# ---------------------------------------------------------------------------
Z_OLS = OLS0 + OLS1 * HX                       # puntajes ŷ = −1.4 + 0.4 x
PRED_OLS = np.where(Z_OLS > 0, 1, -1)
LOSS01 = (PRED_OLS != HYPM).astype(float)       # 0 si acierta, 1 si falla
LOSS_SQ = (Z_OLS - HYPM) ** 2
RISK01 = float(LOSS01.mean())                   # 2/6
RISK_SQ = float(LOSS_SQ.mean())                 # 3.2/6

# Truco del sesgo: w̃ = [w; b], x̃ = [x; 1]
BW = np.array([2.0, -1.0])
BB = -3.0
BX = np.array([3.0, 1.0])

# ---------------------------------------------------------------------------
# MCO en forma matricial (los seis estudiantes)
# ---------------------------------------------------------------------------
XMAT = XH                                       # filas (1, x_i)
RESID = XMAT @ np.array([OLS0, OLS1]) - HYPM    # Xw − y
SSE = float(RESID @ RESID)                      # 3.2
XTX = XMAT.T @ XMAT                             # [[6, 21], [21, 91]]
XTY = XMAT.T @ HYPM                             # (0, 7)
GRAD_OLS0 = 2 * XMAT.T @ (XMAT @ np.zeros(2) - HYPM) / 6   # ∇ de (1/n)‖Xw − y‖² en 0

# ---------------------------------------------------------------------------
# Un parámetro: pendiente w de los estudiantes centrados (x_c = horas − 3.5)
# ---------------------------------------------------------------------------
XC = HX - HX.mean()                              # −2.5 … 2.5
Q_CURV = 2 * float(np.mean(XC ** 2))              # L'' de la parábola = 5.83
Q_W = float(np.mean(XC * HYPM) / np.mean(XC ** 2))   # 0.4
Q_MIN = float(np.mean((Q_W * XC - HYPM) ** 2))    # 0.533


def q_loss(w):
    w = np.asarray(w, float)
    return np.mean((w[..., None] * XC - HYPM) ** 2, axis=-1)


def q_grad(w):
    return float(np.mean(2 * XC * (w * XC - HYPM)))


def l_loss(w):
    w = np.asarray(w, float)
    m = HYPM * w[..., None] * XC
    return np.mean(np.logaddexp(0.0, -m), axis=-1)


def l_grad(w: float) -> float:
    m = HYPM * w * XC
    return float(np.mean(-HYPM * XC * sigma(-m)))


def l_curv(w: float) -> float:
    m = HYPM * w * XC
    s = sigma(m)
    return float(np.mean(XC ** 2 * s * (1 - s)))


def _newton_1d(w=1.0):
    for _ in range(60):
        w -= l_grad(w) / l_curv(w)
    return w


L_W = _newton_1d()                                # 1.214
L_MIN = float(l_loss(np.array(L_W)))
L_MAX_CURV = 0.25 * float(np.mean(XC ** 2))       # cota de la curvatura: 0.729
L_ETA = 1.0 / L_MAX_CURV                          # paso de descenso para la logística
Q_ETA = 1.0 / Q_CURV                              # paso exacto para la parábola
TOL = 0.02


def gd_path(grad, w0: float, eta: float, tol: float = TOL, target: float = 0.0,
            max_steps: int = 400):
    """Iterados de w ← w − η∇ hasta quedar a ``tol`` del objetivo."""
    w = float(w0)
    path = [w]
    while abs(w - target) > tol and len(path) <= max_steps:
        w = w - eta * grad(w)
        path.append(w)
    return path


START_W = [-3.0, 2.0, 6.0]
Q_PATHS = [gd_path(q_grad, w0, Q_ETA, target=Q_W) for w0 in START_W]
L_PATHS = [gd_path(l_grad, w0, L_ETA, target=L_W) for w0 in START_W]

# Pasos de η en la parábola (los cuatro paneles)
ETA_FACTORS = [0.5, 1.0, 1.9, 2.1]


def q_iterates(factor: float, w0: float = -1.4, n: int = 7):
    w = w0
    out = [w]
    for _ in range(n):
        w = w - factor * Q_ETA * q_grad(w)
        out.append(w)
    return out


# ---------------------------------------------------------------------------
# Pérdida logística con y ∈ {−1, +1} sobre los seis estudiantes (β0, β1 de MCO logística)
# ---------------------------------------------------------------------------
Z_LOG = LOG0 + LOG1 * HX
M_LOG = HYPM * Z_LOG                              # margen y·z
LOSS_LOG = np.logaddexp(0.0, -M_LOG)              # −log σ(y z)
RISK_LOG = float(LOSS_LOG.mean())                 # debe valer LOG_LOSS (0.413)

# Gradientes por estudiante en β = 0 (modelo con intercepto): −σ(−m) y x̃
G_I0 = np.array([-sigma(0.0) * y * x for y, x in zip(HYPM, XH)])   # (6, 2)
G_MEAN0 = G_I0.mean(0)                                              # (0, −0.583)
MINIBATCH = [1, 4]                                                  # estudiantes 2 y 5
G_MB0 = G_I0[MINIBATCH].mean(0)

# Perceptrón con los mismos estudiantes y la recta de MCO
M_OLS = HYPM * Z_OLS                              # −0.2 en 3 h y 4 h
HINGE_P = np.maximum(0.0, -M_OLS)
XT3, XT4 = XH[2], XH[3]


def log_odds_example(x: float = 0.5, mu: float = 1.0):
    """Dos gaussianas N(−μ, 1) y N(μ, 1) con previas iguales."""
    def pdf(v, m):
        return exp(-0.5 * (v - m) ** 2) / (2 * np.pi) ** 0.5
    p1, p0 = pdf(x, mu), pdf(x, -mu)
    return p1, p0, log(p1 / p0), p1 / (p1 + p0)


# ---------------------------------------------------------------------------
# SVM
# ---------------------------------------------------------------------------
def _hard_svm(pts):
    X = np.array([(x, y) for x, y, _ in pts])
    Y = np.array([c for *_, c in pts], float)
    cons = [{"type": "ineq", "fun": lambda p, i=i: Y[i] * (X[i] @ p[:2] + p[2]) - 1}
            for i in range(len(pts))]
    res = minimize(lambda p: 0.5 * p[:2] @ p[:2], np.array([0.5, 0.5, -3.0]),
                   constraints=cons, method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
    w, b = res.x[:2], float(res.x[2])
    sv = [i for i in range(len(pts)) if abs(Y[i] * (X[i] @ w + b) - 1) < 1e-4]
    return w, b, sv


SVM_W, SVM_B, SVM_SV = _hard_svm(TWO)
SVM_MARGIN = 1.0 / float(np.linalg.norm(SVM_W))

# Plano de los pesos (sin sesgo): restricciones y_i wᵀx_i ≥ 1
WPLANE = [((2.0, 0.5), +1), ((1.0, 2.5), +1), ((-0.5, -2.0), -1), ((-2.0, -1.5), -1)]


def _hard_nobias(pts):
    X = np.array([p for p, _ in pts])
    Y = np.array([c for _, c in pts], float)
    cons = [{"type": "ineq", "fun": lambda w, i=i: Y[i] * (X[i] @ w) - 1} for i in range(len(pts))]
    res = minimize(lambda w: 0.5 * w @ w, np.array([1.0, 1.0]), constraints=cons,
                   method="SLSQP", options={"ftol": 1e-13, "maxiter": 500})
    w = res.x
    active = [i for i in range(len(pts)) if abs(Y[i] * (X[i] @ w) - 1) < 1e-5]
    return w, active


WP_W, WP_ACTIVE = _hard_nobias(WPLANE)

# Margen blando: dos nubes y un punto de la clase −1 metido en la otra
SOFT_PTS = ([(-3.2, 1.2, -1), (-2.6, -0.4, -1), (-3.6, -1.1, -1), (-2.0, 0.8, -1),
             (-1.9, -1.0, -1), (-3.0, 2.2, -1), (-2.2, 2.0, -1), (-1.4, 0.2, -1)]
            + [(2.0, 1.0, 1), (2.8, -0.3, 1), (1.8, -1.2, 1), (3.1, 1.8, 1), (2.4, 2.4, 1),
               (3.4, 0.2, 1), (1.2, 0.4, 1), (1.4, 1.9, 1)]
            + [(0.2, -0.5, -1)])


def _soft_svm(pts, C):
    X = np.array([(x, y) for x, y, _ in pts])
    Y = np.array([c for *_, c in pts], float)
    n = len(pts)

    def obj(p):
        return 0.5 * p[:2] @ p[:2] + C * p[3:].sum()

    cons = [{"type": "ineq", "fun": lambda p, i=i: Y[i] * (X[i] @ p[:2] + p[2]) - 1 + p[3 + i]}
            for i in range(n)]
    cons += [{"type": "ineq", "fun": lambda p, i=i: p[3 + i]} for i in range(n)]
    p0 = np.r_[0.5, 0.0, 0.0, np.ones(n)]
    res = minimize(obj, p0, constraints=cons, method="SLSQP",
                   options={"ftol": 1e-12, "maxiter": 1000})
    w, b = res.x[:2], float(res.x[2])
    viol = [i for i in range(n) if Y[i] * (X[i] @ w + b) < 1 - 1e-4]
    errs = [i for i in range(n) if Y[i] * (X[i] @ w + b) < 0]
    return w, b, viol, errs


SOFT_LAM = {"chico": 1 / 100, "grande": 1 / 0.25}      # λ = 1/C
SOFT_HARD = _soft_svm(SOFT_PTS, 100.0)
SOFT_WIDE = _soft_svm(SOFT_PTS, 0.25)

# ---------------------------------------------------------------------------
# Receta general: pérdidas contra el margen m = y·wᵀx
# ---------------------------------------------------------------------------


def loss_01(m): return np.where(m < 0, 1.0, 0.0)
def loss_hinge(m): return np.maximum(0.0, 1.0 - m)
def loss_square(m): return (1.0 - m) ** 2
def loss_logistic(m): return np.logaddexp(0.0, -m) / np.log(2.0)    # base 2: pasa por (0, 1)


# L2 / L1: pérdida cuadrática anisótropa para ver el decaimiento; isótropa para L1 exacto
A_L2 = np.array([[2.0, 0.6], [0.6, 1.0]])
C_L2 = np.array([3.0, 2.0])
LAM_L2 = 1.5
W_RIDGE = np.linalg.solve(A_L2 + LAM_L2 * np.eye(2), A_L2 @ C_L2)


def l2_grad(w, lam):
    return A_L2 @ (w - C_L2) + lam * w


def l2_path(lam, w0=(-1.0, -0.8), eta=0.12, steps=40):
    w = np.array(w0, float)
    out = [w.copy()]
    for _ in range(steps):
        w = w - eta * l2_grad(w, lam)
        out.append(w.copy())
    return np.array(out)


L2_PATH_FREE = l2_path(0.0)
L2_PATH_REG = l2_path(LAM_L2)

C_L1 = np.array([2.0, 0.4])
LAM_L1 = 0.6
W_L1 = np.sign(C_L1) * np.maximum(np.abs(C_L1) - LAM_L1, 0.0)        # (1.4, 0)
W_L2R = C_L1 / (1 + LAM_L1)                                           # (1.25, 0.25)

# ---------------------------------------------------------------------------
# Softmax
# ---------------------------------------------------------------------------


def softmax(z, T: float = 1.0):
    z = np.asarray(z, float) / T
    e = np.exp(z - z.max())
    return e / e.sum()


S_EX = np.array([-2.85, 0.86, 0.28])               # puntajes del ejemplo; la clase correcta es la 3.ª
Y_EX = 2
P_EX = softmax(S_EX)
CE_EX = float(-np.log(P_EX[Y_EX]))
HINGE_EX = float(sum(max(0.0, S_EX[c] - S_EX[Y_EX] + 1.0) for c in range(3) if c != Y_EX))

# Vectores de peso de tres clases en 2D para ilustrar la actualización
SW = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -0.5]])
SX = np.array([1.0, 1.0])
SY = 2
S_P = softmax(SW @ SX)
S_ETA = 0.5
SW_NEW = SW.copy()
for c in range(3):
    SW_NEW[c] = SW[c] + (S_ETA * (1 - S_P[c]) * SX if c == SY else -S_ETA * S_P[c] * SX)

# Perceptrón multiclase: gato (0), perro (1), barco (2); la imagen es un gato
PERRO_EX = np.array([65.1, 101.4, 24.9])

# Desbordamiento y temperatura
BIG = np.array([1000.0, 1001.0, 1002.0])
BIG_SHIFT = BIG - BIG.max()
TEMP_F = np.array([2.0, 1.0, 0.1])
TEMP_VALUES = [0.5, 1.0, 2.0, 5.0]


if __name__ == "__main__":
    print("riesgos 0-1, cuadrático:", RISK01, RISK_SQ, " SSE", SSE)
    print("XtX", XTX.tolist(), "Xty", XTY.tolist(), "grad0", GRAD_OLS0)
    print("Q_W", Q_W, "Q_MIN", Q_MIN, "Q_CURV", Q_CURV, "L_W", L_W, "L_MIN", L_MIN, "L_ETA", L_ETA)
    print("pasos cuadrática", [len(p) - 1 for p in Q_PATHS], "logística", [len(p) - 1 for p in L_PATHS])
    print("riesgo logístico", RISK_LOG, "(LOG_LOSS)", G_MEAN0, G_MB0)
    print("hinge perceptrón", HINGE_P)
    print("log-odds", log_odds_example())
    print("SVM", SVM_W, SVM_B, SVM_SV, "margen", SVM_MARGIN)
    print("w-plane", WP_W, WP_ACTIVE, "margen", 1 / np.linalg.norm(WP_W))
    for name, (w, b, v, e) in (("duro", SOFT_HARD), ("ancho", SOFT_WIDE)):
        print(name, w, b, "viola", v, "errores", e, "ancho", 2 / np.linalg.norm(w))
    print("ridge", W_RIDGE, "L1", W_L1, W_L2R)
    print("softmax ex", P_EX, CE_EX, HINGE_EX)
    print("S_P", S_P, "SW_NEW", SW_NEW.tolist())
    print("temp", [softmax(TEMP_F, T).round(3).tolist() for T in TEMP_VALUES])
    print("iter parábola", [np.round(q_iterates(f)[:5], 2).tolist() for f in ETA_FACTORS])
