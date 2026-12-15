"""Números de los actos añadidos (material complementario del CME 250, lecture 8).

Todo lo que aparece en pantalla en los actos nuevos sale de aquí y se contrasta
en ``validar_calculos.py``. ``python -m sections.data_extra`` imprime el resumen.
"""
from __future__ import annotations

from math import factorial

import numpy as np

# ---------------------------------------------------------------------------
# Aproximación universal: una función suave como suma de ReLU
# ---------------------------------------------------------------------------
UAT_RANGE = (0.0, 4.0)


def uat_target(x):
    x = np.asarray(x, float)
    return 0.55 * np.sin(2.1 * x) + 0.22 * x + 0.35


def relu(v):
    return np.maximum(v, 0.0)


def uat_relu_fit(n: int):
    """Interpolación lineal a trozos con ``n`` segmentos, escrita con ``n`` ReLU.

    f(x) = g(x₀) + Σₖ cₖ ReLU(x − xₖ), con c₀ = pendiente del primer tramo y
    cₖ = pendiente_k − pendiente_{k−1}. Devuelve (nudos, coeficientes, f).
    """
    a, b = UAT_RANGE
    knots = np.linspace(a, b, n + 1)
    vals = uat_target(knots)
    slopes = np.diff(vals) / np.diff(knots)
    coefs = np.concatenate([[slopes[0]], np.diff(slopes)])
    g0 = float(vals[0])

    def f(x):
        x = np.asarray(x, float)
        return g0 + sum(c * relu(x - k) for c, k in zip(coefs, knots[:-1]))

    return knots, coefs, f


def uat_error(n: int) -> float:
    xs = np.linspace(*UAT_RANGE, 4001)
    return float(np.max(np.abs(uat_relu_fit(n)[2](xs) - uat_target(xs))))


UAT_NS = (3, 6, 12, 24)
UAT_ERRORS = {n: uat_error(n) for n in UAT_NS}

# ---------------------------------------------------------------------------
# Profundidad contra ancho: la función «diente de sierra»
# ---------------------------------------------------------------------------


def tent(x):
    """t(x) = 2 ReLU(x) − 4 ReLU(x − ½): una capa de 2 neuronas, un pico en [0, 1]."""
    x = np.asarray(x, float)
    return 2 * relu(x) - 4 * relu(x - 0.5)


def sawtooth(x, k: int):
    y = np.asarray(x, float)
    for _ in range(k):
        y = tent(y)
    return y


def pieces(k: int) -> int:
    """Tramos lineales de t∘…∘t (k veces) en [0, 1]: 2^k."""
    return 2 ** k


def deep_units(k: int) -> int:
    return 2 * k


def shallow_units(k: int) -> int:
    """Con una capa oculta, m ReLU dan a lo más m + 1 tramos: hacen falta 2^k − 1."""
    return 2 ** k - 1


DEPTH_KS = (1, 2, 3, 5, 10, 20)

# ---------------------------------------------------------------------------
# Forma matricial de la red de Baarle y funciones de salida
# ---------------------------------------------------------------------------
SIZES = (2, 16, 16, 1)
LAYER_PARAMS = [a * b + b for a, b in zip(SIZES[:-1], SIZES[1:])]       # 48, 272, 17
TOTAL_PARAMS = sum(LAYER_PARAMS)                                        # 337

SOFT_Z = np.array([2.0, 1.0, -1.0])
SOFT_E = np.exp(SOFT_Z)
SOFT_P = SOFT_E / SOFT_E.sum()

# ---------------------------------------------------------------------------
# Funciones de costo: cuadrática contra entropía cruzada (y = 1)
# ---------------------------------------------------------------------------


def ce(yh, y=1.0):
    return float(-(y * np.log(yh) + (1 - y) * np.log(1 - yh)))


def mse(yh, y=1.0):
    return float((y - yh) ** 2)


COST_CASES = [0.9, 0.1]
COST_TABLE = [(p, mse(p), ce(p), 2 * (p - 1) * p * (1 - p), p - 1) for p in COST_CASES]
# (ŷ, cuadrática, entropía, ∂cuadrática/∂z, ∂entropía/∂z) con ŷ = σ(z)

# ---------------------------------------------------------------------------
# No convexidad: simetrías de permutación y un paisaje con varios mínimos
# ---------------------------------------------------------------------------
PERM_16 = factorial(16)                        # 20 922 789 888 000
PERM_16_16 = factorial(16) ** 2


def nonconvex(w):
    w = np.asarray(w, float)
    return 0.12 * (w + 0.3) ** 2 + 0.55 * np.cos(2.0 * w) + 0.9


def nonconvex_grad(w):
    return 0.24 * (w + 0.3) - 1.1 * np.sin(2.0 * w)


def descend(w0, eta=0.6, steps=14):
    path = [float(w0)]
    for _ in range(steps):
        path.append(path[-1] - eta * float(nonconvex_grad(path[-1])))
    return path


STARTS = (-3.6, -0.4, 3.4)
PATHS = {w0: descend(w0) for w0 in STARTS}

# ---------------------------------------------------------------------------
# Gradiente que se desvanece
# ---------------------------------------------------------------------------
SIG_MAX_SLOPE = 0.25
VANISH = [SIG_MAX_SLOPE ** k for k in range(1, 11)]       # 0.25, …, 9.5e-7

# ---------------------------------------------------------------------------
# Convoluciones: canales, tamaño de salida, pooling y LeNet-5
# ---------------------------------------------------------------------------


def conv_out(n: int, f: int, p: int = 0, s: int = 1) -> int:
    return (n + 2 * p - f) // s + 1


CHANNELS = dict(n=6, c=3, f=3, k=2)
CHANNEL_OUT = conv_out(6, 3)                                  # 4
CHANNEL_PARAMS = CHANNELS["k"] * (CHANNELS["f"] ** 2 * CHANNELS["c"] + 1)   # 56

SIZE_EXAMPLES = [  # (n, f, p, s, nota)
    (6, 3, 0, 1, "el ejemplo del borde"),
    (32, 5, 0, 1, "LeNet-5, capa 1"),
    (32, 5, 2, 1, "relleno «same»"),
    (227, 11, 0, 4, "AlexNet, capa 1"),
]

POOL = np.array([[3, 1, 2, 4],
                 [7, 5, 0, 6],
                 [2, 8, 1, 3],
                 [4, 0, 9, 5]])


def pool(a, how):
    out = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            block = a[2 * i:2 * i + 2, 2 * j:2 * j + 2]
            out[i, j] = block.max() if how == "max" else block.mean()
    return out


POOL_MAX = pool(POOL, "max")      # 7 6 / 8 9
POOL_AVG = pool(POOL, "avg")      # 4 3 / 3.5 4.5

LENET = [  # (etiqueta, forma, parámetros)
    ("entrada", (32, 32, 1), 0),
    ("conv 5×5, 6 filtros", (28, 28, 6), 6 * (5 * 5 * 1 + 1)),
    ("pooling 2×2", (14, 14, 6), 0),
    ("conv 5×5, 16 filtros", (10, 10, 16), 16 * (5 * 5 * 6 + 1)),
    ("pooling 2×2", (5, 5, 16), 0),
    ("densa", (120,), 5 * 5 * 16 * 120 + 120),
    ("densa", (84,), 120 * 84 + 84),
    ("softmax", (10,), 84 * 10 + 10),
]
LENET_TOTAL = sum(p for *_, p in LENET)                       # 61 706

# ---------------------------------------------------------------------------
# Red recurrente escalar: memoria que se desvanece
# ---------------------------------------------------------------------------
RNN_U, RNN_V, RNN_B = 1.0, 0.5, 0.0
RNN_X = (1.0, 0.0, 0.0, 0.0)


def rnn_states(x=RNN_X, U=RNN_U, V=RNN_V, b=RNN_B):
    h, out = 0.0, []
    for xt in x:
        h = float(np.tanh(U * xt + V * h + b))
        out.append(h)
    return out


RNN_H = rnn_states()
# ∂h₄/∂h₁ = Π_{t=2..4} V·(1 − h_t²)
RNN_GRAD = float(np.prod([RNN_V * (1 - h ** 2) for h in RNN_H[1:]]))
RNN_V_POWERS = {k: RNN_V ** k for k in (1, 5, 10, 20)}


if __name__ == "__main__":
    print("UAT errores:", {k: round(v, 4) for k, v in UAT_ERRORS.items()})
    print("profundidad:", [(k, pieces(k), deep_units(k), shallow_units(k)) for k in DEPTH_KS])
    print("parámetros:", LAYER_PARAMS, TOTAL_PARAMS)
    print("softmax:", SOFT_E.round(3), SOFT_P.round(3))
    print("costos:", [tuple(round(v, 3) for v in r) for r in COST_TABLE])
    print("16! =", PERM_16, " (16!)^2 =", f"{PERM_16_16:.2e}")
    print("caminos:", {k: round(v[-1], 3) for k, v in PATHS.items()})
    print("desvanece:", [f"{v:.2e}" for v in VANISH])
    print("canales:", CHANNEL_OUT, CHANNEL_PARAMS)
    print("tamaños:", [(n, f, p, s, conv_out(n, f, p, s)) for n, f, p, s, _ in SIZE_EXAMPLES])
    print("pool:", POOL_MAX.tolist(), POOL_AVG.tolist())
    print("LeNet:", [(l, s, p) for l, s, p in LENET], LENET_TOTAL)
    print("RNN:", [round(h, 4) for h in RNN_H], round(RNN_GRAD, 4), RNN_V_POWERS)
