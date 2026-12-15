"""Recalcula de forma independiente todos los números que aparecen en pantalla.

Usa NumPy, SciPy (optimizador BFGS, correlación 2D, diferencias finitas) y
cuentas directas, sin reutilizar las funciones de las escenas salvo para leer
los parámetros entrenados.
"""
from math import factorial

import numpy as np
from scipy.optimize import minimize
from scipy.signal import correlate2d

from sections import data as d
from sections import data_extra as e

sig = lambda z: 1 / (1 + np.exp(-z))

# --- video 1 -----------------------------------------------------------------
x, w, b = np.array(d.NEURON_X), np.array(d.NEURON_W), d.NEURON_B
assert np.isclose(x @ w + b, 1.25) and np.isclose(sig(1.25), d.NEURON_SIG) and round(d.NEURON_SIG, 2) == 0.78

xs = np.linspace(0, 10, 100001)
bump = sum(s * np.maximum(xs - k, 0) for k, s in zip(d.BUMP_KNOTS, d.BUMP_SIGNS))
inside = xs[bump > 0.5]
assert abs(inside.min() - 3.5) < 1e-3 and abs(inside.max() - 6.5) < 1e-3

assert np.isclose(d.square_score(5.0, 3.5), 1.0) and d.square_score(1.0, 1.0) < 0
assert np.isclose(d.square_score(7.5, 3.5), 0.0)                       # 0.5 fuera del lado derecho

base = 1 - np.mean(d.TRAIN_Y == 0)
assert round(base * 100, 1) == 65.5

# logística independiente (BFGS) sobre los mismos datos en unidades normalizadas
U, Y = d.to_unit(d.TRAIN_X), d.TRAIN_Y


def nll(theta):
    z = U @ theta[:2] + theta[2]
    return np.mean(np.logaddexp(0, z) - Y * z)


fit = minimize(nll, np.zeros(3), method='BFGS', tol=1e-10)
acc_bfgs = np.mean((U @ fit.x[:2] + fit.x[2] > 0) == (Y == 1))
assert abs(acc_bfgs - d.accuracy(d.LOGISTIC)) < 0.005, (acc_bfgs, d.accuracy(d.LOGISTIC))
assert f'{d.accuracy(d.LOGISTIC):.1%}' == '75.2%'
assert f'{d.accuracy(d.DEEP_LINEAR, linear=True):.1%}' == '75.2%'
assert f'{d.accuracy(d.MLP):.1%}' == '99.8%'
assert sum(p.size for p in d.MLP) == e.TOTAL_PARAMS == 48 + 272 + 17 == 337

# aproximación universal: la suma de ReLU es la interpolación lineal por los nudos
for n in e.UAT_NS:
    knots, coefs, f = e.uat_relu_fit(n)
    assert len(coefs) == n
    grid = np.linspace(*e.UAT_RANGE, 2001)
    assert np.allclose(f(grid), np.interp(grid, knots, e.uat_target(knots)), atol=1e-12)
errs = [e.UAT_ERRORS[n] for n in e.UAT_NS]
assert [round(v, 3) for v in errs[:3]] == [0.451, 0.128, 0.033] and errs[3] < 0.01
assert all(3.4 < a / b_ < 4.3 for a, b_ in zip(errs[1:], errs[2:]))   # ÷4 al duplicar (lejos del arranque)

# profundidad: contar tramos lineales de la sierra numéricamente
t = np.linspace(0, 1, 2 ** 14 + 1)
for k in (1, 2, 3, 5):
    slope = np.diff(e.sawtooth(t, k)) / np.diff(t)
    assert 1 + np.count_nonzero(np.abs(np.diff(slope)) > 1e-6) == 2 ** k == e.pieces(k)
assert (e.deep_units(10), e.shallow_units(10), e.shallow_units(20)) == (20, 1023, 1048575)

# --- video 2 -----------------------------------------------------------------
p = np.exp(e.SOFT_Z) / np.exp(e.SOFT_Z).sum()
assert np.allclose(p.round(3), [0.705, 0.259, 0.035]) and np.isclose(np.exp(e.SOFT_Z).sum(), 10.475, atol=1e-3)

h = 1e-6
for yh, m, c, dm, dc in e.COST_TABLE:
    z0 = np.log(yh / (1 - yh))
    num_dm = ((1 - sig(z0 + h)) ** 2 - (1 - sig(z0 - h)) ** 2) / (2 * h)
    num_dc = (-np.log(sig(z0 + h)) + np.log(sig(z0 - h))) / (2 * h)
    assert np.isclose(num_dm, dm, atol=1e-6) and np.isclose(num_dc, dc, atol=1e-6)
assert [round(r[2], 3) for r in e.COST_TABLE] == [0.105, 2.303]

assert e.PERM_16 == factorial(16) == 20922789888000 and f'{e.PERM_16_16:.1e}' == '4.4e+26'
finals = [e.PATHS[s][-1] for s in e.STARTS]
for wf in finals:
    assert abs(e.nonconvex_grad(wf)) < 1e-3                             # mínimo local
    assert (e.nonconvex(wf + 1e-3) + e.nonconvex(wf - 1e-3) - 2 * e.nonconvex(wf)) > 0
assert len({round(v, 2) for v in finals}) == 3
assert [round(float(e.nonconvex(v)), 2) for v in finals] == [2.44, 0.52, 0.73]

snaps = {k: f'{d.accuracy(v):.1%}' for k, v in d.SNAPS.items()}
assert snaps == {0: '59.8%', 25: '78.8%', 100: '84.2%', 400: '97.2%', 1500: '99.2%', 6000: '99.8%'}
assert round(d.LOSSES[0], 3) == 0.667 and round(d.LOSSES[-1], 3) == 0.008

# retropropagación: diferencias finitas sobre la red mínima
bp = d.BACKPROP


def loss(wv, bv, vv, cv):
    a = max(0.0, wv * bp['x'] + bv)
    return -np.log(sig(vv * a + cv))


for name, idx in (('dL_dw', 0), ('dL_db', 1), ('dL_dv', 2), ('dL_dc', 3)):
    th = np.array([bp['w'], bp['b'], bp['v'], bp['c']], float)
    tp, tm = th.copy(), th.copy()
    tp[idx] += h
    tm[idx] -= h
    assert np.isclose((loss(*tp) - loss(*tm)) / (2 * h), bp[name], atol=1e-6), name
assert (round(bp['yh'], 3), round(bp['L'], 3), round(bp['dL_dw'], 3)) == (0.438, 0.826, -1.687)
assert (round(bp['yh2'], 3), round(bp['L2'], 3), round(bp['w2'], 3)) == (0.972, 0.028, 1.343)

zg = np.linspace(-10, 10, 200001)
assert np.isclose((sig(zg) * (1 - sig(zg))).max(), 0.25) and np.isclose(e.VANISH[-1], 0.25 ** 10)

# --- video 3 -----------------------------------------------------------------
assert np.array_equal(correlate2d(d.IMG, d.KERNEL, mode='valid'), d.FEATURE)
assert d.FEATURE.max() == 3 and d.DENSE_PARAMS == 150528000 and d.CONV_PARAMS == 1728
rgb = np.random.default_rng(1).integers(0, 9, (6, 6, 3))
filt = np.random.default_rng(2).integers(-1, 2, (2, 3, 3, 3))
out = np.stack([sum(correlate2d(rgb[..., c], f[..., c], mode='valid') for c in range(3)) for f in filt], -1)
assert out.shape == (e.CHANNEL_OUT, e.CHANNEL_OUT, 2) and e.CHANNEL_PARAMS == 56
for n, f, pad, s, _ in e.SIZE_EXAMPLES:
    m = np.zeros((n + 2 * pad, n + 2 * pad))
    assert len(range(0, m.shape[0] - f + 1, s)) == e.conv_out(n, f, pad, s)
blocks = e.POOL.reshape(2, 2, 2, 2).swapaxes(1, 2)
assert np.array_equal(blocks.max(axis=(2, 3)), e.POOL_MAX) and np.allclose(blocks.mean(axis=(2, 3)), e.POOL_AVG)
assert e.POOL_MAX.tolist() == [[7, 6], [8, 9]] and e.POOL_AVG.tolist() == [[4, 3], [3.5, 4.5]]
side = 32
for f_ in (5, 2, 5, 2):
    side = e.conv_out(side, f_, 0, 1 if f_ == 5 else 2)
assert side == 5 and 5 * 5 * 16 == 400
assert [p_ for *_, p_ in e.LENET if p_] == [156, 2416, 48120, 10164, 850] and e.LENET_TOTAL == 61706

hs, hh = [], 0.0
for xt in e.RNN_X:
    hh = np.tanh(e.RNN_U * xt + e.RNN_V * hh)
    hs.append(hh)
assert [round(v, 3) for v in hs] == [0.762, 0.363, 0.180, 0.090] and np.allclose(hs, e.RNN_H)


def h4_from_h1(h1):
    hh = h1
    for xt in e.RNN_X[1:]:
        hh = np.tanh(e.RNN_U * xt + e.RNN_V * hh)
    return hh


assert np.isclose((h4_from_h1(hs[0] + h) - h4_from_h1(hs[0] - h)) / (2 * h), e.RNN_GRAD, atol=1e-6)
assert round(e.RNN_GRAD, 2) == 0.10 and np.isclose(e.RNN_V_POWERS[20], 0.5 ** 20)

xor = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]
for (a, c), y in xor:
    h1, h2 = max(0, a + c), max(0, a + c - 1)
    assert h1 - 2 * h2 == y
print('Verificados: neurona, escalón, enclave, Baarle (logística/BFGS), aproximación universal, sierra, '
      'softmax, costos, no convexidad, entrenamiento, retropropagación, convoluciones, pooling, LeNet-5, RNN y XOR.')
