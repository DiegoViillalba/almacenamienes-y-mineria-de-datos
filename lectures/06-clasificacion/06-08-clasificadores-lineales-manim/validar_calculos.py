"""Verifica ejemplos con SVD y un optimizador independiente de Newton."""
import numpy as np
from scipy.optimize import minimize
from sections import data as d

expected = np.linalg.lstsq(d.XH, d.HYPM, rcond=None)[0]
assert np.allclose(expected, [d.OLS0,d.OLS1])
assert np.isclose(d.ols_sse(*expected),3.2)
assert len(d.PERC)==4 and d.separates(d.PERC[-1][1],d.PERC[-1][2])
for (_,oldw,oldb),(idx,w,b) in zip(d.PERC,d.PERC[1:]):
    x,y,c=d.TWO[idx]
    assert c*d.g(oldw,oldb,(x,y))<=0
    assert np.allclose(w,np.array(oldw)+d.PERC_ETA*c*np.array([x,y]))
    assert np.isclose(b,oldb+d.PERC_ETA*c)

def obj(beta):
    z=d.XH@beta
    return np.mean(np.logaddexp(0,z)-d.HY01*z)

fit=minimize(obj,np.zeros(2),method='BFGS',tol=1e-9)
assert np.allclose(fit.x,d.LOG_BETA,atol=1e-5)
assert np.linalg.matrix_rank(d.XH)==2
assert np.linalg.norm(d.XH.T@(d.LOG_P-d.HY01))<1e-8
assert np.isclose(d.LOG_CUT,3.5)
assert d.J_FISHER>=d.J_CURVE.max()-1e-10
assert np.all(np.linalg.eigvalsh(d.S_W)>0)
assert np.allclose(d.S_W@d.W_FISHER,d.M_A-d.M_B)
assert [d.n_errors(b,p) for b,p in [(d.MASK_OLS,d.MASK_BASE),(d.MASK_OLS_FAR,d.MASK_ALL),
    (d.MASK_LOG,d.MASK_BASE),(d.MASK_LOG_FAR,d.MASK_ALL)]]==[0,3,0,0]
for (k,j),v in d.SOFT_RAYS:
    scores=d.soft_scores(*(d.TRIPLE+v))
    assert np.isclose(scores[k],scores[j]) and scores[k]>=max(scores)-1e-10
assert np.isclose(d.phi_quad(d.KQ_X)@d.phi_quad(d.KQ_Z),25)
assert np.linalg.eigvalsh(d.K_LINE).min()>-1e-10
assert np.allclose((d.K_LINE+d.RBF_LAMBDA*np.eye(len(d.LX)))@d.RBF_ALPHA,d.LY)
assert np.all(np.sign(d.rbf_f(d.LX))==d.LY)
assert [z for _,_,z,_ in d.EX_ROWS]==[2,-3,0]
print('Verificados: MCO/SVD, perceptrón, logística/BFGS, Fisher, softmax, kernels y ejercicio.')

# ---------------------------------------------------------------------------
# Actos añadidos: marco de pérdida, matrices, descenso, SVM, regularización, softmax
# ---------------------------------------------------------------------------
from sections import data_extra as e
from scipy.optimize import minimize as _min

# Marco de pérdida empírica con la recta de MCO
assert np.isclose(e.RISK01, 2 / 6) and np.isclose(e.RISK_SQ, 3.2 / 6)
assert np.isclose(e.BW @ e.BX + e.BB, np.r_[e.BW, e.BB] @ np.r_[e.BX, 1.0])
# Forma matricial: ‖Xw − y‖² = 3.2 y gradiente en 0
assert np.isclose(e.SSE, 3.2) and np.allclose(e.XTX, [[6, 21], [21, 91]]) and np.allclose(e.XTY, [0, 7])
assert np.allclose(np.linalg.solve(e.XTX, e.XTY), [d.OLS0, d.OLS1])
num_grad = np.array([(np.mean((d.XH @ (np.eye(2)[i] * 1e-6) - d.HYPM) ** 2) - np.mean(d.HYPM ** 2)) / 1e-6 for i in range(2)])
assert np.allclose(num_grad, e.GRAD_OLS0, atol=1e-4)

# Un parámetro: parábola de un paso, logística de varios, gradientes por diferencias finitas
h = 1e-6
for w in (-3.0, 0.7, 6.0):
    assert np.isclose(e.l_grad(w), (e.l_loss(np.array(w + h)) - e.l_loss(np.array(w - h))) / (2 * h), atol=1e-6)
    assert np.isclose(e.l_curv(w), (e.l_grad(w + h) - e.l_grad(w - h)) / (2 * h), atol=1e-6)
    assert np.isclose(e.q_grad(w), (e.q_loss(np.array(w + h)) - e.q_loss(np.array(w - h))) / (2 * h), atol=1e-5)
assert abs(e.l_grad(e.L_W)) < 1e-9 and np.isclose(e.Q_W, 0.4)
assert all(len(p) == 2 and np.isclose(p[-1], e.Q_W) for p in e.Q_PATHS), 'la parábola debe resolverse en un paso'
assert [len(p) - 1 for p in e.L_PATHS] == [12, 15, 36], [len(p) - 1 for p in e.L_PATHS]
assert max(e.l_curv(w) for w in np.linspace(-8, 8, 400)) <= e.L_MAX_CURV + 1e-12
assert np.isclose(e.RISK_LOG, d.LOG_LOSS)                        # y ∈ {−1, +1} contra y ∈ {0, 1}
assert np.allclose(e.G_MEAN0, d.GRAD0) and np.allclose(e.G_I0[5], [-0.5, -3.0])
assert np.isclose(e.log_odds_example(0.5)[2], 1.0) and np.isclose(e.log_odds_example(0.5)[3], d.sigma(1.0))
assert np.isclose(1 - e.Q_ETA * e.Q_CURV, 0)                 # η = 1/c anula el error de la parábola

# Perceptrón con los seis estudiantes
assert np.allclose(e.HINGE_P, [0, 0, 0.2, 0.2, 0, 0]) and np.isclose(e.HINGE_P.mean(), 0.4 / 6)
assert np.isclose(e.Z_OLS[2] + 0.2 * (e.XT3 @ e.XT3), 1.8) and np.isclose(e.Z_OLS[3] - 0.2 * (e.XT4 @ e.XT4), -3.2)

# SVM duro: óptimo y vectores de soporte con otro punto inicial
pts = d.TWO
Xs = np.array([(x, y) for x, y, _ in pts]); Ys = np.array([c for *_, c in pts], float)
cons = [{"type": "ineq", "fun": lambda p, i=i: Ys[i] * (Xs[i] @ p[:2] + p[2]) - 1} for i in range(len(pts))]
alt = _min(lambda p: 0.5 * p[:2] @ p[:2], np.array([1.0, 0.1, -6.0]), constraints=cons, method='SLSQP',
           options={'ftol': 1e-13, 'maxiter': 1000})
assert np.isclose(np.linalg.norm(alt.x[:2]), np.linalg.norm(e.SVM_W), atol=1e-5)
assert np.isclose(np.min(Ys * (Xs @ e.SVM_W + e.SVM_B)), 1.0, atol=1e-6) and len(e.SVM_SV) >= 2
assert np.isclose(e.SVM_MARGIN, 1 / np.linalg.norm(e.SVM_W))
# Plano de pesos: sistema de las restricciones activas y KKT
Xp = np.array([p for p, _ in e.WPLANE]); Yp = np.array([c for _, c in e.WPLANE], float)
act = e.WP_ACTIVE
assert np.allclose(np.linalg.solve(Yp[act, None] * Xp[act], np.ones(len(act))), e.WP_W, atol=1e-6)
assert np.all(Yp * (Xp @ e.WP_W) >= 1 - 1e-6)
alpha = np.linalg.solve((Yp[act, None] * Xp[act]).T, e.WP_W)
assert np.all(alpha >= -1e-8), 'multiplicadores negativos: no es óptimo'
# Margen blando: la solución mejora a perturbaciones aleatorias
rng = np.random.default_rng(0)
Xq = np.array([(x, y) for x, y, _ in e.SOFT_PTS]); Yq = np.array([c for *_, c in e.SOFT_PTS], float)
for (w, b, viol, errs), lam in ((e.SOFT_HARD, 0.01), (e.SOFT_WIDE, 4.0)):
    f = lambda w, b: 0.5 * lam * w @ w + np.maximum(0, 1 - Yq * (Xq @ w + b)).sum()
    base = f(w, b)
    assert all(f(w + 0.05 * rng.normal(size=2), b + 0.05 * rng.normal()) >= base - 1e-6 for _ in range(400))
assert not e.SOFT_HARD[2] and e.SOFT_WIDE[2] == [14, 16] and not e.SOFT_WIDE[3]

# Regularización: formas cerradas contra el optimizador
fr = _min(lambda w: 0.5 * (w - e.C_L2) @ e.A_L2 @ (w - e.C_L2) + 0.5 * e.LAM_L2 * w @ w, np.zeros(2), tol=1e-12)
assert np.allclose(fr.x, e.W_RIDGE, atol=1e-5) and np.allclose(e.L2_PATH_REG[-1], e.W_RIDGE, atol=1e-3)
l1 = _min(lambda w: 0.5 * np.sum((w - e.C_L1) ** 2) + e.LAM_L1 * np.abs(w).sum(), np.array([1.0, 0.3]), method='Nelder-Mead',
          options={'xatol': 1e-9, 'fatol': 1e-12, 'maxiter': 4000})
assert np.allclose(l1.x, e.W_L1, atol=1e-4) and np.allclose(e.W_L2R, e.C_L1 / (1 + e.LAM_L1))

# Softmax: probabilidades, entropía cruzada, gradientes y actualización
assert np.isclose(e.P_EX.sum(), 1) and np.isclose(e.CE_EX, -np.log(e.P_EX[2])) and np.isclose(e.HINGE_EX, 1.58)
def ce(Wm, x, y):
    z = Wm @ x
    return -z[y] + np.log(np.exp(z).sum())
g = np.zeros_like(e.SW)
for c in range(3):
    for j in range(2):
        D = np.zeros_like(e.SW); D[c, j] = 1e-6
        g[c, j] = (ce(e.SW + D, e.SX, e.SY) - ce(e.SW - D, e.SX, e.SY)) / 2e-6
analytic = np.outer(e.S_P - np.eye(3)[e.SY], e.SX)
assert np.allclose(g, analytic, atol=1e-6)
assert np.allclose(e.SW_NEW, e.SW - e.S_ETA * analytic)
assert np.isclose(e.softmax([0, 2.0])[1], d.sigma(2.0))
assert np.all(np.isfinite(e.softmax(e.BIG))) and np.allclose(e.softmax(e.BIG), e.softmax(e.BIG_SHIFT))
assert np.allclose(e.softmax(e.TEMP_F, 0.01), [1, 0, 0], atol=1e-6) and np.allclose(e.softmax(e.TEMP_F, 1e6), 1 / 3, atol=1e-3)
print('Verificados además: marco de pérdida, forma matricial, descenso (parábola 1 paso; logística 12/15/36), '
      'SVM duro/blando y plano de pesos, L1/L2, softmax y sus gradientes.')
