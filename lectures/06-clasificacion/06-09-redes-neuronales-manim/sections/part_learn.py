"""Actos del video 2 añadidos con el material del CME 250, lecture 8.

- Forma matricial de la red de Baarle y conteo de parámetros (48 + 272 + 17).
- Funciones de salida: lineal, sigmoide y softmax (puntajes 2, 1, −1).
- Funciones de costo: cuadrática contra entropía cruzada con una salida sigmoide.
- Aprendizaje por gradiente: qué métodos son convexos y por qué una red no lo es.
- Retropropagación por capas, gradiente que se desvanece e implementación.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.data import BACKPROP
from sections.data_extra import (COST_TABLE, LAYER_PARAMS, PATHS, PERM_16, PERM_16_16, SOFT_E, SOFT_P,
                                 SOFT_Z, STARTS, TOTAL_PARAMS, VANISH, ce, mse, nonconvex)
from sections.part_bridge import net_diagram
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, RED, TEAL,
                            YELLOW, card, code_block, pill, safe_text, table, tex)


def fmt_int(v: int) -> str:
    return f"{v:,}".replace(",", " ")


def bars(center, values, colors, labels, *, ymax, width=3.0, height=2.0, fmt="{:.2f}", size=18):
    cx, cy = center
    base = cy - height / 2
    out = VGroup(Line([cx - width / 2, base, 0], [cx + width / 2, base, 0], color=GRID, stroke_width=2))
    n = len(values)
    for i, (v, c, lab) in enumerate(zip(values, colors, labels)):
        x = cx - width / 2 + (i + 0.5) * width / n
        h = max(v / ymax * height, 0.02)
        r = Rectangle(width=width / n * 0.6, height=h, stroke_width=0, fill_color=c, fill_opacity=0.85
                      ).move_to([x, base + h / 2, 0])
        out.add(r, safe_text(fmt.format(v), size=size, weight=BOLD).next_to(r, UP, buff=0.05),
                safe_text(lab, size=size, color=c).move_to([x, base - 0.22, 0]))
    return out


class LearnSection:
    # ------------------------------------------------------------------
    def arch_matrix(self) -> None:
        self.beat("red_matrices")
        self.start("La red en forma matricial", "Tres capas, tres matrices de pesos", TEAL)
        eqs = VGroup(
            tex(r"\mathbf{h}^{(1)} = \mathrm{ReLU}\big(W^{(1)}\mathbf{x} + \mathbf{b}^{(1)}\big)", size=34, color=TEAL),
            tex(r"\mathbf{h}^{(2)} = \mathrm{ReLU}\big(W^{(2)}\mathbf{h}^{(1)} + \mathbf{b}^{(2)}\big)", size=34, color=PURPLE),
            tex(r"\hat y = \sigma\big(\mathbf{w}^{(3)\top}\mathbf{h}^{(2)} + b^{(3)}\big)", size=34, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.42).move_to([-2.6, 0.75, 0])
        dims = VGroup(
            safe_text(f"$W^{{(1)}}$: 16 × 2, $\\mathbf{{b}}^{{(1)}}$: 16  →  {LAYER_PARAMS[0]}", size=22, color=TEAL),
            safe_text(f"$W^{{(2)}}$: 16 × 16, $\\mathbf{{b}}^{{(2)}}$: 16  →  {LAYER_PARAMS[1]}", size=22, color=PURPLE),
            safe_text(f"$\\mathbf{{w}}^{{(3)}}$: 16, $b^{{(3)}}$: 1  →  {LAYER_PARAMS[2]}", size=22, color=YELLOW),
        )
        for d, e in zip(dims, eqs):
            d.move_to([4.3, e.get_y(), 0])
        for e, d in zip(eqs, dims):
            self.play(Write(e), FadeIn(d, shift=LEFT * 0.1), run_time=1.1)
        total = VGroup(Line([2.3, 0, 0], [6.3, 0, 0], color=GRID, stroke_width=2),
                       safe_text(f"total: {TOTAL_PARAMS} parámetros", size=26, color=INK, weight=BOLD)
                       ).arrange(DOWN, buff=0.15).next_to(dims, DOWN, buff=0.3)
        self.play(FadeIn(total))
        notes = VGroup(
            safe_text("Con $n$ datos a la vez: $X$ es $n \\times 2$ y cada capa es un producto de matrices", size=20, color=MUTED),
            safe_text("Otros textos escriben $W^{\\top}\\mathbf{x}$: es la misma red con la matriz transpuesta", size=20, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([0, -2.35, 0])
        self.play(FadeIn(notes))

    # ------------------------------------------------------------------
    def outputs(self) -> None:
        self.beat("salidas")
        self.start("La capa de salida", "La última activación depende de qué predecimos", GREEN)
        cols = [
            ("Regresión", "un número real", r"\hat y = \mathbf{w}^\top\mathbf{h} + b", "pérdida cuadrática", BLUE),
            ("Dos clases", "una probabilidad", r"\hat y = \sigma(\mathbf{w}^\top\mathbf{h} + b)", "entropía cruzada binaria", GREEN),
            ("$K$ clases", "un vector que suma 1", r"\hat y_k = \frac{e^{z_k}}{\sum_j e^{z_j}}", "entropía cruzada", PINK),
        ]
        cards = VGroup()
        for k, (title, sub, form, loss, c) in enumerate(cols):
            box = card(3.9, 2.35, c).move_to([-4.15 + k * 4.15, 0.9, 0])
            body = VGroup(safe_text(title, size=24, color=c, weight=BOLD), safe_text(sub, size=19, color=MUTED),
                          tex(form, size=30, max_width=3.5), safe_text(loss, size=18, color=c)
                          ).arrange(DOWN, buff=0.16).move_to(box)
            cards.add(VGroup(box, body))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.1) for c in cards], lag_ratio=0.3), run_time=2.0)
        z = bars((-3.3, -1.95), SOFT_Z - SOFT_Z.min() + 0.15, [BLUE, ORANGE, PINK], ["1", "2", "3"],
                 ymax=3.3, width=2.4, height=1.3, fmt="{:.2f}")
        for lab, v in zip(z[2::3], SOFT_Z):
            lab.become(safe_text(f"{v:+.0f}", size=18, weight=BOLD).move_to(lab))
        e = bars((0.0, -1.95), SOFT_E, [BLUE, ORANGE, PINK], ["1", "2", "3"], ymax=7.6, width=2.4, height=1.3)
        p = bars((3.3, -1.95), SOFT_P, [BLUE, ORANGE, PINK], ["1", "2", "3"], ymax=0.75, width=2.4, height=1.3,
                 fmt="{:.3f}")
        tz = safe_text("puntajes $z_k$", size=18, color=MUTED).next_to(z, LEFT, buff=0.2)
        te = safe_text("$e^{z_k}$", size=18, color=MUTED).next_to(e, LEFT, buff=0.2)
        tp = safe_text("$\\hat y_k$", size=18, color=MUTED).next_to(p, LEFT, buff=0.2)
        a1 = Arrow([-1.95, -1.95, 0], [-1.45, -1.95, 0], buff=0, color=GRID, stroke_width=3)
        a2 = Arrow([1.35, -1.95, 0], [1.85, -1.95, 0], buff=0, color=GRID, stroke_width=3)
        self.play(FadeIn(z), FadeIn(tz))
        self.play(GrowArrow(a1), FadeIn(e), FadeIn(te))
        self.play(GrowArrow(a2), FadeIn(p), FadeIn(tp))
        s = safe_text(f"suma {SOFT_E.sum():.3f}", size=18, color=MUTED).next_to(e, RIGHT, buff=0.05)
        self.play(FadeIn(s))

    # ------------------------------------------------------------------
    def cost(self) -> None:
        self.beat("costo")
        self.start("Función de costo", "¿Qué tan mal lo hace la red? Dos respuestas", RED)
        ax = Axes(x_range=[0.02, 1, 0.25], y_range=[0, 4, 1], x_length=5.8, y_length=3.7, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([-3.2, -0.45, 0])
        xl = safe_text("$\\hat y$ (la etiqueta real es $y = 1$)", size=19, color=MUTED).next_to(ax, DOWN, buff=0.15)
        c_mse = ax.plot(lambda p: mse(p), x_range=[0.02, 0.995, 0.005], color=BLUE, stroke_width=5)
        c_ce = ax.plot(lambda p: min(ce(p), 4.0), x_range=[0.02, 0.995, 0.005], color=RED, stroke_width=5)
        l_mse = safe_text("cuadrática $(1 - \\hat y)^2$", size=20, color=BLUE).move_to(ax.c2p(0.55, 1.4))
        l_ce = safe_text("entropía cruzada $-\\log\\hat y$", size=20, color=RED).move_to(ax.c2p(0.47, 3.4))
        self.play(Create(ax), FadeIn(xl))
        self.play(Create(c_mse), FadeIn(l_mse))
        self.play(Create(c_ce), FadeIn(l_ce))
        rows = [["$\\hat y$", "cuadrática", "entropía", "$\\partial/\\partial z$ cuadr.", "$\\partial/\\partial z$ entr."]]
        for p, m, c, dm, dc in COST_TABLE:
            rows.append([f"{p:.1f}", f"{m:.2f}", f"{c:.3f}", f"{dm:.3f}", f"{dc:.1f}"])
        tb = table(rows, col_widths=[0.8, 1.45, 1.3, 1.6, 1.5], size=19, row_h=0.5,
                   colors=[[INK, BLUE, RED, BLUE, RED]] * 2).move_to([3.35, 1.05, 0])
        self.play(FadeIn(tb))
        msgs = VGroup(
            safe_text("Muy equivocada ($\\hat y = 0.1$): la cuadrática con sigmoide", size=20),
            safe_text("casi no empuja; la entropía cruzada empuja con $\\hat y - y$.", size=20),
            safe_text("Entropía cruzada = $-\\log$ verosimilitud de las etiquetas", size=20, color=GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([3.35, -1.2, 0])
        self.play(FadeIn(msgs, shift=UP * 0.1))
        J = tex(r"J(\theta) = \frac{1}{n}\sum_{i=1}^{n} L\big(y^{(i)}, f(\mathbf{x}^{(i)};\theta)\big)", size=30,
                color=INK).move_to([3.35, -2.6, 0])
        self.play(Write(J))

    # ------------------------------------------------------------------
    def convexity(self) -> None:
        self.beat("convexidad_tabla")
        self.start("Aprender con gradientes", "Una red no es un problema convexo", RED)
        rows = [["método", "¿cómo se ajusta?", "¿convexo?"],
                ["mínimos cuadrados", "fórmula cerrada", "sí"],
                ["regresión logística", "gradiente o Newton", "sí"],
                ["SVM", "optimización convexa", "sí"],
                ["árbol de decisión", "algoritmo voraz", "—"],
                ["red neuronal", "descenso de gradiente", "no"]]
        cols = [[INK, MUTED, GREEN]] * 3 + [[INK, MUTED, MUTED], [YELLOW, YELLOW, RED]]
        tb = table(rows, col_widths=[3.1, 3.4, 1.7], size=22, row_h=0.55, colors=cols).move_to([-2.4, 0.6, 0])
        self.play(FadeIn(tb[0]), FadeIn(tb[-1]))
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.06) for r in tb[1:-1]], lag_ratio=0.2), run_time=2.0)
        # Simetría: intercambiar dos unidades ocultas no cambia la función
        layers, edges = net_diagram((2, 3, 1), [3.1, 4.6, 6.1], (BLUE, TEAL, YELLOW), spread=0.95,
                                    r=0.2, y0=0.75)
        tags = VGroup(*[safe_text(t, size=18, weight=BOLD, color=c) for t, c in (("A", PINK), ("B", GREEN))])
        tags[0].move_to(layers[1][0]); tags[1].move_to(layers[1][2])
        e_a = VGroup(*[Line(layers[0][i].get_center(), layers[1][0].get_center(), color=PINK, stroke_width=3)
                       for i in range(2)], Line(layers[1][0].get_center(), layers[2][0].get_center(), color=PINK,
                                                 stroke_width=3))
        e_b = VGroup(*[Line(layers[0][i].get_center(), layers[1][2].get_center(), color=GREEN, stroke_width=3)
                       for i in range(2)], Line(layers[1][2].get_center(), layers[2][0].get_center(), color=GREEN,
                                                 stroke_width=3))
        self.play(FadeIn(layers), FadeIn(edges[0][1]), FadeIn(edges[0][4]), FadeIn(edges[1][1]),
                  Create(e_a), Create(e_b), FadeIn(tags))
        pa, pb = layers[1][0].get_center(), layers[1][2].get_center()

        def wires(p, color):
            return VGroup(*[Line(layers[0][i].get_center(), p, color=color, stroke_width=3) for i in range(2)],
                          Line(p, layers[2][0].get_center(), color=color, stroke_width=3))

        self.play(Transform(e_a, wires(pb, PINK)), Transform(e_b, wires(pa, GREEN)),
                  tags[0].animate.move_to(pb), tags[1].animate.move_to(pa), run_time=1.6)
        same = safe_text("misma función", size=20, color=YELLOW, weight=BOLD).move_to([4.6, -0.95, 0])
        count = VGroup(
            safe_text(f"16 unidades: 16! = {fmt_int(PERM_16)} copias", size=19, color=MUTED),
            safe_text("de cada mínimo; con dos capas, $\\approx 4.4 \\times 10^{26}$", size=19, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([3.4, -1.65, 0])
        self.play(FadeIn(same), FadeIn(count))
        msg = safe_text("Muchos mínimos equivalentes: la superficie no puede ser un solo cuenco", size=22,
                        color=RED, weight=BOLD).move_to([0, -2.85, 0])
        self.play(FadeIn(msg))

    # ------------------------------------------------------------------
    def landscape(self) -> None:
        self.beat("convexidad_paisaje")
        self.start("Aprender con gradientes", "El punto de partida decide el valle", RED)
        ax = Axes(x_range=[-5, 4.2, 1], y_range=[0, 4.2, 1], x_length=8.4, y_length=4.4, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([-1.9, -0.45, 0])
        curve = ax.plot(lambda w: float(nonconvex(w)), x_range=[-5, 4.2, 0.01], color=RED, stroke_width=5)
        wl = safe_text("$\\theta$", size=26, color=TEAL).next_to(ax.x_axis, RIGHT, buff=0.1)
        Jl = safe_text("$J(\\theta)$", size=24, color=RED).next_to(ax.y_axis, UP, buff=0.08)
        self.play(Create(ax), Create(curve), FadeIn(wl), FadeIn(Jl))
        cols = [BLUE, YELLOW, GREEN]
        balls = VGroup(*[Dot(ax.c2p(w0, float(nonconvex(w0))), radius=0.13, color=c).set_z_index(5)
                         for w0, c in zip(STARTS, cols)])
        self.play(FadeIn(balls))
        trails = VGroup()
        for step in range(1, len(PATHS[STARTS[0]])):
            anims = []
            for b, w0, c in zip(balls, STARTS, cols):
                w = PATHS[w0][step]
                anims.append(b.animate.move_to(ax.c2p(w, float(nonconvex(w)))))
            self.play(*anims, run_time=0.22 if step > 3 else 0.45)
        finals = VGroup()
        for w0, c in zip(STARTS, cols):
            w = PATHS[w0][-1]
            finals.add(safe_text(f"$J =$ {float(nonconvex(w)):.2f}", size=20, color=c, weight=BOLD
                                 ).next_to(ax.c2p(w, float(nonconvex(w))), DOWN, buff=0.25))
        self.play(FadeIn(finals))
        side = VGroup(
            safe_text("Tres inicios aleatorios,", size=21),
            safe_text("la misma regla de descenso,", size=21),
            safe_text("tres mínimos distintos.", size=21),
            safe_text("En redes grandes, muchos", size=19, color=MUTED),
            safe_text("mínimos locales son casi", size=19, color=MUTED),
            safe_text("igual de buenos.", size=19, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([5.15, 0.6, 0])
        self.play(FadeIn(side, shift=LEFT * 0.1))
        msg = safe_text("Convexo: el descenso garantiza el mínimo global. No convexo: sólo uno local.", size=21,
                        color=YELLOW, max_width=12.6).move_to([0, -3.05, 0])
        self.play(FadeIn(msg))

    # ------------------------------------------------------------------
    def bp_layers(self) -> None:
        bp = BACKPROP
        self.beat("bp_capas")
        self.start("Retropropagación por capas", "Las mismas cuentas, en matrices", PURPLE)
        fwd = VGroup(
            safe_text("hacia adelante", size=22, color=TEAL, weight=BOLD),
            tex(r"\mathbf{z}^{(l)} = W^{(l)}\mathbf{h}^{(l-1)} + \mathbf{b}^{(l)},\qquad "
                r"\mathbf{h}^{(l)} = f(\mathbf{z}^{(l)})", size=32, color=TEAL),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        bwd = VGroup(
            safe_text("hacia atrás", size=22, color=RED, weight=BOLD),
            tex(r"\boldsymbol\delta^{(L)} = \hat{\mathbf{y}} - \mathbf{y}", size=32, color=RED),
            tex(r"\boldsymbol\delta^{(l)} = \big(W^{(l+1)\top}\boldsymbol\delta^{(l+1)}\big)\odot f'(\mathbf{z}^{(l)})",
                size=32, color=RED),
            tex(r"\frac{\partial L}{\partial W^{(l)}} = \boldsymbol\delta^{(l)}\,\mathbf{h}^{(l-1)\top},\qquad "
                r"\frac{\partial L}{\partial \mathbf{b}^{(l)}} = \boldsymbol\delta^{(l)}", size=32, color=RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        block = VGroup(fwd, bwd).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([-2.3, 0.35, 0])
        self.play(FadeIn(fwd[0]), Write(fwd[1]))
        for t in bwd:
            self.play(FadeIn(t, shift=RIGHT * 0.1), run_time=0.8)
        check = VGroup(
            safe_text("La red mínima, en escalares:", size=21, color=MUTED),
            safe_text(f"$\\delta^{{(2)}} = \\hat y - y =$ {bp['dL_ds']:.2f}", size=22),
            safe_text(f"$\\delta^{{(1)}} = v\\,\\delta^{{(2)}}\\cdot 1 =$ {bp['dL_dz']:.2f}", size=22),
            safe_text(f"$\\partial L/\\partial w = \\delta^{{(1)}}x =$ {bp['dL_dw']:.2f}", size=22),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        box = card(check.width + 0.5, check.height + 0.45, PURPLE)
        cg = VGroup(box, check.move_to(box)).move_to([4.6, 0.4, 0])
        self.play(FadeIn(cg, shift=LEFT * 0.1))
        msg = safe_text("Cada capa reutiliza el $\\boldsymbol\\delta$ de la siguiente: un solo recorrido calcula todo",
                        size=21, color=YELLOW, max_width=12.6).move_to([0, -2.95, 0])
        self.play(FadeIn(msg))

    # ------------------------------------------------------------------
    def vanishing(self) -> None:
        self.beat("desvanece")
        self.start("Gradiente que se desvanece", "Multiplicar pendientes pequeñas capa tras capa", YELLOW)
        form = tex(r"\frac{\partial L}{\partial W^{(1)}} \;\propto\; \prod_{l} f'(z^{(l)})\,W^{(l)}"
                   r"\qquad \sigma'(z) \le 0.25", size=32).move_to([0, 2.0, 0])
        self.play(Write(form))
        ax = Axes(x_range=[0, 10.5, 1], y_range=[-6.5, 0, 1], x_length=8.2, y_length=3.6, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([-1.6, -0.75, 0])
        bars_g = VGroup()
        for k, v in enumerate(VANISH, start=1):
            top = ax.c2p(k, 0)
            bot = ax.c2p(k, np.log10(v))
            r = Rectangle(width=0.5, height=top[1] - bot[1], stroke_width=0, fill_color=BLUE,
                          fill_opacity=0.85).move_to((top + bot) / 2)
            lab = safe_text(str(k), size=17, color=MUTED).next_to(ax.c2p(k, 0), UP, buff=0.08)
            bars_g.add(VGroup(r, lab))
        yl = VGroup(*[safe_text(f"$10^{{{e}}}$", size=17, color=MUTED).next_to(ax.c2p(0, e), LEFT, buff=0.1)
                      for e in (0, -2, -4, -6)])
        xl = safe_text("capas que atraviesa el gradiente", size=18, color=MUTED).next_to(ax, DOWN, buff=0.15)
        self.play(Create(ax), FadeIn(yl), FadeIn(xl))
        self.play(LaggedStart(*[GrowFromEdge(b[0], UP) for b in bars_g], lag_ratio=0.12),
                  LaggedStart(*[FadeIn(b[1]) for b in bars_g], lag_ratio=0.12), run_time=2.2)
        val = safe_text(f"$0.25^{{10}} \\approx$ {VANISH[-1]:.1e}".replace("e-07", " × $10^{-7}$"), size=22,
                        color=YELLOW, weight=BOLD).next_to(bars_g[-1], DOWN, buff=0.15)
        self.play(FadeIn(val))
        fixes = VGroup(*[pill(t, c, size=19, width=3.6) for t, c in (
            ("ReLU: pendiente 1 si está activa", PURPLE),
            ("buena inicialización de pesos", TEAL),
            ("conexiones residuales (video 3)", PINK))]).arrange(DOWN, buff=0.18).move_to([4.75, -0.6, 0])
        tf = safe_text("remedios", size=20, color=MUTED, weight=BOLD).next_to(fixes, UP, buff=0.15)
        self.play(FadeIn(tf), LaggedStart(*[FadeIn(f, shift=LEFT * 0.1) for f in fixes], lag_ratio=0.25))
        msg = safe_text("Las primeras capas casi no aprenden si el gradiente llega en $10^{-6}$", size=21,
                        color=MUTED).move_to([0, -3.05, 0])
        self.play(FadeIn(msg))

    # ------------------------------------------------------------------
    def code(self) -> None:
        self.beat("codigo")
        self.start("Implementación", "La red de Baarle en PyTorch y en scikit-learn", TEAL)
        torch_lines = [
            "red = nn.Sequential(",
            "    nn.Linear(2, 16), nn.ReLU(),",
            "    nn.Linear(16, 16), nn.ReLU(),",
            "    nn.Linear(16, 1))          # logit",
            "perdida = nn.BCEWithLogitsLoss()",
            "opt = torch.optim.Adam(red.parameters(), lr=0.01)",
            "for epoca in range(6000):",
            "    opt.zero_grad()",
            "    L = perdida(red(X), y)     # adelante",
            "    L.backward()               # atrás",
            "    opt.step()                 # paso",
        ]
        tb = code_block(torch_lines, size=17, accent={8: TEAL, 9: RED, 10: YELLOW}).move_to([-3.05, -0.2, 0])
        tt = safe_text("PyTorch", size=22, color=ORANGE, weight=BOLD).next_to(tb, UP, buff=0.12).align_to(tb, LEFT)
        sk_lines = [
            "from sklearn.neural_network import MLPClassifier",
            "mlp = MLPClassifier(hidden_layer_sizes=(16, 16),",
            "                    activation='relu', max_iter=6000)",
            "mlp.fit(X, y)",
        ]
        sb = code_block(sk_lines, size=13).move_to([3.85, 1.05, 0])
        st = safe_text("scikit-learn", size=22, color=BLUE, weight=BOLD).next_to(sb, UP, buff=0.12).align_to(sb, LEFT)
        self.play(FadeIn(tt), FadeIn(tb[0]), LaggedStart(*[FadeIn(r) for r in tb[1]], lag_ratio=0.08),
                  run_time=2.2)
        self.play(FadeIn(st), FadeIn(sb))
        notes = VGroup(
            safe_text("L.backward() es la retropropagación:", size=20, color=MUTED),
            safe_text("calcula los 337 gradientes de una vez", size=20, color=INK),
            safe_text("la sigmoide va dentro de la pérdida", size=20, color=MUTED),
            safe_text("(más estable numéricamente)", size=20, color=MUTED),
            safe_text("ver la clase «PyTorch y JAX»", size=20, color=TEAL),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([3.9, -1.3, 0])
        self.play(FadeIn(notes, shift=LEFT * 0.1))
