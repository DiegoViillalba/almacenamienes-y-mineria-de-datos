"""Acto 9 · Softmax con el formalismo completo.

Del puntaje a la probabilidad, el vínculo con la sigmoide, la entropía cruzada,
el gradiente y su regla de actualización, el perceptrón y la SVM multiclase, la
comparación numérica bisagra contra entropía cruzada, y los dos trucos de
softmax (restar el máximo, temperatura). Los puntajes (−2.85, 0.86, 0.28) con
tercera clase correcta recorren todo el acto.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.data_extra import (BIG, BIG_SHIFT, CE_EX, HINGE_EX, PERRO_EX, P_EX, SW, SW_NEW, SX, SY, S_ETA,
                                 S_EX, S_P, TEMP_F, TEMP_VALUES, Y_EX, softmax)
from sections.part_logmath import fit_right, mini_axes, plot
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PINK, PURPLE, RED, TEAL, YELLOW,
                            card, numeral, safe_text, table, tex)

CLS = [BLUE, ORANGE, PINK]
NAMES = ["1", "2", "3"]


def bar_chart(center, values, colors, *, ymax, ymin=0.0, width=3.2, height=2.3, fmt="{:.2f}",
              title=None, label_size=16, tags=None) -> VGroup:
    """Barras con línea base; admite valores negativos. Devuelve un VGroup."""
    n = len(values)
    cx, cy = center[0], center[1]
    top, bottom = cy + height / 2, cy - height / 2
    scale = height / (ymax - ymin)
    base_y = bottom + (-ymin) * scale
    out = VGroup(Line([cx - width / 2, base_y, 0], [cx + width / 2, base_y, 0], color=GRID, stroke_width=2))
    bw = width / n * 0.6
    for i, (v, col) in enumerate(zip(values, colors)):
        x = cx - width / 2 + (i + 0.5) * width / n
        h = max(abs(v) * scale, 0.02)
        r = Rectangle(width=bw, height=h, stroke_width=0, fill_color=col, fill_opacity=0.85)
        if v >= 0:
            r.move_to([x, base_y + h / 2, 0])
            lab = safe_text(fmt.format(v), size=label_size, color=INK, weight=BOLD).next_to(r, UP, buff=0.05)
        else:
            r.move_to([x, base_y - h / 2, 0])
            lab = safe_text(fmt.format(v), size=label_size, color=INK, weight=BOLD).next_to(r, DOWN, buff=0.05)
        tag = safe_text((tags or NAMES)[i], size=label_size + 2, color=col, weight=BOLD).move_to(
            [x, bottom - 0.2, 0])
        out.add(r, lab, tag)
    if title:
        out.add(safe_text(title, size=18, color=MUTED, max_width=width + 0.4).move_to([cx, top + 0.3, 0]))
    return out


class SoftmaxMathSection:
    def softmax_math(self) -> None:
        self.softmax_scores()
        self.softmax_sigmoid()
        self.cross_entropy()
        self.softmax_gradient()
        self.multi_perceptron()
        self.multi_svm()
        self.svm_vs_ce()
        self.softmax_overflow()
        self.softmax_temperature()

    # ------------------------------------------------------------------
    def softmax_scores(self) -> None:
        self.beat("109")
        self.start("Softmax", "De puntajes a probabilidades", PURPLE)
        form = tex(r"\mathrm{softmax}(f_1,\dots,f_C) = \Big(\frac{e^{f_1}}{\sum_j e^{f_j}},\ \dots,\ \frac{e^{f_C}}{\sum_j e^{f_j}}\Big)",
                   size=32, color=PURPLE, max_width=9.5).move_to([0, 2.0, 0])
        intro = safe_text("$C$ clases, $C$ funciones de puntaje $f_1,\\dots,f_C$ (aquí $f_c = \\mathbf{w}_c^\\top\\mathbf{x}$)",
                          size=20, color=MUTED).next_to(form, DOWN, buff=0.15)
        self.play(Write(form), FadeIn(intro))
        e = np.exp(S_EX)
        a = bar_chart((-4.4, -0.55), S_EX, CLS, ymax=1.2, ymin=-3.2, title="puntajes $f_c$", fmt="{:+.2f}")
        b = bar_chart((0.0, -0.55), e, CLS, ymax=2.7, ymin=-0.0, title="$e^{f_c}$", fmt="{:.2f}")
        c = bar_chart((4.4, -0.55), P_EX, CLS, ymax=0.8, ymin=0.0, title="probabilidades", fmt="{:.3f}")
        ar1 = Arrow([-2.55, -0.55, 0], [-1.85, -0.55, 0], buff=0, color=MUTED, stroke_width=4)
        ar2 = Arrow([1.85, -0.55, 0], [2.55, -0.55, 0], buff=0, color=MUTED, stroke_width=4)
        l1 = tex(r"\exp", size=24, color=MUTED).next_to(ar1, UP, buff=0.05)
        l2 = tex(r"\div\textstyle\sum", size=22, color=MUTED).next_to(ar2, UP, buff=0.05)
        self.play(FadeIn(a))
        self.play(GrowArrow(ar1), FadeIn(l1), FadeIn(b))
        self.beat("110")
        self.play(GrowArrow(ar2), FadeIn(l2), FadeIn(c))
        s = safe_text(f"suma = {P_EX.sum():.0f}", size=20, color=YELLOW, weight=BOLD).next_to(c, DOWN, buff=0.5)
        facts = VGroup(
            safe_text("Salidas entre 0 y 1 que suman 1", size=21, color=INK, weight=BOLD),
            safe_text("Si un puntaje domina a los demás, su probabilidad se acerca a 1", size=21, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([-1.5, -3.0, 0])
        self.play(FadeIn(s), FadeIn(facts))

    def softmax_sigmoid(self) -> None:
        self.beat("111")
        self.start("Softmax", "Para dos clases es la sigmoide", PURPLE)
        L = VGroup(
            tex(r"\mathrm{softmax}(0, f) = \Big(\frac{e^0}{e^0 + e^f},\ \frac{e^f}{e^0 + e^f}\Big)", size=30, max_width=6.8),
            tex(r"= \Big(\frac{1}{1 + e^f},\ \frac{e^f}{1 + e^f}\Big)", size=30, color=PURPLE, max_width=6.8),
            tex(r"= \big(1 - \sigma(f),\ \sigma(f)\big)", size=34, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([-2.7, 1.1, 0])
        L.align_to([-6.4, 0, 0], LEFT)
        self.play(Write(L[0]))
        self.play(Write(L[1]))
        self.play(Write(L[2]))
        f = ValueTracker(-3.0)
        center = (3.5, -0.2)

        def bars():
            p = softmax([0.0, f.get_value()])
            return bar_chart(center, p, [BLUE, ORANGE], ymax=1.05, ymin=0.0, width=2.6, height=2.9, tags=["0", "$f$"],
                             label_size=20)

        chart = always_redraw(bars)
        read = always_redraw(lambda: VGroup(
            safe_text(f"$f =$ {f.get_value():+.1f}", size=26, color=PURPLE, weight=BOLD),
            safe_text(f"$\\sigma(f) =$ {1 / (1 + np.exp(-f.get_value())):.2f}", size=24, color=YELLOW, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([3.5, 2.1, 0]))
        self.add(chart)
        self.play(FadeIn(read))
        self.play(f.animate.set_value(3.0), run_time=4.5, rate_func=smooth)
        for m in (chart, read):
            m.clear_updaters()
        cap = VGroup(safe_text("Softmax es la generalización de", size=24, color=YELLOW, weight=BOLD),
                     safe_text("la sigmoide a más de dos clases", size=24, color=YELLOW, weight=BOLD)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).next_to(L, DOWN, buff=0.7).align_to(L, LEFT)
        self.play(FadeIn(cap))

    def cross_entropy(self) -> None:
        self.beat("112")
        self.start("Entropía cruzada", "La pérdida natural para softmax", GREEN)
        L = VGroup(
            tex(r"\ell(W,\mathbf{x}_i,y_i) = -\log P_W(y_i\mid\mathbf{x}_i) = -\log\Big(\frac{\exp(\mathbf{w}_{y_i}^\top\mathbf{x}_i)}{\sum_j\exp(\mathbf{w}_j^\top\mathbf{x}_i)}\Big)",
                size=30, color=RED, max_width=11.8),
            safe_text("Es también la entropía cruzada entre la distribución «empírica» $\\hat P(c\\mid\\mathbf{x}_i) = \\mathbb{I}[c = y_i]$ y la estimada $P_W$:",
                      size=21, max_width=12.0),
            tex(r"-\sum_c \hat P(c\mid\mathbf{x}_i)\,\log P_W(c\mid\mathbf{x}_i)", size=32, color=PURPLE),
        ).arrange(DOWN, buff=0.28).move_to([0, 1.1, 0])
        self.play(Write(L[0]))
        self.play(FadeIn(L[1]), Write(L[2]))
        emp = np.zeros(3)
        emp[Y_EX] = 1.0
        a = bar_chart((-3.3, -1.55), emp, [RED, RED, RED], ymax=1.2, width=3.0, height=1.9, fmt="{:.0f}",
                      title="empírica $\\hat P(c\\mid\\mathbf{x}_i)$")
        b = bar_chart((3.3, -1.55), P_EX, CLS, ymax=0.8, width=3.0, height=1.9, fmt="{:.3f}",
                      title="estimada $P_W(c\\mid\\mathbf{x}_i)$")
        self.play(FadeIn(a), FadeIn(b))
        res = tex(rf"\ell = -\log P_W(3\mid\mathbf{{x}}_i) = -\log {P_EX[Y_EX]:.3f} = {CE_EX:.2f}", size=30, color=YELLOW
                  ).move_to([0, -3.2, 0])
        self.play(Write(res))

    def softmax_gradient(self) -> None:
        self.beat("113")
        self.start("SGD con entropía cruzada", "Gradiente y regla de actualización", GREEN)
        L = VGroup(
            tex(r"\ell = -\mathbf{w}_{y_i}^\top\mathbf{x}_i + \log\Big(\sum_j\exp(\mathbf{w}_j^\top\mathbf{x}_i)\Big)", size=28, max_width=6.9),
            tex(r"\nabla_{\mathbf{w}_{y_i}}\ell = -\mathbf{x}_i + \frac{\exp(\mathbf{w}_{y_i}^\top\mathbf{x}_i)\,\mathbf{x}_i}{\sum_j\exp(\mathbf{w}_j^\top\mathbf{x}_i)}"
                r" = \big(P_W(y_i\mid\mathbf{x}_i) - 1\big)\,\mathbf{x}_i", size=24, color=PURPLE, max_width=6.9),
            tex(r"\nabla_{\mathbf{w}_c}\ell = P_W(c\mid\mathbf{x}_i)\,\mathbf{x}_i\qquad (c \ne y_i)", size=26, color=PURPLE, max_width=6.9),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([-2.9, 1.2, 0])
        L.align_to([-6.4, 0, 0], LEFT)
        upd = VGroup(
            tex(r"\mathbf{w}_{y_i} \leftarrow \mathbf{w}_{y_i} + \eta\,\big(1 - P_W(y_i\mid\mathbf{x}_i)\big)\,\mathbf{x}_i", size=28, color=YELLOW,
                max_width=6.9),
            tex(r"\mathbf{w}_c \leftarrow \mathbf{w}_c - \eta\,P_W(c\mid\mathbf{x}_i)\,\mathbf{x}_i\qquad (c \ne y_i)", size=28, color=YELLOW,
                max_width=6.9),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([-2.9, -1.95, 0])
        upd.align_to(L, LEFT)
        ax = Axes(x_range=[-1.6, 1.6, 1], y_range=[-1.6, 1.6, 1], x_length=4.2, y_length=4.2, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}).move_to([4.1, 0.05, 0])
        self.play(Write(L[0]))
        self.play(Write(L[1]))
        self.play(Write(L[2]))
        self.beat("114")
        self.play(Write(upd[0]))
        self.play(Write(upd[1]))
        self.play(Create(ax))
        x_arrow = Arrow(ax.c2p(0, 0), ax.c2p(*SX), buff=0, color=YELLOW, stroke_width=6, max_tip_length_to_length_ratio=0.12)
        olds = VGroup(*[Arrow(ax.c2p(0, 0), ax.c2p(*SW[c]), buff=0, color=CLS[c], stroke_width=3.5,
                              max_tip_length_to_length_ratio=0.14).set_opacity(0.55) for c in range(3)])
        news = VGroup(*[Arrow(ax.c2p(0, 0), ax.c2p(*SW_NEW[c]), buff=0, color=CLS[c], stroke_width=6,
                              max_tip_length_to_length_ratio=0.14) for c in range(3)])
        lx = tex(r"\mathbf{x}_i", size=26, color=YELLOW).next_to(x_arrow.get_end(), UR, buff=0.05)
        labs = VGroup(*[tex(rf"\mathbf{{w}}_{c + 1}", size=24, color=CLS[c]).next_to(SW[c][None, :].tolist()[0] and ax.c2p(*SW[c]), d, buff=0.08)
                        for c, d in zip(range(3), (RIGHT, UP, DOWN))])
        info = VGroup(
            tex(rf"P_W = ({S_P[0]:.2f},\ {S_P[1]:.2f},\ {S_P[2]:.2f}),\quad \eta = {S_ETA:g}", size=24, color=MUTED),
            safe_text("clase correcta: la 3", size=18, color=MUTED)).arrange(DOWN, buff=0.08).next_to(ax, DOWN, buff=0.2)
        self.play(GrowArrow(x_arrow), FadeIn(lx), LaggedStart(*[GrowArrow(o) for o in olds], lag_ratio=0.2), FadeIn(labs),
                  FadeIn(info))
        self.play(LaggedStart(*[Transform(o, n) for o, n in zip(olds, news)], lag_ratio=0.2), run_time=2.0)
        note = safe_text("la 3 se acerca a $\\mathbf{x}_i$; las demás se alejan", size=18, color=YELLOW,
                         max_width=4.8).next_to(info, DOWN, buff=0.1)
        self.play(FadeIn(note))

    # ------------------------------------------------------------------
    def multi_perceptron(self) -> None:
        self.beat("115")
        self.start("Perceptrón multiclase", "Que gane el puntaje correcto", ORANGE)
        L = VGroup(
            safe_text("$y \\in \\{1,\\dots,C\\}$,  $C$ puntajes $f_c(\\mathbf{x}) = \\mathbf{w}_c^\\top\\mathbf{x}$,  $W$ con filas $\\mathbf{w}_c$", size=22),
            tex(r"\hat y = \arg\max_c f_c(\mathbf{x})", size=30, color=PURPLE),
            tex(r"\ell(W,\mathbf{x}_i,y_i) = \sum_{c \ne y_i}\max\big[0,\ \mathbf{w}_c^\top\mathbf{x}_i - \mathbf{w}_{y_i}^\top\mathbf{x}_i\big]",
                size=30, color=RED, max_width=8.5),
            safe_text("el puntaje de la clase correcta debe superar al de cada clase incorrecta", size=19, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.26).move_to([-0.8, 0.95, 0])
        L.align_to([-6.4, 0, 0], LEFT)
        for m in L[:2]:
            self.play(FadeIn(m))
        self.play(Write(L[2]), FadeIn(L[3]))
        g = VGroup(
            tex(r"\nabla_{\mathbf{w}_{y_i}}\ell = -\sum_{c\ne y_i}\mathbb{I}\big[\mathbf{w}_c^\top\mathbf{x}_i > \mathbf{w}_{y_i}^\top\mathbf{x}_i\big]\,\mathbf{x}_i",
                size=26, color=PURPLE, max_width=8.5),
            tex(r"\nabla_{\mathbf{w}_c}\ell = \mathbb{I}\big[\mathbf{w}_c^\top\mathbf{x}_i > \mathbf{w}_{y_i}^\top\mathbf{x}_i\big]\,\mathbf{x}_i\quad(c \ne y_i)",
                size=26, color=PURPLE, max_width=8.5),
            tex(r"\text{para cada } c \text{ con } \mathbf{w}_c^\top\mathbf{x}_i > \mathbf{w}_{y_i}^\top\mathbf{x}_i:\ \ \mathbf{w}_{y_i} \leftarrow \mathbf{w}_{y_i} + \eta\,\mathbf{x}_i,\quad \mathbf{w}_c \leftarrow \mathbf{w}_c - \eta\,\mathbf{x}_i",
                size=24, color=YELLOW, max_width=12.4),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.24).move_to([-0.8, -1.85, 0])
        g.align_to(L, LEFT)
        self.play(Write(g[0]))
        self.play(Write(g[1]))
        self.play(Write(g[2]))
        self.beat("116")
        self.start("Perceptrón multiclase", "¿Equivale a $C$ clasificadores independientes?", ORANGE)
        rows = [["clase", "puntaje", "independientes (uno contra todos)", "perceptrón multiclase"]]
        cls = [PINK, ORANGE, BLUE]
        names = ["gato (correcta)", "perro", "barco"]
        indep = ["no hace nada", "disminuye", "disminuye"]
        multi = ["aumenta", "disminuye", "no hace nada"]
        colors = []
        for i in range(3):
            rows.append([names[i], f"{PERRO_EX[i]:.1f}", indep[i], multi[i]])
            colors.append([cls[i], INK, cls[i], cls[i]])
        tbl = table(rows, col_widths=[2.6, 1.6, 4.6, 3.2], size=22, row_h=0.62, colors=colors).move_to([0, 0.8, 0])
        self.play(FadeIn(tbl[0]), FadeIn(tbl[-1]))
        self.play(LaggedStart(*[FadeIn(r) for r in tbl[1:-1]], lag_ratio=0.3), run_time=2.0)
        why = VGroup(
            safe_text("Independientes: cada clasificador mira sólo su propio signo (perro y barco dan puntaje positivo: bajan).",
                      size=19, color=MUTED, max_width=12.4),
            safe_text("Multiclase: sólo importa el orden. El perro (101.4) supera al gato (65.1): sube el gato, baja el perro;",
                      size=19, color=YELLOW, weight=BOLD, max_width=12.4),
            safe_text("el barco (24.9) está por debajo del gato y no estorba.", size=19, color=YELLOW, weight=BOLD, max_width=12.4),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([0, -1.85, 0])
        self.play(FadeIn(why[0]))
        self.play(FadeIn(why[1]), FadeIn(why[2]))
        no = safe_text("No: no es lo mismo que entrenar $C$ clasificadores por separado", size=22, color=RED, weight=BOLD
                       ).move_to([0, -3.05, 0])
        self.play(FadeIn(no))

    def multi_svm(self) -> None:
        self.beat("117")
        self.start("SVM multiclase", "Con margen: ganar al menos por 1", PINK)
        L = VGroup(
            tex(r"\ell(\mathbf{w},\mathbf{x}_i,y_i) = \frac{\lambda}{2n}\lVert\mathbf{w}\rVert^2 + \max[0,\ 1 - y_i\mathbf{w}^\top\mathbf{x}_i]",
                size=26, color=MUTED, max_width=7.0),
            tex(r"\ell(W,\mathbf{x}_i,y_i) = \frac{\lambda}{2n}\lVert W\rVert^2 + \sum_{c\ne y_i}\max\big[0,\ 1 - \mathbf{w}_{y_i}^\top\mathbf{x}_i + \mathbf{w}_c^\top\mathbf{x}_i\big]",
                size=26, color=PURPLE, max_width=7.0),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([-2.9, 1.7, 0])
        L.align_to([-6.4, 0, 0], LEFT)
        self.play(FadeIn(L[0]))
        self.play(Write(L[1]))
        ax, deco = mini_axes((3.6, -0.3, 0), 5.2, 3.5, (-1.5, 3), (0, 3.0), xticks=(-1, 1, 2), yticks=(0, 1, 2),
                             xlabel="", ylabel="pérdida")
        xl = safe_text("puntaje correcto − puntaje incorrecto", size=17, color=MUTED).next_to(ax, DOWN, buff=0.45)
        hs = plot(ax, lambda m: max(0.0, 1 - m), (-1.5, 3), RED, 5)
        pts = VGroup(Dot(ax.c2p(0, 1), radius=0.07, color=YELLOW), tex(r"(0,\,1)", size=20, color=YELLOW).next_to(ax.c2p(0, 1), UR, buff=0.05),
                     Dot(ax.c2p(1, 0), radius=0.07, color=YELLOW), tex(r"(1,\,0)", size=20, color=YELLOW).next_to(ax.c2p(1, 0), UR, buff=0.05))
        self.play(Create(ax), FadeIn(deco), FadeIn(xl))
        self.play(Create(hs), FadeIn(pts))
        note = VGroup(safe_text("el puntaje correcto debe superar al incorrecto", size=20, color=PINK, weight=BOLD),
                      safe_text("por al menos un margen de 1", size=20, color=PINK, weight=BOLD)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).next_to(L, DOWN, buff=0.4).align_to(L, LEFT)
        self.play(FadeIn(note))
        self.beat("118")
        g = VGroup(
            tex(r"\nabla_{\mathbf{w}_{y_i}} = \frac{\lambda}{n}\mathbf{w}_{y_i} - \sum_{c\ne y_i}\mathbb{I}\big[\mathbf{w}_{y_i}^\top\mathbf{x}_i - \mathbf{w}_c^\top\mathbf{x}_i < 1\big]\mathbf{x}_i",
                size=22, color=MUTED, max_width=7.0),
            tex(r"\text{para cada } c \ne y_i \text{ con } \mathbf{w}_{y_i}^\top\mathbf{x}_i - \mathbf{w}_c^\top\mathbf{x}_i < 1:\ \ \mathbf{w}_{y_i} \leftarrow \mathbf{w}_{y_i} + \eta\,\mathbf{x}_i,\ \ \mathbf{w}_c \leftarrow \mathbf{w}_c - \eta\,\mathbf{x}_i",
                size=21, color=YELLOW, max_width=7.0),
            tex(r"\text{para todo } c:\ \ \mathbf{w}_c \leftarrow \Big(1 - \eta\frac{\lambda}{n}\Big)\mathbf{w}_c", size=24, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.24).next_to(note, DOWN, buff=0.35).align_to(L, LEFT)
        self.play(FadeIn(g[0]))
        self.play(Write(g[1]))
        self.play(Write(g[2]))
        marg = [S_EX[Y_EX] - S_EX[c] for c in range(3)]
        ex = VGroup(
            safe_text(f"3.ª correcta; contra la 1.ª: margen {marg[0]:+.2f} ≥ 1, sin pérdida", size=19, color=GREEN, max_width=6.8),
            safe_text(f"contra la 2.ª: margen {marg[1]:+.2f} < 1, pérdida {1 - marg[1]:.2f}", size=19, color=YELLOW, max_width=6.8),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).next_to(g, DOWN, buff=0.25).align_to(L, LEFT)
        self.play(FadeIn(ex))

    def svm_vs_ce(self) -> None:
        self.beat("119")
        self.start("Dos pérdidas, un mismo clasificador", "Bisagra contra entropía cruzada", YELLOW)
        sc = bar_chart((-5.2, -0.3), S_EX, CLS, ymax=1.2, ymin=-3.2, width=2.2, height=2.9, title="puntajes", fmt="{:+.2f}",
                       label_size=15)
        self.play(FadeIn(sc))
        # Dos tarjetas: SVM y softmax
        ch = card(4.4, 3.3, RED).move_to([-1.15, -0.3, 0])
        cc = card(4.4, 3.3, GREEN).move_to([3.65, -0.3, 0])
        marg = [S_EX[Y_EX] - S_EX[c] for c in range(3)]
        th = VGroup(
            safe_text("bisagra (SVM)", size=22, color=RED, weight=BOLD),
            tex(rf"\max[0,\,1 - ({S_EX[Y_EX]:.2f}) + ({S_EX[0]:.2f})] = 0", size=21, max_width=4.1),
            tex(rf"\max[0,\,1 - ({S_EX[Y_EX]:.2f}) + ({S_EX[1]:.2f})] = {1 - marg[1]:.2f}", size=21, max_width=4.1),
            tex(rf"\ell_{{\text{{bisagra}}}} = {HINGE_EX:.2f}", size=30, color=RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to(ch)
        e = np.exp(S_EX)
        tc = VGroup(
            safe_text("entropía cruzada", size=22, color=GREEN, weight=BOLD),
            tex(rf"P_W = ({P_EX[0]:.3f},\ {P_EX[1]:.3f},\ {P_EX[2]:.3f})", size=22, max_width=4.1),
            tex(rf"-\log P_W(3\mid\mathbf{{x}}) = -\log {P_EX[Y_EX]:.3f}", size=21, max_width=4.1),
            tex(rf"\ell_{{\text{{entropía}}}} = {CE_EX:.2f}", size=30, color=GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to(cc)
        self.play(FadeIn(ch), FadeIn(th[0]))
        self.play(Write(th[1]), Write(th[2]))
        self.play(Write(th[3]))
        self.play(FadeIn(cc), FadeIn(tc[0]))
        self.play(FadeIn(tc[1]), Write(tc[2]))
        self.play(Write(tc[3]))
        self.beat("120")
        self.clear()
        head = self.heading("Dos pérdidas, un mismo clasificador", "Si el puntaje correcto sube", YELLOW)
        self.add(head)
        ax, deco = mini_axes((-2.3, -0.4, 0), 6.3, 3.9, (0, 5), (0, 2.1), xticks=(1, 2, 3, 4, 5), yticks=(0, 1, 2),
                             xlabel="$f_3$", ylabel="pérdida")

        def hinge(s):
            return sum(max(0.0, 1 - s + S_EX[c]) for c in (0, 1))

        def ce(s):
            z = np.array([S_EX[0], S_EX[1], s])
            return -np.log(softmax(z)[2])

        g1 = plot(ax, hinge, (0, 5), RED, 5)
        g2 = plot(ax, ce, (0, 5), GREEN, 5)
        l1 = safe_text("bisagra", size=19, color=RED, weight=BOLD).next_to(ax.c2p(0.1, hinge(0.1)), RIGHT, buff=0.15)
        l2 = safe_text("entropía cruzada", size=19, color=GREEN, weight=BOLD).next_to(ax.c2p(4.6, ce(4.6)), UP, buff=0.4)
        self.play(Create(ax), FadeIn(deco))
        self.play(Create(g1), Create(g2), FadeIn(l1), FadeIn(l2))
        s = ValueTracker(S_EX[2])
        d1 = always_redraw(lambda: Dot(ax.c2p(s.get_value(), hinge(s.get_value())), radius=0.09, color=RED))
        d2 = always_redraw(lambda: Dot(ax.c2p(s.get_value(), ce(s.get_value())), radius=0.09, color=GREEN))
        read = always_redraw(lambda: VGroup(
            safe_text(f"$f_3 =$ {s.get_value():.2f}", size=24, color=INK, weight=BOLD),
            safe_text(f"bisagra = {hinge(s.get_value()):.2f}", size=22, color=RED, weight=BOLD),
            safe_text(f"entropía = {ce(s.get_value()):.2f}", size=22, color=GREEN, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([1.9, 1.5, 0], aligned_edge=LEFT))
        self.add(d1, d2)
        self.play(FadeIn(read))
        self.play(s.animate.set_value(4.5), run_time=4.0, rate_func=linear)
        for m in (d1, d2, read):
            m.clear_updaters()
        thr = S_EX[1] + 1
        t = VGroup(
            safe_text(f"La bisagra llega a 0 cuando $f_3 \\geq$ {thr:.2f}:", size=20, color=RED, weight=BOLD),
            safe_text("ya cumple el margen y deja de aprender", size=20, color=RED, weight=BOLD),
            safe_text("La entropía cruzada nunca llega a 0:", size=20, color=GREEN, weight=BOLD),
            safe_text("siempre pide más confianza", size=20, color=GREEN, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([1.9, -1.3, 0], aligned_edge=LEFT)
        t[2].shift(DOWN * 0.2), t[3].shift(DOWN * 0.2)
        fit_right(t, 1.9, 6.95)
        self.play(FadeIn(t))

    # ------------------------------------------------------------------
    def softmax_overflow(self) -> None:
        self.beat("121")
        self.start("Un truco de softmax", "Restar el máximo", PURPLE)
        L = VGroup(
            safe_text("Los exponenciales pueden crecer tanto que desbordan la computadora", size=22),
            tex(r"\frac{e^{f_c + K}}{\sum_j e^{f_j + K}} = \frac{e^{K}\,e^{f_c}}{e^{K}\sum_j e^{f_j}} = \frac{e^{f_c}}{\sum_j e^{f_j}}",
                size=34, color=PURPLE, max_width=9.5),
            safe_text("Sumar la misma constante a todos los puntajes no cambia el resultado", size=21, color=MUTED),
            tex(r"K = -\max_j f_j\quad(\text{el puntaje mayor pasa a ser } 0)", size=30, color=YELLOW),
        ).arrange(DOWN, buff=0.3).move_to([0, 0.95, 0])
        for m in L[:3]:
            self.play(FadeIn(m))
        self.play(Write(L[3]))
        self.beat("122")
        e = np.exp(BIG_SHIFT)
        pr = softmax(BIG)
        a = VGroup(
            safe_text("Directo", size=22, color=RED, weight=BOLD),
            tex(rf"f = ({BIG[0]:g},\ {BIG[1]:g},\ {BIG[2]:g})", size=26, max_width=5.4),
            tex(r"e^{1000} = \infty\ \ (\text{desborda})\ \Rightarrow\ \infty/\infty = \text{nan}", size=24, color=RED, max_width=5.4),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        b = VGroup(
            safe_text("Restando el máximo", size=22, color=GREEN, weight=BOLD),
            tex(rf"f + K = ({BIG_SHIFT[0]:g},\ {BIG_SHIFT[1]:g},\ {BIG_SHIFT[2]:g})", size=26, max_width=5.4),
            tex(rf"e^{{f+K}} = ({e[0]:.3f},\ {e[1]:.3f},\ {e[2]:.0f})\ \Rightarrow\ ({pr[0]:.3f},\ {pr[1]:.3f},\ {pr[2]:.3f})",
                size=24, color=GREEN, max_width=5.8),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        ca = card(5.9, 2.2, RED).move_to([-3.4, -2.0, 0])
        cb = card(6.3, 2.2, GREEN).move_to([3.45, -2.0, 0])
        a.move_to(ca)
        b.move_to(cb)
        self.play(FadeIn(ca), FadeIn(a))
        self.play(FadeIn(cb), FadeIn(b))

    def softmax_temperature(self) -> None:
        self.beat("123")
        self.start("Otro truco de softmax", "Temperatura: concentrar o repartir", PURPLE)
        form = tex(r"\mathrm{softmax}(f_1,\dots,f_C;\,T) = \Big(\frac{\exp(f_1/T)}{\sum_j\exp(f_j/T)},\ \dots,\ \frac{\exp(f_C/T)}{\sum_j\exp(f_j/T)}\Big)",
                   size=28, color=PURPLE, max_width=11.8).move_to([0, 2.0, 0])
        self.play(Write(form))
        T = ValueTracker(0.3)
        center = (-3.3, -0.55)
        f0 = TEMP_F

        def chart():
            return bar_chart(center, softmax(f0, T.get_value()), CLS, ymax=1.05, width=3.6, height=2.8, label_size=20)

        ch = always_redraw(chart)
        read = always_redraw(lambda: VGroup(
            safe_text(f"$T =$ {T.get_value():.1f}", size=30, color=YELLOW, weight=BOLD),
            safe_text(f"puntajes $({f0[0]:g},\\ {f0[1]:g},\\ {f0[2]:g})$", size=18, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([-3.3, 1.2, 0]))
        self.add(ch)
        self.play(FadeIn(read))
        self.play(T.animate.set_value(1.0), run_time=2.0)
        self.beat("124")
        self.play(T.animate.set_value(6.0), run_time=3.5)
        for m in (ch, read):
            m.clear_updaters()
        rows = [["$T$", "probabilidades"]]
        for t in TEMP_VALUES:
            p = softmax(f0, t)
            rows.append([f"{t:g}", f"({p[0]:.3f},  {p[1]:.3f},  {p[2]:.3f})"])
        tbl = table(rows, col_widths=[1.0, 4.2], size=20, row_h=0.46).move_to([3.7, 0.3, 0])
        facts = VGroup(
            safe_text("$T$ cerca de 0: domina el mayor; casi un vector «one-hot»", size=19, color=INK),
            safe_text("$T$ alta: tiende a la distribución uniforme", size=19, color=INK),
            safe_text("(cada $e^{f}$ se eleva a la potencia $1/T$ antes de normalizar)", size=17, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([3.7, -2.1, 0])
        fit_right(facts, 0.7, 6.95)
        self.play(FadeIn(tbl[0]), FadeIn(tbl[-1]))
        self.play(LaggedStart(*[FadeIn(r) for r in tbl[1:-1]], lag_ratio=0.25))
        self.play(FadeIn(facts))
