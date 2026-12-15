"""Acto 3 (ampliación) · Mínimos cuadrados en notación matricial.

Tres estados que formalizan lo que el acto ya mostró con números: la pérdida
como ‖Xw − y‖², la derivación línea por línea del gradiente y la lectura de los
cuadrados como máxima verosimilitud con ruido normal. Todo con los seis
estudiantes y w = (−1.4, 0.4).
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.data import HOURS, HX, HYPM, OLS0, OLS1
from sections.data_extra import GRAD_OLS0, RESID, SSE, XMAT, XTX, XTY
from sections.part02_ols import hours_axes
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PURPLE, RED, TEAL, YELLOW,
                            card, marker, safe_text, tex)


def pmat(rows, fmt="{:g}") -> str:
    body = r" \\ ".join(" & ".join(fmt.format(v) for v in np.atleast_1d(r)) for r in rows)
    return r"\begin{pmatrix}" + body + r"\end{pmatrix}"


class OLSMathSection:
    def ols_math(self) -> None:
        self.ols_matrices()
        self.ols_gradient()
        self.ols_mle()

    # ------------------------------------------------------------------
    def ols_matrices(self) -> None:
        self.beat("32")
        self.start("Mínimos cuadrados, con matrices", "Pérdida = norma al cuadrado", BLUE)
        loss = tex(r"\hat L(\mathbf{w}) = \frac{1}{n}\sum_{i=1}^{n}\big(\mathbf{w}^\top\mathbf{x}_i - y_i\big)^2"
                   r" = \frac{1}{n}\,\lVert X\mathbf{w} - \mathbf{y}\rVert_2^2", size=38, color=INK,
                   max_width=11.5).move_to([0, 1.65, 0])
        self.play(Write(loss))
        w = (OLS0, OLS1)
        X = tex(pmat(XMAT, "{:g}"), size=30, color=BLUE)
        wv = tex(pmat([[w[0]], [w[1]]], "{:g}"), size=30, color=PURPLE)
        yv = tex(pmat(HYPM.reshape(-1, 1), "{:+.0f}"), size=30, color=ORANGE)
        rv = tex(pmat(RESID.reshape(-1, 1), "{:+.1f}"), size=30, color=RED)
        ops = [tex(s, size=34, color=MUTED) for s in ("", "-", "=")]
        row = VGroup(X, wv, ops[1], yv, ops[2], rv).arrange(RIGHT, buff=0.32).move_to([0, -0.35, 0])
        labs = VGroup(
            tex(r"X \ (6\times 2)", size=24, color=BLUE).next_to(X, DOWN, buff=0.2),
            tex(r"\mathbf{w}", size=26, color=PURPLE).next_to(wv, DOWN, buff=0.2),
            tex(r"\mathbf{y}", size=26, color=ORANGE).next_to(yv, DOWN, buff=0.2),
            tex(r"X\mathbf{w}-\mathbf{y}", size=24, color=RED).next_to(rv, DOWN, buff=0.2),
        )
        row_n = safe_text(r"fila $i$ de $X$ es $\mathbf{x}_i^\top = (1,\ x_i)$", size=20,
                          color=MUTED).next_to(labs[0], DOWN, buff=0.18)
        self.play(FadeIn(X), FadeIn(labs[0]), FadeIn(row_n))
        self.play(FadeIn(wv), FadeIn(labs[1]))
        self.play(FadeIn(ops[1]), FadeIn(yv), FadeIn(labs[2]))
        self.play(FadeIn(ops[2]), FadeIn(rv), FadeIn(labs[3]))
        self.beat("33")
        res = VGroup(
            tex(r"\lVert X\mathbf{w}-\mathbf{y}\rVert^2 = 0 + 0.4^2 + 1.2^2 + 1.2^2 + 0.4^2 + 0 = "
                + f"{SSE:.1f}", size=30, color=RED),
            tex(rf"\hat L = \tfrac{{1}}{{6}}\cdot {SSE:.1f} \approx {SSE / 6:.2f}", size=32,
                color=YELLOW),
        ).arrange(RIGHT, buff=0.6).move_to([0, -2.85, 0])
        box = SurroundingRectangle(rv, color=RED, buff=0.12)
        self.play(Create(box))
        self.play(Write(res[0]))
        self.play(Write(res[1]))

    # ------------------------------------------------------------------
    def ols_gradient(self) -> None:
        self.beat("34")
        self.start("Mínimos cuadrados, con matrices", "El gradiente, línea por línea", BLUE)
        L = [
            r"\nabla_{\mathbf{w}}\lVert X\mathbf{w}-\mathbf{y}\rVert_2^2 = \nabla_{\mathbf{w}}\Big[(X\mathbf{w}-\mathbf{y})^\top(X\mathbf{w}-\mathbf{y})\Big]",
            r"= \nabla_{\mathbf{w}}\Big[\mathbf{w}^\top X^\top X\mathbf{w} - 2\,\mathbf{w}^\top X^\top\mathbf{y} + \mathbf{y}^\top\mathbf{y}\Big]",
            r"= 2X^\top X\mathbf{w} - 2X^\top\mathbf{y}",
        ]
        lines = VGroup(*[tex(t, size=32, max_width=8.2) for t in L]).arrange(
            DOWN, aligned_edge=LEFT, buff=0.34).move_to([-2.2, 1.0, 0])
        lines[1].shift(RIGHT * 0.25)
        lines[2].shift(RIGHT * 0.25)
        n1 = safe_text(r"se expande el producto: $\mathbf{w}^\top X^\top\mathbf{y}$ es un escalar,",
                       size=19, color=MUTED)
        n1b = safe_text("igual a su transpuesta: por eso el −2", size=19, color=MUTED)
        n2 = safe_text(r"$\nabla(\mathbf{w}^\top A\mathbf{w}) = 2A\mathbf{w}$  ($A$ simétrica)", size=19,
                       color=MUTED)
        n2b = safe_text(r"$\nabla(\mathbf{b}^\top\mathbf{w}) = \mathbf{b}$", size=19, color=MUTED)
        notes1 = VGroup(n1, n1b).arrange(DOWN, aligned_edge=LEFT, buff=0.08).scale_to_fit_width(4.3)
        notes2 = VGroup(n2, n2b).arrange(DOWN, aligned_edge=LEFT, buff=0.08).scale_to_fit_width(3.6)
        notes1.move_to([4.65, 0.55, 0])
        notes2.next_to(notes1, DOWN, buff=0.35).align_to(notes1, LEFT)
        self.play(Write(lines[0]))
        self.play(Write(lines[1]), FadeIn(notes1))
        self.play(Write(lines[2]), FadeIn(notes2))
        self.beat("35")
        zero = tex(r"2X^\top X\mathbf{w} - 2X^\top\mathbf{y} = \mathbf{0}\ \Longrightarrow\ "
                   r"X^\top X\,\mathbf{w} = X^\top\mathbf{y}", size=34, color=YELLOW,
                   max_width=11.5).move_to([0, -1.2, 0])
        sol = tex(r"\mathbf{w} = (X^\top X)^{-1}X^\top\mathbf{y}", size=40, color=PURPLE
                  ).move_to([-2.4, -2.25, 0])
        cond = safe_text(r"si $X^\top X$ es invertible (columnas independientes)", size=21,
                         color=MUTED).next_to(sol, RIGHT, buff=0.45)
        self.play(FadeOut(notes1), FadeOut(notes2))
        self.play(Write(zero))
        self.play(Write(sol), FadeIn(cond))
        self.beat("36")
        num = VGroup(
            tex(rf"X^\top X = {pmat(XTX)},\qquad X^\top\mathbf{{y}} = {pmat(XTY.reshape(-1, 1))}",
                size=30, color=INK),
            tex(rf"\mathbf{{w}} = ({OLS0:g},\ {OLS1:g})", size=32, color=PURPLE),
            tex(rf"\nabla\hat L(\mathbf{{0}}) = -\tfrac{{2}}{{n}}X^\top\mathbf{{y}} = "
                rf"({GRAD_OLS0[0]:g},\ {GRAD_OLS0[1]:.2f})", size=28, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([3.6, 1.45, 0])
        conv = safe_text(r"La pérdida es convexa: su Hessiano $2X^\top X$ es semidefinido positivo,",
                         size=20, color=GREEN, weight=BOLD)
        conv2 = safe_text("así que todo punto crítico es un mínimo global", size=20, color=GREEN,
                          weight=BOLD)
        cg = VGroup(conv, conv2).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([0, -3.18, 0])
        self.play(FadeOut(lines))
        num.move_to([-0.4, 0.95, 0])
        self.play(Write(num[0]))
        self.play(Write(num[1]), Write(num[2]))
        self.play(FadeIn(cg))

    # ------------------------------------------------------------------
    def ols_mle(self) -> None:
        self.beat("37")
        self.start("Mínimos cuadrados como probabilidad", "Cuadrados y ruido normal",
                   BLUE)
        ax, labs, zero = hours_axes(center=(-3.3, -0.35, 0), unit=0.72)
        marks = VGroup(*[marker(int(y), r=0.11).move_to(ax.c2p(h, y)) for (h, _), y in zip(HOURS, HYPM)])
        line = Line(ax.c2p(0, OLS0), ax.c2p(7, OLS0 + 7 * OLS1), color=PURPLE, stroke_width=5)
        resid = VGroup(*[Line(ax.c2p(h, y), ax.c2p(h, OLS0 + OLS1 * h), color=RED, stroke_width=2.5)
                         for (h, _), y in zip(HOURS, HYPM) if abs(y - (OLS0 + OLS1 * h)) > 1e-6])
        x0 = 4.0
        mu = OLS0 + OLS1 * x0
        sig = 0.75
        ys = np.linspace(mu - 2.6 * sig, mu + 2.6 * sig, 60)
        bell = VMobject(stroke_color=RED, stroke_width=3.5).set_points_smoothly(
            [ax.c2p(x0 + 1.25 * np.exp(-0.5 * ((y - mu) / sig) ** 2), y) for y in ys])
        bell_t = safe_text(r"$P(y\mid x) = \mathcal{N}(y;\ f(x),\ \sigma^2)$", size=19,
                           color=RED).next_to(ax, UP, buff=0.1).align_to(ax, RIGHT)
        self.play(Create(ax), FadeIn(labs), FadeIn(zero))
        self.play(FadeIn(marks), Create(line))
        self.play(Create(resid), Create(bell), FadeIn(bell_t))
        ml = VGroup(
            tex(r"\theta_{ML} = \arg\max_\theta \prod_i P_\theta(y_i\mid x_i)", size=28, color=INK),
            tex(r"= \arg\min_\theta -\sum_i \log P_\theta(y_i\mid x_i)", size=28, color=INK),
            safe_text(r"Suponer $P_\theta(y\mid x) = \mathcal{N}\big(y;\ f_\theta(x),\ \sigma^2\big)$", size=22,
                      color=RED),
            tex(r"\log P_\theta(y\mid x) = \log\Big[\tfrac{1}{\sqrt{2\pi\sigma^2}}\exp\Big(-\tfrac{(y-f_\theta(x))^2}{2\sigma^2}\Big)\Big]",
                size=24),
            tex(r"= -\tfrac{1}{2\sigma^2}\big(y - f_\theta(x)\big)^2 - \log\sigma - \tfrac12\log(2\pi)",
                size=24),
            tex(r"\theta_{ML} = \arg\min_\theta \sum_i \big(y_i - f_\theta(x_i)\big)^2", size=28,
                color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        ml.scale_to_fit_width(6.3).move_to([3.5, -0.05, 0])
        self.beat("38")
        self.play(Write(ml[0]), Write(ml[1]))
        self.play(FadeIn(ml[2]), Write(ml[3]))
        self.play(Write(ml[4]))
        self.play(Write(ml[5]))
        q = safe_text("¿Tiene sentido si $y$ sólo vale −1 ó +1?  No es una campana: hay que cambiar el modelo",
                      size=21, color=RED, weight=BOLD, max_width=12.4).move_to([0, -3.25, 0])
        self.play(FadeIn(q))
