"""Acto 7 · La receta general: pérdida de datos + regularización.

Las cuatro pérdidas vistas, comparadas contra el margen m = y·wᵀx; y la
regularización L2 (decaimiento de pesos) y L1 (esparsidad) con su efecto
geométrico y su regla de actualización.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.data import level_curve
from sections.data_extra import (A_L2, C_L1, C_L2, LAM_L1, LAM_L2, L2_PATH_FREE, L2_PATH_REG, W_L1, W_L2R,
                                 W_RIDGE, loss_01, loss_hinge, loss_logistic, loss_square)
from sections.part_logmath import clip_runs, mini_axes
from sections.theme import (BG, BLUE, GREEN, GRID, INK, MUTED, ORANGE, PINK, PURPLE, RED, TEAL, YELLOW,
                            card, safe_text, table, tex)


class RecipeSection:
    def recipe(self) -> None:
        self.general_recipe()
        self.l2_reg()
        self.l1_reg()

    # ------------------------------------------------------------------
    def general_recipe(self) -> None:
        self.beat("94")
        self.start("La receta general", "Pérdida de datos + regularización", YELLOW)
        form = tex(r"\hat L(\mathbf{w}) \ =\ \lambda\,R(\mathbf{w}) \ +\ \frac{1}{n}\sum_{i=1}^{n}\ell(\mathbf{w},\mathbf{x}_i,y_i)",
                   size=36, color=PURPLE, max_width=7.0).move_to([-2.8, 1.75, 0])
        names = VGroup(
            safe_text("pérdida empírica", size=16, color=MUTED).move_to(form.get_left() + RIGHT * 0.65 + DOWN * 0.75),
            safe_text("regularización", size=16, color=MUTED).move_to(form.get_center() + LEFT * 0.4 + DOWN * 0.75),
            safe_text("pérdida de datos", size=16, color=MUTED).move_to(form.get_right() + LEFT * 1.15 + DOWN * 0.75),
        )
        self.play(Write(form))
        self.play(FadeIn(names))
        rows = [["método", "pérdida $\\ell(m)$"],
                ["mínimos cuadrados", r"$(1 - m)^2$"],
                ["logística", r"$\log(1 + e^{-m})$"],
                ["perceptrón", r"$\max(0,\ -m)$"],
                ["SVM", r"$\max(0,\ 1 - m)$"],
                ["error de clasificación", r"$\mathbb{I}[m < 0]$"]]
        cols = [[TEAL, TEAL], [GREEN, GREEN], [RED, RED], [PINK, PINK], [BLUE, BLUE]]
        tbl = table(rows, col_widths=[2.9, 2.8], size=19, row_h=0.45, colors=cols)
        tbl.move_to([-2.8, -1.05, 0])
        note = tex(r"m = y\,\mathbf{w}^\top\mathbf{x},\qquad (y - \mathbf{w}^\top\mathbf{x})^2 = (1 - m)^2 \ \text{ porque } y^2 = 1",
                   size=22, color=MUTED, max_width=6.6).next_to(tbl, DOWN, buff=0.3)
        ax, deco = mini_axes((3.7, -0.35, 0), 5.5, 3.9, (-3, 4), (0, 4.2), xticks=(-2, 0, 2, 4), yticks=(0, 1, 2, 3, 4),
                             xlabel=r"$m$", ylabel="pérdida")
        self.play(Create(ax), FadeIn(deco))
        self.play(FadeIn(tbl[0]), FadeIn(tbl[-1]))
        t = np.linspace(-3, 4, 300)
        series = [(loss_square, TEAL), (loss_logistic, GREEN), (lambda m: np.maximum(0, -m), RED),
                  (loss_hinge, PINK)]
        for (f, col), row in zip(series, tbl[1:5]):
            ys = np.minimum(f(t), 4.15)
            keep = ys < 4.15
            curve = VMobject(stroke_color=col, stroke_width=4.5).set_points_smoothly(
                [ax.c2p(a, b) for a, b in zip(t[keep], ys[keep])])
            self.play(FadeIn(row, shift=RIGHT * 0.1), Create(curve), run_time=1.0)
        step = VGroup(Line(ax.c2p(-3, 1), ax.c2p(0, 1), color=BLUE, stroke_width=4.5),
                      Line(ax.c2p(0, 0), ax.c2p(4, 0), color=BLUE, stroke_width=4.5))
        self.play(FadeIn(tbl[5]), Create(step))
        self.play(FadeIn(note))
        self.beat("95")
        cap = safe_text("Misma receta, distinta pérdida de datos: elegir ${\\ell}$ y $R$ define el modelo", size=21, color=YELLOW,
                        weight=BOLD, max_width=12.4).move_to([0, -3.2, 0])
        self.play(FadeIn(cap))

    # ------------------------------------------------------------------
    def l2_reg(self) -> None:
        self.beat("96")
        self.start("Regularización L2", "Decaimiento de pesos", BLUE)
        L = VGroup(
            tex(r"\hat L(\mathbf{w}) = \frac{\lambda}{2}\lVert\mathbf{w}\rVert_2^2 + \sum_{i=1}^{n}\ell(\mathbf{w},\mathbf{x}_i,y_i)",
                size=28, max_width=6.7),
            tex(r"\nabla\hat L(\mathbf{w}) = \lambda\mathbf{w} + \sum_{i=1}^{n}\nabla\ell(\mathbf{w},\mathbf{x}_i,y_i)", size=28,
                max_width=6.7),
            tex(r"\mathbf{w} \leftarrow \mathbf{w} - \eta\Big(\frac{\lambda}{n}\mathbf{w} + \nabla\ell(\mathbf{w},\mathbf{x}_i,y_i)\Big)",
                size=28, max_width=6.7),
            tex(r"\mathbf{w} \leftarrow \Big(1 - \frac{\eta\lambda}{n}\Big)\mathbf{w} - \eta\,\nabla\ell(\mathbf{w},\mathbf{x}_i,y_i)",
                size=30, color=YELLOW, max_width=6.7),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([-3.1, 0.4, 0])
        L.align_to([-6.4, 0, 0], LEFT)
        eta, lam_n = 0.1, 0.5
        w0 = np.array([2.0, -1.0])
        num = tex(rf"\eta = {eta},\ \tfrac{{\lambda}}{{n}} = {lam_n}:\quad 1 - \tfrac{{\eta\lambda}}{{n}} = {1 - eta * lam_n:.2f},\quad"
                  rf"({w0[0]:g},\ {w0[1]:g}) \to ({(1 - eta * lam_n) * w0[0]:.2f},\ {(1 - eta * lam_n) * w0[1]:.2f})",
                  size=22, color=MUTED, max_width=6.6)
        # Plano de pesos
        ax = Axes(x_range=[-1.5, 4, 1], y_range=[-1.5, 3, 1], x_length=5.5, y_length=4.5, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}).move_to([3.7, -0.35, 0])
        labs = VGroup(tex(r"w^{(1)}", size=22, color=MUTED).next_to(ax.x_axis, RIGHT, buff=0.08),
                      tex(r"w^{(2)}", size=22, color=MUTED).next_to(ax.y_axis, UP, buff=0.08))
        f = lambda w: 0.5 * (np.asarray(w) - C_L2) @ A_L2 @ (np.asarray(w) - C_L2)
        rings = VGroup()
        for k, lv in enumerate([0.3, 1.0, 2.2, 4.0, 6.5]):
            pts = level_curve(f, C_L2, lv, n=360)
            rings.add(*clip_runs(ax, np.vstack([pts, pts[:1]]), (-1.5, 4), (-1.5, 3), stroke_color=BLUE,
                                 stroke_width=2.4, stroke_opacity=0.95 - 0.13 * k))
        self.play(Write(L[0]))
        self.play(Write(L[1]))
        self.play(Create(ax), FadeIn(labs), LaggedStart(*[Create(r) for r in rings], lag_ratio=0.1))
        self.play(Write(L[2]))
        self.play(Write(L[3]))
        num.next_to(L, DOWN, buff=0.35).align_to(L, LEFT)
        self.play(FadeIn(num))
        self.beat("97")
        free = VMobject(stroke_color=MUTED, stroke_width=3).set_points_as_corners([ax.c2p(*p) for p in L2_PATH_FREE])
        reg = VMobject(stroke_color=YELLOW, stroke_width=3.5).set_points_as_corners([ax.c2p(*p) for p in L2_PATH_REG])
        s1 = Star(n=5, outer_radius=0.11, color=MUTED, fill_opacity=1).move_to(ax.c2p(*C_L2))
        s2 = Star(n=5, outer_radius=0.12, color=YELLOW, fill_opacity=1).move_to(ax.c2p(*W_RIDGE))
        o = Dot(ax.c2p(0, 0), radius=0.06, color=INK)
        t1 = safe_text("sin regularizar", size=17, color=MUTED).next_to(s1, UL, buff=0.08).shift(UP * 0.05)
        t2 = safe_text(f"con L2 ($\\lambda =$ {LAM_L2:g})", size=17, color=YELLOW, weight=BOLD).next_to(s2, DR, buff=0.1).shift(RIGHT * 0.45 + DOWN * 0.2)
        for lab_ in (t1, t2):
            lab_.set_stroke(BG, 5, background=True)
        self.play(Create(free), GrowFromCenter(s1), FadeIn(t1))
        self.play(Create(reg), GrowFromCenter(s2), FadeIn(t2), FadeIn(o))
        cap = safe_text("la penalización jala los pesos hacia el origen", size=21, color=YELLOW, weight=BOLD,
                        max_width=6.6).next_to(num, DOWN, buff=0.3).align_to(L, LEFT)
        self.play(FadeIn(cap))

    # ------------------------------------------------------------------
    def l1_reg(self) -> None:
        self.beat("98")
        self.start("Regularización L1", "Esparsidad: pesos en cero", ORANGE)
        L = VGroup(
            tex(r"\hat L(\mathbf{w}) = \lambda\lVert\mathbf{w}\rVert_1 + \sum_{i=1}^{n}\ell_i = \lambda\sum_d |w^{(d)}| + \sum_{i=1}^{n}\ell_i",
                size=26, max_width=6.7),
            tex(r"\nabla\hat L(\mathbf{w}) = \lambda\,\mathrm{sgn}(\mathbf{w}) + \sum_{i=1}^{n}\nabla\ell_i \quad(\mathrm{sgn}\ \text{por coordenada})",
                size=24, max_width=6.7),
            tex(r"\mathbf{w} \leftarrow \mathbf{w} - \frac{\eta\lambda}{n}\,\mathrm{sgn}(\mathbf{w}) - \eta\,\nabla\ell_i",
                size=30, color=YELLOW, max_width=6.7),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([-3.1, 1.15, 0])
        L.align_to([-6.4, 0, 0], LEFT)
        inter = safe_text("L2 encoge los pesos; L1 resta una cantidad fija: esparsidad", size=19,
                          color=ORANGE, weight=BOLD, max_width=6.6)
        ex = tex(rf"\text{{pérdida isótropa }}\tfrac12\lVert\mathbf{{w}} - \mathbf{{c}}\rVert^2,\ \ \mathbf{{c}} = ({C_L1[0]:g},\ {C_L1[1]:g}),\ \lambda = {LAM_L1:g}",
                 size=22, color=MUTED, max_width=6.6)
        res = VGroup(
            tex(rf"\text{{L1: }}\ w_j = \mathrm{{sgn}}(c_j)\max(|c_j| - \lambda,\ 0) = ({W_L1[0]:g},\ {W_L1[1]:g})", size=23,
                color=ORANGE, max_width=6.6),
            tex(rf"\text{{L2: }}\ w_j = c_j/(1 + \lambda) = ({W_L2R[0]:.2f},\ {W_L2R[1]:.2f})", size=23, color=BLUE,
                max_width=6.6),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        ex.next_to(L, DOWN, buff=0.4).align_to(L, LEFT)
        res.next_to(ex, DOWN, buff=0.22).align_to(L, LEFT)
        inter.next_to(res, DOWN, buff=0.3).align_to(L, LEFT)
        self.play(Write(L[0]))
        self.play(Write(L[1]))
        self.play(Write(L[2]))
        # Geometría: círculos de la pérdida, diamante L1, círculo L2
        S = 1.2
        ax = Axes(x_range=[-0.5, 3.2, 1], y_range=[-1.6, 1.6, 1], x_length=3.7 * S, y_length=3.2 * S, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}).move_to([3.75, -0.55, 0])
        labs = VGroup(tex(r"w^{(1)}", size=22, color=MUTED).next_to(ax.x_axis, RIGHT, buff=0.08),
                      tex(r"w^{(2)}", size=22, color=MUTED).next_to(ax.y_axis, UP, buff=0.08))
        unit = ax.c2p(1, 0)[0] - ax.c2p(0, 0)[0]
        rad1 = float(np.linalg.norm(C_L1 - W_L1))
        rad2 = float(np.linalg.norm(C_L1 - W_L2R))
        loss_rings = VGroup(*[Circle(radius=r * unit, color=PURPLE, stroke_width=2.6, stroke_opacity=op
                                     ).move_to(ax.c2p(*C_L1)) for r, op in
                              [(0.35, 0.5), (rad1, 0.95), (rad2, 0.95), (1.1, 0.5)]])
        t1 = float(np.abs(W_L1).sum())
        diamond = Polygon(ax.c2p(t1, 0), ax.c2p(0, t1), ax.c2p(-t1, 0), ax.c2p(0, -t1), color=ORANGE, stroke_width=4)
        circle = Circle(radius=float(np.linalg.norm(W_L2R)) * unit, color=BLUE, stroke_width=4).move_to(ax.c2p(0, 0))
        c = Star(n=5, outer_radius=0.12, color=PURPLE, fill_opacity=1).move_to(ax.c2p(*C_L1))
        s1 = Dot(ax.c2p(*W_L1), radius=0.1, color=ORANGE)
        s2 = Dot(ax.c2p(*W_L2R), radius=0.1, color=BLUE)
        self.play(Create(ax), FadeIn(labs))
        self.play(LaggedStart(*[Create(r) for r in loss_rings], lag_ratio=0.2), GrowFromCenter(c))
        self.play(Create(diamond), Create(circle))
        self.play(GrowFromCenter(s1), GrowFromCenter(s2))
        tl1 = tex(rf"({W_L1[0]:g},\ 0)", size=22, color=ORANGE).next_to(s1, DOWN, buff=0.3).shift(RIGHT * 0.35)
        tl2 = tex(rf"({W_L2R[0]:.2f},\ {W_L2R[1]:.2f})", size=20, color=BLUE).next_to(s2, UP, buff=0.45).shift(LEFT * 0.15)
        for lab_ in (tl1, tl2):
            lab_.set_stroke(BG, 5, background=True)
        self.play(FadeIn(tl1), FadeIn(tl2))
        self.beat("99")
        self.play(FadeIn(ex))
        self.play(FadeIn(res[0]))
        self.play(FadeIn(res[1]))
        self.play(FadeIn(inter))
