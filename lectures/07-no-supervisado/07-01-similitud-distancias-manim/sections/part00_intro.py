"""Acto 0 · ¿Qué es aprender sin etiquetas?

Los mismos puntos con etiquetas (clasificar: aprender f: x → y) y sin ellas
(descubrir estructura). Dos tareas: agrupar filas y comprimir columnas de la
matriz de datos. Por qué es difícil: no hay respuesta correcta que comparar
(2, 3 o 4 grupos son igual de plausibles) y todo empieza por medir parecido.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.data_cluster import INTRO_GROUP, INTRO_LABEL, INTRO_X, kmeans_best
from sections.plot import Panel, hull
from sections.theme import (BLUE, CLUSTER_COLOR, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK,
                            PURPLE, RED, TEAL, YELLOW, card, marker, pill, safe_text, tex)


class IntroSection:
    def intro_unsupervised(self) -> None:
        # ── 1 · con etiquetas ────────────────────────────────────────────
        self.beat("intro-01")
        head = self.start("Aprendizaje supervisado", "Con etiquetas: aprender a predecir $y$", BLUE)
        pl = Panel((1, 9.2), (1, 9), width=5.6, center=(-3.0, -0.45, 0))
        xl = tex("x_1", size=28, color=MUTED).next_to(pl.box, DOWN, buff=0.12)
        yl = tex("x_2", size=28, color=MUTED).next_to(pl.box, LEFT, buff=0.12)
        dots = pl.dots(INTRO_X, None, r=0.1)
        self.play(FadeIn(pl.box), FadeIn(xl), FadeIn(yl),
                  LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.03))
        self.play(*pl.recolor(dots, INTRO_LABEL, r=0.1), run_time=0.9)
        # frontera x1 + 0.35 x2 = 7.4
        f = lambda y: 7.4 - 0.35 * y
        border = Line(pl.p(f(1.0), 1.0), pl.p(f(9.0), 9.0), color=INK, stroke_width=4)
        self.play(Create(border))
        legend = VGroup(
            VGroup(marker(0), safe_text("no compró", size=20, color=MUTED)).arrange(RIGHT, buff=0.15),
            VGroup(marker(1), safe_text("compró", size=20, color=MUTED)).arrange(RIGHT, buff=0.15),
        ).arrange(RIGHT, buff=0.5)
        sup = VGroup(
            safe_text("Datos: $(\\mathbf{x}_i, y_i)$", size=28, color=INK),
            safe_text("Meta: aprender $f(\\mathbf{x}) \\approx y$", size=28, color=INK),
            safe_text("Se evalúa contra la respuesta correcta", size=24, color=GREEN),
            safe_text("clasificación · regresión", size=22, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.4, 0.2, 0])
        legend.next_to(sup, DOWN, buff=0.45).align_to(sup, LEFT)
        self.play(FadeIn(legend), LaggedStart(*[FadeIn(s, shift=LEFT * 0.15) for s in sup],
                                              lag_ratio=0.25))

        # ── 2 · sin etiquetas ────────────────────────────────────────────
        self.beat("intro-02")
        head = self.swap_heading(head, "Aprendizaje no supervisado",
                                 "Sin etiquetas: descubrir estructura en $X$", ORANGE)
        self.play(FadeOut(border), FadeOut(legend), FadeOut(sup),
                  *pl.recolor(dots, [None] * len(dots), r=0.1), run_time=0.9)
        q = safe_text("¿Qué estructura ves?", size=30, color=YELLOW, weight=BOLD).move_to([3.4, 1.4, 0])
        self.play(FadeIn(q))
        self.wait(0.4)
        hulls = VGroup(*[hull(pl, INTRO_X[INTRO_GROUP == k], CLUSTER_COLOR[k]) for k in range(3)])
        self.play(*pl.recolor(dots, INTRO_GROUP, r=0.1), LaggedStart(*[FadeIn(h) for h in hulls],
                                                                   lag_ratio=0.3), run_time=1.4)
        uns = VGroup(
            safe_text("Datos: sólo $\\mathbf{x}_i$", size=28, color=INK),
            safe_text("Meta: patrones, grupos, ejes", size=28, color=INK),
            safe_text("No hay respuesta que comparar", size=24, color=RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).next_to(q, DOWN, buff=0.45).align_to(q, LEFT)
        self.play(LaggedStart(*[FadeIn(s, shift=LEFT * 0.15) for s in uns], lag_ratio=0.25))
        note = safe_text("los grupos no son las etiquetas de antes", size=20, color=MUTED
                         ).next_to(pl.box, DOWN, buff=0.55)
        self.play(FadeIn(note))

        # ── 3 · dos tareas sobre la matriz ───────────────────────────────
        self.beat("intro-03")
        head = self.swap_heading(head, "Dos tareas", "Agrupar filas · comprimir columnas", PURPLE)
        self.clear_except(head)
        n, p = 8, 6
        cw, ch = 0.5, 0.36
        grp = [0, 2, 1, 0, 2, 1, 0, 1]
        rng = np.random.default_rng(1)
        vals = rng.uniform(0.15, 0.85, (n, p))

        def matrix(center):
            cells = VGroup()
            for i in range(n):
                row = VGroup()
                for j in range(p):
                    row.add(Rectangle(width=cw, height=ch, stroke_color=GRID, stroke_width=1,
                                      fill_color=INK, fill_opacity=0.12 + 0.5 * vals[i, j]
                                      ).move_to(center + np.array([(j - (p - 1) / 2) * cw,
                                                                   ((n - 1) / 2 - i) * ch, 0])))
                cells.add(row)
            return cells

        M = matrix(np.array([0, -0.35, 0]))
        lab_n = tex("n", size=30, color=MUTED).next_to(M, LEFT, buff=0.2)
        lab_p = tex("p", size=30, color=MUTED).next_to(M, UP, buff=0.15)
        lab_x = tex("X", size=40).next_to(M, DOWN, buff=0.25)
        self.play(FadeIn(M), FadeIn(lab_n), FadeIn(lab_p), FadeIn(lab_x))
        # agrupar filas (izquierda)
        L = M.copy()
        R = M.copy()
        self.play(L.animate.move_to([-3.8, -0.35, 0]), R.animate.move_to([3.6, -0.35, 0]),
                  FadeOut(M), FadeOut(lab_n), FadeOut(lab_p), FadeOut(lab_x))
        tl = safe_text("Agrupamiento", size=28, color=ORANGE, weight=BOLD).next_to(L, UP, buff=0.35)
        sl = safe_text("filas parecidas → mismo grupo", size=20, color=MUTED).next_to(L, DOWN, buff=0.3)
        self.play(FadeIn(tl))
        order = sorted(range(n), key=lambda i: grp[i])
        anims = []
        top = L[0].get_center()[1]
        for pos, i in enumerate(order):
            target_y = top - pos * ch
            anims.append(L[i].animate.set_fill(CLUSTER_COLOR[grp[i]], 0.55)
                         .move_to([L[i].get_center()[0], target_y, 0]))
        self.play(*anims, run_time=1.4)
        self.play(FadeIn(sl))
        tr = safe_text("Reducción de dimensión", size=28, color=TEAL, weight=BOLD).next_to(R, UP, buff=0.35)
        self.play(FadeIn(tr))
        Z = VGroup()
        for j in range(2):
            col = VGroup(*[Rectangle(width=cw, height=ch, stroke_color=GRID, stroke_width=1,
                                     fill_color=TEAL, fill_opacity=0.2 + 0.6 * vals[i, j])
                           for i in range(n)]).arrange(DOWN, buff=0)
            Z.add(col)
        Z.arrange(RIGHT, buff=0).move_to(R)
        self.play(ReplacementTransform(R, Z), run_time=1.4)
        sr = safe_text("$p$ columnas → 2 que resumen", size=20, color=MUTED).next_to(L, DOWN, buff=0.3).set_x(Z.get_x())
        self.play(FadeIn(sr))
        vid = VGroup(safe_text("video 2", size=18, color=ORANGE).next_to(sl, DOWN, buff=0.15),
                     safe_text("video 3", size=18, color=TEAL).next_to(sr, DOWN, buff=0.15))
        self.play(FadeIn(vid))

        # ── 4 · por qué es difícil ───────────────────────────────────────
        self.beat("intro-04")
        head = self.swap_heading(head, "El reto", "¿Cuántos grupos hay? Nadie nos lo dice", RED)
        self.clear_except(head)
        pl = Panel((1, 9.2), (1, 9), width=4.3, center=(-3.9, -0.7, 0))
        dots = pl.dots(INTRO_X, None, r=0.085)
        self.play(FadeIn(pl.box), FadeIn(dots))
        klab = safe_text("$K$ = 2", size=28, color=YELLOW, weight=BOLD).next_to(pl.box, UP, buff=0.15)
        self.play(FadeIn(klab))
        for K in (2, 3, 4):
            lab = kmeans_best(INTRO_X, K, seed=K)[0]
            new_k = safe_text(f"$K$ = {K}", size=28, color=YELLOW, weight=BOLD).move_to(klab)
            self.play(*pl.recolor(dots, lab, r=0.085), Transform(klab, new_k), run_time=0.9)
            self.wait(0.35)
        reasons = VGroup(
            pill("Objetivo difuso: análisis exploratorio", ORANGE, size=22, width=6.6),
            pill("Sin respuesta correcta para evaluar", RED, size=22, width=6.6),
            pill("Muchas variables: no se puede dibujar", PINK, size=22, width=6.6),
        ).arrange(DOWN, buff=0.28).move_to([3.0, 0.5, 0])
        self.play(LaggedStart(*[FadeIn(r, shift=LEFT * 0.15) for r in reasons], lag_ratio=0.3))
        base = safe_text("Y todo empieza por decidir qué es «parecido»", size=26, color=YELLOW,
                         weight=BOLD, max_width=6.6).move_to([3.0, -1.8, 0])
        self.play(Write(base))
