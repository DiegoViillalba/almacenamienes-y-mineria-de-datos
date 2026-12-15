"""Acto 3 · Poda de costo-complejidad (estados 20–23).

El precio por hoja α encoge el árbol y su partición a la vez → la ruta anidada
y el eslabón más débil sobre una recta de α → validación cruzada de cinco
pliegues con las curvas de entrenamiento, validación y prueba → el algoritmo
completo.
"""
from __future__ import annotations

from math import log10

import numpy as np
from manim import *

from sections import data as D
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, RED,
                            TEAL, YELLOW, card, safe_text, tex)
from sections.widgets import Field, TreeView, salary_color


def partition(fld: Field, tree, opacity=0.55) -> VGroup:
    g = VGroup()
    for x0, x1, y0, y1, v in D.boxes(tree, D.BOX):
        g.add(fld.rect(x0, x1, y0, y1, salary_color(v), opacity, stroke=1.2).set_stroke(INK, 1.2,
                                                                                        0.6))
    return g


class PruningSection:
    # ------------------------------------------------------------------ 20
    def prune(self) -> None:
        self.beat("20")
        self.start("Poda de costo-complejidad", "Crecer grande y recortar", GREEN)
        cost = tex(r"\min_{T \subset T_0}\ \ \sum_{m=1}^{|T|}\ \sum_{x_i \in R_m}(y_i - \hat{y}_{R_m})^2"
                   r" \;+\; \alpha\,|T|", size=32).move_to([0, 1.75, 0])
        lab = safe_text("$|T|$: número de hojas  ·  $\\alpha$: precio de cada hoja", size=19,
                        color=MUTED).next_to(cost, DOWN, buff=0.12)
        self.play(Write(cost), FadeIn(lab))
        fld = Field(D.YEARS_RANGE, D.HITS_RANGE, width=3.6, height=2.9, center=(-4.2, -1.1, 0),
                    xticks=(), yticks=())
        nl = NumberLine(x_range=[-3, 1.5, 1], length=5.0, color=GRID, include_ticks=True,
                        tick_size=0.06).move_to([3.6, -2.75, 0])
        nl_lab = VGroup(*[safe_text(t, size=15, color=MUTED).next_to(nl.n2p(v), DOWN, buff=0.1)
                          for v, t in ((-3, "0.001"), (-2, "0.01"), (-1, "0.1"), (0, "1"),
                                       (1, "10"))])
        alpha_t = safe_text("$\\alpha$ (escala log)", size=17, color=MUTED).next_to(nl, LEFT,
                                                                                  buff=0.2)
        stages = []
        for k in (39, 15, 9, 5, 3, 2, 1):
            for a, t in D.PLAYER_PATH:
                if len(D.leaves(t)) <= k:
                    stages.append((a, t))
                    break

        def view(t):
            return TreeView(t, width=4.2, height=2.6, top=(1.0, 0.55, 0), labels=False,
                            dot_r=0.055)

        a0, t0 = stages[0]
        tv = view(t0)
        part = partition(fld, t0)
        ptr = Triangle(color=YELLOW, fill_opacity=1).scale(0.09).rotate(PI).next_to(
            nl.n2p(-3), UP, buff=0.02)
        cnt = safe_text(f"{len(D.leaves(t0))} hojas", size=28, color=ORANGE, weight=BOLD
                        ).move_to([5.3, -0.3, 0])
        aval = safe_text("$\\alpha$ = 0", size=24, color=YELLOW, weight=BOLD).move_to([5.3, -0.9, 0])
        self.play(FadeIn(fld), FadeIn(part), FadeIn(tv), Create(nl), FadeIn(nl_lab),
                  FadeIn(alpha_t), FadeIn(ptr), FadeIn(cnt), FadeIn(aval))
        for a, t in stages[1:]:
            x = min(max(log10(max(a, 1e-3)), -3), 1.5)
            new_tv, new_part = view(t), partition(fld, t)
            k = len(D.leaves(t))
            new_cnt = safe_text(f"{k} hoja{'s' if k > 1 else ''}", size=28, color=ORANGE,
                                weight=BOLD).move_to(cnt)
            new_a = safe_text(f"$\\alpha$ = {a:.3g}", size=24, color=YELLOW, weight=BOLD
                              ).move_to(aval)
            self.play(ptr.animate.next_to(nl.n2p(x), UP, buff=0.02),
                      ReplacementTransform(tv, new_tv), ReplacementTransform(part, new_part),
                      Transform(cnt, new_cnt), Transform(aval, new_a), run_time=1.0)
            tv, part = new_tv, new_part
        self.prune_objs = (fld, part, tv)

    # ------------------------------------------------------------------ 21
    def nested(self) -> None:
        self.beat("21")
        self.start("Eslabón más débil", "Una ruta anidada de subárboles", GREEN)
        picks = []
        for k in (9, 5, 3, 2, 1):
            for a, t in D.PLAYER_PATH:
                if len(D.leaves(t)) <= k:
                    picks.append((a, t))
                    break
        trees = VGroup()
        for i, (a, t) in enumerate(picks):
            x = -5.2 + i * 2.6
            tv = TreeView(t, width=1.8, height=1.5, top=(x, 1.55, 0), labels=False, dot_r=0.06)
            k = len(D.leaves(t))
            lab = safe_text(f"$T_{i}$ · {k} hoja{'s' if k > 1 else ''}", size=17, color=MUTED).move_to(
                [x, -0.25, 0])
            trees.add(VGroup(tv, lab))
        sups = VGroup(*[tex(r"\supset", size=34, color=MUTED).move_to([-3.9 + i * 2.6, 0.9, 0])
                        for i in range(4)])
        self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.2) for t in trees], lag_ratio=0.3),
                  run_time=2.2)
        self.play(FadeIn(sups))
        link = tex(r"g(t) = \frac{R(t) - R(T_t)}{|T_t| - 1}", size=34).move_to([-3.6, -1.35, 0])
        link_l = safe_text("RSS que ahorra la rama, por hoja extra:", size=18, color=MUTED
                           ).next_to(link, UP, buff=0.12)
        first = safe_text("se poda primero la $g(t)$ más pequeña", size=19, color=YELLOW,
                          weight=BOLD).next_to(link, DOWN, buff=0.15)
        self.play(FadeIn(link_l), Write(link), FadeIn(first))
        nl = NumberLine(x_range=[-1, 1.4, 1], length=5.4, color=GRID, include_ticks=False
                        ).move_to([3.4, -1.7, 0])
        vals = [a for a, t in D.PLAYER_PATH if len(D.leaves(t)) in (5, 4, 3, 2, 1)]
        bps = {len(D.leaves(t)): a for a, t in D.PLAYER_PATH}
        marks = VGroup()
        for k in (3, 2, 1):
            a = bps[k]
            x = log10(a)
            marks.add(VGroup(Line(nl.n2p(x) + UP * 0.1, nl.n2p(x) + DOWN * 0.1, color=INK,
                                  stroke_width=3),
                             safe_text(f"{a:.3g}", size=15, color=MUTED).next_to(nl.n2p(x), DOWN,
                                                                                buff=0.14)))
        seg3 = Line(nl.n2p(log10(bps[3])), nl.n2p(log10(bps[2])), color=ORANGE, stroke_width=8)
        seg2 = Line(nl.n2p(log10(bps[2])), nl.n2p(log10(bps[1])), color=TEAL, stroke_width=8)
        l3 = safe_text("3 hojas", size=17, color=ORANGE, weight=BOLD).next_to(seg3, UP, buff=0.1)
        l2 = safe_text("2 hojas", size=17, color=TEAL, weight=BOLD).next_to(seg2, UP, buff=0.1)
        at = safe_text("$\\alpha$", size=22, color=MUTED).next_to(nl, RIGHT, buff=0.15)
        self.play(Create(nl), FadeIn(marks), FadeIn(at))
        self.play(Create(seg3), FadeIn(l3))
        self.play(Create(seg2), FadeIn(l2))

    # ------------------------------------------------------------------ 22
    def cross_val(self) -> None:
        self.beat("22")
        self.start("Elegir el precio por hoja", "Validación cruzada con 5 pliegues", GREEN)
        cols = [BLUE, ORANGE, GREEN, PINK, TEAL]
        fold_of = np.zeros(len(D.PY), int)
        for k, f in enumerate(D.CV["folds"]):
            fold_of[f] = k
        strip = VGroup(*[Square(0.16, stroke_width=0, fill_color=cols[fold_of[i]], fill_opacity=0.9)
                         for i in range(len(D.PY))]).arrange(RIGHT, buff=0.04).move_to([-3.0, 1.6, 0])
        strip.scale_to_fit_width(6.2)
        lab = safe_text("40 jugadores en 5 pliegues", size=18, color=MUTED).next_to(strip, UP,
                                                                                    buff=0.1)
        self.play(LaggedStart(*[FadeIn(s) for s in strip], lag_ratio=0.01), FadeIn(lab))
        steps = VGroup(safe_text("1. separar un pliegue", size=19),
                       safe_text("2. crecer y podar con los otros 4", size=19),
                       safe_text("3. medir el error en el separado", size=19),
                       safe_text("4. repetir y promediar", size=19)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([-4.2, 0.0, 0])
        steps.align_to(strip, LEFT)
        self.play(FadeIn(steps))
        for k in range(5):
            on = [strip[i] for i in range(len(D.PY)) if fold_of[i] == k]
            off = [strip[i] for i in range(len(D.PY)) if fold_of[i] != k]
            self.play(*[m.animate.set_opacity(1.0).scale(1.25) for m in on],
                      *[m.animate.set_opacity(0.25) for m in off], run_time=0.35)
            self.play(*[m.animate.set_opacity(0.9).scale(1 / 1.25) for m in on],
                      *[m.animate.set_opacity(0.9) for m in off], run_time=0.25)
        sz = np.array(D.CV["sizes"])
        keep = [i for i in range(len(sz)) if sz[i] <= 15]
        keep = sorted(keep, key=lambda i: sz[i])
        ax = Axes(x_range=[0, 16, 2], y_range=[0, 0.5, 0.1], x_length=6.0, y_length=4.0, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([3.4, -0.55, 0])
        labs = VGroup(
            safe_text("número de hojas", size=17, color=MUTED).next_to(ax, DOWN, buff=0.32),
            safe_text("error cuadrático medio", size=17, color=MUTED).next_to(ax, UP, buff=0.05
                                                                              ).align_to(ax, LEFT),
            *[safe_text(f"{v}", size=14, color=MUTED).next_to(ax.c2p(v, 0), DOWN, buff=0.06)
              for v in (1, 3, 5, 8, 12, 15)],
            *[safe_text(f"{v:.1f}", size=14, color=MUTED).next_to(ax.c2p(0, v), LEFT, buff=0.06)
              for v in (0.1, 0.2, 0.3, 0.4)])
        self.play(Create(ax), FadeIn(labs))

        def curve(key, col):
            pts = [ax.c2p(sz[i], D.CV[key][i]) for i in keep]
            line = VMobject(stroke_color=col, stroke_width=4).set_points_as_corners(pts)
            dots = VGroup(*[Dot(p, radius=0.05, color=col) for p in pts])
            return VGroup(line, dots)

        tr, cvc, te = curve("train", INK), curve("cv", GREEN), curve("test", ORANGE)
        leg = VGroup(*[VGroup(Line(ORIGIN, RIGHT * 0.35, color=c, stroke_width=4),
                              safe_text(t, size=16, color=c)).arrange(RIGHT, buff=0.1)
                       for t, c in (("entrenamiento", INK), ("validación cruzada", GREEN),
                                    ("prueba (2000 nuevos)", ORANGE))]
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to(ax.c2p(11, 0.42))
        self.play(Create(tr[0]), FadeIn(tr[1]), FadeIn(leg[0]))
        self.play(Create(cvc[0]), FadeIn(cvc[1]), FadeIn(leg[1]))
        self.play(Create(te[0]), FadeIn(te[1]), FadeIn(leg[2]))
        b = D.CV_BEST
        star = Star(n=5, outer_radius=0.14, color=YELLOW, fill_opacity=1).move_to(
            ax.c2p(sz[b], D.CV["cv"][b]))
        best = safe_text(f"CV mínima: {sz[b]} hojas ({D.CV['cv'][b]:.3f})", size=19, color=YELLOW,
                         weight=BOLD).move_to([-3.6, -2.0, 0])
        ti = int(np.argmin([D.CV["test"][i] for i in keep]))
        tbest = safe_text(f"prueba mínima: {sz[keep[ti]]} hojas ({D.CV['test'][keep[ti]]:.3f})",
                          size=19, color=ORANGE, weight=BOLD).next_to(best, DOWN, buff=0.12)
        tbest.align_to(best, LEFT)
        self.play(FadeIn(star, scale=1.5), FadeIn(best))
        self.play(FadeIn(tbest))

    # ------------------------------------------------------------------ 23
    def algorithm(self) -> None:
        self.beat("23")
        self.start("Algoritmo", "Construir un árbol de regresión", GREEN)
        items = [
            ("1", "Crecer un árbol grande con partición binaria recursiva;",
             "parar sólo cuando las hojas tengan muy pocos ejemplos.", YELLOW),
            ("2", "Podar con costo-complejidad: la secuencia de mejores", "subárboles en función de $\\alpha$.",
             GREEN),
            ("3", "Elegir $\\alpha$ con validación cruzada de $K$ pliegues:",
             "repetir 1 y 2 sin el pliegue $k$ y medir su error.", BLUE),
            ("4", "Devolver el subárbol del paso 2 que corresponde", "al $\\alpha$ elegido.", ORANGE),
        ]
        rows = VGroup()
        for n, a, b, c in items:
            num = VGroup(Circle(radius=0.28, color=c, fill_opacity=0.2, stroke_width=3),
                         safe_text(n, size=24, color=c, weight=BOLD))
            txt = VGroup(safe_text(a, size=22, color=INK), safe_text(b, size=22, color=MUTED)
                         ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
            rows.add(VGroup(num, txt).arrange(RIGHT, buff=0.3))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([-0.6, -0.35, 0])
        for r in rows:
            self.play(FadeIn(r, shift=RIGHT * 0.15), run_time=0.6)
        src = safe_text("James, Witten, Hastie y Tibshirani (ISL), algoritmo 8.1", size=16,
                        color=MUTED).move_to([3.6, -3.05, 0])
        self.play(FadeIn(src))

    def act_pruning(self) -> None:
        self.prune()
        self.nested()
        self.cross_val()
        self.algorithm()
