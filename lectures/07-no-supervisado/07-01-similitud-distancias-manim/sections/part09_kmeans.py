"""Acto 9 · k-medias (video 2).

Qué es un buen agrupamiento (variación dentro de los grupos), la identidad
pares ↔ centroide con cuatro puntos, por qué no se puede revisar todo,
el algoritmo de Lloyd con regiones de Voronoi, por qué J nunca sube, mínimos
locales, k-means++, el codo, k-medias en 3D, lo que supone (escala y forma)
y el agrupamiento suave con mezclas gaussianas.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.data_cluster import (ELBOW, ELBOW_J, ELBOW_K, GMM_AMBIG, GMM_M, GMM_R, GMM_S,
                                   GMM_X, KM3, KM3_X, KM_FINAL_CENTS, KM_FINAL_J,
                                   KM_FINAL_LABELS, KM_HIST, KM_INIT, KM_SIX, KM_STRIPES,
                                   KM_STRIPES_CENTS, KM_STRIPES_J, KM_TRUE, KM_X, KMPP_D2,
                                   KMPP_FIRST, KMPP_P_BY_GROUP, MEAN_1D, MEAN_1D_M,
                                   MEAN_1D_SSE, MOONS, MOONS_KM, PARTITIONS, SCALE_K,
                                   SCALE_KM0, SCALE_KM1, SCALE_TRUE, SCALE_X, SMALL, SMALL_MEAN,
                                   SMALL_PAIR_SUM, SMALL_PAIRS, SMALL_SPOKES, SMALL_W, relabel)
from sections.plot import Panel, voronoi
from sections.theme import (BLUE, CLUSTER_COLOR, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK,
                            PURPLE, RED, TEAL, YELLOW, card, centroid_mark, fmt, marker, pill,
                            safe_text, tex)

KX, KY = (0.4, 10.2), (0.6, 9.4)


def spokes(panel: Panel, X, labels, cents, *, width: float = 1.6) -> VGroup:
    return VGroup(*[Line(panel.p(*x), panel.p(*cents[int(l)]), stroke_width=width,
                         color=CLUSTER_COLOR[int(l)], stroke_opacity=0.65)
                    for x, l in zip(X, labels)]).set_z_index(5)


def j_label(j: float, color: str = ORANGE, size: float = 30) -> VMobject:
    return safe_text(f"$J$ = {j:.1f}", size=size, color=color, weight=BOLD)


class KMeansSection:
    def kmeans(self) -> None:
        # ── 1 · ¿qué es un buen agrupamiento? ───────────────────────────
        self.beat("km-01")
        head = self.start("k-medias", "¿Qué hace bueno a un agrupamiento?", ORANGE)
        pl = Panel(KX, KY, width=5.6, center=(-3.2, -0.5, 0))
        dots = pl.dots(KM_X, None)
        self.play(FadeIn(pl.box), LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.02))
        self.play(*pl.recolor(dots, KM_STRIPES), run_time=0.8)
        cs = pl.centroids(KM_STRIPES_CENTS)
        sp = spokes(pl, KM_X, KM_STRIPES, KM_STRIPES_CENTS)
        self.play(Create(sp), FadeIn(cs))
        left = VGroup(safe_text("A · tres franjas verticales", size=24, color=INK, weight=BOLD),
                      j_label(KM_STRIPES_J, RED)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        left.move_to([2.6, 1.3, 0]).align_to([0.6, 0, 0], LEFT)
        self.play(FadeIn(left))
        lab, cen = relabel(KM_FINAL_LABELS, KM_FINAL_CENTS)
        sp2 = spokes(pl, KM_X, lab, cen)
        cs2 = pl.centroids(cen)
        self.play(*pl.recolor(dots, lab), Transform(sp, sp2), Transform(cs, cs2), run_time=1.4)
        right = VGroup(safe_text("B · tres nubes compactas", size=24, color=INK, weight=BOLD),
                       j_label(KM_FINAL_J, GREEN)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        right.next_to(left, DOWN, buff=0.5).align_to(left, LEFT)
        self.play(FadeIn(right))
        idea = VGroup(safe_text("$J$ = suma de los rayos al cuadrado", size=22, color=MUTED),
                      safe_text("= variación dentro de los grupos", size=22, color=MUTED)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        idea.next_to(right, DOWN, buff=0.5).align_to(left, LEFT)
        self.play(FadeIn(idea))

        # ── 2 · variación por pares con cuatro puntos ───────────────────
        self.beat("km-02")
        head = self.swap_heading(head, "Formalización", "Medir la variación de un grupo", ORANGE)
        self.clear_except(head)
        sm = Panel((0, 5), (0, 4), width=4.3, center=(-4.3, -0.9, 0))
        grid = VGroup(*[Line(sm.p(x, 0), sm.p(x, 4), color=GRID, stroke_width=0.8,
                             stroke_opacity=0.5) for x in range(6)],
                      *[Line(sm.p(0, y), sm.p(5, y), color=GRID, stroke_width=0.8,
                             stroke_opacity=0.5) for y in range(5)])
        sd = VGroup(*[marker(1, r=0.12).move_to(sm.p(*x)) for x in SMALL])
        names = VGroup(*[safe_text(f"({int(x[0])}, {int(x[1])})", size=17, color=MUTED
                                   ).next_to(d, UR if k != 3 else DR, buff=0.04)
                         for k, (x, d) in enumerate(zip(SMALL, sd))])
        self.play(FadeIn(sm.box), Create(grid), LaggedStart(*[GrowFromCenter(d) for d in sd]),
                  FadeIn(names))
        segs = VGroup()
        vals = VGroup()
        for i, j, d2 in SMALL_PAIRS:
            seg = Line(sm.p(*SMALL[i]), sm.p(*SMALL[j]), color=ORANGE, stroke_width=2.5)
            segs.add(seg)
        self.play(LaggedStart(*[Create(s) for s in segs], lag_ratio=0.15), run_time=1.6)
        table = VGroup(*[safe_text(f"$\\|\\mathbf{{x}}_{i + 1} - \\mathbf{{x}}_{j + 1}\\|^2$ = {int(d2)}",
                                   size=22, color=INK) for i, j, d2 in SMALL_PAIRS]
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([0.05, -0.75, 0])
        self.play(LaggedStart(*[FadeIn(t, shift=LEFT * 0.1) for t in table], lag_ratio=0.12))
        tot = safe_text(f"suma de pares = {int(SMALL_PAIR_SUM)}", size=24, color=ORANGE,
                        weight=BOLD).next_to(table, DOWN, buff=0.3).align_to(table, LEFT)
        self.play(FadeIn(tot))
        W = tex(r"W(C_k) = \frac{1}{|C_k|}\sum_{i,i' \in C_k}\ \sum_{j=1}^{p}(x_{ij} - x_{i'j})^2",
                size=36, color=INK, max_width=8.0).move_to([1.6, 1.75, 0])
        Wn = tex(rf"= \frac{{1}}{{4}}\,(2 \times {int(SMALL_PAIR_SUM)}) = {int(SMALL_W)}", size=34,
                 color=ORANGE).move_to([4.5, 0.35, 0])
        foot = safe_text("cada par cuenta dos veces: $(i, i')$ y $(i', i)$", size=18, color=MUTED,
                         max_width=4.6).next_to(Wn, DOWN, buff=0.25)
        self.play(Write(W))
        self.play(Write(Wn), FadeIn(foot))

        # ── 3 · es lo mismo que mirar al centro ─────────────────────────
        self.beat("km-03")
        self.play(FadeOut(table), FadeOut(tot), FadeOut(foot), segs.animate.set_stroke(opacity=0.2))
        mu = centroid_mark(1, r=0.2).move_to(sm.p(*SMALL_MEAN))
        ml = safe_text("centroide $\\boldsymbol{\\mu}$ = (2, 2)", size=22, color=ORANGE
                       ).next_to(sm.box, DOWN, buff=0.15)
        rays = VGroup(*[Line(sm.p(*x), sm.p(*SMALL_MEAN), color=YELLOW, stroke_width=4)
                        for x in SMALL])
        self.play(FadeIn(mu), FadeIn(ml))
        self.play(LaggedStart(*[Create(r) for r in rays], lag_ratio=0.2))
        rt = VGroup(*[safe_text(f"$\\|\\mathbf{{x}}_{k + 1} - \\boldsymbol{{\\mu}}\\|^2$ = {int(s)}",
                                size=22, color=INK) for k, s in enumerate(SMALL_SPOKES)]
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([0.05, -0.55, 0])
        rs = safe_text(f"suma = {int(SMALL_SPOKES.sum())}", size=24, color=YELLOW, weight=BOLD
                       ).next_to(rt, DOWN, buff=0.3).align_to(rt, LEFT)
        self.play(LaggedStart(*[FadeIn(t, shift=LEFT * 0.1) for t in rt], lag_ratio=0.15),
                  FadeIn(rs))
        iden = tex(r"W(C_k) = 2\sum_{i \in C_k}\|\mathbf{x}_i - \boldsymbol{\mu}_k\|^2", size=34,
                   color=YELLOW, max_width=4.6).next_to(Wn, DOWN, buff=0.45)
        chk = tex(rf"{int(SMALL_W)} = 2 \times {int(SMALL_SPOKES.sum())}\ \checkmark", size=32,
                  color=GREEN).next_to(iden, DOWN, buff=0.25)
        self.play(Write(iden))
        self.play(Write(chk))
        moral = safe_text("comparar todos los pares = medir contra el centro", size=22,
                          color=YELLOW, weight=BOLD).move_to([2.6, -3.05, 0])
        self.play(FadeIn(moral))

        # ── 4 · el problema completo ────────────────────────────────────
        self.beat("km-04")
        head = self.swap_heading(head, "El problema", "Minimizar sobre todas las particiones", ORANGE)
        self.clear_except(head)
        prob = tex(r"\min_{C_1,\dots,C_K}\ \sum_{k=1}^{K}\ \sum_{i\in C_k}"
                   r"\|\mathbf{x}_i - \boldsymbol{\mu}_k\|^2", size=44, color=INK).move_to([0, 1.5, 0])
        self.play(Write(prob))
        rows = [["$n$ casos", "formas de partir en $K$ = 3"]]
        for n, v in PARTITIONS.items():
            txt = f"{v:,}".replace(",", " ") if v < 10 ** 7 else None
            if txt is None:
                e = len(str(v)) - 1
                m = v / 10 ** e if e < 300 else 0.0
                txt = f"$\\approx {m:.1f} \\times 10^{{{e}}}$"
            rows.append([str(n), txt])
        tab = VGroup()
        for k, (a, b) in enumerate(rows):
            col = MUTED if k == 0 else (RED if k == len(rows) - 1 else INK)
            ra = safe_text(a, size=24, color=col, weight=BOLD if k == 0 else NORMAL)
            rb = safe_text(b, size=24, color=col, weight=BOLD if k == 0 else NORMAL)
            ra.move_to([-2.2, 0.3 - 0.5 * k, 0])
            rb.move_to([1.6, 0.3 - 0.5 * k, 0])
            tab.add(VGroup(ra, rb))
        rule = Line([-3.6, 0.05, 0], [4.0, 0.05, 0], color=GRID, stroke_width=2)
        self.play(FadeIn(tab[0]), Create(rule))
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in tab[1:]], lag_ratio=0.25))
        msg = safe_text("Revisar todas es imposible: se busca un mínimo local", size=26,
                        color=YELLOW, weight=BOLD).move_to([0, -3.0, 0])
        self.play(FadeIn(msg))

        # ── 5 · Lloyd: asignar ──────────────────────────────────────────
        self.beat("km-05")
        head = self.swap_heading(head, "Algoritmo de Lloyd", "Paso 1 · asignar al centroide más cercano",
                                 BLUE)
        self.clear_except(head)
        pl = Panel(KX, KY, width=5.5, center=(-3.2, -0.55, 0))
        dots = pl.dots(KM_X, None)
        self.play(FadeIn(pl.box), FadeIn(dots))
        cents = pl.centroids(KM_INIT)
        self.play(LaggedStart(*[GrowFromCenter(c) for c in cents], lag_ratio=0.25))
        steps = VGroup(
            safe_text("1. Asignar: cada punto al centroide más cercano", size=22, color=BLUE),
            safe_text("2. Actualizar: cada centroide a la media de su grupo", size=22, color=MUTED),
            safe_text("3. Repetir hasta que nada cambie", size=22, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([3.3, 1.75, 0])
        self.play(FadeIn(steps))
        # J por media iteración, en una gráfica a la derecha
        jax = Axes(x_range=[0, len(KM_HIST) - 1, 1], y_range=[0, 400, 100], x_length=5.4,
                   y_length=2.6, tips=False, axis_config={"color": GRID, "stroke_width": 2,
                                                          "include_ticks": False}
                   ).move_to([3.3, -1.35, 0])
        jy = safe_text("$J$", size=24, color=ORANGE).next_to(jax.y_axis, UP, buff=0.08)
        jx = safe_text("media iteración", size=17, color=MUTED).next_to(jax.x_axis, DOWN, buff=0.12)
        self.play(Create(jax), FadeIn(jy), FadeIn(jx))
        vor = voronoi(pl, KM_INIT)
        _, lab0, c0, j0 = KM_HIST[0]
        self.play(FadeIn(vor), *pl.recolor(dots, lab0), run_time=1.2)
        jl = j_label(j0).move_to([5.2, 0.3, 0])
        jdots = VGroup(Dot(jax.c2p(0, j0), radius=0.06, color=ORANGE))
        self.play(FadeIn(jl), FadeIn(jdots))

        # ── 6 · Lloyd: actualizar ───────────────────────────────────────
        self.beat("km-06")
        head = self.swap_heading(head, "Algoritmo de Lloyd",
                                 "Paso 2 · mover cada centroide a la media de su grupo", BLUE)
        self.play(steps[0].animate.set_color(MUTED), steps[1].animate.set_color(BLUE))
        _, lab1, c1, j1 = KM_HIST[1]
        arrows = VGroup(*[Arrow(pl.p(*a), pl.p(*b), buff=0, color=INK, stroke_width=3,
                                max_tip_length_to_length_ratio=0.25)
                          for a, b in zip(c0, c1)])
        sp = spokes(pl, KM_X, lab0, c1, width=1.1)
        self.play(*[c.animate.move_to(pl.p(*b)) for c, b in zip(cents, c1)], GrowArrow(arrows[0]),
                  GrowArrow(arrows[1]), GrowArrow(arrows[2]), run_time=1.4)
        self.play(Create(sp), run_time=0.8)
        jdots.add(Dot(jax.c2p(1, j1), radius=0.06, color=ORANGE))
        jline = VGroup(Line(jax.c2p(0, j0), jax.c2p(1, j1), color=ORANGE, stroke_width=2.5))
        self.play(Transform(jl, j_label(j1).move_to(jl)), FadeIn(jdots[-1]), Create(jline[0]))
        self.play(FadeOut(sp), FadeOut(arrows))

        # ── 7 · repetir ─────────────────────────────────────────────────
        self.beat("km-07")
        head = self.swap_heading(head, "Algoritmo de Lloyd", "Repetir hasta que nada cambie", BLUE)
        self.play(steps[1].animate.set_color(MUTED), steps[2].animate.set_color(BLUE))
        prev = KM_HIST[1]
        for t in range(2, len(KM_HIST)):
            kind, lab, cen, j = KM_HIST[t]
            rt = 0.7 if t < 6 else 0.45
            if kind == "asignar":
                self.play(Transform(vor, voronoi(pl, cen)), *pl.recolor(dots, lab), run_time=rt)
            else:
                self.play(*[c.animate.move_to(pl.p(*b)) for c, b in zip(cents, cen)], run_time=rt)
            jdots.add(Dot(jax.c2p(t, j), radius=0.06, color=ORANGE))
            seg = Line(jax.c2p(t - 1, prev[3]), jax.c2p(t, j), color=ORANGE, stroke_width=2.5)
            jline.add(seg)
            self.play(Transform(jl, j_label(j).move_to(jl)), FadeIn(jdots[-1]), Create(seg),
                      run_time=0.3)
            prev = KM_HIST[t]
        done = safe_text(f"convergió en {(len(KM_HIST) - 1) // 2} iteraciones", size=22,
                         color=GREEN, weight=BOLD).move_to([4.6, -0.35, 0])
        self.play(FadeIn(done))
        self.km_scene = (pl, dots, cents, vor)

        # ── 8 · por qué J nunca sube ────────────────────────────────────
        self.beat("km-08")
        head = self.swap_heading(head, "¿Por qué funciona?", "$J$ nunca sube", GREEN)
        self.clear_except(head)
        ax = Axes(x_range=[0, 7.5, 1], y_range=[0, 64, 20], x_length=7.0, y_length=3.6, tips=False,
                  axis_config={"color": GRID, "stroke_width": 0, "include_ticks": False}
                  ).move_to([-2.6, -0.75, 0])
        sse = lambda c: float(((MEAN_1D - c) ** 2).sum())
        curve = ax.plot(sse, x_range=[0.3, 6.25], color=ORANGE, stroke_width=4)
        base = NumberLine(x_range=[0, 7.5, 1], length=7.0, include_numbers=True, font_size=22,
                          color=GRID).move_to(ax.c2p(3.75, 0)).shift(DOWN * 0.0)
        pts = VGroup(*[marker(0, r=0.1).move_to(ax.c2p(x, 0)) for x in MEAN_1D])
        cyl = tex(r"\sum_i (x_i - c)^2", size=30, color=ORANGE).move_to(ax.c2p(3.2, 46))
        self.play(Create(base), FadeIn(pts))
        c = ValueTracker(6.4)
        cdot = always_redraw(lambda: centroid_mark(0, r=0.16).move_to(ax.c2p(c.get_value(), 0)))
        cval = always_redraw(lambda: Dot(ax.c2p(c.get_value(), sse(c.get_value())), radius=0.08,
                                         color=YELLOW))
        cv = always_redraw(lambda: safe_text(f"$c$ = {c.get_value():.1f}   suma = "
                                             f"{sse(c.get_value()):.1f}", size=22, color=YELLOW
                                             ).move_to([-2.6, 2.1, 0]))
        self.play(Create(curve), FadeIn(cyl), FadeIn(cdot), FadeIn(cval), FadeIn(cv))
        self.play(c.animate.set_value(1.2), run_time=2.0)
        self.play(c.animate.set_value(MEAN_1D_M), run_time=1.6)
        for m in (cdot, cval, cv):
            m.clear_updaters()
        mean = tex(rf"c^{{*}} = \bar x = {fmt(MEAN_1D_M, 1)}", size=30, color=YELLOW).next_to(
            ax.c2p(MEAN_1D_M, 0), DOWN, buff=0.55)
        self.play(Write(mean))
        def two(a, b, col):
            return VGroup(safe_text(a, size=22, color=col, weight=BOLD),
                          safe_text(b, size=20, color=INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        why = VGroup(
            two("Asignar", "el centroide más cercano: ningún rayo crece", BLUE),
            two("Actualizar", "la media minimiza la suma de cuadrados", ORANGE),
            two("Detenerse", "hay un número finito de particiones", GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        for w in why:
            w[1].scale_to_fit_width(min(w[1].width, 4.9))
        why.move_to([4.5, 0.0, 0])
        self.play(LaggedStart(*[FadeIn(w, shift=LEFT * 0.15) for w in why], lag_ratio=0.35))

        # ── 9 · mínimos locales ─────────────────────────────────────────
        self.beat("km-09")
        head = self.swap_heading(head, "Cuidado", "Distinto inicio, distinto resultado", RED)
        self.clear_except(head)
        panels = VGroup()
        best = min(r[2] for r in KM_SIX)
        for k, (lab, cen, j) in enumerate(KM_SIX):
            lab, cen = relabel(lab, cen)
            cx = -4.3 + 4.3 * (k % 3)
            cy = 1.05 if k < 3 else -1.55
            pk = Panel(KX, KY, width=2.3, center=(cx, cy, 0))
            g = VGroup(pk.box, pk.dots(KM_X, lab, r=0.055), pk.centroids(cen, r=0.12))
            ok = abs(j - best) < 1e-6
            t = safe_text(f"$J$ = {j:.1f}", size=22, color=GREEN if ok else RED, weight=BOLD
                          ).next_to(pk.box, UP, buff=0.08)
            panels.add(VGroup(g, t))
        self.play(LaggedStart(*[FadeIn(p, shift=UP * 0.1) for p in panels], lag_ratio=0.15),
                  run_time=2.2)
        tip = safe_text("Repetir con varios inicios y quedarse con el menor $J$", size=21,
                        color=YELLOW, weight=BOLD).move_to([0, -3.13, 0])
        self.play(FadeIn(tip))

        # ── 10 · k-means++ ──────────────────────────────────────────────
        self.beat("km-10")
        head = self.swap_heading(head, "k-means++", "Sembrar lejos: probabilidad ∝ distancia²",
                                 PURPLE)
        self.clear_except(head)
        pl = Panel(KX, KY, width=5.8, center=(-3.1, -0.5, 0))
        dots = pl.dots(KM_X, None)
        self.play(FadeIn(pl.box), FadeIn(dots))
        first = centroid_mark(1, r=0.2).move_to(pl.p(*KM_X[KMPP_FIRST]))
        self.play(GrowFromCenter(first))
        halos = VGroup(*[Circle(radius=0.03 + 0.016 * np.sqrt(d2), stroke_width=0,
                                fill_color=PURPLE, fill_opacity=0.35).move_to(pl.p(*x))
                         for x, d2 in zip(KM_X, KMPP_D2)])
        self.play(LaggedStart(*[GrowFromCenter(h) for h in halos], lag_ratio=0.01), run_time=1.4)
        rule = tex(r"P(\mathbf{x}_i) = \frac{D(\mathbf{x}_i)^2}{\sum_j D(\mathbf{x}_j)^2}", size=36,
                   color=PURPLE).move_to([3.3, 1.7, 0])
        self.play(Write(rule))
        names = ["arriba (A)", "abajo (B)", "derecha (C)"]
        bars = VGroup()
        for k, pk_ in enumerate(KMPP_P_BY_GROUP):
            lab = safe_text(names[k], size=20, color=CLUSTER_COLOR[k]).move_to([1.6, 0.35 - 0.6 * k, 0],
                                                                              aligned_edge=LEFT)
            bar = Rectangle(width=max(0.03, 3.0 * pk_), height=0.3, stroke_width=0,
                            fill_color=CLUSTER_COLOR[k], fill_opacity=0.85)
            bar.move_to([3.4, 0.35 - 0.6 * k, 0], aligned_edge=LEFT)
            val = safe_text(f"{pk_:.2f}", size=20, color=INK).next_to(bar, RIGHT, buff=0.12)
            bars.add(VGroup(lab, bar, val))
        self.play(LaggedStart(*[FadeIn(b, shift=RIGHT * 0.1) for b in bars], lag_ratio=0.2))
        note = safe_text("la segunda semilla casi nunca cae en el grupo de la primera", size=20,
                         color=MUTED, max_width=5.4).move_to([3.4, -1.7, 0])
        self.play(FadeIn(note))

        # ── 11 · el codo ────────────────────────────────────────────────
        self.beat("km-11")
        head = self.swap_heading(head, "¿Cuántos grupos?", "El método del codo", YELLOW)
        self.clear_except(head)
        pl = Panel(KX, KY, width=5.2, center=(-3.4, -0.6, 0))
        dots = pl.dots(KM_X, ELBOW[1][0])
        cents = pl.centroids(ELBOW[1][1], r=0.16)
        self.play(FadeIn(pl.box), FadeIn(dots), FadeIn(cents))
        ax = Axes(x_range=[0, 7.5, 1], y_range=[0, 500, 100], x_length=5.4, y_length=3.6, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([3.3, -0.4, 0])
        xl = safe_text("$K$", size=24, color=MUTED).next_to(ax.x_axis, RIGHT, buff=0.15)
        yl = safe_text("$J(K)$", size=24, color=ORANGE).next_to(ax.y_axis, UP, buff=0.1)
        ticks = VGroup(*[safe_text(str(k), size=18, color=MUTED).next_to(ax.c2p(k, 0), DOWN,
                                                                        buff=0.1) for k in ELBOW_K])
        self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(ticks))
        kl = safe_text("$K$ = 1", size=28, color=YELLOW, weight=BOLD).next_to(pl.box, UP, buff=0.12)
        pts = VGroup(Dot(ax.c2p(1, ELBOW_J[0]), radius=0.07, color=ORANGE))
        self.play(FadeIn(kl), FadeIn(pts))
        for K in ELBOW_K[1:]:
            lab, cen, j = ELBOW[K]
            new_c = pl.centroids(cen, r=0.16)
            d = Dot(ax.c2p(K, j), radius=0.07, color=ORANGE)
            seg = Line(ax.c2p(K - 1, ELBOW_J[K - 2]), ax.c2p(K, j), color=ORANGE, stroke_width=3)
            self.play(*pl.recolor(dots, lab), FadeOut(cents), FadeIn(new_c),
                      Transform(kl, safe_text(f"$K$ = {K}", size=28, color=YELLOW, weight=BOLD
                                              ).move_to(kl)),
                      Create(seg), FadeIn(d), run_time=0.7)
            cents = new_c
            pts.add(d, seg)
        elbow = Circle(radius=0.32, color=YELLOW, stroke_width=4).move_to(ax.c2p(3, ELBOW_J[2]))
        el = VGroup(safe_text("codo: más grupos", size=21, color=YELLOW),
                    safe_text("ya casi no ayudan", size=21, color=YELLOW)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to(ax.c2p(4.9, 260))
        lab, cen, j = ELBOW[3]
        new_c = pl.centroids(cen, r=0.16)
        self.play(*pl.recolor(dots, lab), FadeOut(cents), FadeIn(new_c),
                  Transform(kl, safe_text("$K$ = 3", size=28, color=YELLOW, weight=BOLD).move_to(kl)),
                  Create(elbow), FadeIn(el))
        warn = safe_text("$J$ siempre baja con $K$: con $K$ = $n$ vale 0", size=20, color=RED
                         ).move_to([3.3, -2.85, 0])
        self.play(FadeIn(warn))

        # ── 12 · k-medias en 3D ─────────────────────────────────────────
        self.beat("km-12")
        head = self.start("k-medias en 3D", "Las mismas reglas con tres variables", ORANGE, fixed=True)
        lab3, cen3, j3 = KM3
        axes = ThreeDAxes(x_range=[-3, 3, 1], y_range=[-3, 3, 1], z_range=[-2.5, 2.5, 1],
                          x_length=5.4, y_length=5.4, z_length=4.2, tips=False,
                          axis_config={"color": GRID, "stroke_width": 1.5, "include_ticks": False})
        s3 = 1.1
        pts3 = VGroup(*[Dot3D(np.array(p) * s3, radius=0.07, color=MUTED, resolution=(6, 6))
                        for p in KM3_X])
        self.move_camera(phi=68 * DEGREES, theta=-170 * DEGREES, zoom=1.15, run_time=1.0)
        self.play(Create(axes), FadeIn(pts3), run_time=1.2)
        balls = VGroup(*[Sphere(center=np.array(c) * s3, radius=0.2, resolution=(10, 10)
                                ).set_color(CLUSTER_COLOR[k]).set_opacity(0.95)
                         for k, c in enumerate(cen3)])
        self.play(*[d.animate.set_color(CLUSTER_COLOR[int(l)]) for d, l in zip(pts3, lab3)],
                  FadeIn(balls), run_time=1.4)
        rays3 = VGroup(*[Line(np.array(p) * s3, np.array(cen3[int(l)]) * s3,
                              color=CLUSTER_COLOR[int(l)], stroke_width=1.2, stroke_opacity=0.6)
                         for p, l in zip(KM3_X, lab3)])
        self.play(Create(rays3), run_time=1.0)
        info = VGroup(safe_text("cada punto → centroide más cercano en $\\mathbb{R}^3$", size=22,
                                color=INK),
                      safe_text(f"$J$ = {j3:.1f}", size=24, color=ORANGE, weight=BOLD)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        ib = VGroup(card(info.width + 0.5, info.height + 0.4, ORANGE), info)
        info.move_to(ib[0])
        ib.to_corner(DL, buff=0.4).shift(UP * 0.5)
        self.fixed(ib)
        self.play(FadeIn(ib))
        self.beat("km-giro", loop=True)
        self.move_camera(theta=-170 * DEGREES + TAU, run_time=9, rate_func=linear)
        self.set_camera_orientation(theta=-170 * DEGREES)

        # ── 13 · supuesto 1: escala ─────────────────────────────────────
        self.beat("km-13")
        head = self.start("Lo que k-medias supone", "La escala decide los grupos", RED)
        # Paneles con la misma escala en ambos ejes: el estiramiento se ve tal cual.
        p1 = Panel((-0.1, 2.1), (0.0, 4.6), width=2.2 * 0.66, center=(-5.0, -0.35, 0))
        d1 = p1.dots(SCALE_X, SCALE_KM0[0], r=0.075)
        t1 = safe_text("original", size=20, color=MUTED).next_to(p1.box, UP, buff=0.12)
        self.play(FadeIn(p1.box), FadeIn(d1), FadeIn(t1))
        p2 = Panel((4.0, 13.0), (0.0, 4.6), width=9.0 * 0.66, center=(1.6, -0.35, 0))
        t2 = safe_text(f"$x$ medido en una unidad {int(SCALE_K)} veces más chica", size=20,
                       color=MUTED).next_to(p2.box, UP, buff=0.12)
        d2 = d1.copy()
        self.play(FadeIn(p2.box), FadeIn(t2))
        self.play(*[d.animate.move_to(p2.p(x * SCALE_K, y)) for d, (x, y) in zip(d2, SCALE_X)],
                  run_time=1.6)
        self.play(*p2.recolor(d2, SCALE_KM1[0], r=0.075), run_time=1.0)
        acc = max((SCALE_KM1[0] == SCALE_TRUE).mean(), (SCALE_KM1[0] != SCALE_TRUE).mean())
        res = VGroup(safe_text("antes: dos grupos, arriba y abajo", size=21, color=GREEN),
                     safe_text(f"después: corta a la mitad en $x$ ({acc * 100:.0f} % de acuerdo)",
                               size=21, color=RED)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        res.next_to(p2.box, DOWN, buff=0.25).align_to(p2.box, LEFT)
        self.play(FadeIn(res))
        msg = safe_text("Euclidiana: la variable con números más grandes manda → estandarizar",
                        size=22, color=YELLOW, weight=BOLD).move_to([0, -3.12, 0])
        self.play(FadeIn(msg))

        # ── 14 · supuesto 2: forma ──────────────────────────────────────
        self.beat("km-14")
        head = self.swap_heading(head, "Lo que k-medias supone", "Grupos redondos y de tamaño parecido",
                                 RED)
        self.clear_except(head)
        pm = Panel((-1.3, 2.3), (-0.9, 1.4), width=6.4, center=(-2.6, -0.5, 0))
        dm = pm.dots(MOONS, None, r=0.085)
        self.play(FadeIn(pm.box), FadeIn(dm))
        lab, cen, _ = MOONS_KM
        vor = voronoi(pm, cen)
        self.play(FadeIn(vor), *pm.recolor(dm, lab, r=0.085), FadeIn(pm.centroids(cen, r=0.16)),
                  run_time=1.3)
        txt = VGroup(
            safe_text("k-medias corta con una recta", size=24, color=INK, weight=BOLD),
            safe_text("(la frontera entre dos centroides", size=20, color=MUTED),
            safe_text("es la mediatriz)", size=20, color=MUTED),
            safe_text("acierta en 75 % de los puntos", size=22, color=RED, weight=BOLD),
            safe_text("Mejor: jerárquico simple, DBSCAN,", size=20, color=GREEN),
            safe_text("o mezclas con covarianzas libres", size=20, color=GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([4.2, -0.2, 0])
        self.play(LaggedStart(*[FadeIn(t, shift=LEFT * 0.1) for t in txt], lag_ratio=0.2))

        # ── 15 · agrupamiento suave ─────────────────────────────────────
        self.beat("km-15")
        head = self.swap_heading(head, "Agrupamiento suave", "Mezclas gaussianas: pertenecer en parte",
                                 PURPLE)
        self.clear_except(head)
        pg = Panel((1.0, 7.6), (1.8, 7.0), width=6.0, center=(-2.8, -0.5, 0))
        bluec, orc = ManimColor(BLUE), ManimColor(ORANGE)
        gd = VGroup()
        for x, r in zip(GMM_X, GMM_R):
            col = interpolate_color(orc, bluec, float(r[0]))
            gd.add(Circle(radius=0.085, stroke_width=1.5, stroke_color=col, fill_color=col,
                          fill_opacity=0.9).move_to(pg.p(*x)).set_z_index(20))
        self.play(FadeIn(pg.box), FadeIn(gd))
        ells = VGroup()
        for k in range(2):
            l, v = np.linalg.eigh(GMM_S[k])
            ang = np.arctan2(v[1, 1], v[0, 1])
            for s in (1, 2):
                e = Ellipse(width=2 * s * np.sqrt(l[1]) * pg.sx, height=2 * s * np.sqrt(l[0]) * pg.sy,
                            color=CLUSTER_COLOR[k], stroke_width=3 if s == 1 else 1.6,
                            stroke_opacity=1 if s == 1 else 0.6)
                ells.add(e.rotate(ang).move_to(pg.p(*GMM_M[k])))
        self.play(Create(ells), run_time=1.4)
        amb = GMM_X[GMM_AMBIG]
        ring = Circle(radius=0.2, color=YELLOW, stroke_width=4).move_to(pg.p(*amb))
        self.play(Create(ring))
        r0, r1 = GMM_R[GMM_AMBIG]
        bars = VGroup()
        for k, (val, col) in enumerate([(r0, BLUE), (r1, ORANGE)]):
            lab = safe_text(f"grupo {k + 1}", size=21, color=col).move_to([1.7, 0.9 - 0.6 * k, 0],
                                                                         aligned_edge=LEFT)
            bar = Rectangle(width=3.0 * val, height=0.3, stroke_width=0, fill_color=col,
                            fill_opacity=0.85).move_to([3.1, 0.9 - 0.6 * k, 0], aligned_edge=LEFT)
            v = safe_text(f"{val:.2f}", size=21, color=INK).next_to(bar, RIGHT, buff=0.12)
            bars.add(VGroup(lab, bar, v))
        ttl = safe_text("el punto marcado:", size=22, color=YELLOW).move_to([3.2, 1.65, 0])
        self.play(FadeIn(ttl), LaggedStart(*[FadeIn(b) for b in bars], lag_ratio=0.3))
        cmp = VGroup(
            safe_text("duro (k-medias): un solo grupo", size=21, color=MUTED),
            safe_text("suave (mezclas): probabilidades", size=21, color=PURPLE),
            safe_text("cada grupo es una distribución", size=21, color=PURPLE),
            safe_text("con su propia forma (elipse)", size=21, color=PURPLE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([3.4, -1.4, 0])
        self.play(FadeIn(cmp))
