"""Acto 4 · Árboles de clasificación (estados 24–32).

Moda y proporciones en las hojas → por qué el error no basta (cortes A y B) →
Gini → entropía y la moneda → las tres curvas y la cuerda (concavidad) → la
cúpula de impureza con tres clases en 3D → hojas que no cambian la clase →
árbol contra logística en dos mundos → ventajas, desventajas e inestabilidad.
"""
from __future__ import annotations

from math import log2

import numpy as np
from manim import *

from sections import data as D
from sections.surface import Stage3D
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, RED,
                            TEAL, YELLOW, card, marker, pill, safe_text, tex)
from sections.widgets import Field, TreeView, salary_color

WBOX = (-2.0, 2.0, -2.0, 2.0)


def node_bar(counts, unit=0.05, h=0.42, labels=True, size=17) -> VGroup:
    """Barra apilada (clase 0 azul, clase 1 naranja) con los conteos."""
    a, b = counts
    g = VGroup()
    ra = Rectangle(width=max(a * unit, 1e-3), height=h, stroke_width=0, fill_color=BLUE,
                   fill_opacity=0.85 if a else 0)
    rb = Rectangle(width=max(b * unit, 1e-3), height=h, stroke_width=0, fill_color=ORANGE,
                   fill_opacity=0.85 if b else 0)
    bars = VGroup(ra, rb).arrange(RIGHT, buff=0)
    frame = Rectangle(width=bars.width, height=h, stroke_color=INK, stroke_width=1.5).move_to(bars)
    g.add(bars, frame)
    if labels:
        if a:
            g.add(safe_text(str(a), size=size, color=BG_INK, weight=BOLD).move_to(ra))
        if b:
            g.add(safe_text(str(b), size=size, color=BG_INK, weight=BOLD).move_to(rb))
    return g


BG_INK = "#14191B"


def grid_shade(fld: Field, predict, n=24, opacity=0.22) -> VGroup:
    x0, x1, y0, y1 = WBOX
    xs, ys = np.linspace(x0, x1, n + 1), np.linspace(y0, y1, n + 1)
    cx, cy = (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2
    CX, CY = np.meshgrid(cx, cy, indexing="ij")
    P = predict(np.column_stack([CX.ravel(), CY.ravel()])).reshape(CX.shape)
    g = VGroup()
    for i in range(n):
        for j in range(n):
            g.add(fld.rect(xs[i], xs[i + 1], ys[j], ys[j + 1], ORANGE if P[i, j] else BLUE, opacity))
    return g


def clip_line(w, box=WBOX):
    b, w1, w2 = w
    x0, x1, y0, y1 = box
    pts = []
    for x in (x0, x1):
        if abs(w2) > 1e-12:
            y = -(b + w1 * x) / w2
            if y0 - 1e-9 <= y <= y1 + 1e-9:
                pts.append((x, y))
    for y in (y0, y1):
        if abs(w1) > 1e-12:
            x = -(b + w2 * y) / w1
            if x0 - 1e-9 <= x <= x1 + 1e-9:
                pts.append((x, y))
    pts = sorted(set((round(a, 6), round(c, 6)) for a, c in pts))
    return pts[0], pts[-1]


def tree_edges(fld: Field, tree, box=WBOX, color=YELLOW) -> VGroup:
    g = VGroup()

    def walk(node, bx):
        if node.is_leaf:
            return
        x0, x1, y0, y1 = bx
        t = node.threshold
        if node.feature == 0:
            g.add(fld.vline(t, y0, y1, color=color, width=3))
            walk(node.left, (x0, t, y0, y1))
            walk(node.right, (t, x1, y0, y1))
        else:
            g.add(fld.hline(t, x0, x1, color=color, width=3))
            walk(node.left, (x0, x1, y0, t))
            walk(node.right, (x0, x1, t, y1))

    walk(tree, box)
    return g


class ClassifySection:
    # ------------------------------------------------------------------ 24
    def class_tree(self) -> None:
        self.beat("24")
        self.start("Árboles de clasificación", "Moda y proporciones en cada hoja", GREEN)
        W = D.WORLDS["caja"]
        fld = Field((-2, 2), (-2, 2), width=4.8, height=4.8, center=(-3.2, -0.5, 0),
                    xlabel="$x_1$", ylabel="$x_2$", xticks=(-1, 0, 1), yticks=(-1, 0, 1))
        pts = fld.class_dots(W["X"], W["y"], r=0.055)
        self.play(FadeIn(fld), LaggedStart(*[FadeIn(p) for p in pts], lag_ratio=0.005))
        regs, tags = VGroup(), VGroup()
        for x0, x1, y0, y1, v in D.boxes(W["tree"], WBOX):
            col = ORANGE if v > 0.5 else BLUE
            regs.add(fld.rect(x0, x1, y0, y1, col, 0.12 + 0.3 * abs(v - 0.5) * 2))
        edges = tree_edges(fld, W["tree"])
        self.play(Create(edges), FadeIn(regs))
        self.bring_to_front(pts)
        rules = VGroup(
            safe_text("Predicción: la clase más frecuente (moda)", size=22, weight=BOLD),
            tex(r"\hat{p}_{mk} = \frac{\#\{x_i \in R_m : y_i = k\}}{\#\{x_i \in R_m\}}", size=32),
            safe_text("la proporción se lee como probabilidad", size=19, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([3.3, 1.0, 0])
        self.play(FadeIn(rules[0]), Write(rules[1]), FadeIn(rules[2]))
        lv = D.leaves(W["tree"])
        bxs = D.boxes(W["tree"], WBOX)
        picks = [k for k, l in enumerate(lv) if (l.n, round(l.value, 2)) in ((28, 1.0), (5, 0.8))]
        cards = VGroup()
        for k in picks:
            x0, x1, y0, y1, v = bxs[k]
            l = lv[k]
            hl = fld.rect(x0, x1, y0, y1, YELLOW, 0.0, stroke=4).set_stroke(YELLOW, 4)
            txt = safe_text(f"{l.n} puntos, {round(l.value * l.n)} naranjas → $\\hat p$ = {l.value:.2f}",
                            size=20, color=YELLOW, weight=BOLD)
            cards.add(VGroup(hl, txt))
        cards[0][1].move_to([3.3, -1.2, 0])
        cards[1][1].move_to([3.3, -1.8, 0])
        for c in cards:
            self.play(Create(c[0]), FadeIn(c[1]))

    # ------------------------------------------------------------------ 25–27
    def why_not_error(self) -> None:
        self.beat("25")
        head = self.start("Medir la pureza", "¿Por qué no usar el error?", RED)
        parent = node_bar(D.PARENT).move_to([0, 1.55, 0])
        plab = safe_text("padre: 40 y 40", size=19, color=MUTED).next_to(parent, UP, buff=0.1)
        self.play(FadeIn(parent), FadeIn(plab))
        A = VGroup(*[node_bar(c) for c in D.SPLIT_A]).arrange(RIGHT, buff=0.35).move_to([-3.4, -0.1, 0])
        B = VGroup(*[node_bar(c) for c in D.SPLIT_B]).arrange(RIGHT, buff=0.35).move_to([3.4, -0.1, 0])
        la = safe_text("corte A", size=22, color=BLUE, weight=BOLD).next_to(A, UP, buff=0.2)
        lb = safe_text("corte B", size=22, color=ORANGE, weight=BOLD).next_to(B, UP, buff=0.2)
        arr = VGroup(Arrow(parent.get_bottom(), la.get_top(), buff=0.1, color=GRID, stroke_width=3),
                     Arrow(parent.get_bottom(), lb.get_top(), buff=0.1, color=GRID, stroke_width=3))
        self.play(GrowArrow(arr[0]), FadeIn(la), ReplacementTransform(parent.copy(), A))
        self.play(GrowArrow(arr[1]), FadeIn(lb), ReplacementTransform(parent.copy(), B))
        err = VGroup(
            safe_text("errores: 10 + 10 = 20 de 80 → 0.25", size=19, color=RED, weight=BOLD
                      ).next_to(A, DOWN, buff=0.3),
            safe_text("errores: 20 + 0 = 20 de 80 → 0.25", size=19, color=RED, weight=BOLD
                      ).next_to(B, DOWN, buff=0.3))
        self.play(FadeIn(err))
        pure = SurroundingRectangle(B[1], color=GREEN, buff=0.08)
        pl = safe_text("hoja pura", size=19, color=GREEN, weight=BOLD).next_to(pure, DOWN, buff=0.55)
        self.play(Create(pure), FadeIn(pl))
        tie = safe_text("El error los empata; necesitamos medir la pureza", size=23, color=YELLOW,
                        weight=BOLD).move_to([0, -2.6, 0])
        self.play(FadeIn(tie))

        # -------------------------------------------------------------- 26
        self.beat("26")
        new_head = self.swap_heading(head, "Medir la pureza", "El índice de Gini", GREEN)
        head = new_head
        gini_f = tex(r"G = \sum_{k=1}^{K} \hat{p}_{mk}\,(1 - \hat{p}_{mk})", size=34
                     ).move_to([-0.4, -2.25, 0])
        self.play(FadeOut(tie), FadeOut(err), FadeOut(pl), FadeOut(pure), Write(gini_f))
        gp = safe_text(f"G = {D.gini(D.PARENT):.2f}", size=19, color=MUTED).next_to(parent, RIGHT,
                                                                                   buff=0.3)
        ga = VGroup(*[safe_text(f"{D.gini(c):.3f}", size=17, color=MUTED).next_to(b, DOWN, buff=0.1)
                      for c, b in zip(D.SPLIT_A, A)])
        gb = VGroup(*[safe_text(f"{D.gini(c):.3f}", size=17, color=MUTED).next_to(b, DOWN, buff=0.1)
                      for c, b in zip(D.SPLIT_B, B)])
        self.play(FadeIn(gp), FadeIn(ga), FadeIn(gb))
        wa = safe_text(f"ponderado: {D.weighted(D.SPLIT_A, D.gini):.3f}", size=22, color=BLUE,
                       weight=BOLD).move_to([-3.4, -1.3, 0])
        wb = safe_text(f"ponderado: {D.weighted(D.SPLIT_B, D.gini):.3f}", size=22, color=ORANGE,
                       weight=BOLD).move_to([3.4, -1.3, 0])
        calc = tex(r"\tfrac{60}{80}\Big(1 - \big(\tfrac{1}{3}\big)^2 - \big(\tfrac{2}{3}\big)^2\Big)"
                   r" + \tfrac{20}{80}\cdot 0", size=26, color=MUTED).next_to(wb, DOWN, buff=0.2)
        self.play(FadeIn(wa), FadeIn(wb))
        self.play(FadeIn(calc))
        self.play(Indicate(wb, color=YELLOW))
        econ = safe_text("(el mismo nombre mide desigualdad del ingreso en economía)", size=16,
                         color=MUTED).move_to([3.4, -2.9, 0])
        self.play(FadeIn(econ))

        # -------------------------------------------------------------- 27
        self.beat("27")
        head = self.swap_heading(head, "Medir la pureza", "La entropía", PINK)
        self.play(FadeOut(VGroup(gini_f, gp, ga, gb, wa, wb, calc, econ, arr, la, lb, A, B, parent,
                                 plab)))
        ent = tex(r"D = -\sum_{k=1}^{K} \hat{p}_{mk}\,\log_2 \hat{p}_{mk}", size=34
                  ).move_to([3.4, 1.4, 0])
        ax = Axes(x_range=[0, 1, 0.5], y_range=[0, 1, 0.5], x_length=5.0, y_length=3.6, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([-3.2, -0.55, 0])
        labs = VGroup(safe_text("$p$ = Pr(cara)", size=18, color=MUTED).next_to(ax, DOWN, buff=0.3),
                      safe_text("bits", size=18, color=MUTED).next_to(ax, UP, buff=0.05).align_to(
                          ax, LEFT),
                      *[safe_text(t, size=14, color=MUTED).next_to(ax.c2p(v, 0), DOWN, buff=0.06)
                        for v, t in ((0.5, "0.5"), (1, "1"))],
                      safe_text("1", size=14, color=MUTED).next_to(ax.c2p(0, 1), LEFT, buff=0.06))
        title = safe_text("Entropía de una moneda", size=20, color=PINK, weight=BOLD).next_to(
            ax, UP, buff=0.35)
        self.play(Create(ax), FadeIn(labs), FadeIn(title), Write(ent))
        p = ValueTracker(0.001)
        H = lambda q: 0.0 if q <= 0 or q >= 1 else -(q * log2(q) + (1 - q) * log2(1 - q))
        trace = always_redraw(lambda: ax.plot(H, x_range=[0.001, max(p.get_value(), 0.0015), 0.005],
                                              color=PINK, stroke_width=5))
        dot = always_redraw(lambda: Dot(ax.c2p(p.get_value(), H(p.get_value())), color=YELLOW,
                                        radius=0.08))
        self.add(trace, dot)
        self.play(p.animate.set_value(0.999), run_time=3.0, rate_func=linear)
        trace.clear_updaters()
        dot.clear_updaters()
        self.play(p.animate.set_value(0.5))
        props = VGroup(safe_text("no negativa; 0 si el nodo es puro", size=20, color=MUTED),
                       safe_text("máxima con las clases mezcladas", size=20, color=MUTED)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([3.4, 0.2, 0])
        nums = VGroup(
            safe_text(f"corte A: {D.weighted(D.SPLIT_A, D.entropy):.3f} bits", size=24, color=BLUE,
                      weight=BOLD),
            safe_text(f"corte B: {D.weighted(D.SPLIT_B, D.entropy):.3f} bits", size=24, color=ORANGE,
                      weight=BOLD),
            safe_text("ganancia de información = caída de entropía", size=19, color=YELLOW,
                      weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([3.4, -1.5, 0])
        self.play(FadeIn(props))
        self.play(LaggedStart(*[FadeIn(n) for n in nums], lag_ratio=0.4))

    # ------------------------------------------------------------------ 28
    def three_curves(self) -> None:
        self.beat("28")
        self.start("Concavidad", "Error, Gini y entropía", YELLOW)
        ax = Axes(x_range=[0, 1, 0.2], y_range=[0, 0.5, 0.1], x_length=6.6, y_length=4.2, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([-2.4, -0.5, 0])
        labs = VGroup(safe_text("$p$ (proporción de la clase positiva)", size=17, color=MUTED
                                ).next_to(ax, DOWN, buff=0.3),
                      *[safe_text(f"{v:g}", size=14, color=MUTED).next_to(ax.c2p(v, 0), DOWN,
                                                                         buff=0.06)
                        for v in (0.2, 0.4, 0.6, 0.8, 1.0)],
                      *[safe_text(f"{v:g}", size=14, color=MUTED).next_to(ax.c2p(0, v), LEFT,
                                                                         buff=0.06)
                        for v in (0.1, 0.3, 0.5)])
        H = lambda q: 0.0 if q <= 0 or q >= 1 else -(q * log2(q) + (1 - q) * log2(1 - q))
        err = ax.plot(lambda q: min(q, 1 - q), x_range=[0, 1, 0.5], color=RED, stroke_width=4,
                      use_smoothing=False)
        gin = ax.plot(lambda q: 2 * q * (1 - q), x_range=[0, 1, 0.01], color=GREEN, stroke_width=4)
        ent = ax.plot(lambda q: H(q) / 2, x_range=[0.001, 0.999, 0.005], color=PINK, stroke_width=4)
        leg = VGroup(*[VGroup(Line(ORIGIN, RIGHT * 0.4, color=c, stroke_width=4),
                              safe_text(t, size=18, color=c)).arrange(RIGHT, buff=0.12)
                       for t, c in (("error", RED), ("Gini $2p(1-p)$", GREEN),
                                    ("entropía / 2", PINK))]
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([4.2, 1.6, 0])
        self.play(Create(ax), FadeIn(labs))
        self.play(Create(err), Create(gin), Create(ent), FadeIn(leg), run_time=2.0)
        # padre p = 0.2 (8 No, 2 Sí) → hijos p = 0 y 0.4, pesos ½ y ½
        pp, c1, c2 = 0.2, 0.0, 0.4
        g2 = lambda q: 2 * q * (1 - q)
        e2 = lambda q: min(q, 1 - q)
        par_v = DashedLine(ax.c2p(pp, 0), ax.c2p(pp, 0.5), color=MUTED, stroke_width=2)
        par_l = safe_text("padre", size=16, color=MUTED).next_to(ax.c2p(pp, 0.5), UP, buff=0.05)
        chord_g = Line(ax.c2p(c1, g2(c1)), ax.c2p(c2, g2(c2)), color=GREEN, stroke_width=3)
        chord_e = Line(ax.c2p(c1, e2(c1)), ax.c2p(c2, e2(c2)), color=RED, stroke_width=6,
                       stroke_opacity=0.6)
        kids = VGroup(*[Dot(ax.c2p(q, f(q)), color=c, radius=0.07)
                        for q in (c1, c2) for f, c in ((g2, GREEN), (e2, RED))])
        self.play(Create(par_v), FadeIn(par_l))
        self.play(FadeIn(kids), Create(chord_g), Create(chord_e))
        gp_dot = Dot(ax.c2p(pp, g2(pp)), color=GREEN, radius=0.08)
        gm_dot = Dot(ax.c2p(pp, 0.5 * g2(c1) + 0.5 * g2(c2)), color=YELLOW, radius=0.08)
        gain = Line(gp_dot.get_center(), gm_dot.get_center(), color=YELLOW, stroke_width=5)
        self.play(FadeIn(gp_dot), FadeIn(gm_dot), Create(gain))
        txt = VGroup(
            safe_text("padre $p$ = 0.2 → hijos 0 y 0.4", size=20, color=INK, weight=BOLD),
            safe_text("Gini: cuerda bajo la curva → ganancia", size=20, color=GREEN, weight=BOLD),
            safe_text("error: cuerda sobre la recta → ganancia 0", size=20, color=RED, weight=BOLD),
            safe_text("la curvatura estricta hace la diferencia", size=19, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([4.0, -1.0, 0])
        self.play(LaggedStart(*[FadeIn(t) for t in txt], lag_ratio=0.35))

    # ------------------------------------------------------------------ 29
    def dome(self) -> None:
        self.beat("29")
        head = self.start("Tres clases", "La cúpula de la impureza", TEAL)
        st = Stage3D((0, 1), (0, 1), (0, 0.72), origin=(2.6, -1.2, 0), wx=4.6, wy=3.8, zh=2.3)
        az = ValueTracker(-0.35)
        EL3 = 0.62
        mix = ValueTracker(0.0)
        e_scale = (2 / 3) / log2(3)

        def f(p1, p2):
            k = mix.get_value()
            return (1 - k) * D.gini3(p1, p2) + k * e_scale * D.entropy3(p1, p2)

        def corners(a):
            A, B, C = st.simplex_corners()
            tri = Polygon(*[st.p(x, y, 0, a, EL3) for x, y in (A, B, C)], stroke_color=GRID,
                          stroke_width=2, fill_color=PANEL, fill_opacity=0.6)
            labs = VGroup(*[safe_text(t, size=18, color=c, weight=BOLD).next_to(
                st.p(x, y, 0, a, EL3), d, buff=0.12)
                for (x, y), t, c, d in ((A, "clase 1", BLUE, DL), (B, "clase 2", ORANGE, DR),
                                        (C, "clase 3", PINK, UP))]).set_z_index(50)
            return VGroup(tri, labs)

        def scene(n=12):
            a = az.get_value()
            return VGroup(corners(a), st.simplex(f, a, EL3, TEAL, n=n))

        floor = corners(az.get_value())
        self.play(FadeIn(floor))
        lift = ValueTracker(0.0)
        rising = always_redraw(lambda: VGroup(corners(az.get_value()), st.simplex(
            lambda p1, p2: lift.get_value() * D.gini3(p1, p2), az.get_value(), EL3, TEAL, n=12)))
        self.remove(floor)
        self.add(rising)
        self.play(lift.animate.set_value(1.0), run_time=2.0)
        rising.clear_updaters()
        self.remove(rising)
        view = always_redraw(scene)
        self.add(view)
        g_f = tex(r"G = 1 - p_1^2 - p_2^2 - p_3^2", size=30, color=TEAL).move_to([-4.3, 1.5, 0])
        g_m = safe_text("máximo 2/3 en el centro", size=19, color=MUTED).next_to(g_f, DOWN, buff=0.12)
        self.play(FadeIn(g_f), FadeIn(g_m))
        self.play(az.animate.set_value(-1.0), run_time=3.0)
        e_f = tex(r"D = -\sum_k p_k \log_2 p_k", size=30, color=PINK).move_to([-4.3, -0.2, 0])
        e_m = safe_text("máximo $\\log_2 3$ = 1.58 bits", size=19, color=MUTED).next_to(e_f, DOWN,
                                                                                       buff=0.12)
        e_s = safe_text("(altura reescalada para comparar)", size=16, color=MUTED).next_to(
            e_m, DOWN, buff=0.08)
        self.play(FadeIn(e_f), FadeIn(e_m), FadeIn(e_s), mix.animate.set_value(1.0), run_time=2.0)
        self.play(az.animate.set_value(-0.55), mix.animate.set_value(0.0), run_time=2.5)
        view.clear_updaters()
        self.remove(view)
        self.add(scene(n=22))
        edge = safe_text("(½, ½, 0): punto medio de un borde", size=18, color=YELLOW
                         ).move_to([-4.0, -1.9, 0])
        self.play(FadeIn(edge))

    # ------------------------------------------------------------------ 30
    def same_class(self) -> None:
        self.beat("30")
        self.start("Hojas «No | No»", "Cortes que no cambian la clase", ORANGE)
        unit = 0.32
        parent = node_bar(D.SAME_PARENT, unit=unit, h=0.5, size=19).move_to([0, 1.5, 0])
        plab = safe_text("8 No · 2 Sí → predice No", size=20, color=MUTED).next_to(parent, UP,
                                                                                 buff=0.12)
        kids = VGroup(*[node_bar(c, unit=unit, h=0.5, size=19) for c in D.SAME_SPLIT]
                      ).arrange(RIGHT, buff=1.4).move_to([0, -0.2, 0])
        arrs = VGroup(*[Arrow(parent.get_bottom(), k.get_top(), buff=0.12, color=GRID,
                              stroke_width=3) for k in kids])
        votes = VGroup(*[safe_text("No", size=24, color=BLUE, weight=BOLD).next_to(k, DOWN, buff=0.15)
                         for k in kids])
        self.play(FadeIn(parent), FadeIn(plab))
        self.play(*[GrowArrow(a) for a in arrs], ReplacementTransform(parent.copy(), kids))
        self.play(FadeIn(votes))
        e0, e1 = D.miscls(D.SAME_PARENT), D.weighted(D.SAME_SPLIT, D.miscls)
        g0, g1 = D.gini(D.SAME_PARENT), D.weighted(D.SAME_SPLIT, D.gini)
        tabl = VGroup(
            safe_text(f"error: {e0:.2f} → {e1:.2f}   (sin cambio)", size=24, color=RED, weight=BOLD),
            safe_text(f"Gini: {g0:.2f} → {g1:.2f}   (baja)", size=24, color=GREEN, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([0, -1.7, 0])
        self.play(FadeIn(tabl[0]))
        self.play(FadeIn(tabl[1]))
        tags = VGroup(safe_text("No seguro", size=18, color=GREEN).next_to(votes[0], DOWN, buff=0.08),
                      safe_text("No dudoso", size=18, color=YELLOW).next_to(votes[1], DOWN,
                                                                            buff=0.08))
        self.play(FadeIn(tags))

    # ------------------------------------------------------------------ 31
    def tree_vs_linear(self) -> None:
        self.beat("31")
        self.start("¿Árbol o modelo lineal?", "Depende de la forma del problema", YELLOW)
        panels = VGroup()
        acc = VGroup()
        for row, (kind, yc) in enumerate((("lineal", 0.9), ("caja", -1.75))):
            W = D.WORLDS[kind]
            b, w1, w2 = W["w"]
            for col, xc in enumerate((-1.3, 1.4)):
                fld = Field((-2, 2), (-2, 2), width=2.4, height=2.4, center=(xc, yc, 0),
                            xlabel=None, ylabel=None)
                if col == 0:
                    pred = lambda Z, b=b, w1=w1, w2=w2: (b + w1 * Z[:, 0] + w2 * Z[:, 1] > 0)
                    (p0, p1) = clip_line((b, w1, w2))
                    bound = Line(fld.p(*p0), fld.p(*p1), color=YELLOW, stroke_width=4)
                else:
                    pred = lambda Z, t=W["tree"]: D.predict(t, Z) > 0.5
                    bound = tree_edges(fld, W["tree"])
                shade = grid_shade(fld, pred, n=20)
                pts = fld.class_dots(W["X"], W["y"], r=0.04)
                panels.add(VGroup(fld, shade, pts, bound))
            lin_win = W["acc_lin"] > W["acc_tree"]
            acc.add(VGroup(
                safe_text(f"logística: {100 * W['acc_lin']:.1f} %", size=22,
                          color=BLUE if lin_win else MUTED, weight=BOLD),
                safe_text(f"árbol: {100 * W['acc_tree']:.1f} %", size=22,
                          color=MUTED if lin_win else ORANGE, weight=BOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([4.6, yc, 0]))
        heads = VGroup(safe_text("logística", size=21, color=BLUE, weight=BOLD).move_to([-1.3, 2.3, 0]),
                       safe_text("árbol", size=21, color=ORANGE, weight=BOLD).move_to([1.4, 2.3, 0]))
        rows = VGroup(safe_text("verdad: recta", size=21, color=INK, weight=BOLD).move_to([-4.8, 0.9, 0]),
                      safe_text("verdad: caja", size=21, color=INK, weight=BOLD).move_to([-4.8, -1.75, 0]))
        self.play(FadeIn(heads), FadeIn(rows[0]))
        self.play(FadeIn(panels[0][0]), FadeIn(panels[0][2]), FadeIn(panels[1][0]),
                  FadeIn(panels[1][2]))
        self.play(FadeIn(panels[0][1]), Create(panels[0][3]), FadeIn(panels[1][1]),
                  Create(panels[1][3]))
        self.play(FadeIn(acc[0]))
        self.play(FadeIn(rows[1]), FadeIn(panels[2][0]), FadeIn(panels[2][2]),
                  FadeIn(panels[3][0]), FadeIn(panels[3][2]))
        self.play(FadeIn(panels[2][1]), Create(panels[2][3]), FadeIn(panels[3][1]),
                  Create(panels[3][3]))
        self.play(FadeIn(acc[1]))
        note = safe_text("aciertos en 4000 datos nuevos", size=17, color=MUTED).move_to([4.6, -0.42, 0])
        self.play(FadeIn(note))

    # ------------------------------------------------------------------ 32
    def pros_cons(self) -> None:
        self.beat("32")
        self.start("Balance", "Ventajas, desventajas e inestabilidad", RED)
        pros = VGroup(safe_text("Ventajas", size=24, color=GREEN, weight=BOLD),
                      safe_text("+ fáciles de interpretar", size=20),
                      safe_text("+ capturan interacciones", size=20),
                      safe_text("+ aceptan variables cualitativas", size=20))
        cons = VGroup(safe_text("Desventajas", size=24, color=RED, weight=BOLD),
                      safe_text("− superficie no suave", size=20),
                      safe_text("− les cuesta lo aditivo", size=20),
                      safe_text("− inestables: alta varianza", size=20, color=RED, weight=BOLD))
        for g in (pros, cons):
            g.arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        VGroup(pros, cons).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([-4.4, -0.3, 0])
        self.play(FadeIn(pros, shift=RIGHT * 0.1))
        self.play(FadeIn(cons, shift=RIGHT * 0.1))
        boxes = VGroup()
        for k, (idx, t) in enumerate(D.BOOT3):
            fld = Field(D.YEARS_RANGE, D.HITS_RANGE, width=2.6, height=2.6,
                        center=(-0.9 + k * 2.95, 0.55, 0), xlabel=None, ylabel=None)
            regs = VGroup(*[fld.rect(x0, x1, y0, y1, salary_color(v), 0.6, stroke=1).set_stroke(
                INK, 1, 0.7) for x0, x1, y0, y1, v in D.boxes(t, D.BOX)])
            lab = safe_text(f"muestra {k + 1}", size=18, color=MUTED).next_to(fld, UP, buff=0.08)
            rules = VGroup(*[safe_text(f"{'años' if n.feature == 0 else 'hits'} ≤ {n.threshold:g}",
                                       size=15, color=INK) for n in D.internal(t)]
                           ).arrange(DOWN, buff=0.04).next_to(fld, DOWN, buff=0.12)
            boxes.add(VGroup(fld, regs, lab, rules))
        for b in boxes:
            self.play(FadeIn(b[0]), FadeIn(b[2]), FadeIn(b[1]), FadeIn(b[3]), run_time=0.7)
        moral = safe_text("datos casi iguales → árboles distintos", size=22, color=YELLOW,
                          weight=BOLD).move_to([2.0, -2.75, 0])
        self.play(FadeIn(moral))

    def act_classify(self) -> None:
        self.class_tree()
        self.why_not_error()
        self.three_curves()
        self.dome()
        self.same_class()
        self.tree_vs_linear()
        self.pros_cons()
