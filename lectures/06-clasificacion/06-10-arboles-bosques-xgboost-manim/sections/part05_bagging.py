"""Acto 5 · Bootstrap y bagging (estados 36–44).

Histogramas de promedios que se angostan → promediar modelos → la urna del
bootstrap → fracción fuera de la bolsa → tres árboles bootstrap en 3D → la
superficie promedio se suaviza → votación → error fuera de la bolsa →
importancia de variables.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections import data as D
from sections.part01_regions import AZ, EL, player_field, player_stage, stage_axes, tree_fn
from sections.surface import Stage3D
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, RED,
                            TEAL, YELLOW, card, pill, safe_text, tex)
from sections.widgets import Field, TreeView, salary_color


def bag_fn(B):
    return lambda a, h: D.bag_predict(D.PLAYER_BAG, np.column_stack([a, h]), B)


class BaggingSection:
    # ------------------------------------------------------------------ 36
    def variance_of_mean(self) -> None:
        self.beat("36")
        self.start("Idea estadística", "Promediar reduce la varianza", GREEN)
        ax = Axes(x_range=[-3, 3, 1], y_range=[0, 1.7, 0.5], x_length=7.4, y_length=4.0, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([-2.0, -0.5, 0])
        labs = VGroup(*[safe_text(f"{v}", size=14, color=MUTED).next_to(ax.c2p(v, 0), DOWN, buff=0.06)
                        for v in (-2, -1, 0, 1, 2)],
                      safe_text("valor del promedio", size=17, color=MUTED).next_to(ax, DOWN,
                                                                                    buff=0.3))
        bins = np.linspace(-3, 3, 41)

        def hist(n, col):
            m = D.mean_sampling(n)
            h, _ = np.histogram(m, bins=bins, density=True)
            g = VGroup()
            for k, v in enumerate(h):
                a, b = ax.c2p(bins[k], 0), ax.c2p(bins[k + 1], min(v, 1.7))
                g.add(Rectangle(width=b[0] - a[0], height=max(b[1] - a[1], 1e-3), stroke_width=0.6,
                                stroke_color=BG_C, fill_color=col, fill_opacity=0.8
                                ).move_to([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 0]))
            return g, float(np.var(m))

        formula = tex(r"\mathrm{Var}(\bar{x}) = \frac{\sigma^2}{n}", size=44).move_to([4.3, 1.4, 0])
        self.play(Create(ax), FadeIn(labs), Write(formula))
        h1, v1 = hist(1, BLUE)
        txt = safe_text(f"$n$ = 1 · varianza {v1:.3f}", size=24, color=BLUE, weight=BOLD
                        ).move_to([4.3, 0.0, 0])
        self.play(LaggedStart(*[GrowFromEdge(r, DOWN) for r in h1], lag_ratio=0.02), FadeIn(txt))
        for n, col in ((4, TEAL), (16, GREEN)):
            h2, v2 = hist(n, col)
            t2 = safe_text(f"$n$ = {n} · varianza {v2:.3f}", size=24, color=col, weight=BOLD
                           ).move_to(txt)
            self.play(Transform(h1, h2), Transform(txt, t2), run_time=1.4)
        note = safe_text("mismo centro, menos dispersión", size=22, color=YELLOW, weight=BOLD
                         ).move_to([4.3, -1.0, 0])
        reps = safe_text("4000 repeticiones, σ² = 1", size=17, color=MUTED).next_to(note, DOWN,
                                                                                  buff=0.15)
        self.play(FadeIn(note), FadeIn(reps))

    # ------------------------------------------------------------------ 37
    def average_models(self) -> None:
        self.beat("37")
        self.start("Promediar modelos", "Muchos conjuntos de entrenamiento", GREEN)

        def dataset(lbl, col):
            c = VGroup(*[Rectangle(width=1.0, height=0.16, stroke_color=col, stroke_width=1.5,
                                   fill_color=col, fill_opacity=0.15 + 0.1 * (k % 2))
                         for k in range(5)]).arrange(DOWN, buff=0.02)
            return VGroup(c, safe_text(lbl, size=17, color=col).next_to(c, UP, buff=0.08))

        sets = VGroup(*[dataset(f"datos {k}", c) for k, c in ((1, BLUE), (2, TEAL), ("B", PINK))])
        sets.arrange(RIGHT, buff=1.0).move_to([-2.6, 1.3, 0])
        dots = safe_text("…", size=30, color=MUTED).move_to((sets[1].get_center() + sets[2].get_center()) / 2)
        models = VGroup(*[tex(rf"\hat f^{{{k}}}(x)", size=32, color=c).next_to(s, DOWN, buff=0.8)
                          for k, c, s in (("1", BLUE, sets[0]), ("2", TEAL, sets[1]),
                                          ("B", PINK, sets[2]))])
        arrows = VGroup(*[Arrow(s.get_bottom(), m.get_top(), buff=0.1, color=GRID, stroke_width=3)
                          for s, m in zip(sets, models)])
        avg = tex(r"\hat f_{\mathrm{avg}}(x) = \frac{1}{B}\sum_{b=1}^{B}\hat f^{\,b}(x)", size=36,
                  color=YELLOW).move_to([-2.6, -2.0, 0])
        conv = VGroup(*[Arrow(m.get_bottom(), avg.get_top(), buff=0.12, color=YELLOW, stroke_width=2.5)
                        for m in models])
        self.play(LaggedStart(*[FadeIn(s, shift=DOWN * 0.1) for s in sets], lag_ratio=0.3),
                  FadeIn(dots))
        self.play(*[GrowArrow(a) for a in arrows], LaggedStart(*[Write(m) for m in models],
                                                               lag_ratio=0.3))
        self.play(*[GrowArrow(a) for a in conv], Write(avg))
        prob = VGroup(safe_text("Problema:", size=26, color=RED, weight=BOLD),
                      safe_text("sólo tenemos UN", size=24, weight=BOLD),
                      safe_text("conjunto de datos", size=24, weight=BOLD),
                      safe_text("¿cómo fabricar muchos?", size=22, color=YELLOW, weight=BOLD)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([4.2, 0.0, 0])
        cross = VGroup(*[Cross(s, stroke_color=RED, stroke_width=5) for s in sets[1:]])
        self.play(Create(cross), FadeIn(prob))

    # ------------------------------------------------------------------ 38–39
    def bootstrap(self) -> None:
        self.beat("38")
        head = self.start("Bootstrap", "Muestrear con reemplazo", PINK)
        urn = RoundedRectangle(corner_radius=0.4, width=4.4, height=2.6, stroke_color=GRID,
                               stroke_width=3, fill_color=PANEL, fill_opacity=0.7).move_to([-3.8, 0.4, 0])
        cols = dict(zip(D.URN, [BLUE, ORANGE, GREEN, PINK, TEAL, PURPLE, YELLOW, RED]))

        def token(ch):
            c = Circle(radius=0.3, color=cols[ch], fill_opacity=0.3, stroke_width=3)
            return VGroup(c, safe_text(ch, size=24, weight=BOLD, color=INK).move_to(c))

        toks = VGroup(*[token(ch) for ch in D.URN]).arrange_in_grid(2, 4, buff=0.3).move_to(urn)
        ul = safe_text("los 8 ejemplos", size=18, color=MUTED).next_to(urn, UP, buff=0.12)
        self.play(FadeIn(urn), FadeIn(toks), FadeIn(ul))
        slots = VGroup(*[Square(0.7, stroke_color=GRID, stroke_width=2) for _ in range(8)]
                       ).arrange(RIGHT, buff=0.12).move_to([2.6, 1.4, 0])
        sl = safe_text("muestra bootstrap (8 sorteos)", size=18, color=MUTED).next_to(slots, UP,
                                                                                    buff=0.12)
        self.play(Create(slots), FadeIn(sl))
        drawn = VGroup()
        for k, ch in enumerate(D.BOOT_DRAW):
            src = toks[D.URN.index(ch)]
            cp = src.copy()
            self.play(Indicate(src, color=YELLOW, scale_factor=1.2), run_time=0.3)
            self.play(cp.animate.move_to(slots[k]), run_time=0.45)
            drawn.add(cp)
        reps = [ch for ch in set(D.BOOT_DRAW) if D.BOOT_DRAW.count(ch) > 1]
        rep_t = safe_text("repetidos: " + ", ".join(sorted(reps)), size=22, color=YELLOW,
                          weight=BOLD).move_to([2.6, 0.2, 0])
        self.play(*[Indicate(d, color=YELLOW) for d, ch in zip(drawn, D.BOOT_DRAW) if ch in reps],
                  FadeIn(rep_t))
        oob = [toks[D.URN.index(ch)] for ch in D.BOOT_OOB]
        rings = VGroup(*[DashedVMobject(Circle(radius=0.4, color=RED, stroke_width=3)).move_to(t)
                         for t in oob])
        oob_t = safe_text("fuera de la bolsa: " + ", ".join(D.BOOT_OOB), size=22, color=RED,
                          weight=BOLD).move_to([2.6, -0.45, 0])
        self.play(Create(rings), FadeIn(oob_t))
        same = safe_text("mismo tamaño, con repeticiones y huecos", size=20, color=MUTED
                         ).move_to([2.6, -1.1, 0])
        self.play(FadeIn(same))

        # -------------------------------------------------------------- 39
        self.beat("39")
        self.swap_heading(head, "Bootstrap", "¿Cuántos quedan fuera?", PINK)
        self.play(FadeOut(VGroup(urn, toks, ul, slots, sl, drawn, rep_t, rings, oob_t, same)))
        ax = Axes(x_range=[1, 50, 10], y_range=[0, 0.5, 0.1], x_length=6.8, y_length=3.8, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([-2.2, -0.6, 0])
        labs = VGroup(safe_text("$n$ (tamaño de los datos)", size=17, color=MUTED).next_to(ax, DOWN,
                                                                                         buff=0.3),
                      *[safe_text(f"{v}", size=14, color=MUTED).next_to(ax.c2p(v, 0), DOWN, buff=0.06)
                        for v in (10, 20, 30, 40, 50)],
                      *[safe_text(f"{v:g}", size=14, color=MUTED).next_to(ax.c2p(1, v), LEFT,
                                                                         buff=0.06)
                        for v in (0.1, 0.2, 0.3, 0.4)])
        lim = DashedLine(ax.c2p(1, np.exp(-1)), ax.c2p(50, np.exp(-1)), color=YELLOW, stroke_width=2)
        lim_l = tex(r"e^{-1} = 0.368", size=26, color=YELLOW).next_to(lim, UP, buff=0.08).align_to(
            lim, RIGHT)
        f = tex(r"\Pr(\text{no sale}) = \left(1 - \frac{1}{n}\right)^{n}", size=36).move_to([4.2, 1.3, 0])
        self.play(Create(ax), FadeIn(labs), Write(f))
        pts = [ax.c2p(n, D.oob_fraction(n)) for n in range(2, 51)]
        curve = VMobject(stroke_color=PINK, stroke_width=4).set_points_as_corners(pts)
        self.play(Create(curve), run_time=2.0)
        self.play(Create(lim), FadeIn(lim_l))
        marks = VGroup()
        for n in (8, 40):
            d = Dot(ax.c2p(n, D.oob_fraction(n)), color=INK, radius=0.07)
            t = safe_text(f"$n$ = {n}: {D.oob_fraction(n):.3f}", size=18, color=INK).next_to(
                d, DOWN, buff=0.35)
            marks.add(VGroup(d, t))
        self.play(FadeIn(marks))
        third = VGroup(safe_text("cada árbol deja fuera", size=22, weight=BOLD),
                       safe_text("≈ un tercio de los datos", size=22, weight=BOLD),
                       safe_text("→ validación gratis", size=22, color=GREEN, weight=BOLD)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([4.2, -0.6, 0])
        self.play(FadeIn(third))

    # ------------------------------------------------------------------ 40–41
    def bagging(self) -> None:
        self.beat("40")
        head = self.start("Bagging", "Bootstrap + agregación", GREEN)
        f = tex(r"\hat f_{\mathrm{bag}}(x) = \frac{1}{B}\sum_{b=1}^{B}\hat f^{\,*b}(x)", size=38
                ).move_to([0, 1.75, 0])
        nopr = safe_text("árboles profundos, sin podar: poco sesgo, mucha varianza", size=20,
                         color=MUTED).next_to(f, DOWN, buff=0.15)
        self.play(Write(f), FadeIn(nopr))
        az, el = -0.78, 0.6
        trio = VGroup()
        for k in range(3):
            st = Stage3D(D.YEARS_RANGE, D.HITS_RANGE, (4.4, 7.2), origin=(-4.4 + 4.4 * k, -1.9, 0),
                         wx=2.7, wy=2.7, zh=1.7)
            t = D.PLAYER_BAG[k][0]
            bx = sorted({n.threshold for n in D.internal(t) if n.feature == 0})
            by = sorted({n.threshold for n in D.internal(t) if n.feature == 1})
            surf = st.steps(tree_fn(t), az, el, [BLUE, TEAL, PINK][k], n=14, breaks_x=bx, breaks_y=by,
                            edges=False)
            lab = safe_text(f"árbol {k + 1} · {len(D.leaves(t))} hojas", size=18, color=MUTED
                            ).move_to([-4.4 + 4.4 * k, -3.05, 0])
            trio.add(VGroup(st.floor(az, el), surf, lab))
        for g in trio:
            self.play(FadeIn(g, shift=UP * 0.15), run_time=0.8)

        # -------------------------------------------------------------- 41
        self.beat("41")
        self.swap_heading(head, "Bagging", "La superficie se suaviza", GREEN)
        self.play(FadeOut(trio), FadeOut(f), FadeOut(nopr))
        st = player_stage(origin=(2.4, -1.4, 0), wx=4.6, wy=4.6, zh=2.5)
        fl, ax = st.floor(AZ, EL), stage_axes(st, AZ, EL)
        self.play(FadeIn(fl), FadeIn(ax))
        prev = None
        rows = VGroup()
        for i, B in enumerate((1, 2, 5, 25, 100)):
            surf = st.steps(bag_fn(B), AZ, EL, GREEN, n=30, edges=False)
            lab = safe_text(f"$B$ = {B}", size=30, color=GREEN, weight=BOLD).move_to([-4.4, 1.6, 0])
            row = safe_text(f"$B$ = {B}: error {D.MSE_BAG[B]:.3f}", size=21, color=INK
                            ).move_to([-4.4, 0.6 - 0.45 * i, 0])
            if prev is None:
                self.play(FadeIn(surf), FadeIn(lab), FadeIn(row))
                cur_lab = lab
            else:
                self.play(ReplacementTransform(prev, surf), Transform(cur_lab, lab), FadeIn(row),
                          run_time=1.3)
            rows.add(row)
            prev = surf
        one = safe_text(f"árbol completo: {D.MSE_ONE_FULL:.3f}", size=21, color=RED,
                        weight=BOLD).move_to([-4.4, -1.85, 0])
        floor_n = safe_text(f"ruido: {D.NOISE ** 2:.3f}", size=18, color=MUTED).next_to(one, DOWN,
                                                                                      buff=0.12)
        self.play(FadeIn(one), FadeIn(floor_n))
        for r in rows:
            r.align_to(one, LEFT)

    # ------------------------------------------------------------------ 42
    def voting(self) -> None:
        self.beat("42")
        self.start("Clasificación", "Votar en lugar de promediar", ORANGE)
        inst = Square(0.3).rotate(PI / 4).set_stroke(YELLOW, 3).set_fill(YELLOW, 1).move_to([0, 2.0, 0])
        il = safe_text("ejemplo nuevo", size=18, color=YELLOW).next_to(inst, RIGHT, buff=0.15)
        self.play(FadeIn(inst), FadeIn(il))
        votes = ["A", "B", "B", "A", "B"]
        trees = VGroup()
        x_new = np.array(D.NEW_PLAYER)
        for k in range(5):
            t = D.PLAYER_BAG[k][0]
            t5 = D.prune_at(t, 0.15)
            tv = TreeView(t5, width=2.0, height=1.5, top=(-5.0 + 2.5 * k, 0.9, 0), labels=False,
                          dot_r=0.05)
            trees.add(tv)
        arrows = VGroup(*[Arrow(inst.get_bottom(), tv.get_top(), buff=0.1, color=GRID, stroke_width=2)
                          for tv in trees])
        self.play(*[GrowArrow(a) for a in arrows], LaggedStart(*[FadeIn(t) for t in trees],
                                                               lag_ratio=0.15))
        outs = VGroup()
        for tv, v in zip(trees, votes):
            path = tv.path_to(x_new)
            anims = [tv.edges[id(n)].animate.set_color(YELLOW).set_stroke(width=4) for n in path[1:]]
            col = BLUE if v == "A" else ORANGE
            lab = safe_text(f"clase {v}", size=21, color=col, weight=BOLD).next_to(tv, DOWN, buff=0.2)
            outs.add(lab)
            self.play(*anims, FadeIn(lab), run_time=0.5)
        tally = VGroup(
            VGroup(safe_text("A", size=22, color=BLUE, weight=BOLD),
                   Rectangle(width=2 * 0.6, height=0.3, fill_color=BLUE, fill_opacity=0.8,
                             stroke_width=0)).arrange(RIGHT, buff=0.2),
            VGroup(safe_text("B", size=22, color=ORANGE, weight=BOLD),
                   Rectangle(width=3 * 0.6, height=0.3, fill_color=ORANGE, fill_opacity=0.8,
                             stroke_width=0)).arrange(RIGHT, buff=0.2),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([-1.6, -1.95, 0])
        for row in tally:
            row[1].align_to(tally[0][1], LEFT)
        final = safe_text("mayoría → clase B", size=28, color=ORANGE, weight=BOLD).move_to([2.6, -1.95, 0])
        self.play(FadeIn(tally))
        self.play(FadeIn(final, scale=1.2))
        alt = safe_text("alternativa: promediar las probabilidades de cada árbol", size=18,
                        color=MUTED).move_to([0, -2.85, 0])
        self.play(FadeIn(alt))

    # ------------------------------------------------------------------ 43
    def oob(self) -> None:
        self.beat("43")
        self.start("Fuera de la bolsa", "Validación sin apartar datos", PINK)
        fld = player_field(center=(-3.6, -0.5, 0), width=5.0, height=4.2)
        dots = fld.salary_dots(D.PX, D.PY, r=0.08)
        self.play(FadeIn(fld), FadeIn(dots))
        i = D.OOB_PLAYER
        ring = Circle(radius=0.2, color=YELLOW, stroke_width=4).move_to(dots[i])
        info = safe_text(f"jugador {i}: {D.PX[i][0]:g} años, {D.PX[i][1]:g} hits, $y$ = {D.PY[i]:.2f}",
                         size=20, color=YELLOW, weight=BOLD).move_to([2.8, 2.05, 0])
        self.play(Create(ring), FadeIn(info))
        cells = VGroup(*[Square(0.25, stroke_width=1.2, stroke_color=GRID, fill_color=PANEL,
                                fill_opacity=1) for _ in range(len(D.PLAYER_BAG))]
                       ).arrange_in_grid(10, 10, buff=0.05).move_to([2.8, 0.3, 0])
        cl = safe_text("100 árboles del bagging", size=17, color=MUTED).next_to(cells, DOWN, buff=0.1)
        self.play(FadeIn(cells), FadeIn(cl))
        out = [k for k, (t, used) in enumerate(D.PLAYER_BAG) if i not in used]
        self.play(LaggedStart(*[cells[k].animate.set_fill(GREEN, 0.9) for k in out], lag_ratio=0.02),
                  run_time=1.6)
        preds = D.oob_prediction(i)
        res = VGroup(
            safe_text(f"{len(out)} árboles no lo vieron", size=21, color=GREEN, weight=BOLD),
            safe_text(f"su promedio: {np.mean(preds):.3f}  (real {D.PY[i]:.2f})", size=21, color=INK),
            safe_text(f"error OOB de los 40: {D.OOB_MSE:.3f}", size=21, color=PINK, weight=BOLD),
            safe_text(f"(prueba con 100 árboles: {D.MSE_BAG[100]:.3f})", size=18, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([2.8, -2.45, 0])
        for r in res:
            self.play(FadeIn(r), run_time=0.5)

    # ------------------------------------------------------------------ 44
    def importance(self) -> None:
        self.beat("44")
        self.start("Interpretar un ensamble", "Importancia de las variables", ORANGE)
        order = np.argsort(-D.IMPORTANCE)
        rows = VGroup()
        for r, j in enumerate(order):
            name = safe_text(D.STATS[j], size=20, color=INK).move_to([-3.4, 1.6 - 0.48 * r, 0],
                                                                     aligned_edge=RIGHT)
            rows.add(name)
        x0 = -3.1
        self.play(FadeIn(rows))
        bars = VGroup()
        vals = VGroup()
        for r, j in enumerate(order):
            w = 6.2 * D.IMPORTANCE[j] / 100
            col = ORANGE if j in (0, 1, 2, 3, 4) else GRID
            bar = Rectangle(width=max(w, 0.02), height=0.32, stroke_width=0, fill_color=col,
                            fill_opacity=0.85).move_to([x0 + max(w, 0.02) / 2, 1.6 - 0.48 * r, 0])
            bars.add(bar)
            vals.add(safe_text(f"{D.IMPORTANCE[j]:.0f}", size=17, color=MUTED).next_to(bar, RIGHT,
                                                                                    buff=0.1))
        self.play(LaggedStart(*[GrowFromEdge(b, LEFT) for b in bars], lag_ratio=0.12), run_time=2.2)
        self.play(FadeIn(vals))
        how = VGroup(safe_text("suma, en todos los árboles,", size=19, color=MUTED),
                     safe_text("de la caída del RSS en cada", size=19, color=MUTED),
                     safe_text("corte que usa la variable", size=19, color=MUTED),
                     safe_text("ojo: uso, no causalidad", size=19, color=YELLOW, weight=BOLD)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([4.6, -1.6, 0])
        self.play(FadeIn(how))

    def act_bagging(self) -> None:
        self.variance_of_mean()
        self.average_models()
        self.bootstrap()
        self.bagging()
        self.voting()
        self.oob()
        self.importance()


BG_C = "#14191B"
