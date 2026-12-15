"""Acto 2 · Cómo se construye un árbol (estados 11–19).

RSS por cajas (residuos que se encogen) → explosión combinatoria (particiones
de tres puntos y números de Bell) → barrido voraz en años y en hits con la
curva de RSS → recursión en la región derecha → particiones imposibles (el
molinete) → árbol sin freno: rascacielos en 3D → criterios de paro → la miopía
de detenerse temprano con un XOR.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections import data as D
from sections.part01_regions import AZ, EL, player_field, player_stage, stage_axes, tree_fn
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, RED,
                            TEAL, YELLOW, card, marker, pill, safe_text, tex)
from sections.widgets import Field, TreeView, salary_color, yes_no


def split_rss(f: int, t: float, idx=None) -> float:
    idx = D.ALL if idx is None else idx
    L, R = idx[D.PX[idx, f] <= t], idx[D.PX[idx, f] > t]
    return D.rss(D.PY[L]) + D.rss(D.PY[R])


class GreedySection:
    # ------------------------------------------------------------------ 11
    def rss_objective(self) -> None:
        self.beat("11")
        self.start("El objetivo", "Minimizar el RSS de las cajas", BLUE)
        t3 = D.PLAYER_TREE3
        groups = [l.idx for l in D.leaves(t3)]
        order = np.concatenate([g[np.argsort(D.PY[g])] for g in groups])
        means = {int(i): l.value for l in D.leaves(t3) for i in l.idx}
        gmean = float(D.PY.mean())
        ax = Axes(x_range=[0, 41, 5], y_range=[4.6, 7.2, 0.5], x_length=8.0, y_length=4.2,
                  tips=False, axis_config={"color": GRID, "stroke_width": 2,
                                           "include_ticks": False}).move_to([-2.2, -0.55, 0])
        ylab = VGroup(*[safe_text(f"{v:g}", size=14, color=MUTED).next_to(ax.c2p(0, v), LEFT,
                                                                         buff=0.08)
                        for v in (5, 6, 7)])
        cap = safe_text("jugadores, agrupados por región", size=17, color=MUTED).next_to(
            ax, DOWN, buff=0.15)
        ytitle = safe_text("log salario", size=17, color=MUTED).next_to(ax, UP, buff=0.05).align_to(
            ax, LEFT)
        k = ValueTracker(0.0)
        xs = {int(i): j + 1 for j, i in enumerate(order)}
        dots = VGroup(*[Dot(ax.c2p(xs[int(i)], D.PY[i]), radius=0.07, color=salary_color(D.PY[i]))
                        for i in order]).set_z_index(10)

        def pred(i):
            return (1 - k.get_value()) * gmean + k.get_value() * means[int(i)]

        def resid():
            g = VGroup()
            for i in order:
                g.add(Line(ax.c2p(xs[int(i)], D.PY[i]), ax.c2p(xs[int(i)], pred(i)), color=RED,
                           stroke_width=3))
            return g

        def mean_lines():
            g = VGroup()
            a = 0
            for grp in groups:
                b = a + len(grp)
                v = (1 - k.get_value()) * gmean + k.get_value() * means[int(grp[0])]
                g.add(Line(ax.c2p(a + 0.5, v), ax.c2p(b + 0.5, v), color=YELLOW, stroke_width=4))
                a = b
            return g

        def total():
            return sum((D.PY[i] - pred(i)) ** 2 for i in order)

        res, ml = always_redraw(resid), always_redraw(mean_lines)
        val = always_redraw(lambda: safe_text(f"RSS = {total():.2f}", size=32, color=RED,
                                              weight=BOLD).move_to([4.3, -0.4, 0]))
        seps = VGroup()
        a = 0
        for grp, name in zip(groups[:-1], ("$R_1$", "$R_2$")):
            a += len(grp)
            seps.add(DashedLine(ax.c2p(a + 0.5, 4.6), ax.c2p(a + 0.5, 7.2), color=GRID,
                                stroke_width=2))
        names = VGroup()
        a = 0
        for grp, name in zip(groups, ("$R_1$", "$R_2$", "$R_3$")):
            names.add(safe_text(name, size=22, color=INK).move_to(ax.c2p(a + len(grp) / 2 + 0.5,
                                                                         7.05)))
            a += len(grp)
        formula = tex(r"\mathrm{RSS} = \sum_{j=1}^{J}\ \sum_{i \in R_j} (y_i - \hat{y}_{R_j})^2",
                      size=34).move_to([4.0, 1.3, 0])
        hint = safe_text(r"$\hat y_{R_j}$: media de la caja $j$", size=19, color=MUTED
                         ).next_to(formula, DOWN, buff=0.2)
        self.play(Create(ax), FadeIn(ylab), FadeIn(cap), FadeIn(ytitle))
        self.play(LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.02))
        self.play(Write(formula), FadeIn(hint))
        self.add(res, ml)
        self.play(FadeIn(val))
        one = safe_text("una sola caja: la media de todos", size=19, color=MUTED).move_to(
            [4.3, -1.0, 0])
        self.play(FadeIn(one))
        self.wait(0.4)
        three = safe_text("tres cajas: la media de cada región", size=19, color=MUTED).move_to(
            [4.3, -1.0, 0])
        self.play(FadeIn(seps), FadeIn(names), Transform(one, three))
        self.play(k.animate.set_value(1.0), run_time=2.5)
        for m in (res, ml, val):
            m.clear_updaters()

    # ------------------------------------------------------------------ 12
    def count_partitions(self) -> None:
        self.beat("12")
        self.start("Explosión combinatoria", "¿Por qué no probarlas todas?", RED)
        pos = [np.array([-0.25, 0.22, 0]), np.array([0.25, 0.22, 0]), np.array([0, -0.22, 0])]
        parts = [[[0, 1, 2]], [[0], [1, 2]], [[1], [0, 2]], [[2], [0, 1]], [[0], [1], [2]]]
        cards = VGroup()
        for p in parts:
            c = card(1.5, 1.3)
            pts = VGroup(*[Dot(pos[i], radius=0.09, color=INK) for i in range(3)])
            hulls = VGroup()
            for grp, col in zip(p, (ORANGE, BLUE, GREEN)):
                if len(grp) == 1:
                    hulls.add(Circle(radius=0.2, color=col, stroke_width=3).move_to(pos[grp[0]]))
                else:
                    cen = np.mean([pos[i] for i in grp], axis=0)
                    w = max(np.ptp([pos[i][0] for i in grp]), 0.0) + 0.45
                    h = max(np.ptp([pos[i][1] for i in grp]), 0.0) + 0.45
                    hulls.add(RoundedRectangle(corner_radius=0.2, width=w, height=h, color=col,
                                               stroke_width=3).move_to(cen))
            cards.add(VGroup(c, VGroup(pts, hulls).move_to(c)))
        cards.arrange(RIGHT, buff=0.25).move_to([0, 1.1, 0])
        t3 = safe_text("3 puntos → 5 formas de agruparlos", size=24, color=INK, weight=BOLD
                       ).next_to(cards, DOWN, buff=0.25)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.1) for c in cards], lag_ratio=0.2))
        self.play(FadeIn(t3))
        rows = [("3", "5"), ("5", "52"), ("10", f"{D.bell_number(10):,}".replace(",", " ")),
                ("20", f"{D.bell_number(20) / 1e13:.1f}" + r" $\times 10^{13}$"),
                ("40", f"{D.bell_number(40) / 1e35:.1f}" + r" $\times 10^{35}$")]
        tab = VGroup()
        for n, b in rows:
            tab.add(VGroup(safe_text(f"$n$ = {n}", size=24, color=MUTED),
                           safe_text(b, size=26, color=RED if n == "40" else INK, weight=BOLD)
                           ).arrange(RIGHT, buff=0.6))
        tab.arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([-2.0, -1.65, 0])
        for row in tab:
            row[1].align_to(tab[0][1], LEFT)
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.1) for r in tab], lag_ratio=0.35),
                  run_time=2.2)
        box = VGroup(safe_text("Revisar todas: imposible", size=26, color=RED, weight=BOLD),
                     safe_text("aun limitándonos a cajas", size=20, color=MUTED),
                     safe_text("→ necesitamos un atajo", size=22, color=YELLOW, weight=BOLD)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([3.6, -1.6, 0])
        self.play(FadeIn(box))

    # ------------------------------------------------------------------ 13–15
    def sweep(self) -> None:
        self.beat("13")
        head = self.start("Partición binaria recursiva", "Barrido voraz: años", YELLOW)
        fld = player_field(center=(-3.4, -0.45, 0), width=5.6, height=4.4)
        dots = fld.salary_dots(D.PX, D.PY, r=0.08)
        pax = Axes(x_range=[0, 20, 5], y_range=[0, 20, 5], x_length=5.4, y_length=3.3, tips=False,
                   axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                   ).move_to([3.5, -0.55, 0])
        plabels = VGroup(
            safe_text("corte $s$ en años", size=17, color=MUTED).next_to(pax, DOWN, buff=0.36),
            safe_text("RSS", size=17, color=MUTED).next_to(pax, UP, buff=0.05).align_to(pax, LEFT),
            *[safe_text(f"{v}", size=14, color=MUTED).next_to(pax.c2p(0, v), LEFT, buff=0.06)
              for v in (5, 10, 15)],
            *[safe_text(f"{v}", size=14, color=MUTED).next_to(pax.c2p(v, 0), DOWN, buff=0.06)
              for v in (5, 10, 15)])
        root_line = DashedLine(pax.c2p(0, D.RSS_ROOT), pax.c2p(20, D.RSS_ROOT), color=GRID,
                               stroke_width=2)
        root_lab = safe_text(f"sin cortar: {D.RSS_ROOT:.2f}", size=15, color=MUTED).next_to(
            root_line, UP, buff=0.04).align_to(root_line, RIGHT)
        self.play(FadeIn(fld), FadeIn(dots), Create(pax), FadeIn(plabels), Create(root_line),
                  FadeIn(root_lab))
        t = ValueTracker(1.2)
        grid_t = np.linspace(1.2, 18.8, 160)
        curve_pts = [(s, split_rss(0, s)) for s in grid_t]

        def curve():
            pts = [pax.c2p(s, r) for s, r in curve_pts if s <= t.get_value()]
            if len(pts) < 2:
                return VMobject()
            return VMobject(stroke_color=YELLOW, stroke_width=4).set_points_as_corners(pts)

        line = always_redraw(lambda: fld.vline(t.get_value(), color=YELLOW, width=4))
        shade = always_redraw(lambda: VGroup(
            fld.rect(0, t.get_value(), 0, 240, salary_color(D.PY[D.PX[:, 0] <= t.get_value()].mean())
                     if np.any(D.PX[:, 0] <= t.get_value()) else GRID, 0.28),
            fld.rect(t.get_value(), 20, 0, 240, salary_color(D.PY[D.PX[:, 0] > t.get_value()].mean())
                     if np.any(D.PX[:, 0] > t.get_value()) else GRID, 0.28)))
        cv = always_redraw(curve)
        dot = always_redraw(lambda: Dot(pax.c2p(t.get_value(), split_rss(0, t.get_value())),
                                        radius=0.08, color=YELLOW))
        self.add(shade, line, cv, dot)
        self.bring_to_front(dots)
        self.play(t.animate.set_value(18.8), run_time=4.0, rate_func=linear)
        cv.clear_updaters()
        self.play(t.animate.set_value(D.BEST_YEARS[0]), run_time=1.2)
        for m in (line, shade, dot):
            m.clear_updaters()
        best = safe_text(f"mínimo: $s$ = {D.BEST_YEARS[0]:g}  ·  RSS = {D.BEST_YEARS[1]:.2f}",
                         size=21, color=YELLOW, weight=BOLD).move_to([3.5, 2.45, 0])
        self.play(FadeIn(best), Flash(dot, color=YELLOW))
        cheap = safe_text("ordenar y probar los puntos medios: barato", size=18, color=MUTED
                          ).next_to(best, DOWN, buff=0.1)
        self.play(FadeIn(cheap))

        # -------------------------------------------------------------- 14
        self.beat("14")
        head = self.swap_heading(head, "Partición binaria recursiva", "Barrido voraz: hits", BLUE)
        self.play(FadeOut(VGroup(line, shade, cv, dot, best, cheap)))
        years_curve = cv.copy()
        hax = Axes(x_range=[0, 240, 60], y_range=[0, 20, 5], x_length=5.4, y_length=3.3,
                   tips=False, axis_config={"color": GRID, "stroke_width": 2,
                                            "include_ticks": False}).move_to(pax)
        hl = VGroup(safe_text("corte $s$ en hits", size=17, color=MUTED).next_to(hax, DOWN,
                                                                               buff=0.36),
                    *[safe_text(f"{v}", size=14, color=MUTED).next_to(hax.c2p(v, 0), DOWN,
                                                                     buff=0.06)
                      for v in (60, 120, 180)])
        self.play(FadeOut(plabels[0]), FadeOut(plabels[-3:]), FadeIn(hl))
        u = ValueTracker(25)
        hgrid = np.linspace(25, 222, 160)
        hpts = [(s, split_rss(1, s)) for s in hgrid]

        def hcurve():
            pts = [hax.c2p(s, r) for s, r in hpts if s <= u.get_value()]
            if len(pts) < 2:
                return VMobject()
            return VMobject(stroke_color=BLUE, stroke_width=4).set_points_as_corners(pts)

        hline = always_redraw(lambda: fld.hline(u.get_value(), color=BLUE, width=4))
        hshade = always_redraw(lambda: VGroup(
            fld.rect(0, 20, 0, u.get_value(), salary_color(D.PY[D.PX[:, 1] <= u.get_value()].mean())
                     if np.any(D.PX[:, 1] <= u.get_value()) else GRID, 0.28),
            fld.rect(0, 20, u.get_value(), 240, salary_color(D.PY[D.PX[:, 1] > u.get_value()].mean())
                     if np.any(D.PX[:, 1] > u.get_value()) else GRID, 0.28)))
        hcv = always_redraw(hcurve)
        hdot = always_redraw(lambda: Dot(hax.c2p(u.get_value(), split_rss(1, u.get_value())),
                                         radius=0.08, color=BLUE))
        self.add(hshade, hline, hcv, hdot)
        self.bring_to_front(dots)
        self.play(u.animate.set_value(222), run_time=3.5, rate_func=linear)
        hcv.clear_updaters()
        self.play(u.animate.set_value(D.BEST_HITS[0]), run_time=1.0)
        for m in (hline, hshade, hdot):
            m.clear_updaters()
        cmp = VGroup(
            safe_text(f"años: $s$ = {D.BEST_YEARS[0]:g} → RSS {D.BEST_YEARS[1]:.2f}", size=21,
                      color=YELLOW, weight=BOLD),
            safe_text(f"hits: $s$ = {D.BEST_HITS[0]:g} → RSS {D.BEST_HITS[1]:.2f}", size=21,
                      color=BLUE, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([3.5, 2.3, 0])
        self.play(FadeIn(cmp))
        win = SurroundingRectangle(cmp[0], color=YELLOW, buff=0.08)
        rule = safe_text("se elige variable $j$ y corte $s$ a la vez", size=18, color=MUTED
                         ).next_to(pax, DOWN, buff=0.75)
        self.play(Create(win), FadeIn(rule))
        self.sweep_parts = (fld, dots, head)

        # -------------------------------------------------------------- 15
        self.beat("15")
        head = self.swap_heading(head, "Partición binaria recursiva", "Repetir en cada región",
                                 YELLOW)
        keep = {fld, dots, head, self.branding}
        self.play(*[FadeOut(m) for m in self.mobjects if m not in keep])
        cut1 = fld.vline(D.T_YEARS, color=YELLOW, width=5)
        left_shade = fld.rect(0, D.T_YEARS, 0, 240, salary_color(D.PLAYER_TREE3.left.value), 0.3)
        self.play(Create(cut1), FadeIn(left_shade))
        self.bring_to_front(dots)
        v = ValueTracker(30)
        rgrid = np.linspace(30, 215, 120)
        rpts = [(s, split_rss(1, s, D.RIGHT)) for s in rgrid]
        rax = Axes(x_range=[0, 240, 60], y_range=[0, 6, 2], x_length=5.4, y_length=2.0, tips=False,
                   axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                   ).move_to([3.5, -1.7, 0])
        rl = VGroup(safe_text("corte en hits (sólo veteranos)", size=16, color=MUTED).next_to(
            rax, DOWN, buff=0.1), safe_text("RSS derecho", size=16, color=MUTED).next_to(
            rax, UP, buff=0.04).align_to(rax, LEFT))

        def rcurve():
            pts = [rax.c2p(s, r) for s, r in rpts if s <= v.get_value()]
            if len(pts) < 2:
                return VMobject()
            return VMobject(stroke_color=BLUE, stroke_width=4).set_points_as_corners(pts)

        rline = always_redraw(lambda: fld.hline(v.get_value(), D.T_YEARS, 20, color=BLUE, width=4))
        rcv = always_redraw(rcurve)
        self.play(Create(rax), FadeIn(rl))
        self.add(rline, rcv)
        self.play(v.animate.set_value(215), run_time=2.5, rate_func=linear)
        rcv.clear_updaters()
        th = D.PLAYER_TREE3.right.threshold
        self.play(v.animate.set_value(th), run_time=0.8)
        rline.clear_updaters()
        t3 = D.PLAYER_TREE3
        r2 = fld.rect(D.T_YEARS, 20, 0, th, salary_color(t3.right.left.value), 0.3)
        r3 = fld.rect(D.T_YEARS, 20, th, 240, salary_color(t3.right.right.value), 0.3)
        self.play(FadeIn(r2), FadeIn(r3), rline.animate.set_color(YELLOW))
        self.bring_to_front(dots)
        tv = TreeView(t3, width=3.0, height=1.25, top=(3.5, 2.2, 0), size=17)
        tot = safe_text(f"RSS total: {D.RSS_ROOT:.2f} → {D.BEST_YEARS[1]:.2f} → {D.tree_rss(t3):.2f}",
                        size=19, color=INK, weight=BOLD).move_to([3.5, 0.2, 0])
        self.play(FadeIn(tv), FadeIn(tot))
        greedy = safe_text("voraz: el mejor corte inmediato, sin mirar adelante", size=17,
                           color=YELLOW, weight=BOLD).move_to([3.5, -0.3, 0])
        self.play(FadeIn(greedy))

    # ------------------------------------------------------------------ 16
    def impossible(self) -> None:
        self.beat("16")
        self.start("Límites del método", "Particiones imposibles", RED)
        S = 4.0
        c1 = np.array([-3.4, -0.5, 0])
        c2 = np.array([3.0, -0.5, 0])

        def q(c, x, y):
            return c + np.array([x / 4 * S - S / 2, y / 4 * S - S / 2, 0])

        def rect(c, x0, x1, y0, y1, col):
            a, b = q(c, x0, y0), q(c, x1, y1)
            return Rectangle(width=b[0] - a[0], height=b[1] - a[1], stroke_color=INK,
                             stroke_width=2.5, fill_color=col, fill_opacity=0.25).move_to((a + b) / 2)

        wheel = VGroup(rect(c1, 0, 1, 0, 3, BLUE), rect(c1, 1, 4, 0, 1, ORANGE),
                       rect(c1, 3, 4, 1, 4, GREEN), rect(c1, 0, 3, 3, 4, PINK),
                       rect(c1, 1, 3, 1, 3, TEAL))
        cap1 = safe_text("molinete", size=22, color=MUTED).next_to(wheel, DOWN, buff=0.2)
        self.play(LaggedStart(*[FadeIn(r) for r in wheel], lag_ratio=0.2), FadeIn(cap1))
        tries = [(1, None), (3, None), (None, 1), (None, 3), (2, None)]
        for xv, yv in tries:
            if xv is not None:
                ln = DashedLine(q(c1, xv, 0), q(c1, xv, 4), color=YELLOW, stroke_width=4)
            else:
                ln = DashedLine(q(c1, 0, yv), q(c1, 4, yv), color=YELLOW, stroke_width=4)
            self.play(Create(ln), run_time=0.35)
            self.play(ln.animate.set_color(RED), run_time=0.25)
            self.play(FadeOut(ln), run_time=0.2)
        cross = VGroup(Line(q(c1, 0.2, 0.2), q(c1, 3.8, 3.8)), Line(q(c1, 0.2, 3.8), q(c1, 3.8, 0.2))
                       ).set_stroke(RED, 7, 0.85)
        self.play(Create(cross))
        # partición válida: cortes de lado a lado, recursivos
        frame = Square(S, stroke_color=INK, stroke_width=2.5).move_to(c2)
        self.play(Create(frame))
        cuts = [((1.6, 0), (1.6, 4)), ((0, 2.2), (1.6, 2.2)), ((2.8, 0), (2.8, 4)),
                ((2.8, 2.9), (4, 2.9))]
        for (a, b) in cuts:
            self.play(Create(Line(q(c2, *a), q(c2, *b), color=YELLOW, stroke_width=4)),
                      run_time=0.5)
        cap2 = safe_text("cada corte cruza de lado a lado su región", size=20, color=GREEN,
                         weight=BOLD).next_to(frame, DOWN, buff=0.2)
        self.play(FadeIn(cap2))

    # ------------------------------------------------------------------ 17
    def no_brakes(self) -> None:
        self.beat("17")
        self.start("Sobreajuste", "Un árbol sin freno", RED)
        full = D.PLAYER_FULL
        tv = TreeView(full, width=5.6, height=2.8, top=(-3.4, 1.6, 0), labels=False, dot_r=0.05)
        self.play(Create(tv.edge_group), FadeIn(tv.node_group), run_time=1.6)
        cnt = safe_text(f"{len(D.leaves(full))} hojas", size=24, color=ORANGE, weight=BOLD
                        ).next_to(tv, DOWN, buff=0.25)
        self.play(FadeIn(cnt))
        st = player_stage(origin=(3.2, -1.45, 0), wx=4.2, wy=4.2, zh=2.4)
        bx = sorted({n.threshold for n in D.internal(full) if n.feature == 0})
        by = sorted({n.threshold for n in D.internal(full) if n.feature == 1})
        f = tree_fn(full)
        lift = ValueTracker(0.0)
        fl, ax = st.floor(AZ, EL), stage_axes(st, AZ, EL)
        surf = always_redraw(lambda: st.steps(f, AZ, EL, RED, n=10, breaks_x=bx, breaks_y=by,
                                              lift=lift.get_value(), edges=False))
        self.play(FadeIn(fl), FadeIn(ax))
        self.add(surf)
        self.play(lift.animate.set_value(1.0), run_time=2.2)
        surf.clear_updaters()
        self.remove(surf)
        self.add(st.steps(f, AZ, EL, RED, n=24, breaks_x=bx, breaks_y=by, edges=True))
        t3mse = D.test_mse(D.predict(D.PLAYER_TREE3, D.PXT))
        stats = VGroup(
            safe_text("RSS de entrenamiento: 0", size=21, color=GREEN, weight=BOLD),
            safe_text(f"error en 2000 nuevos: {D.MSE_ONE_FULL:.3f}", size=21, color=RED,
                      weight=BOLD),
            safe_text(f"árbol de 3 hojas: {t3mse:.3f}", size=21, color=ORANGE, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([-3.4, -2.5, 0])
        self.play(LaggedStart(*[FadeIn(s) for s in stats], lag_ratio=0.4))

    # ------------------------------------------------------------------ 18
    def stopping(self) -> None:
        self.beat("18")
        self.start("Controlar el tamaño", "Criterios de paro", ORANGE)
        t = D.tree_with_leaves(9)
        tv = TreeView(t, width=6.0, height=3.4, top=(2.9, 1.7, 0), labels=False, dot_r=0.09)
        self.play(Create(tv.edge_group), FadeIn(tv.node_group))
        crit = [("Pocos ejemplos en el nodo", "min_samples_split", BLUE),
                ("Nodo suficientemente puro", "min_impurity_decrease", GREEN),
                ("Profundidad máxima", "max_depth", ORANGE),
                ("Respuestas idénticas", "nada que separar", PINK)]
        rows = VGroup()
        for i, (a, b, c) in enumerate(crit, 1):
            rows.add(VGroup(safe_text(f"{i}. {a}", size=23, color=c, weight=BOLD),
                            safe_text(b, size=17, color=MUTED, font="Menlo")
                            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([-3.6, -0.4, 0])
        nodes = D.internal(t) + D.leaves(t)

        def lock(node, col):
            p = tv.items[id(node)].get_center()
            body = RoundedRectangle(corner_radius=0.03, width=0.22, height=0.17, color=col,
                                    fill_opacity=1, stroke_width=0)
            arc = Arc(radius=0.07, start_angle=0, angle=PI, color=col, stroke_width=3
                      ).next_to(body, UP, buff=-0.01)
            return VGroup(body, arc).move_to(p + RIGHT * 0.25)

        small = [n for n in nodes if n.n < 6]
        pure = [n for n in nodes if n.impurity < 0.15]
        self.play(FadeIn(rows[0]))
        self.play(LaggedStart(*[FadeIn(lock(n, BLUE)) for n in small], lag_ratio=0.1))
        self.play(FadeIn(rows[1]))
        self.play(LaggedStart(*[FadeIn(lock(n, GREEN)) for n in pure], lag_ratio=0.1))
        self.play(FadeIn(rows[2]))
        dmax = 2
        y = tv.pos[id(t)][1] - (dmax + 0.5) * 3.4 / max(l.depth for l in D.leaves(t))
        cutl = DashedLine([-0.2, y, 0], [6.1, y, 0], color=ORANGE, stroke_width=3)
        below = [tv.items[id(n)] for n in nodes if n.depth > dmax] + \
            [tv.edges[id(n)] for n in nodes if n.depth > dmax]
        self.play(Create(cutl))
        self.play(*[m.animate.set_opacity(0.2) for m in below])
        self.play(FadeIn(rows[3]))
        warn = safe_text("baratos… pero miopes (siguiente estado)", size=20, color=YELLOW,
                         weight=BOLD).move_to([-3.6, -2.75, 0])
        self.play(FadeIn(warn))

    # ------------------------------------------------------------------ 19
    def xor(self) -> None:
        self.beat("19")
        self.start("Detenerse temprano", "La miopía del paro temprano", YELLOW)
        fld = Field((0, 4), (0, 4), width=4.6, height=4.6, center=(-3.2, -0.45, 0),
                    xlabel="$x_1$", ylabel="$x_2$", xticks=(1, 2, 3), yticks=(1, 2, 3))
        pts = fld.class_dots(D.XOR_X, D.XOR_Y, r=0.12)
        self.play(FadeIn(fld), LaggedStart(*[GrowFromCenter(p) for p in pts], lag_ratio=0.05))
        g0, g1, g2 = D.XOR_GINI
        meter = VGroup(safe_text("Gini ponderado", size=21, color=MUTED),
                       safe_text(f"{g0:.2f}", size=40, color=INK, weight=BOLD)
                       ).arrange(DOWN, buff=0.12).move_to([3.4, 1.3, 0])
        self.play(FadeIn(meter))
        c1 = fld.vline(2.0, color=YELLOW, width=5)
        self.play(Create(c1))
        v1 = safe_text(f"{g1:.2f}", size=40, color=RED, weight=BOLD).move_to(meter[1])
        note1 = safe_text("primer corte: no mejora nada", size=21, color=RED, weight=BOLD
                          ).move_to([3.4, 0.0, 0])
        stop = safe_text("regla «detente si no mejora» → pararía aquí", size=18, color=MUTED
                         ).next_to(note1, DOWN, buff=0.12)
        self.play(Transform(meter[1], v1), FadeIn(note1), FadeIn(stop))
        self.wait(0.3)
        c2 = VGroup(fld.hline(2.0, 0, 2, color=YELLOW, width=5), fld.hline(2.0, 2, 4, color=YELLOW,
                                                                            width=5))
        shades = VGroup(fld.rect(0, 2, 0, 2, BLUE, 0.22), fld.rect(2, 4, 2, 4, BLUE, 0.22),
                        fld.rect(0, 2, 2, 4, ORANGE, 0.22), fld.rect(2, 4, 0, 2, ORANGE, 0.22))
        self.play(Create(c2))
        self.play(FadeIn(shades))
        v2 = safe_text(f"{g2:.2f}", size=40, color=GREEN, weight=BOLD).move_to(meter[1])
        note2 = safe_text("segundo corte: cuatro hojas puras", size=21, color=GREEN, weight=BOLD
                          ).move_to([3.4, -1.3, 0])
        self.play(Transform(meter[1], v2), FadeIn(note2))
        moral = VGroup(safe_text("Mejor: crecer grande", size=22, color=YELLOW, weight=BOLD),
                       safe_text("y después podar", size=22, color=YELLOW, weight=BOLD)
                       ).arrange(DOWN, buff=0.08).move_to([3.4, -2.35, 0])
        self.play(FadeIn(moral))

    def act_greedy(self) -> None:
        self.rss_objective()
        self.count_partitions()
        self.sweep()
        self.impossible()
        self.no_brakes()
        self.stopping()
        self.xor()
