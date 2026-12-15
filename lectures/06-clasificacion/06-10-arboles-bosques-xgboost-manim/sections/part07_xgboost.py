"""Acto 7 · Boosting e introducción a XGBoost (estados 53–60).

Paralelo contra secuencial → residuos que se encogen ronda a ronda → la
superficie del boosting se apila en 3D → objetivo regularizado → Taylor de
segundo orden sobre la log-loss → peso óptimo de una hoja (las cinco casas) →
el cuenco 3D de dos hojas cuyo fondo se desliza con λ → ganancia de cada corte
y poda con γ.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections import data as D
from sections.part01_regions import AZ, EL, player_stage, stage_axes
from sections.surface import Stage3D
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, RED,
                            TEAL, YELLOW, card, pill, safe_text, tex)
from sections.widgets import TreeView, salary_color


def mini_tree(center, color=GREEN, scale=1.0) -> VGroup:
    p = np.array(center, float)
    pts = [p + np.array(v) * scale for v in
           [(0, 0.35, 0), (-0.35, 0, 0), (0.35, 0, 0), (-0.55, -0.35, 0), (-0.15, -0.35, 0)]]
    g = VGroup(Line(pts[0], pts[1]), Line(pts[0], pts[2]), Line(pts[1], pts[3]),
               Line(pts[1], pts[4])).set_stroke(GRID, 2)
    g.add(*[Dot(q, radius=0.06 * scale, color=color) for q in pts])
    return g


class XGBoostSection:
    # ------------------------------------------------------------------ 53
    def parallel_vs_seq(self) -> None:
        self.beat("53")
        self.start("Otra familia", "De paralelo a secuencial", ORANGE)
        lt = safe_text("Bagging y bosques", size=24, color=GREEN, weight=BOLD).move_to([-3.6, 2.0, 0])
        rt = safe_text("Boosting", size=24, color=ORANGE, weight=BOLD).move_to([3.4, 2.0, 0])
        par = VGroup(*[mini_tree((-5.2 + 1.05 * k, 0.9, 0), GREEN) for k in range(4)])
        avg = pill("promedio", GREEN, size=20).move_to([-3.6, -0.6, 0])
        arr = VGroup(*[Arrow(t.get_bottom(), avg.get_top(), buff=0.08, color=GRID, stroke_width=2)
                       for t in par])
        self.play(FadeIn(lt), LaggedStart(*[FadeIn(t) for t in par], lag_ratio=0.1))
        self.play(*[GrowArrow(a) for a in arr], FadeIn(avg))
        seq = VGroup(*[mini_tree((1.4 + 1.4 * k, 0.9, 0), ORANGE, 0.8 + 0.0 * k) for k in range(4)])
        plus = VGroup(*[tex("+", size=34, color=ORANGE).move_to((seq[k].get_center() +
                                                                  seq[k + 1].get_center()) / 2)
                        for k in range(3)])
        res = VGroup(*[safe_text("residuos", size=14, color=MUTED).next_to(
            (seq[k].get_center() + seq[k + 1].get_center()) / 2, DOWN, buff=0.45) for k in range(3)])
        self.play(FadeIn(rt))
        for k in range(4):
            anims = [FadeIn(seq[k], shift=RIGHT * 0.2)]
            if k:
                anims += [FadeIn(plus[k - 1]), FadeIn(res[k - 1])]
            self.play(*anims, run_time=0.5)
        rows = VGroup(
            safe_text("independientes · árboles grandes · reducen varianza", size=19, color=GREEN),
            safe_text("en cadena · árboles pequeños · reducen sesgo", size=19, color=ORANGE),
        )
        rows[0].move_to([-3.6, -1.5, 0])
        rows[1].move_to([3.4, -1.5, 0])
        self.play(FadeIn(rows))
        xg = safe_text("XGBoost: la implementación más popular del boosting", size=22, color=YELLOW,
                       weight=BOLD).move_to([0, -2.6, 0])
        self.play(FadeIn(xg))

    # ------------------------------------------------------------------ 54–55
    def residuals(self) -> None:
        self.beat("54")
        head = self.start("Boosting", "Ajustar los residuos", ORANGE)
        order = np.argsort(D.PY)
        ax = Axes(x_range=[0, 41, 5], y_range=[-1.3, 1.3, 0.5], x_length=7.4, y_length=3.6,
                  tips=False, axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([-2.4, -0.6, 0])
        zero = DashedLine(ax.c2p(0, 0), ax.c2p(41, 0), color=GRID, stroke_width=2)
        labs = VGroup(safe_text("jugadores (ordenados por salario)", size=17, color=MUTED).next_to(
                          ax, DOWN, buff=0.12),
                      safe_text("residuo $y - F$", size=17, color=MUTED).next_to(ax, UP, buff=0.05
                                                                                ).align_to(ax, LEFT),
                      *[safe_text(f"{v:g}", size=14, color=MUTED).next_to(ax.c2p(0, v), LEFT,
                                                                         buff=0.06)
                        for v in (-1, 1)])
        self.play(Create(ax), Create(zero), FadeIn(labs))

        def bars(m):
            F = D.boost_predict(D.PX, m)
            r = D.PY - F
            g = VGroup()
            for j, i in enumerate(order):
                g.add(Line(ax.c2p(j + 1, 0), ax.c2p(j + 1, r[i]), color=RED if r[i] > 0 else BLUE,
                           stroke_width=5))
            return g

        f0 = tex(rf"F_0 = \bar y = {D.BOOST['f0']:.2f}", size=30).move_to([4.3, 1.6, 0])
        upd = tex(r"F_m = F_{m-1} + \eta\, f_m,\quad \eta = 0.3", size=30).move_to([4.3, 0.9, 0])
        fit = safe_text("$f_m$: árbol de profundidad 2 sobre los residuos", size=18, color=MUTED
                        ).move_to([4.3, 0.35, 0])
        cur = bars(0)
        self.play(Write(f0), LaggedStart(*[Create(b) for b in cur], lag_ratio=0.01))
        self.play(Write(upd), FadeIn(fit))
        rss = VGroup()
        for m in range(0, 5):
            row = safe_text(f"ronda {m}: RSS = {D.BOOST['rss'][m]:.2f}", size=21,
                            color=YELLOW if m == 4 else INK, weight=BOLD if m == 4 else NORMAL)
            row.move_to([4.3, -0.3 - 0.42 * m, 0])
            if m == 0:
                self.play(FadeIn(row))
            else:
                nxt = bars(m)
                self.play(Transform(cur, nxt), FadeIn(row), run_time=0.9)
            rss.add(row)

        # -------------------------------------------------------------- 55
        self.beat("55")
        self.swap_heading(head, "Boosting", "La suma de árboles en 3D", ORANGE)
        self.play(FadeOut(VGroup(ax, zero, labs, cur, f0, upd, fit, rss)))
        st = player_stage(origin=(2.4, -1.4, 0), wx=4.6, wy=4.6, zh=2.5)
        fl, axs = st.floor(AZ, EL), stage_axes(st, AZ, EL)
        self.play(FadeIn(fl), FadeIn(axs))
        prev = None
        lab = None
        for i, m in enumerate((0, 1, 2, 5, 30)):
            f = lambda a, h, m=m: D.boost_predict(np.column_stack([a, h]), m)
            surf = st.steps(f, AZ, EL, ORANGE, n=30, edges=m <= 2)
            new_lab = safe_text(f"{m} árbol{'es' if m != 1 else ''}", size=30, color=ORANGE,
                                weight=BOLD).move_to([-4.4, 1.6, 0])
            row = safe_text(f"$F_{{{m}}}$: RSS {D.BOOST['rss'][m]:.2f}", size=21, color=INK
                            ).move_to([-4.4, 0.6 - 0.45 * i, 0])
            if prev is None:
                self.play(FadeIn(surf), FadeIn(new_lab), FadeIn(row))
                lab = new_lab
            else:
                self.play(ReplacementTransform(prev, surf), Transform(lab, new_lab), FadeIn(row),
                          run_time=1.3)
            prev = surf
        mse = D.test_mse(D.boost_predict(D.PXT, 30))
        out = VGroup(safe_text(f"error en nuevos: {mse:.3f}", size=21, color=YELLOW, weight=BOLD),
                     safe_text("se apilan correcciones, no se promedian", size=18, color=MUTED)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([-4.2, -2.2, 0])
        self.play(FadeIn(out))

    # ------------------------------------------------------------------ 56
    def objective(self) -> None:
        self.beat("56")
        self.start("XGBoost", "Un objetivo regularizado", PURPLE)
        obj = tex(r"\mathcal{L}^{(t)} = \sum_{i=1}^{n} \ell\big(y_i,\ \hat y_i^{(t-1)} + f_t(x_i)\big)"
                  r" + \Omega(f_t)", size=38).move_to([0, 1.3, 0])
        om = tex(r"\Omega(f) = \gamma\,T + \tfrac{1}{2}\lambda\sum_{j=1}^{T} w_j^2", size=40,
                 color=YELLOW).move_to([0, -0.1, 0])
        self.play(Write(obj))
        self.play(Write(om))
        g_box = SurroundingRectangle(om[0][5:7], color=GREEN, buff=0.06)
        l_box = SurroundingRectangle(om[0][8:], color=PINK, buff=0.06)
        g_t = safe_text("$\\gamma T$: precio por hoja (como $\\alpha|T|$ en la poda)", size=21,
                        color=GREEN, weight=BOLD).move_to([0, -1.35, 0])
        l_t = safe_text("$\\lambda$: encoge los pesos $w_j$ de las hojas hacia 0", size=21,
                        color=PINK, weight=BOLD).move_to([0, -1.95, 0])
        self.play(Create(g_box), FadeIn(g_t))
        self.play(Create(l_box), FadeIn(l_t))
        t_t = safe_text("$T$: número de hojas  ·  $w_j$: predicción de la hoja $j$", size=18,
                        color=MUTED).move_to([0, -2.6, 0])
        self.play(FadeIn(t_t))

    # ------------------------------------------------------------------ 57
    def taylor(self) -> None:
        self.beat("57")
        self.start("XGBoost", "Taylor de segundo orden", PURPLE)
        ax = Axes(x_range=[-3, 3, 1], y_range=[0, 3.5, 1], x_length=6.4, y_length=4.0, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([-2.5, -0.55, 0])
        labs = VGroup(safe_text("$F$ (puntaje)", size=17, color=MUTED).next_to(ax, DOWN, buff=0.3),
                      safe_text("pérdida ($y$ = 1)", size=17, color=MUTED).next_to(ax, UP, buff=0.05
                                                                                 ).align_to(ax, LEFT),
                      *[safe_text(f"{v}", size=14, color=MUTED).next_to(ax.c2p(v, 0), DOWN, buff=0.06)
                        for v in (-2, -1, 0, 1, 2)])
        self.play(Create(ax), FadeIn(labs))
        ll = ax.plot(lambda F: D.logloss(F), x_range=[-3, 3, 0.05], color=GREEN, stroke_width=5)
        self.play(Create(ll))
        F0 = D.TAYLOR_F0
        d0 = Dot(ax.c2p(F0, D.logloss(F0)), color=YELLOW, radius=0.09)
        par = ax.plot(lambda F: D.logloss_taylor(F, F0), x_range=[-3, 3, 0.05], color=YELLOW,
                      stroke_width=4)
        par = DashedVMobject(par, num_dashes=60)
        self.play(FadeIn(d0))
        self.play(Create(par), run_time=1.6)
        eq = VGroup(
            tex(r"\ell(F_0 + \delta) \approx \ell(F_0) + g\,\delta + \tfrac12 h\,\delta^2", size=30),
            tex(r"g = \partial_F \ell = p - y", size=30, color=GREEN),
            tex(r"h = \partial_F^2 \ell = p(1-p)", size=30, color=PINK),
            safe_text(f"en $F_0$ = {F0}: pérdida {D.logloss(F0):.3f}", size=19, color=MUTED),
            safe_text("cuadrática: $g = F - y$, $h$ = 1", size=19, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([3.9, -0.2, 0])
        self.play(LaggedStart(*[FadeIn(e) for e in eq], lag_ratio=0.3), run_time=2.0)

    # ------------------------------------------------------------------ 58
    def leaf_weight(self) -> None:
        self.beat("58")
        self.start("XGBoost", "El peso óptimo de una hoja", PURPLE)
        ax = Axes(x_range=[0, 6, 1], y_range=[0, 16, 4], x_length=4.2, y_length=3.0, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([-4.0, 0.7, 0])
        bars = VGroup()
        for x, y, g in zip(D.GB_X, D.GB_Y, D.G_I):
            b = Rectangle(width=0.45, height=ax.c2p(0, y)[1] - ax.c2p(0, 0)[1], stroke_width=0,
                          fill_color=TEAL, fill_opacity=0.7).move_to(ax.c2p(x, y / 2))
            bars.add(b)
        f0 = DashedLine(ax.c2p(0.3, D.F0), ax.c2p(5.7, D.F0), color=YELLOW, stroke_width=3)
        f0l = safe_text(f"$F_0$ = {D.F0:g}", size=17, color=YELLOW).next_to(f0, RIGHT, buff=0.08)
        gs = VGroup(*[safe_text(f"{g:+g}", size=17, color=RED if g > 0 else BLUE, weight=BOLD
                                ).next_to(ax.c2p(x, 0), DOWN, buff=0.1)
                      for x, g in zip(D.GB_X, D.G_I)])
        gl = safe_text("$g_i = F_0 - y_i$", size=18, color=MUTED).next_to(gs, DOWN, buff=0.12)
        cap = safe_text("cinco casas: 2, 4, 9, 10, 15", size=18, color=MUTED).next_to(ax, UP,
                                                                                    buff=0.1)
        self.play(Create(ax), FadeIn(cap), LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars],
                                                      lag_ratio=0.15))
        self.play(Create(f0), FadeIn(f0l))
        self.play(FadeIn(gs), FadeIn(gl))
        cut = DashedLine(ax.c2p(2.5, 0), ax.c2p(2.5, 16), color=INK, stroke_width=2)
        self.play(Create(cut))
        w_eq = tex(r"w^* = -\frac{G}{H + \lambda}", size=40, color=YELLOW).move_to([-4.0, -2.3, 0])
        self.play(Write(w_eq))
        # parábola de la hoja izquierda: G w + ½ (H + λ) w²
        pax = Axes(x_range=[-6, 1, 1], y_range=[-27, 4, 10], x_length=5.4, y_length=3.6, tips=False,
                   axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                   ).move_to([3.4, 0.3, 0])
        plab = VGroup(safe_text("$w$ (peso de la hoja izquierda)", size=17, color=MUTED).next_to(
                          pax, DOWN, buff=0.3),
                      *[safe_text(f"{v}", size=14, color=MUTED).next_to(pax.c2p(v, -27), DOWN,
                                                                       buff=0.06)
                        for v in (-5, -4, -3, -2, -1, 0)])
        info = safe_text(f"izquierda: $G$ = {D.XGB_GL:g}, $H$ = {D.XGB_HL:g}", size=20, color=INK,
                         weight=BOLD).next_to(pax, UP, buff=0.15)
        self.play(Create(pax), FadeIn(plab), FadeIn(info))
        lam = ValueTracker(0.0)
        G, H = D.XGB_GL, D.XGB_HL
        curve = always_redraw(lambda: pax.plot(
            lambda w: G * w + 0.5 * (H + lam.get_value()) * w * w, x_range=[-6, 0.35, 0.05],
            color=PURPLE, stroke_width=4))
        vert = always_redraw(lambda: Dot(pax.c2p(-G / (H + lam.get_value()),
                                                 -G * G / (2 * (H + lam.get_value()))),
                                         color=YELLOW, radius=0.09))
        vlab = always_redraw(lambda: safe_text(
            f"$\\lambda$ = {lam.get_value():.1f} → $w^*$ = {-G / (H + lam.get_value()):.2f}",
            size=22, color=YELLOW, weight=BOLD).move_to([3.4, -2.2, 0]))
        self.play(Create(curve), FadeIn(vert), FadeIn(vlab))
        self.play(lam.animate.set_value(1.0), run_time=2.0)
        for m in (curve, vert, vlab):
            m.clear_updaters()
        right = safe_text(f"derecha: $G$ = {D.XGB_GR:g}, $H$ = {D.XGB_HR:g}: "
                          f"{D.leaf_weight(D.XGB_GR, D.XGB_HR, 0):.2f} → "
                          f"{D.leaf_weight(D.XGB_GR, D.XGB_HR):.2f}", size=19, color=MUTED
                          ).move_to([3.4, -2.8, 0])
        self.play(FadeIn(right))

    # ------------------------------------------------------------------ 59
    def bowl(self) -> None:
        self.beat("59")
        self.start("XGBoost", "El cuenco de dos hojas", PURPLE)
        lam = ValueTracker(0.0)
        st = Stage3D((-6, 1), (-1, 5), (-45, 12), origin=(1.6, -1.2, 0), wx=5.0, wy=5.0, zh=2.6)
        az = ValueTracker(-0.6)
        el = 0.55

        def obj(wl, wr):
            return D.leaf_objective(np.asarray(wl), np.asarray(wr), lam.get_value())

        def star_pt(a):
            L = lam.get_value()
            wl = -D.XGB_GL / (D.XGB_HL + L)
            wr = -D.XGB_GR / (D.XGB_HR + L)
            z = float(D.leaf_objective(wl, wr, L))
            s = Star(n=5, outer_radius=0.13, color=YELLOW, fill_opacity=1).move_to(
                st.p(wl, wr, z, a, el)).set_z_index(40)
            sh = Dot(st.p(wl, wr, -45, a, el), radius=0.08, color=YELLOW).set_z_index(40)
            stem = DashedLine(st.p(wl, wr, -45, a, el), st.p(wl, wr, z, a, el), color=YELLOW,
                              stroke_width=2).set_z_index(39)
            return VGroup(stem, sh, s)

        def scene(n=14):
            a = az.get_value()
            ax = st.axes(a, el, "$w_L$", "$w_R$", "objetivo",
                         xticks=[(-5, "−5"), (0, "0")], yticks=[(0, "0"), (3, "3")])
            org = Dot(st.p(0, 0, -45, a, el), radius=0.07, color=INK).set_z_index(40)
            return VGroup(st.floor(a, el, grid=7), st.mesh(obj, a, el, PURPLE, n=n, zclip=(-45, 12)),
                          ax, org, star_pt(a))

        view = always_redraw(scene)
        self.play(FadeIn(view))
        lab = always_redraw(lambda: VGroup(
            safe_text(f"$\\lambda$ = {lam.get_value():.1f}", size=30, color=YELLOW, weight=BOLD),
            safe_text(f"mínimo: ({-D.XGB_GL / (D.XGB_HL + lam.get_value()):.2f}, "
                      f"{-D.XGB_GR / (D.XGB_HR + lam.get_value()):.2f})", size=22, color=INK,
                      weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([-4.6, 1.2, 0]))
        self.add(lab)
        self.play(az.animate.set_value(-1.1), run_time=2.5)
        self.play(lam.animate.set_value(1.0), run_time=2.5)
        self.play(az.animate.set_value(-0.75), run_time=2.0)
        view.clear_updaters()
        lab.clear_updaters()
        self.remove(view)
        self.add(scene(n=26))
        moral = VGroup(safe_text("$\\lambda$ empina el cuenco", size=20, color=MUTED),
                       safe_text("y acerca el fondo a (0, 0):", size=20, color=MUTED),
                       safe_text("predicciones más prudentes", size=20, color=YELLOW, weight=BOLD)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([-4.6, -1.2, 0])
        self.play(FadeIn(moral))

    # ------------------------------------------------------------------ 60
    def gain(self) -> None:
        self.beat("60")
        self.start("XGBoost", "La ganancia de un corte", PURPLE)
        eq = tex(r"\mathrm{Gain} = \frac12\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda}"
                 r" - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma", size=34
                 ).move_to([0, 1.65, 0])
        self.play(Write(eq))
        ax = Axes(x_range=[0, 5, 1], y_range=[0, 32, 10], x_length=6.0, y_length=3.2, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([-1.6, -1.15, 0])
        self.play(Create(ax))
        bars, labs = VGroup(), VGroup()
        for k, (c, GL, GR, HL, HR, g) in enumerate(D.XGB_GAINS, 1):
            h = ax.c2p(0, g)[1] - ax.c2p(0, 0)[1]
            b = Rectangle(width=0.8, height=h, stroke_width=0, fill_color=PURPLE, fill_opacity=0.8
                          ).move_to(ax.c2p(k, g / 2))
            bars.add(b)
            labs.add(VGroup(safe_text(f"{g:.2f}", size=18, color=INK, weight=BOLD).next_to(
                b, UP, buff=0.06), safe_text(f"entre {int(c - 0.5)} y {int(c + 0.5)}", size=15,
                                             color=MUTED).next_to(ax.c2p(k, 0), DOWN, buff=0.08)))
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.2),
                  FadeIn(labs))
        best = [k for k, row in enumerate(D.XGB_GAINS) if row is D.XGB_BEST][0]
        self.play(bars[best].animate.set_fill(YELLOW, 0.9), Indicate(labs[best][0], color=YELLOW))
        gamma = ValueTracker(0.0)
        gl = always_redraw(lambda: DashedLine(ax.c2p(0.3, gamma.get_value()),
                                              ax.c2p(4.7, gamma.get_value()), color=RED,
                                              stroke_width=3))
        gt = always_redraw(lambda: safe_text(f"$\\gamma$ = {gamma.get_value():.1f}", size=22,
                                             color=RED, weight=BOLD).next_to(
            ax.c2p(4.7, gamma.get_value()), RIGHT, buff=0.15))
        self.add(gl, gt)
        txt = VGroup(safe_text("con $\\lambda$ = 1, $\\gamma$ = 0", size=19, color=MUTED),
                     safe_text("gana cortar entre 2 y 3", size=21, color=YELLOW, weight=BOLD),
                     safe_text("si $\\gamma$ > 29.17: ningún corte", size=21, color=RED, weight=BOLD),
                     safe_text("→ $\\gamma$ poda", size=21, color=RED, weight=BOLD)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([4.6, -0.9, 0])
        self.play(FadeIn(txt[:2]))
        self.play(gamma.animate.set_value(31.0), run_time=2.5)
        self.play(*[b.animate.set_fill(GRID, 0.4) for b in bars], FadeIn(txt[2:]))
        gl.clear_updaters()
        gt.clear_updaters()

    def act_xgboost(self) -> None:
        self.parallel_vs_seq()
        self.residuals()
        self.objective()
        self.taylor()
        self.leaf_weight()
        self.bowl()
        self.gain()
