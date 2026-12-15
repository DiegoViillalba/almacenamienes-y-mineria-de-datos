"""Acto 6 · Bosques aleatorios (estados 45–52).

Raíces iguales en el bagging → varianza de una suma con covarianzas (matriz
B × B) → superficie 3D de la varianza sobre (B, ρ) y su piso → sorteo de m
variables en cada nodo → raíces más diversas → error contra número de árboles
→ hiperparámetros en scikit-learn → MARS: de escalones a bisagras en 3D.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections import data as D
from sections.part01_regions import AZ, EL, player_stage, stage_axes, tree_fn
from sections.surface import Stage3D
from sections.theme import (BLUE, GREEN, GRID, INK, MONO, MUTED, ORANGE, PANEL, PINK, PURPLE, RED,
                            TEAL, YELLOW, card, pill, safe_text, tex)

M_COLORS = {"p": ORANGE, "p/2": BLUE, "√p": GREEN}


def root_chips(features, color) -> VGroup:
    chips = VGroup(*[pill(D.STATS[f], color if f == 0 else PINK, size=16, width=1.75)
                     for f in features])
    return chips.arrange_in_grid(3, 4, buff=(0.12, 0.12))


class ForestSection:
    # ------------------------------------------------------------------ 45
    def dominant(self) -> None:
        self.beat("45")
        self.start("El límite del bagging", "Un predictor dominante", RED)
        chips = root_chips(D.ROOT_FEATURES["p"], ORANGE).move_to([-2.6, 0.2, 0])
        lab = safe_text("raíz de los primeros 12 árboles del bagging", size=19, color=MUTED
                        ).next_to(chips, UP, buff=0.25)
        self.play(FadeIn(lab), LaggedStart(*[FadeIn(c, scale=0.8) for c in chips], lag_ratio=0.1))
        rho = D.FOREST["p"]["rho"]
        txt = VGroup(safe_text("árboles parecidos", size=24, weight=BOLD),
                     safe_text("→ predicciones correlacionadas", size=22, color=MUTED),
                     safe_text(f"correlación media $\\rho$ = {rho:.2f}", size=28, color=RED,
                               weight=BOLD)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([3.9, 0.2, 0])
        self.play(LaggedStart(*[FadeIn(t) for t in txt], lag_ratio=0.4))
        warn = safe_text("promediar cosas correlacionadas reduce menos la varianza", size=21,
                         color=YELLOW, weight=BOLD).move_to([0, -2.4, 0])
        self.play(FadeIn(warn))

    # ------------------------------------------------------------------ 46
    def correlated_variance(self) -> None:
        self.beat("46")
        self.start("Varianza con correlación", "La cuenta de las covarianzas", PURPLE)
        n = 6
        cells = VGroup()
        for i in range(n):
            for j in range(n):
                diag = i == j
                c = Square(0.5, stroke_color=GRID, stroke_width=1.5,
                           fill_color=PURPLE if diag else TEAL, fill_opacity=0.55 if diag else 0.25)
                c.move_to([-4.6 + j * 0.52, 1.4 - i * 0.52, 0])
                t = tex(r"\sigma^2" if diag else r"\rho\sigma^2", size=16 if not diag else 20,
                        color=INK).move_to(c)
                cells.add(VGroup(c, t))
        lab = safe_text("Cov$(X_i, X_j)$ para $B$ = 6 árboles", size=18, color=MUTED).next_to(
            cells, UP, buff=0.15)
        self.play(FadeIn(lab), LaggedStart(*[FadeIn(c) for c in cells], lag_ratio=0.01))
        eqs = VGroup(
            tex(r"\mathrm{Var}\Big(\sum_{i=1}^{B} X_i\Big) = \sum_{i}\sum_{j}\mathrm{Cov}(X_i, X_j)",
                size=30),
            tex(r"= \underbrace{B\sigma^2}_{\text{diagonal}} + "
                r"\underbrace{B(B-1)\,\rho\sigma^2}_{\text{fuera}}", size=30),
            tex(r"\mathrm{Var}(\bar X) = \frac{1}{B^2}\Big[B\sigma^2 + B(B-1)\rho\sigma^2\Big]",
                size=30),
            tex(r"= \rho\sigma^2 + \frac{1-\rho}{B}\,\sigma^2", size=40, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([2.6, 0.2, 0])
        diag = [cells[i * n + i] for i in range(n)]
        off = [cells[i * n + j] for i in range(n) for j in range(n) if i != j]
        self.play(Write(eqs[0]))
        self.play(*[Indicate(c, color=PURPLE) for c in diag], Write(eqs[1]))
        self.play(*[Indicate(c, color=TEAL, scale_factor=1.05) for c in off[:12]], run_time=0.8)
        self.play(Write(eqs[2]))
        self.play(Write(eqs[3]))
        floor_box = SurroundingRectangle(eqs[3][0][1:4], color=RED, buff=0.06)
        fl = safe_text("piso: no baja con $B$", size=20, color=RED, weight=BOLD).next_to(
            eqs[3], DOWN, buff=0.25)
        self.play(Create(floor_box), FadeIn(fl))

    # ------------------------------------------------------------------ 47
    def floor_3d(self) -> None:
        self.beat("47")
        self.start("El piso en 3D", "Varianza del promedio sobre $(B, \\rho)$", PURPLE)
        st = Stage3D((1, 50), (0, 1), (0, 1), origin=(1.8, -1.15, 0), wx=5.0, wy=3.6, zh=2.4)
        az = ValueTracker(-0.62)
        el = 0.55
        f = lambda B, r: D.var_mean(np.asarray(B, float), np.asarray(r, float))

        def slice_line(a, rho, col):
            Bs = np.linspace(1, 50, 80)
            pts = [st.p(b, rho, D.var_mean(b, rho), a, el) for b in Bs]
            return VMobject(stroke_color=col, stroke_width=5).set_points_smoothly(pts).set_z_index(30)

        def scene(n=14):
            a = az.get_value()
            ax = st.axes(a, el, "$B$ (árboles)", "$\\rho$", "varianza",
                         xticks=[(10, "10"), (25, "25"), (50, "50")],
                         yticks=[(0, "0"), (0.8, "0.8")])
            return VGroup(st.floor(a, el), st.mesh(f, a, el, PURPLE, n=n, wire=True), ax,
                          slice_line(a, 0.0, GREEN), slice_line(a, 0.8, RED))

        view = always_redraw(scene)
        self.play(FadeIn(view))
        legend = VGroup(safe_text("$\\rho$ = 0 → cae a cero", size=21, color=GREEN, weight=BOLD),
                        safe_text("$\\rho$ = 0.8 → piso 0.8", size=21, color=RED, weight=BOLD),
                        tex(r"\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2", size=30, color=YELLOW),
                        safe_text("$\\sigma^2$ = 1", size=17, color=MUTED)
                        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([-4.8, 0.6, 0])
        self.play(FadeIn(legend))
        self.play(az.animate.set_value(-1.25), run_time=3.0)
        self.play(az.animate.set_value(-0.8), run_time=2.0)
        view.clear_updaters()
        self.remove(view)
        self.add(scene(n=26))
        lever = safe_text("para bajar el piso: bajar $\\rho$", size=23, color=YELLOW, weight=BOLD
                          ).move_to([-4.3, -1.6, 0])
        self.play(FadeIn(lever))

    # ------------------------------------------------------------------ 48
    def random_subsets(self) -> None:
        self.beat("48")
        self.start("Bosques aleatorios", "Sortear $m$ variables en cada corte", GREEN)
        chips = VGroup(*[pill(s, MUTED, size=17, width=1.95) for s in D.STATS]
                       ).arrange_in_grid(3, 3, buff=(0.15, 0.15)).move_to([-3.4, 0.3, 0])
        lab = safe_text("$p$ = 9 variables", size=20, color=MUTED).next_to(chips, UP, buff=0.2)
        self.play(FadeIn(lab), FadeIn(chips))
        node = VGroup(Circle(radius=0.45, color=GREEN, fill_opacity=0.2, stroke_width=3),
                      safe_text("nodo", size=18, weight=BOLD)).move_to([3.7, 1.0, 0])
        self.play(FadeIn(node))
        draws = [[1, 7, 5], [3, 0, 8], [4, 2, 6]]
        prev = None
        for k, d in enumerate(draws):
            sel = VGroup(*[chips[j] for j in d])
            cand = VGroup(*[pill(D.STATS[j], GREEN, size=15, width=1.6) for j in d]
                          ).arrange(RIGHT, buff=0.1).move_to([3.7, -0.2 - 0.7 * k, 0])
            tag = safe_text(f"corte {k + 1}:", size=17, color=MUTED).next_to(cand, LEFT, buff=0.15)
            self.play(*[c[0].animate.set_stroke(GREEN, 4).set_fill(GREEN, 0.3) for c in sel],
                      run_time=0.4)
            self.play(ReplacementTransform(sel.copy(), cand), FadeIn(tag), run_time=0.6)
            self.play(*[c[0].animate.set_stroke(MUTED, 2).set_fill(MUTED, 0.12) for c in sel],
                      run_time=0.3)
        note = VGroup(safe_text("$m = p$ → es simplemente bagging", size=21, color=ORANGE, weight=BOLD),
                      safe_text("típico: $m \\approx \\sqrt{p}$ (clasificar), $p/3$ (regresión)",
                                size=19, color=MUTED)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([-3.2, -2.25, 0])
        self.play(FadeIn(note))

    # ------------------------------------------------------------------ 49
    def diverse_roots(self) -> None:
        self.beat("49")
        self.start("Decorrelacionar", "Árboles más distintos", GREEN)
        a = root_chips(D.ROOT_FEATURES["p"], ORANGE).scale(0.85).move_to([-3.3, 0.0, 0])
        b = root_chips(D.ROOT_FEATURES["√p"], ORANGE).scale(0.85).move_to([3.3, 0.0, 0])
        la = safe_text("$m = p$ (bagging)", size=22, color=ORANGE, weight=BOLD).next_to(a, UP,
                                                                                      buff=0.25)
        lb = safe_text("$m = \\sqrt{p}$ = 3", size=22, color=GREEN, weight=BOLD).next_to(b, UP,
                                                                                       buff=0.25)
        self.play(FadeIn(la), LaggedStart(*[FadeIn(c) for c in a], lag_ratio=0.05))
        self.play(FadeIn(lb), LaggedStart(*[FadeIn(c) for c in b], lag_ratio=0.05))
        ra = safe_text(f"$\\rho$ = {D.FOREST['p']['rho']:.2f}", size=28, color=ORANGE,
                       weight=BOLD).next_to(a, DOWN, buff=0.35)
        rb = safe_text(f"$\\rho$ = {D.FOREST['√p']['rho']:.2f}", size=28, color=GREEN,
                       weight=BOLD).next_to(b, DOWN, buff=0.35)
        self.play(FadeIn(ra), FadeIn(rb))
        trade = safe_text("cada árbol es peor, pero el promedio mejora", size=21, color=YELLOW,
                          weight=BOLD).move_to([0, -2.6, 0])
        self.play(FadeIn(trade))

    # ------------------------------------------------------------------ 50
    def error_curves(self) -> None:
        self.beat("50")
        self.start("Bosques aleatorios", "Error contra número de árboles", GREEN)
        B = len(D.FOREST["p"]["err"])
        ax = Axes(x_range=[0, B, 25], y_range=[0.09, 0.2, 0.02], x_length=7.6, y_length=4.2,
                  tips=False, axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([-1.5, -0.55, 0])
        labs = VGroup(safe_text("número de árboles", size=17, color=MUTED).next_to(ax, DOWN, buff=0.3),
                      safe_text("error en 2000 jugadores nuevos", size=17, color=MUTED).next_to(
                          ax, UP, buff=0.05).align_to(ax, LEFT),
                      *[safe_text(f"{v}", size=14, color=MUTED).next_to(ax.c2p(v, 0.09), DOWN,
                                                                       buff=0.06)
                        for v in (25, 50, 75, 100, 125, 150)],
                      *[safe_text(f"{v:.2f}", size=14, color=MUTED).next_to(ax.c2p(0, v), LEFT,
                                                                           buff=0.06)
                        for v in (0.10, 0.12, 0.14, 0.16, 0.18)])
        self.play(Create(ax), FadeIn(labs))
        names = {"p": "$m = p$ (bagging)", "p/2": "$m$ = 4", "√p": "$m = \\sqrt{p}$ = 3"}
        rows = VGroup()
        for k in ("p", "p/2", "√p"):
            err = np.clip(D.FOREST[k]["err"], 0.09, 0.2)
            pts = [ax.c2p(i + 1, e) for i, e in enumerate(err)]
            cur = VMobject(stroke_color=M_COLORS[k], stroke_width=3.5).set_points_as_corners(pts)
            self.play(Create(cur), run_time=1.6)
            rows.add(safe_text(f"{names[k]}: {D.FOREST[k]['err'][-1]:.3f}", size=21,
                               color=M_COLORS[k], weight=BOLD))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([4.6, 0.9, 0])
        self.play(LaggedStart(*[FadeIn(r) for r in rows], lag_ratio=0.3))
        gain = 100 * (1 - D.FOREST["p/2"]["err"][-1] / D.FOREST["p"]["err"][-1])
        notes = VGroup(safe_text("más árboles no sobreajusta", size=19, color=MUTED),
                       safe_text(f"sortear variables: ≈ {gain:.0f} % menos error", size=19,
                                 color=YELLOW, weight=BOLD),
                       safe_text("$m$ se elige con validación cruzada", size=19, color=MUTED)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([4.6, -1.0, 0])
        notes.scale_to_fit_width(min(notes.width, 4.0)).move_to([4.4, -1.0, 0])
        self.play(FadeIn(notes))

    # ------------------------------------------------------------------ 51
    def python(self) -> None:
        self.beat("51")
        self.start("En la práctica", "Bosques en Python", BLUE)
        lines = [
            ("from sklearn.ensemble import RandomForestRegressor", None),
            ("rf = RandomForestRegressor(", None),
            ("    n_estimators=500,", "B: número de árboles"),
            ("    max_features=1/3,", "m: variables por corte"),
            ("    max_depth=None,", "criterios de paro"),
            ("    min_samples_split=2,", "criterios de paro"),
            ("    min_samples_leaf=1,", "criterios de paro"),
            ("    bootstrap=True,", "remuestreo"),
            ("    oob_score=True)", "error fuera de la bolsa"),
            ("rf.fit(X, y);  rf.oob_score_", None),
        ]
        code = VGroup(*[safe_text(t, size=19, color=INK if c is None else YELLOW, font=MONO)
                        for t, c in lines]).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        box = card(code.width + 0.6, code.height + 0.5, BLUE).move_to([-2.0, -0.25, 0])
        code.move_to(box)
        self.play(FadeIn(box), LaggedStart(*[FadeIn(c) for c in code], lag_ratio=0.1))
        tags = VGroup()
        for row, (t, c) in zip(code, lines):
            if c:
                tag = safe_text(c, size=18, color=GREEN, weight=BOLD).move_to(
                    [4.6, row.get_center()[1], 0])
                arr = Arrow(row.get_right() + RIGHT * 0.1, tag.get_left() + LEFT * 0.05, buff=0.05,
                            color=GRID, stroke_width=2, max_tip_length_to_length_ratio=0.1)
                tags.add(VGroup(arr, tag))
        self.play(LaggedStart(*[FadeIn(t) for t in tags], lag_ratio=0.25), run_time=2.0)
        cls = safe_text("RandomForestClassifier: criterion='gini' o 'entropy'; max_features='sqrt'",
                        size=17, color=MUTED, font=MONO).move_to([0, -2.95, 0])
        self.play(FadeIn(cls))

    # ------------------------------------------------------------------ 52
    def mars(self) -> None:
        self.beat("52")
        self.start("Suavidad y aditividad", "MARS: bisagras, no escalones", PINK)
        ax = Axes(x_range=[0, 10, 2], y_range=[0, 4, 1], x_length=3.8, y_length=2.4, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([-4.3, 0.7, 0])
        h1 = ax.plot(lambda x: max(0, x - 4), x_range=[0, 8, 0.5], color=PINK, stroke_width=4,
                     use_smoothing=False)
        h2 = ax.plot(lambda x: max(0, 4 - x), x_range=[0, 8, 0.5], color=TEAL, stroke_width=4,
                     use_smoothing=False)
        knot = DashedLine(ax.c2p(4, 0), ax.c2p(4, 4), color=YELLOW, stroke_width=2)
        f1 = tex(r"(x - t)_+", size=26, color=PINK).next_to(ax.c2p(8, 4), DOWN, buff=0.1)
        f2 = tex(r"(t - x)_+", size=26, color=TEAL).next_to(ax.c2p(0.4, 4), DOWN + RIGHT, buff=0.1)
        kl = safe_text("nudo $t$", size=16, color=YELLOW).next_to(knot, DOWN, buff=0.08)
        who = safe_text("Friedman, 1991", size=17, color=MUTED).move_to([-4.0, -2.65, 0])
        self.play(Create(ax), FadeIn(who))
        self.play(Create(h1), Create(h2), Create(knot), FadeIn(f1), FadeIn(f2), FadeIn(kl))
        hinge = lambda v, t: np.maximum(0, np.asarray(v, float) - t)
        mars = lambda a, h: (5.1 + 0.30 * (hinge(a, 2) - hinge(a, 6))
                             + 0.004 * (hinge(a, 4) - hinge(a, 6)) * hinge(h, 110))
        f = tree_fn(D.PLAYER_TREE3)
        th = D.PLAYER_TREE3.right.threshold
        st = player_stage(origin=(2.6, -1.4, 0), wx=4.4, wy=4.4, zh=2.4)
        fl, axs = st.floor(AZ, EL), stage_axes(st, AZ, EL)
        s = ValueTracker(0.0)

        def surf():
            k = s.get_value()
            g = lambda a, h: (1 - k) * f(a, h) + k * mars(a, h)
            if k < 0.98:
                return st.steps(g, AZ, EL, interpolate_color(ManimColor(ORANGE), ManimColor(PINK), k),
                                n=14, breaks_x=[D.T_YEARS], breaks_y=[th], edges=k < 0.05)
            return st.mesh(mars, AZ, EL, PINK, n=16)

        view = always_redraw(surf)
        self.play(FadeIn(fl), FadeIn(axs), FadeIn(view))
        self.play(s.animate.set_value(1.0), run_time=3.0)
        view.clear_updaters()
        self.remove(view)
        self.add(st.mesh(mars, AZ, EL, PINK, n=28))
        eq = tex(r"f(X) = \beta_0 + \sum_m \beta_m \prod_k (\pm(X_{j_k} - t_k))_+", size=26
                 ).move_to([-4.0, -1.4, 0])
        cap = safe_text("pliegues en vez de saltos: superficie continua", size=19, color=YELLOW,
                        weight=BOLD).move_to([-4.0, -2.2, 0])
        self.play(Write(eq), FadeIn(cap))

    def act_forest(self) -> None:
        self.dominant()
        self.correlated_variance()
        self.floor_3d()
        self.random_subsets()
        self.diverse_roots()
        self.error_curves()
        self.python()
        self.mars()
