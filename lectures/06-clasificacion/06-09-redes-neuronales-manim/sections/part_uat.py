"""Acto · Aproximación universal y profundidad (complemento CME 250).

1. Una capa de ReLU interpola cualquier curva: f(x) = b + Σ cₖ ReLU(x − xₖ);
   el error máximo cae como 1/n² al duplicar las unidades.
2. El teorema (Cybenko, Hornik et al. 1989; Leshno et al. 1993) y lo que no dice.
3. Profundidad contra ancho: la «tienda» t(x) = 2ReLU(x) − 4ReLU(x − ½)
   compuesta k veces da 2^k tramos con 2k unidades; una sola capa necesita 2^k − 1.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.data_extra import (DEPTH_KS, UAT_ERRORS, UAT_NS, UAT_RANGE, deep_units, pieces,
                                 sawtooth, shallow_units, uat_relu_fit, uat_target)
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, RED, TEAL,
                            YELLOW, card, pill, safe_text, table, tex)


class UATSection:
    def uat(self) -> None:
        self.uat_demo()
        self.uat_statement()
        self.depth_sawtooth()
        self.depth_count()

    # ------------------------------------------------------------------
    def uat_demo(self) -> None:
        self.beat("uat_demo")
        self.start("Aproximación universal", "Sumar ReLU para dibujar cualquier curva", YELLOW)
        ax = Axes(x_range=[0, 4, 1], y_range=[-0.2, 1.8, 0.5], x_length=7.6, y_length=4.3, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([-2.3, -0.45, 0])
        target = ax.plot(lambda x: float(uat_target(x)), x_range=[*UAT_RANGE, 0.01], color=GREEN,
                         stroke_width=5)
        tl = safe_text("$g(x)$: la función que queremos", size=20, color=GREEN).next_to(ax, UP, buff=0.1
                                                                                     ).align_to(ax, LEFT)
        self.play(Create(ax), Create(target), FadeIn(tl))
        form = tex(r"F(x) = b + \sum_{k=1}^{n} c_k\,\mathrm{ReLU}(x - x_k)", size=32, color=PURPLE
                   ).move_to([4.0, 1.75, 0])
        self.play(Write(form))
        approx = knots = read = None
        for n in UAT_NS[:3]:
            kn, coefs, f = uat_relu_fit(n)
            new_a = ax.plot(lambda x: float(f(x)), x_range=[*UAT_RANGE, 0.005], color=PURPLE,
                            stroke_width=4, use_smoothing=False)
            new_k = VGroup(*[Dot(ax.c2p(k, float(uat_target(k))), radius=0.06, color=YELLOW)
                             for k in kn])
            new_r = VGroup(safe_text(f"$n =$ {n} ReLU", size=26, color=PURPLE, weight=BOLD),
                           safe_text(f"error máximo {UAT_ERRORS[n]:.3f}", size=22, color=YELLOW)
                           ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([4.0, 0.35, 0])
            if approx is None:
                self.play(Create(new_a), FadeIn(new_k), FadeIn(new_r), run_time=1.4)
            else:
                self.play(Transform(approx, new_a), Transform(knots, new_k), Transform(read, new_r),
                          run_time=1.4)
                self.wait(0.6)
            if approx is None:
                approx, knots, read = new_a, new_k, new_r
        rows = [["$n$", "error"]] + [[str(n), f"{UAT_ERRORS[n]:.4f}"] for n in UAT_NS]
        tb = table(rows, col_widths=[1.2, 1.9], size=21, row_h=0.42).move_to([4.0, -1.4, 0])
        note = safe_text("doble de unidades → error ÷ 4", size=20, color=MUTED).next_to(tb, DOWN, buff=0.22)
        self.play(FadeIn(tb), FadeIn(note))

    # ------------------------------------------------------------------
    def uat_statement(self) -> None:
        self.beat("uat_teorema")
        self.start("Aproximación universal", "El teorema y lo que no promete", YELLOW)
        thm = VGroup(
            safe_text("Teorema (Cybenko 1989; Hornik, Stinchcombe y White 1989)", size=22,
                      color=YELLOW, weight=BOLD),
            safe_text("Una red con una capa oculta y salida lineal aproxima cualquier", size=22),
            safe_text("función continua en un dominio acotado, con el error que se quiera,", size=22),
            safe_text("si tiene suficientes unidades ocultas.", size=22),
            tex(r"\sup_{\mathbf{x}\in K}\Big|\,g(\mathbf{x}) - \sum_{k=1}^{m} c_k\,"
                r"\sigma(\mathbf{w}_k^\top\mathbf{x} + b_k)\Big| < \varepsilon", size=32, color=INK),
            safe_text("Leshno et al. (1993): vale para toda activación no polinomial, ReLU incluida.",
                      size=19, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        thm[4].shift(RIGHT * 1.6)
        box = card(thm.width + 0.7, thm.height + 0.5, YELLOW)
        g = VGroup(box, thm.move_to(box)).move_to([0, 0.75, 0])
        self.play(FadeIn(box), LaggedStart(*[FadeIn(t, shift=UP * 0.08) for t in thm], lag_ratio=0.2),
                  run_time=2.4)
        cave = VGroup(*[pill(t, c, size=20, width=3.95) for t, c in (
            ("dice que existe; no cómo hallarla", RED),
            ("no dice cuántas unidades", ORANGE),
            ("peor caso: $O(2^{d})$ unidades", PINK))]).arrange(RIGHT, buff=0.22).move_to([0, -1.85, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.1) for c in cave], lag_ratio=0.25))
        msg = safe_text("Ancho garantiza; la profundidad suele ser mucho más barata", size=22,
                        color=YELLOW, weight=BOLD).move_to([0, -2.85, 0])
        self.play(FadeIn(msg))

    # ------------------------------------------------------------------
    def depth_sawtooth(self) -> None:
        self.beat("profundidad_sierra")
        self.start("Profundidad contra ancho", "Componer la misma capa multiplica los tramos", RED)
        ax = Axes(x_range=[0, 1, 0.25], y_range=[0, 1.05, 0.5], x_length=6.6, y_length=3.4, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([-2.7, -0.55, 0])
        self.play(Create(ax))
        form = tex(r"t(x) = 2\,\mathrm{ReLU}(x) - 4\,\mathrm{ReLU}(x - \tfrac12)", size=30, color=PURPLE
                   ).move_to([3.7, 2.0, 0])
        self.play(Write(form))
        chain = VGroup()
        for k in range(3):
            chain.add(pill("2 ReLU", [TEAL, PURPLE, PINK][k], width=1.55, size=19))
        chain.arrange(RIGHT, buff=0.42).move_to([3.7, 0.95, 0])
        xin = safe_text("$x$", size=24, color=BLUE).next_to(chain, LEFT, buff=0.3)
        yout = safe_text("$y$", size=24, color=YELLOW).next_to(chain, RIGHT, buff=0.3)
        arrows = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.05, color=GRID, stroke_width=3,
                                max_tip_length_to_length_ratio=0.3)
                          for a, b in zip([xin, *chain], [*chain, yout])])
        curve = read = None
        for k in (1, 2, 3):
            new_c = ax.plot(lambda x, k=k: float(sawtooth(x, k)), x_range=[0, 1, 0.0025],
                            color=[TEAL, PURPLE, PINK][k - 1], stroke_width=5, use_smoothing=False)
            new_r = VGroup(safe_text(f"$k =$ {k} capas · {deep_units(k)} unidades", size=22, weight=BOLD,
                                     color=[TEAL, PURPLE, PINK][k - 1]),
                           safe_text(f"{pieces(k)} tramos lineales", size=22, color=YELLOW)
                           ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([3.7, -0.5, 0])
            if curve is None:
                self.play(FadeIn(xin), FadeIn(chain[0]), GrowArrow(arrows[0]), GrowArrow(arrows[1]),
                          FadeIn(yout), Create(new_c), FadeIn(new_r))
                curve, read = new_c, new_r
            else:
                self.play(FadeIn(chain[k - 1]), GrowArrow(arrows[k]), Transform(curve, new_c),
                          Transform(read, new_r), run_time=1.4)
                self.wait(0.5)
        msg = safe_text("cada capa dobla $[0, 1]$ sobre sí mismo: el papel doblado otra vez", size=21,
                        color=MUTED, max_width=6.0).move_to([3.7, -1.7, 0])
        self.play(FadeIn(msg))

    # ------------------------------------------------------------------
    def depth_count(self) -> None:
        self.beat("profundidad_cuenta")
        self.start("Profundidad contra ancho", "¿Cuántas unidades cuesta la misma sierra?", RED)
        rows = [["capas $k$", "tramos $2^k$", "profunda: $2k$", "una capa: $2^k - 1$"]]
        for k in DEPTH_KS:
            rows.append([str(k), f"{pieces(k):,}".replace(",", " "), str(deep_units(k)),
                         f"{shallow_units(k):,}".replace(",", " ")])
        colors = [[INK, YELLOW, TEAL, RED]] * len(DEPTH_KS)
        tb = table(rows, col_widths=[2.1, 2.9, 2.7, 3.2], size=24, row_h=0.56, colors=colors
                   ).move_to([0, 0.45, 0])
        self.play(FadeIn(tb[0]), FadeIn(tb[-1]))
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.08) for r in tb[1:-1]], lag_ratio=0.25),
                  run_time=2.2)
        why = safe_text("Con una capa, $m$ ReLU en una recta dan a lo más $m + 1$ tramos", size=22,
                        color=MUTED).move_to([0, -2.2, 0])
        msg = safe_text("En vez de hacer la red más ancha, hazla más profunda", size=25,
                        color=YELLOW, weight=BOLD).move_to([0, -2.9, 0])
        self.play(FadeIn(why))
        self.play(FadeIn(msg, shift=UP * 0.1))
