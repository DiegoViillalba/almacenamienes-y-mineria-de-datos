"""Acto 5 · Series de tiempo: lo esperado depende de la hora.

Siete días de tráfico por hora; el día 7 se vigila. La vista global sólo ve el
pico; el residuo contra el valor esperado de esa hora ve también la anomalía
contextual; una ventana de residuos ve la colectiva. Al final: ventanas como
vectores y recomendaciones prácticas.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.data import (BASE, COL_A, COL_B, CTX_H, DAY7, DAYS, G_MEAN, G_SD, GZ_CTX, GZ_SPIKE,
                           HIST, SERIES, SIGMA, SIGMA_W, SPIKE_H, W, Z7, Z_CUT, ZW7)
from sections.plot import ANOM, Chart, pt
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PINK, PURPLE, RED, TEAL,
                            YELLOW, card, pill, safe_text, tex)


class TimeSection:
    def time_series(self) -> None:
        self.week()
        self.global_view()
        self.expected()
        self.residuals()
        self.collective()
        self.windows()

    def week(self) -> None:
        self.beat("35")
        head = self.start("Paso 7 · series de tiempo", "Tráfico de un sitio, hora por hora",
                          PINK)
        n = DAYS * 24
        ch = Chart((0, n), (0, 110), width=12.4, height=3.6, center=(0.2, 0.0, 0),
                   ylabel="miles de visitas por hora", yticks=[0, 50, 100])
        seps = VGroup()
        for d in range(1, DAYS):
            seps.add(ch.vline(d * 24, GRID, 1.2, dashed=True))
        dlabs = VGroup(*[safe_text(f"día {d + 1}", size=17, color=PINK if d == DAYS - 1 else MUTED)
                         .next_to(ch.p(d * 24 + 12, 0), DOWN, buff=0.15) for d in range(DAYS)])
        shade = Polygon(ch.p(n - 24, 0), ch.p(n, 0), ch.p(n, 110), ch.p(n - 24, 110),
                        stroke_width=0, fill_color=PINK, fill_opacity=0.10).set_z_index(-5)
        hist = ch.polyline(np.arange(n - 24), HIST.ravel(), BLUE, 2.5)
        day7 = ch.polyline(np.arange(n - 25, n), SERIES[n - 25:], INK, 3)
        self.play(FadeIn(ch), FadeIn(seps), FadeIn(dlabs))
        self.play(Create(hist), run_time=2.2)
        self.play(FadeIn(shade), Create(day7), run_time=1.4)
        q = VGroup(safe_text("Seis días de historia y el día 7 que vigilamos.", size=23),
                   safe_text("¿Dónde están las anomalías?", size=25, color=YELLOW, weight=BOLD)
                   ).arrange(DOWN, buff=0.12).move_to([0, -2.75, 0])
        self.play(FadeIn(q))
        self.t_head, self.t_ch, self.t_mid = head, ch, q
        self.t_all = VGroup(ch, seps, dlabs, shade, hist, day7)

    def global_view(self) -> None:
        self.beat("36")
        ch = self.t_ch
        n = DAYS * 24
        self.t_head = self.swap_heading(self.t_head, "Vista global",
                                        "Todas las horas en una misma bolsa", PINK)
        up = G_MEAN + 3 * G_SD
        line = ch.hline(up, RED, 2.5)
        lab = safe_text(f"media + 3$s$ = {up:.1f}", size=18, color=RED).next_to(
            ch.p(0, up), UR, buff=0.06)
        spike = pt(ANOM, 0.12).move_to(ch.p(n - 24 + SPIKE_H, DAY7[SPIKE_H]))
        ctx = pt("q", 0.12).move_to(ch.p(n - 24 + CTX_H, DAY7[CTX_H]))
        self.play(FadeOut(self.t_mid), Create(line), FadeIn(lab))
        self.play(GrowFromCenter(spike))
        self.play(GrowFromCenter(ctx))
        txt = VGroup(
            safe_text(f"13 h: 100 → $z$ = {GZ_SPIKE:.2f}  ✓ detectado", size=22, color=RED),
            safe_text(f"3 h: 52 → $z$ = {GZ_CTX:.2f}  ✗ «normal»: es el nivel de mediodía", size=22,
                      color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([0, -2.75, 0])
        self.play(FadeIn(txt))
        self.t_mid = VGroup(line, lab, spike, ctx, txt)

    def expected(self) -> None:
        self.beat("37")
        self.t_head = self.swap_heading(self.t_head, "Contexto",
                                        "¿Qué se espera a esta hora?", TEAL)
        self.play(FadeOut(self.t_mid), FadeOut(self.t_all))
        ch = Chart((0, 23), (0, 110), width=7.6, height=1.95, center=(-2.55, 0.75, 0),
                   ylabel="visitas (miles)", yticks=[0, 50, 100])
        hours = np.arange(24)
        faint = VGroup(*[ch.polyline(hours, HIST[d], BLUE, 1.5).set_stroke(opacity=0.35)
                         for d in range(DAYS - 1)])
        base = DashedVMobject(ch.polyline(hours, BASE, TEAL, 4), num_dashes=60)
        day = ch.polyline(hours, DAY7, INK, 3)
        dots = VGroup(*[pt("a" if h in (CTX_H, SPIKE_H) else "q", 0.07 if h not in (CTX_H, SPIKE_H) else 0.1)
                        .move_to(ch.p(h, DAY7[h])) for h in hours])
        self.play(FadeIn(ch), FadeIn(faint))
        self.play(Create(base), run_time=1.2)
        self.play(Create(day), FadeIn(dots))
        txt = VGroup(
            tex(r"\hat{x}_t = \operatorname{mediana}\{\text{misma hora, días 1–6}\}", size=27,
                color=TEAL),
            tex(r"r_t = x_t - \hat{x}_t", size=34),
            safe_text(f"3 h: esperado {BASE[CTX_H]:.1f}, observado 52", size=21, color=RED),
            safe_text(f"13 h: esperado {BASE[SPIKE_H]:.1f}, observado 100", size=21, color=RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([4.3, 1.0, 0])
        if txt.get_right()[0] > 6.75:
            txt.shift(LEFT * (txt.get_right()[0] - 6.75))
        self.play(Write(txt[0]))
        self.play(Write(txt[1]), FadeIn(txt[2:]))
        self.t_top = VGroup(ch, faint, base, day, dots)
        self.t_mid = txt

    def residuals(self) -> None:
        self.beat("38")
        self.t_head = self.swap_heading(self.t_head, "Residuos",
                                        "Puntuación robusta del residuo", TEAL)
        ch = Chart((-0.5, 23.5), (-4, 24), width=7.6, height=2.0, center=(-2.55, -2.0, 0),
                   ylabel="$z_t$", yticks=[0, 10, 20])
        bars = VGroup()
        for h, z in enumerate(Z7):
            col = RED if abs(z) > Z_CUT else (ORANGE if COL_A <= h <= COL_B else BLUE)
            bars.add(Polygon(ch.p(h - 0.35, 0), ch.p(h + 0.35, 0), ch.p(h + 0.35, z),
                             ch.p(h - 0.35, z), stroke_width=0, fill_color=col, fill_opacity=0.85))
        thr = ch.hline(Z_CUT, YELLOW, 2.5)
        tlab = safe_text(f"3.5", size=16, color=YELLOW).next_to(ch.p(23.5, Z_CUT), RIGHT, buff=0.08)
        zero = ch.hline(0, GRID, 1.5, dashed=False)
        hl = VGroup(*[safe_text(f"{h} h", size=15, color=MUTED).next_to(ch.p(h, -4), DOWN, buff=0.06)
                      for h in (0, 6, 12, 18, 23)])
        self.play(FadeOut(self.t_mid))
        txt = VGroup(
            tex(r"z_t = \frac{r_t}{\hat\sigma}", size=38),
            safe_text(f"$\\hat\\sigma$ = {SIGMA:.2f}: 1.4826 × MAD", size=21, color=MUTED),
            safe_text("de los residuos del historial", size=21, color=MUTED),
            safe_text(f"Alerta si $|z_t|$ > {Z_CUT}", size=23, color=YELLOW, weight=BOLD),
            safe_text(f"3 h: $z$ = {Z7[CTX_H]:.1f}   13 h: $z$ = {Z7[SPIKE_H]:.1f}", size=23,
                      color=RED, weight=BOLD),
            safe_text(f"17–22 h: $z$ entre {Z7[COL_A:COL_B + 1].min():.1f} y "
                      f"{Z7[COL_A:COL_B + 1].max():.1f}: ninguna alerta", size=20, color=ORANGE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([4.3, -0.9, 0])
        if txt.get_right()[0] > 6.75:
            txt.shift(LEFT * (txt.get_right()[0] - 6.75))
        self.play(FadeIn(ch), FadeIn(zero), FadeIn(hl), Write(txt[0]), FadeIn(txt[1:3]))
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.04), run_time=1.6)
        self.play(Create(thr), FadeIn(tlab), FadeIn(txt[3]))
        self.play(FadeIn(txt[4]))
        self.play(FadeIn(txt[5]))
        self.t_bot = VGroup(ch, bars, thr, tlab, zero, hl)
        self.t_bch = ch
        self.t_mid = txt

    def collective(self) -> None:
        self.beat("39")
        self.t_head = self.swap_heading(self.t_head, "Anomalía colectiva",
                                        "Seis desvíos del mismo signo", ORANGE)
        ch = self.t_bch
        self.play(FadeOut(self.t_mid))
        txt = VGroup(
            safe_text(f"Ventana de $w$ = {W} horas", size=23, weight=BOLD, color=PINK),
            tex(r"\bar z_t = \frac{\tfrac1w\sum_{i=0}^{w-1} r_{t-i}}{\hat\sigma/\sqrt{w}}", size=34),
            safe_text(f"$\\hat\\sigma/\\sqrt{{w}}$ = {SIGMA_W:.2f}: el promedio tiene menos ruido",
                      size=19, color=MUTED),
            safe_text("(las puntuales ya marcadas se excluyen)", size=18, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([4.3, -0.55, 0])
        if txt.get_right()[0] > 6.75:
            txt.shift(LEFT * (txt.get_right()[0] - 6.75))
        self.play(FadeIn(txt[0]), Write(txt[1]), FadeIn(txt[2:]))
        s = ValueTracker(0)

        def win():
            a = int(round(s.get_value()))
            return Rectangle(width=ch.p(a + W - 0.5, 0)[0] - ch.p(a - 0.5, 0)[0],
                             height=ch.axes.height + 0.1, stroke_color=PINK, stroke_width=3,
                             fill_color=PINK, fill_opacity=0.12).move_to(
                [(ch.p(a + W - 0.5, 0)[0] + ch.p(a - 0.5, 0)[0]) / 2, ch.axes.get_center()[1], 0])

        cache = [safe_text(f"$\\bar z$ = {v:.1f}", size=26, color=RED if v > Z_CUT else INK,
                           weight=BOLD).move_to([4.3, -2.75, 0]) for v in ZW7]

        def readout():
            return cache[int(round(s.get_value()))].copy()

        box = always_redraw(win)
        val = always_redraw(readout)
        self.play(FadeIn(box), FadeIn(val))
        self.play(s.animate.set_value(COL_A), run_time=4.0, rate_func=linear)
        self.wait(0.4)
        box.clear_updaters()
        val.clear_updaters()
        flag = safe_text("17–22 h: alerta colectiva", size=22, color=RED, weight=BOLD
                         ).next_to(val, UP, buff=0.18)
        self.play(FadeIn(flag), Indicate(val, color=RED))
        self.t_mid = VGroup(txt, box, val, flag)

    def windows(self) -> None:
        self.beat("40")
        self.start("Series de tiempo en la práctica", "Ventanas como vectores", PINK)
        ch = Chart((0, 23), (0, 110), width=5.0, height=1.9, center=(-3.9, 1.1, 0))
        hours = np.arange(24)
        line = ch.polyline(hours, DAY7, INK, 3)
        win = Rectangle(width=ch.p(17.5, 0)[0] - ch.p(11.5, 0)[0], height=2.0, stroke_color=PINK,
                        stroke_width=3, fill_color=PINK, fill_opacity=0.12).move_to(
            [(ch.p(17.5, 0)[0] + ch.p(11.5, 0)[0]) / 2, ch.axes.get_center()[1], 0])
        vec = tex(r"(x_{t-5},\, x_{t-4},\, \dots,\, x_t) \in \mathbb{R}^6", size=32, color=PINK
                  ).move_to([2.6, 1.1, 0])
        a1 = Arrow(win.get_right(), vec.get_left(), buff=0.15, color=PINK, stroke_width=4)
        det = VGroup(*[pill(t, c, size=20, width=3.4) for t, c in
                       [("Mahalanobis", PURPLE), ("LOF", ORANGE), ("Isolation Forest", PINK)]]
                     ).arrange(RIGHT, buff=0.2)
        det.scale_to_fit_width(min(det.width, 7.4)).move_to([2.7, -0.1, 0])
        a2 = Arrow(vec.get_bottom(), det.get_top(), buff=0.1, color=MUTED, stroke_width=3)
        self.play(FadeIn(ch), Create(line))
        self.play(FadeIn(win))
        self.play(GrowArrow(a1), Write(vec))
        self.play(GrowArrow(a2), FadeIn(det))
        tips = VGroup(*[pill(t, c, size=19, width=12.6) for t, c in [
            ("$\\hat{x}_t$ de un pronóstico: media móvil, estacional, ARIMA/ETS o una red", TEAL),
            ("Validar en el tiempo: ajustar con el pasado y evaluar con el futuro, sin barajar", YELLOW),
            ("Lo normal deriva: reajustar la línea base y el umbral periódicamente", ORANGE),
            ("Alertas consecutivas = un evento; umbral según la capacidad de revisión", RED),
        ]]).arrange(DOWN, buff=0.13).move_to([0, -2.05, 0])
        self.play(LaggedStart(*[FadeIn(t, shift=UP * 0.08) for t in tips], lag_ratio=0.25),
                  run_time=2.0)
