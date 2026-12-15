"""Acto 3 · Evaluar un detector con pocas etiquetas y elegir rasgos (diapositivas de A. Ng)."""
from __future__ import annotations

import numpy as np
from manim import *

from sections.data import ACC_ALL_NORMAL, ENGINES, EV_F1, EV_FN, EV_FP, EV_PREC, EV_REC, EV_TP
from sections.plot import Chart
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, RED,
                            TEAL, YELLOW, card, pill, safe_text, table, tex)


class EvalSection:
    def evaluation(self) -> None:
        self.split()
        self.metrics()
        self.features()

    def split(self) -> None:
        self.beat("23")
        self.start("Evaluar con pocas etiquetas", "10 000 motores buenos y 20 defectuosos", ORANGE)
        e = ENGINES
        unit = 11.0 / (e["train"] + e["cv_good"] + e["test_good"])
        y0 = 1.25
        segs = [("Entrenamiento", e["train"], 0, BLUE, "sólo buenos: ajustar $p(\\mathbf{x})$"),
                ("Validación", e["cv_good"], e["cv_bad"], TEAL, "elegir $\\varepsilon$ y los rasgos"),
                ("Prueba", e["test_good"], e["test_bad"], PURPLE, "estimar el desempeño final")]
        x = -6.0
        widths = [5.4, 3.3, 3.3]
        blocks = VGroup()
        for (name, good, bad, col, role), w in zip(segs, widths):
            r = Rectangle(width=w, height=0.9, stroke_color=col, stroke_width=2,
                          fill_color=col, fill_opacity=0.25)
            r.move_to([x + w / 2, y0, 0])
            nm = safe_text(name, size=22, color=col, weight=BOLD).next_to(r, UP, buff=0.15)
            cnt = VGroup(safe_text(f"{good} buenos", size=20, color=INK))
            if bad:
                cnt.add(safe_text(f"+ {bad} defectuosos", size=18, color=RED))
            cnt.arrange(DOWN, buff=0.06).move_to(r)
            rl = safe_text(role, size=18, color=MUTED, max_width=w - 0.15).next_to(r, DOWN, buff=0.18)
            g = VGroup(r, nm, cnt, rl)
            if bad:
                reds = VGroup(*[Square(0.11).set_stroke(RED, 1.5).set_fill(RED, 0.9).rotate(PI / 4)
                                for _ in range(bad)]).arrange(RIGHT, buff=0.05)
                reds.next_to(r, DOWN, buff=0.65)
                g.add(reds)
            blocks.add(g)
            x += w + 0.08
        for b in blocks:
            self.play(FadeIn(b, shift=UP * 0.1), run_time=0.7)
        notes = VGroup(
            safe_text("Los 20 defectuosos no se usan para ajustar: sólo para elegir y medir", size=21),
            safe_text("Bloques no a escala. Validación y prueba: conjuntos distintos",
                      size=19, color=MUTED),
            safe_text("Con $y = 1$ para anómalo y $y = 0$ para normal", size=19, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([0, -2.05, 0])
        self.play(FadeIn(notes))

    def metrics(self) -> None:
        self.beat("24")
        self.start("Métricas", "La exactitud engaña", ORANGE)
        acc = VGroup(
            safe_text("Predecir «todo es normal» en validación:", size=24, weight=BOLD),
            tex(rf"\text{{exactitud}} = \frac{{2000}}{{2010}} = {100 * ACC_ALL_NORMAL:.1f}\,\%",
                size=38, color=RED),
            safe_text("y no detecta ni un solo motor defectuoso", size=21, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([-3.2, 1.15, 0])
        self.play(FadeIn(acc[0]), Write(acc[1]))
        self.play(FadeIn(acc[2]))
        # matriz de confusión ilustrativa
        cells = [[(f"VP = {EV_TP}", GREEN), (f"FN = {EV_FN}", RED)],
                 [(f"FP = {EV_FP}", RED), ("VN = 1996", GREEN)]]
        grid = VGroup()
        for i, row in enumerate(cells):
            for j, (t, c) in enumerate(row):
                box = Rectangle(width=2.0, height=0.85, stroke_color=c, stroke_width=2,
                                fill_color=c, fill_opacity=0.14)
                box.move_to([j * 2.05, -i * 0.9, 0])
                grid.add(VGroup(box, safe_text(t, size=22, color=INK, weight=BOLD).move_to(box)))
        heads = VGroup(safe_text("predice anomalía", size=16, color=MUTED).next_to(grid[0], UP, buff=0.1),
                       safe_text("predice normal", size=16, color=MUTED).next_to(grid[1], UP, buff=0.1),
                       safe_text("anómalo", size=16, color=MUTED).next_to(grid[0], LEFT, buff=0.15),
                       safe_text("normal", size=16, color=MUTED).next_to(grid[2], LEFT, buff=0.15))
        conf = VGroup(grid, heads).move_to([3.6, 1.15, 0])
        title = safe_text("Un umbral $\\varepsilon$ en validación (ilustrativo)", size=20,
                          color=MUTED).next_to(conf, UP, buff=0.2)
        self.play(FadeIn(title), FadeIn(conf))
        mets = VGroup(
            tex(rf"\text{{precisión}} = \frac{{VP}}{{VP+FP}} = \frac{{{EV_TP}}}{{{EV_TP + EV_FP}}} = {EV_PREC:.2f}",
                size=30, color=TEAL),
            tex(rf"\text{{exhaustividad}} = \frac{{VP}}{{VP+FN}} = \frac{{{EV_TP}}}{{{EV_TP + EV_FN}}} = {EV_REC:.2f}",
                size=30, color=TEAL),
            tex(rf"F_1 = \frac{{2PR}}{{P+R}} = {EV_F1:.2f}", size=30, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([-2.4, -1.75, 0])
        self.play(LaggedStart(*[Write(m) for m in mets], lag_ratio=0.4), run_time=2.4)
        side = VGroup(
            safe_text("Elegir $\\varepsilon$ que maximice $F_1$", size=21, color=YELLOW, weight=BOLD),
            safe_text("Sin decisión fija: precisión en los", size=19, color=MUTED),
            safe_text("primeros $N$ y área bajo la curva PR", size=19, color=MUTED),
            safe_text("Umbral práctico: cuántas alertas", size=19, color=MUTED),
            safe_text("puede revisar el equipo al día", size=19, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([4.1, -1.8, 0])
        self.play(FadeIn(side))

    def features(self) -> None:
        self.beat("25")
        self.start("Elegir rasgos", "Transformar y crear rasgos", ORANGE)
        # histograma sesgado y su logaritmo
        rng = np.random.default_rng(2)
        raw = rng.lognormal(0.6, 0.6, 600)
        ch1 = Chart((0, 9), (0, 1), width=4.0, height=2.0, center=(-4.1, 0.75, 0),
                    xlabel="$x$", ylabel="frecuencia")
        ch2 = Chart((-1.5, 3.0), (0, 1), width=4.0, height=2.0, center=(1.15, 0.75, 0),
                    xlabel="$\\log x$")

        def bars(ch, vals, lo, hi, nb, col):
            h, edges = np.histogram(vals, bins=nb, range=(lo, hi))
            h = h / h.max() * 0.95
            g = VGroup()
            for k in range(nb):
                g.add(Polygon(ch.p(edges[k], 0), ch.p(edges[k + 1], 0), ch.p(edges[k + 1], h[k]),
                              ch.p(edges[k], h[k]), stroke_color=col, stroke_width=1,
                              fill_color=col, fill_opacity=0.5))
            return g

        b1 = bars(ch1, raw, 0, 9, 18, BLUE)
        b2 = bars(ch2, np.log(raw), -1.5, 3.0, 18, TEAL)
        arrow = Arrow(ch1.get_right() + RIGHT * 0.05, ch2.get_left() + LEFT * 0.05, buff=0.1,
                      color=TEAL, stroke_width=4)
        cap = VGroup(safe_text("Rasgo no gaussiano", size=22, color=BLUE, weight=BOLD),
                     safe_text("→ $\\log(x + c)$, $x^{1/2}$, $x^{1/3}$", size=21, color=TEAL)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([4.95, 0.95, 0])
        self.play(FadeIn(ch1), FadeIn(b1))
        self.play(GrowArrow(arrow), FadeIn(ch2), FadeIn(b2), FadeIn(cap))
        box = card(12.6, 2.2, ORANGE).move_to([0, -2.0, 0])
        err = VGroup(
            safe_text("Análisis de errores: si una anomalía obtiene $p(\\mathbf{x})$ alta, ¿qué la distingue?",
                      size=21, weight=BOLD),
            safe_text("Centro de datos: una máquina atascada tiene CPU alta y tráfico de red bajo.",
                      size=20, color=MUTED),
            tex(r"x_5 = \frac{\text{carga de CPU}}{\text{tráfico de red}}", size=32, color=ORANGE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(box)
        self.play(FadeIn(box), FadeIn(err[:2]))
        self.play(Write(err[2]))
