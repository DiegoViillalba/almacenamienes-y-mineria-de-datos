"""Acto 8 · Comparación, ejercicio y cierre (estados 61–63)."""
from __future__ import annotations

import numpy as np
from manim import *

from sections import data as D
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, RED,
                            TEAL, YELLOW, card, pill, safe_text, table, tex)


class CloseSection:
    def compare(self) -> None:
        self.beat("61")
        self.start("Comparar", "Árbol, bagging, bosque y boosting", YELLOW)
        rows = [
            ["", "Árbol", "Bagging", "Bosque aleatorio", "Boosting / XGBoost"],
            ["árboles", "uno, podado", "grandes, sin podar", "grandes, $m$ variables", "pequeños, en cadena"],
            ["reduce", "—", "varianza", "varianza y $\\rho$", "sesgo"],
            ["entrenamiento", "rápido", "en paralelo", "en paralelo", "secuencial"],
            ["más árboles", "—", "no sobreajusta", "no sobreajusta", "puede sobreajustar"],
            ["ajustar", "$\\alpha$", "$B$", "$B$, $m$", "$\\eta$, rondas, $\\lambda$, $\\gamma$"],
            ["interpretable", "sí", "importancia", "importancia", "importancia"],
        ]
        cols = [[MUTED, ORANGE, GREEN, TEAL, PURPLE]] * (len(rows) - 1)
        tab = table(rows, col_widths=[2.3, 2.2, 2.6, 2.9, 3.2], size=20, row_h=0.62,
                    colors=[[MUTED, INK, INK, INK, INK]] * (len(rows) - 1))
        for j, c in enumerate([MUTED, ORANGE, GREEN, TEAL, PURPLE]):
            tab[0][j].set_color(c)
        tab.move_to([0, -0.4, 0])
        self.play(FadeIn(tab[0]), Create(tab[-1]))
        for r in tab[1:-1]:
            self.play(FadeIn(r, shift=UP * 0.08), run_time=0.45)
        tip = safe_text("primer intento rápido: un bosque aleatorio, casi sin ajuste", size=20,
                        color=YELLOW, weight=BOLD).move_to([0, -2.95, 0])
        self.play(FadeIn(tip))

    def exercise(self) -> None:
        self.beat("62")
        self.start("Ejercicio", "Pausa y calcula", RED)
        ex = D.exercise()
        qs = [
            ("1", "Nodo (6 No, 6 Sí) → (5, 1) y (1, 5). ¿Cuánto baja el Gini?",
             f"{ex['g_parent']:.1f} → {ex['g_split']:.3f}  (baja {ex['drop']:.3f})", BLUE),
            ("2", f"$B$ = {D.EX_B} árboles, $\\sigma^2$ = {D.EX_S2:g}, $\\rho$ = {D.EX_RHO}. "
                  "¿Varianza del promedio? ¿Y su piso?",
             f"{ex['var']:.3f}  ·  piso {ex['var_inf']:.1f}", GREEN),
            ("3", f"Hoja con $G$ = {D.EX_G:g}, $H$ = {D.EX_H:g}, $\\lambda$ = 1. ¿Peso? ¿Y sin $\\lambda$?",
             f"$w^*$ = {ex['w']:.1f}  ·  sin $\\lambda$: {ex['w0']:.1f}", PURPLE),
        ]
        rows, answers = VGroup(), VGroup()
        for n, q, a, c in qs:
            num = VGroup(Circle(radius=0.27, color=c, fill_opacity=0.2, stroke_width=3),
                         safe_text(n, size=22, color=c, weight=BOLD))
            qt = safe_text(q, size=22, max_width=10.8)
            row = VGroup(num, qt).arrange(RIGHT, buff=0.3)
            rows.add(row)
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.85).move_to([-0.2, 0.5, 0])
        for row, (n, q, a, c) in zip(rows, qs):
            ans = safe_text(a, size=23, color=c, weight=BOLD).next_to(row[1], DOWN, buff=0.15
                                                                      ).align_to(row[1], LEFT)
            answers.add(ans)
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.1) for r in rows], lag_ratio=0.3))
        stop = safe_text("PAUSA EL VIDEO · resuelve antes de continuar", size=22, color=YELLOW,
                         weight=BOLD).move_to([0, -2.85, 0])
        self.play(FadeIn(stop))
        self.wait(0.4)
        self.next_slide(notes="E62 (continuación) · Revela la respuesta 1.")
        self.play(FadeOut(stop), FadeIn(answers[0]))
        self.wait(0.4)
        self.next_slide(notes="E62 (continuación) · Revela la respuesta 2.")
        self.play(FadeIn(answers[1]))
        self.wait(0.4)
        self.next_slide(notes="E62 (continuación) · Revela la respuesta 3.")
        self.play(FadeIn(answers[2]))

    def closing(self) -> None:
        self.beat("63")
        self.start("Cierre", "Cinco ideas para llevarte", TEAL)
        ideas = [
            ("Un árbol es una superficie en escalones hecha de preguntas de sí o no", ORANGE),
            ("Se crece de forma voraz y se poda con $\\mathrm{RSS} + \\alpha|T|$ y validación cruzada", BLUE),
            ("Gini y entropía son cóncavas: sí ven la pureza que el error ignora", GREEN),
            ("Promediar baja la varianza; sortear variables baja el piso $\\rho\\sigma^2$", TEAL),
            ("Boosting suma árboles que corrigen residuos; XGBoost usa $g$, $h$, $\\lambda$ y $\\gamma$", PURPLE),
        ]
        rows = VGroup(*[pill(f"{i}. {t}", c, size=21, width=12.4) for i, (t, c) in enumerate(ideas, 1)]
                      ).arrange(DOWN, buff=0.2).move_to([0, -0.15, 0])
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rows], lag_ratio=0.3),
                  run_time=2.6)
        thanks = safe_text("Gracias · Almacenes y Minería de Datos · Facultad de Ciencias, UNAM",
                           size=20, color=MUTED).move_to([0, -2.9, 0])
        self.play(FadeIn(thanks))

    def act_close(self) -> None:
        self.compare()
        self.exercise()
        self.closing()
