"""Acto 6 · Guía de elección, ejercicio y cierre."""
from __future__ import annotations

from math import sqrt

from manim import *

from sections.data import D_CUT, EX_A, EX_B, MU_REF, S_REF, maha
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PINK, PURPLE, RED, TEAL,
                            YELLOW, card, pill, safe_text, table, tex)


class CloseSection:
    def close(self) -> None:
        self.guide()
        self.exercise()
        self.solution()
        self.summary()

    def guide(self) -> None:
        self.beat("41")
        self.start("Guía de elección", "¿Qué detector usar?", GREEN)
        rows = [["Situación", "Detector", "Costo aproximado"],
                ["Una variable, explicación simple", "$z$ robusta, cercas de Tukey", "$O(n)$"],
                ["Pocas variables, nube elíptica", "Mahalanobis robusta (MCD)", "$O(np^2 + p^3)$"],
                ["Grupos de densidades distintas", "LOF, HDBSCAN (GLOSH)", "$O(n^2)$ sin índice"],
                ["Muchos casos o variables", "Isolation Forest", "$O(t\\,\\psi\\log\\psi + n\\,t\\log\\psi)$"],
                ["Sólo datos normales de referencia", "novedades: LOF, One-Class SVM", "según el método"],
                ["Series de tiempo", "residuo de un pronóstico + ventanas", "$O(n)$ por paso"]]
        tb = table(rows, col_widths=[4.6, 4.5, 3.6], size=20, row_h=0.62,
                   colors=[[INK, GREEN, MUTED]] * 6).move_to([0, 0.05, 0])
        self.play(FadeIn(tb[0]), FadeIn(tb[-1]))
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.1) for r in tb[1:-1]], lag_ratio=0.2),
                  run_time=2.4)
        msg = safe_text("Combinar detectores y revisar a mano: una anomalía es una hipótesis",
                        size=21, color=YELLOW, weight=BOLD).move_to([0, -3.15, 0])
        self.play(FadeIn(msg))

    def exercise(self) -> None:
        self.beat("42")
        self.start("Ejercicio", "Dos lecturas nuevas del sensor", YELLOW)
        given = VGroup(
            safe_text("Referencia limpia (las 9 lecturas buenas):", size=23, color=MUTED),
            tex(r"\bar{\mathbf{x}} = (68,\,136),\qquad S^{-1} = \frac{1}{29}"
                r"\begin{pmatrix}117&-59\\-59&30\end{pmatrix}", size=34),
            safe_text(f"Umbral: $d_M$ > {D_CUT:.2f}", size=23, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([0, 1.25, 0])
        self.play(FadeIn(given[0]), Write(given[1]), FadeIn(given[2]))
        qs = VGroup(
            pill(f"A · {EX_A[0]} °C y {EX_A[1]} kPa", BLUE, size=24, width=5.4),
            pill(f"B · {EX_B[0]} °C y {EX_B[1]} kPa", GREEN, size=24, width=5.4),
        ).arrange(RIGHT, buff=0.5).move_to([0, -0.6, 0])
        self.play(LaggedStart(*[FadeIn(q, shift=UP * 0.1) for q in qs], lag_ratio=0.3))
        ask = VGroup(
            safe_text("1 · Calcula $d_M$ de cada una. ¿Cuál es anómala?", size=22),
            safe_text("2 · ¿La detectaría una puntuación $z$ por variable?", size=22),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([0, -1.95, 0])
        stop = safe_text("PAUSA · resuélvelo antes de continuar", size=22, color=YELLOW,
                         weight=BOLD).move_to([0, -3.12, 0])
        self.play(FadeIn(ask), FadeIn(stop))

    def solution(self) -> None:
        self.beat("43")
        self.start("Solución", "El término cruzado decide", YELLOW)
        da, db = maha(EX_A, MU_REF, S_REF), maha(EX_B, MU_REF, S_REF)
        left = VGroup(
            safe_text("A: $\\boldsymbol\\delta$ = (4, 14)", size=24, color=BLUE, weight=BOLD),
            tex(r"d_M^2 = \frac{117(16) - 2(59)(4)(14) + 30(196)}{29}", size=28),
            tex(r"= \frac{1872 - 6608 + 5880}{29} = \frac{1144}{29} = 39.4", size=28),
            tex(rf"d_M = {da:.2f} > {D_CUT:.2f}\ \Rightarrow\ \text{{anómala}}", size=30, color=RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        right = VGroup(
            safe_text("B: $\\boldsymbol\\delta$ = (−3, −6)", size=24, color=GREEN, weight=BOLD),
            tex(r"d_M^2 = \frac{117(9) - 2(59)(-3)(-6) + 30(36)}{29}", size=28),
            tex(r"= \frac{1053 - 2124 + 1080}{29} = \frac{9}{29} = 0.31", size=28),
            tex(rf"d_M = {db:.2f}\ \Rightarrow\ \text{{normal}}", size=30, color=GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        cols = VGroup(left, right).arrange(RIGHT, buff=0.7, aligned_edge=UP)
        cols.scale_to_fit_width(12.2).move_to([0, 0.35, 0])
        for col in (left, right):
            self.play(LaggedStart(*[FadeIn(m) for m in col], lag_ratio=0.35), run_time=2.0)
        z = VGroup(
            safe_text("2 · Con la referencia, A tiene $z_T$ = 0.73 y $z_P$ = 1.29: ninguna regla univariada la ve.",
                      size=20),
            safe_text("A 72 °C se esperan unos 144 kPa; 150 está por encima de lo que dicta la correlación.",
                      size=20, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([0, -2.7, 0])
        self.play(FadeIn(z))

    def summary(self) -> None:
        self.beat("44")
        self.start("Cierre", "Lo esencial", GREEN)
        items = [
            ("Anomalía: otro mecanismo; puntual, contextual o colectiva", RED),
            ("Densidad: $p(\\mathbf{x}) < \\varepsilon$; la gaussiana multivariada ve correlaciones", TEAL),
            ("Mahalanobis sufre enmascaramiento ($d_M$ 2.76 → 12.17): usar MCD", PURPLE),
            ("Global contra local: vecinos e Isolation Forest frente a LOF ($p$: 3.21)", ORANGE),
            ("Evaluar con precisión, exhaustividad y $F_1$; nunca con exactitud", YELLOW),
            ("Series: residuo contra lo esperado y ventanas para lo colectivo", PINK),
        ]
        rows = VGroup(*[pill(t, c, size=21, width=12.4) for t, c in items]
                      ).arrange(DOWN, buff=0.17).move_to([0, -0.1, 0])
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rows], lag_ratio=0.22),
                  run_time=2.6)
        q = safe_text("¿Raro respecto a qué? Cada detector responde distinto.", size=23,
                      color=INK, weight=BOLD).move_to([0, -3.1, 0])
        self.play(FadeIn(q))
