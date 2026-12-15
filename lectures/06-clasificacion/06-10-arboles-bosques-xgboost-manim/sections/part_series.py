"""Estructura de la serie: dos videos de «Árboles y bosques».

Cada video abre con una portada y una diapositiva de objetivos con la pregunta
guía y el mapa de la serie, y termina con un resumen. Todo el texto de títulos y
objetivos vive en ``VIDEOS`` (el guion de YouTube lo comprueba contra este archivo).
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections import data as D
from sections.surface import Stage3D
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK, RED, TEAL,
                            YELLOW, card, pill, safe_text)

SERIES = "Árboles y bosques"

VIDEOS = {
    1: dict(
        n="1/2", color=TEAL,
        topic=["Árboles de decisión:", "regiones, poda", "e impureza"],
        short="Árboles de decisión: regiones, poda e impureza",
        chip="1 · Árboles de decisión",
        question="¿Cómo puede una pila\nde preguntas de sí o no\naproximar una función?",
        objectives=[
            ("Leer", "un árbol como partición en cajas y como superficie en escalones"),
            ("Construir", "un árbol de regresión con el algoritmo voraz que minimiza el RSS"),
            ("Podar", "con costo-complejidad y elegir $\\alpha$ por validación cruzada"),
            ("Explicar", "por qué clasificar con Gini o entropía y no con el error"),
        ],
        prereq="media, varianza y la idea de sobreajuste",
    ),
    2: dict(
        n="2/2", color=GREEN,
        topic=["Bagging, bosques", "aleatorios e", "introducción a XGBoost"],
        short="Bagging, bosques aleatorios e introducción a XGBoost",
        chip="2 · Bagging, bosques y XGBoost",
        question="Si un árbol es inestable,\n¿cómo convertimos muchos\nárboles inestables en un\nmodelo estable?",
        objectives=[
            ("Explicar", "por qué promediar reduce la varianza y cómo ayuda el bootstrap"),
            ("Calcular", "la varianza de un promedio correlacionado y su piso $\\rho\\sigma^2$"),
            ("Estimar", "el error fuera de la bolsa y la importancia de cada variable"),
            ("Escribir", "la primera ronda de XGBoost: $g$, $h$, peso de hoja y ganancia"),
        ],
        prereq="Video 1: árboles, RSS, Gini y poda",
    ),
}

NEXT_TEXT = {1: "Siguiente · Video 2/2: Bagging, bosques aleatorios e introducción a XGBoost"}


def series_strip(current: int, y: float = -3.08) -> VGroup:
    chips = VGroup()
    for k, v in VIDEOS.items():
        on = k == current
        chip = pill(v["chip"], v["color"] if on else MUTED, width=5.0, size=18)
        chip[0].set_fill(v["color"] if on else PANEL, 0.22 if on else 0.5)
        chip[0].set_stroke(v["color"] if on else GRID, 3 if on else 1.4)
        chips.add(chip)
    return chips.arrange(RIGHT, buff=0.3).move_to([0, y, 0])


class SeriesSection:
    def _art(self, part: int) -> VGroup:
        """Arte de portada: la superficie del árbol (1) o la de un bosque (2)."""
        st = Stage3D(D.YEARS_RANGE, D.HITS_RANGE, (4.4, 7.2), origin=(3.6, -1.3, 0),
                     wx=3.9, wy=3.9, zh=2.3)
        az, el = -0.78, 0.55
        if part == 1:
            f = lambda a, h: D.predict(D.PLAYER_TREE3, np.column_stack([a, h]))
            surf = st.steps(f, az, el, ORANGE, n=14, breaks_x=[D.T_YEARS], breaks_y=[120])
        else:
            f = lambda a, h: D.bag_predict(D.PLAYER_BAG, np.column_stack([a, h]), 25)
            surf = st.steps(f, az, el, GREEN, n=26, edges=False)
        return VGroup(st.floor(az, el), surf)

    def _drop_branding(self) -> None:
        if self.branding is not None and self.branding in self.mobjects:
            self.remove(self.branding)

    def series_cover(self, part: int) -> None:
        v = VIDEOS[part]
        self.clear()
        self._drop_branding()
        L = -6.25
        logo = self.logo_lockup(width=3.3).move_to([L + 1.65, 3.05, 0])
        rule = Line([L, 2.45, 0], [L + 1.1, 2.45, 0], color=RED, stroke_width=5)
        eyebrow = safe_text(f"CLASIFICACIÓN  ·  VIDEO {v['n']}", size=22, color=v["color"],
                            weight=BOLD)
        title = safe_text(f"{SERIES} ({v['n']})", size=44, weight=BOLD)
        topic = VGroup(*[safe_text(t, size=36, weight=BOLD, color=RED) for t in v["topic"]]
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        block = VGroup(eyebrow, title, topic).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        block.move_to([0, 0.05, 0]).align_to(Line([L, 0, 0], [L, 1, 0]), LEFT)
        author = VGroup(
            safe_text("Almacenes y Minería de Datos", size=24, color=INK, weight=BOLD),
            safe_text("Diego Villalba  ·  Facultad de Ciencias  ·  UNAM", size=20, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        author.align_to(block, LEFT).to_edge(DOWN, buff=0.55)
        cover = Group(rule, block, author, logo, self._art(part))
        self.play(FadeIn(cover, shift=UP * 0.16), run_time=0.8)

    def objectives(self, part: int) -> None:
        v = VIDEOS[part]
        self.clear()
        if self.branding is None:
            self.add_branding()
        elif self.branding not in self.mobjects:
            self.add(self.branding)
        head = self.heading(f"Video {v['n']} · Objetivos", "Al terminar podrás…", v["color"])
        self.play(FadeIn(head), run_time=0.35)
        rows = VGroup()
        for verb, rest in v["objectives"]:
            line = VGroup(safe_text(verb, size=26, color=v["color"], weight=BOLD),
                          safe_text(rest, size=23, color=INK, max_width=7.1)
                          ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
            bar = Rectangle(width=0.07, height=line.height + 0.08, stroke_width=0,
                            fill_color=v["color"], fill_opacity=1)
            rows.add(VGroup(bar, line).arrange(RIGHT, buff=0.22))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        rows.move_to([-2.4, -0.2, 0]).align_to([-6.2, 0, 0], LEFT)
        qcard = card(4.8, 2.9, v["color"]).move_to([4.0, 0.55, 0])
        qtitle = safe_text("PREGUNTA GUÍA", size=19, color=v["color"], weight=BOLD)
        qbody = VGroup(*[safe_text(t, size=25, color=INK, weight=BOLD)
                         for t in v["question"].split("\n")]
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        qg = VGroup(qtitle, qbody).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        qg.scale_to_fit_width(min(qg.width, 4.3)).move_to(qcard)
        pre = safe_text(f"Necesitas: {v['prereq']}", size=18, color=MUTED, max_width=4.8
                        ).next_to(qcard, DOWN, buff=0.25)
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.15) for r in rows], lag_ratio=0.3),
                  run_time=2.0)
        self.play(FadeIn(qcard), FadeIn(qg), FadeIn(pre))
        self.play(FadeIn(series_strip(part)))

    def video_summary(self, part: int) -> None:
        v = VIDEOS[part]
        self.start(f"Resumen · Video {v['n']}", "Lo esencial de este video", v["color"])
        items = [
            (r"Un árbol: $f(X) = \sum_m c_m\,\mathbf{1}(X \in R_m)$, una superficie en escalones", ORANGE),
            ("Voraz: en cada paso, la variable y el corte que más bajan el RSS", BLUE),
            (r"Se poda con $\mathrm{RSS} + \alpha|T|$ y $\alpha$ se elige por validación cruzada", TEAL),
            ("Clasificar: moda en la hoja; Gini y entropía sí ven la pureza", GREEN),
            ("Debilidad: alta varianza; datos casi iguales, árboles distintos", RED),
        ]
        rows = VGroup(*[pill(t, c, size=21, width=12.2) for t, c in items]
                      ).arrange(DOWN, buff=0.18).move_to([0, -0.35, 0])
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rows], lag_ratio=0.25),
                  run_time=2.4)
        nxt = safe_text(NEXT_TEXT[part], size=24, color=VIDEOS[part + 1]["color"], weight=BOLD
                        ).move_to([0, -3.0, 0])
        self.play(FadeIn(nxt))

    # ------------------------------------------------------- bloques de acto
    def open_video_1(self) -> None:
        self.beat("01")
        self.series_cover(1)
        self.beat("02")
        self.objectives(1)

    def end_video_1(self) -> None:
        self.beat("33")
        self.video_summary(1)
        self.beat("34")
        self.series_cover(2)
        self.beat("35")
        self.objectives(2)
