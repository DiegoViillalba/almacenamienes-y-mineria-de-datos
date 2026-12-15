"""Marco del video: portada, objetivos y resumen final.

Mismo formato que la serie «Clasificadores lineales» (06-08): portada con
título alineado a la izquierda, logo blanco sin recuadro y un motivo gráfico
del tema; objetivos como verbos de acción con la pregunta guía; resumen con
una idea por renglón y el enlace a la clase siguiente. Los textos viven en
``VIDEO`` para editarlos en un solo lugar (el guion de YouTube los lee de aquí).
"""
from __future__ import annotations

from manim import *

from sections.data import STUMP_T, TRAIN
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PURPLE, RED, TEAL, YELLOW,
                            card, marker, pill, safe_text)

TITLE = "Introducción a los clasificadores"
VIDEO = dict(
    color=TEAL,
    topic=["¿Pagará el préstamo?", "k vecinos, regresión logística", "y matriz de confusión"],
    short="¿Pagará el préstamo? k vecinos, regresión logística y matriz de confusión",
    question="Un modelo acierta el 97 %:\n¿basta para confiar en él?\n¿Cómo se equivoca?",
    objectives=[
        ("Distinguir", "atributos $x$, etiqueta $y$, predicción $\\hat y$ y frontera de decisión"),
        ("Leer", "una matriz de confusión: exactitud, precisión y sensibilidad"),
        ("Clasificar", "a mano con $k$ vecinos y explicar el efecto de $k$ y de las unidades"),
        ("Interpretar", "una regresión logística: puntaje $z$, sigmoide, umbral y pesos"),
    ],
    prereq="Tablas, coordenadas y el teorema de Pitágoras",
    next="Siguiente clase · Árboles de decisión: otra manera de partir el plano",
)


class FrameSection:
    def _cover_art(self) -> VGroup:
        """Los diez clientes, el corte de 44 % y un cliente nuevo."""
        art = VGroup()
        sx, sy, cx, cy = 0.085, 0.080, 4.55, -0.15
        mx, my = 28.0, 41.0

        def mp(x, y):
            return [cx + (x - mx) * sx, cy + (y - my) * sy, 0]

        frame = Rectangle(width=40 * sx, height=52 * sy, stroke_color=GRID, stroke_width=1.6
                          ).move_to(mp(28, 41))
        art.add(frame)
        art.add(Rectangle(width=40 * sx, height=(67 - STUMP_T) * sy, stroke_width=0,
                          fill_color=ORANGE, fill_opacity=0.12).move_to(mp(28, (67 + STUMP_T) / 2)))
        art.add(Rectangle(width=40 * sx, height=(STUMP_T - 15) * sy, stroke_width=0,
                          fill_color=BLUE, fill_opacity=0.12).move_to(mp(28, (15 + STUMP_T) / 2)))
        art.add(Line(mp(8, STUMP_T), mp(48, STUMP_T), color=INK, stroke_width=4))
        for _, x, y, c in TRAIN:
            art.add(marker(c, r=0.13).move_to(mp(x, y)))
        art.add(marker(None, r=0.15).move_to(mp(18, 35)))
        return art

    def cover(self) -> None:
        """Portada. ``beat`` lo llama quien invoca."""
        v = VIDEO
        self.clear()
        if self.branding is not None and self.branding in self.mobjects:
            self.remove(self.branding)
        L = -6.25
        logo = self.logo_lockup(width=3.3).move_to([L + 1.65, 3.05, 0])
        rule = Line([L, 2.45, 0], [L + 1.1, 2.45, 0], color=RED, stroke_width=5)
        eyebrow = safe_text("CLASIFICACIÓN  ·  CLASE INTRODUCTORIA", size=22, color=v["color"],
                            weight=BOLD)
        title = safe_text(TITLE, size=42, weight=BOLD, max_width=7.6)
        topic = VGroup(*[safe_text(t, size=33, weight=BOLD, color=RED if i == 0 else INK,
                                   max_width=7.4)
                         for i, t in enumerate(v["topic"])]
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        block = VGroup(eyebrow, title, topic).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        block.move_to([0, 0.05, 0]).align_to(Line([L, 0, 0], [L, 1, 0]), LEFT)
        author = VGroup(
            safe_text("Almacenes y Minería de Datos", size=24, color=INK, weight=BOLD),
            safe_text("Diego Villalba  ·  Facultad de Ciencias  ·  UNAM", size=20, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        author.align_to(block, LEFT).to_edge(DOWN, buff=0.55)
        cover = Group(rule, block, author, logo, self._cover_art())
        self.play(FadeIn(cover, shift=UP * 0.16), run_time=0.8)

    def objectives(self) -> None:
        v = VIDEO
        self.clear()
        if self.branding is None:
            self.add_branding()
        elif self.branding not in self.mobjects:
            self.add(self.branding)
        head = self.heading("Objetivos", "Al terminar podrás…", v["color"])
        self.play(FadeIn(head), run_time=0.35)
        rows = VGroup()
        for verb, rest in v["objectives"]:
            line = VGroup(safe_text(verb, size=26, color=v["color"], weight=BOLD),
                          safe_text(rest, size=24, color=INK, max_width=7.1)
                          ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
            bar = Rectangle(width=0.07, height=line.height + 0.08, stroke_width=0,
                            fill_color=v["color"], fill_opacity=1)
            rows.add(VGroup(bar, line).arrange(RIGHT, buff=0.22))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.32)
        rows.move_to([-2.4, -0.35, 0]).align_to([-6.2, 0, 0], LEFT)
        qcard = card(4.8, 2.6, v["color"]).move_to([4.0, 0.45, 0])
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
        route = VGroup(*[pill(t, c, size=17, width=2.35) for t, c in [
            ("1 · Clasificar", BLUE), ("2 · Errores", RED), ("3 · Vecinos", TEAL),
            ("4 · Logística", PURPLE), ("5 · Comparar", GREEN)]]).arrange(RIGHT, buff=0.18)
        route.move_to([0, -3.08, 0])
        self.play(FadeIn(route))

    def summary(self) -> None:
        """Resumen y pregunta para comentar. ``beat`` lo llama quien invoca."""
        self.start("Resumen", "Lo esencial de esta clase", VIDEO["color"])
        items = [
            (r"Clasificar: $\hat y = f(x)$ parte el plano de atributos con una frontera", BLUE),
            ("La matriz de confusión dice cómo se equivoca: exactitud, precisión, sensibilidad", RED),
            (r"$k$ vecinos: la distancia es una superficie y $k$ controla memoria contra ruido", TEAL),
            (r"Logística: puntaje $z$ lineal, $p = \sigma(z)$, se entrena bajando la log-loss", PURPLE),
            ("Comparar en datos nuevos; el umbral se elige con validación y costos", GREEN),
        ]
        rows = VGroup(*[pill(t, c, size=22, width=12.2) for t, c in items]
                      ).arrange(DOWN, buff=0.2).move_to([0, 0.35, 0])
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rows], lag_ratio=0.25),
                  run_time=2.4)
        ask = safe_text("Para comentar: ¿dónde cuesta más un falso negativo que un falso positivo?",
                        size=22, color=YELLOW, max_width=12.2).move_to([0, -2.35, 0])
        nxt = safe_text(VIDEO["next"], size=22, color=GREEN, weight=BOLD).move_to([0, -2.95, 0])
        self.play(FadeIn(ask))
        self.play(FadeIn(nxt))
