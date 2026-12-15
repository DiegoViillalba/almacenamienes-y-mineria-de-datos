"""Estructura de la serie: tres videos de «Aprendizaje no supervisado».

Cada video abre con una portada y una diapositiva de objetivos con la pregunta
guía y el mapa de la serie, y termina con un resumen que enlaza con el
siguiente. Todo el texto de títulos y objetivos vive en ``VIDEOS`` para
editarlo en un solo lugar (``sincronizar_guion.py`` lo comprueba).
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.data_cluster import KM_FINAL_CENTS, KM_FINAL_LABELS, KM_X, PCA2_V, PCA2_X
from sections.theme import (BLUE, CLUSTER_COLOR, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK,
                            PURPLE, RED, TEAL, YELLOW, card, centroid_mark, marker, pill,
                            safe_text)

SERIES = "Aprendizaje no supervisado"

VIDEOS = {
    1: dict(
        n="1/3", color=TEAL,
        topic=["Similitud y distancias"],
        short="Similitud y distancias",
        chip="1 · Similitud y distancias",
        question="Sin etiquetas, ¿qué\nsignifica que dos casos\nse parezcan?",
        objectives=[
            ("Distinguir", "aprendizaje supervisado y no supervisado, y sus dos tareas"),
            ("Enunciar", "los cuatro axiomas de métrica y la regla rota que motiva cada uno"),
            ("Separar", "medida, distancia, similitud y desempeño"),
            ("Explicar", "cómo la escala, la correlación y la dirección cambian quién es vecino"),
        ],
        prereq="Vectores, normas y estadística descriptiva",
    ),
    2: dict(
        n="2/3", color=ORANGE,
        topic=["Agrupamiento:", "k-medias y jerárquico"],
        short="Agrupamiento: k-medias y jerárquico",
        chip="2 · k-medias y jerárquico",
        question="¿Cómo encontrar grupos\nque nadie etiquetó, y\ncuántos hay?",
        objectives=[
            ("Formular", "k-medias como minimizar la variación dentro de los grupos"),
            ("Ejecutar", "el algoritmo de Lloyd a mano y explicar por qué converge"),
            ("Construir", "y cortar un dendrograma con distintos enlaces"),
            ("Elegir", "entre k-medias, jerárquico y mezclas según la forma de los datos"),
        ],
        prereq="Video 1: distancia euclidiana y escala",
    ),
    3: dict(
        n="3/3", color=PINK,
        topic=["Reducción de dimensión:", "PCA y UMAP"],
        short="Reducción de dimensión: PCA y UMAP",
        chip="3 · PCA y UMAP",
        question="Con cientos de variables,\n¿cómo ver los datos sin\nperder lo importante?",
        objectives=[
            ("Explicar", "por qué las distancias se concentran en alta dimensión"),
            ("Derivar", "la primera componente principal como la dirección de máxima varianza"),
            ("Leer", "cargas, puntajes y el gráfico de sedimentación (SVD)"),
            ("Contrastar", "PCA (lineal, global) con UMAP (vecindarios locales)"),
        ],
        prereq="Videos 1 y 2: distancias y k-medias",
    ),
}

NEXT_TEXT = {
    1: "Siguiente · Video 2/3: Agrupamiento: k-medias y jerárquico",
    2: "Siguiente · Video 3/3: Reducción de dimensión: PCA y UMAP",
}


def series_strip(current: int, y: float = -3.08) -> VGroup:
    chips = VGroup()
    for k, v in VIDEOS.items():
        on = k == current
        chip = pill(v["chip"], v["color"] if on else MUTED, width=4.0, size=17)
        chip[0].set_fill(v["color"] if on else PANEL, 0.22 if on else 0.5)
        chip[0].set_stroke(v["color"] if on else GRID, 3 if on else 1.4)
        chips.add(chip)
    return chips.arrange(RIGHT, buff=0.25).move_to([0, y, 0])


class SeriesSection:
    # ------------------------------------------------------------------ arte
    def _art(self, part: int) -> VGroup:
        art = VGroup()
        c = np.array([4.85, -1.05, 0])
        if part == 1:
            q = c + np.array([-0.2, 0.1, 0])
            rng = np.random.default_rng(3)
            pts = rng.normal(0, 1.0, (16, 2)) * [0.95, 0.75]
            for p in pts:
                art.add(marker(0, r=0.09).move_to(q + np.r_[p, 0]))
            near = np.argsort(np.linalg.norm(pts, axis=1))[:3]
            for i in near:
                art.add(Line(q, q + np.r_[pts[i], 0], color=TEAL, stroke_width=3))
            art.add(Circle(radius=float(np.linalg.norm(pts[near[-1]])) + 0.05, color=TEAL,
                           stroke_width=2.5).move_to(q))
            art.add(Star(5, outer_radius=0.17, inner_radius=0.08, color=YELLOW,
                         fill_opacity=1).move_to(q))
        elif part == 2:
            lo, hi = KM_X.min(0), KM_X.max(0)
            s = 3.0 / (hi - lo).max()
            mp = lambda xy: c + np.r_[(xy - (lo + hi) / 2) * s, 0]
            for xy, lab in zip(KM_X, KM_FINAL_LABELS):
                art.add(marker(int(lab), r=0.075).move_to(mp(xy)))
            for k, cc in enumerate(KM_FINAL_CENTS):
                art.add(centroid_mark(k, r=0.2).move_to(mp(cc)))
        else:
            s = 0.62
            u = PCA2_V[:, 0]
            art.add(Line(c - 2.2 * np.r_[u, 0], c + 2.2 * np.r_[u, 0], color=TEAL,
                         stroke_width=4))
            for p in PCA2_X:
                pp = c + np.r_[p * s, 0]
                f = c + np.r_[(p @ u) * u * s, 0]
                art.add(Line(pp, f, color=GRID, stroke_width=1.5))
                art.add(marker(None, r=0.07).move_to(pp).set_fill(PINK, 0.85).set_stroke(PINK))
        return art

    def _drop_branding(self) -> None:
        if self.branding is not None and self.branding in self.mobjects:
            self.remove(self.branding)

    # --------------------------------------------------------------- portada
    def series_cover(self, part: int) -> None:
        v = VIDEOS[part]
        self.clear()
        self._drop_branding()
        L = -6.25
        logo = self.logo_lockup(width=3.3).move_to([L + 1.65, 3.05, 0])
        rule = Line([L, 2.45, 0], [L + 1.1, 2.45, 0], color=RED, stroke_width=5)
        eyebrow = safe_text(f"MINERÍA DE DATOS  ·  VIDEO {v['n']}", size=22, color=v["color"],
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

    # ------------------------------------------------------------- objetivos
    def objectives(self, part: int) -> None:
        v = VIDEOS[part]
        self.clear()
        self.show_branding()
        head = self.heading(f"Video {v['n']} · Objetivos", "Al terminar podrás…", v["color"])
        self.play(FadeIn(head), run_time=0.35)
        rows = VGroup()
        for verb, rest in v["objectives"]:
            line = VGroup(safe_text(verb, size=26, color=v["color"], weight=BOLD),
                          safe_text(rest, size=24, color=INK, max_width=7.1)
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

    # ---------------------------------------------------------------- resumen
    def video_summary(self, part: int) -> None:
        v = VIDEOS[part]
        self.start(f"Resumen · Video {v['n']}", "Lo esencial de este video", v["color"])
        items = {
            1: [
                ("No supervisado: sólo hay $X$, no hay $y$. Dos tareas: agrupar filas, comprimir columnas", BLUE),
                ("Una métrica cumple 4 axiomas; cada uno nace de una regla rota", GREEN),
                ("Medida, distancia, similitud y desempeño son objetos distintos", PURPLE),
                ("Escala, correlación (Mahalanobis) y dirección (coseno) cambian al vecino", TEAL),
                ("Medir es decidir: Gower con pesos explícitos para variables mixtas", YELLOW),
            ],
            2: [
                (r"k-medias minimiza $\sum_k \sum_{i \in C_k} \|\mathbf{x}_i - \boldsymbol{\mu}_k\|^2$", ORANGE),
                ("Lloyd: asignar al centroide más cercano y mover el centroide a la media", BLUE),
                ("$J$ nunca sube, pero el mínimo puede ser local: k-means++ y varios inicios", RED),
                ("Jerárquico: fusiona de abajo arriba; la altura del dendrograma es la distancia", TEAL),
                ("El enlace (simple, completo, promedio) y la escala cambian los grupos", GREEN),
            ],
        }[part]
        rows = VGroup(*[pill(t, c, size=22, width=12.2) for t, c in items]
                      ).arrange(DOWN, buff=0.2).move_to([0, 0.0, 0])
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rows], lag_ratio=0.25),
                  run_time=2.4)
        nxt = safe_text(NEXT_TEXT[part], size=24, color=VIDEOS[part + 1]["color"], weight=BOLD
                        ).move_to([0, -2.85, 0])
        self.play(FadeIn(nxt))

    # ------------------------------------------------------- bloques de acto
    def start_video_1(self) -> None:
        self.beat("v1-portada")
        self.series_cover(1)
        self.beat("v1-objetivos")
        self.objectives(1)

    def end_video_1(self) -> None:
        self.beat("v1-resumen")
        self.video_summary(1)
        self.beat("v2-portada")
        self.series_cover(2)
        self.beat("v2-objetivos")
        self.objectives(2)

    def end_video_2(self) -> None:
        self.beat("v2-resumen")
        self.video_summary(2)
        self.beat("v3-portada")
        self.series_cover(3)
        self.beat("v3-objetivos")
        self.objectives(3)
