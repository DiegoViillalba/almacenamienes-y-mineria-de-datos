"""Serie de tres videos: aprendizaje no supervisado con Manim Slides.

Video 1 · Similitud y distancias: con y sin etiquetas, dos tareas; ¿quién se
parece más a Ana?; medir y los axiomas; medida, distancia, similitud y
desempeño; geometría 2D (Minkowski, escala, Mahalanobis) y 3D (coseno,
proyección); Gower y reto.
Video 2 · Agrupamiento: k-medias (objetivo, Lloyd con Voronoi, convergencia,
mínimos locales, k-means++, codo, 3D, supuestos, mezclas) y jerárquico
(dendrograma, corte, enlaces).
Video 3 · Reducción de dimensión: la maldición de la dimensión, PCA (sombra
de máxima varianza, 3D, SVD, cargas, sedimentación, escala) y UMAP; cierre.

Para iterar sobre un solo acto: ``SIM_PARTS=4,5 manim-slides render -ql ...``.
"""
from __future__ import annotations

import os

from manim import ManimColor
from manim_slides import ThreeDSlide

from sections.base import BaseSlide
from sections.part00_intro import IntroSection
from sections.part01_opening import OpeningSection
from sections.part02_measure import MeasureSection
from sections.part03_concepts import ConceptsSection
from sections.part04_geometry2d import Geometry2DSection
from sections.part05_views3d import Views3DSection
from sections.part06_curse import CurseSection
from sections.part07_umap import UmapSection
from sections.part08_close import CloseSection
from sections.part09_kmeans import KMeansSection
from sections.part10_hier import HierSection
from sections.part11_pca import PCASection
from sections.part_series import SeriesSection
from sections.theme import BG


class AprendizajeNoSupervisado(
    BaseSlide,
    SeriesSection,
    IntroSection,
    OpeningSection,
    MeasureSection,
    ConceptsSection,
    Geometry2DSection,
    Views3DSection,
    CloseSection,
    KMeansSection,
    HierSection,
    CurseSection,
    PCASection,
    UmapSection,
    ThreeDSlide,
):
    def construct(self) -> None:
        self.camera.background_color = ManimColor(BG)
        acts = [
            self.start_video_1,       # 1  · portada y objetivos del video 1
            self.intro_unsupervised,  # 2  · con y sin etiquetas; dos tareas; el reto
            self.opening,             # 3  · ¿quién se parece más a Ana?
            self.measure,             # 4  · medir y los axiomas
            self.concepts,            # 5  · medida, distancia, similitud, desempeño
            self.geometry_2d,         # 6  · Minkowski, escala, Mahalanobis
            self.views_3d,            # 7  · coseno y proyección en 3D
            self.close_gower,         # 8  · volver con Ana: Gower
            self.challenge,           # 9  · reto en parejas
            self.end_video_1,         # 10 · resumen 1; portada y objetivos del video 2
            self.kmeans,              # 11 · k-medias
            self.hierarchical,        # 12 · jerárquico
            self.end_video_2,         # 13 · resumen 2; portada y objetivos del video 3
            self.curse,               # 14 · la maldición de la dimensión
            self.pca,                 # 15 · PCA
            self.umap,                # 16 · UMAP
            self.closing,             # 17 · mapa de la unidad y ticket
        ]
        wanted = os.environ.get("SIM_PARTS")
        chosen = {int(x) for x in wanted.split(",")} if wanted else None
        for i, act in enumerate(acts, start=1):
            if chosen is None or i in chosen:
                if self.branding is None and i > 1:
                    self.add_branding()
                act()
        self.wait(0.6)
