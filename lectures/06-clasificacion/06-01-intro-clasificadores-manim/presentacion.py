"""Introducción a los clasificadores: edición para video y versión de aula.

Un solo ejemplo recorre la clase: diez clientes de una financiera (ingreso,
deuda, ¿pagó?) del capítulo 6.0 del libro. Secuencia: portada y objetivos →
la paradoja del 97 % → qué es clasificar (atributos, etiqueta, predicción,
frontera) → matriz de confusión y métricas → k vecinos (con la distancia como
cono 3D) → regresión logística (puntaje como plano 3D, superficie sigmoide y
paisaje de la log-loss) → comparación en clientes nuevos, ejercicio y resumen.

Mismo sistema visual y de notas que «Clasificadores lineales» (06-08): la
narración y la pauta de cada estado viven en ``narracion.json``.

Para iterar sobre un solo acto: ``CLS_PARTS=2,3 manim-slides render -ql ...``.
"""
from __future__ import annotations

import os

from manim import ManimColor
from manim_slides import Slide

from sections.base import BaseSlide
from sections.part00_frame import FrameSection
from sections.part01_classify import ClassifySection
from sections.part02_confusion import ConfusionSection
from sections.part03_knn import KnnSection
from sections.part04_linear import LinearSection
from sections.part05_compare import CompareSection
from sections.theme import BG


class IntroClasificadores(
    BaseSlide,
    FrameSection,
    ClassifySection,
    ConfusionSection,
    KnnSection,
    LinearSection,
    CompareSection,
    Slide,
):
    video_mode = True

    def construct(self) -> None:
        self.camera.background_color = ManimColor(BG)
        acts = [
            self.opening,      # 1 · portada, objetivos, 97 %, clasificar
            self.confusion,    # 2 · matriz de confusión y métricas
            self.knn,          # 3 · k vecinos (cono de distancia 3D)
            self.linear,       # 4 · logística (plano, sigmoide y paisaje 3D)
            self.compare,      # 5 · comparación, ejercicio y resumen
        ]
        wanted = os.environ.get("CLS_PARTS")
        chosen = {int(x) for x in wanted.split(",")} if wanted else None
        for i, act in enumerate(acts, start=1):
            if chosen is None or i in chosen:
                if self.branding is None and i > 1:
                    self.add_branding()
                act()
        self.wait(0.6)


class IntroClasificadoresClase(IntroClasificadores):
    """Recorrido de aula con actividades y formalización adicional."""

    video_mode = False
