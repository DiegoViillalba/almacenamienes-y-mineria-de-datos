"""Edición para video: clasificadores lineales con Manim Slides.

Secuencia: separar con una recta (geometría de w y b, perceptrón) → mínimos
cuadrados y su fórmula cerrada → Fisher → regresión logística: la
sigmoide, la verosimilitud y por qué no hay fórmula → muchas variables y
softmax: porciones de hiperplanos → kernels: curvos en x, lineales en φ(x) →
comparación, ejercicio y cierre.

Para iterar sobre un solo acto: ``CLS_PARTS=2,3 manim-slides render -ql ...``.
"""
from __future__ import annotations

import os

from manim import ManimColor
from manim_slides import Slide

from sections.base import BaseSlide
from sections.part01_separate import SeparateSection
from sections.part_erm import ERMSection
from sections.part02_ols import OLSSection
from sections.part_ols_math import OLSMathSection
from sections.part03_fisher import FisherSection
from sections.part04_logistic import LogisticSection
from sections.part_logmath import LogMathSection
from sections.part_margin import MarginSection
from sections.part_recipe import RecipeSection
from sections.part05_multi import MultiSection
from sections.part_softmax import SoftmaxMathSection
from sections.part06_kernels import KernelSection
from sections.part07_close import CloseSection
from sections.part_series import SeriesSection
from sections.theme import BG


class ClasificadoresLineales(
    BaseSlide,
    SeparateSection,
    ERMSection,
    OLSSection,
    OLSMathSection,
    FisherSection,
    LogisticSection,
    LogMathSection,
    MarginSection,
    RecipeSection,
    MultiSection,
    SoftmaxMathSection,
    KernelSection,
    CloseSection,
    SeriesSection,
    Slide,
):
    def construct(self) -> None:
        self.camera.background_color = ManimColor(BG)
        acts = [
            self.opening,      # 1 · geometría
            self.erm,          # 2 · marco: pérdida empírica
            self.ols,          # 3 · mínimos cuadrados (con matrices y verosimilitud)
            self.fisher,       # 4 · Fisher
            self.end_video_1,  # · resumen del video 1 y apertura del video 2
            self.logistic,     # 5 · logística, gradiente, SGD y parábola contra sigmoide
            self.margin,       # 6 · perceptrón como pérdida y SVM
            self.recipe,       # 7 · receta general: regularización L2 / L1
            self.end_video_2,  # · resumen del video 2 y apertura del video 3
            self.multi,        # 8 · muchas variables y regiones softmax
            self.softmax_math, # 9 · softmax, entropía cruzada, multiclase
            self.kernels,      # 10 · kernels
            self.close,        # 11 · cierre
        ]
        wanted = os.environ.get("CLS_PARTS")
        chosen = {int(x) for x in wanted.split(",")} if wanted else None
        for i, act in enumerate(acts, start=1):
            if chosen is None or i in chosen:
                if self.branding is None and i > 1:
                    self.add_branding()
                act()
        self.wait(0.6)
