"""Árboles y bosques: dos videos con Manim Slides (sigue el hilo de CME 250, lec. 6).

Video 1 · árboles: mapa de métodos → regiones y escalones en 3D → RSS y
búsqueda voraz → paro y poda con validación cruzada → clasificación: error,
Gini, entropía (cúpula de tres clases) → árbol contra modelo lineal e
inestabilidad.
Video 2 · ensambles: varianza de un promedio → bootstrap → bagging (la
superficie se suaviza en 3D) → fuera de la bolsa e importancia → correlación y
su piso (superficie 3D) → bosques aleatorios → MARS → boosting en 3D → XGBoost
(Taylor, peso de hoja, cuenco 3D, ganancia) → comparación, ejercicio y cierre.

Para iterar sobre algunos actos: ``CLS_PARTS=2,3 manim-slides render -ql ...``.
"""
from __future__ import annotations

import os

from manim import ManimColor
from manim_slides import Slide

from sections.base import BaseSlide
from sections.part01_regions import RegionsSection
from sections.part02_greedy import GreedySection
from sections.part03_pruning import PruningSection
from sections.part04_classify import ClassifySection
from sections.part05_bagging import BaggingSection
from sections.part06_forest import ForestSection
from sections.part07_xgboost import XGBoostSection
from sections.part08_close import CloseSection
from sections.part_series import SeriesSection
from sections.theme import BG


class ArbolesBosques(
    BaseSlide,
    SeriesSection,
    RegionsSection,
    GreedySection,
    PruningSection,
    ClassifySection,
    BaggingSection,
    ForestSection,
    XGBoostSection,
    CloseSection,
    Slide,
):
    def construct(self) -> None:
        self.camera.background_color = ManimColor(BG)
        acts = [
            self.open_video_1,   # 1 · portada y objetivos del video 1
            self.act_regions,    # 2 · regiones, escalones en 3D, árbol contra plano
            self.act_greedy,     # 3 · RSS, búsqueda voraz, paro
            self.act_pruning,    # 4 · poda y validación cruzada
            self.act_classify,   # 5 · clasificación, impureza, inestabilidad
            self.end_video_1,    # · resumen del video 1, portada y objetivos del 2
            self.act_bagging,    # 6 · varianza, bootstrap, bagging en 3D, OOB, importancia
            self.act_forest,     # 7 · correlación, bosques aleatorios, MARS
            self.act_xgboost,    # 8 · boosting y XGBoost
            self.act_close,      # 9 · comparación, ejercicio y cierre
        ]
        wanted = os.environ.get("CLS_PARTS")
        chosen = {int(x) for x in wanted.split(",")} if wanted else None
        for i, act in enumerate(acts, start=1):
            if chosen is None or i in chosen:
                if self.branding is None and i > 1:
                    self.add_branding()
                act()
        self.wait(0.6)
