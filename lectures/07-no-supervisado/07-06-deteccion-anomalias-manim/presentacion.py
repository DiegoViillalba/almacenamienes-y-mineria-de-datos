"""Detección de anomalías con Manim Slides (misma identidad que «Clasificadores lineales»).

Secuencia: qué es una anomalía, tipos, escenarios y por qué es difícil →
el sensor: una variable a la vez, gaussiana por variable (modelo de producto),
gaussiana multivariada, Mahalanobis, enmascaramiento y MCD → evaluar con pocas
etiquetas y elegir rasgos → anomalías locales (vecinos, LOF) e Isolation Forest
→ series de tiempo (residuos, contexto, ventanas) → guía, ejercicio y cierre.

Para iterar sobre un solo acto: ``ANO_PARTS=2,3 manim-slides render -ql ...``.
"""
from __future__ import annotations

import os

from manim import ManimColor
from manim_slides import Slide

from sections.base import BaseSlide
from sections.part_close import CloseSection
from sections.part_eval import EvalSection
from sections.part_intro import IntroSection
from sections.part_local import LocalSection
from sections.part_sensor import SensorSection
from sections.part_time import TimeSection
from sections.theme import BG


class DeteccionAnomalias(
    BaseSlide,
    IntroSection,
    SensorSection,
    EvalSection,
    LocalSection,
    TimeSection,
    CloseSection,
    Slide,
):
    def construct(self) -> None:
        self.camera.background_color = ManimColor(BG)
        acts = [
            self.intro,        # 1 · portada, motivación, tipos, escenarios, complejidad (E01–E10)
            self.sensor,       # 2 · densidad, Mahalanobis, enmascaramiento, MCD (E11–E22)
            self.evaluation,   # 3 · evaluar con pocas etiquetas y elegir rasgos (E23–E25)
            self.local,        # 4 · vecinos, LOF e Isolation Forest (E26–E34)
            self.time_series,  # 5 · series de tiempo (E35–E40)
            self.close,        # 6 · guía, ejercicio y cierre (E41–E44)
        ]
        wanted = os.environ.get("ANO_PARTS")
        chosen = {int(x) for x in wanted.split(",")} if wanted else None
        for i, act in enumerate(acts, start=1):
            if chosen is None or i in chosen:
                if self.branding is None and i > 1:
                    self.add_branding()
                act()
        self.wait(0.6)
