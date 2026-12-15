"""Clase base: pausas con notas, limpieza, cintillo y encabezados.

Las notas de cada estado viven en ``narracion.json`` (título, narración para
YouTube y pauta para el presentador). ``beat(clave)`` numera los estados en el
orden en que aparecen: en un render completo la clave número *k* del JSON debe
ser el estado *k*; ``sincronizar_guion.py`` lo comprueba contra el manifiesto.
"""
from __future__ import annotations

import json
from pathlib import Path

from manim import *
from manim_slides import Slide

from sections.theme import BG, BLUE, GRID, INK, LOGO_PATH, MUTED, safe_text


NARRATION = json.loads((Path(__file__).resolve().parents[1] / "narracion.json").read_text())
KEYS = list(NARRATION)


class BaseSlide:
    """Mezcla con utilidades de composición para ``Slide``."""

    branding: Group | None = None
    cur_head: VGroup | None = None
    partial: bool = False
    _n: int = 0

    def beat(self: Slide, key: str, *, loop: bool = False) -> None:
        """Pausa con notas: se llama *antes* de las animaciones del estado ``key``."""
        if self.mobjects:
            self.wait(0.4)      # fotograma estable antes de cada corte
        entry = NARRATION[key]
        number = KEYS.index(key) + 1
        if not self.partial:
            assert number == self._n + 1, f"Orden: {key} es E{number:02}, se esperaba E{self._n + 1:02}"
        self._n = number
        notes = (f"E{number:02} · {entry['title']}\n\nNarración: {entry['narration']}"
                 f"\n\nPresentador: {entry['presenter']}")
        self.next_slide(notes=notes, loop=loop)

    def clear(self: Slide, run_time: float = 0.45) -> None:
        removable = [m for m in self.mobjects if m is not self.branding]
        if removable:
            self.play(*[FadeOut(m) for m in removable], run_time=run_time)
        for m in removable:
            for sub in m.get_family():
                sub.clear_updaters()
        self.remove(*removable)

    def logo_lockup(self: Slide, *, width: float, height: float | None = None) -> ImageMobject:
        """Logo blanco de la Facultad, sin recuadro: se apoya directo sobre el fondo."""
        logo = ImageMobject(str(LOGO_PATH))
        logo.scale_to_fit_width(width)
        if height is not None and logo.height > height:
            logo.scale_to_fit_height(height)
        return logo

    def add_branding(self: Slide) -> None:
        bar = Rectangle(width=config.frame_width, height=0.40, stroke_width=0,
                        fill_color=BG, fill_opacity=0.98).to_edge(DOWN, buff=0)
        rule = Line(LEFT * config.frame_width / 2, RIGHT * config.frame_width / 2,
                    color=GRID, stroke_width=1.5).move_to([0, -3.59, 0])
        signature = safe_text("Diego Villalba  ·  Almacenes y Minería de Datos",
                              size=13, color=MUTED).move_to([-4.75, -3.80, 0])
        logo = self.logo_lockup(width=1.25, height=0.30).move_to([6.20, -3.80, 0])
        self.branding = Group(bar, rule, signature, logo).set_z_index(100)
        self.add(self.branding)

    def heading(self: Slide, kicker: str, title: str, color: str = BLUE) -> VGroup:
        kicker_mob = safe_text(kicker.upper(), size=20, color=color, weight=BOLD)
        title_mob = safe_text(title, size=40, color=INK, weight=BOLD, max_width=12.4)
        block = VGroup(kicker_mob, title_mob).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        block.to_corner(UL, buff=0.45)
        rule = Line(LEFT * 0.55, RIGHT * 0.55, color=color, stroke_width=4)
        rule.next_to(block, DOWN, aligned_edge=LEFT, buff=0.12)
        return VGroup(block, rule)

    def start(self: Slide, kicker: str, title: str, color: str = BLUE) -> VGroup:
        """Limpia la pantalla y muestra el encabezado de un nuevo estado."""
        self.clear()
        head = self.heading(kicker, title, color)
        self.play(FadeIn(head), run_time=0.35)
        self.cur_head = head
        return head

    def swap_heading(self: Slide, old: VGroup, kicker: str, title: str,
                     color: str = BLUE) -> VGroup:
        new = self.heading(kicker, title, color)
        self.play(FadeOut(old), FadeIn(new), run_time=0.4)
        self.cur_head = new
        return new
