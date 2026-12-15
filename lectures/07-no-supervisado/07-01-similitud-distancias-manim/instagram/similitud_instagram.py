"""Reel (9:16, ≈90 s) para Instagram: Medir → Forma → Escala → Dimensión → UMAP.

Un solo ejemplo de principio a fin (datos ilustrativos): Ana y cuatro
clientes en un plano de dos variables normalizadas. Con la regla del pájaro
(euclidiana) el más cercano es C (0.85); con la del taxi (Manhattan) es B
(0.90 contra 1.20); al encoger el eje horizontal (otra unidad) vuelve a ganar
B (0.45 contra 0.67). Después, la esfera dentro del cubo (78.5 %, 52.4 %,
0.25 % en 10 dimensiones) y la concentración de distancias (contraste 82 en
2D y 0.12 en 1000D, con la semilla del capítulo). Cierra con UMAP sobre una
espiral: por el aire dos vueltas están cerca; sobre la curva, lejos.

Hilo visual continuo:
1. el triángulo Ana–B–C se aplana en una recta y la distancia al cuadrado
   rompe la desigualdad triangular (4 > 1 + 1);
2. una bola crece desde Ana hasta tocar al primer vecino y cambia de forma
   (círculo → rombo);
3. el eje horizontal se encoge: la bola se vuelve elipse y cambia el vecino;
4. el plano se convierte en el cuadrado con su círculo inscrito y barras;
5. los puntos forman una espiral, se conectan con sus vecinos y se desenrollan.

Sin marca de curso ni de universidad: solo nombre y usuario de Instagram.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sections.theme import (BG, BLUE, FONT, GREEN, GRID, INK, MUTED, ORANGE, PANEL,  # noqa: E402
                            PINK, PURPLE, RED, TEAL, YELLOW)

NAME, HANDLE = "Diego Villalba", "@diego_villalba06"

# ── datos ilustrativos: Ana y sus vecinos (variables normalizadas) ─────────
PTS = {"B": (0.9, 0.0), "C": (0.6, 0.6), "D": (-0.5, -0.8), "F": (-0.7, 0.75)}
SHRINK = 0.5                                     # nueva unidad del eje horizontal


def norm_p(v, p: float) -> float:
    v = np.abs(np.asarray(v, float))
    return float(v.max()) if p > 30 else float((v ** p).sum() ** (1 / p))


D2 = {k: norm_p(v, 2) for k, v in PTS.items()}
D1 = {k: norm_p(v, 1) for k, v in PTS.items()}
DS = {k: norm_p(np.multiply(v, (SHRINK, 1)), 2) for k, v in PTS.items()}
assert min(D2, key=D2.get) == "C" and min(D1, key=D1.get) == "B" and min(DS, key=DS.get) == "B"
D_BC = norm_p(np.subtract(PTS["B"], PTS["C"]), 2)
assert D2["C"] <= D2["B"] + D_BC                 # el pájaro cumple la triangular

# Esfera dentro del cubo y concentración (mismo experimento que el capítulo)
BALL = {p: math.pi ** (p / 2) / math.gamma(p / 2 + 1) / 2 ** p for p in (2, 3, 5, 10, 20)}
_rng = np.random.default_rng(0)
CONTRAST = {}
for _p in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]:
    _X, _q = _rng.random((500, _p)), _rng.random(_p)
    _d = np.linalg.norm(_X - _q, axis=1)
    CONTRAST[_p] = (_d.max() - _d.min()) / _d.min()
assert round(CONTRAST[2]) == 82 and round(CONTRAST[1000], 2) == 0.12

# Espiral de Arquímedes muestreada a paso constante sobre la curva
SPIRAL_B, TH0, TH1, N_SP = 0.24, math.pi, 4 * math.pi, 64
_th = np.linspace(TH0, TH1, 20000)
_s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(SPIRAL_B * _th * np.cos(_th)),
                                             np.diff(SPIRAL_B * _th * np.sin(_th))))])
SP_S = np.linspace(0, _s[-1], N_SP)
SP_TH = np.interp(SP_S, _s, _th)
SP_XY = np.c_[SPIRAL_B * SP_TH * np.cos(SP_TH), SPIRAL_B * SP_TH * np.sin(SP_TH)]
_D = np.linalg.norm(SP_XY[:, None] - SP_XY[None], axis=2)
np.fill_diagonal(_D, np.inf)
SP_EDGES = sorted({(min(i, j), max(i, j)) for i in range(N_SP) for j in np.argsort(_D[i])[:3]})
assert all(abs(i - j) <= 3 for i, j in SP_EDGES), "un vecino salta a otra vuelta"
SP_A = int(np.argmin(np.abs(SP_TH - 1.85 * math.pi)))
SP_B = int(np.argmin(np.abs(SP_TH - (SP_TH[SP_A] + 2 * math.pi))))
AIR = float(np.linalg.norm(SP_XY[SP_A] - SP_XY[SP_B]))
ALONG = float(SP_S[SP_B] - SP_S[SP_A])

STEPS = [("Medir", TEAL), ("Forma", BLUE), ("Escala", ORANGE), ("Dimensión", RED), ("UMAP", PINK)]

# ── maquetación 9:16 (marco 8 × 14.22) ───────────────────────────────────
NAV_Y, TITLE_Y = 5.50, 4.55
TEXT_Y, TEXT_Y_UNDER = -2.05, -3.10
FORMULA_Y = -2.42
ANA = np.array([-1.3, 0.75, 0])                # Ana en la escena
SC = 2.55                                        # unidades de datos → escena


def hl(text: str, color: str, bold: bool = True) -> str:
    w = ' font_weight="bold"' if bold else ""
    return f'<span foreground="{color}"{w}>{text}</span>'


def mk(markup: str, *, size: float = 30, color: str = INK, weight: str = NORMAL) -> MarkupText:
    return MarkupText(markup, font=FONT, font_size=size, color=color, weight=weight)


def read_time(lines) -> float:
    words = len(re.sub(r"<[^>]+>", "", " ".join(lines)).split())
    return max(1.6, .6 + .25 * words)


def pos(key: str, sx: float = 1.0) -> np.ndarray:
    x, y = PTS[key]
    return ANA + SC * np.array([x * sx, y, 0])


def p_ball(p: float, r: float, sx: float = 1.0, color: str = TEAL) -> VMobject:
    def f(t):
        c, s = math.cos(t), math.sin(t)
        n = norm_p((c, s), p)
        return ANA + SC * r * np.array([c / n * sx, s / n, 0])

    return ParametricFunction(f, t_range=[0, TAU, TAU / 360], color=color, stroke_width=5,
                              fill_color=color, fill_opacity=.10)


class SimilitudInstagram(Scene):
    def construct(self) -> None:
        self.camera.background_color = ManimColor(BG)
        self.txt: Mobject | None = None
        self.fml: Mobject | None = None
        self.add(self.footer())
        self.hook()
        self.measure_act()
        self.shape_act()
        self.scale_act()
        self.dimension_act()
        self.umap_act()
        self.closing()

    # ── piezas reutilizables ──────────────────────────────────────────────
    def footer(self) -> VGroup:
        rule = Line([-3.6, -4.30, 0], [3.6, -4.30, 0], color=GRID, stroke_width=1.2)
        sig = mk(f"{NAME}  ·  {hl(HANDLE, BLUE, bold=False)}", size=22, color=MUTED).move_to([0, -4.64, 0])
        return VGroup(rule, sig)

    def nav(self, active: int) -> VGroup:
        items = VGroup(*[
            mk(name, size=27, weight=BOLD if i == active else NORMAL, color=col if i == active else GRID)
            for i, (name, col) in enumerate(STEPS)
        ]).arrange(RIGHT, buff=.40)
        if items.width > 7.3:
            items.scale_to_fit_width(7.3)
        items.move_to([0, NAV_Y, 0])
        bar = Line(LEFT * .5, RIGHT * .5, color=STEPS[active][1], stroke_width=5)
        bar.match_width(items[active]).next_to(items[active], DOWN, buff=.10)
        return VGroup(items, bar)

    def title(self, *lines: str, color: str = INK) -> VGroup:
        g = VGroup(*[mk(l, size=42, weight=BOLD, color=color) for l in lines]).arrange(DOWN, buff=.16)
        if g.width > 7.1:
            g.scale_to_fit_width(7.1)
        return g.move_to([0, TITLE_Y, 0])

    def set_title(self, *lines: str, color: str = INK, extra=(), rt: float = .6) -> None:
        new = self.title(*lines, color=color)
        self.play(FadeTransform(self.head, new), *extra, run_time=rt)
        self.head = new

    def say(self, *lines: str, color: str = INK, extra=(), rt: float = .5, hold: float | None = None) -> None:
        new = VGroup(*[mk(l, size=33, color=color) for l in lines]).arrange(DOWN, buff=.20)
        if new.width > 7.3:
            new.scale_to_fit_width(7.3)
        top = TEXT_Y_UNDER if self.fml is not None else TEXT_Y
        new.move_to([0, top - new.height / 2, 0])
        f = min(1.0, .5 / rt)
        swap = [FadeIn(new, shift=UP * .08, rate_func=squish_rate_func(smooth, f / 2 if self.txt else 0, f))]
        if self.txt is not None:
            swap.append(FadeOut(self.txt, rate_func=squish_rate_func(smooth, 0, f / 2)))
        self.play(*swap, *extra, run_time=rt)
        self.txt = new
        self.wait(read_time(lines) if hold is None else hold)

    def set_formula(self, mob: Mobject | None, y: float = FORMULA_Y) -> list:
        anims = [FadeOut(self.fml)] if self.fml is not None else []
        self.fml = mob
        if mob is not None:
            mob.move_to([0, y, 0])
            anims.append(FadeIn(mob, shift=UP * .08))
        return anims

    def show_formula(self, mob: Mobject, y: float = FORMULA_Y, extra=()) -> None:
        anims = self.set_formula(mob, y)
        if self.txt is not None:
            anims.append(FadeOut(self.txt))
        self.play(*anims, *extra, run_time=.7)
        self.txt = None

    def clear_text(self) -> list:
        anims = [FadeOut(m) for m in (self.txt, self.fml) if m is not None]
        self.txt = self.fml = None
        return anims

    def client(self, key: str, color: str = BLUE) -> VGroup:
        dot = Dot(pos(key), radius=.13, color=color)
        lab = mk(key, size=28, weight=BOLD, color=color).next_to(dot, UR, buff=.06)
        return VGroup(dot, lab)

    # ── 0 · gancho ────────────────────────────────────────────────────────
    def hook(self) -> None:
        kicker = mk("MINERÍA DE DATOS", size=24, weight=BOLD, color=TEAL).move_to([0, NAV_Y, 0])
        self.head = self.title("¿Quién se parece", "más a Ana?")
        self.grid = NumberPlane(x_range=[-1.4, 1.4, .5], y_range=[-1.2, 1.2, .5],
                                x_length=2.8 * SC, y_length=2.4 * SC,
                                background_line_style={"stroke_color": GRID, "stroke_width": 1,
                                                       "stroke_opacity": .55},
                                axis_config={"stroke_color": GRID, "stroke_width": 1.4}).move_to(ANA + [0, 0, 0])
        self.grid.shift(ANA - self.grid.c2p(0, 0))
        self.ana = VGroup(Dot(ANA, radius=.16, color=YELLOW),
                          mk("Ana", size=30, weight=BOLD, color=YELLOW).next_to(ANA, DL, buff=.08))
        self.cl = {k: self.client(k) for k in PTS}
        self.play(FadeIn(kicker, shift=DOWN * .2), FadeIn(self.head, shift=DOWN * .15),
                  FadeIn(self.grid), run_time=1.0)
        self.play(GrowFromCenter(self.ana[0]), FadeIn(self.ana[1]),
                  LaggedStart(*[FadeIn(c, scale=.6) for c in self.cl.values()], lag_ratio=.15), run_time=1.2)
        self.say("Clientes en un plano de dos variables", hl("(datos ilustrativos)", MUTED, bold=False))
        self.say(f"Agrupar o recomendar empieza por", f"{hl('medir la distancia', TEAL)}… y depende de {hl('cómo', YELLOW)}.")
        self.nav_mob = self.nav(0)
        self.play(FadeTransform(kicker, self.nav_mob), run_time=.5)

    # ── 1 · medir ─────────────────────────────────────────────────────────
    def measure_act(self) -> None:
        self.set_title("Una distancia", "tiene reglas")
        others = VGroup(self.cl["D"], self.cl["F"])
        b, c = self.cl["B"], self.cl["C"]
        sides = VGroup(Line(ANA, pos("B"), color=TEAL, stroke_width=5),
                       Line(pos("B"), pos("C"), color=TEAL, stroke_width=5),
                       Line(ANA, pos("C"), color=YELLOW, stroke_width=5)).set_z_index(-1)
        tri = MathTex(r"d(\text{Ana},C)", r"\le", r"d(\text{Ana},B)+d(B,C)", font_size=40, color=INK)
        tri[0].set_color(YELLOW)
        tri[2].set_color(TEAL)
        self.show_formula(tri, extra=[others.animate.set_opacity(.2), *[Create(m) for m in sides]])
        self.say("Nunca negativa, simétrica… y", f"{hl('el rodeo nunca es más corto', TEAL)} que ir directo.")

        line_y = 1.0
        xs = {"Ana": -2.6, "B": 0.0, "C": 2.6}
        flat = {k: np.array([v, line_y, 0]) for k, v in xs.items()}
        arcs = VGroup(ArcBetweenPoints(flat["Ana"], flat["B"], angle=-PI / 2, color=GREEN, stroke_width=5),
                      ArcBetweenPoints(flat["B"], flat["C"], angle=-PI / 2, color=GREEN, stroke_width=5),
                      ArcBetweenPoints(flat["Ana"], flat["C"], angle=-PI / 1.7, color=RED, stroke_width=5))
        tags = VGroup(MathTex("1^2=1", font_size=36, color=GREEN).next_to(arcs[0], UP, buff=.08),
                      MathTex("1^2=1", font_size=36, color=GREEN).next_to(arcs[1], UP, buff=.08),
                      MathTex("2^2=4", font_size=40, color=RED).next_to(arcs[2], UP, buff=.08))
        sq = MathTex(r"4", r">", r"1+1", font_size=52, color=RED)
        self.play(FadeOut(sides), FadeOut(self.grid), FadeOut(others),
                  self.ana[0].animate.move_to(flat["Ana"]), self.ana[1].animate.next_to(flat["Ana"], DOWN, buff=.2),
                  b[0].animate.move_to(flat["B"]), b[1].animate.next_to(flat["B"], DOWN, buff=.2),
                  c[0].animate.move_to(flat["C"]), c[1].animate.next_to(flat["C"], DOWN, buff=.2),
                  *self.set_formula(sq), FadeOut(self.txt), run_time=1.2)
        self.txt = None
        self.say(f"Al cuadrado se rompe: rodeo {hl('2', GREEN)}, directo {hl('4', RED)}.",
                 f"Ya {hl('no es una métrica', RED)} (y k-medias la usa).",
                 extra=[LaggedStart(*[AnimationGroup(Create(a), FadeIn(t)) for a, t in zip(arcs, tags)],
                                    lag_ratio=.35)], rt=1.6)
        self.play(FadeOut(arcs), FadeOut(tags), *self.clear_text(), FadeIn(self.grid),
                  self.ana[0].animate.move_to(ANA), self.ana[1].animate.next_to(ANA, DL, buff=.08),
                  b[0].animate.move_to(pos("B")), b[1].animate.next_to(pos("B"), UR, buff=.06),
                  c[0].animate.move_to(pos("C")), c[1].animate.next_to(pos("C"), UR, buff=.06),
                  others.animate.set_opacity(1), run_time=1.0)

    # ── 2 · forma ─────────────────────────────────────────────────────────
    def shape_act(self) -> None:
        self.set_title("La forma de la", "regla elige al vecino", extra=[Transform(self.nav_mob, self.nav(1))])
        p, r = ValueTracker(2.0), ValueTracker(0.01)
        ball = always_redraw(lambda: p_ball(p.get_value(), r.get_value(),
                                            color=TEAL if p.get_value() > 1.5 else ORANGE))
        self.add(ball)
        self.say(f"Inflamos un {hl('círculo', TEAL)} desde Ana:", "el primero que toca es su vecino.",
                 extra=[r.animate.set_value(D2["C"])], rt=1.5)
        self.play(self.cl["C"].animate.set_color(TEAL).scale(1.25), run_time=.4)
        fm = MathTex(rf"\text{{p\'ajaro: }}d_2 = {D2['C']:.2f}", font_size=44, color=TEAL)
        self.show_formula(fm)
        self.wait(1.0)

        self.say(f"Ahora como {hl('taxi', ORANGE)}: solo calles en cuadrícula.", "La bola se vuelve un rombo.",
                 extra=[p.animate.set_value(1.0), r.animate.set_value(0.6),
                        self.cl["C"].animate.set_color(BLUE).scale(1 / 1.25)], rt=1.6)
        self.play(r.animate.set_value(D1["B"]), run_time=1.0)
        self.play(self.cl["B"].animate.set_color(ORANGE).scale(1.25), run_time=.4)
        fm2 = MathTex(rf"\text{{taxi: }}d_1(B) = {D1['B']:.2f} < d_1(C) = {D1['C']:.2f}", font_size=40, color=ORANGE)
        self.show_formula(fm2)
        self.say(f"Mismos datos, otra regla: gana {hl('B', ORANGE)}.")
        self.play(*self.clear_text(), self.cl["B"].animate.set_color(BLUE).scale(1 / 1.25),
                  p.animate.set_value(2.0), r.animate.set_value(D2["C"]), run_time=.8)
        ball.clear_updaters()
        self.ball = ball

    # ── 3 · escala ────────────────────────────────────────────────────────
    def scale_act(self) -> None:
        self.set_title("Cambiar unidades", "cambia al vecino", extra=[Transform(self.nav_mob, self.nav(2))])
        self.play(self.cl["C"].animate.set_color(TEAL).scale(1.25), run_time=.4)
        self.say(f"Con el {hl('círculo', TEAL)} ganaba C. Ahora medimos", "el eje horizontal en otra unidad.")
        S = np.diag([SHRINK, 1, 1])
        moves = []
        for k, cl in self.cl.items():
            moves += [cl[0].animate.move_to(pos(k, SHRINK)), cl[1].animate.next_to(pos(k, SHRINK), UR, buff=.06)]
        self.say("El plano se encoge a lo ancho:", f"el círculo se vuelve {hl('elipse', TEAL)}.",
                 extra=[ApplyMatrix(S, VGroup(self.grid, self.ball), about_point=ANA), *moves], rt=1.8)
        new_ball = p_ball(2, DS["B"], color=ORANGE)
        self.play(Create(new_ball), self.cl["C"].animate.set_color(BLUE).scale(1 / 1.25),
                  self.cl["B"].animate.set_color(ORANGE).scale(1.25), run_time=1.0)
        fm = MathTex(rf"d(B) = {DS['B']:.2f} < d(C) = {DS['C']:.2f}", font_size=44, color=ORANGE)
        self.show_formula(fm)
        self.say(f"Gana {hl('B', ORANGE)}: la escala es un {hl('peso escondido', ORANGE)}.",
                 "Estandariza o decide los pesos a propósito.")
        self.play(*self.clear_text(), run_time=.4)
        self.plane_group = VGroup(self.grid, self.ball, new_ball, self.ana, *self.cl.values())

    # ── 4 · dimensión ─────────────────────────────────────────────────────
    def dimension_act(self) -> None:
        self.set_title("¿Y con muchas", "variables?", extra=[Transform(self.nav_mob, self.nav(3))])
        U = 1.55
        c0 = np.array([0, 1.55, 0])
        sq = Square(side_length=2 * U, color=MUTED, stroke_width=3).move_to(c0)
        circ = Circle(radius=U, color=TEAL, stroke_width=5, fill_color=TEAL, fill_opacity=.18).move_to(c0)
        corners = VGroup(*[Polygon(c0 + U * np.array([sx, sy, 0]),
                                   *[c0 + U * np.array([sx * math.cos(a), sy * math.sin(a), 0])
                                     for a in np.linspace(0, PI / 2, 20)],
                                   stroke_width=0, fill_color=RED, fill_opacity=.55)
                           for sx in (-1, 1) for sy in (-1, 1)])
        self.say(f"En 2D, el {hl('círculo', TEAL)} ocupa 78.5% del cuadrado.",
                 f"Las {hl('esquinas', RED)} son lo demás.",
                 extra=[FadeOut(self.plane_group), FadeIn(sq), FadeIn(circ), FadeIn(corners)], rt=1.2)

        rows = VGroup()
        for k, (pdim, frac) in enumerate(BALL.items()):
            lab = mk(f"{pdim} variables", size=26, color=MUTED)
            track = Rectangle(width=3.6, height=.38, stroke_color=GRID, stroke_width=1.5)
            fill = Rectangle(width=max(3.6 * frac, .02), height=.38, stroke_width=0,
                             fill_color=TEAL if frac > .3 else RED, fill_opacity=.95)
            val = mk(f"{100 * frac:.1f}%" if frac > .01 else (f"{100 * frac:.2f}%" if frac > 1e-4 else "≈ 0%"),
                     size=26, weight=BOLD, color=INK)
            y = 2.9 - .62 * k
            lab.move_to([-2.6, y, 0]).align_to([-3.7, 0, 0], LEFT)
            track.move_to([0.4, y, 0]).align_to([-1.4, 0, 0], LEFT)
            fill.move_to(track).align_to(track, LEFT)
            val.next_to(track, RIGHT, buff=.18)
            rows.add(VGroup(lab, track, fill, val))
        self.say("Con más variables, la bola ocupa", f"{hl('casi nada', RED)} del cubo: todo es esquina.",
                 extra=[FadeOut(VGroup(sq, circ, corners), shift=UP * .3),
                        LaggedStart(*[AnimationGroup(FadeIn(r[0]), Create(r[1]), GrowFromEdge(r[2], LEFT),
                                                     FadeIn(r[3])) for r in rows], lag_ratio=.25)], rt=2.4)
        big = VGroup(VGroup(mk("2D", size=28, color=MUTED), mk(f"{CONTRAST[2]:.0f}", size=60, weight=BOLD, color=TEAL))
                     .arrange(DOWN, buff=.12),
                     MathTex(r"\longrightarrow", font_size=60, color=MUTED),
                     VGroup(mk("1000D", size=28, color=MUTED),
                            mk(f"{CONTRAST[1000]:.2f}", size=60, weight=BOLD, color=RED)).arrange(DOWN, buff=.12)
                     ).arrange(RIGHT, buff=.45).move_to([0, 1.3, 0])
        cap = mk("(lejano − cercano) / cercano", size=24, color=MUTED).next_to(big, UP, buff=.35)
        self.say("Y las distancias se parecen todas:", f"el más lejano está apenas {hl('12%', RED)}",
                 "más lejos que el más cercano.",
                 extra=[FadeOut(rows), FadeIn(big, shift=UP * .2), FadeIn(cap)], rt=1.2)
        self.play(FadeOut(big), FadeOut(cap), *self.clear_text(), run_time=.5)

    # ── 5 · UMAP ──────────────────────────────────────────────────────────
    def umap_act(self) -> None:
        self.set_title("UMAP: confiar solo", "en lo cercano", extra=[Transform(self.nav_mob, self.nav(4))])
        c0 = np.array([0, 1.25, 0])
        pts = [c0 + np.array([x, y, 0]) for x, y in SP_XY]
        col = [interpolate_color(ManimColor(BLUE), ManimColor(PINK), min(1, 2 * i / (N_SP - 1))) if i < N_SP / 2
               else interpolate_color(ManimColor(PINK), ManimColor(YELLOW), 2 * i / (N_SP - 1) - 1)
               for i in range(N_SP)]
        dots = VGroup(*[Dot(p, radius=.085, color=c) for p, c in zip(pts, col)])
        self.say("Los datos reales no llenan el espacio:", f"viven sobre {hl('curvas y superficies', PINK)}.",
                 extra=[LaggedStart(*[FadeIn(d, scale=.5) for d in dots], lag_ratio=.02)], rt=1.6)

        a, b = pts[SP_A], pts[SP_B]
        ma = Circle(radius=.2, color=WHITE, stroke_width=4).move_to(a)
        mb = Circle(radius=.2, color=WHITE, stroke_width=4).move_to(b)
        air = Line(a, b, color=RED, stroke_width=6)
        path = VMobject(color=GREEN, stroke_width=6).set_points_smoothly(pts[SP_A:SP_B + 1])
        self.play(Create(ma), Create(mb), Create(air), run_time=.8)
        self.say(f"Por el {hl('aire', RED)} están cerca; sobre la", f"{hl('curva', GREEN)}, a una vuelta entera.",
                 extra=[Create(path)], rt=2.0)
        fm = MathTex(rf"\text{{aire: }}{AIR:.1f}\qquad \text{{curva: }}{ALONG:.1f}", font_size=44, color=INK)
        fm[0][:5].set_color(RED)
        self.show_formula(fm)
        self.wait(.8)

        edges = VGroup(*[Line(pts[i], pts[j], color=PINK, stroke_width=2.5, stroke_opacity=.8)
                         for i, j in SP_EDGES]).set_z_index(-1)
        self.play(FadeOut(air), FadeOut(path), *self.set_formula(None), run_time=.5)
        self.say(f"UMAP solo une a cada punto con", f"sus {hl('vecinos más cercanos', PINK)}.",
                 extra=[Create(edges)], rt=1.6)

        flat = [np.array([-3.4 + 6.8 * i / (N_SP - 1), 1.25, 0]) for i in range(N_SP)]
        flat_edges = VGroup(*[Line(flat[i], flat[j], color=PINK, stroke_width=2.5, stroke_opacity=.8)
                              for i, j in SP_EDGES]).set_z_index(-1)
        self.say(f"Luego dibuja conservando ese grafo:", f"{hl('desenrolla', PINK)} la curva.",
                 extra=[FadeOut(edges, run_time=.3),
                        *[d.animate.move_to(f).scale(.55) for d, f in zip(dots, flat)],
                        ma.animate.move_to(flat[SP_A]), mb.animate.move_to(flat[SP_B])], rt=2.0)
        self.play(Create(flat_edges), run_time=.8)
        self.say("Conserva quién es vecino de quién;", f"{hl('no', RED)} tamaños ni distancias entre grupos.")
        self.play(*[FadeOut(m) for m in (dots, flat_edges, ma, mb, self.head, self.nav_mob)],
                  *self.clear_text(), run_time=.6)

    # ── cierre ────────────────────────────────────────────────────────────
    def closing(self) -> None:
        head = self.title("Medir la distancia")
        rows = VGroup()
        chip_w = 2.75
        for (name, col), text in zip(STEPS, ["4 reglas; d² no las cumple",
                                             "pájaro: C · taxi: B",
                                             "otra unidad, otro vecino",
                                             "todo queda igual de lejos",
                                             "solo vecinos cercanos"]):
            chip = RoundedRectangle(corner_radius=.14, width=chip_w, height=.74, stroke_color=col,
                                    fill_color=col, fill_opacity=.14, stroke_width=2.5)
            tag = mk(name, size=28, weight=BOLD, color=col).move_to(chip)
            if tag.width > chip_w - .3:
                tag.scale_to_fit_width(chip_w - .3)
            rows.add(VGroup(VGroup(chip, tag), mk(text, size=26)).arrange(RIGHT, buff=.3))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=.28)
        if rows.width > 7.3:
            rows.scale_to_fit_width(7.3)
        rows.move_to([0, 1.75, 0])
        note = mk("El parecido no se observa: se define.", size=32, color=YELLOW).move_to([0, -1.05, 0])
        if note.width > 7.3:
            note.scale_to_fit_width(7.3)
        who = VGroup(mk(NAME, size=38, weight=BOLD), mk(HANDLE, size=36, color=BLUE)) \
            .arrange(DOWN, buff=.16).move_to([0, -2.85, 0])
        self.play(FadeIn(head, shift=DOWN * .1),
                  LaggedStart(*[FadeIn(r, shift=RIGHT * .2) for r in rows], lag_ratio=.2), run_time=1.4)
        self.wait(2.4)
        self.play(FadeIn(note, shift=UP * .1), run_time=.6)
        self.wait(1.6)
        self.play(FadeIn(who, shift=UP * .1), run_time=.6)
        self.wait(3.0)
