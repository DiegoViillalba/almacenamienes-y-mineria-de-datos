"""Estructura de la serie: tres videos de «Redes neuronales».

Cada video abre con una portada (título del tema, como una clase de curso), una
diapositiva de objetivos con la pregunta guía y el mapa de la serie, y termina
con un resumen que enlaza con el siguiente. Hay además una pausa «predice antes
de ver» por video. Todo el texto de títulos y objetivos vive en ``VIDEOS`` para
editarlo en un solo lugar (``sincronizar_guion.py`` comprueba que coincida).
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, RED, TEAL,
                            YELLOW, card, pill, safe_text)

SERIES = "Redes neuronales"

VIDEOS = {
    1: dict(
        n="1/3", color=TEAL,
        topic=["De la neurona a la red:", "activaciones, capas y", "aproximación universal"],
        short="De la neurona a la red: activaciones, capas y aproximación universal",
        chip="1 · Neurona, ReLU y profundidad",
        question="Ninguna recta separa\nBaarle. ¿Qué le falta\na un clasificador lineal\npara lograrlo?",
        objectives=[
            ("Calcular", "la salida de una neurona y leerla como un hiperplano"),
            ("Nombrar", "capas, unidades, profundidad y ancho de una red hacia adelante"),
            ("Demostrar", "que sin activación cualquier red profunda es lineal"),
            ("Explicar", "cómo ReLU dobla el plano y por qué la profundidad multiplica regiones"),
        ],
        prereq="Video de clasificadores lineales: $\\mathbf{w}^\\top\\mathbf{x} + b$ y la sigmoide",
    ),
    2: dict(
        n="2/3", color=RED,
        topic=["Aprender una red:", "salidas, pérdidas y", "retropropagación"],
        short="Aprender una red: salidas, pérdidas y retropropagación",
        chip="2 · Pérdida, gradiente y backprop",
        question="¿De dónde salen los\n337 números de la red,\ny cómo se calcula el\ngradiente de cada uno?",
        objectives=[
            ("Escribir", "una red en forma matricial y contar sus parámetros"),
            ("Elegir", "la salida y la pérdida: lineal, sigmoide o softmax"),
            ("Calcular", "a mano un paso hacia adelante y uno hacia atrás"),
            ("Reconocer", "la no convexidad y el gradiente que se desvanece"),
        ],
        prereq="Video 1/3 y el descenso de gradiente de los clasificadores lineales",
    ),
    3: dict(
        n="3/3", color=PINK,
        topic=["Redes convolucionales", "y recurrentes"],
        short="Redes convolucionales y recurrentes",
        chip="3 · CNN y RNN",
        question="Si la entrada es una\nfoto o una frase, ¿qué\nestructura debe respetar\nla red?",
        objectives=[
            ("Calcular", "una convolución, el tamaño de su salida y su pooling"),
            ("Contar", "los pesos de una CNN y compararlos con una red densa"),
            ("Seguir", "las dimensiones de LeNet-5 y la idea de ResNet"),
            ("Desplegar", "una red recurrente en el tiempo y explicar por qué existe la LSTM"),
        ],
        prereq="Videos 1/3 y 2/3: capas, ReLU y retropropagación",
    ),
}

NEXT_TEXT = {
    1: "Siguiente · Video 2/3: Aprender una red: salidas, pérdidas y retropropagación",
    2: "Siguiente · Video 3/3: Redes convolucionales y recurrentes",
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
        cx, cy = 4.8, -0.1
        if part == 1:
            cols = [2, 4, 4, 1]
            xs = [cx - 1.9, cx - 0.65, cx + 0.65, cx + 1.9]
            colors = [BLUE, TEAL, PURPLE, YELLOW]
            layers = []
            for n, x, c in zip(cols, xs, colors):
                ys = np.linspace(0.55 * (n - 1), -0.55 * (n - 1), n)
                layers.append([np.array([x, cy + y, 0]) for y in ys])
                for y in ys:
                    art.add(Circle(radius=0.17, stroke_color=c, stroke_width=3, fill_color=PANEL,
                                   fill_opacity=1).move_to([x, cy + y, 0]).set_z_index(2))
            for a, b in zip(layers[:-1], layers[1:]):
                for p in a:
                    for q in b:
                        art.add(Line(p, q, stroke_width=1.3, color=GRID))
        elif part == 2:
            ax = Axes(x_range=[-3, 3, 1], y_range=[0, 4, 1], x_length=4.4, y_length=3.0, tips=False,
                      axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                      ).move_to([cx, cy, 0])
            f = lambda w: 0.35 * (w - 0.8) ** 2 + 0.25 * np.sin(2.2 * w) + 0.6
            art.add(ax, ax.plot(f, x_range=[-2.6, 3, 0.01], color=RED, stroke_width=6))
            w = -2.3
            for _ in range(5):
                s = 0.7 * (w - 0.8) + 0.55 * np.cos(2.2 * w)
                w2 = w - 0.9 * s
                art.add(Arrow(ax.c2p(w, f(w) + 0.25), ax.c2p(w2, f(w2) + 0.25), buff=0.05,
                              color=YELLOW, stroke_width=4, max_tip_length_to_length_ratio=0.3))
                w = w2
            art.add(Dot(ax.c2p(w, f(w)), radius=0.12, color=YELLOW))
        else:
            for i in range(5):
                for j in range(5):
                    on = (i - 2) ** 2 + (j - 2) ** 2 <= 4 and abs(i - j) != 4
                    art.add(Square(0.36, stroke_color=GRID, stroke_width=1.2,
                                   fill_color=PINK if on else PANEL, fill_opacity=0.7 if on else 1
                                   ).move_to([cx - 0.9 + j * 0.38, cy + 0.95 - i * 0.38, 0]))
            art.add(Square(0.38 * 3, stroke_color=YELLOW, stroke_width=5).move_to(
                [cx - 0.9 + 0.38, cy + 0.95 - 0.38, 0]))
            loop = Arc(radius=0.42, start_angle=-PI / 2 + 0.3, angle=2 * PI - 0.6, color=PINK,
                       stroke_width=4).move_to([cx + 0.2, cy - 1.75, 0])
            box = RoundedRectangle(corner_radius=0.1, width=0.9, height=0.55, stroke_color=PINK,
                                   stroke_width=3, fill_color=PANEL, fill_opacity=1
                                   ).move_to([cx - 0.35, cy - 1.75, 0])
            art.add(loop, box, safe_text("$h_t$", size=22).move_to(box))
        return art

    def _drop_branding(self) -> None:
        if self.branding is not None and self.branding in self.mobjects:
            self.remove(self.branding)

    # --------------------------------------------------------------- portada
    def series_cover(self, part: int) -> None:
        """Portada del video ``part``: ``beat`` lo llama quien invoca."""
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

    # ------------------------------------------------------------- objetivos
    def objectives(self, part: int) -> None:
        v = VIDEOS[part]
        self.clear()
        if self.branding is None:
            self.add_branding()
        elif self.branding not in self.mobjects:
            self.add(self.branding)
        head = self.heading(f"Video {v['n']} · Objetivos", "Al terminar podrás…", v["color"])
        self.play(FadeIn(head), run_time=0.35)
        self.cur_head = head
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
                (r"Neurona: $\hat y = f(\mathbf{w}^\top\mathbf{x} + b)$; sin $f$, una sola frontera recta", TEAL),
                (r"Red hacia adelante: $f^{(3)}(f^{(2)}(f^{(1)}(\mathbf{x})))$; profundidad, ancho y unidades", BLUE),
                (r"Sin activación: $W_3W_2W_1\mathbf{x} + \mathbf{b}'$ es otra recta (75.2 % en Baarle)", RED),
                ("ReLU dobla el plano: rectas → polígonos → unión con huecos", PURPLE),
                ("Aproximación universal con una capa; la profundidad ahorra neuronas: $2k$ contra $2^k - 1$", YELLOW),
            ],
            2: [
                (r"Forma matricial: $\mathbf{h}^{(l)} = \mathrm{ReLU}(W^{(l)}\mathbf{h}^{(l-1)} + \mathbf{b}^{(l)})$; 337 parámetros", TEAL),
                ("Salida lineal, sigmoide o softmax; pérdida cuadrática o entropía cruzada", GREEN),
                ("La pérdida de una red no es convexa: el punto de partida importa", RED),
                (r"Retropropagación: $\boldsymbol\delta^{(l)} = (W^{(l+1)\top}\boldsymbol\delta^{(l+1)})\odot f'(\mathbf{z}^{(l)})$", PURPLE),
                ("Con sigmoides el gradiente se desvanece: $0.25^{10} \\approx 10^{-6}$", YELLOW),
            ],
        }[part]
        rows = VGroup(*[pill(t, c, size=22, width=12.2) for t, c in items]
                      ).arrange(DOWN, buff=0.2).move_to([0, 0.0, 0])
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rows], lag_ratio=0.25),
                  run_time=2.4)
        nxt = safe_text(NEXT_TEXT[part], size=24, color=VIDEOS[part + 1]["color"], weight=BOLD,
                        max_width=12.4).move_to([0, -2.85, 0])
        self.play(FadeIn(nxt))

    # --------------------------------------------------------------- pausa
    def predict_pause(self, part: int, setup: list[str], question: str,
                      options: list[str]) -> None:
        """Pausa «predice antes de ver»; ``beat`` lo llama quien invoca."""
        v = VIDEOS[part]
        self.start(f"Pausa · Video {v['n']}", "Predice antes de ver", YELLOW)
        setup_m = VGroup(*[safe_text(t, size=24, color=MUTED, max_width=11.8) for t in setup]
                         ).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        q = safe_text(question, size=32, color=INK, weight=BOLD, max_width=11.8)
        top = VGroup(setup_m, q).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        top.move_to([0, 1.0, 0]).align_to([-6.2, 0, 0], LEFT)
        opts = VGroup(*[pill(f"{'ABC'[i]} · {t}", [BLUE, GREEN, PINK][i], size=22, width=11.8)
                        for i, t in enumerate(options)]).arrange(DOWN, buff=0.16)
        opts.next_to(top, DOWN, buff=0.4).align_to(top, LEFT)
        stop = safe_text("PAUSA EL VIDEO · piensa 20 segundos y elige antes de continuar",
                         size=22, color=YELLOW, weight=BOLD).move_to([0, -3.12, 0])
        self.play(FadeIn(setup_m), FadeIn(q))
        self.play(LaggedStart(*[FadeIn(o, shift=UP * 0.1) for o in opts], lag_ratio=0.3))
        self.play(FadeIn(stop))

    # ------------------------------------------------------- bloques de acto
    def start_video_1(self) -> None:
        self.beat("v1_portada")
        self.series_cover(1)
        self.beat("v1_objetivos")
        self.objectives(1)

    def end_video_1(self) -> None:
        self.beat("v1_resumen")
        self.video_summary(1)
        self.beat("v2_portada")
        self.series_cover(2)
        self.beat("v2_objetivos")
        self.objectives(2)

    def end_video_2(self) -> None:
        self.beat("v2_resumen")
        self.video_summary(2)
        self.beat("v3_portada")
        self.series_cover(3)
        self.beat("v3_objetivos")
        self.objectives(3)
