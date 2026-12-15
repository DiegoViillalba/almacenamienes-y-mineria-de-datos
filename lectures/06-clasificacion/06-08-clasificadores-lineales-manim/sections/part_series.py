"""Estructura de la serie: tres videos de «Clasificadores lineales».

Cada video abre con una portada (título del tema, como una clase de curso),
una diapositiva de objetivos con la pregunta guía y el mapa de la serie, y
termina con un resumen que enlaza con el siguiente. Además hay tres pausas de
«predice antes de ver». Todo el texto de títulos y objetivos vive en ``VIDEOS``
para editarlo en un solo lugar (el guion de YouTube lo lee de aquí).
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.data import TWO
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, RED, TEAL,
                            YELLOW, card, pill, safe_text, tex)

SERIES = "Clasificadores lineales"

VIDEOS = {
    1: dict(
        n="1/3", color=TEAL,
        topic=["Fronteras de decisión,", "perceptrón y", "mínimos cuadrados"],
        short="Fronteras de decisión, perceptrón y mínimos cuadrados",
        chip="1 · Geometría y mínimos cuadrados",
        question="Dos rectas aciertan igual:\n¿cuál elegir? ¿Y por qué la\npérdida cuadrática se queda\ncorta para clasificar?",
        objectives=[
            ("Interpretar", "$\\mathbf{w}$ y $b$ como dirección y desplazamiento de la frontera"),
            ("Formular", "el aprendizaje como minimizar una pérdida empírica"),
            ("Derivar", "mínimos cuadrados y leerlos como máxima verosimilitud"),
            ("Explicar", "por qué cuadrados falla al clasificar y qué propone Fisher"),
        ],
        prereq="Producto punto, matrices y derivadas básicas",
    ),
    2: dict(
        n="2/3", color=GREEN,
        topic=["Regresión logística,", "descenso de gradiente", "y SVM"],
        short="Regresión logística, descenso de gradiente y SVM",
        chip="2 · Logística, gradiente y SVM",
        question="¿Qué pérdida sí sirve\npara clasificar, y cómo se\noptimiza en la práctica?",
        objectives=[
            ("Calcular", "probabilidades con la sigmoide y escribir la pérdida logística"),
            ("Predecir", "cuántos pasos de gradiente necesita una pérdida según su curvatura"),
            ("Distinguir", "descenso de gradiente, mini-lotes y SGD"),
            ("Comparar", "perceptrón, SVM y regularización L1/L2 como cambios de pérdida"),
        ],
        prereq="Video 1: pérdida empírica y mínimos cuadrados",
    ),
    3: dict(
        n="3/3", color=PINK,
        topic=["Clasificación multiclase,", "softmax y kernels"],
        short="Clasificación multiclase, softmax y kernels",
        chip="3 · Multiclase, softmax y kernels",
        question="¿Cómo pasamos de dos\nclases a $K$, y qué hacemos\ncuando una recta no alcanza?",
        objectives=[
            ("Extender", "el clasificador a $K$ clases con softmax y entropía cruzada"),
            ("Derivar", "el gradiente de softmax y compararlo con perceptrón y SVM multiclase"),
            ("Evitar", "desbordamientos numéricos y controlar la temperatura"),
            ("Explicar", "por qué un kernel curva la frontera en $x$ y es lineal en $\\varphi(x)$"),
        ],
        prereq="Videos 1 y 2: pérdida logística y descenso de gradiente",
    ),
}

NEXT_TEXT = {
    1: "Siguiente · Video 2/3: Regresión logística, descenso de gradiente y SVM",
    2: "Siguiente · Video 3/3: Clasificación multiclase, softmax y kernels",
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
        if part == 1:
            sx, sy, cx, cy = 0.42, 0.50, 5.0, -0.15
            mp = lambda x, y: [cx + (x - 5) * sx, cy + (y - 4) * sy, 0]
            for x, y, c in TWO:
                if c < 0:
                    art.add(Dot(mp(x, y), radius=0.11, color=BLUE, fill_opacity=0.85))
                else:
                    art.add(Square(0.2, color=ORANGE, fill_opacity=0.85, stroke_width=0)
                            .move_to(mp(x, y)))
            art.add(Line(mp(2.2, 7.4), mp(8.2, 0.6), color=INK, stroke_width=4))
            art.add(Arrow(mp(5.2, 4.3), mp(6.4, 5.5), buff=0, color=RED, stroke_width=6,
                          max_tip_length_to_length_ratio=0.35))
        elif part == 2:
            ax = Axes(x_range=[-6, 6, 2], y_range=[0, 1, 0.5], x_length=4.6, y_length=3.0,
                      tips=False, axis_config={"color": GRID, "stroke_width": 2,
                                               "include_ticks": False}).move_to([4.7, -0.1, 0])
            sig = lambda z: 1 / (1 + np.exp(-z))
            art.add(ax)
            art.add(DashedLine(ax.c2p(-6, 0.5), ax.c2p(6, 0.5), color=GRID, stroke_width=2))
            art.add(ax.plot(lambda z: float(sig(z)), x_range=[-6, 6], color=GREEN, stroke_width=6,
                            use_smoothing=False))
            for z in (-4.6, -3.4, -2.4, -1.2):
                art.add(Dot(ax.c2p(z, 0.0), radius=0.11, color=BLUE, fill_opacity=0.9))
            for z in (1.0, 2.3, 3.5, 4.8):
                art.add(Square(0.2, color=ORANGE, fill_opacity=0.9, stroke_width=0
                               ).move_to(ax.c2p(z, 1.0)))
        else:
            c = np.array([4.9, -0.15, 0])
            art.add(Circle(radius=1.15, color=YELLOW, stroke_width=4).move_to(c))
            for a in np.linspace(0, 2 * np.pi, 8, endpoint=False) + 0.4:
                art.add(Dot(c + 0.55 * np.array([np.cos(a), np.sin(a), 0]) * (0.6 + 0.5 * (a % 1)),
                            radius=0.11, color=BLUE, fill_opacity=0.9))
            for a in np.linspace(0, 2 * np.pi, 10, endpoint=False) + 0.1:
                art.add(Square(0.2, color=ORANGE, fill_opacity=0.9, stroke_width=0).move_to(
                    c + 1.75 * np.array([np.cos(a), np.sin(a), 0]) * (1 + 0.12 * np.sin(5 * a))))
        return art

    def _drop_branding(self) -> None:
        if self.branding is not None and self.branding in self.mobjects:
            self.remove(self.branding)

    # --------------------------------------------------------------- portada
    def series_cover(self, part: int) -> None:
        """Portada del video ``part``: ya llamado ``beat`` por quien invoca."""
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
        strip = series_strip(part)
        self.play(FadeIn(strip))

    # ---------------------------------------------------------------- resumen
    def video_summary(self, part: int) -> None:
        v = VIDEOS[part]
        self.start(f"Resumen · Video {v['n']}", "Lo esencial de este video", v["color"])
        items = {
            1: [
                (r"Clasificador lineal: $\hat y = \mathrm{signo}(\mathbf{w}^\top\mathbf{x} + b)$; $\mathbf{w}$ gira, $b$ desliza", PURPLE),
                (r"Aprender = minimizar la pérdida empírica $\hat R(\mathbf{w}) = \frac{1}{N}\sum_i L(y_i, f(\mathbf{x}_i))$", BLUE),
                (r"Mínimos cuadrados: $\hat{\mathbf{w}} = (X^\top X)^{-1}X^\top\mathbf{y}$; es máxima verosimilitud con ruido gaussiano", TEAL),
                (r"Fisher: $\mathbf{w} \propto S_W^{-1}(\mathbf{m}_A - \mathbf{m}_B)$ separa las sombras", GREEN),
                ("Pero cuadrados castiga el acierto lejano: hace falta otra pérdida", RED),
            ],
            2: [
                (r"Logística: $p = \sigma(\mathbf{w}^\top\mathbf{x} + b)$, pérdida $\log(1 + e^{-y z})$, sin fórmula cerrada", GREEN),
                (r"Descenso de gradiente: $\mathbf{w} \leftarrow \mathbf{w} - \eta\nabla L$; paso $1/\mathrm{curvatura}$", BLUE),
                ("Parábola: 1 paso desde cualquier inicio. Sigmoide: 12, 15 o 36 según el inicio", YELLOW),
                ("SGD: un dato o un mini-lote estima el gradiente; barato y ruidoso", ORANGE),
                (r"Perceptrón y SVM: bisagra $\max(0, 1 - y z)$; SVM añade $\|\mathbf{w}\|^2$. L2 encoge; L1 anula", PINK),
            ],
        }[part]
        rows = VGroup(*[pill(t, c, size=22, width=12.2) for t, c in items]
                      ).arrange(DOWN, buff=0.2).move_to([0, 0.0, 0])
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rows], lag_ratio=0.25),
                  run_time=2.4)
        nxt = safe_text(NEXT_TEXT[part], size=24, color=VIDEOS[part + 1]["color"], weight=BOLD
                        ).move_to([0, -2.85, 0])
        self.play(FadeIn(nxt))

    # --------------------------------------------------------------- pausa
    def predict_pause(self, part: int, setup: list[str], question: str,
                      options: list[str]) -> None:
        """Pausa «predice antes de ver»; ``beat`` lo llama quien invoca."""
        v = VIDEOS[part]
        self.start(f"Pausa · Video {v['n']}", "Predice antes de ver", YELLOW)
        setup_m = VGroup(*[safe_text(t, size=24, color=MUTED) for t in setup]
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

    def pause_steps(self) -> None:
        self.beat("64")
        self.predict_pause(
            2,
            ["Los seis estudiantes, un solo parámetro $w$ (la pendiente).",
             r"Descenso de gradiente con paso $\eta = 1/\mathrm{curvatura}$."],
            "¿Cuántos pasos necesita cada pérdida para llegar al mínimo?",
            ["Ambas llegan en 1 paso",
             "Parábola: 1 paso. Sigmoide: varios, según el punto de partida",
             "Ambas necesitan unas doce iteraciones"])

    # ------------------------------------------------------- bloques de acto
    def end_video_1(self) -> None:
        self.beat("46")
        self.video_summary(1)
        self.beat("47")
        self.series_cover(2)
        self.beat("48")
        self.objectives(2)

    def end_video_2(self) -> None:
        self.beat("100")
        self.video_summary(2)
        self.beat("101")
        self.series_cover(3)
        self.beat("102")
        self.objectives(3)
