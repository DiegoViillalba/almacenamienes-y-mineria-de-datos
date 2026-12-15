"""Actos puente (complemento CME 250, lecture 8).

1. De los modelos supervisados a las redes: todos aprenden una f(x; θ); los
   lineales son fáciles pero rectos, los kernels eligen φ(x) a mano y las redes
   aprenden φ(x).
2. Terminología de una red hacia adelante: composición f⁽³⁾(f⁽²⁾(f⁽¹⁾(x))),
   capas de entrada, ocultas y de salida, unidades, profundidad y ancho.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, RED, TEAL,
                            YELLOW, card, pill, safe_text, tex)


def net_diagram(sizes, xs, colors, *, spread=0.95, r=0.24, y0=-0.35):
    """Capas de nodos y aristas. Devuelve (capas, aristas por transición)."""
    layers = VGroup()
    for n, x, c in zip(sizes, xs, colors):
        ys = np.linspace(spread * (n - 1) / 2, -spread * (n - 1) / 2, n)
        layers.add(VGroup(*[Circle(radius=r, stroke_color=c, stroke_width=3, fill_color=PANEL,
                                   fill_opacity=1).move_to([x, y0 + y, 0]).set_z_index(3)
                            for y in ys]))
    edges = VGroup()
    for a, b in zip(layers[:-1], layers[1:]):
        edges.add(VGroup(*[Line(u.get_center(), v.get_center(), stroke_width=1.6, color=GRID,
                                stroke_opacity=0.8) for u in a for v in b]))
    return layers, edges


class BridgeSection:
    def bridge(self) -> None:
        self.models_family()
        self.learned_features()

    def terminology(self) -> None:
        self.feedforward_terms()

    # ------------------------------------------------------------------
    def models_family(self) -> None:
        self.beat("puente_modelos")
        self.start("Aprendizaje supervisado", "Todos los modelos aprenden una $f(\\mathbf{x};\\theta)$", BLUE)
        rows = [
            ("Regresión lineal", r"f(\mathbf{x}) = \beta_0 + \sum_{j=1}^{p}\beta_j x_j", TEAL),
            ("Regresión logística", r"f(\mathbf{x}) = \sigma\Big(\beta_0 + \sum_{j=1}^{p}\beta_j x_j\Big)", GREEN),
            ("SVM con kernel", r"f(\mathbf{x}) = \beta_0 + \sum_{i\in\mathcal{S}}\alpha_i\,K(\mathbf{x}, \mathbf{x}^{(i)})", PINK),
            ("Árbol de decisión", r"f(\mathbf{x}) = \sum_{m=1}^{M} c_m\,\mathbf{1}\{\mathbf{x}\in R_m\}", ORANGE),
        ]
        group = VGroup()
        for name, form, col in rows:
            group.add(VGroup(safe_text(name, size=24, color=col, weight=BOLD),
                             tex(form, size=32, max_width=7.4)))
        for g in group:
            g[1].move_to([1.6, 0, 0])
            g[0].move_to([-4.4, 0, 0]).align_to([-6.2, 0, 0], LEFT)
        group.arrange(DOWN, buff=0.26, aligned_edge=LEFT).move_to([0, 0.3, 0])
        for g in group:
            g[1].set_x(1.7)
        self.play(LaggedStart(*[FadeIn(g, shift=RIGHT * 0.12) for g in group], lag_ratio=0.3),
                  run_time=2.6)
        nn = VGroup(safe_text("Red neuronal", size=26, color=YELLOW, weight=BOLD),
                    tex(r"f(\mathbf{x}) = f^{(3)}\big(f^{(2)}\big(f^{(1)}(\mathbf{x})\big)\big)", size=36,
                        color=YELLOW))
        nn[0].align_to(group[0][0], LEFT).set_y(-2.45)
        nn[1].set_x(1.7).set_y(-2.45)
        rule = Line([-6.2, -1.95, 0], [6.2, -1.95, 0], color=GRID, stroke_width=1.5)
        self.play(Create(rule), FadeIn(nn, shift=UP * 0.1))
        note = safe_text("datos $(\\mathbf{x}^{(i)}, y^{(i)})$  →  elegir $\\theta$ para que $f \\approx f^{*}$",
                         size=21, color=MUTED).move_to([0, -3.05, 0])
        self.play(FadeIn(note))

    # ------------------------------------------------------------------
    def learned_features(self) -> None:
        self.beat("puente_kernels")
        self.start("De lo lineal a las redes", "¿Quién elige las características $\\varphi(\\mathbf{x})$?", PINK)

        def pipe(y, phi_text, phi_col, note):
            x = pill("$\\mathbf{x}$", BLUE, width=1.1, size=24).move_to([-5.6, y, 0])
            phi = pill(phi_text, phi_col, width=3.6, size=21).move_to([-2.6, y, 0])
            lin = pill("$\\mathbf{w}^\\top\\varphi(\\mathbf{x}) + b$", YELLOW, width=3.0, size=21
                       ).move_to([1.0, y, 0])
            out = pill("$\\hat y$", GREEN, width=1.0, size=24).move_to([3.4, y, 0])
            arrows = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.08, color=GRID, stroke_width=3,
                                    max_tip_length_to_length_ratio=0.25)
                              for a, b in ((x, phi), (phi, lin), (lin, out))])
            n = safe_text(note, size=21, color=MUTED, max_width=2.6).next_to(out, RIGHT, buff=0.3)
            return VGroup(x, phi, lin, out, arrows, n)

        rows = VGroup(
            pipe(1.45, "$\\varphi(\\mathbf{x}) = \\mathbf{x}$", INK, "sólo rectas"),
            pipe(0.0, "$\\varphi$ elegido a mano: kernel", PINK, "hay que adivinar $K$"),
            pipe(-1.45, "$\\varphi$ aprendido: capas ocultas", TEAL, "rasgos aprendidos"),
        )
        tags = VGroup(*[safe_text(t, size=20, color=c, weight=BOLD) for t, c in
                        (("Lineal", MUTED), ("Kernel", PINK), ("Red", TEAL))])
        for t, r in zip(tags, rows):
            t.next_to(r[0], UP, buff=0.12).align_to(r[0], LEFT)
        for i, r in enumerate(rows):
            self.play(FadeIn(r[:4]), FadeIn(tags[i]), *[GrowArrow(a) for a in r[4]],
                      FadeIn(r[5]), run_time=0.9)
        box = SurroundingRectangle(rows[2][1], color=TEAL, buff=0.08, corner_radius=0.12,
                                   stroke_width=4)
        msg = safe_text("Una red es un clasificador lineal sobre características que ella misma aprende",
                        size=23, color=TEAL, weight=BOLD, max_width=12.6).move_to([0, -2.85, 0])
        self.play(Create(box), FadeIn(msg, shift=UP * 0.1))

    # ------------------------------------------------------------------
    def feedforward_terms(self) -> None:
        self.beat("terminos_flujo")
        self.start("Redes hacia adelante", "Una red es una composición de funciones", BLUE)
        xs = [-5.6, -3.4, -1.2, 1.0]
        layers, edges = net_diagram((3, 4, 4, 1), xs, (BLUE, TEAL, PURPLE, YELLOW), y0=-0.2)
        self.play(LaggedStart(*[FadeIn(l) for l in layers], lag_ratio=0.15))
        self.play(*[Create(e) for e in edges], run_time=1.2)
        fl = VGroup(*[tex(f"f^{{({k + 1})}}", size=32, color=c).move_to(
            [(xs[k] + xs[k + 1]) / 2, 1.95, 0]) for k, c in enumerate((TEAL, PURPLE, YELLOW))])
        xin = tex(r"\mathbf{x}", size=36, color=BLUE).next_to(layers[0], LEFT, buff=0.35)
        yout = tex(r"\hat y", size=36, color=YELLOW).next_to(layers[3], RIGHT, buff=0.35)
        self.play(FadeIn(xin), FadeIn(yout), FadeIn(fl))
        pulses = VGroup(*[Dot(n.get_center(), radius=0.09, color=YELLOW).set_z_index(5)
                          for n in layers[0]])
        self.play(FadeIn(pulses))
        for k in range(1, 4):
            new = VGroup(*[Dot(n.get_center(), radius=0.09, color=YELLOW).set_z_index(5)
                           for n in layers[k]])
            self.play(ReplacementTransform(pulses, new), run_time=0.6)
            pulses = new
        self.play(FadeOut(pulses))
        comp = tex(r"\hat y = f(\mathbf{x};\theta) = f^{(3)}\big(f^{(2)}\big(f^{(1)}(\mathbf{x})\big)\big)",
                   size=34).move_to([0, -2.55, 0])
        side = VGroup(
            safe_text("hacia adelante:", size=21, color=MUTED),
            safe_text("la información fluye de", size=21),
            safe_text("$\\mathbf{x}$ a $\\hat y$, sin ciclos", size=21),
            safe_text("también: perceptrón", size=21, color=MUTED),
            safe_text("multicapa (MLP)", size=21, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([4.6, 0.2, 0])
        self.play(Write(comp), FadeIn(side, shift=LEFT * 0.1))
        self.ff = VGroup(layers, edges, fl, xin, yout)
        self.ff_side, self.ff_comp = side, comp

        self.beat("terminos_nombres")
        head = self.swap_heading(self.cur_head, "Redes hacia adelante", "Capas, unidades, profundidad y ancho", BLUE)
        self.play(FadeOut(self.ff_side), FadeOut(self.ff_comp), FadeOut(fl))
        top = 2.0
        b_in = safe_text("entrada", size=20, color=BLUE, weight=BOLD).move_to([xs[0], top, 0])
        b_hid = BraceBetweenPoints([xs[1] - 0.4, top - 0.15, 0], [xs[2] + 0.4, top - 0.15, 0],
                                   direction=UP, color=TEAL)
        t_hid = safe_text("capas ocultas", size=20, color=TEAL, weight=BOLD).next_to(b_hid, UP, buff=0.08)
        b_out = safe_text("salida", size=20, color=YELLOW, weight=BOLD).move_to([xs[3], top, 0])
        self.play(FadeIn(b_in), GrowFromCenter(b_hid), FadeIn(t_hid), FadeIn(b_out))
        unit = Circle(radius=0.34, color=YELLOW, stroke_width=4).move_to(layers[1][0])
        unit_t = safe_text("unidad", size=19, color=YELLOW).next_to(unit, LEFT, buff=0.12)
        width_b = BraceBetweenPoints(layers[2][0].get_top() + RIGHT * 0.45,
                                     layers[2][-1].get_bottom() + RIGHT * 0.45, direction=RIGHT,
                                     color=PURPLE)
        width_t = safe_text("ancho $= 4$", size=19, color=PURPLE).next_to(layers[2], DOWN, buff=0.15)
        self.play(Create(unit), FadeIn(unit_t), GrowFromCenter(width_b), FadeIn(width_t))
        depth = BraceBetweenPoints([xs[1] - 0.3, -2.3, 0], [xs[3] + 0.3, -2.3, 0], direction=DOWN,
                                   color=RED)
        depth_t = safe_text("profundidad $= 3$ capas con pesos", size=20, color=RED).next_to(depth, DOWN, buff=0.08)
        self.play(GrowFromCenter(depth), FadeIn(depth_t))
        defs = VGroup(
            VGroup(safe_text("oculta", size=21, color=TEAL, weight=BOLD),
                   safe_text("los datos no dicen cuánto debe valer", size=19, color=INK)),
            VGroup(safe_text("unidad", size=21, color=YELLOW, weight=BOLD),
                   safe_text("cada componente: $f(\\mathbf{w}^\\top\\mathbf{h} + b)$", size=19, color=INK)),
            VGroup(safe_text("activación", size=21, color=PURPLE, weight=BOLD),
                   safe_text("la $f$ fija de cada unidad; no se entrena", size=19, color=INK)),
            VGroup(safe_text("pesos", size=21, color=BLUE, weight=BOLD),
                   safe_text("matrices $W^{(l)}$ y sesgos: se entrenan", size=19, color=INK)),
        )
        for d in defs:
            d.arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        defs.arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([4.6, -0.15, 0])
        self.play(LaggedStart(*[FadeIn(d, shift=LEFT * 0.1) for d in defs], lag_ratio=0.25))
