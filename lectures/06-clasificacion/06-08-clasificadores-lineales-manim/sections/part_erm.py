"""Acto 2 · El marco general: aprender es minimizar una pérdida empírica.

Sigue el hilo de la clase de referencia (lec03): entrenar y predecir, vecino más
cercano contra clasificador lineal, pérdida esperada, pérdida empírica y por qué
la pérdida 0–1 no se optimiza directamente (pérdidas sustitutas). Los números
son los seis estudiantes con la recta de mínimos cuadrados.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.data import HX, HYPM, SEP_CENTER, TWO, X_BOX, Y_BOX
from sections.data_extra import (BB, BW, BX, LOSS01, LOSS_SQ, PRED_OLS, RISK01, RISK_SQ, Z_OLS,
                                 loss_hinge, loss_logistic, loss_square)
from sections.plane import Plane, legend
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PINK, PURPLE, RED, TEAL,
                            YELLOW, card, marker, safe_text, table, tex)


def flow_box(label: str, color: str, width: float = 2.5, height: float = 0.8) -> VGroup:
    box = RoundedRectangle(corner_radius=0.16, width=width, height=height, stroke_color=color,
                           stroke_width=2.2, fill_color=color, fill_opacity=0.14)
    text = safe_text(label, size=21, color=INK, weight=BOLD, max_width=width - 0.3).move_to(box)
    return VGroup(box, text)


def flow_arrow(a: VGroup, b: VGroup, color: str = MUTED) -> Arrow:
    return Arrow(a.get_right(), b.get_left(), buff=0.1, color=color, stroke_width=4,
                 max_tip_length_to_length_ratio=0.25)


class ERMSection:
    def erm(self) -> None:
        self.framework()
        self.nn_vs_linear()
        self.expected_loss()
        self.empirical_loss()
        self.bias_and_01()

    # ------------------------------------------------------------------
    def framework(self) -> None:
        self.beat("14")
        self.start("Marco general", "Aprender es ajustar con datos", BLUE)
        # Fila de entrenamiento
        data = flow_box("datos etiquetados", BLUE, 2.9, 1.0)
        train = flow_box("entrenamiento", PURPLE)
        model = flow_box("modelo aprendido", GREEN, 2.8)
        row1 = VGroup(data, train, model).arrange(RIGHT, buff=1.0).move_to([0.9, 1.15, 0])
        a1, a2 = flow_arrow(data, train), flow_arrow(train, model)
        lab1 = safe_text("Entrenamiento", size=24, color=MUTED, weight=BOLD).move_to(
            [-5.75, 1.15, 0])
        # Iconos de datos: círculos azules y cuadrados naranjas
        icons = VGroup(*[marker(-1, r=0.09).move_to(data.get_center() + [dx, dy, 0] + DOWN * 0.22)
                         for dx, dy in [(-0.9, 0.08), (-0.55, -0.12), (-0.25, 0.1)]],
                       *[marker(1, r=0.09).move_to(data.get_center() + [dx, dy, 0] + DOWN * 0.22)
                         for dx, dy in [(0.25, -0.08), (0.6, 0.12), (0.9, -0.1)]])
        data[1].shift(UP * 0.17)   # el rótulo sube para dejar sitio a los iconos
        # Fila de prueba
        new = flow_box("muestra nueva", ORANGE, 2.9, 1.0)
        infer = flow_box("inferencia", PURPLE)
        pred = flow_box("predicción", GREEN, 2.8)
        row2 = VGroup(new, infer, pred).arrange(RIGHT, buff=1.0).move_to([0.9, -1.45, 0])
        b1, b2 = flow_arrow(new, infer), flow_arrow(infer, pred)
        lab2 = safe_text("Predicción", size=24, color=MUTED, weight=BOLD).move_to([-5.75, -1.45, 0])
        feed = Arrow(model.get_bottom(), infer.get_top(), buff=0.1, color=GREEN, stroke_width=4,
                     max_tip_length_to_length_ratio=0.2)
        self.play(FadeIn(lab1), FadeIn(data), FadeIn(icons))
        self.play(GrowArrow(a1), FadeIn(train), GrowArrow(a2), FadeIn(model))
        self.play(FadeIn(lab2), FadeIn(new), GrowArrow(b1), FadeIn(infer), Create(feed),
                  GrowArrow(b2), FadeIn(pred))

        # Dos maneras de aprender: memorizar o ajustar parámetros
        nn1 = safe_text("Vecino más cercano: memoriza todos los datos y etiquetas", size=21,
                        color=ORANGE, weight=BOLD).next_to(row1, UP, buff=0.3).shift(RIGHT * 1.2)
        nn2 = safe_text("predice la etiqueta del ejemplo de entrenamiento más parecido", size=21,
                        color=ORANGE, weight=BOLD).next_to(row2, DOWN, buff=0.32)
        self.play(FadeIn(nn1), FadeIn(nn2))
        self.beat("15")
        lin1 = safe_text(r"Modelo paramétrico: estima $\mathbf{w}$ en $f_{\mathbf{w}}(\mathbf{x})$", size=21,
                         color=GREEN, weight=BOLD).move_to(nn1)
        lin2 = safe_text(r"evalúa $f_{\mathbf{w}}$: calcula $\mathbf{w}^\top\mathbf{x}$ y decide por su signo",
                         size=21, color=GREEN, weight=BOLD).move_to(nn2)
        self.play(Transform(nn1, lin1), Transform(nn2, lin2))

    # ------------------------------------------------------------------
    def nn_vs_linear(self) -> None:
        self.beat("16")
        self.start("Dos clasificadores", "Vecino más cercano vs. lineal", ORANGE)
        plane = Plane(X_BOX, Y_BOX, height=4.4, center=(-3.4, -0.55, 0))
        dots = plane.dots(TWO)
        leg = legend().next_to(plane.axes, UP, buff=0.1).align_to(plane.axes, RIGHT)
        test = (5.1, 4.0)
        star = marker(None, r=0.14).move_to(plane.p(*test))
        d = [np.hypot(x - test[0], y - test[1]) for x, y, _ in TWO]
        near = int(np.argmin(d))
        link = DashedLine(plane.p(*test), plane.p(*TWO[near][:2]), color=YELLOW, stroke_width=3,
                          dash_length=0.1)
        self.play(FadeIn(plane), FadeIn(leg), FadeIn(dots))
        self.play(GrowFromCenter(star))
        self.play(Create(link), Flash(dots[near], color=YELLOW, flash_radius=0.35))
        formula = tex(r"f(\mathbf{x}) = \text{etiqueta del ejemplo más cercano a } \mathbf{x}",
                      size=28, color=ORANGE, max_width=7.0).move_to([3.5, 1.9, 0])
        nn = VGroup(*[safe_text(t, size=22, color=c) for t, c in [
            ("+  Fácil de implementar; sin entrenamiento", GREEN),
            ("+  Frontera no necesariamente lineal", GREEN),
            ("+  Sirve para cualquier número de clases", GREEN),
            ("−  Necesita una buena función de distancia", RED),
            ("−  Lento al predecir: recorre todos los datos", RED)]]
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([3.5, -0.4, 0])
        nn.align_to(formula, LEFT)
        self.play(Write(formula))
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in nn], lag_ratio=0.2))

        self.beat("17")
        from sections.data_extra import SVM_B, SVM_W
        line = plane.boundary(SVM_B, *SVM_W, color=YELLOW)
        regions = plane.half_planes(SVM_B, *SVM_W)
        formula2 = tex(r"f(\mathbf{x}) = \mathrm{sgn}\big(\mathbf{w}^\top\mathbf{x} + b\big)",
                       size=34, color=PURPLE).move_to(formula).align_to(formula, LEFT)
        lin = VGroup(*[safe_text(t, size=22, color=c) for t, c in [
            ("+  Representación paramétrica pequeña: $\\mathbf{w}$ y $b$", GREEN),
            ("+  Muy rápido al predecir: un producto punto", GREEN),
            ("+  Natural para dos clases", GREEN),
            ("?  ¿Cómo entrenar la función lineal?", YELLOW),
            ("?  ¿Y si los datos no son separables?", YELLOW)]]
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to(nn).align_to(formula2, LEFT)
        self.play(FadeOut(link), FadeOut(nn), Transform(formula, formula2), FadeIn(regions),
                  Create(line))
        self.bring_to_front(dots, star)
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in lin], lag_ratio=0.2))

    # ------------------------------------------------------------------
    def expected_loss(self) -> None:
        self.beat("18")
        self.start("Pérdida empírica", "¿Qué significa predecir bien?", BLUE)
        pts = VGroup(
            safe_text(r"Dados: datos $\{(\mathbf{x}_i, y_i)\}_{i=1}^{n}$, i.i.d. de una distribución $D$",
                      size=26),
            safe_text(r"Buscamos: un predictor $f \in \mathcal{H}$", size=26),
            safe_text(r"Meta: predecir bien datos nuevos, también i.i.d. de $D$", size=26),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.34).move_to([-0.6, 1.35, 0])
        pts.align_to([-6.2, 0, 0], LEFT)
        notes = VGroup(
            safe_text("clase de hipótesis", size=20, color=PURPLE, weight=BOLD),
            safe_text("¿qué funciones?", size=20, color=MUTED),
        ).arrange(RIGHT, buff=0.25)
        self.play(FadeIn(pts[0]))
        self.play(FadeIn(pts[1]))
        notes.next_to(pts[1], RIGHT, buff=0.5)
        self.play(FadeIn(notes))
        self.play(FadeIn(pts[2]))
        self.beat("19")
        measure = safe_text("¿qué medida de desempeño?", size=22, color=RED, weight=BOLD).next_to(
            pts[2], DOWN, buff=0.45).align_to(pts[2], LEFT)
        risk = tex(r"L(f) = \mathbb{E}_{(\mathbf{x}, y)\sim D}\big[\ell(f, \mathbf{x}, y)\big]",
                   size=40, color=RED).next_to(measure, DOWN, buff=0.3)
        risk.align_to(pts[2], LEFT).shift(RIGHT * 0.6)
        self.play(FadeIn(measure))
        self.play(Write(risk))
        ex = VGroup(
            tex(r"\text{pérdida }0\text{–}1:\quad \ell = \mathbb{I}[f(\mathbf{x}) \neq y],"
                r"\quad L(f) = \Pr[f(\mathbf{x}) \neq y]", size=30, color=PURPLE),
            tex(r"\text{pérdida }\ell_2:\quad \ell = \big(f(\mathbf{x}) - y\big)^2,"
                r"\quad L(f) = \mathbb{E}\big[(f(\mathbf{x}) - y)^2\big]", size=30, color=BLUE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.28).next_to(risk, DOWN, buff=0.4)
        ex.align_to(pts[2], LEFT)
        self.play(LaggedStart(*[FadeIn(e, shift=UP * 0.1) for e in ex], lag_ratio=0.35))
        cant = safe_text("No se puede optimizar directamente: no conocemos $D$", size=24, color=YELLOW,
                         weight=BOLD).next_to(ex, DOWN, buff=0.35).align_to(pts[2], LEFT)
        self.play(FadeIn(cant))

    # ------------------------------------------------------------------
    def empirical_loss(self) -> None:
        self.beat("20")
        self.start("Pérdida empírica", "Promediar sobre los datos", BLUE)
        emp = tex(r"\hat L(f) = \frac{1}{n}\sum_{i=1}^{n} \ell(f, \mathbf{x}_i, y_i)", size=42,
                  color=RED).move_to([-3.4, 1.55, 0])
        under = safe_text("pérdida empírica", size=21, color=MUTED).next_to(emp, DOWN, buff=0.15)
        goal = safe_text(r"Entrenar: hallar $f \in \mathcal{H}$ que minimice $\hat L$", size=24,
                         color=YELLOW, weight=BOLD).next_to(under, DOWN, buff=0.4)
        self.play(Write(emp), FadeIn(under))
        self.play(FadeIn(goal))
        rec = VGroup(
            safe_text("Aprendizaje supervisado, en tres pasos", size=22, color=MUTED, weight=BOLD),
            safe_text("1 · Reunir datos y etiquetas", size=24),
            safe_text("2 · Elegir la clase de hipótesis y la pérdida", size=24),
            safe_text("3 · Entrenar: minimizar la pérdida empírica", size=24),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.24).move_to([-3.4, -1.6, 0])
        rec.align_to(emp, LEFT)
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rec], lag_ratio=0.3))

        self.beat("21")
        rows = [["horas $x_i$", "$y_i$", r"$z_i = -1.4 + 0.4\,x_i$", r"$\ell_{0\text{-}1}$", r"$(z_i - y_i)^2$"]]
        colors = []
        for h, y, z, l01, lsq in zip(HX, HYPM, Z_OLS, LOSS01, LOSS_SQ):
            rows.append([f"{h:g}", f"{y:+.0f}", f"{z:+.1f}", f"{l01:.0f}", f"{lsq:.2f}"])
            colors.append([INK, ORANGE if y > 0 else BLUE, PURPLE, RED if l01 else GREEN, RED])
        rows.append(["promedio", "", "", f"{RISK01:.2f}  (2 de 6)", f"{RISK_SQ:.2f}"])
        colors.append([YELLOW, INK, INK, RED, RED])
        tbl = table(rows, col_widths=[1.3, 0.8, 2.2, 1.6, 1.4], size=17, row_h=0.42, colors=colors)
        tbl.move_to([3.4, 0.1, 0])
        self.play(FadeOut(emp), FadeOut(under), FadeOut(goal), FadeOut(rec))
        self.play(FadeIn(tbl[0]), FadeIn(tbl[-1]))
        self.play(LaggedStart(*[FadeIn(r) for r in tbl[1:-1]], lag_ratio=0.12), run_time=2.0)
        note = VGroup(
            tex(r"\hat L_{0\text{-}1}(f) = \tfrac{1}{6}\sum_i \mathbb{I}[\,\mathrm{sgn}(z_i)\neq y_i\,] = \tfrac{2}{6}",
                size=28, color=RED),
            tex(r"\hat L_{2}(f) = \tfrac{1}{6}\sum_i (z_i - y_i)^2 = \tfrac{3.2}{6} \approx 0.53",
                size=28, color=BLUE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([-3.6, -0.3, 0])
        if note.width > 5.9:
            note.scale_to_fit_width(5.9)
        note.align_to([-6.4, 0, 0], LEFT)
        who = safe_text("Misma recta, dos formas de medirla", size=21, max_width=5.6, color=YELLOW,
                        weight=BOLD).next_to(note, UP, buff=0.5).align_to(note, LEFT)
        self.play(FadeIn(who), Write(note[0]))
        self.play(Write(note[1]))
        self.erm_table = VGroup(tbl)

    # ------------------------------------------------------------------
    def bias_and_01(self) -> None:
        self.beat("22")
        self.start("Clasificador lineal", "Sesgo absorbido y pérdida 0–1", PURPLE)
        # Izquierda: truco del sesgo con números
        lines = VGroup(
            tex(r"f_{\mathbf{w}}(\mathbf{x}) = \mathrm{sgn}\big(\mathbf{w}^\top\mathbf{x} + b\big)",
                size=34),
            tex(r"\tilde{\mathbf{w}} = [\mathbf{w};\, b], \qquad \tilde{\mathbf{x}} = [\mathbf{x};\, 1]",
                size=32, color=PURPLE),
            tex(r"\mathbf{w}^\top\mathbf{x} + b = \tilde{\mathbf{w}}^\top\tilde{\mathbf{x}}", size=34,
                color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([-3.5, 1.45, 0])
        w, x = BW, BX
        num = tex(rf"\tilde{{\mathbf{{w}}}} = ({w[0]:g},\,{w[1]:g},\,{BB:g}),\quad "
                  rf"\tilde{{\mathbf{{x}}}} = ({x[0]:g},\,{x[1]:g},\,1)", size=28, color=MUTED
                  ).next_to(lines, DOWN, buff=0.4).align_to(lines, LEFT)
        val = tex(rf"\tilde{{\mathbf{{w}}}}^\top\tilde{{\mathbf{{x}}}} = {w[0]*x[0]:g} - {abs(w[1]*x[1]):g} - 3 = "
                  rf"{w @ x + BB:g}", size=30, color=GREEN).next_to(num, DOWN, buff=0.25).align_to(
            lines, LEFT)
        self.play(Write(lines[0]))
        self.play(Write(lines[1]))
        self.play(Write(lines[2]))
        self.play(FadeIn(num), Write(val))
        # Derecha: pérdida 0–1 contra el margen
        ax = Axes(x_range=[-3, 3.2, 1], y_range=[0, 3.2, 1], x_length=5.3, y_length=3.0,
                  tips=False, axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([3.7, -0.35, 0])
        xl = tex(r"m = y\,\mathbf{w}^\top\mathbf{x}", size=26, color=MUTED).next_to(ax.x_axis, DOWN,
                                                                                   buff=0.15)
        yl = safe_text("pérdida", size=18, color=MUTED).next_to(ax.y_axis, UP, buff=0.08)
        marks = VGroup(*[safe_text(f"{v}", size=14, color=MUTED).next_to(ax.c2p(v, 0), DOWN, buff=0.07)
                         for v in (-2, 0, 2)])
        self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(marks))
        left = Line(ax.c2p(-3, 1), ax.c2p(0, 1), color=RED, stroke_width=5)
        right = Line(ax.c2p(0, 0), ax.c2p(3.2, 0), color=RED, stroke_width=5)
        jump = DashedLine(ax.c2p(0, 0), ax.c2p(0, 1), color=RED, stroke_width=2.5, dash_length=0.08)
        step = safe_text(r"$\mathbb{I}[m < 0]$", size=24, color=RED,
                         weight=BOLD).move_to(ax.c2p(-1.7, 0.5))
        self.play(Create(left), Create(right), Create(jump), FadeIn(step))
        self.beat("23")
        why = VGroup(
            safe_text("Pendiente 0 casi siempre: el gradiente no informa", size=21, color=YELLOW,
                      weight=BOLD),
            safe_text("Minimizar errores es NP-duro en general", size=21, color=YELLOW,
                      weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).next_to(val, DOWN, buff=0.45).align_to(lines, LEFT)
        why.scale_to_fit_width(5.5)
        self.play(FadeIn(why[0]))
        self.play(FadeIn(why[1]))
        sub = VGroup()
        t = np.linspace(-3, 3.2, 80)
        for f, col, name in [(loss_square, TEAL, "cuadrática"), (loss_logistic, GREEN, "logística"),
                             (loss_hinge, PINK, "bisagra")]:
            ys = f(t)
            keep = ys <= 3.15
            sub.add(VMobject(stroke_color=col, stroke_width=3.5, stroke_opacity=0.9).set_points_smoothly(
                [ax.c2p(a, b) for a, b in zip(t[keep], ys[keep])]))
        tag = safe_text("pérdidas sustitutas (surrogate): una por una", size=20, color=MUTED).next_to(
            ax, DOWN, buff=0.55)
        self.play(LaggedStart(*[Create(s) for s in sub], lag_ratio=0.3), FadeIn(tag))
