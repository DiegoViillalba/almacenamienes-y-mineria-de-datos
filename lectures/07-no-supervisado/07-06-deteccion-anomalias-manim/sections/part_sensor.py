"""Acto 2 · El sensor: una lectura que no está fuera de rango.

Univariado (z y Tukey) → gaussiana por variable (modelo de producto de Ng) →
gaussiana multivariada → Mahalanobis con umbral χ² → enmascaramiento →
covarianza robusta (pasos C del MCD).
"""
from __future__ import annotations

from math import pi, sqrt

import numpy as np
from manim import *

from sections.data import (CHI2_975, D_ALL, D_CUT, D_REF, MCD_STEPS, MU_ALL, MU_REF, P_IND_1,
                           P_IND_10, R_ALL, R_REF, S_ALL, S_REF, SD_ALL, SD_REF, SENSOR, SUS,
                           TUKEY_P, TUKEY_T, Z_ALL, maha, p_multi)
from sections.plot import ANOM, NORMAL, QUERY, Chart, pt
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PURPLE, RED, TEAL, YELLOW,
                            card, pill, safe_text, table, tex)

RX = 3.55          # centro de la columna derecha


def sci(v: float, nd: int = 1) -> str:
    e = int(np.floor(np.log10(abs(v))))
    return f"{v / 10 ** e:.{nd}f}" + r"\times 10^{" + str(e) + "}"


class SensorSection:
    def _sensor_chart(self):
        ch = Chart((56, 80), (112, 158), width=6.0, height=4.4, center=(-3.35, -0.45, 0),
                   xlabel="temperatura (°C)", ylabel="presión (kPa)",
                   xticks=[60, 65, 70, 75], yticks=[120, 130, 140, 150])
        kinds = [NORMAL] * 9 + [QUERY]
        dots = ch.dots(SENSOR, kinds, r=0.12)
        tag = safe_text("10", size=18, color=INK, weight=BOLD).next_to(dots[SUS], DR, buff=0.06)
        return ch, dots, tag

    def _right(self, *mobs, y=0.6, buff=0.2):
        g = VGroup(*mobs).arrange(DOWN, aligned_edge=LEFT, buff=buff)
        if g.height > 5.0:
            g.scale_to_fit_height(5.0)
        g.move_to([RX, y, 0])
        if g.get_top()[1] > 2.05:
            g.shift(DOWN * (g.get_top()[1] - 2.05))
        if g.get_bottom()[1] < -3.3:
            g.shift(UP * (-3.3 - g.get_bottom()[1]))
        if g.get_right()[0] > 6.75:
            g.shift(LEFT * (g.get_right()[0] - 6.75))
        return g

    def sensor(self) -> None:
        self.reading()
        self.univariate()
        self.gauss1d()
        self.product_model()
        self.product_fails()
        self.multivariate()
        self.multivariate_fit()
        self.relation()
        self.mahalanobis_all()
        self.masking()
        self.masking_calc()
        self.mcd()

    # ------------------------------------------------------------------
    def reading(self) -> None:
        self.beat("11")
        head = self.start("Ejemplo guiado · sensor", "Una lectura dentro de rango",
                          PURPLE)
        ch, dots, tag = self._sensor_chart()
        self.play(FadeIn(ch))
        self.play(LaggedStart(*[GrowFromCenter(d) for d in dots[:9]], lag_ratio=0.08))
        txt = self._right(
            safe_text("Nueve lecturas de un proceso:", size=24, weight=BOLD),
            safe_text("si sube la temperatura, sube la presión", size=21, color=MUTED),
            safe_text("Esta mañana: 69 °C y 126 kPa", size=24, weight=BOLD),
            safe_text("temperatura: 60 a 76 °C  ✓", size=21, color=GREEN),
            safe_text("presión: 120 a 151 kPa  ✓", size=21, color=GREEN),
        )
        self.play(FadeIn(txt[:2]))
        self.play(GrowFromCenter(dots[SUS]), FadeIn(tag), FadeIn(txt[2]))
        self.play(FadeIn(txt[3:]))
        exp_ = DashedLine(ch.p(69, 126.6), ch.p(69, 136.6), color=TEAL, stroke_width=4)
        lab = safe_text("≈ 137 kPa esperados", size=19, color=TEAL).next_to(exp_.get_end(), LEFT,
                                                                           buff=0.12)
        q = safe_text("¿Es rara? ¿Qué regla la detecta?", size=25, color=YELLOW, weight=BOLD
                      ).next_to(txt, DOWN, buff=0.4).align_to(txt, LEFT)
        self.play(Create(exp_), FadeIn(lab))
        self.play(FadeIn(q))
        self.s_head, self.s_ch, self.s_dots, self.s_tag = head, ch, dots, tag
        self.s_right = VGroup(txt, q, exp_, lab)

    def univariate(self) -> None:
        self.beat("12")
        ch, dots = self.s_ch, self.s_dots
        self.s_head = self.swap_heading(self.s_head, "Paso 1 · una variable a la vez",
                                        "Puntuación z y cercas de Tukey", PURPLE)
        rug = VGroup()
        for i, (t, p) in enumerate(SENSOR):
            col = INK if i == SUS else BLUE
            w = 5 if i == SUS else 3
            rug.add(Line(ch.p(t, 112), ch.p(t, 114.2), color=col, stroke_width=w))
            rug.add(Line(ch.p(56, p), ch.p(57.1, p), color=col, stroke_width=w))
        self.play(FadeOut(self.s_right), Create(rug))
        zt, zp = Z_ALL[SUS]
        txt = self._right(
            tex(r"z = \frac{x - \bar{x}}{s}", size=40),
            tex(rf"z_{{T}} = \frac{{69 - {MU_ALL[0]:.1f}}}{{{SD_ALL[0]:.2f}}} = {zt:.2f}", size=32),
            tex(rf"z_{{P}} = \frac{{126 - {MU_ALL[1]:.0f}}}{{{SD_ALL[1]:.2f}}} = {zp:.2f}", size=32),
            safe_text("Regla: $|z| > 3$  →  atípico", size=22, color=MUTED),
            safe_text(f"Tukey: [{TUKEY_T[0]:.0f}, {TUKEY_T[1]:.0f}] °C y "
                      f"[{TUKEY_P[0]:.1f}, {TUKEY_P[1]:.1f}] kPa", size=20, color=MUTED),
            safe_text("Ninguna regla de una variable la marca", size=23, color=RED, weight=BOLD),
            safe_text("(las lecturas 1 y 9 tienen $|z| \\approx 1.5$)", size=19, color=MUTED),
            y=0.35, buff=0.2)
        for m in txt:
            self.play(FadeIn(m, shift=UP * 0.08), run_time=0.45)
        self.s_right = VGroup(txt, rug)

    def gauss1d(self) -> None:
        self.beat("13")
        ch = self.s_ch
        self.s_head = self.swap_heading(self.s_head, "Paso 2 · densidad",
                                        "Una gaussiana por variable", TEAL)
        self.play(FadeOut(self.s_right))
        ts = np.linspace(56, 80, 120)
        pdf_t = np.exp(-((ts - MU_REF[0]) / SD_REF[0]) ** 2 / 2)
        bell_t = ch.polyline(ts, 112 + 9 * pdf_t, TEAL, 4)
        ps = np.linspace(112, 158, 140)
        pdf_p = np.exp(-((ps - MU_REF[1]) / SD_REF[1]) ** 2 / 2)
        bell_p = VMobject().set_points_as_corners([ch.p(56 + 4.5 * v, p) for p, v in zip(ps, pdf_p)]
                                                  ).set_stroke(TEAL, 4)
        dim = self.s_dots[SUS].copy()
        self.play(self.s_dots[SUS].animate.set_opacity(0.25), FadeOut(self.s_tag))
        txt = self._right(
            safe_text("Entrenamos con las 9 lecturas buenas", size=22, color=MUTED),
            tex(r"p(x;\mu,\sigma^2) = \frac{1}{\sqrt{2\pi}\,\sigma}"
                r"\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)", size=34),
            tex(r"\hat\mu = \frac{1}{m}\sum_{i=1}^{m} x^{(i)}", size=32, color=TEAL),
            tex(r"\hat\sigma^2 = \frac{1}{m-1}\sum_{i=1}^{m}\big(x^{(i)}-\hat\mu\big)^2", size=32,
                color=TEAL),
            safe_text(f"Temperatura: $\\hat\\mu$ = {MU_REF[0]:.0f}, $\\hat\\sigma^2$ = {S_REF[0, 0]:.0f}",
                      size=21),
            safe_text(f"Presión: $\\hat\\mu$ = {MU_REF[1]:.0f}, $\\hat\\sigma^2$ = {S_REF[1, 1]:.0f}",
                      size=21),
            safe_text("(con $1/m$ cambia poco cuando $m$ es grande)", size=18, color=MUTED),
            y=0.4)
        self.play(FadeIn(txt[0]), Write(txt[1]))
        self.play(Create(bell_t), Create(bell_p), FadeIn(txt[2:4]))
        self.play(FadeIn(txt[4:]))
        self.s_bells = VGroup(bell_t, bell_p)
        self.s_right = txt

    def product_model(self) -> None:
        self.beat("14")
        self.s_head = self.swap_heading(self.s_head, "Algoritmo · modelo de producto",
                                        "Multiplicar las densidades", TEAL)
        steps = self._right(
            tex(r"p(\mathbf{x}) = \prod_{j=1}^{n} p\big(x_j;\mu_j,\sigma_j^2\big)", size=38),
            safe_text("1 · Elegir rasgos $x_j$ que delaten anomalías", size=21),
            safe_text("2 · Ajustar $\\mu_j$ y $\\sigma_j^2$ con los datos normales", size=21),
            safe_text("3 · Para un caso nuevo, calcular $p(\\mathbf{x})$", size=21),
            safe_text("4 · Anomalía si $p(\\mathbf{x}) < \\varepsilon$", size=21, color=RED,
                      weight=BOLD),
            safe_text("Supone variables independientes", size=20, color=YELLOW),
            y=0.4, buff=0.26)
        self.play(FadeOut(self.s_right))
        self.play(Write(steps[0]))
        self.play(LaggedStart(*[FadeIn(s, shift=RIGHT * 0.1) for s in steps[1:]], lag_ratio=0.3),
                  run_time=2.0)
        self.s_right = steps

    def product_fails(self) -> None:
        self.beat("15")
        ch, dots = self.s_ch, self.s_dots
        self.s_head = self.swap_heading(self.s_head, "Paso 2 · el modelo de producto",
                                        "Contornos paralelos a los ejes", TEAL)
        Sd = np.diag(SD_REF ** 2)
        rings = VGroup(*[ch.ellipse(MU_REF, Sd, r, TEAL, 3).set_stroke(opacity=o)
                         for r, o in [(1, 0.95), (2, 0.6)]])
        self.play(FadeOut(self.s_right), FadeOut(self.s_bells),
                  dots[SUS].animate.set_opacity(1))
        self.play(LaggedStart(*[Create(r) for r in rings], lag_ratio=0.3))
        ring1 = Circle(radius=0.27, color=ORANGE, stroke_width=4).move_to(dots[0])
        ring10 = Circle(radius=0.27, color=ORANGE, stroke_width=4).move_to(dots[SUS])
        l1 = safe_text("1", size=18, color=ORANGE, weight=BOLD).next_to(ring1, LEFT, buff=0.06)
        l10 = safe_text("10", size=18, color=ORANGE, weight=BOLD).next_to(ring10, DR, buff=0.02)
        txt = self._right(
            tex(rf"p(\mathbf{{x}}^{{(1)}}) = {sci(P_IND_1)}", size=34, color=ORANGE),
            tex(rf"p(\mathbf{{x}}^{{(10)}}) = {sci(P_IND_10)}", size=34, color=ORANGE),
            safe_text("¡La lectura 1 resulta menos probable", size=23, color=RED, weight=BOLD),
            safe_text("que la 10!", size=23, color=RED, weight=BOLD),
            safe_text("Los contornos ignoran la correlación:", size=21, color=MUTED),
            safe_text("la 10 está cerca de cada media por separado", size=21, color=MUTED),
            y=0.6)
        self.play(Create(ring1), Create(ring10), FadeIn(l1), FadeIn(l10))
        self.play(FadeIn(txt[:2]))
        self.play(FadeIn(txt[2:4]))
        self.play(FadeIn(txt[4:]))
        self.s_rings = rings
        self.s_right = VGroup(txt, ring1, ring10, l1, l10)

    def multivariate(self) -> None:
        self.beat("16")
        self.s_head = self.swap_heading(self.s_head, "Paso 3 · gaussiana multivariada",
                                        "Modelar todas las variables a la vez", PURPLE)
        self.play(FadeOut(self.s_right))
        formula = tex(r"p(\mathbf{x};\boldsymbol\mu,\Sigma) = \frac{1}{(2\pi)^{n/2}|\Sigma|^{1/2}}"
                      r"\exp\!\Big(-\tfrac12(\mathbf{x}-\boldsymbol\mu)^{\top}\Sigma^{-1}"
                      r"(\mathbf{x}-\boldsymbol\mu)\Big)", size=30, max_width=6.6)
        formula.move_to([RX, 2.0, 0])
        params = safe_text("Parámetros: $\\boldsymbol\\mu \\in \\mathbb{R}^n$ y $\\Sigma$ ($n \\times n$, covarianza)",
                           size=19, color=MUTED, max_width=6.2).next_to(formula, DOWN, buff=0.22)
        demo = Chart((-3, 3), (-3, 3), width=2.6, height=2.6, center=(2.0, -1.35, 0))
        sigmas = [np.eye(2), np.diag([2.2, 0.5]), np.array([[1, 0.8], [0.8, 1]]),
                  np.array([[1, -0.8], [-0.8, 1]])]
        labels = [r"\Sigma=\begin{pmatrix}1&0\\0&1\end{pmatrix}",
                  r"\Sigma=\begin{pmatrix}2.2&0\\0&0.5\end{pmatrix}",
                  r"\Sigma=\begin{pmatrix}1&0.8\\0.8&1\end{pmatrix}",
                  r"\Sigma=\begin{pmatrix}1&-0.8\\-0.8&1\end{pmatrix}"]
        notes = ["esférica", "escala distinta por eje", "correlación positiva",
                 "correlación negativa"]

        def rings(S):
            return VGroup(*[demo.ellipse((0, 0), S, r, PURPLE, 3).set_stroke(opacity=o)
                            for r, o in [(0.8, 1), (1.6, 0.6)]])

        cur = rings(sigmas[0])
        lab = tex(labels[0], size=28, color=PURPLE).move_to([5.1, -1.0, 0])
        note = safe_text(notes[0], size=20, color=MUTED).next_to(lab, DOWN, buff=0.25)
        self.play(Write(formula), FadeIn(params))
        self.play(FadeIn(demo), Create(cur), FadeIn(lab), FadeIn(note))
        for S, L, n in zip(sigmas[1:], labels[1:], notes[1:]):
            new_lab = tex(L, size=28, color=PURPLE).move_to(lab)
            new_note = safe_text(n, size=20, color=MUTED).next_to(new_lab, DOWN, buff=0.25)
            self.play(Transform(cur, rings(S)), Transform(lab, new_lab),
                      Transform(note, new_note), run_time=1.2)
            self.wait(0.3)
        self.s_right = VGroup(formula, params, demo, cur, lab, note)

    def multivariate_fit(self) -> None:
        self.beat("17")
        ch, dots = self.s_ch, self.s_dots
        self.s_head = self.swap_heading(self.s_head, "Paso 3 · ajuste al sensor",
                                        "Los contornos siguen la nube", PURPLE)
        tilted = VGroup(*[ch.ellipse(MU_REF, S_REF, r, PURPLE, 3).set_stroke(opacity=o)
                          for r, o in [(1, 0.95), (2, 0.6)]])
        self.play(FadeOut(self.s_right))
        self.play(Transform(self.s_rings, tilted), run_time=1.6)
        txt = self._right(
            tex(r"\hat{\boldsymbol\mu} = \frac1m\sum_i \mathbf{x}^{(i)} = (68,\,136)", size=30),
            tex(r"\hat\Sigma = \begin{pmatrix}30 & 59\\ 59 & 117\end{pmatrix}", size=32,
                color=PURPLE),
            tex(rf"p(\mathbf{{x}}^{{(1)}}) = {sci(p_multi(SENSOR[0]))}", size=32, color=BLUE),
            tex(rf"p(\mathbf{{x}}^{{(10)}}) = {sci(p_multi(SENSOR[SUS]))}", size=32, color=RED),
            safe_text("Ahora la 10 es, por mucho, la menos probable", size=22, color=RED,
                      weight=BOLD),
            y=0.55)
        self.play(FadeIn(txt[:2]))
        self.play(FadeIn(txt[2:4]))
        new = pt(ANOM, 0.13).move_to(dots[SUS])
        self.play(Transform(dots[SUS], new), FadeIn(txt[4]))
        self.s_right = txt

    def relation(self) -> None:
        self.beat("18")
        self.start("Comparación", "Producto contra multivariada", PURPLE)
        eq = tex(r"\prod_{j} p(x_j;\mu_j,\sigma_j^2) \;=\; p(\mathbf{x};\boldsymbol\mu,\Sigma)"
                 r"\quad\text{con}\quad \Sigma = \begin{pmatrix}\sigma_1^2 & & \\ & \ddots & \\ & & "
                 r"\sigma_n^2\end{pmatrix}", size=34).move_to([0, 1.55, 0])
        self.play(Write(eq))
        rows = [["", "Producto (independientes)", "Multivariada"],
                ["Correlaciones", "crear rasgos a mano ($x_1 / x_2$)", "las captura sola"],
                ["Costo", "barato; escala a $n$ grande", "invertir $\\Sigma$: $O(n^3)$"],
                ["Datos", "funciona con $m$ pequeño", "requiere $m > n$ ($\\Sigma$ invertible)"]]
        tb = table(rows, col_widths=[2.6, 5.0, 5.0], size=21, row_h=0.72,
                   colors=[[MUTED, TEAL, PURPLE]] * 3).move_to([0, -1.25, 0])
        self.play(FadeIn(tb[0]), FadeIn(tb[-1]))
        for r in tb[1:-1]:
            self.play(FadeIn(r, shift=RIGHT * 0.1), run_time=0.55)

    def mahalanobis_all(self) -> None:
        self.beat("19")
        head = self.start("Paso 4 · sin etiquetas", "¿Y si no sabemos cuáles son buenas?", PURPLE)
        ch, dots, tag = self._sensor_chart()
        self.play(FadeIn(ch), FadeIn(dots), FadeIn(tag))
        ell = ch.ellipse(MU_ALL, S_ALL, D_CUT, PURPLE, 4)
        txt = self._right(
            tex(r"d_M(\mathbf{x})^2 = (\mathbf{x}-\boldsymbol\mu)^{\top}\Sigma^{-1}"
                r"(\mathbf{x}-\boldsymbol\mu)", size=32),
            tex(r"\log p(\mathbf{x}) = c - \tfrac12\, d_M(\mathbf{x})^2", size=32),
            safe_text("$p < \\varepsilon$  ⇔  $d_M$ mayor que un umbral", size=22, color=MUTED),
            tex(rf"d_M^2 \sim \chi^2_2 \;\Rightarrow\; d_M > \sqrt{{{CHI2_975:.2f}}} = {D_CUT:.2f}",
                size=32, color=YELLOW),
            safe_text("(97.5 %, datos aproximadamente normales)", size=18, color=MUTED),
            safe_text(f"Con las 10 lecturas:  $d_M$ = {D_ALL[SUS]:.2f}", size=25, color=PURPLE,
                      weight=BOLD),
            safe_text("apenas por encima del umbral", size=21, color=MUTED),
            y=0.5)
        self.play(Write(txt[0]))
        self.play(FadeIn(txt[1:3]))
        self.play(FadeIn(txt[3:5]), Create(ell))
        self.play(FadeIn(txt[5:]), Indicate(dots[SUS], color=YELLOW))
        self.m_head, self.m_ch, self.m_dots, self.m_ell, self.m_right = head, ch, dots, ell, txt

    def masking(self) -> None:
        self.beat("20")
        ch, dots = self.m_ch, self.m_dots
        self.m_head = self.swap_heading(self.m_head, "Enmascaramiento",
                                        "La anomalía se esconde a sí misma", RED)
        self.play(FadeOut(self.m_right))
        txt = self._right(
            safe_text("La 10 entró en el cálculo de $\\Sigma$:", size=23, weight=BOLD),
            safe_text("ensancha la nube en su dirección", size=22, color=MUTED),
            safe_text(f"Correlación: {R_ALL:.2f} con las 10", size=23, color=PURPLE),
            safe_text(f"Correlación: {R_REF:.3f} sin la 10", size=23, color=GREEN),
            safe_text(f"$d_M$ de la 10:  {D_ALL[SUS]:.2f}  →  {D_REF[SUS]:.2f}", size=27,
                      color=RED, weight=BOLD),
            safe_text("Estimar lo normal sin el sospechoso", size=22, color=YELLOW),
            y=0.6, buff=0.24)
        self.play(FadeIn(txt[:3]))
        clean = ch.ellipse(MU_REF, S_REF, D_CUT, GREEN, 4)
        self.play(dots[SUS].animate.set_opacity(0.35))
        self.play(Transform(self.m_ell, clean), FadeIn(txt[3]), run_time=1.6)
        self.play(dots[SUS].animate.set_opacity(1))
        red = pt(ANOM, 0.13).move_to(dots[SUS])
        self.play(Transform(dots[SUS], red), FadeIn(txt[4]))
        self.play(FadeIn(txt[5]))
        self.m_right = txt

    def masking_calc(self) -> None:
        self.beat("21")
        self.m_head = self.swap_heading(self.m_head, "Cálculo a mano",
                                        "¿De dónde sale 12.17?", RED)
        self.play(FadeOut(self.m_right))
        lines = VGroup(
            tex(r"\boldsymbol\delta = \mathbf{x}^{(10)} - \bar{\mathbf{x}} = (69-68,\;126-136) = (1,\,-10)",
                size=28),
            tex(r"S^{-1} = \frac{1}{30\cdot117-59^2}\begin{pmatrix}117&-59\\-59&30\end{pmatrix}"
                r" = \frac{1}{29}\begin{pmatrix}117&-59\\-59&30\end{pmatrix}", size=28),
            tex(r"d_M^2 = \frac{117(1)^2 \;-\; 2(59)(1)(-10) \;+\; 30(-10)^2}{29}", size=30),
            MathTex(r"= (117 \;+\; ", r"1180", r"\;+\; 3000)\,/\,29 = 148.2", font_size=32, color=INK),
            tex(r"d_M = 12.17 \;\gg\; 2.72", size=36, color=RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.28)
        lines.scale_to_fit_width(min(lines.width, 6.4)).move_to([RX - 0.05, 0.3, 0])
        lines[3][1].set_color(ORANGE)
        for l in lines[:4]:
            self.play(Write(l), run_time=0.9)
        note = safe_text("Término cruzado: la temperatura sube y la presión baja,", size=19,
                         color=ORANGE).next_to(lines, DOWN, buff=0.3).align_to(lines, LEFT)
        note2 = safe_text("justo lo contrario de lo que dice la correlación", size=19,
                          color=ORANGE).next_to(note, DOWN, buff=0.08).align_to(note, LEFT)
        self.play(FadeIn(note), FadeIn(note2))
        self.play(Write(lines[4]))
        self.m_right = VGroup(lines, note, note2)

    def mcd(self) -> None:
        self.beat("22")
        ch, dots = self.m_ch, self.m_dots
        self.m_head = self.swap_heading(self.m_head, "Covarianza robusta",
                                        "Determinante mínimo (MCD)", GREEN)
        self.play(FadeOut(self.m_right), FadeOut(self.m_ell))
        (idx0, mu0, S0, det0), (idx1, mu1, S1, det1) = MCD_STEPS[:2]
        txt = self._right(
            safe_text("Buscar las $h$ lecturas con la nube", size=22, weight=BOLD),
            safe_text("más compacta: menor $|S|$", size=22, weight=BOLD),
            safe_text("Paso C: ajustar → ordenar por $d_M$ →", size=21, color=MUTED),
            safe_text("quedarse con las $h$ más cercanas", size=21, color=MUTED),
            safe_text(f"Inicio, las 10:  $|S|$ = {det0:.0f}", size=22, color=PURPLE),
            safe_text(f"Paso C ($h$ = 8):  $|S|$ = {det1:.1f}", size=22, color=GREEN),
            safe_text(f"$d_M$ de la 10:  {maha(SENSOR[SUS], mu1, S1):.1f}", size=24, color=RED,
                      weight=BOLD),
            safe_text("Como Lloyd en k-medias: cada paso baja $|S|$", size=19, color=MUTED),
            safe_text("scikit-learn: MinCovDet, EllipticEnvelope", size=19, color=MUTED),
            y=0.45, buff=0.17)
        self.play(FadeIn(txt[:4]))
        e0 = ch.ellipse(mu0, S0, D_CUT, PURPLE, 4)
        self.play(Create(e0), FadeIn(txt[4]))
        drop = [i for i in idx0 if i not in idx1]
        crosses = VGroup(*[Cross(dots[i], stroke_color=MUTED, stroke_width=3).scale(1.4)
                           for i in drop])
        self.play(*[dots[i].animate.set_opacity(0.3) for i in drop], Create(crosses))
        e1 = ch.ellipse(mu1, S1, D_CUT, GREEN, 4)
        self.play(Transform(e0, e1), FadeIn(txt[5]), run_time=1.5)
        self.play(FadeIn(txt[6]), dots[SUS].animate.set_opacity(1))
        self.play(FadeIn(txt[7:]))
