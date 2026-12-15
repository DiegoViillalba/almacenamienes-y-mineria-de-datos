"""Acto 1 · Portada, objetivos, qué es una anomalía y por qué es difícil detectarla.

Incorpora la motivación de las diapositivas de A. Ng (motores de avión, modelar
p(x) y comparar con ε, aplicaciones, anomalías contra aprendizaje supervisado).
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.plot import ANOM, NORMAL, OK, QUERY, Chart, pt
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, RED,
                            TEAL, YELLOW, card, pill, safe_text, table, tex)

TITLE = "Detección de anomalías"
QUESTION = "¿Raro respecto a qué?"
OBJECTIVES = [
    ("Modelar", "lo normal con una densidad $p(\\mathbf{x})$ y marcar $p(\\mathbf{x}) < \\varepsilon$"),
    ("Explicar", "por qué Mahalanobis necesita una covarianza robusta"),
    ("Distinguir", "anomalías globales y locales con LOF e Isolation Forest"),
    ("Evaluar", "un detector con pocas etiquetas: precisión, exhaustividad y F1"),
    ("Aplicar", "residuos y ventanas para vigilar una serie de tiempo"),
]


def _cloud(n=46, seed=3, center=(0, 0), sx=0.55, sy=0.42, rho=0.0):
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n, 2))
    x = center[0] + sx * u[:, 0]
    y = center[1] + sy * (rho * u[:, 0] + np.sqrt(1 - rho ** 2) * u[:, 1])
    return np.c_[x, y]


class IntroSection:
    # --------------------------------------------------------------- portada
    def cover(self) -> None:
        self.clear()
        L = -6.25
        logo = self.logo_lockup(width=3.3).move_to([L + 1.65, 3.05, 0])
        rule = Line([L, 2.45, 0], [L + 1.1, 2.45, 0], color=RED, stroke_width=5)
        eyebrow = safe_text("APRENDIZAJE NO SUPERVISADO", size=22, color=TEAL, weight=BOLD)
        title = safe_text(TITLE, size=50, weight=BOLD)
        topic = VGroup(safe_text(QUESTION, size=36, weight=BOLD, color=RED),
                       safe_text("Densidad, Mahalanobis, LOF, Isolation Forest", size=24,
                                 color=MUTED),
                       safe_text("y series de tiempo", size=24, color=MUTED)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        block = VGroup(eyebrow, title, topic).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        block.move_to([0, 0.05, 0]).align_to(Line([L, 0, 0], [L, 1, 0]), LEFT)
        author = VGroup(
            safe_text("Almacenes y Minería de Datos", size=24, color=INK, weight=BOLD),
            safe_text("Diego Villalba  ·  Facultad de Ciencias  ·  UNAM", size=20, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        author.align_to(block, LEFT).to_edge(DOWN, buff=0.55)
        cover = Group(rule, block, author, logo, self._cover_art())
        self.play(FadeIn(cover, shift=UP * 0.16), run_time=0.8)

    def _cover_art(self) -> VGroup:
        c = np.array([4.5, -0.1])
        pts = _cloud(60, seed=5, center=c, sx=0.75, sy=0.75, rho=0.85)
        art = VGroup(*[pt(NORMAL, 0.08).move_to([x, y, 0]) for x, y in pts])
        S = np.array([[0.75 ** 2, 0.85 * 0.75 ** 2], [0.85 * 0.75 ** 2, 0.75 ** 2]])
        Lc = np.linalg.cholesky(S)
        for r, op in [(1, 0.9), (2, 0.6), (3, 0.35)]:
            t = np.linspace(0, 2 * np.pi, 100)
            q = c[:, None] + r * Lc @ np.vstack([np.cos(t), np.sin(t)])
            art.add(VMobject().set_points_as_corners([[x, y, 0] for x, y in q.T])
                    .set_stroke(PURPLE, 3, opacity=op))
        art.add(pt(ANOM, 0.15).move_to([c[0] + 0.9, c[1] - 0.95, 0]))
        art.add(Circle(radius=0.32, color=RED, stroke_width=3).move_to(
            [c[0] + 0.9, c[1] - 0.95, 0]))
        return art

    def objectives(self) -> None:
        self.clear()
        if self.branding is None:
            self.add_branding()
        head = self.heading("Objetivos", "Al terminar podrás…", TEAL)
        self.play(FadeIn(head), run_time=0.35)
        rows = VGroup()
        for verb, rest in OBJECTIVES:
            line = VGroup(safe_text(verb, size=25, color=TEAL, weight=BOLD),
                          safe_text(rest, size=22, color=INK, max_width=7.2)
                          ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
            bar = Rectangle(width=0.07, height=line.height + 0.08, stroke_width=0,
                            fill_color=TEAL, fill_opacity=1)
            rows.add(VGroup(bar, line).arrange(RIGHT, buff=0.22))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        rows.move_to([-2.4, -0.45, 0]).align_to([-6.2, 0, 0], LEFT)
        qcard = card(4.8, 2.5, RED).move_to([4.0, 0.55, 0])
        qtitle = safe_text("PREGUNTA GUÍA", size=19, color=RED, weight=BOLD)
        qbody = VGroup(*[safe_text(t, size=25, color=INK, weight=BOLD) for t in
                         ["Si nadie etiquetó los datos,", "¿qué significa que un caso", "sea «raro»?"]]
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        qg = VGroup(qtitle, qbody).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        qg.scale_to_fit_width(min(qg.width, 4.2)).move_to(qcard)
        pre = VGroup(safe_text("Necesitas: media, varianza, matrices 2 × 2", size=18, color=MUTED),
                     safe_text("y la idea de distancia y vecinos", size=18, color=MUTED)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.06).next_to(qcard, DOWN, buff=0.3)
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.15) for r in rows], lag_ratio=0.3),
                  run_time=2.2)
        self.play(FadeIn(qcard), FadeIn(qg), FadeIn(pre))

    # ------------------------------------------------------------------ acto
    def intro(self) -> None:
        self.beat("01")
        self.cover()
        self.beat("02")
        self.objectives()
        self.what_is()
        self.engines()
        self.applications()
        self.kinds()
        self.scenarios()
        self.vs_supervised()
        self.why_hard()

    # ------------------------------------------------------------------
    def what_is(self) -> None:
        self.beat("03")
        self.start("Motivación", "¿Qué es una anomalía?", RED)
        pts = _cloud(44, seed=11, center=(-3.4, -0.4), sx=0.9, sy=0.7, rho=0.3)
        dots = VGroup(*[pt(NORMAL, 0.1).move_to([x, y, 0]) for x, y in pts])
        odd = pt(ANOM, 0.15).move_to([-1.0, 1.5, 0])
        self.play(LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.02))
        self.play(GrowFromCenter(odd), Create(Circle(radius=0.34, color=RED,
                                                      stroke_width=3).move_to(odd)))
        defi = VGroup(
            safe_text("Un caso que se aparta tanto del resto", size=27, weight=BOLD),
            safe_text("que parece generado por", size=27, weight=BOLD),
            safe_text("otro mecanismo.", size=27, weight=BOLD, color=RED),
            safe_text("Hawkins (1980)", size=18, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([3.3, 1.2, 0])
        self.play(FadeIn(defi))
        ex = VGroup(*[pill(t, c, size=21, width=5.6) for t, c in [
            ("Un fraude entre miles de compras legítimas", RED),
            ("Una falla incipiente en un sensor", ORANGE),
            ("Un error de captura en una base de datos", PURPLE),
            ("Un intruso en el tráfico de una red", PINK)]]
        ).arrange(DOWN, buff=0.16).next_to(defi, DOWN, buff=0.45).align_to(defi, LEFT)
        self.play(LaggedStart(*[FadeIn(e, shift=UP * 0.1) for e in ex], lag_ratio=0.25))
        note = safe_text("Casi nunca vienen etiquetadas: la tarea suele ser no supervisada",
                         size=20, color=MUTED).move_to([0, -3.15, 0])
        self.play(FadeIn(note))

    def engines(self) -> None:
        self.beat("04")
        self.start("Ejemplo · motores de avión", "Calor y vibración de cada motor", RED)
        ch = Chart((0, 10), (0, 8), width=6.2, height=4.7, center=(-3.0, -0.55, 0),
                   xlabel="$x_1$ = calor generado", ylabel="$x_2$ = vibración")
        pts = _cloud(40, seed=21, center=(4.6, 3.8), sx=1.0, sy=0.9, rho=0.75)
        dots = ch.dots(pts, r=0.09)
        self.play(FadeIn(ch))
        self.play(LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.02))
        txt = VGroup(
            safe_text("Datos: $\\mathbf{x}^{(1)}, \\dots, \\mathbf{x}^{(m)}$", size=26),
            safe_text("motores que salieron bien", size=22, color=MUTED),
            safe_text("Nuevo motor: $\\mathbf{x}_{\\text{prueba}}$", size=26),
            safe_text("¿Se parece a los demás?", size=22, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([3.6, 1.0, 0])
        self.play(FadeIn(txt))
        a = pt(QUERY, 0.14).move_to(ch.p(4.9, 4.1))
        la = safe_text("normal", size=20, color=GREEN, weight=BOLD).move_to(ch.p(1.6, 6.9))
        la = VGroup(la, Line(la.get_bottom() + DOWN * 0.05, a.get_center(), color=GREEN, stroke_width=2, buff=0.15))
        b = pt(QUERY, 0.14).move_to(ch.p(8.4, 1.3))
        lb = safe_text("¿anomalía?", size=20, color=RED, weight=BOLD).next_to(b, UP, buff=0.12)
        self.play(GrowFromCenter(a), FadeIn(la))
        self.play(GrowFromCenter(b), FadeIn(lb))
        self.eng = (ch, dots, txt, a, la, b, lb)

        self.beat("05")
        ch, dots, txt, a, la, b, lb = self.eng
        mu = pts.mean(0)
        S = np.cov(pts.T)
        rings = VGroup(*[ch.ellipse(mu, S, r, TEAL, 3).set_stroke(opacity=o)
                         for r, o in [(1, 0.95), (2, 0.65), (3, 0.4)]])
        self.play(LaggedStart(*[Create(r) for r in rings], lag_ratio=0.3), run_time=1.6)
        hi = safe_text("contornos de $p(\\mathbf{x})$: alta en el centro", size=18, color=TEAL).move_to(ch.p(5.0, 7.7))
        self.play(FadeIn(hi))
        rule = VGroup(
            safe_text("Estimar la densidad $p(\\mathbf{x})$", size=26, weight=BOLD),
            safe_text("con los datos", size=26, weight=BOLD),
            tex(r"p(\mathbf{x}_{\text{prueba}}) < \varepsilon \;\Rightarrow\; \text{anomalía}",
                size=36, color=RED),
            tex(r"p(\mathbf{x}_{\text{prueba}}) \ge \varepsilon \;\Rightarrow\; \text{normal}",
                size=36, color=GREEN),
            safe_text("$\\varepsilon$: umbral pequeño, elegido al validar", size=20, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([3.5, 0.4, 0])
        self.play(FadeOut(txt), FadeIn(rule[:2]))
        self.play(Write(rule[2]), Write(rule[3]))
        self.play(FadeIn(rule[4]))

    def applications(self) -> None:
        self.beat("06")
        self.start("Aplicaciones", "La misma receta en otros dominios", RED)
        items = [
            ("Fraude", RED, ["$\\mathbf{x}^{(i)}$: actividad del usuario $i$",
                             "(compras, horario, montos)", "Modelar $p(\\mathbf{x})$",
                             "Revisar usuarios con $p(\\mathbf{x}) < \\varepsilon$"]),
            ("Manufactura", ORANGE, ["Motores, piezas, lotes", "Medidas del control de calidad",
                                     "Detectar la pieza que", "no se parece a las demás"]),
            ("Centro de datos", PINK, ["$x_1$: memoria usada", "$x_2$: accesos a disco/s",
                                       "$x_3$: carga de CPU", "$x_4$: CPU / tráfico de red"]),
        ]
        cards = VGroup()
        for name, col, lines in items:
            box = card(4.1, 3.9, col)
            ttl = safe_text(name, size=28, color=col, weight=BOLD)
            body = VGroup(*[safe_text(l, size=21, color=INK, max_width=3.7) for l in lines]
                          ).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
            g = VGroup(ttl, body).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            g.move_to(box).align_to(box, UP).shift(DOWN * 0.35)
            cards.add(VGroup(box, g))
        cards.arrange(RIGHT, buff=0.3).move_to([0, -0.35, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in cards], lag_ratio=0.3),
                  run_time=2.0)

    def kinds(self) -> None:
        self.beat("07")
        self.start("Tipos", "Puntual, contextual y colectiva", RED)
        cols = VGroup()
        # puntual
        ch1 = Chart((0, 10), (0, 8), width=3.6, height=2.6)
        pts = _cloud(26, seed=4, center=(4, 3.5), sx=1.0, sy=0.8)
        g1 = VGroup(ch1, ch1.dots(pts, r=0.07), pt(ANOM, 0.12).move_to(ch1.p(8.8, 7.0)))
        # contextual: una temperatura normal en mayo, rara en enero
        ch2 = Chart((0, 24), (0, 10), width=3.6, height=2.6)
        xs = np.linspace(0, 24, 120)
        ys = 5 - 3.2 * np.cos(2 * np.pi * xs / 12)
        g2 = VGroup(ch2, ch2.polyline(xs, ys, BLUE, 3),
                    pt(ANOM, 0.12).move_to(ch2.p(12.6, 7.9)), ch2.hline(7.9, MUTED, 1.5))
        g2.add(pt(NORMAL, 0.09).move_to(ch2.p(6.0, 8.2)))
        # colectiva: un tramo plano en una señal que oscila
        ch3 = Chart((0, 24), (0, 10), width=3.6, height=2.6)
        xs3 = np.linspace(0, 24, 240)
        ys3 = 5 + 2.6 * np.sin(2 * np.pi * xs3 / 3)
        seg = (xs3 > 11) & (xs3 < 16)
        ys3 = np.where(seg, 5.2, ys3)
        g3 = VGroup(ch3, ch3.polyline(xs3[xs3 <= 11], ys3[xs3 <= 11], BLUE, 3),
                    ch3.polyline(xs3[seg], ys3[seg], RED, 5),
                    ch3.polyline(xs3[xs3 >= 16], ys3[xs3 >= 16], BLUE, 3))
        info = [
            (g1, "Puntual", "un caso raro frente al resto"),
            (g2, "Contextual", "raro sólo en su contexto:"),
            (g3, "Colectiva", "cada valor es normal; el tramo no"),
        ]
        extra = {1: "30 °C en mayo es normal; en enero, no"}
        for i, (g, name, d) in enumerate(info):
            parts = [g, safe_text(name, size=27, color=RED, weight=BOLD),
                     safe_text(d, size=19, color=INK, max_width=3.9)]
            if i in extra:
                parts.append(safe_text(extra[i], size=17, color=MUTED, max_width=3.9))
            cols.add(VGroup(*parts).arrange(DOWN, aligned_edge=LEFT, buff=0.16))
        cols.arrange(RIGHT, buff=0.55, aligned_edge=UP).move_to([0, -0.4, 0])
        for c in cols:
            self.play(FadeIn(c, shift=UP * 0.1), run_time=0.8)
        self.kinds_cols = cols

    def scenarios(self) -> None:
        self.beat("08")
        self.start("Escenarios", "¿Qué datos hay para entrenar?", RED)
        rows = [["Escenario", "Datos de entrenamiento", "Enfoque"],
                ["Supervisado", "normales y anómalos etiquetados", "clasificar con clases desbalanceadas"],
                ["Semisupervisado", "sólo casos normales", "aprender lo normal (novedades)"],
                ["No supervisado", "mezclados, sin etiquetas", "suponer pocas y diferentes"]]
        tb = table(rows, col_widths=[3.0, 4.6, 4.9], size=21, row_h=0.78,
                   colors=[[ORANGE, INK, INK], [TEAL, INK, INK], [RED, INK, INK]])
        tb.move_to([0, 0.35, 0])
        self.play(FadeIn(tb[0]), FadeIn(tb[-1]))
        for r in tb[1:-1]:
            self.play(FadeIn(r, shift=RIGHT * 0.1), run_time=0.6)
        note = safe_text("Esta clase se centra en los dos últimos: no hay (casi) etiquetas",
                         size=21, color=MUTED).move_to([0, -2.6, 0])
        self.play(FadeIn(note))

    def vs_supervised(self) -> None:
        self.beat("09")
        self.start("¿Cuándo usar cada uno?", "Anomalías contra clasificación", RED)
        left = [("Muy pocos positivos ($y = 1$): de 0 a 20", INK),
                ("Muchísimos negativos ($y = 0$)", INK),
                ("Muchos «tipos» de anomalía:", INK),
                ("las futuras pueden no parecerse", MUTED),
                ("a ninguna de las vistas", MUTED)]
        right = [("Muchos positivos y negativos", INK),
                 ("Suficientes positivos para saber", INK),
                 ("cómo lucen; los futuros se", MUTED),
                 ("parecerán a los de entrenamiento", MUTED)]
        exl = "Fraude · manufactura · centro de datos"
        exr = "Spam · clima · diagnóstico de cáncer"
        cards = VGroup()
        for title, col, lines, ex in [("Detección de anomalías", RED, left, exl),
                                      ("Aprendizaje supervisado", BLUE, right, exr)]:
            box = card(6.0, 4.6, col)
            t = safe_text(title, size=27, color=col, weight=BOLD)
            body = VGroup(*[safe_text(s, size=21, color=c, max_width=5.5) for s, c in lines]
                          ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            e = safe_text(ex, size=19, color=col, max_width=5.5)
            g = VGroup(t, body, e).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
            g.move_to(box).align_to(box, UP).shift(DOWN * 0.3)
            cards.add(VGroup(box, g))
        cards.arrange(RIGHT, buff=0.4).move_to([0, -0.45, 0])
        self.play(FadeIn(cards[0], shift=RIGHT * 0.1))
        self.play(FadeIn(cards[1], shift=LEFT * 0.1))

    def why_hard(self) -> None:
        self.beat("10")
        self.start("Complejidad", "¿Por qué es una tarea difícil?", RED)
        items = [
            ("Rareza", ["0.1 % de los casos:", "pocas o ninguna etiqueta"], RED),
            ("«Normal» cambia", ["depende del contexto", "y deriva con el tiempo"], TEAL),
            ("Anomalías nuevas", ["el fraude se adapta: lo", "próximo no se parece a lo visto"], ORANGE),
            ("Ruido o anomalía", ["frontera difusa:", "la decide el negocio"], PURPLE),
            ("Muchas dimensiones", ["las distancias se parecen;", "una anomalía se enmascara"], PINK),
            ("Costos y cómputo", ["falsa alarma ≠ omisión;", "vecinos ingenuos: $O(n^2)$"], GREEN),
        ]
        cards = VGroup()
        for t, d, c in items:
            box = card(4.1, 1.95, c)
            g = VGroup(safe_text(t, size=25, color=c, weight=BOLD),
                       *[safe_text(x, size=20, color=INK) for x in d]
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
            g[1:].shift(DOWN * 0.08)
            if g.width > 3.75:
                g.scale_to_fit_width(3.75)
            g.move_to(box)
            cards.add(VGroup(box, g))
        cards.arrange_in_grid(rows=2, cols=3, buff=(0.25, 0.25)).move_to([0, -0.15, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.1) for c in cards], lag_ratio=0.18),
                  run_time=2.4)
        msg = safe_text("No hay una sola definición de «raro»: cada método elige la suya",
                        size=22, color=YELLOW, weight=BOLD).move_to([0, -3.15, 0])
        self.play(FadeIn(msg))
