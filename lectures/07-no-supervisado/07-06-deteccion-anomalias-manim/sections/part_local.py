"""Acto 4 · Anomalías locales (distancia a vecinos y LOF) e Isolation Forest.

Siete puntos en una recta: grupo denso {0, 0.2, 0.4}, grupo disperso {5, 7, 9}
y p = 1.4. La distancia al 2.º vecino es global; LOF compara densidades;
Isolation Forest mide cuántos cortes al azar hacen falta para aislar.
"""
from __future__ import annotations

from manim import *

from sections.data import (C256, C7, IF_DEPTH, IF_SCORE, K, KDIST, LINE, LOF, LRD, P_IDX,
                           TREE_CUTS_02, TREE_CUTS_9)
from sections.plot import NORMAL, QUERY, number_line, pt
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PINK, RED, TEAL, YELLOW,
                            safe_text, tex)

LINE_Y = 1.2
TAB_Y = -1.3
COLW = 1.38
LABW = 3.2


def _fmt(v: float) -> str:
    return f"{v:g}" if abs(v - round(v, 1)) < 1e-9 else f"{v:.2f}"


class LocalSection:
    def local(self) -> None:
        self.line_setup()
        self.knn_dist()
        self.local_idea()
        self.reach()
        self.lrd()
        self.lof()
        self.iforest_one()
        self.iforest_deep()
        self.iforest_score()

    # ------------------------------------------------------------- tabla
    def _cell(self, txt: str, col: int, row: int, color=INK, bold=False, size=21):
        x0 = -(LABW + COLW * 7) / 2
        x = x0 + LABW / 2 if col < 0 else x0 + LABW + COLW * (col + 0.5)
        m = safe_text(txt, size=size, color=color, weight=BOLD if bold else "NORMAL",
                      max_width=(LABW if col < 0 else COLW) - 0.12)
        return m.move_to([x, TAB_Y - 0.5 * row, 0])

    def _row(self, label: str, values, row: int, color=INK, highlight=None):
        g = VGroup(self._cell(label, -1, row, MUTED, size=19))
        for j, v in enumerate(values):
            c = highlight.get(j, color) if highlight else color
            g.add(self._cell(v, j, row, c, bold=bool(highlight and j in highlight)))
        return g

    # ------------------------------------------------------------------
    def line_setup(self) -> None:
        self.beat("26")
        head = self.start("Paso 5 · anomalías locales", "Dos grupos y un punto en medio", ORANGE)
        nl = number_line(-0.5, 9.5, length=12.2, center=(0, LINE_Y, 0),
                         ticks=list(range(0, 10)))
        dots = VGroup(*[pt(QUERY if i == P_IDX else NORMAL, 0.1).move_to(nl.ax.n2p(x))
                        for i, x in enumerate(LINE)])
        plab = safe_text("$p$ = 1.4", size=20, color=INK, weight=BOLD).next_to(dots[P_IDX], UP,
                                                                              buff=0.2)
        self.play(FadeIn(nl))
        self.play(LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.12), FadeIn(plab))
        b1 = Brace(VGroup(dots[0], dots[2]), UP, buff=0.12, color=BLUE)
        b2 = Brace(VGroup(dots[4], dots[6]), UP, buff=0.12, color=BLUE)
        t1 = safe_text("denso: cada 0.2", size=18, color=BLUE).next_to(b1, UP, buff=0.08)
        t2 = safe_text("disperso: cada 2", size=18, color=BLUE).next_to(b2, UP, buff=0.08)
        self.play(GrowFromCenter(b1), GrowFromCenter(b2), FadeIn(t1), FadeIn(t2))
        q = safe_text("¿Cuál es el punto más raro?", size=28, color=YELLOW, weight=BOLD
                      ).move_to([0, -0.2, 0])
        self.play(FadeIn(q))
        self.l_head, self.l_nl, self.l_dots, self.l_plab = head, nl, dots, plab
        self.l_braces = VGroup(b1, b2, t1, t2)
        self.l_mid = q

    def knn_dist(self) -> None:
        self.beat("27")
        nl, dots = self.l_nl, self.l_dots
        self.l_head = self.swap_heading(self.l_head, "Distancia a los vecinos",
                                        "Lejos de todos, raro", ORANGE)
        y = LINE_Y + 0.55
        segs = VGroup()
        for i, j, col in [(P_IDX, 1, ORANGE), (6, 4, RED)]:
            a, b = nl.ax.n2p(LINE[i]), nl.ax.n2p(LINE[j])
            seg = Line(a + UP * 0.55, b + UP * 0.55, color=col, stroke_width=5)
            lab = safe_text(_fmt(KDIST[i]), size=19, color=col, weight=BOLD
                            ).next_to(seg, UP, buff=0.06)
            segs.add(VGroup(seg, lab))
        formula = safe_text(f"Puntuación: distancia al $k$-ésimo vecino ($k$ = {K})", size=24,
                            color=ORANGE).move_to([0, -0.05, 0])
        self.play(FadeOut(self.l_mid), FadeOut(self.l_braces), FadeOut(self.l_plab), FadeIn(formula))
        self.play(LaggedStart(*[Create(s) for s in segs], lag_ratio=0.4))
        r0 = self._row("$x$", [_fmt(v) for v in LINE], 0, INK)
        hl = {6: RED, 4: RED, 5: RED, P_IDX: ORANGE}
        r1 = self._row("dist. al 2.º vecino", [_fmt(v) for v in KDIST], 1, INK, hl)
        rule = Line([-(LABW + 7 * COLW) / 2, TAB_Y - 0.28, 0], [(LABW + 7 * COLW) / 2, TAB_Y - 0.28, 0],
                    color=GRID, stroke_width=2)
        self.play(FadeIn(r0), Create(rule))
        self.play(FadeIn(r1))
        msg = safe_text("Ranking: 9, 5, 7 y después $p$. Escala global: el grupo disperso parece raro",
                        size=20, color=RED).move_to([0, -2.6, 0])
        self.play(FadeIn(msg))
        self.l_tab = VGroup(r0, rule, r1)
        self.l_mid = VGroup(formula, segs, msg)

    def local_idea(self) -> None:
        self.beat("28")
        nl, dots = self.l_nl, self.l_dots
        self.l_head = self.swap_heading(self.l_head, "La idea local",
                                        "Raro para su zona", ORANGE)
        self.play(FadeOut(self.l_mid))
        d1 = Brace(VGroup(dots[2], dots[P_IDX]), UP, buff=0.12, color=ORANGE)
        t1 = safe_text("1.0", size=19, color=ORANGE, weight=BOLD).next_to(d1, UP, buff=0.06)
        d0 = Brace(VGroup(dots[0], dots[1]), UP, buff=0.12, color=BLUE)
        t0 = safe_text("0.2", size=19, color=BLUE, weight=BOLD).next_to(d0, UP, buff=0.06)
        self.play(GrowFromCenter(d1), FadeIn(t1))
        self.play(GrowFromCenter(d0), FadeIn(t0))
        msg = VGroup(
            safe_text("En el vecindario de $p$ los puntos están a 0.2; $p$ está a 1.0", size=23),
            safe_text("Comparar la densidad de cada punto con la de sus vecinos", size=23,
                      color=ORANGE, weight=BOLD),
        ).arrange(DOWN, buff=0.14).move_to([0, -0.15, 0])
        self.play(FadeIn(msg))
        self.l_mid = VGroup(d1, t1, d0, t0, msg)

    def reach(self) -> None:
        self.beat("29")
        self.l_head = self.swap_heading(self.l_head, "LOF · paso 1",
                                        "Distancia de alcanzabilidad", ORANGE)
        self.play(FadeOut(self.l_mid))
        f = VGroup(
            tex(r"\operatorname{reach}_k(p,o) = \max\{\,k\text{-dist}(o),\; d(p,o)\,\}", size=32),
            tex(r"\operatorname{reach}(p, 0.4) = \max\{0.4,\ 1.0\} = 1.0 \qquad"
                r"\operatorname{reach}(p, 0.2) = \max\{0.2,\ 1.2\} = 1.2", size=28, color=ORANGE),
        ).arrange(DOWN, buff=0.16).move_to([0, -0.2, 0])
        self.play(Write(f[0]))
        self.play(Write(f[1]))
        self.l_mid = f

    def lrd(self) -> None:
        self.beat("30")
        self.l_head = self.swap_heading(self.l_head, "LOF · paso 2",
                                        "Densidad local de alcanzabilidad", ORANGE)
        f = VGroup(
            tex(r"\operatorname{lrd}(p) = \Big(\tfrac1k\sum_{o\in N_k(p)}\operatorname{reach}_k(p,o)"
                r"\Big)^{-1} = \frac{1}{(1.0+1.2)/2} = 0.909", size=27),
            tex(r"\operatorname{lrd}(0) = \frac{1}{(0.2 + 0.4)/2} = 3.33", size=23, color=MUTED),
        ).arrange(DOWN, buff=0.08).move_to([0, -0.3, 0])
        self.play(FadeOut(self.l_mid))
        self.play(Write(f[0]))
        self.play(FadeIn(f[1]))
        r2 = self._row("lrd", [f"{v:.2f}" for v in LRD], 2, TEAL, {P_IDX: ORANGE})
        self.play(FadeIn(r2))
        self.l_tab.add(r2)
        self.l_mid = f

    def lof(self) -> None:
        self.beat("31")
        self.l_head = self.swap_heading(self.l_head, "LOF · paso 3",
                                        "Factor de anomalía local", ORANGE)
        f = VGroup(
            tex(r"\operatorname{LOF}(p) = \frac{\tfrac1k\sum_{o\in N_k(p)}\operatorname{lrd}(o)}"
                r"{\operatorname{lrd}(p)} = \frac{(3.33 + 2.50)/2}{0.909} = 3.21", size=30),
        ).move_to([0, -0.25, 0])
        self.play(FadeOut(self.l_mid))
        self.play(Write(f))
        hl = {P_IDX: RED}
        r3 = self._row("LOF", [f"{v:.2f}" for v in LOF], 3, INK, hl)
        self.play(FadeIn(r3))
        red = pt("a", 0.12).move_to(self.l_dots[P_IDX])
        self.play(Transform(self.l_dots[P_IDX], red))
        msg = safe_text("LOF ≈ 1: tan denso como sus vecinos (normal).  $p$: 3.21, el más anómalo",
                        size=20, color=YELLOW).move_to([0, -3.3, 0])
        self.play(FadeIn(msg))
        self.l_tab.add(r3)
        self.l_mid = VGroup(f, msg)

    # ------------------------------------------------------- Isolation Forest
    def _cut(self, x: float) -> VMobject:
        a = self.l_nl.ax.n2p(x)
        return DashedLine(a + DOWN * 0.45, a + UP * 0.75, color=PINK, stroke_width=4,
                          dash_length=0.08)

    def _region(self, lo: float, hi: float) -> Rectangle:
        a, b = self.l_nl.ax.n2p(lo), self.l_nl.ax.n2p(hi)
        return Rectangle(width=max(b[0] - a[0], 0.02), height=0.7, stroke_width=0,
                         fill_color=PINK, fill_opacity=0.18).move_to((a + b) / 2)

    def iforest_one(self) -> None:
        self.beat("32")
        self.l_head = self.swap_heading(self.l_head, "Paso 6 · Isolation Forest",
                                        "Pocas y diferentes: fáciles de aislar", PINK)
        self.play(FadeOut(self.l_mid), FadeOut(self.l_tab))
        reg = self._region(0, 9)
        txt = VGroup(
            safe_text("Corte uniforme entre el mínimo y el máximo", size=23),
            safe_text("Para aislar 9 al primer corte, debe caer entre 7 y 9", size=23,
                      color=MUTED),
            tex(r"P = \frac{9-7}{9-0} = \frac{2}{9} \approx 0.22", size=34, color=PINK),
        ).arrange(DOWN, buff=0.16).move_to([0, -0.3, 0])
        self.play(FadeIn(reg), FadeIn(txt[0]))
        c = self._cut(TREE_CUTS_9[0])
        self.play(Create(c))
        alone = self._region(TREE_CUTS_9[0], 9)
        h9 = safe_text("$h$(9) = 1", size=22, color=PINK, weight=BOLD).next_to(
            self.l_dots[6], UP, buff=0.6)
        self.play(Transform(reg, alone), FadeIn(h9))
        self.play(FadeIn(txt[1:]))
        self.l_mid = VGroup(reg, c, h9, txt)

    def iforest_deep(self) -> None:
        self.beat("33")
        self.l_head = self.swap_heading(self.l_head, "Isolation Forest",
                                        "Lo denso cuesta más cortes", PINK)
        self.play(FadeOut(self.l_mid))
        reg = self._region(0, 9)
        self.play(FadeIn(reg))
        bounds = [0.0, 9.0]
        cuts = VGroup()
        counter = safe_text("$h$(0.2) = 0", size=26, color=PINK, weight=BOLD).move_to([0, 0.05, 0])
        self.play(FadeIn(counter))
        for k, x in enumerate(TREE_CUTS_02, start=1):
            c = self._cut(x)
            cuts.add(c)
            if x > 0.2:
                bounds[1] = x
            else:
                bounds[0] = x
            new = self._region(*bounds)
            nc = safe_text(f"$h$(0.2) = {k}", size=26, color=PINK, weight=BOLD).move_to(counter)
            self.play(Create(c), run_time=0.5)
            self.play(Transform(reg, new), Transform(counter, nc), run_time=0.7)
        txt = VGroup(
            safe_text("Un árbol: 9 quedó solo con 1 corte; 0.2, con 4", size=23),
            safe_text("Muchos árboles al azar → profundidad promedio $\\mathbb{E}[h]$", size=23,
                      color=MUTED),
        ).arrange(DOWN, buff=0.14).move_to([0, -1.2, 0])
        self.play(FadeIn(txt))
        self.l_mid = VGroup(reg, cuts, counter, txt)

    def iforest_score(self) -> None:
        self.beat("34")
        self.l_head = self.swap_heading(self.l_head, "Isolation Forest",
                                        "De la profundidad a una puntuación", PINK)
        self.play(FadeOut(self.l_mid))
        f = VGroup(
            tex(r"s(\mathbf{x}) = 2^{-\mathbb{E}[h(\mathbf{x})]/c(n)}", size=36, color=PINK),
            tex(rf"c(n) = 2H(n-1) - \frac{{2(n-1)}}{{n}},\quad c(7) = {C7:.2f},\quad c(256) = {C256:.2f}",
                size=24, color=MUTED),
        ).arrange(DOWN, buff=0.1).move_to([0, -0.2, 0])
        self.play(Write(f[0]))
        self.play(FadeIn(f[1]))
        r0 = self._row("$x$", [_fmt(v) for v in LINE], 0, INK)
        rule = Line([-(LABW + 7 * COLW) / 2, TAB_Y - 0.28, 0], [(LABW + 7 * COLW) / 2, TAB_Y - 0.28, 0],
                    color=GRID, stroke_width=2)
        r1 = self._row("$\\mathbb{E}[h]$ (20 000 árboles)", [f"{v:.2f}" for v in IF_DEPTH], 1, INK,
                       {6: PINK})
        r2 = self._row("puntuación $s$", [f"{v:.2f}" for v in IF_SCORE], 2, INK, {6: RED})
        self.play(FadeIn(r0), Create(rule))
        self.play(FadeIn(r1))
        self.play(FadeIn(r2))
        msg = VGroup(
            safe_text("$s$ ≈ 1: anómalo;  $s$ < 0.5: normal. Marca el 9; $p$ (0.51) se parece al grupo disperso",
                      size=19, color=YELLOW),
            safe_text("Global como los vecinos · sin distancias · cortes paralelos a los ejes · costo lineal en $n$",
                      size=19, color=MUTED),
        ).arrange(DOWN, buff=0.1).move_to([0, -3.1, 0])
        self.play(FadeIn(msg))
