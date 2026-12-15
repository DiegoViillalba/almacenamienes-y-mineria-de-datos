"""Acto 6 · Del perceptrón al margen máximo (pérdida bisagra y SVM).

Primero la pérdida del perceptrón y su subgradiente (la regla de actualización
que ya vimos moviendo la recta, ahora como descenso); después la pregunta de la
clase de referencia: cuando los datos son separables, ¿cuál de las muchas
soluciones preferir? Margen, problema de optimización, margen blando y SGD.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.data import TWO, X_BOX, Y_BOX, line_through
from sections.data_extra import (HINGE_P, M_OLS, SOFT_HARD, SOFT_PTS, SOFT_WIDE, SVM_B, SVM_MARGIN,
                                 SVM_SV, SVM_W, WPLANE, WP_ACTIVE, WP_W, XT3, XT4, Z_OLS)
from sections.part_logmath import fit_right, mini_axes, plot
from sections.plane import Plane, clip_poly, legend
from sections.theme import (BG, BLUE, GREEN, GRID, INK, MUTED, ORANGE, PINK, PURPLE, RED, TEAL, YELLOW,
                            card, marker, pill, safe_text, table, tex)


def clear_spot(center, avoid, radius: float = 0.6, n: int = 24):
    """Punto a ``radius`` de ``center`` que queda más lejos de los marcadores de ``avoid``."""
    best = None
    for k in range(n):
        a = 2 * np.pi * k / n
        p = np.asarray(center) + radius * np.array([np.cos(a), np.sin(a), 0.0])
        d = min(np.linalg.norm(p - q) for q in avoid)
        if best is None or d > best[0]:
            best = (d, p)
    return best[1]


class MarginSection:
    def margin(self) -> None:
        self.perceptron_loss()
        self.subgradient()
        self.max_margin()
        self.margin_problem()
        self.soft_margin()
        self.svm_sgd()

    # ------------------------------------------------------------------
    def perceptron_loss(self) -> None:
        self.beat("81")
        self.start("Perceptrón y SVM", "El perceptrón: la bisagra", RED)
        ax, deco = mini_axes((-3.55, -0.45, 0), 5.3, 3.5, (-3, 3), (0, 3.2), xticks=(-3, -2, -1, 1, 2, 3),
                             yticks=(0, 1, 2, 3), xlabel=r"$m = y\,\mathbf{w}^\top\mathbf{x}$", ylabel="pérdida")
        curve = plot(ax, lambda m: max(0.0, -m), (-3, 3), RED, 5.5)
        bad = safe_text("mal clasificado", size=19, color=RED).move_to(ax.c2p(-1.9, 0.5))
        good = safe_text("bien clasificado", size=19, color=GREEN).next_to(ax.c2p(1.7, 0), UP, buff=0.35)
        self.play(Create(ax), FadeIn(deco))
        self.play(Create(curve), FadeIn(bad), FadeIn(good))
        eq = VGroup(
            tex(r"\ell(\mathbf{w},\mathbf{x}_i,y_i) = \max\big(0,\,-y_i\,\mathbf{w}^\top\mathbf{x}_i\big)", size=32,
                color=RED),
            tex(r"\hat L(\mathbf{w}) = \frac{1}{n}\sum_{i=1}^{n}\max\big(0,\,-y_i\,\mathbf{w}^\top\mathbf{x}_i\big)",
                size=30, color=PURPLE),
            safe_text("Tampoco hay fórmula cerrada: vamos directo al descenso", size=21, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.5, 1.45, 0])
        fit_right(eq, 0.6, 6.95)
        self.play(Write(eq[0]))
        self.play(Write(eq[1]), FadeIn(eq[2]))
        self.beat("82")
        dots = VGroup(*[Dot(ax.c2p(m, l), radius=0.08, color=YELLOW) for m, l in zip(M_OLS, HINGE_P)])
        rows = [["$x_i$", r"$m_i$", r"$\max(0, -m_i)$"]]
        cols = []
        for h, m, l in zip(range(1, 7), M_OLS, HINGE_P):
            rows.append([f"{h}", f"{m:+.1f}", f"{l:.1f}"])
            cols.append([INK, RED if m < 0 else GREEN, RED if l > 0 else MUTED])
        rows.append(["promedio", "", f"{HINGE_P.mean():.3f}"])
        cols.append([YELLOW, INK, YELLOW])
        tbl = table(rows, col_widths=[1.5, 1.4, 2.4], size=18, row_h=0.36, colors=cols)
        tbl.move_to([3.5, -1.5, 0])
        fit_right(tbl, 0.9, 6.9)
        self.play(FadeIn(dots))
        self.play(FadeIn(tbl[0]), FadeIn(tbl[-1]))
        self.play(LaggedStart(*[FadeIn(r) for r in tbl[1:-1]], lag_ratio=0.1), run_time=1.5)
        cap = safe_text("Los seis estudiantes con $z = -1.4 + 0.4\\,x$", size=17, color=MUTED).next_to(
            ax, DOWN, buff=0.6)
        self.play(FadeIn(cap))

    def subgradient(self) -> None:
        self.beat("83")
        self.start("Perceptrón y SVM", "Subgradiente y actualización", RED)
        ax, deco = mini_axes((-3.6, 0.15, 0), 5.0, 3.0, (-3, 3), (0, 3.2), xticks=(-2, 2),
                             yticks=(0, 1, 2, 3), xlabel=r"$m$", ylabel="pérdida")
        curve = plot(ax, lambda m: max(0.0, -m), (-3, 3), RED, 5.5)
        self.play(Create(ax), FadeIn(deco), Create(curve))
        # Rectas de apoyo que pasan por (0, 0): pendientes entre −1 y 0
        fam = VGroup(*[Line(ax.c2p(-1.4, -s * 1.4), ax.c2p(1.4, s * 1.4), color=YELLOW, stroke_width=2.2,
                            stroke_opacity=0.6) for s in (-1.0, -0.75, -0.5, -0.25, 0.0)])
        k = Dot(ax.c2p(0, 0), radius=0.09, color=YELLOW)
        txt = VGroup(
            safe_text("Esta pérdida no es derivable en $m = 0$:", size=21),
            tex(r"g \text{ es subgradiente de } f \text{ en } x \iff f(z) \ge f(x) + g^\top(z - x)\ \ \forall z",
                size=25, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([3.5, 1.6, 0])
        fit_right(txt, 0.4, 6.95)
        self.play(FadeIn(txt[0]))
        self.play(Write(txt[1]), LaggedStart(*[Create(f) for f in fam], lag_ratio=0.15), GrowFromCenter(k))
        lab = safe_text("en el pico caben muchas rectas de apoyo", size=17, color=YELLOW).next_to(ax, DOWN, buff=0.5)
        self.play(FadeIn(lab))
        self.beat("84")
        d = VGroup(
            tex(r"\frac{d}{da}\max(0, a) = \mathbb{I}[a > 0]", size=28, color=MUTED),
            tex(r"\nabla\ell(\mathbf{w},\mathbf{x}_i,y_i) = -\,\mathbb{I}\big[y_i\mathbf{w}^\top\mathbf{x}_i < 0\big]\,y_i\mathbf{x}_i",
                size=30, color=RED),
            tex(r"\mathbf{w} \leftarrow \mathbf{w} + \eta\,\mathbb{I}\big[y_i\mathbf{w}^\top\mathbf{x}_i < 0\big]\,y_i\mathbf{x}_i",
                size=30, color=YELLOW),
            safe_text("Si acierta: no hace nada.  Si falla: $\\mathbf{w} \\leftarrow \\mathbf{w} + \\eta\\,y_i\\mathbf{x}_i$",
                      size=21, color=GREEN, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([3.5, 0.55, 0])
        fit_right(d, 0.4, 6.95)
        self.play(FadeOut(txt), FadeOut(fam), FadeOut(k), FadeOut(lab))
        self.play(LaggedStart(*[Write(x) for x in d[:3]], lag_ratio=0.5), run_time=3.0)
        self.play(FadeIn(d[3]))
        self.beat("85")
        eta = 0.2
        s3 = tex(rf"x=3\text{{ h}},\ y=+1:\ \ z = {Z_OLS[2]:+.1f}\ \to\ {Z_OLS[2]:.1f} + {eta}\cdot 10"
                 rf" = {Z_OLS[2] + eta * (XT3 @ XT3):+.1f}", size=26, color=ORANGE)
        s4 = tex(rf"x=4\text{{ h}},\ y=-1:\ \ z = {Z_OLS[3]:+.1f}\ \to\ {Z_OLS[3]:.1f} - {eta}\cdot 17"
                 rf" = {Z_OLS[3] - eta * (XT4 @ XT4):+.1f}", size=26, color=BLUE)
        raw = tex(r"\text{la respuesta pasa de } \mathbf{w}^\top\tilde{\mathbf{x}}_i \text{ a } \mathbf{w}^\top\tilde{\mathbf{x}}_i + \eta\,y_i\lVert\tilde{\mathbf{x}}_i\rVert^2",
                  size=26, color=PURPLE)
        out = VGroup(raw, s3, s4).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        out.scale_to_fit_width(min(out.width, 12.0)).move_to([0, -2.6, 0])
        self.play(FadeIn(raw))
        self.play(Write(s3))
        self.play(Write(s4))

    # ------------------------------------------------------------------
    def max_margin(self) -> None:
        self.beat("86")
        self.start("Máquinas de vectores de soporte", "Muchas soluciones, ¿cuál?", PINK)
        plane = Plane(X_BOX, Y_BOX, height=4.2, center=(-3.4, -0.45, 0))
        dots = plane.dots(TWO)
        leg = legend().next_to(plane.axes, UP, buff=0.1).align_to(plane.axes, RIGHT)
        self.play(FadeIn(plane), FadeIn(leg), FadeIn(dots))
        others = VGroup(*[plane.boundary(line_through(a)[1], *line_through(a)[0], color=MUTED, width=3, dashed=True)
                          for a in (20, 45, 72)])
        self.play(LaggedStart(*[Create(o) for o in others], lag_ratio=0.3))
        t = VGroup(
            safe_text("Perceptrón: sin criterio especial;", size=21, color=MUTED),
            safe_text("la solución depende del inicio", size=21, color=MUTED),
            safe_text("SVM: maximizar el margen,", size=22, color=PINK, weight=BOLD),
            safe_text("la distancia entre el hiperplano", size=22, color=PINK, weight=BOLD),
            safe_text("y el ejemplo más cercano", size=22, color=PINK, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([3.5, 1.2, 0])
        t[2].shift(DOWN * 0.2), t[3].shift(DOWN * 0.2), t[4].shift(DOWN * 0.2)
        fit_right(t, 0.6, 6.9)
        self.play(FadeIn(t[:2]))
        w, b = SVM_W, SVM_B
        line = plane.boundary(b, *w, color=YELLOW)
        up = plane.boundary(b - 1, *w, color=PINK, width=3, dashed=True)
        dn = plane.boundary(b + 1, *w, color=PINK, width=3, dashed=True)
        rings = VGroup(*[Circle(radius=0.24, color=PINK, stroke_width=4).move_to(dots[i]) for i in SVM_SV])
        self.play(FadeOut(others), Create(line))
        self.play(Create(up), Create(dn), Create(rings), FadeIn(t[2:]))
        # Flecha del margen: del hiperplano a un vector de soporte de la clase +1
        i0 = [i for i in SVM_SV if TWO[i][2] > 0][0]
        x0 = TWO[i0][:2]
        foot = plane.foot(b, *w, *x0)
        m_arrow = DoubleArrow(plane.p(*foot), plane.p(*x0), buff=0, color=PINK, stroke_width=3.5,
                              max_tip_length_to_length_ratio=0.2)
        mid = (plane.p(*foot) + plane.p(*x0)) / 2
        spot = clear_spot(mid, [d.get_center() for d in dots], radius=0.8)
        m_lab = safe_text("margen", size=20, color=PINK, weight=BOLD).move_to(spot).set_stroke(BG, 6, background=True)
        sv = safe_text("círculos rosa: vectores de soporte", size=18, color=PINK).next_to(plane.axes, DOWN, buff=0.4)
        self.play(GrowFromCenter(m_arrow), FadeIn(m_lab), FadeIn(sv))
        self.beat("87")
        d = VGroup(
            tex(r"\text{distancia de } \mathbf{x}_0 \text{ al hiperplano: }\ \frac{|\mathbf{w}^\top\mathbf{x}_0 + b|}{\lVert\mathbf{w}\rVert}",
                size=26, color=INK),
            tex(r"\text{escala: } y_i(\mathbf{w}^\top\mathbf{x}_i + b) = 1 \text{ en los vectores de soporte}", size=23, color=PURPLE),
            tex(r"\qquad\quad y_i(\mathbf{w}^\top\mathbf{x}_i + b) \ge 1 \text{ en todos los demás}", size=23, color=PURPLE),
            tex(rf"\Longrightarrow\ \text{{margen}} = \frac{{1}}{{\lVert\mathbf{{w}}\rVert}} = {SVM_MARGIN:.2f}", size=34, color=PINK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.26).move_to([3.5, -0.2, 0])
        fit_right(d, 0.5, 6.95)
        self.play(FadeOut(t))
        self.play(LaggedStart(*[Write(x) for x in d], lag_ratio=0.5), run_time=4.0)

    def margin_problem(self) -> None:
        self.beat("88")
        self.start("Máquinas de vectores de soporte", "Un problema convexo", PINK)
        eq = tex(r"\min_{\mathbf{w}}\ \tfrac12\lVert\mathbf{w}\rVert^2 \qquad \text{s.t.}\qquad y_i\,\mathbf{w}^\top\mathbf{x}_i \ge 1\quad \forall i",
                 size=34, color=PINK, max_width=9.5).move_to([0.5, 2.05, 0])
        self.play(Write(eq))
        # Plano de los pesos (ventana pequeña alrededor del óptimo)
        lo, hi = -0.3, 1.5
        S = 3.3
        axw = Axes(x_range=[lo, hi, 1], y_range=[lo, hi, 1], x_length=S, y_length=S, tips=False,
                   axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}).move_to([-3.4, -0.7, 0])
        labw = VGroup(tex(r"w^{(1)}", size=22, color=MUTED).next_to(axw.x_axis, RIGHT, buff=0.08),
                      tex(r"w^{(2)}", size=22, color=MUTED).next_to(axw.y_axis, UP, buff=0.08))
        titw = safe_text("plano de los pesos", size=18, color=MUTED).next_to(axw, UP, buff=0.3)
        win = [(lo, lo), (hi, lo), (hi, hi), (lo, hi)]
        poly = win
        for (x, y), c in WPLANE:
            poly = clip_poly(poly, -1.0, c * x, c * y)
        feas = Polygon(*[axw.c2p(*q) for q in poly], stroke_width=0, fill_color=GREEN, fill_opacity=0.3)
        self.play(Create(axw), FadeIn(labw), FadeIn(titw))
        lines = VGroup()
        for (x, y), c in WPLANE:
            a, b2 = c * x, c * y                      # c·x·w = 1: recta en el plano de pesos
            pts = []
            for t in np.linspace(lo, hi, 400):
                u, v = (t, (1 - a * t) / b2) if abs(b2) > 1e-9 else (1 / a, t)
                if lo <= u <= hi and lo <= v <= hi:
                    pts.append(axw.c2p(u, v))
            lines.add(VMobject(stroke_color=ORANGE if c > 0 else BLUE, stroke_width=3).set_points_as_corners(pts))
        self.play(LaggedStart(*[Create(l) for l in lines], lag_ratio=0.2))
        self.play(FadeIn(feas))
        unit = axw.c2p(1, 0)[0] - axw.c2p(0, 0)[0]
        cir = VGroup(*[Circle(radius=r * unit, color=PINK, stroke_width=3).move_to(axw.c2p(0, 0))
                       for r in (0.25, 0.42, float(np.linalg.norm(WP_W)))])
        star = Star(n=5, outer_radius=0.12, color=YELLOW, fill_opacity=1).move_to(axw.c2p(*WP_W))
        self.play(LaggedStart(*[Create(c) for c in cir], lag_ratio=0.5), run_time=2.0)
        self.play(GrowFromCenter(star))
        cap = safe_text("el círculo que apenas toca la región factible", size=17, color=PINK).next_to(axw, DOWN, buff=0.3)
        self.play(FadeIn(cap))
        # Plano de los datos
        pl = Plane((-3, 3), (-3, 3), height=3.3, center=(3.6, -0.7, 0), tick_step=None)
        pts = VGroup(*[pl.dot(x, y, c) for (x, y), c in WPLANE])
        self.beat("89")
        hp = pl.boundary(0, *WP_W, color=YELLOW)
        up = pl.boundary(-1, *WP_W, color=PINK, width=3, dashed=True)
        dn = pl.boundary(1, *WP_W, color=PINK, width=3, dashed=True)
        ring = VGroup(*[Circle(radius=0.22, color=PINK, stroke_width=4).move_to(pts[i]) for i in WP_ACTIVE])
        titx = safe_text("plano de los datos", size=18, color=MUTED).next_to(pl, UP, buff=0.3)
        self.play(FadeIn(pl), FadeIn(pts), FadeIn(titx))
        self.play(Create(hp), Create(up), Create(dn), Create(ring))
        res = tex(rf"\mathbf{{w}}^\star = ({WP_W[0]:.1f},\ {WP_W[1]:.1f}),\qquad \tfrac{{1}}{{\lVert\mathbf{{w}}^\star\rVert}} = {1 / np.linalg.norm(WP_W):.2f}",
                  size=26, color=YELLOW, max_width=6.5).next_to(pl, DOWN, buff=0.25)
        conv = safe_text("Cuadrático + restricciones lineales: convexo", size=18, color=GREEN,
                         max_width=6.0, weight=BOLD).next_to(res, DOWN, buff=0.1)
        self.play(FadeIn(res), FadeIn(conv))

    # ------------------------------------------------------------------
    def soft_margin(self) -> None:
        self.beat("90")
        self.start("Máquinas de vectores de soporte", "Margen blando", PINK)
        plane = Plane((-4.5, 4.5), (-2.6, 3.0), height=3.9, center=(-3.35, -0.55, 0), tick_step=None)
        dots = plane.dots(SOFT_PTS)
        self.play(FadeIn(plane), FadeIn(dots))
        t = VGroup(
            safe_text("¿Datos no separables? Aun siendo separables,", size=21),
            safe_text("a veces conviene un margen mayor con", size=21),
            safe_text("algunas restricciones violadas", size=21),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([3.5, 1.9, 0])
        fit_right(t, 0.5, 6.95)
        self.play(FadeIn(t))
        wh, bh, vh, _ = SOFT_HARD
        ww, bw_, vw, _ = SOFT_WIDE
        cur = VGroup(plane.boundary(bh, *wh, color=YELLOW), plane.boundary(bh - 1, *wh, color=PINK, width=3, dashed=True),
                     plane.boundary(bh + 1, *wh, color=PINK, width=3, dashed=True))
        lab = VGroup(
            safe_text("$\\lambda = 0.01$ (casi margen duro)", size=22, color=YELLOW, weight=BOLD),
            safe_text(f"ancho del margen $2/\\lVert\\mathbf{{w}}\\rVert =$ {2 / np.linalg.norm(wh):.2f}", size=21, color=PINK),
            safe_text(f"violan el margen: {len(vh)}", size=21, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([3.5, 0.55, 0])
        fit_right(lab, 0.5, 6.95)
        self.play(Create(cur[0]), Create(cur[1]), Create(cur[2]), FadeIn(lab))
        self.beat("91")
        new = VGroup(plane.boundary(bw_, *ww, color=YELLOW), plane.boundary(bw_ - 1, *ww, color=PINK, width=3, dashed=True),
                     plane.boundary(bw_ + 1, *ww, color=PINK, width=3, dashed=True))
        lab2 = VGroup(
            safe_text("$\\lambda = 4$ (margen ancho)", size=22, color=YELLOW, weight=BOLD),
            safe_text(f"ancho del margen $2/\\lVert\\mathbf{{w}}\\rVert =$ {2 / np.linalg.norm(ww):.2f}", size=21, color=PINK),
            safe_text(f"violan el margen: {len(vw)}  (ninguno mal clasificado)", size=21, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to(lab)
        fit_right(lab2, 0.5, 6.95)
        lab2.align_to(lab, UP)
        ring = VGroup(*[Circle(radius=0.24, color=RED, stroke_width=4).move_to(dots[i]) for i in vw])
        self.play(Transform(cur, new), Transform(lab, lab2), run_time=1.8)
        self.play(Create(ring))
        form = VGroup(
            tex(r"\min_{\mathbf{w}}\ \frac{\lambda}{2}\lVert\mathbf{w}\rVert^2 \ +\ \sum_{i=1}^{n}\max\big[0,\ 1 - y_i\mathbf{w}^\top\mathbf{x}_i\big]",
                size=28, color=PURPLE),
            safe_text("1.er término: maximizar el margen (regularización)", size=17, color=MUTED),
            safe_text("2.º término: minimizar la pérdida de clasificación", size=17, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([3.5, -1.85, 0])
        fit_right(form, 0.5, 6.95)
        self.play(Write(form[0]), FadeIn(form[1]), FadeIn(form[2]))
        self.beat("92")
        self.play(FadeOut(lab), FadeOut(t), FadeOut(form[1]), FadeOut(form[2]), form[0].animate.move_to([3.6, 2.0, 0]))
        ax, deco = mini_axes((3.6, -0.55, 0), 5.0, 3.0, (-1.5, 3), (0, 2.6), xticks=(-1, 1, 2), yticks=(0, 1, 2),
                             xlabel=r"$y\,\mathbf{w}^\top\mathbf{x}$", ylabel="bisagra")
        hs = plot(ax, lambda m: max(0.0, 1 - m), (-1.5, 3), RED, 5)
        hp = DashedVMobject(plot(ax, lambda m: max(0.0, -m), (-1.5, 3), MUTED, 3.5), num_dashes=30)
        p01 = VGroup(Dot(ax.c2p(0, 1), radius=0.07, color=YELLOW), tex(r"(0,\,1)", size=20, color=YELLOW).next_to(ax.c2p(0, 1), UR, buff=0.05),
                     Dot(ax.c2p(1, 0), radius=0.07, color=YELLOW), tex(r"(1,\,0)", size=20, color=YELLOW).next_to(ax.c2p(1, 0), UR, buff=0.05))
        self.play(Create(ax), FadeIn(deco))
        self.play(Create(hs), Create(hp), FadeIn(p01))
        rec = safe_text("recuerda la bisagra del perceptrón, desplazada hasta 1", size=19, color=MUTED
                        ).next_to(ax, DOWN, buff=0.55)
        fit_right(rec, 0.5, 6.95)
        self.play(FadeIn(rec))

    def svm_sgd(self) -> None:
        self.beat("93")
        self.start("Máquinas de vectores de soporte", "SGD para la SVM", PINK)
        lam_n, eta = 0.1, 0.5
        top = VGroup(
            tex(r"\ell(\mathbf{w},\mathbf{x}_i,y_i) = \frac{\lambda}{2n}\lVert\mathbf{w}\rVert^2 + \max\big[0,\ 1 - y_i\mathbf{w}^\top\mathbf{x}_i\big]",
                size=30, color=PURPLE, max_width=9.8),
            tex(r"\nabla\ell(\mathbf{w},\mathbf{x}_i,y_i) = \frac{\lambda}{n}\mathbf{w} - \mathbb{I}\big[y_i\mathbf{w}^\top\mathbf{x}_i < 1\big]\,y_i\mathbf{x}_i",
                size=30, color=RED, max_width=9.8),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([-0.5, 1.5, 0])
        self.play(Write(top[0]))
        self.play(Write(top[1]))
        w = np.array([1.0, 1.0])
        # Caso A: cumple el margen
        xa, ya = np.array([2.0, 1.0]), 1
        ma = ya * (w @ xa)
        wa = w - eta * lam_n * w
        # Caso B: viola el margen
        xb, yb = np.array([1.0, 2.0]), -1
        mb = yb * (w @ xb)
        wb = w + eta * (yb * xb - lam_n * w)
        ca = card(6.2, 2.5, GREEN).move_to([-3.4, -1.05, 0])
        cb = card(6.2, 2.5, RED).move_to([3.4, -1.05, 0])
        ta = VGroup(
            tex(r"y_i\mathbf{w}^\top\mathbf{x}_i \ge 1:\ \ \mathbf{w} \leftarrow \mathbf{w} - \eta\tfrac{\lambda}{n}\mathbf{w}", size=26, color=GREEN,
                max_width=5.8),
            tex(rf"\mathbf{{w}}=(1,1),\ \mathbf{{x}}_i=(2,1),\ y_i=+1:\ \ m = {ma:g} \ge 1", size=23, color=MUTED, max_width=5.8),
            tex(rf"\Rightarrow\ \mathbf{{w}} = {1 - eta * lam_n:.2f}\,(1,1) = ({wa[0]:.2f},\ {wa[1]:.2f})", size=26, color=GREEN,
                max_width=5.8),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to(ca)
        tb = VGroup(
            tex(r"y_i\mathbf{w}^\top\mathbf{x}_i < 1:\ \ \mathbf{w} \leftarrow \mathbf{w} + \eta\big(y_i\mathbf{x}_i - \tfrac{\lambda}{n}\mathbf{w}\big)",
                size=26, color=RED, max_width=5.8),
            tex(rf"\mathbf{{x}}_i=(1,2),\ y_i=-1:\ \ m = {mb:g} < 1", size=23, color=MUTED, max_width=5.8),
            tex(rf"\Rightarrow\ \mathbf{{w}} = ({wb[0]:.2f},\ {wb[1]:.2f})", size=26, color=RED, max_width=5.8),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to(cb)
        eta_n = safe_text(f"$\\eta =$ {eta:g},   $\\lambda/n =$ {lam_n:g}", size=20, color=MUTED).move_to([0, -3.2, 0])
        self.play(FadeIn(ca), FadeIn(ta[0]))
        self.play(FadeIn(ta[1]), Write(ta[2]))
        self.play(FadeIn(cb), FadeIn(tb[0]))
        self.play(FadeIn(tb[1]), Write(tb[2]))
        src = safe_text("Pegasos: Shalev-Shwartz et al., Mathematical Programming, 2011", size=16, color=MUTED
                        ).next_to(eta_n, UP, buff=0.1)
        self.play(FadeIn(eta_n), FadeIn(src))
