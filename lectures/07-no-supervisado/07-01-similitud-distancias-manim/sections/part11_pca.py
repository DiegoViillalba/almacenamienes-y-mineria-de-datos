"""Acto 11 · Análisis de componentes principales (video 3).

Una variable original contra una dirección nueva; la recta que gira y la
varianza de su sombra; máxima varianza = mínimo error (Pitágoras); la
formalización como vector propio; la segunda componente y la rotación que
descorrelaciona; PCA en 3D (plano, giro, aplanar); SVD; cargas de seis
materias; gráfico de sedimentación; la escala; y el límite lineal (el rollo).
"""
from __future__ import annotations

import math

import numpy as np
from manim import *

from sections.data import ROLL_3D, ROLL_COLOR_T
from sections.data_cluster import (ANGLES, BODY, BODY_C, BODY_PC1_RAW, BODY_PC1_Z, GRADES_CUM,
                                   GRADES_L, GRADES_PVE, GRADES_V, PCA2_ANGLE, PCA2_COV, PCA2_L,
                                   PCA2_TOTAL, PCA2_V, PCA2_X, PCA3_D, PCA3_GROUP, PCA3_PROJ,
                                   PCA3_PVE, PCA3_SCORES, PCA3_V, PCA3_X, SUBJECTS, VAR_CURVE,
                                   var_along)
from sections.plot import Panel
from sections.theme import (BLUE, CLUSTER_COLOR, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK,
                            PURPLE, RED, TEAL, YELLOW, card, fmt, gradient_color, marker, pill,
                            safe_text, tex)

PX = (-4.4, 6.2)
PY = (-3.3, 3.7)


def unit(theta_deg: float) -> np.ndarray:
    a = math.radians(theta_deg)
    return np.array([math.cos(a), math.sin(a)])


def roll_pca_2d() -> np.ndarray:
    X = ROLL_3D - ROLL_3D.mean(0)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    return X @ vt[:2].T


class PCASection:
    def pca(self) -> None:
        # ── 1 · reducir sin etiquetas ───────────────────────────────────
        self.beat("pca-01")
        head = self.start("Reducir la dimensión", "¿Con una sola variable alcanza?", TEAL)
        pl = Panel(PX, PY, width=6.0, center=(-3.2, -0.5, 0))
        axx = Line(pl.p(PX[0], 0), pl.p(PX[1], 0), color=GRID, stroke_width=1.5)
        axy = Line(pl.p(0, PY[0]), pl.p(0, PY[1]), color=GRID, stroke_width=1.5)
        lx = tex("x_1", size=26, color=MUTED).next_to(pl.p(PX[1], 0), DOWN, buff=0.1).shift(LEFT * 0.2)
        ly = tex("x_2", size=26, color=MUTED).next_to(pl.p(0, PY[1]), RIGHT, buff=0.1).shift(DOWN * 0.15)
        dots = VGroup(*[marker(None, r=0.08).move_to(pl.p(*x)).set_fill(PINK, 0.85).set_stroke(PINK)
                        for x in PCA2_X])
        self.play(FadeIn(pl.box), Create(axx), Create(axy), FadeIn(lx), FadeIn(ly),
                  LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.02))

        def shadows(u, color=TEAL):
            g = VGroup()
            for x in PCA2_X:
                f = (x @ u) * u
                g.add(Line(pl.p(*x), pl.p(*f), color=GRID, stroke_width=1.2))
                g.add(Dot(pl.p(*f), radius=0.045, color=color))
            return g

        sh = shadows(np.array([1.0, 0.0]), BLUE)
        self.play(Create(sh), run_time=1.2)
        v1 = PCA2_COV[0, 0]
        c1 = VGroup(safe_text("conservar sólo $x_1$:", size=24, color=BLUE),
                    safe_text(f"varianza = {v1:.2f} de {PCA2_TOTAL:.2f}  ({v1 / PCA2_TOTAL * 100:.0f} %)",
                              size=24, color=INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        c1.move_to([3.4, 1.4, 0])
        self.play(FadeIn(c1))
        u = PCA2_V[:, 0]
        ln = Line(pl.p(*(-4.6 * u)), pl.p(*(4.6 * u)), color=TEAL, stroke_width=4)
        sh2 = shadows(u)
        self.play(Create(ln), Transform(sh, sh2), run_time=1.4)
        c2 = VGroup(safe_text("una dirección nueva:", size=24, color=TEAL),
                    safe_text(f"varianza = {PCA2_L[0]:.2f}  ({PCA2_L[0] / PCA2_TOTAL * 100:.0f} %)",
                              size=24, color=INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        c2.next_to(c1, DOWN, buff=0.45).align_to(c1, LEFT)
        self.play(FadeIn(c2))
        sel = VGroup(
            safe_text("Lasso / selección: eligen columnas usando $y$", size=20, color=MUTED),
            safe_text("PCA: combina columnas y no necesita $y$", size=20, color=TEAL, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).next_to(c2, DOWN, buff=0.5).align_to(c1, LEFT)
        self.play(FadeIn(sel))

        # ── 2 · la mejor sombra ─────────────────────────────────────────
        self.beat("pca-02")
        head = self.swap_heading(head, "Componentes principales", "Buscar la sombra más extendida",
                                 TEAL)
        self.play(FadeOut(c1), FadeOut(c2), FadeOut(sel), FadeOut(sh), FadeOut(ln))
        th = ValueTracker(0.0)
        line = always_redraw(lambda: Line(pl.p(*(-4.6 * unit(th.get_value()))),
                                          pl.p(*(4.6 * unit(th.get_value()))), color=TEAL,
                                          stroke_width=4))
        shd = always_redraw(lambda: shadows(unit(th.get_value())))
        ax = Axes(x_range=[0, 180, 30], y_range=[0, 5, 1], x_length=5.4, y_length=2.8, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([3.4, -1.25, 0])
        curve = VMobject(color=TEAL, stroke_width=3).set_points_smoothly(
            [ax.c2p(a, v) for a, v in zip(ANGLES[::3], VAR_CURVE[::3])])
        alab = VGroup(safe_text(r"ángulo $\theta$ de la recta", size=17, color=MUTED
                                ).next_to(ax, DOWN, buff=0.38),
                      safe_text("varianza de la sombra", size=17, color=TEAL
                                ).next_to(ax, UP, buff=0.1))
        for a in (0, 90, 180):
            alab.add(safe_text(f"${a}^\\circ$", size=14, color=MUTED).next_to(ax.c2p(a, 0), DOWN,
                                                                              buff=0.04))
        vdot = always_redraw(lambda: Dot(ax.c2p(th.get_value(), var_along(th.get_value())),
                                         radius=0.08, color=YELLOW))
        vval = always_redraw(lambda: safe_text(
            f"var = {var_along(th.get_value()):.2f}", size=26, color=YELLOW, weight=BOLD
        ).move_to([3.4, 1.9, 0]))
        self.play(Create(line), FadeIn(shd))
        self.bring_to_front(dots)
        self.play(Create(ax), FadeIn(alab), Create(curve), FadeIn(vdot), FadeIn(vval))
        self.play(th.animate.set_value(120), run_time=3.0)
        self.play(th.animate.set_value(PCA2_ANGLE), run_time=2.2)
        for m in (line, shd, vdot, vval):
            m.clear_updaters()
        best = safe_text(f"máximo en $\\theta$ = {PCA2_ANGLE:.1f}°: primera componente", size=21,
                         color=TEAL, weight=BOLD).move_to([3.4, 1.15, 0])
        self.play(FadeIn(best), Indicate(vval, color=YELLOW))
        self.pca_scene = (pl, dots, line, shd)

        # ── 3 · máxima varianza = mínimo error ──────────────────────────
        self.beat("pca-03")
        head = self.swap_heading(head, "Dos caras de lo mismo", "Máxima varianza = mínimo error", TEAL)
        self.play(FadeOut(VGroup(ax, curve, alab, vdot, vval, best)), FadeOut(shd))
        th2 = ValueTracker(PCA2_ANGLE)

        def resid():
            u_ = unit(th2.get_value())
            g = VGroup()
            for x in PCA2_X:
                f = (x @ u_) * u_
                g.add(Line(pl.p(*x), pl.p(*f), color=RED, stroke_width=2.2))
            return g

        res = always_redraw(resid)
        line.add_updater(lambda m: m.become(Line(pl.p(*(-4.6 * unit(th2.get_value()))),
                                                 pl.p(*(4.6 * unit(th2.get_value()))),
                                                 color=TEAL, stroke_width=4)))
        self.add(res)
        self.bring_to_front(dots)
        L0 = 5.4

        def bars():
            v = var_along(th2.get_value())
            e = PCA2_TOTAL - v
            g = VGroup()
            b1 = Rectangle(width=L0 * v / PCA2_TOTAL, height=0.45, stroke_width=0, fill_color=TEAL,
                           fill_opacity=0.85).move_to([0.7, 0.4, 0], aligned_edge=LEFT)
            b2 = Rectangle(width=max(0.001, L0 * e / PCA2_TOTAL), height=0.45, stroke_width=0,
                           fill_color=RED, fill_opacity=0.85).next_to(b1, RIGHT, buff=0)
            g.add(b1, b2)
            g.add(safe_text(f"varianza conservada {v:.2f}", size=20, color=TEAL
                            ).next_to(b1, UP, buff=0.12).align_to(b1, LEFT))
            g.add(safe_text(f"error {e:.2f}", size=20, color=RED).next_to(b2, DOWN, buff=0.12
                                                                          ).align_to(b2, RIGHT))
            return g

        bg = always_redraw(bars)
        tot = safe_text(f"total = {PCA2_TOTAL:.2f} (fijo)", size=20, color=MUTED).move_to([3.4, -0.7, 0])
        pit = tex(r"\|\mathbf{x}_i\|^2 = (\mathbf{u}^\top\mathbf{x}_i)^2 + "
                  r"\|\mathbf{x}_i - (\mathbf{u}^\top\mathbf{x}_i)\mathbf{u}\|^2", size=28,
                  max_width=6.2).move_to([3.4, 1.9, 0])
        self.play(FadeIn(bg), FadeIn(tot), Write(pit))
        self.play(th2.animate.set_value(100), run_time=2.0)
        self.play(th2.animate.set_value(PCA2_ANGLE), run_time=1.6)
        for m in (res, line, bg):
            m.clear_updaters()
        concl = VGroup(safe_text("la recta que más conserva", size=22, color=YELLOW, weight=BOLD),
                       safe_text("es la que menos se equivoca", size=22, color=YELLOW, weight=BOLD)
                       ).arrange(DOWN, buff=0.08).move_to([3.4, -1.7, 0])
        self.play(FadeIn(concl))

        # ── 4 · formalización ───────────────────────────────────────────
        self.beat("pca-04")
        head = self.swap_heading(head, "Formalización", "La primera componente principal", TEAL)
        self.clear_except(head)
        f1 = tex(r"Z_1 = \phi_{11}X_1 + \phi_{21}X_2 + \dots + \phi_{p1}X_p", size=36).move_to([0, 2.0, 0])
        f2 = tex(r"\max_{\phi_{11},\dots,\phi_{p1}}\ \frac{1}{n}\sum_{i=1}^{n}\Big(\sum_{j=1}^{p}"
                 r"\phi_{j1}x_{ij}\Big)^2 \quad \text{s.a.}\ \sum_{j=1}^{p}\phi_{j1}^2 = 1",
                 size=34, max_width=12.0).next_to(f1, DOWN, buff=0.4)
        cap = safe_text("cargas $\\phi_{j1}$: cuánto pesa cada variable; datos centrados", size=20,
                        color=MUTED).next_to(f2, DOWN, buff=0.2)
        self.play(Write(f1))
        self.play(Write(f2), FadeIn(cap))
        f3 = tex(r"\boldsymbol{\phi}^\top S\,\boldsymbol{\phi}\ \to\ \max"
                 r"\ \Longrightarrow\ S\boldsymbol{\phi}_1 = \lambda_1\boldsymbol{\phi}_1", size=36,
                 color=TEAL).next_to(cap, DOWN, buff=0.4)
        self.play(Write(f3))
        S = PCA2_COV
        nums = VGroup(
            tex(rf"S = \begin{{pmatrix}} {S[0, 0]:.2f} & {S[0, 1]:.2f} \\ {S[1, 0]:.2f} & "
                rf"{S[1, 1]:.2f}\end{{pmatrix}}", size=30),
            tex(rf"\boldsymbol{{\phi}}_1 = ({PCA2_V[0, 0]:.2f},\ {PCA2_V[1, 0]:.2f}),\ "
                rf"\lambda_1 = {PCA2_L[0]:.2f}", size=30, color=TEAL),
            tex(rf"\lambda_2 = {PCA2_L[1]:.2f}\quad \frac{{\lambda_1}}{{\lambda_1+\lambda_2}} = "
                rf"{PCA2_L[0] / PCA2_L.sum() * 100:.1f}\,\%", size=30, color=YELLOW),
        ).arrange(RIGHT, buff=0.6).next_to(f3, DOWN, buff=0.45)
        if nums.width > 12.6:
            nums.scale_to_fit_width(12.6)
        self.play(LaggedStart(*[FadeIn(n) for n in nums], lag_ratio=0.3))

        # ── 5 · segunda componente y rotación ───────────────────────────
        self.beat("pca-05")
        head = self.swap_heading(head, "Segunda componente", "Perpendicular: rota y descorrelaciona",
                                 TEAL)
        self.clear_except(head)
        pl = Panel((-7.0, 7.0), (-4.0, 4.4), width=6.6, center=(-3.0, -0.5, 0))
        dots = VGroup(*[marker(None, r=0.08).move_to(pl.p(*x)).set_fill(PINK, 0.85).set_stroke(PINK)
                        for x in PCA2_X])
        u1, u2 = PCA2_V[:, 0], PCA2_V[:, 1]
        a1 = Arrow(pl.p(0, 0), pl.p(*(2.0 * math.sqrt(PCA2_L[0]) * u1)), buff=0, color=TEAL,
                   stroke_width=6)
        a2 = Arrow(pl.p(0, 0), pl.p(*(2.0 * math.sqrt(PCA2_L[1]) * u2)), buff=0, color=PURPLE,
                   stroke_width=6, max_tip_length_to_length_ratio=0.4)
        l1 = tex(r"\boldsymbol{\phi}_1", size=30, color=TEAL).next_to(a1.get_end(), UR, buff=0.05)
        l2 = tex(r"\boldsymbol{\phi}_2", size=30, color=PURPLE).next_to(a2.get_end(), UL, buff=0.05)
        self.play(FadeIn(pl.box), FadeIn(dots))
        self.play(GrowArrow(a1), FadeIn(l1))
        self.play(GrowArrow(a2), FadeIn(l2))
        rho = np.corrcoef(PCA2_X.T)[0, 1]
        r0 = safe_text(f"correlación $(x_1, x_2)$ = {rho:.2f}", size=24, color=INK).move_to([3.4, 1.6, 0])
        self.play(FadeIn(r0))
        R = np.eye(3)
        R[:2, :2] = PCA2_V.T
        grp = VGroup(dots, a1, a2)
        self.play(FadeOut(l1), FadeOut(l2))
        self.play(ApplyMatrix(R, grp, about_point=pl.p(0, 0)), run_time=2.2)
        zl = VGroup(tex("Z_1", size=28, color=TEAL).next_to(a1.get_end(), DOWN, buff=0.1),
                    tex("Z_2", size=28, color=PURPLE).next_to(a2.get_end(), LEFT, buff=0.1))
        self.play(FadeIn(zl))
        r1 = VGroup(safe_text("correlación $(Z_1, Z_2)$ = 0.00", size=24, color=GREEN),
                    tex(rf"\mathrm{{Cov}}(Z) = \begin{{pmatrix}} {PCA2_L[0]:.2f} & 0 \\ 0 & "
                        rf"{PCA2_L[1]:.2f}\end{{pmatrix}}", size=30, color=INK)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).next_to(r0, DOWN, buff=0.45
                                                                         ).align_to(r0, LEFT)
        self.play(FadeIn(r1))
        maha = VGroup(safe_text("dividir cada $Z_j$ entre $\\sqrt{\\lambda_j}$ = blanquear", size=21,
                                color=MUTED),
                      safe_text("(la distancia de Mahalanobis del video 1)", size=21, color=MUTED)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).next_to(r1, DOWN, buff=0.45
                                                                           ).align_to(r0, LEFT)
        self.play(FadeIn(maha))

        # ── 6 · PCA en 3D ───────────────────────────────────────────────
        self.beat("pca-06")
        head = self.start("PCA en 3D", "El plano que mejor resume la nube", TEAL, fixed=True)
        s3 = 0.95
        X3 = PCA3_X * s3
        axes = ThreeDAxes(x_range=[-3, 3, 1], y_range=[-3, 3, 1], z_range=[-2.5, 2.5, 1],
                          x_length=6, y_length=6, z_length=5, tips=False,
                          axis_config={"color": GRID, "stroke_width": 1.2, "include_ticks": False})
        pts = VGroup(*[Dot3D(p, radius=0.07, color=CLUSTER_COLOR[int(g)], resolution=(6, 6))
                       for p, g in zip(X3, PCA3_GROUP)])
        self.move_camera(phi=55 * DEGREES, theta=-90 * DEGREES, zoom=0.9, run_time=1.0)
        self.play(Create(axes), FadeIn(pts), run_time=1.2)
        v1, v2, v3 = PCA3_V[:, 0], PCA3_V[:, 1], PCA3_V[:, 2]
        e1, e2 = 2.3 * s3, 1.8 * s3
        corners = [e1 * v1 + e2 * v2, -e1 * v1 + e2 * v2, -e1 * v1 - e2 * v2, e1 * v1 - e2 * v2]
        plane = Polygon(*corners, stroke_color=TEAL, stroke_width=2, fill_color=TEAL,
                        fill_opacity=0.16)
        arr = VGroup(Arrow3D(ORIGIN, 2.6 * v1, color=TEAL, thickness=0.02),
                     Arrow3D(ORIGIN, 2.0 * v2, color=PURPLE, thickness=0.02),
                     Arrow3D(ORIGIN, 0.9 * v3, color=RED, thickness=0.02))
        self.play(Create(plane), run_time=1.0)
        self.play(FadeIn(arr))
        drops = VGroup(*[Line(p, q * s3, color=GRID, stroke_width=1.4)
                         for p, q in zip(X3, PCA3_PROJ)])
        self.play(Create(drops), run_time=1.2)
        info = VGroup(
            safe_text(f"PC1: {PCA3_PVE[0] * 100:.1f} %   PC2: {PCA3_PVE[1] * 100:.1f} %", size=22,
                      color=TEAL),
            safe_text(f"PC3: {PCA3_PVE[2] * 100:.1f} % (casi sólo ruido)", size=22, color=RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        ib = VGroup(card(info.width + 0.5, info.height + 0.4, TEAL), info)
        info.move_to(ib[0])
        ib.to_corner(DL, buff=0.4).shift(UP * 0.5)
        self.fixed(ib)
        self.play(FadeIn(ib))
        self.beat("pca-giro", loop=True)
        self.move_camera(theta=-90 * DEGREES + TAU, run_time=9, rate_func=linear)
        self.set_camera_orientation(theta=-90 * DEGREES)

        # ── 7 · aplanar ─────────────────────────────────────────────────
        self.beat("pca-07")
        self.play(*[d.animate.move_to(q * s3) for d, q in zip(pts, PCA3_PROJ)], FadeOut(drops),
                  run_time=1.6)
        # Rotar el plano PC1–PC2 hasta la pantalla: puntajes (Z1, Z2)
        sc = 0.95
        self.play(FadeOut(axes), FadeOut(arr), FadeOut(plane), run_time=0.6)
        self.move_camera(phi=0, theta=-90 * DEGREES, zoom=1.0, run_time=1.6,
                         added_anims=[d.animate.move_to(np.array([z[0] * sc, z[1] * sc, 0]))
                                      for d, z in zip(pts, PCA3_SCORES)])
        h2 = self.heading("PCA en 3D", "De tres variables a dos puntajes", TEAL)
        self.fixed(h2)
        self.play(FadeOut(head), FadeIn(h2), run_time=0.4)
        xa = Arrow([-3.6, 0, 0], [3.8, 0, 0], buff=0, color=TEAL, stroke_width=3,
                   max_tip_length_to_length_ratio=0.03)
        ya = Arrow([0, -2.6, 0], [0, 2.6, 0], buff=0, color=PURPLE, stroke_width=3,
                   max_tip_length_to_length_ratio=0.04)
        xl = safe_text(f"$Z_1$ ({PCA3_PVE[0] * 100:.0f} %)", size=22, color=TEAL).next_to(xa, DOWN, buff=0.1
                                                                                    ).align_to(xa, RIGHT)
        yl = safe_text(f"$Z_2$ ({PCA3_PVE[1] * 100:.0f} %)", size=22, color=PURPLE).next_to(ya, RIGHT,
                                                                                      buff=0.1).align_to(ya, UP)
        self.fixed(xa, ya, xl, yl)
        self.play(GrowArrow(xa), GrowArrow(ya), FadeIn(xl), FadeIn(yl))
        kept = safe_text(f"se conserva {(PCA3_PVE[0] + PCA3_PVE[1]) * 100:.1f} % de la varianza",
                         size=24, color=YELLOW, weight=BOLD).move_to([3.5, -2.85, 0])
        self.fixed(kept)
        self.play(FadeIn(kept))

        # ── 8 · SVD ─────────────────────────────────────────────────────
        self.beat("pca-08")
        head = self.start("Cómo se calcula", "La descomposición en valores singulares", TEAL)
        sp = 0.42

        def block(w, h, name, col, sub=""):
            r = Rectangle(width=w, height=h, stroke_color=col, stroke_width=2.5, fill_color=col,
                          fill_opacity=0.15)
            t = tex(name, size=40, color=col).move_to(r)
            g = VGroup(r, t)
            if sub:
                g.add(tex(sub, size=22, color=MUTED).next_to(r, DOWN, buff=0.1))
            return g

        X = block(3 * sp, 7 * sp, "X", INK, r"n\times p")
        U = block(3 * sp, 7 * sp, "U", BLUE, r"n\times p")
        D = block(3 * sp, 3 * sp, "D", ORANGE, r"p\times p")
        Vt = block(3 * sp, 3 * sp, r"V^{\top}", TEAL, r"p\times p")
        eq = tex("=", size=44)
        row = VGroup(X, eq, U, D, Vt).arrange(RIGHT, buff=0.35).move_to([-2.4, 0.4, 0])
        D[0].align_to(U[0], UP)
        D[1].move_to(D[0])
        D[2].next_to(D[0], DOWN, buff=0.1)
        Vt[0].align_to(U[0], UP)
        Vt[1].move_to(Vt[0])
        Vt[2].next_to(Vt[0], DOWN, buff=0.1)
        diag = VGroup(*[Dot(D[0].get_corner(UL) + np.array([(k + 0.5) * sp, -(k + 0.5) * sp, 0]),
                            radius=0.06, color=ORANGE) for k in range(3)])
        self.play(FadeIn(X))
        self.play(FadeIn(eq), FadeIn(U), FadeIn(D), FadeIn(Vt))
        notes = VGroup(
            safe_text("columnas de $V$: las cargas $\\boldsymbol{\\phi}_j$ (ejes)", size=22, color=TEAL),
            safe_text("$UD$: los puntajes $Z$ de cada caso", size=22, color=BLUE),
            safe_text(r"$d_j$: cuánto se estira cada eje", size=22, color=ORANGE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([3.6, 1.2, 0])
        self.play(LaggedStart(*[FadeIn(n, shift=LEFT * 0.1) for n in notes], lag_ratio=0.3))
        f = VGroup(tex(r"X^\top X = V D^2 V^\top", size=36, color=INK),
                   tex(r"\lambda_j = \frac{d_j^2}{n}", size=36, color=YELLOW)
                   ).arrange(RIGHT, buff=0.8).move_to([3.4, -1.0, 0])
        self.play(Write(f))
        dd = safe_text("ejemplo 3D: $d$ = (" + ", ".join(f"{d:.1f}" for d in PCA3_D) + ")",
                       size=20, color=MUTED).move_to([3.4, -1.9, 0])
        self.play(FadeIn(dd))

        # ── 9 · cargas: qué significa cada componente ───────────────────
        self.beat("pca-09")
        head = self.swap_heading(head, "Interpretar", "Las cargas dicen qué resume cada componente",
                                 PURPLE)
        self.clear_except(head)
        for k, (name, col, cx) in enumerate([("PC1", TEAL, -3.3), ("PC2", PURPLE, 3.1)]):
            base_y = -2.4
            ax0 = Line([cx - 2.6, 0, 0], [cx + 2.6, 0, 0], color=GRID, stroke_width=2).shift(
                DOWN * 0.15)
            bars = VGroup()
            for j, (subj, val) in enumerate(zip(SUBJECTS, GRADES_V[:, k])):
                x = cx - 2.2 + 0.88 * j
                h = 2.6 * val
                b = Rectangle(width=0.55, height=abs(h), stroke_width=0,
                              fill_color=ORANGE if j < 3 else BLUE, fill_opacity=0.85)
                b.move_to([x, -0.15 + h / 2, 0])
                lab = safe_text(subj, size=15, color=MUTED).rotate(PI / 4).move_to(
                    [x - 0.1, base_y + 0.05, 0])
                v = safe_text(f"{val:.2f}", size=14, color=INK).next_to(
                    b, UP if val >= 0 else DOWN, buff=0.05)
                bars.add(VGroup(b, lab, v))
            ttl = safe_text(f"{name} ({GRADES_PVE[k] * 100:.0f} %)", size=26, color=col, weight=BOLD
                            ).move_to([cx, 2.25, 0])
            self.play(FadeIn(ttl), Create(ax0),
                      LaggedStart(*[GrowFromEdge(b[0], DOWN if b[0].get_y() > -0.15 else UP)
                                    for b in bars], lag_ratio=0.1),
                      LaggedStart(*[FadeIn(b[1]) for b in bars], lag_ratio=0.1),
                      LaggedStart(*[FadeIn(b[2]) for b in bars], lag_ratio=0.1))
            meaning = safe_text(["todas positivas: «rendimiento general»",
                                 "ciencias + y humanidades −: un contraste"][k], size=19,
                                color=col).move_to([cx, 1.75, 0])
            self.play(FadeIn(meaning))
        leg = safe_text("120 estudiantes · 6 materias estandarizadas", size=18, color=MUTED
                        ).move_to([0, -3.1, 0])
        self.play(FadeIn(leg))

        # ── 10 · cuántas componentes ────────────────────────────────────
        self.beat("pca-10")
        head = self.swap_heading(head, "¿Cuántas componentes?", "El gráfico de sedimentación", YELLOW)
        self.clear_except(head)
        for k, (vals, ttl, col, cx) in enumerate([
                (GRADES_PVE, "proporción de varianza", ORANGE, -3.3),
                (GRADES_CUM, "proporción acumulada", TEAL, 3.3)]):
            ax = Axes(x_range=[0.5, 6.5, 1], y_range=[0, 1.05, 0.25], x_length=5.0, y_length=3.6,
                      tips=False, axis_config={"color": GRID, "stroke_width": 2,
                                               "include_ticks": False}).move_to([cx, -0.55, 0])
            yt = VGroup(*[safe_text(f"{v:.2f}".rstrip("0").rstrip("."), size=14, color=MUTED)
                          .next_to(ax.c2p(0.5, v), LEFT, buff=0.08) for v in (0, 0.5, 1.0)])
            xt = VGroup(*[safe_text(f"{j}", size=16, color=MUTED).next_to(ax.c2p(j, 0), DOWN, buff=0.08)
                          for j in range(1, 7)])
            t = safe_text(ttl, size=22, color=col, weight=BOLD).next_to(ax, UP, buff=0.15)
            pts = [ax.c2p(j + 1, v) for j, v in enumerate(vals)]
            ln = VMobject(color=col, stroke_width=3).set_points_as_corners(pts)
            ds = VGroup(*[Dot(p, radius=0.07, color=col) for p in pts])
            self.play(Create(ax), FadeIn(yt), FadeIn(xt), FadeIn(t))
            self.play(Create(ln), LaggedStart(*[GrowFromCenter(d) for d in ds], lag_ratio=0.15))
            if k == 0:
                el = Circle(radius=0.3, color=YELLOW, stroke_width=3).move_to(pts[1])
                self.play(Create(el))
                lab = safe_text("codo en 2", size=20, color=YELLOW).next_to(el, UR, buff=0.05)
                self.play(FadeIn(lab))
            else:
                g = DashedLine(ax.c2p(0.5, GRADES_CUM[1]), ax.c2p(2, GRADES_CUM[1]), color=YELLOW,
                               stroke_width=2)
                lab = safe_text(f"2 componentes: {GRADES_CUM[1] * 100:.1f} %", size=20,
                                color=YELLOW).next_to(pts[1], DR, buff=0.1)
                self.play(Create(g), FadeIn(lab))
        form = tex(r"\mathrm{PVE}_m = \frac{\lambda_m}{\sum_j \lambda_j}", size=32, color=INK
                   ).move_to([0, -3.0, 0])
        self.play(Write(form))

        # ── 11 · la escala ──────────────────────────────────────────────
        self.beat("pca-11")
        head = self.swap_heading(head, "Antes de PCA", "Centrar y poner las variables en la misma escala",
                                 RED)
        self.clear_except(head)
        sd = BODY_C.std(0)
        pl = Panel((-0.6 * 50, 0.6 * 50), (-25, 25), width=5.2, height=5.2, center=(-3.3, -0.55, 0))
        pdots = VGroup(*[marker(None, r=0.07).move_to(pl.p(x * 50 / 50, y)).set_fill(PINK, 0.85)
                         .set_stroke(PINK) for x, y in BODY_C])
        lx = safe_text("estatura (m)", size=20, color=MUTED).next_to(pl.box, DOWN, buff=0.12)
        ly = safe_text("peso (kg)", size=20, color=MUTED).rotate(PI / 2).next_to(pl.box, LEFT, buff=0.12)
        self.play(FadeIn(pl.box), FadeIn(lx), FadeIn(ly), FadeIn(pdots))
        a_raw = Arrow(pl.p(0, 0), pl.p(*(20 * BODY_PC1_RAW)), buff=0, color=TEAL, stroke_width=6)
        self.play(GrowArrow(a_raw))
        raw = VGroup(safe_text("sin escalar:", size=22, color=RED, weight=BOLD),
                     safe_text(f"var(estatura) = {sd[0] ** 2:.4f}", size=21, color=INK),
                     safe_text(f"var(peso) = {sd[1] ** 2:.1f}", size=21, color=INK),
                     safe_text(f"$\\boldsymbol{{\\phi}}_1$ = ({BODY_PC1_RAW[0]:.3f}, {BODY_PC1_RAW[1]:.3f}): sólo peso",
                               size=21, color=TEAL)).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        raw.move_to([3.3, 1.4, 0])
        self.play(FadeIn(raw))
        # estandarizar: estirar x por 1/sd_x y comprimir y por 1/sd_y (escala de dibujo 10)
        self.play(FadeOut(a_raw))
        self.play(*[d.animate.move_to(pl.p(10 * x / sd[0], 10 * y / sd[1]))
                    for d, (x, y) in zip(pdots, BODY_C)], run_time=2.0)
        a_z = Arrow(pl.p(0, 0), pl.p(*(20 * BODY_PC1_Z)), buff=0, color=TEAL, stroke_width=6)
        self.play(GrowArrow(a_z),
                  Transform(lx, safe_text("estatura (z)", size=20, color=MUTED).move_to(lx)),
                  Transform(ly, safe_text("peso (z)", size=20, color=MUTED).rotate(PI / 2).move_to(ly)))
        z = VGroup(safe_text("estandarizadas:", size=22, color=GREEN, weight=BOLD),
                   safe_text(f"$\\boldsymbol{{\\phi}}_1$ = ({BODY_PC1_Z[0]:.2f}, {BODY_PC1_Z[1]:.2f}): ambas",
                             size=21, color=TEAL)).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        z.next_to(raw, DOWN, buff=0.45).align_to(raw, LEFT)
        self.play(FadeIn(z))
        tip = VGroup(safe_text("la varianza depende de la unidad,", size=21, color=YELLOW),
                     safe_text("no del dato: estandarizar antes de PCA", size=21, color=YELLOW)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).next_to(z, DOWN, buff=0.45
                                                                          ).align_to(raw, LEFT)
        self.play(FadeIn(tip))

        # ── 12 · PCA es lineal ──────────────────────────────────────────
        self.beat("pca-12")
        head = self.swap_heading(head, "El límite de PCA", "Una sombra plana no desenrolla", PINK)
        self.clear_except(head)
        Z = roll_pca_2d()
        Z = Z / np.abs(Z).max(0) * np.array([3.0, 2.3])
        rd = VGroup(*[Dot([z[0] - 2.6, z[1] - 0.5, 0], radius=0.05, color=gradient_color(t))
                      for z, t in zip(Z, ROLL_COLOR_T)])
        self.play(LaggedStart(*[FadeIn(d) for d in rd], lag_ratio=0.002), run_time=1.6)
        cap = safe_text("PCA del rollo de papel (2 componentes)", size=20, color=MUTED
                        ).next_to(rd, DOWN, buff=0.25)
        self.play(FadeIn(cap))
        txt = VGroup(
            safe_text("la hoja sigue enrollada:", size=24, color=INK, weight=BOLD),
            safe_text("vueltas vecinas parecen cercanas", size=22, color=MUTED),
            safe_text("y lo alto de la hoja se pierde", size=22, color=MUTED),
            safe_text("(8 puntos encimados en cada trazo)", size=20, color=MUTED),
            safe_text("PCA: lineal y global", size=24, color=TEAL, weight=BOLD),
            safe_text("UMAP: no lineal y local", size=24, color=PINK, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([3.8, -0.3, 0])
        self.play(LaggedStart(*[FadeIn(t, shift=LEFT * 0.1) for t in txt], lag_ratio=0.25))
