"""Acto 1 · Un árbol parte el espacio (estados 03–10).

Mapa de métodos → cuarenta jugadores en el plano → primer y segundo corte con el
árbol creciendo al lado → un jugador nuevo cae por el árbol → el plano sube a
3D y se vuelve una superficie en escalones → giro de cámara con los jugadores
como tallos → el plano de la regresión lineal se transforma en los escalones.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections import data as D
from sections.surface import Stage3D
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, RED,
                            TEAL, YELLOW, card, safe_text, tex)
from sections.widgets import Field, TreeView, salary_bar, salary_color, yes_no

AZ, EL = -0.78, 0.55
ZR = (4.4, 7.2)


def player_field(center=(-3.1, -0.45, 0), width=6.2, height=4.6) -> Field:
    return Field(D.YEARS_RANGE, D.HITS_RANGE, width=width, height=height, center=center,
                 xticks=(5, 10, 15), yticks=(60, 120, 180))


def tree_fn(tree):
    return lambda a, h: D.predict(tree, np.column_stack([a, h]))


def player_stage(origin=(2.9, -1.35, 0), wx=4.4, wy=4.4, zh=2.4) -> Stage3D:
    return Stage3D(D.YEARS_RANGE, D.HITS_RANGE, ZR, origin=origin, wx=wx, wy=wy, zh=zh)


def stage_axes(st: Stage3D, az, el, zlabel="log salario"):
    return st.axes(az, el, "años", "hits", zlabel, xticks=[(5, "5"), (15, "15")],
                   yticks=[(60, "60"), (180, "180")])


class RegionsSection:
    # ------------------------------------------------------------------ 03
    def methods_map(self) -> None:
        self.beat("03")
        self.start("Mapa de métodos", "¿Dónde viven los árboles?", TEAL)

        def box(text, color, w=None, size=21):
            t = safe_text(text, size=size, color=INK, weight=BOLD)
            r = RoundedRectangle(corner_radius=0.1, width=w or t.width + 0.4, height=0.56,
                                 stroke_color=color, stroke_width=2.5, fill_color=color,
                                 fill_opacity=0.22)
            return VGroup(r, t.move_to(r))

        q1 = box("¿Datos etiquetados?", PURPLE).move_to([0.6, 1.85, 0])
        sup = box("Supervisado", BLUE).move_to([-1.8, 0.85, 0])
        uns = box("No supervisado", BLUE).move_to([3.2, 0.85, 0])
        q2 = box("¿Qué quieres predecir?", PURPLE).move_to([-1.8, 0.1, 0])
        cla = box("Clasificación", BLUE).move_to([-4.3, -0.95, 0])
        reg = box("Regresión", BLUE).move_to([2.3, -0.95, 0])
        methods_l = ["kNN", "Logística", "SVM"]
        methods_r = ["Lineal", "Ridge", "Lasso"]
        ml = VGroup(*[box(m, ORANGE, w=1.4, size=17) for m in methods_l]).arrange(RIGHT, buff=0.1)
        ml.move_to([-4.55, -2.25, 0])
        mr = VGroup(*[box(m, ORANGE, w=1.4, size=17) for m in methods_r]).arrange(RIGHT, buff=0.1)
        mr.move_to([2.75, -2.25, 0])
        cart = box("CART", YELLOW, w=1.5, size=22).move_to([-0.9, -2.25, 0])

        def arrow(a, b, label=None, side=LEFT):
            ar = Arrow(a.get_bottom(), b.get_top(), buff=0.06, color=GRID, stroke_width=3,
                       max_tip_length_to_length_ratio=0.15)
            g = VGroup(ar)
            if label:
                g.add(safe_text(label, size=17, color=MUTED).move_to(ar.get_center() + UP * 0.24
                                                                     + side * 0.15))
            return g

        a1, a2 = arrow(q1, sup, "sí"), arrow(q1, uns, "no", RIGHT)
        a3 = arrow(cla, ml, None)
        a4 = arrow(reg, mr, None)
        c1, c2 = arrow(q2, cla, "categoría"), arrow(q2, reg, "cantidad", RIGHT)
        tc = VGroup(Arrow(cla.get_bottom(), cart.get_top(), buff=0.06, color=YELLOW, stroke_width=3,
                          max_tip_length_to_length_ratio=0.15),
                    Arrow(reg.get_bottom(), cart.get_top(), buff=0.06, color=YELLOW, stroke_width=3,
                          max_tip_length_to_length_ratio=0.15))
        self.play(FadeIn(q1))
        self.play(GrowArrow(a1[0]), FadeIn(a1[1]), FadeIn(sup), GrowArrow(a2[0]), FadeIn(a2[1]),
                  FadeIn(uns))
        self.play(FadeIn(q2, shift=DOWN * 0.1))
        self.play(GrowArrow(c1[0]), FadeIn(c1[1]), FadeIn(cla), GrowArrow(c2[0]), FadeIn(c2[1]),
                  FadeIn(reg))
        self.play(GrowArrow(a3[0]), LaggedStart(*[FadeIn(m) for m in ml], lag_ratio=0.2),
                  GrowArrow(a4[0]), LaggedStart(*[FadeIn(m) for m in mr], lag_ratio=0.2))
        self.play(*[GrowArrow(a) for a in tc], FadeIn(cart, scale=1.2))
        self.play(Indicate(cart, color=YELLOW, scale_factor=1.15))
        note = VGroup(safe_text("Este diagrama", size=22, color=YELLOW, weight=BOLD),
                      safe_text("ya es un árbol", size=22, color=YELLOW, weight=BOLD),
                      safe_text("de decisión", size=22, color=YELLOW, weight=BOLD)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to([5.4, 1.85, 0])
        rings = VGroup(*[SurroundingRectangle(q, color=GREEN, buff=0.08, corner_radius=0.1)
                         for q in (q1, q2)])
        self.play(Create(rings), FadeIn(note))

    # ------------------------------------------------------------------ 04–07
    def regions(self) -> None:
        self.beat("04")
        self.start("Árboles de regresión", "Estratificar el espacio", TEAL)
        fld = player_field()
        dots = fld.salary_dots(D.PX, D.PY)
        bar = salary_bar().move_to([3.4, 2.15, 0])
        self.play(FadeIn(fld))
        self.play(LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.03), FadeIn(bar),
                  run_time=1.8)
        info = VGroup(safe_text("40 jugadores (sintéticos)", size=22, color=INK, weight=BOLD),
                      safe_text("color = log salario", size=20, color=MUTED),
                      safe_text("predicción = media de", size=20, color=MUTED),
                      safe_text("su región", size=20, color=MUTED)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([3.6, 0.6, 0],
                                                                           aligned_edge=LEFT)
        info.align_to([1.6, 0, 0], LEFT)
        ask = safe_text("¿Dónde trazarías la primera línea?", size=22, color=YELLOW,
                        weight=BOLD).move_to([3.3, -1.0, 0])
        self.play(FadeIn(info))
        self.play(FadeIn(ask))

        # -------------------------------------------------------------- 05
        self.beat("05")
        t2 = D.tree_with_leaves(2)
        L, R = t2.left, t2.right
        cut = fld.vline(D.T_YEARS, color=YELLOW, width=5)
        rl = fld.rect(0, D.T_YEARS, 0, 240, salary_color(L.value), 0.30)
        rr = fld.rect(D.T_YEARS, 20, 0, 240, salary_color(R.value), 0.30)
        self.play(FadeOut(ask), FadeOut(info))
        self.play(Create(cut))
        self.play(FadeIn(rl), FadeIn(rr))
        lab_l = safe_text(f"{L.value:.2f}", size=22, color=INK, weight=BOLD).move_to(
            fld.p(2.25, 222))
        lab_r = safe_text(f"{R.value:.2f}", size=22, color=INK, weight=BOLD).move_to(
            fld.p(12.0, 222))
        tv2 = TreeView(t2, width=3.0, height=1.3, top=(3.4, 1.25, 0), size=19)
        yn2 = VGroup(yes_no(tv2.edges[id(L)], "L"), yes_no(tv2.edges[id(R)], "R"))
        self.play(FadeIn(lab_l), FadeIn(lab_r), FadeIn(tv2), FadeIn(yn2))
        counts = safe_text(f"{L.n} novatos  ·  {R.n} veteranos", size=20, color=MUTED
                           ).move_to([3.4, -0.75, 0])
        rule = safe_text("una pregunta, una variable → corte paralelo al eje", size=19,
                         color=YELLOW, max_width=5.6).move_to([3.4, -1.35, 0])
        self.play(FadeIn(counts), FadeIn(rule))

        # -------------------------------------------------------------- 06
        self.beat("06")
        t3 = D.PLAYER_TREE3
        th = t3.right.threshold
        cut2 = fld.hline(th, D.T_YEARS, 20, color=YELLOW, width=5)
        r2 = fld.rect(D.T_YEARS, 20, 0, th, salary_color(t3.right.left.value), 0.30)
        r3 = fld.rect(D.T_YEARS, 20, th, 240, salary_color(t3.right.right.value), 0.30)
        self.play(FadeOut(counts), FadeOut(rule), FadeOut(lab_r))
        self.play(Create(cut2))
        self.play(ReplacementTransform(rr, VGroup(r2, r3)))
        tags = VGroup(
            safe_text(f"$R_1$: {t3.left.value:.2f}", size=21, weight=BOLD).move_to(fld.p(2.25, 222)),
            safe_text(f"$R_2$: {t3.right.left.value:.2f}", size=21, weight=BOLD).move_to(
                fld.p(15.5, 22)),
            safe_text(f"$R_3$: {t3.right.right.value:.2f}", size=21, weight=BOLD).move_to(
                fld.p(15.5, 222)),
        )
        tv3 = TreeView(t3, width=3.4, height=1.95, top=(3.4, 1.25, 0), size=19)
        yn3 = VGroup(*[yes_no(tv3.edges[id(c)], s) for n in D.internal(t3)
                       for c, s in ((n.left, "L"), (n.right, "R"))])
        self.play(ReplacementTransform(lab_l, tags[0]), FadeIn(tags[1:]),
                  ReplacementTransform(tv2, tv3), ReplacementTransform(yn2, yn3))
        inn = [tv3.items[id(n)] for n in D.internal(t3)]
        lvs = [tv3.items[id(n)] for n in D.leaves(t3)]
        lab_in = safe_text("nodos internos: parten el espacio", size=19, color=GREEN,
                           weight=BOLD).move_to([3.4, -1.3, 0])
        lab_lf = safe_text("hojas: regiones con su predicción", size=19, color=ORANGE,
                           weight=BOLD).move_to([3.4, -1.72, 0])
        self.play(*[Indicate(m, color=GREEN) for m in inn], FadeIn(lab_in))
        self.play(*[Indicate(m, color=ORANGE) for m in lvs], FadeIn(lab_lf))
        self.leaf_tags = tags

        # -------------------------------------------------------------- 07
        self.beat("07")
        x_new = np.array(D.NEW_PLAYER)
        dia = Square(0.22).rotate(PI / 4).set_stroke(YELLOW, 3).set_fill(YELLOW, 1)
        dia.move_to(fld.p(*x_new) + UP * 2.6).set_z_index(30)
        lbl = safe_text(f"nuevo: {x_new[0]:g} años, {x_new[1]:g} hits", size=20, color=YELLOW,
                        weight=BOLD).move_to([3.4, -2.3, 0])
        self.play(FadeOut(lab_in), FadeOut(lab_lf), FadeIn(dia), FadeIn(lbl))
        self.play(dia.animate.move_to(fld.p(*x_new)), run_time=0.8)
        path = tv3.path_to(x_new)
        for a, b in zip(path, path[1:]):
            e = tv3.edges[id(b)]
            self.play(Indicate(tv3.items[id(a)], color=YELLOW, scale_factor=1.1),
                      e.animate.set_color(YELLOW).set_stroke(width=5), run_time=0.6)
        leaf = tv3.items[id(path[-1])]
        self.play(Indicate(leaf, color=YELLOW, scale_factor=1.25), Indicate(tags[2], color=YELLOW),
                  r3.animate.set_fill(opacity=0.55))
        pred = safe_text(f"predicción: {path[-1].value:.2f}", size=26, color=YELLOW,
                         weight=BOLD).next_to(lbl, UP, buff=0.25)
        self.play(FadeIn(pred))

    # ------------------------------------------------------------------ 08–10
    def surface(self) -> None:
        self.beat("08")
        head = self.start("De regiones a escalones", "Una superficie en escalones", ORANGE)
        st = player_stage()
        t3 = D.PLAYER_TREE3
        th = t3.right.threshold
        f = tree_fn(t3)
        floor = st.floor(AZ, EL)
        z0 = ZR[0]
        lines = VGroup(Line(st.p(D.T_YEARS, 0, z0, AZ, EL), st.p(D.T_YEARS, 240, z0, AZ, EL),
                            color=YELLOW, stroke_width=3),
                       Line(st.p(D.T_YEARS, th, z0, AZ, EL), st.p(20, th, z0, AZ, EL),
                            color=YELLOW, stroke_width=3))
        ax = stage_axes(st, AZ, EL)
        self.play(FadeIn(floor), FadeIn(ax), Create(lines))
        lift = ValueTracker(0.0)
        surf = always_redraw(lambda: st.steps(f, AZ, EL, ORANGE, n=10, breaks_x=[D.T_YEARS],
                                              breaks_y=[th], lift=lift.get_value()))
        self.add(surf)
        self.play(lift.animate.set_value(1.0), run_time=2.2)
        surf.clear_updaters()
        fine = st.steps(f, AZ, EL, ORANGE, n=26, breaks_x=[D.T_YEARS], breaks_y=[th])
        self.remove(surf)
        self.add(fine)
        self.remove(lines)
        formula = tex(r"f(X) = \sum_{m=1}^{M} c_m \,\mathbf{1}(X \in R_m)", size=40, color=INK
                      ).move_to([-3.7, 1.3, 0])
        terms = VGroup(*[safe_text(f"$c_{k}$ = {v:.2f}  ·  $R_{k}$", size=24,
                                   color=salary_color(v), weight=BOLD)
                         for k, v in enumerate([l.value for l in D.leaves(t3)], 1)]
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([-3.9, -0.4, 0])
        expl = safe_text("$c_m$: media de la región;  $\\mathbf{1}$: vale 1 dentro, 0 fuera",
                         size=19, color=MUTED, max_width=5.8).move_to([-3.6, -2.1, 0])
        self.play(Write(formula))
        self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.1) for t in terms], lag_ratio=0.3),
                  FadeIn(expl))
        self.surf_parts = (st, fine, floor, ax, formula, terms, expl)

        # -------------------------------------------------------------- 09
        self.beat("09")
        self.play(FadeOut(formula), FadeOut(terms), FadeOut(expl))
        st2 = player_stage(origin=(0.0, -1.35, 0), wx=5.0, wy=5.0, zh=2.6)
        pts = [(a, h, v) for (a, h), v in zip(D.PX, D.PY)]
        cols = [salary_color(v) for v in D.PY]
        az = ValueTracker(AZ)

        def scene():
            a = az.get_value()
            return VGroup(st2.floor(a, EL), st2.steps(f, a, EL, ORANGE, n=8,
                                                      breaks_x=[D.T_YEARS], breaks_y=[th],
                                                      opacity=0.5, walls=False),
                          st2.stems(pts, a, EL, cols), stage_axes(st2, a, EL))

        first = scene()
        self.play(ReplacementTransform(VGroup(fine, floor, ax), first), run_time=1.0)
        self.remove(first)
        view = always_redraw(scene)
        self.add(view)
        self.play(az.animate.set_value(AZ - 1.35), run_time=4.5, rate_func=smooth)
        self.play(az.animate.set_value(AZ - 0.45), run_time=2.5, rate_func=smooth)
        view.clear_updaters()
        a = az.get_value()
        final = VGroup(st2.floor(a, EL), st2.steps(f, a, EL, ORANGE, n=24, breaks_x=[D.T_YEARS],
                                                   breaks_y=[th], opacity=0.5, walls=False),
                       st2.stems(pts, a, EL, cols), stage_axes(st2, a, EL))
        self.remove(view)
        self.add(final)
        note = safe_text("dentro de cada caja la predicción no cambia", size=22, color=YELLOW,
                         weight=BOLD).move_to([3.2, 2.3, 0])
        self.play(FadeIn(note))

        # -------------------------------------------------------------- 10
        self.beat("10")
        self.play(FadeOut(final), FadeOut(note))
        self.remove(*[m for m in self.mobjects if m is not self.branding and m is not head])
        head = self.swap_heading(head, "Dos formas de predecir", "Árbol contra plano", BLUE)
        A = np.column_stack([np.ones(len(D.PY)), D.PX])
        beta = np.linalg.lstsq(A, D.PY, rcond=None)[0]
        lin = lambda a, h: beta[0] + beta[1] * np.asarray(a) + beta[2] * np.asarray(h)
        st3 = player_stage()
        s = ValueTracker(0.0)

        def blend():
            k = s.get_value()
            g = lambda a, h: (1 - k) * lin(a, h) + k * f(a, h)
            if k < 1e-3:
                return st3.mesh(g, AZ, EL, BLUE, n=12)
            return st3.steps(g, AZ, EL, interpolate_color(ManimColor(BLUE), ManimColor(ORANGE), k),
                             n=12, breaks_x=[D.T_YEARS], breaks_y=[th], edges=k > 0.95)

        fl3, ax3 = st3.floor(AZ, EL), stage_axes(st3, AZ, EL)
        eq_lin = VGroup(safe_text("Regresión lineal", size=22, color=BLUE, weight=BOLD),
                        tex(r"f(X) = \beta_0 + \sum_{j=1}^{p} X_j\beta_j", size=34)
                        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([-4.3, 1.3, 0])
        eq_tree = VGroup(safe_text("Árbol de regresión", size=22, color=ORANGE, weight=BOLD),
                         tex(r"f(X) = \sum_{m=1}^{M} c_m\,\mathbf{1}(X \in R_m)", size=34)
                         ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([-4.3, -0.75, 0])
        eq_tree.align_to(eq_lin, LEFT)
        coef = safe_text("un plano inclinado", size=19,
                         color=MUTED).next_to(eq_lin, DOWN, buff=0.15).align_to(eq_lin, LEFT)
        self.play(FadeIn(fl3), FadeIn(ax3), FadeIn(eq_lin), FadeIn(coef))
        surf = always_redraw(blend)
        self.play(FadeIn(surf))
        self.play(FadeIn(eq_tree))
        self.play(s.animate.set_value(1.0), run_time=3.0, rate_func=smooth)
        surf.clear_updaters()
        self.remove(surf)
        self.add(st3.steps(f, AZ, EL, ORANGE, n=26, breaks_x=[D.T_YEARS], breaks_y=[th]))
        tree_note = safe_text("escalones", size=19, color=MUTED).next_to(eq_tree, DOWN, buff=0.15)
        tree_note.align_to(eq_lin, LEFT)
        self.play(FadeIn(tree_note))
        moral = VGroup(safe_text("Ninguno gana siempre:", size=21, color=YELLOW, weight=BOLD),
                       safe_text("depende de la forma del problema", size=21, color=YELLOW,
                                 weight=BOLD)).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        moral.move_to([-4.3, -2.35, 0]).align_to(eq_lin, LEFT)
        self.play(FadeIn(moral))

    def act_regions(self) -> None:
        self.methods_map()
        self.regions()
        self.surface()
