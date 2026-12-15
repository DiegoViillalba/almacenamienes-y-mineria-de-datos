"""Acto 10 · Agrupamiento jerárquico (video 2).

Nueve puntos; el algoritmo aglomerativo con enlace completo fusiona de abajo
arriba mientras el dendrograma crece a la derecha. Cómo leerlo (la altura,
no la cercanía horizontal), cortarlo a distintas alturas, los cuatro enlaces
con números, distintos enlaces en las lunas y la comparación final.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.data_cluster import (HIER_D, HIER_MERGES, HIER_NAMES, HIER_ORDER, HIER_X, LINK_A,
                                   LINK_B, LINK_MAX_PAIR, LINK_MIN_PAIR, LINK_VALUES, MOONS,
                                   MOONS_CUT, MOONS_MERGES, cut_labels, leaf_order)
from sections.plot import Dendrogram, Panel, hull
from sections.theme import (BLUE, CLUSTER_COLOR, GREEN, GRID, INK, MUTED, ORANGE, PINK, PURPLE,
                            RED, TEAL, YELLOW, card, centroid_mark, fmt, marker, safe_text, table,
                            tex)

HX, HY = (0, 8), (-0.2, 5.0)


class HierSection:
    def hierarchical(self) -> None:
        # ── 1 · un árbol en vez de una partición ────────────────────────
        self.beat("hier-01")
        head = self.start("Agrupamiento jerárquico", "Un árbol en vez de una partición", TEAL)
        pl = Panel(HX, HY, width=5.9, center=(-3.25, -0.55, 0))
        dots = pl.dots(HIER_X, None, r=0.11)
        names = VGroup(*[safe_text(n, size=22, color=INK, weight=BOLD).next_to(d, UR, buff=0.02)
                         for n, d in zip(HIER_NAMES, dots)])
        self.play(FadeIn(pl.box), LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.08),
                  FadeIn(names))
        dg = Dendrogram(HIER_MERGES, HIER_ORDER, HIER_NAMES, origin=(1.55, -2.55, 0), width=4.9,
                        height=3.9, hmax=7.0, tick=1.0)
        self.play(FadeIn(dg.axis), FadeIn(dg.leaves))
        idea = safe_text("cada hoja es un caso", size=20, color=MUTED).next_to(dg.leaves, DOWN,
                                                                               buff=0.2)
        self.play(FadeIn(idea))

        # ── 2 · fusionar a los más cercanos (primeras cuatro) ───────────
        self.beat("hier-02")
        head = self.swap_heading(head, "Algoritmo aglomerativo",
                                 "Fusionar el par de grupos más cercano", TEAL)
        algo = VGroup(
            safe_text("1. Cada caso empieza como su propio grupo", size=20, color=INK),
            safe_text("2. Fusionar los dos grupos más cercanos", size=20, color=INK),
            safe_text("3. Altura de la unión = su distancia", size=20, color=INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).next_to(pl.box, UP, buff=0.1).align_to(pl.box, LEFT)
        self.play(FadeOut(idea), FadeIn(algo))
        hulls = {}
        links = VGroup()
        self.hier_parts = (pl, dots, names, dg, links)

        def do_merge(k: int, rt: float) -> None:
            a, b, h, ab = HIER_MERGES[k]
            sub = HIER_D[np.ix_(a, b)]
            i, j = np.unravel_index(sub.argmax(), sub.shape)
            pi, pj = a[i], b[j]
            seg = DashedLine(pl.p(*HIER_X[pi]), pl.p(*HIER_X[pj]), color=YELLOW, stroke_width=3,
                             dash_length=0.08)
            hv = safe_text(f"{h:.2f}", size=20, color=YELLOW, weight=BOLD).next_to(
                seg.get_center(), UP, buff=0.05)
            self.play(Create(seg), FadeIn(hv), run_time=0.5 * rt)
            new_h = hull(pl, HIER_X[list(ab)], TEAL, pad=0.2, opacity=0.08)
            olds = [hulls.pop(g) for g in (a, b) if g in hulls]
            lk = dg.link(k, TEAL)
            hl = DashedLine([dg.origin[0] - 0.25, dg.y(h), 0], [dg.node_x[ab], dg.y(h), 0],
                            color=YELLOW, stroke_width=1.5, dash_length=0.06)
            anims = [Create(lk), Create(hl)]
            anims += [FadeOut(o) for o in olds] + [FadeIn(new_h)]
            self.play(*anims, run_time=0.8 * rt)
            self.play(FadeOut(seg), FadeOut(hv), FadeOut(hl), lk.animate.set_color(INK),
                      run_time=0.4 * rt)
            hulls[ab] = new_h
            links.add(lk)

        for k in range(4):
            do_merge(k, 1.0)

        # ── 3 · hasta la raíz ───────────────────────────────────────────
        self.beat("hier-03")
        head = self.swap_heading(head, "Enlace completo",
                                 "Distancia entre grupos = su par más lejano", TEAL)
        for k in range(4, len(HIER_MERGES)):
            do_merge(k, 0.8)
        root = safe_text("raíz: todos en un grupo", size=20, color=MUTED).next_to(
            dg.link(len(HIER_MERGES) - 1), UP, buff=0.1)
        self.play(FadeIn(root), *[FadeOut(h) for h in hulls.values()])
        hulls.clear()

        # ── 4 · cómo leer el dendrograma ────────────────────────────────
        self.beat("hier-04")
        head = self.swap_heading(head, "Cómo leerlo", "La altura mide; el orden horizontal no", RED)
        self.play(FadeOut(algo), FadeOut(root))
        pos = {leaf: k for k, leaf in enumerate(HIER_ORDER)}
        a, b = HIER_ORDER[3], HIER_ORDER[4]          # vecinos en el dibujo
        boxes = VGroup(*[SurroundingRectangle(dg.leaves[pos[x]], color=RED, buff=0.08)
                         for x in (a, b)])
        h_root = HIER_MERGES[-1][2]
        rl = DashedLine([dg.origin[0] - 0.25, dg.y(h_root), 0],
                        [dg.origin[0] + dg.width, dg.y(h_root), 0], color=RED, stroke_width=2)
        self.play(Create(boxes))
        msg = safe_text(f"{HIER_NAMES[a]} y {HIER_NAMES[b]}: juntos en el dibujo,", size=20,
                        color=RED).move_to([4.0, 2.2, 0])
        msg2 = safe_text(f"pero se unen hasta la raíz ({h_root:.2f})", size=20, color=RED
                         ).next_to(msg, DOWN, buff=0.08)
        rings = VGroup(*[Circle(radius=0.22, color=RED, stroke_width=3).move_to(dots[x])
                         for x in (a, b)])
        self.play(Create(rl), FadeIn(msg), FadeIn(msg2), Create(rings))
        # girar un subárbol: el árbol es el mismo
        self.wait(0.4)
        swapped = list(HIER_MERGES)
        aa, bb, hh, ab = swapped[-2]
        swapped[-2] = (bb, aa, hh, ab)
        dg2 = Dendrogram(swapped, leaf_order(swapped), HIER_NAMES, origin=dg.origin, width=dg.width,
                         height=dg.height, hmax=dg.hmax, axis=False)
        self.play(FadeOut(boxes), FadeOut(rl),
                  *[l.animate.become(dg2.link(k, INK)) for k, l in enumerate(links)],
                  *[dg.leaves[pos[x]].animate.move_to(dg2.leaves[k]) for k, x in
                    enumerate(dg2.order)], run_time=1.6)
        same = safe_text("girar una rama no cambia el árbol", size=20, color=GREEN
                         ).next_to(pl.box, DOWN, buff=0.18)
        self.play(FadeIn(same))
        self.play(*[l.animate.become(dg.link(k, INK)) for k, l in enumerate(links)],
                  *[dg.leaves[pos[x]].animate.move_to(
                      [dg.xpos[x], dg.origin[1] - 0.28, 0]) for x in HIER_ORDER], run_time=1.2)

        # ── 5 · cortar el árbol ─────────────────────────────────────────
        self.beat("hier-05")
        head = self.swap_heading(head, "Obtener grupos", "Un corte horizontal = una partición", YELLOW)
        self.play(FadeOut(msg), FadeOut(msg2), FadeOut(same), FadeOut(rings))
        cut = ValueTracker(6.6)
        line = always_redraw(lambda: DashedLine(
            [dg.origin[0] - 0.25, dg.y(cut.get_value()), 0],
            [dg.origin[0] + dg.width + 0.1, dg.y(cut.get_value()), 0], color=YELLOW, stroke_width=3))
        lab_k = safe_text("$K$ = 1", size=28, color=YELLOW, weight=BOLD).move_to([4.0, 1.95, 0])
        self.play(Create(line), FadeIn(lab_k))
        for hcut in (5.0, 3.2, 2.7, 1.15):
            lab = cut_labels(HIER_MERGES, len(HIER_X), hcut)
            K = int(lab.max()) + 1
            self.play(cut.animate.set_value(hcut), run_time=1.0)
            self.play(*pl.recolor(dots, lab, r=0.11),
                      *[dg.leaves[pos[i]].animate.set_color(CLUSTER_COLOR[int(lab[i])])
                        for i in range(len(HIER_X))],
                      Transform(lab_k, safe_text(f"$K$ = {K}", size=28, color=YELLOW, weight=BOLD
                                                 ).move_to(lab_k)), run_time=0.8)
            self.wait(0.3)
        line.clear_updaters()
        note = safe_text("un solo árbol da todos los $K$: no hay que fijarlo antes", size=21,
                         color=GREEN).next_to(pl.box, DOWN, buff=0.18)
        self.play(FadeIn(note))

        # ── 6 · cuatro enlaces ──────────────────────────────────────────
        self.beat("hier-06")
        head = self.swap_heading(head, "Distancia entre grupos", "Cuatro maneras de enlazar",
                                 PURPLE)
        self.clear_except(head)
        specs = [("completo", "par más lejano", RED), ("simple", "par más cercano", GREEN),
                 ("promedio", "promedio de los 9 pares", BLUE),
                 ("centroide", "entre medias", ORANGE)]
        panels = VGroup()
        for k, (name, desc, col) in enumerate(specs):
            pk = Panel((0.3, 4.6), (-0.4, 4.9), width=2.75, center=(-4.95 + 3.3 * k, -0.15, 0))
            ga = VGroup(*[marker(0, r=0.09).move_to(pk.p(*x)) for x in LINK_A])
            gb = VGroup(*[marker(2, r=0.09).move_to(pk.p(*x)) for x in LINK_B])
            ha = hull(pk, LINK_A, BLUE, pad=0.18, opacity=0.06)
            hb = hull(pk, LINK_B, GREEN, pad=0.18, opacity=0.06)
            extra = VGroup()
            if name == "completo":
                i, j = LINK_MAX_PAIR
                extra.add(DashedLine(pk.p(*LINK_A[i]), pk.p(*LINK_B[j]), color=col, stroke_width=3))
            elif name == "simple":
                i, j = LINK_MIN_PAIR
                extra.add(DashedLine(pk.p(*LINK_A[i]), pk.p(*LINK_B[j]), color=col, stroke_width=3))
            elif name == "promedio":
                for a in LINK_A:
                    for b in LINK_B:
                        extra.add(Line(pk.p(*a), pk.p(*b), color=col, stroke_width=1.2,
                                       stroke_opacity=0.7))
            else:
                ma, mb = LINK_A.mean(0), LINK_B.mean(0)
                extra.add(DashedLine(pk.p(*ma), pk.p(*mb), color=col, stroke_width=3))
                extra.add(centroid_mark(0, r=0.13).move_to(pk.p(*ma)),
                          centroid_mark(2, r=0.13).move_to(pk.p(*mb)))
            ttl = safe_text(name, size=24, color=col, weight=BOLD).next_to(pk.box, UP, buff=0.12)
            ds = safe_text(desc, size=17, color=MUTED).next_to(pk.box, DOWN, buff=0.12)
            val = safe_text(f"{LINK_VALUES[name]:.2f}", size=28, color=col, weight=BOLD
                            ).next_to(ds, DOWN, buff=0.12)
            panels.add(VGroup(pk.box, ha, hb, ga, gb, extra, ttl, ds, val))
        for p in panels:
            self.play(FadeIn(p, shift=UP * 0.1), run_time=0.7)
        note = safe_text("simple ≤ promedio ≤ completo, siempre", size=21, color=YELLOW
                         ).move_to([0, -3.15, 0])
        self.play(FadeIn(note))

        # ── 7 · distintos enlaces, distintos grupos ─────────────────────
        self.beat("hier-07")
        head = self.swap_heading(head, "El enlace importa", "Las lunas con dos enlaces", PURPLE)
        self.clear_except(head)
        for k, (lk, name, col) in enumerate([("single", "enlace simple", GREEN),
                                             ("complete", "enlace completo", RED)]):
            cx = -3.3 + 6.6 * k
            pk = Panel((-1.3, 2.3), (-0.9, 1.4), width=4.4, center=(cx, 0.6, 0))
            lab = MOONS_CUT[lk]
            ds = pk.dots(MOONS, None, r=0.065)
            merges = MOONS_MERGES[lk]
            hm = merges[-1][2]
            d = Dendrogram(merges, leaf_order(merges), None, origin=(cx - 2.2, -2.85, 0), width=4.4,
                           height=1.3, hmax=hm * 1.05, axis=False)
            links = d.all_links(color=MUTED, width=1.3)
            ttl = safe_text(name, size=24, color=col, weight=BOLD).next_to(pk.box, UP, buff=0.1)
            truth = np.repeat([0, 1], 22)
            acc = max((lab == truth).mean(), (lab != truth).mean())
            res = safe_text(f"corte en 2: {acc * 100:.0f} % correcto", size=20, color=col
                            ).next_to(pk.box, DOWN, buff=0.1)
            self.play(FadeIn(pk.box), FadeIn(ds), FadeIn(ttl), Create(links), run_time=1.0)
            cutl = DashedLine([cx - 2.25, d.y(merges[-2][2] + 0.5 * (hm - merges[-2][2])), 0],
                              [cx + 2.25, d.y(merges[-2][2] + 0.5 * (hm - merges[-2][2])), 0],
                              color=YELLOW, stroke_width=2)
            self.play(Create(cutl), *pk.recolor(ds, lab, r=0.065), FadeIn(res), run_time=1.0)
        msg = safe_text("simple sigue cadenas; completo prefiere grupos compactos", size=21,
                        color=YELLOW).move_to([0, -3.18, 0])
        self.play(FadeIn(msg))

        # ── 8 · comparación ─────────────────────────────────────────────
        self.beat("hier-08")
        head = self.swap_heading(head, "Comparación", "¿Cuál usar?", GREEN)
        self.clear_except(head)
        rows = [["", "k-medias", "jerárquico", "mezclas (GMM)"],
                ["¿$K$ antes?", "sí", "no: se corta después", "sí"],
                ["forma de grupos", "redondos", "según el enlace", "elipses"],
                ["distancia", "euclidiana²", "cualquier matriz", "verosimilitud"],
                ["asignación", "dura", "dura", "suave"],
                ["costo", "rápido, $O(nKp)$", "$O(n^2)$ memoria", "medio"]]
        t = table(rows, col_widths=[2.6, 2.6, 3.4, 3.0], size=22, row_h=0.62,
                  colors=[[MUTED, INK, INK, INK]] * 5).move_to([0, -0.1, 0])
        self.play(FadeIn(t[0]), Create(t[-1]))
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.08) for r in t[1:-1]], lag_ratio=0.2))
        tip = safe_text("En los tres: la distancia y la escala se deciden antes (video 1)",
                        size=22, color=YELLOW, weight=BOLD).move_to([0, -2.95, 0])
        self.play(FadeIn(tip))
