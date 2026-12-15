"""Piezas propias de esta clase: plano con escalas libres, diagrama de árbol y
mapa de color del salario."""
from __future__ import annotations

import numpy as np
from manim import *

from sections.data import Node, STATS, leaves
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, YELLOW, marker,
                            safe_text)

LOW, HIGH = "#6E8FCB", "#F4DC8E"      # salario bajo → alto (más claro = mejor pagado)
SAL_RANGE = (4.9, 7.0)


def salary_color(v: float) -> ManimColor:
    t = float(np.clip((v - SAL_RANGE[0]) / (SAL_RANGE[1] - SAL_RANGE[0]), 0, 1))
    return interpolate_color(ManimColor(LOW), ManimColor(HIGH), t)


def salary_bar(width=2.6, height=0.18) -> VGroup:
    n = 24
    cells = VGroup(*[Rectangle(width=width / n, height=height, stroke_width=0, fill_opacity=1,
                               fill_color=salary_color(SAL_RANGE[0] + (k + 0.5) / n *
                                                       (SAL_RANGE[1] - SAL_RANGE[0])))
                     for k in range(n)]).arrange(RIGHT, buff=0)
    lo = safe_text("bajo", size=15, color=MUTED).next_to(cells, LEFT, buff=0.1)
    hi = safe_text("alto", size=15, color=MUTED).next_to(cells, RIGHT, buff=0.1)
    cap = safe_text("log salario", size=15, color=MUTED).next_to(cells, UP, buff=0.08)
    return VGroup(cells, lo, hi, cap)


class Field(VGroup):
    """Plano de datos con escalas independientes en x y en y."""

    def __init__(self, x_range, y_range, *, width=6.0, height=4.6, center=(-3.0, -0.4, 0),
                 xlabel="años", ylabel="hits", xticks=(), yticks=(), frame=True):
        super().__init__()
        self.xr, self.yr = tuple(x_range), tuple(y_range)
        self.width, self.height = width, height
        self.center_pt = np.array(center, float)
        if frame:
            self.box = Rectangle(width=width, height=height, stroke_color=GRID,
                                 stroke_width=2).move_to(center)
            self.add(self.box)
        self.labels = VGroup()
        for v in xticks:
            self.labels.add(safe_text(f"{v:g}", size=14, color=MUTED).next_to(
                self.p(v, self.yr[0]), DOWN, buff=0.08))
        for v in yticks:
            self.labels.add(safe_text(f"{v:g}", size=14, color=MUTED).next_to(
                self.p(self.xr[0], v), LEFT, buff=0.08))
        if xlabel:
            self.labels.add(safe_text(xlabel, size=18, color=MUTED).next_to(
                self.p((self.xr[0] + self.xr[1]) / 2, self.yr[0]), DOWN, buff=0.34))
        if ylabel:
            self.labels.add(safe_text(ylabel, size=18, color=MUTED).rotate(PI / 2).next_to(
                self.p(self.xr[0], (self.yr[0] + self.yr[1]) / 2), LEFT, buff=0.42))
        self.add(self.labels)

    def p(self, x, y):
        (x0, x1), (y0, y1) = self.xr, self.yr
        return self.center_pt + np.array([((x - x0) / (x1 - x0) - 0.5) * self.width,
                                          ((y - y0) / (y1 - y0) - 0.5) * self.height, 0])

    def rect(self, x0, x1, y0, y1, color, opacity=0.25, stroke=0.0) -> Rectangle:
        a, b = self.p(x0, y0), self.p(x1, y1)
        return Rectangle(width=abs(b[0] - a[0]), height=abs(b[1] - a[1]), stroke_width=stroke,
                         stroke_color=color, fill_color=color, fill_opacity=opacity
                         ).move_to((a + b) / 2)

    def vline(self, x, y0=None, y1=None, color=YELLOW, width=4) -> Line:
        y0 = self.yr[0] if y0 is None else y0
        y1 = self.yr[1] if y1 is None else y1
        return Line(self.p(x, y0), self.p(x, y1), color=color, stroke_width=width)

    def hline(self, y, x0=None, x1=None, color=YELLOW, width=4) -> Line:
        x0 = self.xr[0] if x0 is None else x0
        x1 = self.xr[1] if x1 is None else x1
        return Line(self.p(x0, y), self.p(x1, y), color=color, stroke_width=width)

    def salary_dots(self, X, y, r=0.09) -> VGroup:
        g = VGroup()
        for (a, h), v in zip(X, y):
            d = Dot(self.p(a, h), radius=r, color=salary_color(v))
            d.set_stroke(BLACK, 1.0, 0.6)
            d.data = (a, h, v)
            g.add(d)
        return g.set_z_index(10)

    def class_dots(self, X, y, r=0.07) -> VGroup:
        g = VGroup()
        for (a, b), c in zip(X, y):
            m = marker(1 if c > 0.5 else -1, r=r).move_to(self.p(a, b))
            g.add(m)
        return g


# ---------------------------------------------------------------------------
# Diagrama de árbol
# ---------------------------------------------------------------------------
def question(node: Node, names=("años", "hits")) -> str:
    name = names[node.feature] if node.feature < len(names) else STATS[node.feature]
    return f"{name} ≤ {node.threshold:g}"


class TreeView(VGroup):
    """Diagrama de un ``Node``: preguntas en los nodos internos, valores en las hojas.

    ``self.items[id(node)]`` da el grupo de cada nodo y ``self.edges[id(child)]`` la
    arista que llega a él, para animar el crecimiento o resaltar un recorrido.
    """

    def __init__(self, root: Node, *, width=5.0, height=3.4, top=(3.4, 1.6, 0), labels=True,
                 names=("años", "hits"), size=18, leaf_fmt="{:.2f}", leaf_color=None,
                 dot_r=0.06):
        super().__init__()
        self.root = root
        lv = leaves(root)
        depth = max(l.depth for l in lv) - root.depth
        xs = {id(l): k for k, l in enumerate(lv)}
        n = max(len(lv) - 1, 1)
        top = np.array(top, float)
        dy = height / max(depth, 1)
        self.pos = {}

        def place(node):
            if node.is_leaf:
                x = xs[id(node)] / n - 0.5 if len(lv) > 1 else 0.0
            else:
                x = (place(node.left) + place(node.right)) / 2
            self.pos[id(node)] = top + np.array([x * width, -(node.depth - root.depth) * dy, 0])
            return x

        place(root)
        self.items, self.edges = {}, {}
        self.edge_group, self.node_group = VGroup(), VGroup()

        def build(node):
            p = self.pos[id(node)]
            if labels:
                if node.is_leaf:
                    col = leaf_color(node) if leaf_color else salary_color(node.value)
                    txt = safe_text(leaf_fmt.format(node.value), size=size, color=col,
                                    weight=BOLD)
                    box = RoundedRectangle(corner_radius=0.1, width=txt.width + 0.3,
                                           height=txt.height + 0.22, stroke_color=col,
                                           stroke_width=2, fill_color=PANEL, fill_opacity=1)
                else:
                    txt = safe_text(question(node, names), size=size, color=INK)
                    box = RoundedRectangle(corner_radius=0.16, width=txt.width + 0.34,
                                           height=txt.height + 0.24, stroke_color=GREEN,
                                           stroke_width=2, fill_color=PANEL, fill_opacity=1)
                item = VGroup(box, txt.move_to(box)).move_to(p)
            else:
                col = (leaf_color(node) if leaf_color else salary_color(node.value)) \
                    if node.is_leaf else GREEN
                item = Dot(p, radius=dot_r, color=col)
            item.set_z_index(5)
            self.items[id(node)] = item
            self.node_group.add(item)
            if not node.is_leaf:
                for ch in (node.left, node.right):
                    e = Line(p, self.pos[id(ch)], color=GRID, stroke_width=2 if labels else 1.4)
                    self.edges[id(ch)] = e
                    self.edge_group.add(e)
                    build(ch)

        build(root)
        self.add(self.edge_group, self.node_group)

    def path_to(self, x) -> list[Node]:
        node, out = self.root, [self.root]
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right
            out.append(node)
        return out

    def levels(self) -> list[list[Node]]:
        out, frontier = [], [self.root]
        while frontier:
            out.append(frontier)
            frontier = [c for n in frontier if not n.is_leaf for c in (n.left, n.right)]
        return out


def yes_no(edge: Line, side: str, size=15) -> VMobject:
    t = safe_text("sí" if side == "L" else "no", size=size, color=MUTED)
    d = UL if side == "L" else UR
    return t.next_to(edge.get_center(), d, buff=0.04)
