"""Piezas de dibujo de los videos 2 y 3: paneles 2D, regiones de Voronoi,
envolventes de grupos y dendrogramas."""
from __future__ import annotations

import numpy as np
from manim import *

from sections.theme import (CLUSTER_COLOR, GRID, INK, MUTED, PANEL, centroid_mark, marker,
                            safe_text)


class Panel:
    """Rectángulo de datos → pantalla con la misma escala en ambos ejes."""

    def __init__(self, xr, yr, *, width: float, center=(0, 0, 0), height: float | None = None,
                 frame: bool = True, equal: bool = True):
        self.x0, self.x1 = xr
        self.y0, self.y1 = yr
        sx = width / (self.x1 - self.x0)
        if height is None:
            height = sx * (self.y1 - self.y0)
        sy = height / (self.y1 - self.y0)
        if equal:
            s = min(sx, sy)
            sx = sy = s
        self.sx, self.sy = sx, sy
        self.w = sx * (self.x1 - self.x0)
        self.h = sy * (self.y1 - self.y0)
        self.c = np.array(center, float)
        self.box = Rectangle(width=self.w, height=self.h, stroke_color=GRID, stroke_width=1.4,
                             fill_color=PANEL, fill_opacity=0.55).move_to(self.c)
        self.frame = frame

    def p(self, x, y=None) -> np.ndarray:
        if y is None:
            x, y = x
        cx = (self.x0 + self.x1) / 2
        cy = (self.y0 + self.y1) / 2
        return self.c + np.array([(x - cx) * self.sx, (y - cy) * self.sy, 0.0])

    def dots(self, X, labels=None, *, r: float = 0.09, opacity: float = 0.9) -> VGroup:
        g = VGroup()
        for i, xy in enumerate(X):
            lab = None if labels is None else int(labels[i])
            g.add(marker(lab, r=r, opacity=opacity).move_to(self.p(*xy)))
        return g

    def recolor(self, dots: VGroup, labels, *, r: float = 0.09) -> list:
        """Animaciones para cambiar la forma/color de cada punto según su grupo."""
        anims = []
        for d, lab in zip(dots, labels):
            new = marker(None if lab is None else int(lab), r=r).move_to(d.get_center())
            anims.append(Transform(d, new))
        return anims

    def centroids(self, C, *, r: float = 0.22) -> VGroup:
        return VGroup(*[centroid_mark(k, r=r).move_to(self.p(*c)) for k, c in enumerate(C)])

    def clip(self) -> np.ndarray:
        return np.array([[self.x0, self.y0], [self.x1, self.y0], [self.x1, self.y1],
                         [self.x0, self.y1]])


# ── Regiones de Voronoi por recorte de semiplanos (Sutherland–Hodgman) ──
def _clip(poly: np.ndarray, a: np.ndarray, b: float) -> np.ndarray:
    """Conserva la parte del polígono con a·x ≤ b."""
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        fp, fq = a @ p - b, a @ q - b
        if fp <= 0:
            out.append(p)
        if fp * fq < 0:
            t = fp / (fp - fq)
            out.append(p + t * (q - p))
    return np.array(out)


def voronoi_cells(C: np.ndarray, box: np.ndarray) -> list[np.ndarray]:
    cells = []
    for k, ck in enumerate(C):
        poly = box.copy()
        for j, cj in enumerate(C):
            if j == k or len(poly) == 0:
                continue
            a = 2 * (cj - ck)
            b = cj @ cj - ck @ ck
            poly = _clip(poly, a, b)
        cells.append(poly)
    return cells


def voronoi(panel: Panel, C: np.ndarray, *, opacity: float = 0.14) -> VGroup:
    g = VGroup()
    for k, cell in enumerate(voronoi_cells(np.asarray(C, float), panel.clip())):
        if len(cell) < 3:
            continue
        col = CLUSTER_COLOR[k % len(CLUSTER_COLOR)]
        g.add(Polygon(*[panel.p(*v) for v in cell], stroke_color=col, stroke_width=1.2,
                      stroke_opacity=0.6, fill_color=col, fill_opacity=opacity))
    return g.set_z_index(-5)


def hull(panel: Panel, P: np.ndarray, color: str, *, pad: float = 0.22,
         opacity: float = 0.12) -> VMobject:
    """Envolvente suave de un grupo de puntos (en pantalla)."""
    pts = np.array([panel.p(*p)[:2] for p in P])
    ring = []
    for p in pts:
        for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            ring.append(p + pad * np.array([np.cos(a), np.sin(a)]))
    ring = np.array(ring)
    # casco convexo (monotone chain)
    ring = ring[np.lexsort((ring[:, 1], ring[:, 0]))]

    def cross2(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in ring:
        while len(lower) >= 2 and cross2(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in ring[::-1]:
        while len(upper) >= 2 and cross2(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    h = np.array(lower[:-1] + upper[:-1])
    return Polygon(*[np.r_[q, 0] for q in h], stroke_color=color, stroke_width=2.2,
                   fill_color=color, fill_opacity=opacity).set_z_index(-2)


# ── Dendrograma ──
class Dendrogram:
    """Dendrograma dibujado a partir de la lista de fusiones de ``agglomerate``."""

    def __init__(self, merges, order, names, *, origin, width: float, height: float,
                 hmax: float, tick: float = 1.0, axis: bool = True, label_size: float = 22):
        self.merges = merges
        self.order = list(order)
        self.origin = np.array(origin, float)        # esquina inferior izquierda
        self.width, self.height, self.hmax = width, height, hmax
        n = len(order)
        self.dx = width / n
        self.xpos = {leaf: self.origin[0] + self.dx * (k + 0.5) for k, leaf in enumerate(order)}
        self.node_x = {(leaf,): self.xpos[leaf] for leaf in order}
        self.node_h = {(leaf,): 0.0 for leaf in order}
        for a, b, h, ab in merges:
            self.node_x[ab] = (self.node_x[a] + self.node_x[b]) / 2
            self.node_h[ab] = h
        self.leaves = VGroup(*[
            safe_text(names[leaf], size=label_size, color=INK).move_to(
                [self.xpos[leaf], self.origin[1] - 0.28, 0]) for leaf in order]) if names else VGroup()
        self.axis = VGroup()
        if axis:
            ax = Line(self.origin + LEFT * 0.25, self.origin + LEFT * 0.25 + UP * height,
                      color=GRID, stroke_width=2)
            ticks = VGroup()
            t = 0.0
            while t <= hmax + 1e-9:
                y = self.y(t)
                ticks.add(Line([self.origin[0] - 0.33, y, 0], [self.origin[0] - 0.17, y, 0],
                               color=GRID, stroke_width=2))
                ticks.add(safe_text(f"{t:g}", size=16, color=MUTED).move_to(
                    [self.origin[0] - 0.62, y, 0]))
                t += tick
            lab = safe_text("altura = distancia de fusión", size=17, color=MUTED).rotate(PI / 2)
            lab.move_to([self.origin[0] - 1.0, self.origin[1] + height / 2, 0])
            self.axis = VGroup(ax, ticks, lab)

    def y(self, h: float) -> float:
        return self.origin[1] + h / self.hmax * self.height

    def link(self, k: int, color: str = INK, width: float = 3) -> VMobject:
        a, b, h, ab = self.merges[k]
        xa, xb = self.node_x[a], self.node_x[b]
        ya, yb, yh = self.y(self.node_h[a]), self.y(self.node_h[b]), self.y(h)
        return VMobject(stroke_color=color, stroke_width=width).set_points_as_corners(
            [[xa, ya, 0], [xa, yh, 0], [xb, yh, 0], [xb, yb, 0]])

    def all_links(self, color: str = INK, width: float = 3) -> VGroup:
        return VGroup(*[self.link(k, color, width) for k in range(len(self.merges))])
