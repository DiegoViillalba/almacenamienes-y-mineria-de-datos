"""Ejes, puntos y elipses reutilizables para la clase de anomalías."""
from __future__ import annotations

import numpy as np
from manim import *

from sections.theme import BLUE, GREEN, GRID, INK, MUTED, RED, safe_text

NORMAL, ANOM, QUERY, OK = "n", "a", "q", "ok"


def pt(kind: str = NORMAL, r: float = 0.11) -> VMobject:
    """Círculo azul (normal), rombo rojo (anomalía), rombo crema (consulta)."""
    if kind == NORMAL:
        m = Circle(radius=r).set_stroke(BLUE, 2.5).set_fill(BLUE, 0.9)
    elif kind == OK:
        m = Circle(radius=r).set_stroke(GREEN, 2.5).set_fill(GREEN, 0.9)
    else:
        col = RED if kind == ANOM else INK
        m = Square(side_length=2 * r * 0.92).rotate(PI / 4)
        m.set_stroke(col, 2.5).set_fill(col, 0.9)
    return m.set_z_index(20)


class Chart(VGroup):
    """Ejes con rango libre, marcas con números LaTeX y etiquetas de ejes."""

    def __init__(self, x_range, y_range, *, width: float, height: float, center=ORIGIN,
                 xlabel: str | None = None, ylabel: str | None = None,
                 xticks=None, yticks=None, tick_size: float = 15, label_size: float = 19,
                 x_axis: bool = True, y_axis: bool = True):
        super().__init__()
        self.xr, self.yr = tuple(x_range), tuple(y_range)
        self.axes = Axes(x_range=[*self.xr, 1], y_range=[*self.yr, 1], x_length=width,
                         y_length=height, tips=False,
                         axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False})
        if not x_axis:
            self.axes.x_axis.set_opacity(0)
        if not y_axis:
            self.axes.y_axis.set_opacity(0)
        self.axes.move_to(center)
        self.add(self.axes)
        self.ticks = VGroup()
        for v in xticks or []:
            lab = safe_text(f"{v:g}", size=tick_size, color=MUTED)
            self.ticks.add(lab.next_to(self.p(v, self.yr[0]), DOWN, buff=0.09))
        for v in yticks or []:
            lab = safe_text(f"{v:g}", size=tick_size, color=MUTED)
            self.ticks.add(lab.next_to(self.p(self.xr[0], v), LEFT, buff=0.09))
        self.add(self.ticks)
        self.labels = VGroup()
        if xlabel:
            xl = safe_text(xlabel, size=label_size, color=MUTED)
            xl.next_to(self.axes.x_axis, DOWN, buff=0.42).align_to(self.axes, RIGHT)
            self.labels.add(xl)
        if ylabel:
            yl = safe_text(ylabel, size=label_size, color=MUTED)
            yl.next_to(self.axes, UP, buff=0.12).align_to(self.axes, LEFT)
            self.labels.add(yl)
        self.add(self.labels)

    def p(self, x: float, y: float):
        return self.axes.c2p(x, y)

    def dots(self, xy, kinds=None, r: float = 0.11) -> VGroup:
        kinds = kinds or [NORMAL] * len(xy)
        return VGroup(*[pt(k, r).move_to(self.p(x, y)) for (x, y), k in zip(xy, kinds)])

    def ellipse(self, mu, S, radius: float, color: str = INK, width: float = 3,
                n: int = 120) -> VMobject:
        """Contorno {x : d_M(x) = radius} con media ``mu`` y covarianza ``S``."""
        L = np.linalg.cholesky(np.asarray(S, float))
        n = max(n, 360)
        t = np.linspace(0, 2 * np.pi, n)
        pts = (np.asarray(mu, float)[:, None] + radius * L @ np.vstack([np.cos(t), np.sin(t)])).T
        inside = ((pts[:, 0] >= self.xr[0]) & (pts[:, 0] <= self.xr[1])
                  & (pts[:, 1] >= self.yr[0]) & (pts[:, 1] <= self.yr[1]))
        curve = VMobject()
        if inside.all():
            curve.set_points_as_corners([self.p(x, y) for x, y in pts])
        else:
            # Recorta al rectángulo de los ejes: un subtrazo por cada tramo interior.
            k = int(np.argmin(inside))
            pts, inside = np.roll(pts, -k, axis=0), np.roll(inside, -k)
            runs, cur = [], []
            for q, ok in zip(pts, inside):
                if ok:
                    cur.append(q)
                elif cur:
                    runs.append(cur)
                    cur = []
            if cur:
                runs.append(cur)
            first = True
            for run in runs:
                if len(run) < 2:
                    continue
                ps = [self.p(x, y) for x, y in run]
                if first:
                    curve.set_points_as_corners(ps)
                    first = False
                else:
                    curve.start_new_path(ps[0])
                    curve.add_points_as_corners(ps[1:])
        return curve.set_stroke(color, width).set_fill(opacity=0)

    def hline(self, y: float, color=INK, width=2.5, dashed=True) -> VMobject:
        cls = DashedLine if dashed else Line
        return cls(self.p(self.xr[0], y), self.p(self.xr[1], y), color=color, stroke_width=width)

    def vline(self, x: float, color=INK, width=2.5, dashed=True, y0=None, y1=None) -> VMobject:
        cls = DashedLine if dashed else Line
        return cls(self.p(x, self.yr[0] if y0 is None else y0),
                   self.p(x, self.yr[1] if y1 is None else y1), color=color, stroke_width=width)

    def band(self, y0: float, y1: float, color=GREEN, opacity=0.12) -> Polygon:
        return Polygon(self.p(self.xr[0], y0), self.p(self.xr[1], y0), self.p(self.xr[1], y1),
                       self.p(self.xr[0], y1), stroke_width=0, fill_color=color,
                       fill_opacity=opacity).set_z_index(-5)

    def polyline(self, xs, ys, color=BLUE, width=3) -> VMobject:
        return VMobject().set_points_as_corners([self.p(x, y) for x, y in zip(xs, ys)]
                                                ).set_stroke(color, width)


def number_line(lo: float, hi: float, *, length: float, center=ORIGIN, ticks=None,
                tick_size: float = 16) -> VGroup:
    ax = NumberLine(x_range=[lo, hi, 1], length=length, color=GRID, stroke_width=2.5,
                    include_ticks=False).move_to(center)
    labs = VGroup()
    for v in ticks or []:
        labs.add(safe_text(f"{v:g}", size=tick_size, color=MUTED).next_to(ax.n2p(v), DOWN,
                                                                          buff=0.22))
    g = VGroup(ax, labs)
    g.ax = ax
    return g
