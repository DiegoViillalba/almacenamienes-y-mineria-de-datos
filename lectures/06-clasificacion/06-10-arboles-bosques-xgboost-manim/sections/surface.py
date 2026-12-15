"""Escenario 3D (proyección ortográfica con azimut y elevación) para superficies.

Tres tipos de superficie, todas ordenadas con el algoritmo del pintor sobre la
proyección ``View3D`` que comparte la clase de clasificadores lineales:

- ``steps``: función constante por regiones (un árbol, el promedio de muchos
  árboles, la suma de un boosting). Se dibuja como un campo de alturas con
  paredes verticales y aristas nítidas donde la altura cambia;
- ``mesh``: superficie suave z = f(x, y) (varianza de un promedio, bisagras de
  MARS, objetivo cuadrático de XGBoost);
- ``simplex``: superficie sobre el triángulo de probabilidades de tres clases.

Para animar la cámara se usa una malla más gruesa (``n`` menor) y para el
fotograma estable la malla fina.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.plane import View3D
from sections.theme import GRID, INK, MUTED, PANEL, safe_text, tex

DEEP = "#1B2628"
LIGHT = np.array([-0.35, -0.55, 0.76])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def shade(base: str, t: float, light: float) -> ManimColor:
    """Color de una cara: mezcla fondo→color según la altura t y la luz."""
    t = float(np.clip((0.18 + 0.82 * t) * light, 0.0, 1.0))
    return interpolate_color(ManimColor(DEEP), ManimColor(base), t)


class Stage3D:
    """Caja de datos ``xr × yr × zr`` dibujada en un rectángulo ``wx × wy × zh``."""

    def __init__(self, xr, yr, zr, *, origin=(0, 0, 0), scale: float = 1.0,
                 wx: float = 4.6, wy: float = 4.6, zh: float = 2.4):
        self.xr, self.yr, self.zr = tuple(xr), tuple(yr), tuple(zr)
        self.view = View3D(origin=origin, scale=scale)
        self.wx, self.wy, self.zh = wx, wy, zh

    # ------------------------------------------------------------ geometría
    def w(self, x, y, z):
        (x0, x1), (y0, y1), (z0, z1) = self.xr, self.yr, self.zr
        return ((x - x0) / (x1 - x0) - 0.5) * self.wx, ((y - y0) / (y1 - y0) - 0.5) * self.wy, \
            (z - z0) / (z1 - z0) * self.zh

    def p(self, x, y, z, az, el):
        return self.view(*self.w(x, y, z), az, el)

    def depth_v(self, x, y, az):
        X, Y, _ = self.w(x, y, self.zr[0])
        return X * np.sin(az) + Y * np.cos(az)          # mayor v = más lejos

    def tz(self, z) -> float:
        return float(np.clip((z - self.zr[0]) / (self.zr[1] - self.zr[0]), 0, 1))

    # ------------------------------------------------------------ marco
    def floor(self, az, el, opacity: float = 0.55, grid: int = 0) -> VGroup:
        (x0, x1), (y0, y1), z0 = self.xr, self.yr, self.zr[0]
        g = VGroup(Polygon(*[self.p(x, y, z0, az, el) for x, y in
                             [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]],
                           stroke_color=GRID, stroke_width=1.6, fill_color=PANEL,
                           fill_opacity=opacity))
        for k in range(1, grid):
            xa = x0 + (x1 - x0) * k / grid
            ya = y0 + (y1 - y0) * k / grid
            g.add(Line(self.p(xa, y0, z0, az, el), self.p(xa, y1, z0, az, el), color=GRID,
                       stroke_width=0.8, stroke_opacity=0.5))
            g.add(Line(self.p(x0, ya, z0, az, el), self.p(x1, ya, z0, az, el), color=GRID,
                       stroke_width=0.8, stroke_opacity=0.5))
        return g

    def axes(self, az, el, xlabel: str, ylabel: str, zlabel: str, *, xticks=(), yticks=(),
             zticks=(), size: float = 20) -> VGroup:
        """Etiquetas de los tres ejes. Los ticks son listas de (valor, texto)."""
        (x0, x1), (y0, y1), (z0, z1) = self.xr, self.yr, self.zr
        out = VGroup()
        c = self.p((x0 + x1) / 2, (y0 + y1) / 2, z0, az, el)

        def push(p, d=0.32):
            v = p - c
            n = np.linalg.norm(v)
            return p + (v / n * d if n > 1e-6 else 0)

        # Bordes delanteros: los de menor profundidad v
        front_y = y0 if self.depth_v((x0 + x1) / 2, y0, az) < self.depth_v((x0 + x1) / 2, y1, az) \
            else y1
        front_x = x0 if self.depth_v(x0, (y0 + y1) / 2, az) < self.depth_v(x1, (y0 + y1) / 2, az) \
            else x1
        out.add(safe_text(xlabel, size=size, color=MUTED).move_to(
            push(self.p((x0 + x1) / 2, front_y, z0, az, el), 0.55)))
        out.add(safe_text(ylabel, size=size, color=MUTED).move_to(
            push(self.p(front_x, (y0 + y1) / 2, z0, az, el), 0.6)))
        for v, t in xticks:
            out.add(safe_text(t, size=size - 6, color=MUTED).move_to(
                push(self.p(v, front_y, z0, az, el), 0.22)))
        for v, t in yticks:
            out.add(safe_text(t, size=size - 6, color=MUTED).move_to(
                push(self.p(front_x, v, z0, az, el), 0.25)))
        # Eje vertical en la esquina trasera más a la izquierda en pantalla
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        bx, by = min(corners, key=lambda q: self.p(q[0], q[1], z0, az, el)[0])
        bot, top = self.p(bx, by, z0, az, el), self.p(bx, by, z1, az, el)
        out.add(Arrow(bot, top + UP * 0.15, buff=0, color=MUTED, stroke_width=2.4,
                      max_tip_length_to_length_ratio=0.08))
        out.add(safe_text(zlabel, size=size, color=MUTED).next_to(top, UP, buff=0.18))
        for v, t in zticks:
            q = self.p(bx, by, v, az, el)
            out.add(Line(q, q + LEFT * 0.1, color=MUTED, stroke_width=2))
            out.add(safe_text(t, size=size - 6, color=MUTED).next_to(q, LEFT, buff=0.14))
        return out

    # ------------------------------------------------------------ escalones
    def steps(self, f, az, el, color, *, n: int = 36, breaks_x=(), breaks_y=(),
              lift: float = 1.0, opacity: float = 1.0, edges: bool = True,
              edge_color: str = INK, walls: bool = True) -> VGroup:
        """Campo de alturas de ``f(X, Y)`` (vectorizada) con paredes verticales.

        ``breaks_*`` añade a la rejilla los umbrales exactos del árbol, para que
        las aristas de cada escalón queden donde deben.
        """
        (x0, x1), (y0, y1), z0 = self.xr, self.yr, self.zr[0]
        xs = np.unique(np.concatenate([np.linspace(x0, x1, n + 1), np.asarray(breaks_x, float)]))
        ys = np.unique(np.concatenate([np.linspace(y0, y1, n + 1), np.asarray(breaks_y, float)]))
        xs = xs[(xs >= x0) & (xs <= x1)]
        ys = ys[(ys >= y0) & (ys <= y1)]
        cx, cy = (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2
        CX, CY = np.meshgrid(cx, cy, indexing="ij")
        Z = np.asarray(f(CX.ravel(), CY.ravel()), float).reshape(CX.shape)
        Z = z0 + lift * (Z - z0)
        nx, ny = Z.shape
        sa, ca = np.sin(az), np.cos(az)
        order = sorted(((i, j) for i in range(nx) for j in range(ny)),
                       key=lambda ij: -(cx[ij[0]] - x0) / (x1 - x0) * self.wx * sa
                       - (cy[ij[1]] - y0) / (y1 - y0) * self.wy * ca)
        # caras frontales: normal (±x, ±y) con componente v negativa
        sides = []
        if sa > 0:
            sides.append((-1, 0))
        elif sa < 0:
            sides.append((1, 0))
        if ca > 0:
            sides.append((0, -1))
        elif ca < 0:
            sides.append((0, 1))
        g = VGroup()
        P = lambda x, y, z: self.p(x, y, z, az, el)
        for i, j in order:
            z = Z[i, j]
            xa, xb, ya, yb = xs[i], xs[i + 1], ys[j], ys[j + 1]
            t = self.tz(z)
            for di, dj in (sides if walls else ()):
                ii, jj = i + di, j + dj
                zn = Z[ii, jj] if 0 <= ii < nx and 0 <= jj < ny else z0
                if z <= zn + 1e-9:
                    continue
                if di:
                    xe = xa if di < 0 else xb
                    quad = [(xe, ya, zn), (xe, yb, zn), (xe, yb, z), (xe, ya, z)]
                    lt = 0.62
                else:
                    ye = ya if dj < 0 else yb
                    quad = [(xa, ye, zn), (xb, ye, zn), (xb, ye, z), (xa, ye, z)]
                    lt = 0.82
                col = shade(color, t, lt)
                g.add(Polygon(*[P(*q) for q in quad], stroke_color=col, stroke_width=0.5,
                              stroke_opacity=opacity, fill_color=col, fill_opacity=opacity))
            col = shade(color, t, 1.0)
            g.add(Polygon(P(xa, ya, z), P(xb, ya, z), P(xb, yb, z), P(xa, yb, z),
                          stroke_color=col, stroke_width=0.5, stroke_opacity=opacity,
                          fill_color=col, fill_opacity=opacity))
            if edges:
                for di, dj, a, b in ((1, 0, (xb, ya), (xb, yb)), (-1, 0, (xa, ya), (xa, yb)),
                                     (0, 1, (xa, yb), (xb, yb)), (0, -1, (xa, ya), (xb, ya))):
                    ii, jj = i + di, j + dj
                    zn = Z[ii, jj] if 0 <= ii < nx and 0 <= jj < ny else None
                    if zn is None or abs(zn - z) > 1e-6:
                        g.add(Line(P(*a, z), P(*b, z), color=edge_color, stroke_width=1.4,
                                   stroke_opacity=0.55 * opacity))
        return g

    # ------------------------------------------------------------ superficie suave
    def mesh(self, f, az, el, color, *, n: int = 28, lift: float = 1.0,
             opacity: float = 1.0, wire: bool = True, zclip=None) -> VGroup:
        (x0, x1), (y0, y1), z0 = self.xr, self.yr, self.zr[0]
        xs, ys = np.linspace(x0, x1, n + 1), np.linspace(y0, y1, n + 1)
        GX, GY = np.meshgrid(xs, ys, indexing="ij")
        Z = np.asarray(f(GX.ravel(), GY.ravel()), float).reshape(GX.shape)
        if zclip is not None:
            Z = np.clip(Z, *zclip)
        Z = z0 + lift * (Z - z0)
        sa, ca = np.sin(az), np.cos(az)
        cells = sorted(((i, j) for i in range(n) for j in range(n)),
                       key=lambda ij: -(xs[ij[0]] + xs[ij[0] + 1] - 2 * x0) / (x1 - x0) * self.wx * sa
                       - (ys[ij[1]] + ys[ij[1] + 1] - 2 * y0) / (y1 - y0) * self.wy * ca)
        g = VGroup()
        P = lambda x, y, z: self.p(x, y, z, az, el)
        wire_col = interpolate_color(ManimColor(color), ManimColor(INK), 0.55)
        for i, j in cells:
            q = [(xs[i], ys[j], Z[i, j]), (xs[i + 1], ys[j], Z[i + 1, j]),
                 (xs[i + 1], ys[j + 1], Z[i + 1, j + 1]), (xs[i], ys[j + 1], Z[i, j + 1])]
            w3 = [np.array(self.w(*v)) for v in q]
            nrm = np.cross(w3[1] - w3[0], w3[3] - w3[0]) + np.cross(w3[2] - w3[1], w3[2] - w3[3])
            nn = np.linalg.norm(nrm)
            lt = 0.55 + 0.6 * (abs(nrm @ LIGHT) / nn if nn > 1e-9 else 0.5)
            col = shade(color, self.tz(np.mean([v[2] for v in q])), lt)
            g.add(Polygon(*[P(*v) for v in q], stroke_color=wire_col if wire else col,
                          stroke_width=0.7 if wire else 0.5,
                          stroke_opacity=(0.45 if wire else 1) * opacity, fill_color=col,
                          fill_opacity=opacity))
        return g

    # ------------------------------------------------------------ símplex
    def simplex(self, f, az, el, color, *, n: int = 22, lift: float = 1.0,
                opacity: float = 1.0) -> VGroup:
        """Superficie sobre el triángulo (p1, p2, p3): esquinas en el piso de la caja."""
        (x0, x1), (y0, y1), z0 = self.xr, self.yr, self.zr[0]
        A = np.array([x0, y0])
        Bc = np.array([x1, y0])
        C = np.array([(x0 + x1) / 2, y1])

        def xy(i, j):            # p1 = i/n, p2 = j/n
            p1, p2 = i / n, j / n
            p3 = 1 - p1 - p2
            return p1 * A + p2 * Bc + p3 * C, p1, p2

        tris = []
        for i in range(n):
            for j in range(n - i):
                tris.append(((i, j), (i + 1, j), (i, j + 1)))
                if i + j + 1 < n:
                    tris.append(((i + 1, j), (i + 1, j + 1), (i, j + 1)))
        sa, ca = np.sin(az), np.cos(az)

        def key(tri):
            c = np.mean([xy(*v)[0] for v in tri], axis=0)
            return -((c[0] - x0) / (x1 - x0) * self.wx * sa + (c[1] - y0) / (y1 - y0) * self.wy * ca)

        g = VGroup()
        wire_col = interpolate_color(ManimColor(color), ManimColor(INK), 0.55)
        for tri in sorted(tris, key=key):
            pts = []
            for v in tri:
                (x, y), p1, p2 = xy(*v)
                pts.append((x, y, z0 + lift * (f(p1, p2) - z0)))
            w3 = [np.array(self.w(*v)) for v in pts]
            nrm = np.cross(w3[1] - w3[0], w3[2] - w3[0])
            nn = np.linalg.norm(nrm)
            lt = 0.55 + 0.6 * (abs(nrm @ LIGHT) / nn if nn > 1e-9 else 0.5)
            col = shade(color, self.tz(np.mean([v[2] for v in pts])), lt)
            g.add(Polygon(*[self.p(*v, az, el) for v in pts], stroke_color=wire_col,
                          stroke_width=0.6, stroke_opacity=0.4 * opacity, fill_color=col,
                          fill_opacity=opacity))
        return g

    def simplex_corners(self):
        (x0, x1), (y0, y1) = self.xr, self.yr
        return (x0, y0), (x1, y0), ((x0 + x1) / 2, y1)

    # ------------------------------------------------------------ puntos
    def stems(self, pts, az, el, colors, *, r: float = 0.07, lift: float = 1.0) -> VGroup:
        z0 = self.zr[0]
        g = VGroup()
        for (x, y, z), c in zip(pts, colors):
            zz = z0 + lift * (z - z0)
            g.add(Line(self.p(x, y, z0, az, el), self.p(x, y, zz, az, el), color=c,
                       stroke_width=1.4, stroke_opacity=0.6))
            g.add(Dot(self.p(x, y, zz, az, el), radius=r, color=c))
        return g.set_z_index(25)
