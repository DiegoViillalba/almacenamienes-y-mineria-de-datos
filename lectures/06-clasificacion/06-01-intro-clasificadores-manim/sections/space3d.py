"""Vistas pseudo-3D del plano de clientes y del paisaje de pérdida.

Mismo recurso que «Clasificadores lineales»: proyección ortográfica con
azimut ``az`` y elevación ``el`` y orden por profundidad (algoritmo del
pintor). Con ``el = π/2`` y ``az = 0`` la vista es cenital y coincide punto a
punto con ``ClientPlane``: la cámara puede «inclinar» la gráfica que el
estudiante ya conoce, sin cortes.

- ``ClientSpace``: piso = plano ingreso × deuda; altura = una función de los
  atributos (distancia a un cliente, puntaje z, probabilidad σ(z)).
- ``Landscape3D``: cuenco de la log-loss sobre el plano de los dos pesos, con
  curvas de nivel que suben desde el piso.
"""
from __future__ import annotations

from math import cos, sin

import numpy as np
from manim import *

from sections.data import X_RANGE, Y_RANGE, level_curve
from sections.theme import (BG, GRID, INK, MUTED, PANEL, YELLOW, marker, safe_text)

LIGHT = np.array([-0.35, -0.55, 0.76])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
TOP = (0.0, PI / 2)          # (az, el) de la vista cenital


class View3D:
    def __init__(self, origin=(0, 0, 0), scale: float = 1.0):
        self.origin = np.array(origin, float)
        self.scale = scale

    def __call__(self, x, y, z, az, el):
        u = x * cos(az) - y * sin(az)
        v = x * sin(az) + y * cos(az)
        return self.origin + self.scale * np.array([u, z * cos(el) + v * sin(el), 0.0])

    @staticmethod
    def depth(x, y, z, az, el=None):
        return -(x * sin(az) + y * cos(az))


def shade_color(base, frac: float, normal, *, dark=BG) -> ManimColor:
    """Color de un parche: más claro arriba y donde la luz incide de frente."""
    n = np.linalg.norm(normal)
    shade = 0.5 if n < 1e-9 else float(np.clip(abs(np.dot(normal, LIGHT)) / n, 0, 1))
    t = (0.18 + 0.70 * float(np.clip(frac, 0, 1)) ** 0.8) * (0.55 + 0.75 * shade)
    return interpolate_color(ManimColor(dark), ManimColor(base), float(np.clip(t, 0, 1)))


class ClientSpace:
    """El plano de clientes con una tercera dimensión."""

    def __init__(self, plane):
        self.unit = plane.unit
        self.xm = 0.5 * (X_RANGE[0] + X_RANGE[1])
        self.ym = 0.5 * (Y_RANGE[0] + Y_RANGE[1])
        self.view = View3D(origin=plane.p(self.xm, self.ym), scale=1.0)

    # --- coordenadas ---------------------------------------------------
    def w(self, x1, x2):
        return (x1 - self.xm) * self.unit, (x2 - self.ym) * self.unit

    def pt(self, x1, x2, h, az, el):
        return self.view(*self.w(x1, x2), h, az, el)

    def dep(self, x1, x2, az):
        return View3D.depth(*self.w(x1, x2), 0, az)

    # --- piso ----------------------------------------------------------
    def floor(self, az, el, *, grid: bool = True, opacity: float = 1.0) -> VGroup:
        (x0, x1), (y0, y1) = X_RANGE, Y_RANGE
        g = VGroup()
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        g.add(Polygon(*[self.pt(a, b, 0, az, el) for a, b in corners], stroke_color=GRID,
                      stroke_width=2, stroke_opacity=opacity, fill_color=PANEL,
                      fill_opacity=0.35 * opacity))
        if grid:
            for v in range(10, 48, 10):
                g.add(Line(self.pt(v, y0, 0, az, el), self.pt(v, y1, 0, az, el), color=GRID,
                           stroke_width=1, stroke_opacity=0.45 * opacity))
            for v in range(20, 67, 10):
                g.add(Line(self.pt(x0, v, 0, az, el), self.pt(x1, v, 0, az, el), color=GRID,
                           stroke_width=1, stroke_opacity=0.45 * opacity))
        return g

    def floor_labels(self, az, el, size: float = 17) -> VGroup:
        (x0, x1), (y0, y1) = X_RANGE, Y_RANGE
        a = safe_text("ingreso", size=size, color=MUTED)
        a.move_to(self.pt(self.xm, y0 - 5.5, 0, az, el))
        b = safe_text("deuda", size=size, color=MUTED)
        b.move_to(self.pt(x1 + 7.0, self.ym, 0, az, el))
        return VGroup(a, b)

    def clients(self, rows, az, el, *, r: float = 0.11, opacity: float = 1.0) -> VGroup:
        out = VGroup()
        for row in rows:
            m = marker(row[3], r=r).move_to(self.pt(row[1], row[2], 0, az, el))
            m.set_opacity(opacity)
            out.add(m)
        return out

    def vline(self, x1, x2, h0, h1, az, el, color=INK, width: float = 2.5,
              dashed: bool = False) -> VMobject:
        a, b = self.pt(x1, x2, h0, az, el), self.pt(x1, x2, h1, az, el)
        if dashed and np.linalg.norm(b - a) > 0.05:
            return DashedLine(a, b, color=color, stroke_width=width, dash_length=0.07)
        return Line(a, b, color=color, stroke_width=width)

    def floor_line(self, p, q, az, el, color=YELLOW, width: float = 5) -> Line:
        return Line(self.pt(*p, 0, az, el), self.pt(*q, 0, az, el), color=color,
                    stroke_width=width)

    # --- superficies ---------------------------------------------------
    def surface(self, f, az, el, *, color_fn, n: int = 22, opacity: float = 0.82,
                hmax: float = 1.0, stroke: float = 0.5) -> VGroup:
        """Superficie h = f(ingreso, deuda) sobre todo el piso, parches ordenados."""
        xs = np.linspace(*X_RANGE, n + 1)
        ys = np.linspace(*Y_RANGE, int(round(n * 1.3)) + 1)
        H = np.array([[f(x, y) for x in xs] for y in ys])
        items = []
        for j in range(len(ys) - 1):
            for i in range(len(xs) - 1):
                idx = [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)]
                w3 = [(*self.w(xs[b], ys[a]), H[a, b]) for a, b in idx]
                pts = [self.view(*p, az, el) for p in w3]
                nrm = np.cross(np.subtract(w3[1], w3[0]), np.subtract(w3[3], w3[0]))
                hc = float(np.mean([p[2] for p in w3]))
                xc, yc = 0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1])
                col = shade_color(color_fn(xc, yc, hc), 0.35 + 0.65 * abs(hc) / hmax, nrm)
                items.append((self.dep(xc, yc, az),
                              Polygon(*pts, stroke_color=col, stroke_width=stroke,
                                      stroke_opacity=opacity, fill_color=col,
                                      fill_opacity=opacity)))
        return VGroup(*[m for _, m in sorted(items, key=lambda t: t[0])])

    def cone(self, center, f, rmax, az, el, *, color, n_ang: int = 64, n_rad: int = 12,
             opacity: float = 0.7, hmax: float = 1.0, clip: bool = True) -> VGroup:
        """Superficie radial alrededor de ``center`` (recortada al piso si ``clip``)."""
        cx, cy = center
        (x0, x1), (y0, y1) = X_RANGE, Y_RANGE
        angs = np.linspace(0, 2 * np.pi, n_ang + 1)
        reach = []
        for t in angs:
            d = np.array([cos(t), sin(t)])
            lim = rmax
            for k, (lo, hi, c) in enumerate([(x0, x1, cx), (y0, y1, cy)]):
                if clip and abs(d[k]) > 1e-9:
                    lim = min(lim, ((hi if d[k] > 0 else lo) - c) / d[k])
            reach.append(lim)
        items = []
        for a in range(n_ang):
            for s in range(n_rad):
                ring = []
                for aa, ss in [(a, s), (a + 1, s), (a + 1, s + 1), (a, s + 1)]:
                    r = reach[aa] * ss / n_rad
                    x, y = cx + r * cos(angs[aa]), cy + r * sin(angs[aa])
                    ring.append((x, y, f(x, y)))
                w3 = [(*self.w(x, y), h) for x, y, h in ring]
                nrm = np.cross(np.subtract(w3[1], w3[0]), np.subtract(w3[3], w3[0]))
                hc = float(np.mean([p[2] for p in w3]))
                col = shade_color(color, 0.25 + 0.75 * hc / hmax, nrm)
                xc = float(np.mean([p[0] for p in ring]))
                yc = float(np.mean([p[1] for p in ring]))
                items.append((self.dep(xc, yc, az),
                              Polygon(*[self.view(*p, az, el) for p in w3], stroke_color=col,
                                      stroke_width=0.5, stroke_opacity=opacity,
                                      fill_color=col, fill_opacity=opacity)))
        return VGroup(*[m for _, m in sorted(items, key=lambda t: t[0])])

    def height_axis(self, h0, h1, az, el, label: VMobject, ticks=()) -> VGroup:
        """Eje vertical en la esquina más a la izquierda en pantalla."""
        (x0, x1), (y0, y1) = X_RANGE, Y_RANGE
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        cx, cy = min(corners, key=lambda c: self.pt(*c, 0, az, el)[0])
        bot, top = self.pt(cx, cy, h0, az, el), self.pt(cx, cy, h1, az, el)
        g = VGroup(Arrow(bot, top, buff=0, color=MUTED, stroke_width=2.2,
                         max_tip_length_to_length_ratio=0.08))
        for h, txt in ticks:
            p = self.pt(cx, cy, h, az, el)
            g.add(Line(p + LEFT * 0.06, p + RIGHT * 0.06, color=MUTED, stroke_width=2))
            g.add(txt.copy().next_to(p, LEFT, buff=0.1))
        g.add(label.copy().next_to(top, UP, buff=0.08))
        return g


# ---------------------------------------------------------------------------
# Paisaje de pérdida (adaptado de 06-08/sections/landscape.py)
# ---------------------------------------------------------------------------
DEEP = "#162022"
N_ANG, N_RAD = 180, 30
STRIDE = 3


class Landscape3D:
    def __init__(self, f, center, levels, color, *, origin, scale, wx=4.2, wy=3.0, zh=1.6,
                 labels=(r"w_{\rm ingreso}", r"w_{\rm deuda}"), zlabel="log-loss"):
        from sections.theme import tex
        self.f = f
        self.center = np.asarray(center, float)
        self.levels = list(levels)
        self.color = color
        self.view = View3D(origin=origin, scale=scale)
        self.wx, self.wy, self.zh = wx, wy, zh
        self.lmin = float(f(self.center))
        self.ltop = self.levels[-1]
        self.rings = [level_curve(f, self.center, lv, n=N_ANG) for lv in self.levels]
        self.rim = self.rings[-1]
        lo, hi = self.rim.min(0), self.rim.max(0)
        margin = 0.06 * (hi - lo)
        lo, hi = lo - margin, hi + margin
        self.mid = (lo + hi) / 2
        self.span = hi - lo
        s = np.linspace(0.0, 1.0, N_RAD + 1)
        self.grid = np.array([[self.center + sj * (self.rim[k % N_ANG] - self.center)
                               for sj in s] for k in range(N_ANG + 1)])
        self.gval = np.array([[f(b) for b in row] for row in self.grid])
        self._labs = (tex(labels[0], size=26, color=MUTED), tex(labels[1], size=26, color=MUTED),
                      safe_text(zlabel, size=17, color=MUTED))

    def wxy(self, a, b):
        return ((a - self.mid[0]) / self.span[0] * self.wx,
                (b - self.mid[1]) / self.span[1] * self.wy)

    def zfrac(self, value):
        return (value - self.lmin) / (self.ltop - self.lmin)

    def point(self, a, b, az, el, z=None):
        x, y = self.wxy(a, b)
        if z is None:
            z = self.zh * self.zfrac(self.f((a, b)))
        return self.view(x, y, z, az, el)

    def draw(self, az: float, el: float, lift: float = 1.0, opacity: float = 1.0,
             labels: bool = True, fine: bool = True) -> VGroup:
        v, wx, wy, zh = self.view, self.wx, self.wy, self.zh
        st = 1 if fine else STRIDE
        g = VGroup()
        corners = [(-wx / 2, -wy / 2), (wx / 2, -wy / 2), (wx / 2, wy / 2), (-wx / 2, wy / 2)]
        g.add(Polygon(*[v(x, y, 0, az, el) for x, y in corners], stroke_color=GRID,
                      stroke_width=1.6, fill_color=PANEL, fill_opacity=0.55))
        items = []
        key = {}
        dark, light = ManimColor(DEEP), ManimColor(self.color)
        for k in range(0, N_ANG, st):
            for j in range(0, N_RAD, st):
                idx = [(k, j), (k + st, j), (k + st, j + st), (k, j + st)]
                world, zs, depth, w3 = [], [], 0.0, []
                for a, b in idx:
                    x, y = self.wxy(*self.grid[a, b])
                    z = zh * self.zfrac(self.gval[a, b])
                    world.append(v(x, y, z, az, el))
                    w3.append((x, y, z))
                    zs.append(z / zh)
                    depth += View3D.depth(x, y, z, az) / 4
                n = np.cross(np.subtract(w3[1], w3[0]), np.subtract(w3[3], w3[0])) + \
                    np.cross(np.subtract(w3[2], w3[1]), np.subtract(w3[2], w3[3]))
                norm = np.linalg.norm(n)
                shade = 0.5 if norm < 1e-9 else float(np.clip(abs(n @ LIGHT) / norm, 0, 1))
                frac = float(np.mean(zs))
                t = (0.10 + 0.78 * min(frac, 1.0) ** 0.8) * (0.55 + 0.75 * shade)
                col = interpolate_color(dark, light, float(np.clip(t, 0.0, 1.0)))
                items.append((depth, 0, Polygon(*world, stroke_color=col, stroke_width=0.6,
                                                stroke_opacity=opacity, fill_color=col,
                                                fill_opacity=opacity)))
                key[(k, j)] = depth
        radial = [np.linalg.norm(self.rim[k] - self.center) for k in range(N_ANG)]
        light_line = interpolate_color(light, ManimColor(INK), 0.7)
        for lv, ring in zip(self.levels, self.rings):
            zl = lift * zh * self.zfrac(lv)
            for k in range(0, N_ANG, st):
                p, q = ring[k], ring[(k + st) % N_ANG]
                s = np.linalg.norm(p - self.center) / radial[k]
                j = (min(int(s * N_RAD), N_RAD - 1) // st) * st
                seg = Line(v(*self.wxy(*p), zl, az, el), v(*self.wxy(*q), zl, az, el),
                           stroke_color=light_line, stroke_width=2.4, stroke_opacity=opacity)
                items.append((key[(k, j)] + 0.06, 1, seg))
        for _, _, m in sorted(items, key=lambda t: (t[0], t[1])):
            g.add(m)
        if labels:
            g.add(*self.labels(az, el))
        return g

    def labels(self, az: float, el: float) -> list:
        v, wx, wy = self.view, self.wx, self.wy
        c = v(0, 0, 0, az, el)

        def out(p, d=0.32):
            direction = p - c
            n = np.linalg.norm(direction)
            return p + (direction / n * d if n > 1e-6 else 0.0)

        b0, b1, z_lab = self._labs
        b0.move_to(out(v(0, -wy / 2, 0, az, el), 0.36))
        b1.move_to(out(v(wx / 2, -0.30 * wy, 0, az, el), 0.55))
        pts = [(-wx / 2, -wy / 2), (wx / 2, -wy / 2), (wx / 2, wy / 2), (-wx / 2, wy / 2)]
        x0, y0 = min(pts, key=lambda p: v(p[0], p[1], 0, az, el)[0])
        bottom, top = v(x0, y0, 0, az, el), v(x0, y0, self.zh * 1.15, az, el)
        axis = Arrow(bottom, top, buff=0, color=MUTED, stroke_width=2.2,
                     max_tip_length_to_length_ratio=0.12)
        z_lab.next_to(top, UP, buff=0.06)
        return [b0, b1, axis, z_lab]

    def star(self, az: float, el: float) -> Star:
        return Star(n=5, outer_radius=0.13, color=YELLOW, fill_opacity=1).move_to(
            self.point(*self.center, az, el)).set_z_index(30)

    def path(self, pts, az: float, el: float, color=YELLOW, width=3.0, dense: int = 24,
             floor: bool = False) -> VMobject:
        """Trayectoria sobre la superficie (o sobre el piso, ``floor=True``)."""
        pts = [np.asarray(p, float) for p in pts]
        dense_pts = []
        for p, q in zip(pts[:-1], pts[1:]):
            for t in np.linspace(0, 1, dense, endpoint=False):
                dense_pts.append(p + t * (q - p))
        dense_pts.append(pts[-1])
        return VMobject(stroke_color=color, stroke_width=width).set_points_smoothly(
            [self.point(a, b, az, el, 0.0 if floor else None) for a, b in dense_pts]
        ).set_z_index(30)
