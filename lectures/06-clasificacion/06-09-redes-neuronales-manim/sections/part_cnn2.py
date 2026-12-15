"""Actos de CNN añadidos con el material del CME 250, lecture 8.

Canales y varios filtros (6×6×3 con dos filtros 3×3×3 → 4×4×2, 56 parámetros),
tamaño de salida (n + 2p − f)/s + 1, pooling máximo y promedio, la traza de
dimensiones de LeNet-5 (61 706 parámetros), arquitecturas célebres y la
conexión residual de ResNet.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.data_extra import (CHANNEL_OUT, CHANNEL_PARAMS, LENET, LENET_TOTAL, POOL, POOL_AVG, POOL_MAX,
                                 SIZE_EXAMPLES, conv_out)
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, RED, TEAL,
                            YELLOW, card, numeral, pill, safe_text, table, tex)


def fmt_int(v: int) -> str:
    return f"{v:,}".replace(",", " ")


def stack(n: int, depth: int, cell: float, colors, *, off=(0.16, 0.13)) -> VGroup:
    """``depth`` cuadrículas n × n desplazadas en diagonal (la primera al frente)."""
    out = VGroup()
    for d in reversed(range(depth)):
        g = VGroup(*[Square(cell, stroke_color=GRID, stroke_width=1, fill_color=colors[d % len(colors)],
                            fill_opacity=0.55).move_to([j * cell, -i * cell, 0])
                     for i in range(n) for j in range(n)])
        g.shift(np.array([d * off[0], d * off[1], 0]))
        out.add(g)
    return out


def grid_numbers(arr, cell, *, colors=None, size=24) -> VGroup:
    g = VGroup()
    n, m = arr.shape
    for i in range(n):
        for j in range(m):
            c = colors[i][j] if colors is not None else PANEL
            sq = Square(cell, stroke_color=GRID, stroke_width=1.4, fill_color=c, fill_opacity=0.5)
            sq.move_to([j * cell, -i * cell, 0])
            v = arr[i, j]
            txt = f"{v:g}" if float(v).is_integer() else f"{v:.1f}"
            g.add(VGroup(sq, safe_text(txt, size=size, weight=BOLD).move_to(sq)))
    return g


class Cnn2Section:
    # ------------------------------------------------------------------
    def conv_channels(self) -> None:
        self.beat("cnn_canales")
        self.start("Convolución con color", "Cada filtro atraviesa todos los canales", PINK)
        img = stack(6, 3, 0.42, [RED, GREEN, BLUE]).move_to([-4.6, -0.1, 0])
        il = safe_text("entrada 6 × 6 × 3 (R, G, B)", size=19, color=MUTED).next_to(img, DOWN, buff=0.3)
        self.play(FadeIn(img), FadeIn(il))
        f1 = stack(3, 3, 0.42, [YELLOW]).move_to([-1.3, 1.2, 0])
        f2 = stack(3, 3, 0.42, [PURPLE]).move_to([-1.3, -0.95, 0])
        fl = VGroup(safe_text("filtro 1: 3 × 3 × 3", size=18, color=YELLOW).next_to(f1, UP, buff=0.12),
                    safe_text("filtro 2: 3 × 3 × 3", size=18, color=PURPLE).next_to(f2, DOWN, buff=0.12))
        star = tex(r"*", size=60, color=MUTED).move_to([-2.65, -0.1, 0])
        self.play(FadeIn(star), FadeIn(f1), FadeIn(f2), FadeIn(fl))
        o1 = stack(4, 1, 0.42, [YELLOW]).move_to([1.6, 1.2, 0])
        o2 = stack(4, 1, 0.42, [PURPLE]).move_to([1.6, -0.95, 0])
        a1 = Arrow(f1.get_right(), o1.get_left(), buff=0.15, color=GRID, stroke_width=3)
        a2 = Arrow(f2.get_right(), o2.get_left(), buff=0.15, color=GRID, stroke_width=3)
        self.play(GrowArrow(a1), FadeIn(o1), GrowArrow(a2), FadeIn(o2))
        out = stack(4, 2, 0.42, [YELLOW, PURPLE], off=(0.22, 0.18)).move_to([4.55, -0.1, 0])
        ol = safe_text(f"salida {CHANNEL_OUT} × {CHANNEL_OUT} × 2", size=19, color=MUTED).next_to(out, DOWN, buff=0.3)
        self.play(TransformFromCopy(VGroup(o1, o2), out), FadeIn(ol))
        sums = VGroup(
            safe_text("cada casilla: suma de 27 productos + sesgo", size=20),
            safe_text(f"parámetros: 2 × (3·3·3 + 1) = {CHANNEL_PARAMS}", size=22, color=PINK, weight=BOLD),
            safe_text("filtros = canales de la salida", size=20, color=MUTED),
        ).arrange(DOWN, buff=0.06).move_to([0.2, -2.9, 0])
        self.play(FadeIn(sums, shift=UP * 0.1))

    # ------------------------------------------------------------------
    def conv_size(self) -> None:
        self.beat("cnn_tamano")
        self.start("Tamaño de la salida", "Filtro, relleno y paso", PINK)
        form = tex(r"n_{\text{salida}} = \Big\lfloor \frac{n + 2p - f}{s} \Big\rfloor + 1", size=42,
                   color=PINK).move_to([-2.6, 1.8, 0])
        legend = VGroup(*[safe_text(t, size=20, color=MUTED) for t in (
            "$n$: lado de la entrada", "$f$: lado del filtro", "$p$: relleno (ceros alrededor)",
            "$s$: paso (stride)")]).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([4.0, 1.8, 0])
        self.play(Write(form), FadeIn(legend))
        rows = [["$n$", "$f$", "$p$", "$s$", "salida", "caso"]]
        for n, f, p, s, note in SIZE_EXAMPLES:
            rows.append([str(n), str(f), str(p), str(s), str(conv_out(n, f, p, s)), note])
        tb = table(rows, col_widths=[1.0, 0.9, 0.9, 0.9, 1.4, 3.6], size=22, row_h=0.55,
                   colors=[[INK, INK, INK, INK, YELLOW, MUTED]] * len(SIZE_EXAMPLES)).move_to([-0.6, -0.65, 0])
        self.play(FadeIn(tb[0]), FadeIn(tb[-1]))
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.06) for r in tb[1:-1]], lag_ratio=0.3), run_time=2.0)
        # Ilustración del relleno: 5 × 5 con un borde de ceros
        pad = VGroup()
        for i in range(7):
            for j in range(7):
                edge = i in (0, 6) or j in (0, 6)
                pad.add(Square(0.22, stroke_color=GRID, stroke_width=1, fill_color=PANEL if edge else PINK,
                               fill_opacity=1 if edge else 0.45).move_to([j * 0.22, -i * 0.22, 0]))
        pad.move_to([5.35, -0.75, 0])
        pl = safe_text("$p = 1$: borde de ceros", size=17, color=MUTED).next_to(pad, DOWN, buff=0.12)
        self.play(FadeIn(pad), FadeIn(pl))
        msg = safe_text("«same»: con $s = 1$ y $p = (f - 1)/2$ la salida conserva el tamaño", size=21,
                        color=YELLOW).move_to([0, -2.95, 0])
        self.play(FadeIn(msg))

    # ------------------------------------------------------------------
    def pooling(self) -> None:
        self.beat("cnn_pooling")
        self.start("Pooling", "Resumir cada bloque 2 × 2 en un número", PURPLE)
        block_col = [[BLUE, BLUE, ORANGE, ORANGE], [BLUE, BLUE, ORANGE, ORANGE],
                     [GREEN, GREEN, PINK, PINK], [GREEN, GREEN, PINK, PINK]]
        cell = 0.62
        src = grid_numbers(POOL, cell, colors=block_col).move_to([-4.3, -0.3, 0])
        sl = safe_text("mapa de rasgos 4 × 4", size=20, color=MUTED).next_to(src, UP, buff=0.2)
        self.play(FadeIn(src), FadeIn(sl))
        qc = [[BLUE, ORANGE], [GREEN, PINK]]
        mx = grid_numbers(POOL_MAX, cell, colors=qc).move_to([0.4, 0.75, 0])
        av = grid_numbers(POOL_AVG, cell, colors=qc).move_to([0.4, -1.45, 0])
        ml = safe_text("máximo", size=21, color=YELLOW, weight=BOLD).next_to(mx, UP, buff=0.15)
        al = safe_text("promedio", size=21, color=TEAL, weight=BOLD).next_to(av, UP, buff=0.15)
        for k in range(4):
            i, j = divmod(k, 2)
            cells = VGroup(*[src[(2 * i + a) * 4 + 2 * j + b] for a in range(2) for b in range(2)])
            win = SurroundingRectangle(cells, color=YELLOW, buff=0.0, stroke_width=5)
            self.play(Create(win), run_time=0.3)
            anims = [TransformFromCopy(cells, mx[k]), TransformFromCopy(cells, av[k])]
            if k == 0:
                anims += [FadeIn(ml), FadeIn(al)]
            self.play(*anims, run_time=0.7)
            self.play(FadeOut(win), run_time=0.2)
        facts = VGroup(
            safe_text("4 × 4 → 2 × 2: una cuarta parte", size=21),
            safe_text("sin pesos que aprender", size=21, color=MUTED),
            safe_text("un rasgo movido un píxel dentro", size=21),
            safe_text("del bloque da el mismo máximo", size=21),
            safe_text("(robustez a traslaciones pequeñas)", size=19, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([4.6, -0.3, 0])
        self.play(FadeIn(facts, shift=LEFT * 0.1))

    # ------------------------------------------------------------------
    def lenet(self) -> None:
        self.beat("cnn_lenet")
        self.start("Ejemplo: LeNet-5 (1998)", "Seguir las dimensiones capa por capa", PINK)
        xs = [-6.0, -4.35, -2.75, -1.2, 0.3, 1.85, 3.05, 4.2]
        blocks = VGroup()
        for (label, shape, params), x in zip(LENET, xs):
            if len(shape) == 3:
                side = 0.3 + 1.0 * shape[0] / 32
                depth = min(shape[2], 16)
                b = VGroup(*[Square(side, stroke_color=PINK if "conv" in label else (PURPLE if "pool" in label else INK),
                                    stroke_width=1.6, fill_color=PANEL, fill_opacity=0.9
                                    ).shift(np.array([d * 0.035, d * 0.03, 0])) for d in reversed(range(max(depth // 2, 1)))])
                dims = f"{shape[0]}×{shape[1]}×{shape[2]}"
            else:
                h = 0.4 + 1.9 * shape[0] / 120
                b = VGroup(Rectangle(width=0.28, height=h, stroke_color=YELLOW if label != "softmax" else GREEN,
                                     stroke_width=2, fill_color=PANEL, fill_opacity=0.9))
                dims = f"{shape[0]}"
            b.move_to([x, 0.35, 0])
            top = safe_text(label, size=15, color=MUTED, max_width=1.45).next_to(b, UP, buff=0.18)
            bot = safe_text(dims, size=18, weight=BOLD).next_to(b, DOWN, buff=0.18)
            par = safe_text(fmt_int(params) if params else "—", size=16, color=YELLOW if params else MUTED
                            ).move_to([x, -1.55, 0])
            blocks.add(VGroup(b, top, bot, par))
        arrows = VGroup(*[Arrow(blocks[i][0].get_right(), blocks[i + 1][0].get_left(), buff=0.06,
                                color=GRID, stroke_width=2.5, max_tip_length_to_length_ratio=0.3)
                          for i in range(len(blocks) - 1)])
        pl = safe_text("pesos:", size=16, color=MUTED).move_to([-6.75, -1.55, 0])
        self.play(FadeIn(blocks[0]), FadeIn(pl))
        for i in range(1, len(blocks)):
            self.play(GrowArrow(arrows[i - 1]), FadeIn(blocks[i], shift=RIGHT * 0.08), run_time=0.55)
        trace = tex(r"32 \xrightarrow{\;f=5\;} 28 \xrightarrow{\;\div 2\;} 14 \xrightarrow{\;f=5\;} 10 "
                    r"\xrightarrow{\;\div 2\;} 5,\qquad 5\cdot5\cdot16 = 400", size=28, color=INK).move_to([-1.9, -2.3, 0])
        tot = safe_text(f"total: {fmt_int(LENET_TOTAL)} parámetros", size=22, color=YELLOW, weight=BOLD
                        ).move_to([4.5, -2.3, 0])
        self.play(Write(trace), FadeIn(tot))
        note = safe_text("Las convoluciones tienen pocos pesos; casi todos están en la primera capa densa",
                         size=19, color=MUTED, max_width=12.6).move_to([0, -3.05, 0])
        self.play(FadeIn(note))

    # ------------------------------------------------------------------
    def archs(self) -> None:
        self.beat("cnn_arquitecturas")
        self.start("Arquitecturas célebres", "Más profundas, filtros más pequeños", PINK)
        items = [
            ("LeNet-5", "1998", "dígitos 32 × 32; ≈ 60 mil pesos", "conv 5 × 5 y pooling promedio", INK),
            ("AlexNet", "2012", "ImageNet 227 × 227 × 3; ≈ 60 millones", "ReLU, GPU, dropout; filtro 11 × 11 paso 4", PINK),
            ("VGG-16", "2014", "16 capas; ≈ 138 millones", "sólo filtros 3 × 3 apilados", PURPLE),
            ("ResNet", "2015", "hasta 152 capas", "conexiones residuales", YELLOW),
            ("U-Net", "2015", "segmentación: una etiqueta por píxel", "baja y vuelve a subir la resolución", TEAL),
        ]
        rows = VGroup()
        for name, yr, a, b, c in items:
            box = card(12.2, 0.78, c)
            t = VGroup(safe_text(name, size=24, color=c, weight=BOLD), safe_text(yr, size=20, color=MUTED))
            t.arrange(RIGHT, buff=0.25)
            d = VGroup(safe_text(a, size=19), safe_text(b, size=18, color=MUTED)).arrange(DOWN, aligned_edge=LEFT,
                                                                                          buff=0.04)
            t.move_to(box).align_to(box, LEFT).shift(RIGHT * 0.3)
            d.move_to(box).align_to(box, LEFT).shift(RIGHT * 3.6)
            rows.add(VGroup(box, t, d))
        rows.arrange(DOWN, buff=0.14).move_to([0, -0.2, 0])
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.1) for r in rows], lag_ratio=0.25), run_time=2.6)
        why = safe_text("Dos filtros 3 × 3 ven lo mismo que uno 5 × 5 con 18 pesos en vez de 25", size=20,
                        color=YELLOW).move_to([0, -3.05, 0])
        self.play(FadeIn(why))

    # ------------------------------------------------------------------
    def resnet(self) -> None:
        self.beat("cnn_resnet")
        self.start("ResNet (2015)", "Un atajo para que el gradiente llegue", YELLOW)
        y = 0.4
        a_in = Dot([-5.4, y, 0], radius=0.08, color=BLUE)
        l1 = pill("capa", TEAL, width=1.6, size=22).move_to([-2.9, y, 0])
        l2 = pill("capa", TEAL, width=1.6, size=22).move_to([-0.4, y, 0])
        plus = VGroup(Circle(radius=0.28, color=YELLOW, stroke_width=4), tex(r"+", size=40, color=YELLOW)
                      ).move_to([1.6, y, 0])
        relu = pill("ReLU", PURPLE, width=1.4, size=22).move_to([3.3, y, 0])
        a_out = Dot([5.0, y, 0], radius=0.08, color=GREEN)
        chain = [a_in, l1, l2, plus, relu, a_out]
        arrows = VGroup(*[Arrow(chain[i].get_right(), chain[i + 1].get_left(), buff=0.06, color=GRID,
                                stroke_width=3, max_tip_length_to_length_ratio=0.25) for i in range(5)])
        lin = safe_text("$\\mathbf{a}^{(l)}$", size=26, color=BLUE).next_to(a_in, DOWN, buff=0.15)
        lout = safe_text("$\\mathbf{a}^{(l+2)}$", size=26, color=GREEN).next_to(a_out, DOWN, buff=0.15)
        self.play(FadeIn(a_in), FadeIn(lin), FadeIn(l1), FadeIn(l2), FadeIn(plus), FadeIn(relu), FadeIn(a_out),
                  FadeIn(lout), *[GrowArrow(a) for a in arrows])
        skip = VMobject(stroke_color=RED, stroke_width=5).set_points_as_corners(
            [[-4.9, y, 0], [-4.9, y + 1.45, 0], [1.6, y + 1.45, 0], [1.6, y + 0.3, 0]])
        tip = Triangle(color=RED, fill_opacity=1, stroke_width=0).scale(0.12).rotate(PI).move_to([1.6, y + 0.36, 0])
        st = safe_text("atajo: se suma la entrada tal cual", size=20, color=RED).move_to([-1.6, y + 1.75, 0])
        self.play(Create(skip), FadeIn(tip), FadeIn(st), run_time=1.4)
        eq = tex(r"\mathbf{a}^{(l+2)} = \mathrm{ReLU}\big(\mathbf{z}^{(l+2)} + \mathbf{a}^{(l)}\big)", size=36
                 ).move_to([0, -1.25, 0])
        self.play(Write(eq))
        why = VGroup(
            safe_text("si las dos capas no ayudan, basta con que aprendan cero: la identidad es fácil", size=20),
            safe_text("hacia atrás, la suma reparte el gradiente: el atajo lo lleva directo a capas tempranas",
                      size=20, color=YELLOW),
        ).arrange(DOWN, buff=0.12).move_to([0, -2.5, 0])
        self.play(FadeIn(why, shift=UP * 0.1))
