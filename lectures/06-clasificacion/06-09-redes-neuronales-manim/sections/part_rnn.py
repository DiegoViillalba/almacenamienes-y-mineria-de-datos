"""Acto · Redes recurrentes (complemento CME 250, lecture 8).

Datos secuenciales; la recurrencia hₜ = tanh(U xₜ + V hₜ₋₁ + b) plegada y
desplegada en el tiempo con los mismos pesos; una RNN escalar con números
(U = 1, V = 0.5: la memoria se reduce a la mitad en cada paso); los cuatro
esquemas entrada/salida; y la LSTM como respuesta al gradiente que se desvanece.
"""
from __future__ import annotations

import numpy as np
from manim import *

from sections.data_extra import RNN_GRAD, RNN_H, RNN_U, RNN_V, RNN_V_POWERS, RNN_X
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, RED, TEAL,
                            YELLOW, card, pill, safe_text, table, tex)


def cell(label: str, color=PINK, w=1.25, h=0.75, size=24) -> VGroup:
    box = RoundedRectangle(corner_radius=0.12, width=w, height=h, stroke_color=color, stroke_width=3,
                           fill_color=PANEL, fill_opacity=1)
    return VGroup(box, safe_text(label, size=size).move_to(box))


def bubble(label: str, color, r=0.32, size=22) -> VGroup:
    c = Circle(radius=r, stroke_color=color, stroke_width=3, fill_color=PANEL, fill_opacity=1)
    return VGroup(c, safe_text(label, size=size).move_to(c))


class RnnSection:
    def rnn(self) -> None:
        self.rnn_sequences()
        self.rnn_unfold()

    def rnn_rest(self) -> None:
        self.rnn_numbers()
        self.rnn_types()
        self.lstm()

    # ------------------------------------------------------------------
    def rnn_sequences(self) -> None:
        self.beat("rnn_secuencias")
        self.start("Datos secuenciales", "Cuando el orden importa", PINK)
        words = ["la", "película", "no", "fue", "buena"]
        toks = VGroup(*[pill(w, PINK if w == "no" else BLUE, size=24) for w in words]).arrange(RIGHT, buff=0.25)
        toks.move_to([-1.4, 1.55, 0])
        self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.1) for t in toks], lag_ratio=0.2))
        q = safe_text("¿positiva o negativa? Depende de «no», que llegó dos palabras antes", size=21,
                      color=MUTED).next_to(toks, DOWN, buff=0.3).align_to(toks, LEFT)
        self.play(FadeIn(q))
        ax = Axes(x_range=[0, 24, 6], y_range=[-1.3, 1.3, 1], x_length=5.6, y_length=2.0, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}).move_to([-3.4, -1.3, 0])
        ts = ax.plot(lambda t: 0.8 * np.sin(t / 2.2) + 0.25 * np.sin(1.7 * t), x_range=[0, 24, 0.05],
                     color=TEAL, stroke_width=4)
        tl = safe_text("serie de tiempo: ventas, sensores, voz", size=19, color=TEAL).next_to(ax, UP, buff=0.1)
        self.play(Create(ax), Create(ts), FadeIn(tl))
        props = VGroup(
            safe_text("longitud variable", size=22),
            safe_text("los elementos dependen entre sí", size=22),
            safe_text("queremos una red que «recuerde»", size=22, color=PINK, weight=BOLD),
            safe_text("lo que ya vio al leer el siguiente", size=22, color=PINK, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([3.4, -1.2, 0])
        self.play(LaggedStart(*[FadeIn(p, shift=LEFT * 0.1) for p in props], lag_ratio=0.25))

    # ------------------------------------------------------------------
    def rnn_unfold(self) -> None:
        self.beat("rnn_desplegar")
        self.start("Redes recurrentes", "La misma celda, aplicada en cada instante", PINK)
        eq = VGroup(
            tex(r"\mathbf{h}_t = \tanh\big(U\mathbf{x}_t + V\mathbf{h}_{t-1} + \mathbf{b}\big)", size=34, color=PINK),
            tex(r"\mathbf{o}_t = W\mathbf{h}_t", size=34, color=GREEN),
        ).arrange(RIGHT, buff=0.8).move_to([0, 2.0, 0])
        self.play(Write(eq))
        # plegada
        h = cell("$\\mathbf{h}$").move_to([-5.3, -0.35, 0])
        x = bubble("$\\mathbf{x}$", BLUE).move_to([-5.3, -1.85, 0])
        o = bubble("$\\mathbf{o}$", GREEN).move_to([-5.3, 1.05, 0])
        ax_ = Arrow(x.get_top(), h.get_bottom(), buff=0.05, color=GRID, stroke_width=3)
        ao = Arrow(h.get_top(), o.get_bottom(), buff=0.05, color=GRID, stroke_width=3)
        loop = CurvedArrow(h.get_left() + DOWN * 0.15, h.get_left() + UP * 0.15, radius=-0.55, color=PINK,
                           stroke_width=3)
        lu = safe_text("$U$", size=20, color=MUTED).next_to(ax_, RIGHT, buff=0.08)
        lw = safe_text("$W$", size=20, color=MUTED).next_to(ao, RIGHT, buff=0.08)
        lv = safe_text("$V$", size=20, color=PINK).next_to(loop, LEFT, buff=0.08)
        folded = VGroup(h, x, o, ax_, ao, loop, lu, lw, lv)
        self.play(FadeIn(folded))
        arrow = Arrow([-4.1, -0.35, 0], [-3.1, -0.35, 0], buff=0, color=YELLOW, stroke_width=6)
        al = safe_text("desplegar", size=18, color=YELLOW).next_to(arrow, UP, buff=0.08)
        self.play(GrowArrow(arrow), FadeIn(al))
        xs = [-1.9, 0.5, 2.9, 5.3]
        unf = VGroup()
        prev = None
        for t, xc in enumerate(xs, start=1):
            hc = cell(f"$\\mathbf{{h}}_{t}$").move_to([xc, -0.35, 0])
            xb = bubble(f"$\\mathbf{{x}}_{t}$", BLUE).move_to([xc, -1.85, 0])
            ob = bubble(f"$\\mathbf{{o}}_{t}$", GREEN).move_to([xc, 1.05, 0])
            g = VGroup(hc, xb, ob, Arrow(xb.get_top(), hc.get_bottom(), buff=0.05, color=GRID, stroke_width=3),
                       Arrow(hc.get_top(), ob.get_bottom(), buff=0.05, color=GRID, stroke_width=3))
            if prev is not None:
                g.add(Arrow(prev.get_right(), hc.get_left(), buff=0.05, color=PINK, stroke_width=3))
                g.add(safe_text("$V$", size=18, color=PINK).next_to(g[-1], UP, buff=0.04))
            prev = hc
            unf.add(g)
        self.play(LaggedStart(*[FadeIn(g, shift=RIGHT * 0.1) for g in unf], lag_ratio=0.3), run_time=2.2)
        msg = safe_text("los mismos $U$, $V$, $W$ en todos los pasos: no es una red hacia adelante, tiene un ciclo",
                        size=20, color=YELLOW, max_width=12.6).move_to([0, -2.95, 0])
        self.play(FadeIn(msg))

    # ------------------------------------------------------------------
    def rnn_numbers(self) -> None:
        self.beat("rnn_numeros")
        self.start("Una RNN con números", "¿Cuánto recuerda del primer dato?", PINK)
        setup = safe_text(f"$U =$ {RNN_U:g}, $V =$ {RNN_V:g}, $b = 0$,   entrada $x = (1, 0, 0, 0)$", size=24
                          ).move_to([0, 2.05, 0])
        self.play(FadeIn(setup))
        xs = [-4.5, -1.5, 1.5, 4.5]
        cells = VGroup()
        for t, (xc, xt, ht) in enumerate(zip(xs, RNN_X, RNN_H), start=1):
            prev = "0" if t == 1 else f"{RNN_H[t - 2]:.3f}"
            calc = tex(rf"h_{t} = \tanh({xt:g} + 0.5\cdot {prev})", size=24, color=MUTED, max_width=2.3)
            val = safe_text(f"{ht:.3f}", size=30, color=PINK, weight=BOLD)
            box = cell("", PINK, w=2.6, h=1.3)
            VGroup(calc, val).arrange(DOWN, buff=0.12).move_to(box)
            cells.add(VGroup(box, calc, val).move_to([xc, 0.6, 0]))
        arrows = VGroup(*[Arrow(cells[i].get_right(), cells[i + 1].get_left(), buff=0.06, color=PINK,
                                stroke_width=3) for i in range(3)])
        for i, c in enumerate(cells):
            self.play(FadeIn(c, shift=RIGHT * 0.1), *([GrowArrow(arrows[i - 1])] if i else []), run_time=0.8)
        ax_y = -1.6
        bar_g = VGroup()
        for xc, ht in zip(xs, RNN_H):
            r = Rectangle(width=0.8, height=ht * 1.6, stroke_width=0, fill_color=PINK, fill_opacity=0.8)
            r.move_to([xc, ax_y + ht * 0.8, 0])
            bar_g.add(r)
        base = Line([-5.6, ax_y, 0], [5.6, ax_y, 0], color=GRID, stroke_width=2)
        self.play(Create(base), LaggedStart(*[GrowFromEdge(b, DOWN) for b in bar_g], lag_ratio=0.2))
        msg = VGroup(
            safe_text("la huella de $x_1$ se reduce a la mitad en cada paso", size=21),
            safe_text(f"y el gradiente hacia atrás también: $\\partial h_4/\\partial h_1 \\approx$ {RNN_GRAD:.2f}",
                      size=21, color=YELLOW),
        ).arrange(DOWN, buff=0.08).move_to([0, -2.6, 0])
        self.play(FadeIn(msg))

    # ------------------------------------------------------------------
    def rnn_types(self) -> None:
        self.beat("rnn_tipos")
        self.start("Formas de entrada y salida", "Uno o muchos, a la entrada y a la salida", PINK)
        specs = [  # (título, entradas, salidas, ejemplo)
            ("uno a uno", [1], [1], "clasificar una imagen"),
            ("uno a muchos", [1], [1, 2, 3], "describir una foto"),
            ("muchos a uno", [1, 2, 3], [3], "sentimiento de una reseña"),
            ("muchos a muchos", [1, 2, 3], [1, 2, 3], "etiquetar cada palabra"),
        ]
        groups = VGroup()
        for k, (title, ins, outs, ex) in enumerate(specs):
            cx = -4.8 + k * 3.2
            n = 3 if len(ins) > 1 or len(outs) > 1 else 1
            xs = [cx + (i - (n - 1) / 2) * 0.75 for i in range(n)]
            g = VGroup()
            hs = []
            for i, x in enumerate(xs):
                hc = RoundedRectangle(corner_radius=0.06, width=0.5, height=0.5, stroke_color=PINK, stroke_width=2.5,
                                      fill_color=PINK, fill_opacity=0.2).move_to([x, 0.15, 0])
                g.add(hc)
                hs.append(hc)
                if i + 1 in ins:
                    xi = RoundedRectangle(corner_radius=0.06, width=0.5, height=0.5, stroke_color=BLUE,
                                          stroke_width=2.5, fill_color=BLUE, fill_opacity=0.2).move_to([x, -0.85, 0])
                    g.add(xi, Arrow(xi.get_top(), hc.get_bottom(), buff=0.03, color=BLUE, stroke_width=2.5,
                                    max_tip_length_to_length_ratio=0.35))
                if i + 1 in outs or (n == 1):
                    yo = RoundedRectangle(corner_radius=0.06, width=0.5, height=0.5, stroke_color=GREEN,
                                          stroke_width=2.5, fill_color=GREEN, fill_opacity=0.2).move_to([x, 1.15, 0])
                    g.add(yo, Arrow(hc.get_top(), yo.get_bottom(), buff=0.03, color=GREEN, stroke_width=2.5,
                                    max_tip_length_to_length_ratio=0.35))
            for a, b in zip(hs[:-1], hs[1:]):
                g.add(Arrow(a.get_right(), b.get_left(), buff=0.02, color=PINK, stroke_width=2.5,
                            max_tip_length_to_length_ratio=0.4))
            t = safe_text(title, size=21, color=INK, weight=BOLD).move_to([cx, 2.0, 0])
            e = safe_text(ex, size=18, color=MUTED, max_width=3.0).move_to([cx, -1.65, 0])
            box = card(3.0, 4.4, GRID).move_to([cx, 0.2, 0])
            groups.add(VGroup(box, g, t, e))
        self.play(LaggedStart(*[FadeIn(g, shift=UP * 0.1) for g in groups], lag_ratio=0.25), run_time=2.4)
        leg = VGroup(*[VGroup(Square(0.22, stroke_color=c, fill_color=c, fill_opacity=0.25, stroke_width=2),
                              safe_text(t, size=18, color=MUTED)).arrange(RIGHT, buff=0.12)
                       for c, t in ((BLUE, "entrada"), (PINK, "estado oculto"), (GREEN, "salida"))]
                     ).arrange(RIGHT, buff=0.5).move_to([0, -2.6, 0])
        self.play(FadeIn(leg))

    # ------------------------------------------------------------------
    def lstm(self) -> None:
        self.beat("rnn_lstm")
        self.start("LSTM (1997)", "Una cinta de memoria con compuertas", PINK)
        sci = lambda v: f"{v:.2g}" if v >= 1e-3 else "$" + f"{v:.1e}".replace("e-0", "\\times 10^{-").replace("e-", "\\times 10^{-") + "}$"
        rows = [["pasos $k$", "$V^k$ con $V = 0.5$"]] + [[str(k), sci(v)] for k, v in RNN_V_POWERS.items()]
        tb = table(rows, col_widths=[1.6, 2.6], size=21, row_h=0.46,
                   colors=[[INK, RED]] * len(RNN_V_POWERS)).move_to([-4.6, 1.0, 0])
        tl = safe_text("RNN simple: el gradiente se multiplica por $V$ en cada paso", size=18, color=MUTED,
                       max_width=4.4).next_to(tb, DOWN, buff=0.2)
        self.play(FadeIn(tb), FadeIn(tl))
        # celda LSTM esquemática
        box = RoundedRectangle(corner_radius=0.2, width=6.4, height=3.3, stroke_color=PINK, stroke_width=3,
                               fill_color=PANEL, fill_opacity=0.9).move_to([2.6, 0.3, 0])
        belt_y = 1.45
        belt = Arrow([-0.9, belt_y, 0], [6.1, belt_y, 0], buff=0, color=YELLOW, stroke_width=6,
                     max_tip_length_to_length_ratio=0.04)
        ctl = safe_text("$\\mathbf{c}_{t-1}$", size=22, color=YELLOW).next_to([-0.9, belt_y, 0], UP, buff=0.12)
        ctr = safe_text("$\\mathbf{c}_t$", size=22, color=YELLOW).next_to([6.1, belt_y, 0], UP, buff=0.12)
        times = VGroup(Circle(radius=0.24, color=RED, stroke_width=3, fill_color=PANEL, fill_opacity=1),
                       tex(r"\times", size=30, color=RED)).move_to([1.0, belt_y, 0])
        plus = VGroup(Circle(radius=0.24, color=GREEN, stroke_width=3, fill_color=PANEL, fill_opacity=1),
                      tex(r"+", size=30, color=GREEN)).move_to([3.0, belt_y, 0])
        gates = VGroup()
        for x, name, col in ((1.0, "olvido $f_t$", RED), (3.0, "entrada $i_t$", GREEN), (5.0, "salida $o_t$", BLUE)):
            g = pill(name, col, width=1.75, size=18).move_to([x, -0.55, 0])
            gates.add(g)
        up1 = Arrow(gates[0].get_top(), times.get_bottom(), buff=0.05, color=RED, stroke_width=3)
        up2 = Arrow(gates[1].get_top(), plus.get_bottom(), buff=0.05, color=GREEN, stroke_width=3)
        up3 = Arrow([5.0, belt_y, 0], gates[2].get_top(), buff=0.25, color=BLUE, stroke_width=3)
        ht = safe_text("$\\mathbf{h}_t$", size=22, color=BLUE).next_to(gates[2], DOWN, buff=0.15)
        self.play(FadeIn(box))
        self.play(GrowArrow(belt), FadeIn(ctl), FadeIn(ctr))
        self.play(FadeIn(times), FadeIn(plus), LaggedStart(*[FadeIn(g) for g in gates], lag_ratio=0.2),
                  GrowArrow(up1), GrowArrow(up2), GrowArrow(up3), FadeIn(ht))
        eqs = VGroup(
            tex(r"\mathbf{c}_t = \mathbf{f}_t\odot\mathbf{c}_{t-1} + \mathbf{i}_t\odot\tilde{\mathbf{c}}_t", size=30,
                color=YELLOW),
            tex(r"\mathbf{h}_t = \mathbf{o}_t\odot\tanh(\mathbf{c}_t)", size=30, color=BLUE),
        ).arrange(RIGHT, buff=0.6).move_to([1.3, -2.15, 0])
        self.play(Write(eqs))
        msg = safe_text("Las compuertas son sigmoides entre 0 y 1; si $f_t \\approx 1$, la memoria viaja por la "
                        "cinta casi sin desgaste", size=20, color=MUTED, max_width=12.6).move_to([0, -3.05, 0])
        self.play(FadeIn(msg))
