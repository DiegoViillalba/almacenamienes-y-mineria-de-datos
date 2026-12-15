"""Acto 4 (ampliación) · Regresión logística con el formalismo de la clase de referencia.

Propiedades de la sigmoide, escalar w, pérdida logística con y ∈ {−1, +1},
descenso de gradiente (qué es, el tamaño de paso), la comparación central de la
clase —en la parábola un paso basta desde cualquier inicio; en la logística el
número de pasos depende de dónde se parte—, mini-lotes y SGD, derivación del
gradiente y la interpretación de la sigmoide como log-odds.

Las trayectorias salen de ``data_extra`` (se iteran de verdad, no se dibujan).
"""
from __future__ import annotations

from math import exp, log

import numpy as np
from manim import *

from sections.data import HOURS, HX, HYPM, LOG0, LOG1, LOG_LOSS, level_curve, sigma
from sections.data_extra import (A_L2, C_L2, ETA_FACTORS, G_I0, G_MB0, G_MEAN0, L_ETA, L_MAX_CURV,
                                 L_MIN, L_PATHS, L_W, LOSS_LOG, M_LOG, MINIBATCH, Q_CURV, Q_ETA,
                                 Q_MIN, Q_PATHS, Q_W, RISK_LOG, START_W, Z_LOG, l_curv, l_grad,
                                 l_loss, log_odds_example, q_grad, q_iterates, q_loss)
from sections.theme import (BLUE, GREEN, GRID, INK, MUTED, ORANGE, PINK, PURPLE, RED, TEAL, YELLOW,
                            card, marker, safe_text, table, tex)

START_COL = [BLUE, ORANGE, PINK]


def mini_axes(center, width, height, x_range, y_range, xticks=(), yticks=(), xlabel=None,
              ylabel=None, tick_size: float = 14, fmt=lambda v: f"{v:g}", xlabel_below: bool = False):
    ax = Axes(x_range=[x_range[0], x_range[1], 1], y_range=[y_range[0], y_range[1], 1],
              x_length=width, y_length=height, tips=False,
              axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False})
    ax.move_to(center)
    deco = VGroup()
    for v in xticks:
        deco.add(safe_text(fmt(v), size=tick_size, color=MUTED).next_to(
            ax.c2p(v, y_range[0]), DOWN, buff=0.07))
    for v in yticks:
        deco.add(safe_text(fmt(v), size=tick_size, color=MUTED).next_to(
            ax.c2p(x_range[0], v), LEFT, buff=0.07))
    if xlabel:
        lab = tex(xlabel.strip("$"), size=24, color=MUTED)
        if xlabel_below:
            lab.next_to(ax, DOWN, buff=0.38)
        else:
            lab.next_to(ax.x_axis, RIGHT, buff=0.12)
        deco.add(lab)
    if ylabel:
        deco.add(safe_text(ylabel, size=17, color=MUTED).next_to(ax.y_axis, UP, buff=0.08))
    return ax, deco


def fit_right(group, left: float = 0.3, right: float = 6.9):
    """Columna derecha: reduce el grupo si es demasiado ancho y lo alinea a la izquierda."""
    if group.width > right - left:
        group.scale_to_fit_width(right - left)
    group.align_to([left, 0, 0], LEFT)
    return group


def clip_runs(ax, pts, x_range, y_range, **style):
    """Curva dada por puntos de datos; se corta donde sale de la ventana (sin cuerdas falsas)."""
    out, run = VGroup(), []
    for a, b in pts:
        if x_range[0] <= a <= x_range[1] and y_range[0] <= b <= y_range[1]:
            run.append(ax.c2p(a, b))
        else:
            if len(run) > 1:
                out.add(VMobject(**style).set_points_as_corners(run))
            run = []
    if len(run) > 1:
        out.add(VMobject(**style).set_points_as_corners(run))
    return out


def plot_clip(ax, f, x_range, y_range, color, width: float = 4.5, n: int = 500):
    """Gráfica por muestreo fino, recortada a la ventana (sin saltos ni desbordes)."""
    xs = np.linspace(x_range[0], x_range[1], n)
    return clip_runs(ax, [(x, float(f(x))) for x in xs], x_range, y_range, stroke_color=color,
                     stroke_width=width)


def plot(ax, f, x_range, color, width: float = 4.5, dash: bool = False):
    graph = ax.plot(f, x_range=list(x_range), color=color, stroke_width=width)
    if dash:
        return DashedVMobject(graph, num_dashes=40)
    return graph


class LogMathSection:
    # ------------------------------------------------------------------
    # Sigmoide
    # ------------------------------------------------------------------
    def sigmoid_props(self) -> None:
        self.beat("54")
        self.start("Regresión logística", "La sigmoide: sus tres propiedades", GREEN)
        ax, deco = mini_axes((-3.5, -0.55, 0), 5.6, 3.0, (-6, 6), (0, 1.15), xticks=(-4, -2, 2, 4),
                             yticks=(0, 0.5, 1), xlabel="$t$", ylabel=r"$\sigma(t)$")
        curve = plot(ax, lambda t: sigma(t), (-6, 6), GREEN, 5)
        self.play(Create(ax), FadeIn(deco))
        self.play(Create(curve))
        head = tex(r"P_{\mathbf{w}}(y = 1\mid\mathbf{x}) = \sigma(\mathbf{w}^\top\mathbf{x}) = "
                   r"\frac{1}{1 + \exp(-\mathbf{w}^\top\mathbf{x})}", size=34, color=GREEN,
                   max_width=6.8).move_to([3.4, 2.0, 0])
        self.play(Write(head))
        qs = VGroup(
            safe_text("¿Rango?", size=24, weight=BOLD),
            safe_text(r"¿$\sigma(0)$?", size=24, weight=BOLD),
            safe_text(r"¿$P_{\mathbf{w}}(y = -1\mid\mathbf{x})$?", size=24, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.34).move_to([0.9, 0.45, 0], aligned_edge=LEFT)
        qs.align_to(head, LEFT)
        self.play(FadeIn(qs[0]))
        asy = VGroup(*[DashedLine(ax.c2p(-6, v), ax.c2p(6, v), color=YELLOW, stroke_width=2.5,
                                  dash_length=0.1) for v in (0, 1)])
        a0 = safe_text("entre 0 y 1: $(0,\\ 1)$", size=22, color=YELLOW, weight=BOLD).next_to(
            qs[0], RIGHT, buff=0.35)
        self.play(Create(asy), FadeIn(a0))
        self.play(FadeIn(qs[1]))
        dot = Dot(ax.c2p(0, 0.5), radius=0.09, color=YELLOW)
        a1 = tex(r"\sigma(0) = \tfrac12", size=28, color=YELLOW).next_to(qs[1], RIGHT, buff=0.35)
        self.play(GrowFromCenter(dot), FadeIn(a1))

        self.beat("55")
        self.play(FadeIn(qs[2]))
        derive = VGroup(
            tex(r"P_{\mathbf{w}}(y = -1\mid\mathbf{x}) = 1 - \sigma(\mathbf{w}^\top\mathbf{x})", size=26, max_width=6.6),
            tex(r"= \frac{1 + e^{-a} - 1}{1 + e^{-a}} = \frac{e^{-a}}{1 + e^{-a}} = \frac{1}{e^{a} + 1}",
                size=26, color=PURPLE, max_width=6.6),
            tex(r"= \sigma(-\mathbf{w}^\top\mathbf{x}), \qquad a = \mathbf{w}^\top\mathbf{x}", size=28, color=YELLOW, max_width=6.6),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).next_to(qs[2], DOWN, buff=0.25)
        derive.align_to(qs, LEFT)
        self.play(LaggedStart(*[Write(d) for d in derive], lag_ratio=0.5), run_time=3.0)
        # Simetría: σ(t) + σ(−t) = 1
        pts = VGroup()
        for t in (2.0, -2.0):
            p = ax.c2p(t, sigma(t))
            pts.add(Dot(p, radius=0.08, color=ORANGE if t > 0 else BLUE),
                    DashedLine(ax.c2p(t, 0), p, color=MUTED, stroke_width=2, dash_length=0.07),
                    safe_text(f"{sigma(t):.2f}", size=18, color=ORANGE if t > 0 else BLUE,
                              weight=BOLD).next_to(p, UP if t > 0 else DOWN, buff=0.08).shift(
                        RIGHT * (-0.3 if t > 0 else 0.3)))
        sym = safe_text(r"$\sigma(t) + \sigma(-t) = 1$:  0.88 + 0.12", size=22, color=YELLOW,
                        weight=BOLD).next_to(ax, DOWN, buff=0.5)
        self.play(FadeIn(pts), FadeIn(sym))

    def sigmoid_scale(self) -> None:
        self.beat("56")
        self.start("Regresión logística", "Escalar w: más seguridad", GREEN)
        ax, deco = mini_axes((-3.5, -0.5, 0), 5.5, 3.3, (-1, 1), (0, 1.15), xticks=(-1, -0.5, 0.5, 1),
                             yticks=(0, 0.5, 1), xlabel="$x$", ylabel="$p$", fmt=lambda v: f"{v:g}")
        k = ValueTracker(1.0)
        curve = always_redraw(lambda: ax.plot(lambda x: sigma(k.get_value() * 5 * x),
                                              x_range=[-1, 1, 0.004], color=GREEN, stroke_width=5,
                                              use_smoothing=False))
        ref = DashedVMobject(ax.plot(lambda x: sigma(5 * x), x_range=[-1, 1, 0.004], color=MUTED,
                                     stroke_width=3, use_smoothing=False), num_dashes=40)
        x0 = 0.3
        probe = DashedLine(ax.c2p(x0, 0), ax.c2p(x0, 1.15), color=YELLOW, stroke_width=2.5,
                           dash_length=0.08)
        dot = always_redraw(lambda: Dot(ax.c2p(x0, sigma(k.get_value() * 5 * x0)), radius=0.09,
                                        color=YELLOW))
        cut = Dot(ax.c2p(0, 0.5), radius=0.08, color=INK)
        self.play(Create(ax), FadeIn(deco), FadeIn(ref))
        self.add(curve, dot)
        self.play(FadeIn(probe), GrowFromCenter(cut))
        form = tex(r"P(y = 1\mid x) = \sigma(k\,\mathbf{w}^\top\mathbf{x}),\qquad k = 1,\ 2,\ \dots", size=32,
                   color=GREEN, max_width=6.4).move_to([3.7, 2.0, 0])
        read = always_redraw(lambda: VGroup(
            safe_text(f"$k =$ {k.get_value():.1f}", size=30, color=PURPLE, weight=BOLD),
            safe_text(f"en $x = 0.3$:  $p =$ {sigma(k.get_value() * 5 * x0):.3f}", size=26,
                      color=YELLOW, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([0.6, 0.7, 0], aligned_edge=LEFT))
        self.play(Write(form), FadeIn(read))
        self.play(k.animate.set_value(5.0), run_time=3.0, rate_func=smooth)
        self.play(k.animate.set_value(10.0), run_time=1.6)
        for m in (curve, dot, read):
            m.clear_updaters()
        facts = VGroup(
            safe_text("La frontera ($p = \\frac{1}{2}$) no se mueve: $\\mathbf{w}^\\top\\mathbf{x} = 0$", size=22,
                      color=YELLOW, weight=BOLD),
            safe_text("Sólo cambia la confianza: probabilidades más extremas", size=21),
            safe_text("Con datos separables, crecer $k$ siempre reduce la pérdida", size=21,
                      color=RED, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([3.6, -1.4, 0])
        fit_right(facts, 0.6, 6.95)
        self.play(LaggedStart(*[FadeIn(f, shift=UP * 0.1) for f in facts], lag_ratio=0.35))

    # ------------------------------------------------------------------
    # Pérdida logística con y ∈ {−1, +1}
    # ------------------------------------------------------------------
    def logistic_loss(self) -> None:
        self.beat("57")
        self.start("Pérdida logística", r"Con $y = \pm 1$: una sola fórmula", GREEN)
        L = VGroup(
            tex(r"\hat L(\mathbf{w}) = -\frac{1}{n}\sum_{i=1}^{n}\log P_{\mathbf{w}}(y_i\mid\mathbf{x}_i)",
                size=34, color=INK),
            tex(r"y_i = +1:\quad P_{\mathbf{w}}(y_i\mid\mathbf{x}_i) = \sigma(\mathbf{w}^\top\mathbf{x}_i)",
                size=28, color=ORANGE),
            tex(r"y_i = -1:\quad P_{\mathbf{w}}(y_i\mid\mathbf{x}_i) = 1 - \sigma(\mathbf{w}^\top\mathbf{x}_i)"
                r" = \sigma(-\mathbf{w}^\top\mathbf{x}_i)", size=28, color=BLUE),
            tex(r"\Longrightarrow\ \ \ell(\mathbf{w}, \mathbf{x}_i, y_i) = -\log\sigma\big(y_i\,\mathbf{w}^\top\mathbf{x}_i\big)",
                size=30, color=GREEN),
            tex(r"= \log\big(1 + e^{-y_i\mathbf{w}^\top\mathbf{x}_i}\big)", size=30, color=GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        L[2].shift(RIGHT * 0.0)
        L[4].shift(RIGHT * 1.45)
        L.scale_to_fit_width(6.6).move_to([-3.1, 0.4, 0])
        L.align_to([-6.5, 0, 0], LEFT)
        self.play(Write(L[0]))
        self.play(Write(L[1]))
        self.play(Write(L[2]))
        self.play(Write(L[3]), Write(L[4]))
        ax, deco = mini_axes((3.9, -0.45, 0), 4.6, 3.5, (-3, 3.4), (0, 3.4), xticks=(-3, -2, -1, 1, 2, 3),
                             yticks=(0, 1, 2, 3), xlabel=r"$m=y\mathbf{w}^\top\mathbf{x}$", ylabel="pérdida",
                             xlabel_below=True)
        curve = plot(ax, lambda m: np.logaddexp(0, -m), (-3, 3.4), GREEN, 5)
        asy = DashedLine(ax.c2p(-3, 3), ax.c2p(0, 0), color=MUTED, stroke_width=2.5, dash_length=0.1)
        pts = VGroup(*[VGroup(Dot(ax.c2p(m, np.logaddexp(0, -m)), radius=0.08, color=YELLOW),
                              safe_text(f"{np.logaddexp(0, -m):.2f}", size=19, color=YELLOW, weight=BOLD
                                        ).next_to(ax.c2p(m, np.logaddexp(0, -m)), UR, buff=0.08))
                       for m in (-3, 0, 3)])
        self.play(Create(ax), FadeIn(deco))
        self.play(Create(curve), Create(asy))
        self.play(LaggedStart(*[FadeIn(p) for p in pts], lag_ratio=0.4))
        txt = VGroup(
            safe_text("mal clasificado con seguridad ($m \\ll 0$): casi $-m$", size=19, color=RED),
            safe_text("bien clasificado con seguridad ($m \\gg 0$): casi 0", size=19, color=GREEN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([-3.0, -2.5, 0])
        txt.align_to([-6.5, 0, 0], LEFT)
        self.play(FadeIn(txt))

        self.beat("58")
        self.start("Pérdida logística", "Los seis estudiantes", GREEN)
        rows = [["horas $x_i$", "$y_i$", rf"$z_i = {LOG0:.2f} + {LOG1:.2f}\,x_i$", r"$m_i = y_i z_i$",
                 r"$\ell_i = \log(1 + e^{-m_i})$"]]
        cols = []
        for h, y, z, m, l in zip(HX, HYPM, Z_LOG, M_LOG, LOSS_LOG):
            rows.append([f"{h:g}", f"{y:+.0f}", f"{z:+.2f}", f"{m:+.2f}", f"{l:.3f}"])
            cols.append([INK, ORANGE if y > 0 else BLUE, PURPLE, RED if m < 0 else GREEN, YELLOW])
        rows.append(["promedio", "", "", "", f"{RISK_LOG:.3f}"])
        cols.append([YELLOW, INK, INK, INK, GREEN])
        tbl = table(rows, col_widths=[1.6, 0.9, 3.5, 2.2, 3.1], size=21, row_h=0.46, colors=cols)
        tbl.move_to([0, -0.05, 0])
        self.play(FadeIn(tbl[0]), FadeIn(tbl[-1]))
        self.play(LaggedStart(*[FadeIn(r) for r in tbl[1:-1]], lag_ratio=0.15), run_time=2.2)
        note = safe_text(f"Es la misma pérdida promedio de antes ({LOG_LOSS:.3f}): sólo cambió la manera de escribirla",
                         size=22, color=GREEN, weight=BOLD).move_to([0, -3.15, 0])
        self.play(FadeIn(note))

    # ------------------------------------------------------------------
    # Descenso de gradiente
    # ------------------------------------------------------------------
    def gradient_descent(self) -> None:
        self.beat("61")
        self.start("Descenso de gradiente", "Caminar cuesta abajo", YELLOW)
        f = lambda w: 0.5 * (np.asarray(w) - C_L2) @ A_L2 @ (np.asarray(w) - C_L2)
        ax = Axes(x_range=[-0.5, 5, 1], y_range=[-0.5, 4, 1], x_length=5.5, y_length=4.5,
                  tips=False, axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False})
        ax.move_to([-3.4, -0.45, 0])
        labs = VGroup(tex(r"w^{(1)}", size=24, color=MUTED).next_to(ax.x_axis, RIGHT, buff=0.1),
                      tex(r"w^{(2)}", size=24, color=MUTED).next_to(ax.y_axis, UP, buff=0.1))
        levels = [0.4, 1.2, 2.5, 4.5, 7.0]
        rings = VGroup()
        for k, lv in enumerate(levels):
            pts = level_curve(f, C_L2, lv, n=360)
            rings.add(*clip_runs(ax, np.vstack([pts, pts[:1]]), (-0.5, 5), (-0.5, 4), stroke_color=BLUE,
                                 stroke_width=2.6, stroke_opacity=0.95 - 0.12 * k))
        star = Star(n=5, outer_radius=0.12, color=YELLOW, fill_opacity=1).move_to(ax.c2p(*C_L2))
        self.play(Create(ax), FadeIn(labs))
        self.play(LaggedStart(*[Create(r) for r in rings], lag_ratio=0.1), GrowFromCenter(star))
        p0 = np.array([1.3, 0.7])
        grad = A_L2 @ (p0 - C_L2)
        dot = Dot(ax.c2p(*p0), radius=0.09, color=INK)
        up = Arrow(ax.c2p(*p0), ax.c2p(*(p0 + 0.14 * grad)), buff=0, color=RED, stroke_width=5, tip_length=0.2,
                   max_tip_length_to_length_ratio=0.3)
        down = Arrow(ax.c2p(*p0), ax.c2p(*(p0 - 0.14 * grad)), buff=0, color=GREEN, stroke_width=5, tip_length=0.2,
                     max_tip_length_to_length_ratio=0.3)
        t_up = tex(r"\nabla\hat L(w)", size=26, color=RED).next_to(up.get_end(), DL, buff=0.05)
        t_dn = tex(r"-\nabla\hat L(w)", size=26, color=GREEN).next_to(down.get_end(), UP, buff=0.08)
        algo = VGroup(
            tex(r"\text{Meta: hallar } \mathbf{w} \text{ que minimice } \hat L(\mathbf{w})", size=28,
                max_width=6.6),
            safe_text("Empezar con una estimación inicial de $\\mathbf{w}$", size=22),
            safe_text("Repetir hasta converger:", size=22, weight=BOLD),
            tex(r"\ \ \text{calcular } \nabla\hat L(\mathbf{w}), \text{ el gradiente}", size=26, color=RED),
            tex(r"\ \ \mathbf{w} \leftarrow \mathbf{w} - \eta\,\nabla\hat L(\mathbf{w})", size=32, color=YELLOW),
            safe_text("$\\eta$: tamaño de paso o tasa de aprendizaje", size=21, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.24).move_to([3.6, 0.5, 0])
        fit_right(algo, 0.1, 6.9)
        self.play(FadeIn(dot), FadeIn(algo[0]), FadeIn(algo[1]))
        self.play(GrowArrow(up), FadeIn(t_up), FadeIn(algo[2]), FadeIn(algo[3]))
        note = safe_text("máximo aumento", size=17, color=RED).next_to(t_up, DOWN, buff=0.08)
        self.play(FadeIn(note))
        self.beat("62")
        self.play(GrowArrow(down), FadeIn(t_dn), Write(algo[4]), FadeIn(algo[5]))
        eta = 0.35
        w = p0.copy()
        path = [w.copy()]
        for _ in range(10):
            w = w - eta * (A_L2 @ (w - C_L2))
            path.append(w.copy())
        self.play(FadeOut(up), FadeOut(t_up), FadeOut(note), FadeOut(down), FadeOut(t_dn))
        steps = VGroup()
        for a, b in zip(path[:-1], path[1:]):
            steps.add(Arrow(ax.c2p(*a), ax.c2p(*b), buff=0, color=YELLOW, stroke_width=3.5, tip_length=0.16,
                            max_tip_length_to_length_ratio=0.28))
        dots = VGroup(*[Dot(ax.c2p(*q), radius=0.045, color=YELLOW) for q in path[1:]])
        self.play(LaggedStart(*[AnimationGroup(GrowArrow(s), FadeIn(d)) for s, d in zip(steps, dots)],
                              lag_ratio=0.45), run_time=4.0)
        cnt = safe_text(f"con $\\eta = {eta}$: la pérdida baja en cada paso", size=21, color=YELLOW,
                        weight=BOLD).next_to(algo, DOWN, buff=0.35).align_to(algo, LEFT)
        self.play(FadeIn(cnt))

    def step_size(self) -> None:
        self.beat("63")
        self.start("Descenso de gradiente", r"El tamaño de paso $\eta$ importa", YELLOW)
        w0 = -1.4
        titles = [(r"\eta = 0.5/c", "avanza, pero despacio", BLUE),
                  (r"\eta = 1/c", "¡un solo paso!", GREEN),
                  (r"\eta = 1.9/c", "rebota y converge", ORANGE),
                  (r"\eta = 2.1/c", "se aleja: diverge", RED)]
        panels = VGroup()
        for i, (fac, (tt, cap, col)) in enumerate(zip(ETA_FACTORS, titles)):
            cx = -4.95 + 3.3 * i
            ax, _ = mini_axes((cx, -0.5, 0), 2.9, 3.0, (-3.2, 3.4), (0, 22), xticks=(), yticks=())
            g = plot_clip(ax, lambda w: float(q_loss(w)), (-3.2, 3.4), (0, 22), MUTED, 3.5)
            its = q_iterates(fac, w0, n=6)
            pts = [(w, float(q_loss(w))) for w in its]
            vis = [(w, L) for w, L in pts if L <= 21.5 and -3.2 <= w <= 3.4]
            path = VMobject(stroke_color=col, stroke_width=3).set_points_as_corners(
                [ax.c2p(w, L) for w, L in vis])
            dots = VGroup(*[Dot(ax.c2p(w, L), radius=0.06, color=col) for w, L in vis])
            title = tex(tt, size=28, color=col).next_to(ax, UP, buff=0.18)
            capt = safe_text(cap, size=19, color=col, weight=BOLD).next_to(ax, DOWN, buff=0.22)
            panels.add(VGroup(ax, g, path, dots, title, capt))
        self.play(LaggedStart(*[FadeIn(VGroup(p[0], p[1], p[4])) for p in panels], lag_ratio=0.15))
        for p in panels:
            self.play(Create(p[2]), FadeIn(p[3]), FadeIn(p[5]), run_time=1.5)
        rule = VGroup(
            tex(r"w_{k+1} - w^\star = (1 - \eta\,c)\,(w_k - w^\star)", size=34, color=YELLOW),
            safe_text(f"$c = L''= {Q_CURV:.2f}$ en la parábola de MCO (un parámetro): converge si $|1 - \\eta c| < 1$",
                      size=21, color=MUTED),
        ).arrange(DOWN, buff=0.15).move_to([0, -3.0, 0])
        self.play(FadeIn(rule))

    # ------------------------------------------------------------------
    # La comparación central: parábola contra sigmoide
    # ------------------------------------------------------------------
    def _loss_panel(self, center, color, f, ymax, title, xr=(-4, 6.4)):
        ax, deco = mini_axes(center, 5.6, 2.8, xr, (0, ymax), xticks=(-4, -2, 0, 2, 4, 6),
                             xlabel="$w$")
        g = plot_clip(ax, lambda w: float(f(w)), xr, (0, ymax), color, 5)
        t = safe_text(title, size=22, color=color, weight=BOLD).next_to(ax, UP, buff=0.2)
        return ax, deco, g, t

    def parabola_one_step(self) -> None:
        self.pause_steps()
        self.beat("65")
        self.start("Un parámetro, dos pérdidas", "La parábola: un solo paso", BLUE)
        axL, decoL, gL, tL = self._loss_panel((-3.5, 0.0, 0), BLUE, q_loss, 110,
                                              "Cuadrática (MCO): una parábola")
        axR, decoR, gR, tR = self._loss_panel((3.5, 0.0, 0), GREEN, l_loss, 4.4,
                                              "Logística: sigmoide dentro del log")
        self.play(Create(axL), FadeIn(decoL), Create(axR), FadeIn(decoR), FadeIn(tL), FadeIn(tR))
        self.play(Create(gL), Create(gR))
        star = Star(n=5, outer_radius=0.12, color=YELLOW, fill_opacity=1).move_to(axL.c2p(Q_W, Q_MIN))
        self.play(GrowFromCenter(star))
        t = ValueTracker(0.0)
        dots = VGroup()
        for i, (w0, col) in enumerate(zip(START_W, START_COL)):
            d = Dot(axL.c2p(w0, float(q_loss(w0))), radius=0.1, color=col)
            d.add_updater(lambda m, w0=w0: m.move_to(
                axL.c2p(w0 + t.get_value() * (Q_W - w0), float(q_loss(w0 + t.get_value() * (Q_W - w0))))))
            dots.add(d)
        labs = VGroup(*[safe_text(f"$w_0 = {w0:g}$", size=19, color=col, weight=BOLD
                                  ).next_to(axL.c2p(w0, float(q_loss(w0))), UP if i != 2 else LEFT, buff=0.1)
                        for i, (w0, col) in enumerate(zip(START_W, START_COL))])
        self.play(FadeIn(dots), FadeIn(labs))
        form = VGroup(
            tex(rf"L''(w) = {Q_CURV:.2f}\ \text{{ (constante)}},\quad \eta = 1/L'' = {Q_ETA:.3f}", size=26,
                color=YELLOW, max_width=6.0),
            tex(r"w_1 = w_0 - \frac{L'(w_0)}{L''} = w^\star", size=28, color=YELLOW),
        ).arrange(DOWN, buff=0.12).move_to([-3.5, -2.35, 0])
        self.play(FadeIn(form))
        self.play(t.animate.set_value(1.0), run_time=2.4, rate_func=smooth)
        for d in dots:
            d.clear_updaters()
        res = safe_text("1 paso desde $w_0 = -3,\\ 2\\ \\text{y}\\ 6$", size=22, color=GREEN, weight=BOLD
                        ).next_to(form, DOWN, buff=0.1)
        self.play(FadeIn(res))
        self.par_scene = (axL, axR, gR, tR)
        self.par_left = VGroup(form, res)

    def sigmoid_many_steps(self) -> None:
        self.beat("66")
        axL, axR, gR, tR = self.par_scene
        ks = max(len(p) - 1 for p in L_PATHS)
        k = ValueTracker(0.0)

        def pos(path, v):
            i = min(int(v + 1e-9), len(path) - 1)
            if i >= len(path) - 1:
                return path[-1]
            return path[i] + (v - i) * (path[i + 1] - path[i])

        star = Star(n=5, outer_radius=0.12, color=YELLOW, fill_opacity=1).move_to(axR.c2p(L_W, L_MIN))
        self.play(GrowFromCenter(star))
        dots = VGroup()
        trail = VGroup()
        for path, col in zip(L_PATHS, START_COL):
            d = Dot(axR.c2p(path[0], float(l_loss(path[0]))), radius=0.1, color=col)
            d.add_updater(lambda m, path=path: m.move_to(
                axR.c2p(pos(path, k.get_value()), float(l_loss(pos(path, k.get_value()))))))
            dots.add(d)
            for j, w in enumerate(path[1:], start=1):
                tdot = Dot(axR.c2p(w, float(l_loss(w))), radius=0.035, color=col)
                tdot.set_opacity(0)
                tdot.add_updater(lambda m, j=j: m.set_opacity(0.9 if k.get_value() >= j else 0.0))
                trail.add(tdot)
        labs = VGroup(*[safe_text(f"$w_0 = {path[0]:g}$", size=19, color=col, weight=BOLD
                                  ).next_to(axR.c2p(path[0], float(l_loss(path[0]))), UP if i != 2 else LEFT, buff=0.1)
                        for i, (path, col) in enumerate(zip(L_PATHS, START_COL))])
        form = VGroup(
            tex(rf"\eta = 1/L_{{\max}} = {L_ETA:.2f},\quad L''(w) \le {L_MAX_CURV:.2f}", size=26, color=YELLOW,
                max_width=6.0),
            tex(r"w_{k+1} = w_k - \eta\,L'(w_k)", size=28, color=YELLOW),
        ).arrange(DOWN, buff=0.12).move_to([3.5, -2.35, 0])
        counter = always_redraw(lambda: safe_text(
            f"paso {min(int(k.get_value() + 1e-9), ks)}", size=26, color=INK, weight=BOLD
        ).move_to(axR.c2p(4.3, 2.75)))
        self.add(trail, dots)
        self.play(FadeIn(labs), FadeIn(form), FadeIn(counter))
        self.play(k.animate.set_value(float(ks)), run_time=6.0, rate_func=linear)
        for m in list(dots) + list(trail) + [counter]:
            m.clear_updaters()
        res = VGroup(*[safe_text(f"$w_0 = {p[0]:g}$:  {len(p) - 1} pasos", size=20, color=c, weight=BOLD)
                       for p, c in zip(L_PATHS, START_COL)]).arrange(DOWN, aligned_edge=LEFT, buff=0.1
                                                                      ).move_to(axR.c2p(4.2, 2.3))
        self.remove(counter)
        self.play(FadeIn(res))
        # Curvatura en cada inicio
        curv = safe_text("curvatura $L''(w_0)$:  " + ",  ".join(f"{l_curv(p[0]):.3f}" for p in L_PATHS)
                         + f"  (en el mínimo: {l_curv(L_W):.2f})", size=19, color=MUTED,
                         max_width=6.2).next_to(form, DOWN, buff=0.1)
        self.play(FadeIn(curv))
        self.beat("67")
        why = VGroup(
            safe_text("Aquí la curvatura cambia con $w$: lejos del valle es casi nula", size=21, weight=BOLD),
            safe_text("→ el mismo paso avanza poco: el número de pasos depende del inicio", size=21,
                      color=YELLOW, weight=BOLD, max_width=12.4),
            safe_text("Newton (usa la curvatura local) converge si se parte cerca; lejos puede saltarse el valle",
                      size=19, color=MUTED, max_width=12.4),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([0, -2.55, 0])
        self.play(FadeOut(form), FadeOut(curv), FadeOut(self.par_left))
        self.play(FadeIn(why))

    # ------------------------------------------------------------------
    # SGD
    # ------------------------------------------------------------------
    def minibatch_sgd(self) -> None:
        self.beat("71")
        self.start("Descenso de gradiente estocástico", "Gradiente con pocos datos", YELLOW)
        txt = VGroup(
            tex(r"\hat L(\mathbf{w}) = \frac{1}{n}\sum_{i=1}^{n}\ell(\mathbf{w},\mathbf{x}_i, y_i)"
                r"\ \Longrightarrow\ \nabla\hat L(\mathbf{w}) = \frac{1}{n}\sum_{i=1}^{n}\nabla\ell(\mathbf{w},\mathbf{x}_i, y_i)",
                size=28, max_width=7.4),
            safe_text("Un solo paso exige recorrer todos los datos.", size=22, color=MUTED),
            safe_text("Mejor: estimar el gradiente", size=22, weight=BOLD),
            tex(r"\text{mini-lote de tamaño } b:\quad \nabla\hat L \approx \frac{1}{b}\sum_{i\in B}\nabla\ell(\mathbf{w},\mathbf{x}_i,y_i)",
                size=25, color=TEAL, max_width=7.4),
            tex(r"\text{un solo dato (SGD):}\quad \nabla\hat L \approx \nabla\ell(\mathbf{w},\mathbf{x}_i,y_i)",
                size=25, color=PINK, max_width=7.4),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([-2.6, 0.55, 0])
        txt.align_to([-6.3, 0, 0], LEFT)
        self.play(Write(txt[0]))
        self.play(FadeIn(txt[1]), FadeIn(txt[2]))
        self.play(Write(txt[3]))
        self.play(Write(txt[4]))
        # Seis gradientes por estudiante en β = 0 (flechas) y su promedio
        ax = Axes(x_range=[-1, 1, 1], y_range=[-3.5, 2, 1], x_length=2.4, y_length=4.4, tips=False,
                  axis_config={"color": GRID, "stroke_width": 2, "include_ticks": False}
                  ).move_to([4.2, -0.2, 0])
        a0 = safe_text("$\\partial/\\partial\\beta_0$", size=18, color=MUTED).next_to(ax.x_axis, RIGHT, buff=0.08)
        a1 = safe_text("$\\partial/\\partial\\beta_1$", size=18, color=MUTED).next_to(ax.y_axis, UP, buff=0.08)
        self.play(Create(ax), FadeIn(a0), FadeIn(a1))
        arrows = VGroup()
        for i, (g, y) in enumerate(zip(G_I0, HYPM)):
            arrows.add(Arrow(ax.c2p(0, 0), ax.c2p(*g), buff=0, color=ORANGE if y > 0 else BLUE,
                             stroke_width=2.5, max_tip_length_to_length_ratio=0.12).set_opacity(0.7))
        self.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.15), run_time=2.0)
        lab = safe_text(r"$\nabla\ell_i$ de cada estudiante", size=17, color=MUTED).next_to(ax, DOWN, buff=0.15)
        self.play(FadeIn(lab))
        self.beat("72")
        full = Arrow(ax.c2p(0, 0), ax.c2p(*G_MEAN0), buff=0, color=YELLOW, stroke_width=8,
                     max_tip_length_to_length_ratio=0.12).set_z_index(10)
        mb = Arrow(ax.c2p(0, 0), ax.c2p(*G_MB0), buff=0, color=TEAL, stroke_width=5,
                   max_tip_length_to_length_ratio=0.12).set_z_index(9)
        self.play(GrowArrow(full))
        flab = tex(rf"({G_MEAN0[0]:g},\ {G_MEAN0[1]:.2f})", size=24, color=YELLOW).next_to(
            ax.c2p(*G_MEAN0), LEFT, buff=0.25).shift(UP * 0.4)
        self.play(FadeIn(flab))
        self.play(GrowArrow(mb))
        mlab = tex(rf"({G_MB0[0]:g},\ {G_MB0[1]:.2f})", size=24, color=TEAL).next_to(
            ax.c2p(*G_MB0), RIGHT, buff=0.15)
        note = VGroup(
            safe_text("promedio completo (6 estudiantes)", size=19, color=YELLOW, weight=BOLD),
            safe_text("mini-lote $B = \\{2,\\ 5\\}$: cerca y mucho más barato", size=19, color=TEAL,
                      weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([-2.6, -2.9, 0]).align_to(txt, LEFT)
        self.play(FadeIn(mlab), FadeIn(note))

    def sgd_derivation(self) -> None:
        self.beat("73")
        self.start("SGD para regresión logística", "Gradiente de un dato", GREEN)
        top = tex(r"\ell(\mathbf{w},\mathbf{x}_i,y_i) = -\log\sigma\big(y_i\,\mathbf{w}^\top\mathbf{x}_i\big)",
                  size=34, color=RED).move_to([-2.2, 2.0, 0])
        L = VGroup(
            tex(r"\nabla\ell = -\nabla_{\mathbf{w}}\log\sigma\big(y_i\mathbf{w}^\top\mathbf{x}_i\big)"
                r" = -\frac{\nabla_{\mathbf{w}}\,\sigma\big(y_i\mathbf{w}^\top\mathbf{x}_i\big)}{\sigma\big(y_i\mathbf{w}^\top\mathbf{x}_i\big)}",
                size=28, max_width=8.6),
            tex(r"= -\frac{\sigma(y_i\mathbf{w}^\top\mathbf{x}_i)\,\sigma(-y_i\mathbf{w}^\top\mathbf{x}_i)\,y_i\mathbf{x}_i}"
                r"{\sigma(y_i\mathbf{w}^\top\mathbf{x}_i)}", size=28, max_width=8.6),
            tex(r"= -\,\sigma\big(-y_i\mathbf{w}^\top\mathbf{x}_i\big)\,y_i\mathbf{x}_i", size=32, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.34).move_to([-2.0, 0.35, 0])
        L.align_to(top, LEFT)
        facts = VGroup(
            tex(r"[\log g(a)]' = \frac{g'(a)}{g(a)}", size=26, color=MUTED),
            tex(r"\sigma'(a) = \sigma(a)\big(1-\sigma(a)\big) = \sigma(a)\,\sigma(-a)", size=26, color=MUTED),
            safe_text("y la regla de la cadena", size=20, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([4.6, 0.4, 0])
        facts.scale_to_fit_width(4.4).move_to([4.6, 0.55, 0])
        self.play(Write(top))
        self.play(Write(L[0]), FadeIn(facts[0]))
        self.play(Write(L[1]), FadeIn(facts[1]), FadeIn(facts[2]))
        self.play(Write(L[2]))
        self.beat("74")
        upd = tex(r"\text{Paso de SGD:}\quad \mathbf{w} \leftarrow \mathbf{w} + \eta\,\sigma\big(-y_i\mathbf{w}^\top\mathbf{x}_i\big)\,y_i\mathbf{x}_i",
                  size=34, color=YELLOW, max_width=9.5).move_to([-1.2, -1.6, 0])
        chk = tex(rf"\text{{Estudiante 6 en }}\mathbf{{w}}=\mathbf{{0}}:\ \ \nabla\ell = -\sigma(0)\,(+1)(1,\,6) = "
                  rf"({G_I0[5][0]:g},\ {G_I0[5][1]:g})", size=26, color=MUTED, max_width=9.5
                  ).move_to([-1.2, -2.65, 0])
        self.play(Write(upd))
        self.play(FadeIn(chk))

    def sgd_behavior(self) -> None:
        self.beat("75")
        self.start("SGD para regresión logística", "¿Cuánto se mueve cada dato?", GREEN)
        ax, deco = mini_axes((-3.2, -0.3, 0), 5.6, 3.5, (-6, 6), (0, 1.15), xticks=(-4, -2, 2, 4),
                             yticks=(0, 0.5, 1), xlabel=r"$m=y\mathbf{w}^\top\mathbf{x}$",
                             ylabel=r"$\sigma(-m)$")
        curve = plot(ax, lambda m: sigma(-m), (-6, 6), GREEN, 5)
        self.play(Create(ax), FadeIn(deco), Create(curve))
        upd = tex(r"\mathbf{w} \leftarrow \mathbf{w} + \eta\,\underbrace{\sigma(-m_i)}_{\text{peso}}\,y_i\mathbf{x}_i",
                  size=34, color=YELLOW).move_to([3.4, 1.9, 0])
        self.play(Write(upd))
        cases = [(-4.0, RED, "mal clasificado, con seguridad", r"\to \mathbf{w} \leftarrow \mathbf{w} + \eta\,y_i\mathbf{x}_i"),
                 (4.0, GREEN, "bien clasificado, con seguridad", r"\to \text{cambio} \approx 0\ \ (\text{nunca exactamente})")]
        rows = VGroup()
        for m, col, name, rule in cases:
            p = ax.c2p(m, sigma(-m))
            d = Dot(p, radius=0.1, color=col)
            lab = safe_text(f"$m = {m:+g}$:  peso {sigma(-m):.3f}", size=19, color=col, weight=BOLD
                            ).next_to(p, UP if m < 0 else UR, buff=0.3 if m > 0 else 0.12)
            self.play(GrowFromCenter(d), FadeIn(lab))
            row = VGroup(safe_text(name, size=22, color=col, weight=BOLD),
                         tex(rule, size=26, color=col, max_width=6.4)).arrange(
                DOWN, aligned_edge=LEFT, buff=0.1)
            rows.add(row)
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([3.5, -0.35, 0]).align_to(upd, LEFT)
        self.play(FadeIn(rows[0]))
        self.play(FadeIn(rows[1]))
        zero = safe_text("En $m = 0$ el peso es $\\frac{1}{2}$: como el perceptrón, pero suave", size=20,
                         color=MUTED).next_to(rows, DOWN, buff=0.4)
        fit_right(zero, 1.0, 6.95)
        zero.shift(DOWN * 0.8)
        self.play(FadeIn(zero))

    # ------------------------------------------------------------------
    # Interpretación de la sigmoide
    # ------------------------------------------------------------------
    def log_odds(self) -> None:
        self.beat("79")
        self.start("Interpretación de la sigmoide", "Posteriores, densidades y log-odds", GREEN)
        L = VGroup(
            tex(r"P(y=1\mid x) = \frac{P(x\mid y=1)\,P(y=1)}{P(x)}", size=28),
            tex(r"= \frac{P(x\mid y{=}1)P(y{=}1)}{P(x\mid y{=}1)P(y{=}1) + P(x\mid y{=}{-}1)P(y{=}{-}1)}",
                size=26, max_width=6.8),
            tex(r"= \frac{1}{1 + \exp(-a)} = \sigma(a),\qquad a = \log\frac{P(y=1\mid x)}{P(y=-1\mid x)}",
                size=28, color=GREEN, max_width=6.8),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.4, 1.4, 0])
        fit_right(L, 0.1, 6.9)
        # Dos gaussianas y el posterior
        top, dt = mini_axes((-3.4, 1.2, 0), 5.6, 1.9, (-4, 4), (0, 0.5), xticks=(), yticks=())
        bot, db = mini_axes((-3.4, -1.7, 0), 5.6, 1.9, (-4, 4), (0, 1.1), xticks=(-3, -1, 1, 3),
                            yticks=(0, 0.5, 1), xlabel="$x$")
        pdf = lambda v, m: np.exp(-0.5 * (v - m) ** 2) / np.sqrt(2 * np.pi)
        g1 = plot(top, lambda v: pdf(v, 1.0), (-4, 4), ORANGE, 4.5)
        g0 = plot(top, lambda v: pdf(v, -1.0), (-4, 4), BLUE, 4.5)
        pp = plot(bot, lambda v: sigma(2 * v), (-4, 4), GREEN, 5)
        t1 = safe_text("$P(x\\mid y = +1)$", size=17, color=ORANGE).next_to(top.c2p(1, 0.4), RIGHT, buff=0.25)
        t0 = safe_text("$P(x\\mid y = -1)$", size=17, color=BLUE).next_to(top.c2p(-1, 0.4), LEFT, buff=0.25)
        tp = safe_text("$P(y = 1\\mid x)$", size=17, color=GREEN).next_to(bot.c2p(1.5, 1.05), RIGHT, buff=0.1)
        self.play(Create(top), Create(bot), FadeIn(dt), FadeIn(db))
        self.play(Create(g0), Create(g1), FadeIn(t0), FadeIn(t1))
        self.play(Write(L[0]))
        self.play(Write(L[1]))
        self.play(Write(L[2]), Create(pp), FadeIn(tp))
        self.beat("80")
        x0 = 0.5
        p1, p0, a, post = log_odds_example(x0)
        vl = VGroup(DashedLine(top.c2p(x0, 0), top.c2p(x0, 0.5), color=YELLOW, stroke_width=2.5, dash_length=0.08),
                    DashedLine(bot.c2p(x0, 0), bot.c2p(x0, 1.1), color=YELLOW, stroke_width=2.5, dash_length=0.08),
                    Dot(top.c2p(x0, p1), radius=0.07, color=ORANGE), Dot(top.c2p(x0, p0), radius=0.07, color=BLUE),
                    Dot(bot.c2p(x0, post), radius=0.08, color=GREEN))
        self.play(Create(vl))
        num = tex(rf"x = {x0:g}:\ \ \frac{{{p1:.3f}}}{{{p0:.3f}}} = e^{{{a:.0f}}}\ \Rightarrow\ a = {a:.0f} = 2x,\ \ "
                  rf"P(y{{=}}1\mid x) = \sigma({a:.0f}) = {post:.2f}", size=24, color=YELLOW,
                  max_width=6.8).next_to(L, DOWN, buff=0.4).align_to(L, LEFT)
        key = VGroup(
            safe_text("Lineal + sigmoide  ⇔  log-odds lineales: $a = \\mathbf{w}^\\top\\mathbf{x} + b$", size=21,
                      color=GREEN, weight=BOLD, max_width=6.8),
            safe_text("Ocurre con gaussianas de medias distintas y la misma covarianza:", size=19, color=MUTED, max_width=6.8),
            safe_text("$\\mathbf{w}$ se relaciona con la diferencia de medias (como en Fisher/LDA)", size=19,
                      color=MUTED, max_width=6.8),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).next_to(num, DOWN, buff=0.3).align_to(L, LEFT)
        fit_right(num, 0.1, 6.95)
        fit_right(key, 0.1, 6.95)
        self.play(Write(num))
        self.play(FadeIn(key))
