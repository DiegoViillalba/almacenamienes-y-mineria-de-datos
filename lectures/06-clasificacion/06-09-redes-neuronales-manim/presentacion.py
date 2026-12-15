"""Serie de tres videos «Redes neuronales» con Manim Slides (mismo estilo que «Clasificadores lineales»).

Video 1 · De la neurona a la red: puente desde los modelos lineales, la neurona y
sus activaciones, el hiperplano, la terminología de una red hacia adelante,
Baarle, el colapso de las capas lineales, ReLU como bisagra, aproximación
universal y profundidad contra ancho.

Video 2 · Aprender una red: forma matricial, funciones de salida, la red de
Baarle por dentro, funciones de costo, no convexidad, entrenamiento, descenso
de gradiente, retropropagación (a mano y por capas), gradiente que se
desvanece e implementación.

Video 3 · CNN y RNN: aplanar contra convolucionar, canales, tamaño de salida,
pooling, la pila de una CNN, LeNet-5, arquitecturas y ResNet; datos
secuenciales, RNN desplegada, memoria que se desvanece, LSTM; historia,
ejercicio XOR y cierre.

Para iterar sobre algunos actos: ``CLS_PARTS=2,3 manim-slides render -ql ...``
(nunca exportar un render parcial como entrega).
"""
from __future__ import annotations

import os

from manim import ManimColor
from manim_slides import Slide

from sections.base import BaseSlide
from sections.part01_neuron import NeuronSection
from sections.part02_baarle import BaarleSection
from sections.part03_relu import ReluSection
from sections.part04_network import NetworkSection
from sections.part05_training import TrainingSection
from sections.part06_cnn import CnnSection
from sections.part07_close import CloseSection
from sections.part_bridge import BridgeSection
from sections.part_cnn2 import Cnn2Section
from sections.part_learn import LearnSection
from sections.part_rnn import RnnSection
from sections.part_series import SeriesSection
from sections.part_uat import UATSection
from sections.theme import BG


class RedesNeuronales(
    BaseSlide,
    SeriesSection,
    BridgeSection,
    NeuronSection,
    BaarleSection,
    ReluSection,
    UATSection,
    NetworkSection,
    LearnSection,
    TrainingSection,
    CnnSection,
    Cnn2Section,
    RnnSection,
    CloseSection,
    Slide,
):
    # ---------------------------------------------------------- video 1
    def act_baarle(self) -> None:
        self.story()
        self.points()
        self.logistic()
        self.beat("v1_predice")
        self.predict_pause(
            1, ["Apilamos capas: 2 → 16 → 16 → 1, con 337 parámetros…",
                "…pero sin función de activación entre ellas."],
            "¿Qué exactitud tendrá en Baarle?",
            ["Casi 100 %: más capas, más poder",
             "La misma que la regresión logística (≈ 75 %)",
             "Menos que decir siempre «Países Bajos» (65 %)"])
        self.collapse_layers()

    # ---------------------------------------------------------- video 2
    def act_network(self) -> None:
        self.architecture()
        self.arch_matrix()
        self.outputs()
        self.first_layer()
        self.regions()
        self.decision()
        self.representation_morph()

    def act_learning(self) -> None:
        self.cost()
        self.convexity()
        self.landscape()
        self.beat("v2_predice")
        self.predict_pause(
            2, ["Pesos al azar, 4 000 puntos de Baarle, entropía cruzada y Adam."],
            "¿Qué parte del mapa aprenderá primero la red?",
            ["Los enclaves pequeños: son los errores más llamativos",
             "El sur: es casi una recta y abarca muchos puntos",
             "Todo a la vez, al mismo ritmo"])
        self.train_movie()
        self.gradient_descent()
        self.backprop()
        self.chain_rule()
        self.bp_layers()
        self.vanishing()
        self.code()

    # ---------------------------------------------------------- video 3
    def act_cnn(self) -> None:
        self.flatten_problem()
        self.convolution()
        self.conv_channels()
        self.conv_size()
        self.pooling()
        self.cnn_stack()
        self.lenet()
        self.archs()
        self.resnet()

    def act_rnn(self) -> None:
        self.rnn_sequences()
        self.rnn_unfold()
        self.beat("v3_predice")
        self.predict_pause(
            3, ["RNN escalar: $h_t = \\tanh(x_t + 0.5\\,h_{t-1})$, con $h_0 = 0$.",
                "Entrada $x = (1, 0, 0, 0)$: un solo pulso al inicio."],
            "¿Cuánto valdrá $h_4$ comparado con $h_1$?",
            ["Lo mismo: la red guarda el pulso intacto",
             "Cerca de la mitad en cada paso: casi se borra",
             "Crece: la recurrencia lo amplifica"])
        self.rnn_numbers()
        self.rnn_types()
        self.lstm()
        self.timeline()

    def construct(self) -> None:
        self.camera.background_color = ManimColor(BG)
        acts = [
            self.start_video_1,     # 1 · portada y objetivos del video 1
            self.bridge,            # 2 · de los modelos lineales a las redes
            self.neuron_act,        # 3 · neurona, activaciones e hiperplano
            self.terminology,       # 4 · composición, capas, profundidad y ancho
            self.act_baarle,        # 5 · Baarle y el colapso de lo lineal
            self.relu_act,          # 6 · ReLU: doblar el plano
            self.uat,               # 7 · aproximación universal y profundidad
            self.end_video_1,       # · resumen 1, portada y objetivos 2
            self.act_network,       # 9 · la red de Baarle por dentro
            self.act_learning,      # 10 · costo, entrenamiento y retropropagación
            self.end_video_2,       # · resumen 2, portada y objetivos 3
            self.act_cnn,           # 12 · redes convolucionales
            self.act_rnn,           # 13 · redes recurrentes e historia
            self.close,             # 14 · ejercicio XOR y cierre
        ]
        wanted = os.environ.get("CLS_PARTS")
        chosen = {int(x) for x in wanted.split(",")} if wanted else None
        self.partial = chosen is not None
        for i, act in enumerate(acts, start=1):
            if chosen is None or i in chosen:
                if self.branding is None and i > 1:
                    self.add_branding()
                act()
        self.wait(0.6)
