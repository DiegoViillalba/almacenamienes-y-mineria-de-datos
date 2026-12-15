"""Genera el guion de YouTube desde la misma narración que las notas y el manifiesto final."""
from pathlib import Path
import json
import subprocess

ROOT = Path(__file__).resolve().parent
entries = json.loads((ROOT / 'narracion.json').read_text())
KEYS = list(entries)
manifest = json.loads((ROOT / 'slides/RedesNeuronales.json').read_text())
N = len(entries)
assert N == len(manifest['slides']), 'No usar un render parcial.'
num = {k: i for i, k in enumerate(KEYS, start=1)}


def duration(file):
    return float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries',
                                          'format=duration', '-of', 'default=nw=1:nk=1', str(file)], text=True))


# ---------------------------------------------------------------------------
# Serie de tres videos. Títulos y objetivos: mismos textos que sections/part_series.py
# (se comprueba más abajo). Capítulos por clave de narración.
# ---------------------------------------------------------------------------
SERIES = 'Redes neuronales'
VIDEOS = [
    dict(n=1, a='v1_portada', b='v1_resumen',
         short='De la neurona a la red: activaciones, capas y aproximación universal',
         question='Ninguna recta separa Baarle. ¿Qué le falta a un clasificador lineal para lograrlo?',
         objectives=['Calcular la salida de una neurona y leerla como un hiperplano',
                     'Nombrar capas, unidades, profundidad y ancho de una red hacia adelante',
                     'Demostrar que sin activación cualquier red profunda es lineal',
                     'Explicar cómo ReLU dobla el plano y por qué la profundidad multiplica regiones'],
         prereq='el video de clasificadores lineales: el puntaje wᵀx + b y la sigmoide',
         reading='Goodfellow, Bengio y Courville, Deep Learning, cap. 6 (redes hacia adelante); Bishop, Pattern Recognition and Machine Learning, cap. 5; S. Wang, CME 250 Lecture 8 «Neural Networks» (Stanford, 2019).',
         chapters=[('v1_portada', 'Portada y objetivos'), ('puente_modelos', 'De los modelos lineales a las redes'),
                   ('neurona_biologica', 'La neurona'), ('activaciones', 'Funciones de activación'),
                   ('hiperplano', 'Una neurona es un hiperplano'), ('terminos_flujo', 'Capas, profundidad y ancho'),
                   ('baarle_historia', 'Baarle: una frontera imposible'),
                   ('v1_predice', 'Capas lineales: lineal ∘ lineal = lineal'), ('relu_recta', 'ReLU: doblar el plano'),
                   ('uat_demo', 'Aproximación universal'), ('profundidad_sierra', 'Profundidad contra ancho'),
                   ('v1_resumen', 'Resumen')]),
    dict(n=2, a='v2_portada', b='v2_resumen',
         short='Aprender una red: salidas, pérdidas y retropropagación',
         question='¿De dónde salen los 337 números de la red, y cómo se calcula el gradiente de cada uno?',
         objectives=['Escribir una red en forma matricial y contar sus parámetros',
                     'Elegir la salida y la pérdida: lineal, sigmoide o softmax',
                     'Calcular a mano un paso hacia adelante y uno hacia atrás',
                     'Reconocer la no convexidad y el gradiente que se desvanece'],
         prereq='el video 1/3 y el descenso de gradiente de clasificadores lineales',
         reading='Goodfellow et al., caps. 6.2–6.5 (salidas, costos y retropropagación) y 8 (optimización); Nielsen, Neural Networks and Deep Learning, caps. 2 y 5; CME 250 Lecture 8.',
         chapters=[('v2_portada', 'Portada y objetivos'), ('red_arquitectura', 'La red en forma matricial'),
                   ('salidas', 'Funciones de salida'), ('red_capa1', 'La red de Baarle por dentro'),
                   ('red_representacion', 'Representación aprendida'), ('costo', 'Funciones de costo'),
                   ('convexidad_tabla', 'No convexidad'), ('v2_predice', 'Entrenamiento época por época'),
                   ('descenso', 'Descenso por gradiente'), ('bp_adelante', 'Retropropagación a mano'),
                   ('bp_capas', 'Retropropagación por capas'), ('desvanece', 'Gradiente que se desvanece'),
                   ('codigo', 'PyTorch y scikit-learn'), ('v2_resumen', 'Resumen')]),
    dict(n=3, a='v3_portada', b='cierre',
         short='Redes convolucionales y recurrentes',
         question='Si la entrada es una foto o una frase, ¿qué estructura debe respetar la red?',
         objectives=['Calcular una convolución, el tamaño de su salida y su pooling',
                     'Contar los pesos de una CNN y compararlos con una red densa',
                     'Seguir las dimensiones de LeNet-5 y la idea de ResNet',
                     'Desplegar una red recurrente en el tiempo y explicar por qué existe la LSTM'],
         prereq='los videos 1/3 y 2/3: capas, ReLU y retropropagación',
         reading='Goodfellow et al., caps. 9 (redes convolucionales) y 10 (modelos secuenciales); notas de Stanford CS231n; C. Olah, «Understanding LSTM Networks» (2015); CME 250 Lecture 8.',
         chapters=[('v3_portada', 'Portada y objetivos'), ('cnn_aplanar', 'Imágenes como entrada'),
                   ('cnn_convolucion', 'Convolución'), ('cnn_canales', 'Canales, filtros y tamaño de salida'),
                   ('cnn_pooling', 'Pooling'), ('cnn_pila', 'La pila de una CNN'), ('cnn_lenet', 'LeNet-5'),
                   ('cnn_arquitecturas', 'AlexNet, VGG, ResNet y U-Net'), ('rnn_secuencias', 'Datos secuenciales'),
                   ('rnn_desplegar', 'Redes recurrentes'), ('rnn_lstm', 'LSTM'), ('historia', 'Historia breve'),
                   ('xor_ejercicio', 'Ejercicio: XOR'), ('cierre', 'Cierre de la serie')]),
]
for v in VIDEOS:
    v['ia'], v['ib'] = num[v['a']], num[v['b']]
assert VIDEOS[0]['ia'] == 1 and VIDEOS[-1]['ib'] == N
for u, v in zip(VIDEOS, VIDEOS[1:]):
    assert u['ib'] + 1 == v['ia']
series_src = (ROOT / 'sections/part_series.py').read_text()
for v in VIDEOS:
    assert v['short'] in series_src, v['short']
    for o in v['objectives']:                      # el verbo vive en part_series
        assert o.split(' ', 1)[0] in series_src, o
    assert v['chapters'][0][0] == v['a'] and num[v['chapters'][-1][0]] <= v['ib']
    assert [num[k] for k, _ in v['chapters']] == sorted(num[k] for k, _ in v['chapters'])


def mmss(t):
    t = round(t)
    return f'{t // 60}:{t % 60:02}'


anim = {}                       # duración de animación por estado (MP4 sin voz)
for i, slide in enumerate(manifest['slides'], 1):
    f = Path(slide['file'])
    f = f if f.is_absolute() else ROOT / f
    anim[i] = duration(f)
WPS = 2.0                       # 120 palabras/min
est = {i: max(anim[i], len(entries[KEYS[i - 1]]['narration'].split()) / WPS + 2.0) for i in anim}


def clock(video, state):        # inicio estimado del estado dentro del video narrado
    return sum(est[i] for i in range(video['ia'], state))


words = sum(len(e['narration'].split()) for e in entries.values())
total = {v['n']: sum(est[i] for i in range(v['ia'], v['ib'] + 1)) for v in VIDEOS}

text = f"""# Guion de grabación · {SERIES}

Serie de **tres videos** para YouTube y para clase · Diego Villalba · Facultad de Ciencias, UNAM.

**{N} estados**, con narración completa y notas generadas desde `narracion.json`.
El orden se verifica contra `slides/RedesNeuronales.json`. Las notas del HTML
contienen este mismo texto y las indicaciones del presentador. Los títulos,
objetivos y preguntas guía de cada video viven en `sections/part_series.py`.

| Video | Título de YouTube | Estados | Duración estimada |
|---|---|---|---|
"""
for v in VIDEOS:
    text += (f"| {v['n']}/3 | **{SERIES} ({v['n']}/3): {v['short']}** | {v['ia']:02}–{v['ib']:02} | "
             f"{mmss(total[v['n']])} |\n")
text += f"""
Cada video se puede ver por separado: abre con portada y objetivos, y cierra
con un resumen que enlaza con el siguiente (el video 3 cierra con el ejercicio
XOR y las seis ideas de la serie). Cada video tiene una pausa «Predice antes de
ver». El texto hablado completo contiene {words} palabras.

**Tiempos estimados**: cada estado dura lo mayor entre su animación y su narración
a 120 palabras por minuto (más dos segundos de transición). Son una guía para el
ensayo y para armar los capítulos; **reemplázalos por los reales tras grabar**.

## Preparar la grabación

- Abrir el HTML, usar `S` para notas y grabar únicamente la presentación.
- Grabar cada video por separado: empezar en su portada y terminar en su resumen.
- Avanzar al estado indicado, dejar que termine la construcción y explicar
  su fotograma estable. Durante las transformaciones, acompañar el objeto que cambia.
- En las pausas «Predice» dejar 3–20 segundos; no insertar minutos de silencio.
- Si se usa el MP4 en un editor, prolongar sus fotogramas estables hasta cubrir
  la narración. El archivo sólo contiene animaciones, sin pista de voz ni música.
- Mantener libres los gráficos y la columna derecha al colocar cámara o subtítulos.

"""
for v in VIDEOS:
    title = f"{SERIES} ({v['n']}/3): {v['short']}"
    text += f"## Video {v['n']}/3 · {title}\n\n"
    text += f"**Pregunta guía:** {v['question']}\n\n"
    text += f"**Estados:** {v['ia']:02}–{v['ib']:02} · **duración estimada:** {mmss(total[v['n']])}\n\n"
    text += "### Capítulos (estimados; pegar en la descripción tras grabar)\n\n```text\n"
    for key, name in v['chapters']:
        text += f"{mmss(clock(v, num[key]))} {name}\n"
    text += "```\n\n"
    text += "### Descripción de YouTube (borrador)\n\n```text\n" + title + "\n\n"
    text += "Qué aprenderás en este video:\n" + "".join(f"• {o}\n" for o in v['objectives'])
    text += f"\nPregunta guía: {v['question']}\n\nNecesitas: {v['prereq']}.\n\n"
    text += "Capítulos:\n" + "".join(f"{mmss(clock(v, num[k]))} {name}\n" for k, name in v['chapters'])
    text += f"\nLecturas: {v['reading']}\n\nAlmacenes y Minería de Datos · Facultad de Ciencias, UNAM.\n```\n\n"
text += "## Narración por estado\n\n"
for v in VIDEOS:
    text += f"### Video {v['n']}/3\n\n"
    for i in range(v['ia'], v['ib'] + 1):
        key = KEYS[i - 1]
        e = entries[key]
        slide = manifest['slides'][i - 1]
        assert slide['notes'].startswith(f'E{i:02} · {e["title"]}'), (i, slide['notes'][:70])
        assert e['narration'] in slide['notes'] and e['presenter'] in slide['notes']
        text += (f'#### E{i:02} · {e["title"]}\n\n'
                 f'**Inicio estimado:** {mmss(clock(v, i))} del video {v["n"]}. '
                 f'**Animación (MP4 sin voz):** {anim[i]:.1f} s. **Pausa del HTML:** {i}.\n\n'
                 f'{e["narration"]}\n\n'
                 f'**Presentador:** {e["presenter"]}\n\n')
text += '''## Supuestos y fuentes para preparar respuestas

La [revisión editorial](revision-youtube.md) recoge los supuestos del mapa
estilizado, del entrenamiento, del teorema de aproximación universal y de las
arquitecturas, con sus fuentes. `validar_calculos.py` recalcula todos los números
que aparecen en pantalla de forma independiente. Los porcentajes de Baarle son
de entrenamiento; no se afirma capacidad de generalización.
'''
(ROOT / 'guion-youtube.md').write_text(text)
print(f'Guion sincronizado: {N} estados, {words} palabras; duración estimada '
      + ', '.join(f'v{k}: {mmss(t)}' for k, t in total.items()) + '.')
