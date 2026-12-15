"""Genera el guion de grabación desde la misma narración que las notas y el manifiesto.

Cada estado E## de ``narracion.json`` corresponde a un corte de Manim Slides.
El ejercicio (E62) tiene además tres cortes de continuación para revelar las
respuestas; se agrupan con su estado.
"""
from pathlib import Path
import json
import subprocess

ROOT = Path(__file__).resolve().parent
entries = json.loads((ROOT / 'narracion.json').read_text())
manifest = json.loads((ROOT / 'slides/ArbolesBosques.json').read_text())
N = len(entries)
assert N == 63, N


def duration(file):
    return float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries',
                                          'format=duration', '-of', 'default=nw=1:nk=1', str(file)],
                                         text=True))


# Estado de cada corte del manifiesto (los de continuación heredan el anterior).
state_of, anim = [], {}
for slide in manifest['slides']:
    notes = slide['notes']
    key = notes[1:3]
    assert notes.startswith('E') and key in entries, notes[:40]
    if '(continuación)' not in notes.split('\n')[0]:
        e = entries[key]
        assert notes.startswith(f'E{key} · {e["title"]}'), notes[:60]
        assert e['narration'] in notes and e['presenter'] in notes
    f = Path(slide['file'])
    f = f if f.is_absolute() else ROOT / f
    anim[int(key)] = anim.get(int(key), 0.0) + duration(f)
    state_of.append(int(key))
assert sorted(set(state_of)) == list(range(1, N + 1)), 'No usar un render parcial.'
assert state_of == sorted(state_of), 'Orden de estados'

SERIES = 'Árboles y bosques'
VIDEOS = [
    dict(n=1, a=1, b=33, short='Árboles de decisión: regiones, poda e impureza',
         question='¿Cómo puede una pila de preguntas de sí o no aproximar una función?',
         objectives=['Leer un árbol como partición en cajas y como superficie en escalones',
                     'Construir un árbol de regresión con el algoritmo voraz que minimiza el RSS',
                     'Podar con costo-complejidad y elegir α por validación cruzada',
                     'Explicar por qué clasificar con Gini o entropía y no con el error'],
         prereq='media, varianza y la idea de sobreajuste',
         reading='James, Witten, Hastie y Tibshirani, An Introduction to Statistical Learning, cap. 8; '
                 'Hastie, Tibshirani y Friedman, The Elements of Statistical Learning, sec. 9.2; '
                 'CME 250 (Stanford), lección 6.',
         chapters=[(1, 'Portada y objetivos'), (3, 'Dónde viven los árboles'),
                   (4, 'Estratificar el espacio'), (8, 'Un árbol es una superficie en escalones'),
                   (10, 'Árbol contra plano'), (11, 'El objetivo: RSS por cajas'),
                   (13, 'Partición binaria recursiva (voraz)'), (16, 'Particiones imposibles'),
                   (17, 'Sobreajuste y criterios de paro'), (20, 'Poda de costo-complejidad'),
                   (22, 'Validación cruzada para α'), (24, 'Árboles de clasificación'),
                   (25, 'Error, Gini y entropía'), (29, 'La cúpula con tres clases'),
                   (31, 'Árbol contra logística'), (32, 'Ventajas, desventajas e inestabilidad'),
                   (33, 'Resumen')]),
    dict(n=2, a=34, b=63, short='Bagging, bosques aleatorios e introducción a XGBoost',
         question='Si un árbol es inestable, ¿cómo convertimos muchos árboles inestables en un modelo estable?',
         objectives=['Explicar por qué promediar reduce la varianza y cómo ayuda el bootstrap',
                     'Calcular la varianza de un promedio correlacionado y su piso ρσ²',
                     'Estimar el error fuera de la bolsa y la importancia de cada variable',
                     'Escribir la primera ronda de XGBoost: g, h, peso de hoja y ganancia'],
         prereq='el video 1: árboles, RSS, Gini y poda',
         reading='James et al., ISL, cap. 8.2; Breiman (1996) «Bagging predictors» y (2001) '
                 '«Random forests»; Chen y Guestrin (2016) «XGBoost: A scalable tree boosting system»; '
                 'Friedman (1991) «Multivariate adaptive regression splines».',
         chapters=[(34, 'Portada y objetivos'), (36, 'Promediar reduce la varianza'),
                   (38, 'Bootstrap y fuera de la bolsa'), (40, 'Bagging: la superficie se suaviza'),
                   (42, 'Votación y error fuera de la bolsa'), (44, 'Importancia de variables'),
                   (45, 'Correlación y el piso ρσ²'), (48, 'Bosques aleatorios'),
                   (51, 'Bosques en Python'), (52, 'MARS: suavidad y aditividad'),
                   (53, 'Boosting: ajustar residuos'), (56, 'XGBoost: objetivo, Taylor y pesos'),
                   (59, 'El cuenco de dos hojas'), (60, 'Ganancia de un corte'),
                   (61, 'Comparación'), (62, 'Ejercicio'), (63, 'Cierre')]),
]
series_src = (ROOT / 'sections/part_series.py').read_text()
for v in VIDEOS:
    assert v['short'] in series_src, v['short']
    for o in v['objectives']:
        assert o.split(' ', 1)[0] in series_src, o
    assert v['chapters'][0][0] == v['a'] and v['chapters'][-1][0] <= v['b']


def mmss(t):
    t = round(t)
    return f'{t // 60}:{t % 60:02}'


WPS = 2.0                       # 120 palabras por minuto
est = {i: max(anim[i], len(entries[f'{i:02}']['narration'].split()) / WPS + 2.0) for i in anim}


def clock(video, state):
    return sum(est[i] for i in range(video['a'], state))


words = sum(len(e['narration'].split()) for e in entries.values())
total = {v['n']: sum(est[i] for i in range(v['a'], v['b'] + 1)) for v in VIDEOS}

text = f"""# Guion de grabación · {SERIES}

Serie de **dos videos** para YouTube y para clase · Diego Villalba · Facultad de Ciencias, UNAM.
Sigue el hilo argumental de la lección 6 de CME 250 (Stanford): árboles de regresión y
clasificación, poda, bagging y bosques aleatorios; agrega una introducción a XGBoost.

**{N} estados** ({len(manifest['slides'])} cortes del HTML: el ejercicio revela tres respuestas),
con narración completa y notas generadas desde `narracion.json`. El orden se verifica
contra `slides/ArbolesBosques.json`. Las notas del HTML (tecla `S`) contienen este mismo
texto y las indicaciones del presentador.

| Video | Título de YouTube | Estados | Duración estimada |
|---|---|---|---|
"""
for v in VIDEOS:
    text += (f"| {v['n']}/2 | **{SERIES} ({v['n']}/2): {v['short']}** | "
             f"{v['a']:02}–{v['b']:02} | {mmss(total[v['n']])} |\n")
text += f"""
Cada video se puede ver por separado: abre con portada y objetivos y cierra con un
resumen (video 1) o con comparación, ejercicio y cierre (video 2). El texto hablado
completo tiene {words} palabras.

**Tiempos estimados**: cada estado dura lo mayor entre su animación y su narración a
120 palabras por minuto (más dos segundos de transición). Son una guía para el ensayo y
para los capítulos; **reemplázalos por los reales tras grabar**.

## Preparar la grabación

- Abrir el HTML, usar `S` para notas y grabar sólo la presentación.
- Grabar cada video por separado: del estado de portada a su último estado.
- Avanzar, dejar que termine la construcción y explicar el fotograma estable. Durante los
  giros de cámara en 3D, acompañar con la voz el objeto que cambia.
- Las invitaciones a pausar (estados 04, 19, 25 y 62) dejan de 3 a 20 segundos; en el
  ejercicio, avanzar tres veces para revelar las respuestas.
- Si se usa el MP4 en un editor, prolongar los fotogramas estables hasta cubrir la
  narración: el archivo sólo contiene animaciones, sin voz ni música.

"""
for v in VIDEOS:
    title = f"{SERIES} ({v['n']}/2): {v['short']}"
    text += f"## Video {v['n']}/2 · {title}\n\n"
    text += f"**Pregunta guía:** {v['question']}\n\n"
    text += f"**Estados:** {v['a']:02}–{v['b']:02} · **duración estimada:** {mmss(total[v['n']])}\n\n"
    text += "### Capítulos (estimados; pegar en la descripción tras grabar)\n\n```text\n"
    for st, name in v['chapters']:
        text += f"{mmss(clock(v, st))} {name}\n"
    text += "```\n\n"
    text += "### Descripción de YouTube (borrador)\n\n```text\n" + title + "\n\n"
    text += "Qué aprenderás en este video:\n" + "".join(f"• {o}\n" for o in v['objectives'])
    text += f"\nPregunta guía: {v['question']}\n\nNecesitas: {v['prereq']}.\n\n"
    text += "Capítulos:\n" + "".join(f"{mmss(clock(v, st))} {name}\n" for st, name in v['chapters'])
    text += (f"\nLecturas: {v['reading']}\n\nLos datos de jugadores son sintéticos, "
             "inspirados en el ejemplo de salarios de béisbol de ISL.\n\n"
             "Almacenes y Minería de Datos · Facultad de Ciencias, UNAM.\n```\n\n")
text += "## Narración por estado\n\n"
cut = 0
for v in VIDEOS:
    text += f"### Video {v['n']}/2\n\n"
    for i in range(v['a'], v['b'] + 1):
        e = entries[f'{i:02}']
        cuts = [k + 1 for k, s in enumerate(state_of) if s == i]
        where = f"{cuts[0]}" if len(cuts) == 1 else f"{cuts[0]}–{cuts[-1]}"
        text += (f'#### E{i:02} · {e["title"]}\n\n'
                 f'**Inicio estimado:** {mmss(clock(v, i))} del video {v["n"]}. '
                 f'**Animación (MP4 sin voz):** {anim[i]:.1f} s. **Corte del HTML:** {where}.\n\n'
                 f'{e["narration"]}\n\n'
                 f'**Presentador:** {e["presenter"]}\n\n')
text += '''## Supuestos y fuentes para preparar respuestas

- Los 40 jugadores son **sintéticos**: log salario = 5.1 para menos de 4.5 años; si no,
  6.0 o 6.7 según los hits (corte verdadero en 117.5), más ruido normal con desviación
  0.22. Los 2000 jugadores de prueba salen del mismo modelo.
- La versión de nueve estadísticas agrega una habilidad latente observada con ruido en
  hits, carreras, bases y carreras impulsadas; el ruido de la respuesta tiene varianza 0.0625.
- Los árboles, la poda, el bagging, los bosques y el boosting se calculan con el CART en
  NumPy de `sections/data.py`; `validar_calculos.py` contrasta cortes por fuerza bruta, la
  poda por enumeración exhaustiva, la varianza por simulación y XGBoost con SciPy.
- Los errores reportados son de datos de prueba sintéticos; no deben leerse como una
  afirmación general sobre qué método es mejor.
'''
(ROOT / 'guion-youtube.md').write_text(text)
print(f'Guion sincronizado: {N} estados, {len(manifest["slides"])} cortes, {words} palabras; '
      + ', '.join(f'video {k}: {mmss(t)}' for k, t in total.items()) + '.')
