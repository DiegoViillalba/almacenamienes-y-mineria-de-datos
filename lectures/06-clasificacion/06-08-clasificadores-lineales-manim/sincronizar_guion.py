"""Genera el guion desde la misma narración que las notas y el manifiesto final."""
from pathlib import Path
import json
import subprocess

ROOT = Path(__file__).resolve().parent
entries = json.loads((ROOT / 'narracion.json').read_text())
manifest = json.loads((ROOT / 'slides/ClasificadoresLineales.json').read_text())
N = len(entries)
assert N == len(manifest['slides']) == 142, 'No usar un render parcial.'

def timestamp(seconds):
    seconds = round(seconds)
    return f'{seconds // 60:02}:{seconds % 60:02}'

def duration(file):
    return float(subprocess.check_output(['ffprobe','-v','error','-show_entries',
        'format=duration','-of','default=nw=1:nk=1',str(file)],text=True))


# ---------------------------------------------------------------------------
# Serie de tres videos. Títulos y objetivos: mismos textos que sections/part_series.py
# (se comprueba más abajo). Rangos de estados en la numeración final.
# ---------------------------------------------------------------------------
SERIES = 'Clasificadores lineales'
VIDEOS = [
  dict(n=1, a=1, b=46, short='Fronteras de decisión, perceptrón y mínimos cuadrados',
       question='¿Cómo elegimos la mejor recta, y por qué la pérdida cuadrática se queda corta para clasificar?',
       objectives=['Interpretar w y b como dirección y desplazamiento de la frontera',
                   'Formular el aprendizaje como minimizar una pérdida empírica',
                   'Derivar mínimos cuadrados y leerlos como máxima verosimilitud',
                   'Explicar por qué cuadrados falla al clasificar y qué propone Fisher'],
       prereq='producto punto, matrices y derivadas básicas',
       reading='Bishop, Pattern Recognition and Machine Learning, cap. 4 (funciones discriminantes: cuadrados, Fisher, perceptrón); Hastie, Tibshirani y Friedman, The Elements of Statistical Learning, cap. 4.',
       chapters=[(1,'Portada y objetivos'),(3,'Geometría de un clasificador lineal'),(10,'El perceptrón'),
                 (14,'Minimización del riesgo empírico'),(24,'Mínimos cuadrados en forma matricial'),
                 (37,'Máxima verosimilitud y su límite al clasificar'),(39,'Cuando mínimos cuadrados falla'),
                 (41,'Discriminante de Fisher'),(46,'Resumen')]),
  dict(n=2, a=47, b=100, short='Regresión logística, descenso de gradiente y SVM',
       question='¿Qué pérdida sí sirve para clasificar, y cómo se optimiza en la práctica?',
       objectives=['Calcular probabilidades con la sigmoide y escribir la pérdida logística',
                   'Predecir cuántos pasos de gradiente necesita una pérdida según su curvatura',
                   'Distinguir descenso de gradiente, mini-lotes y SGD',
                   'Comparar perceptrón, SVM y regularización L1/L2 como cambios de pérdida'],
       prereq='el video 1: pérdida empírica y mínimos cuadrados',
       reading='Bishop, cap. 4 (modelos probabilísticos discriminativos) y cap. 7 (SVM); Hastie et al., caps. 4 y 12; notas de Stanford CS231n sobre clasificación lineal.',
       chapters=[(47,'Portada y objetivos'),(49,'La función sigmoide'),(57,'Pérdida logística'),
                 (61,'Descenso de gradiente'),(64,'Parábola contra sigmoide: pasos según el inicio'),
                 (71,'Descenso de gradiente estocástico'),(76,'Datos separables e interpretación probabilística'),
                 (81,'Perceptrón y pérdida bisagra'),(86,'Máquinas de soporte vectorial (SVM)'),
                 (94,'Regularización L1 y L2'),(100,'Resumen')]),
  dict(n=3, a=101, b=142, short='Clasificación multiclase, softmax y kernels',
       question='¿Cómo pasamos de 2 clases a K, y qué hacemos cuando una recta no alcanza?',
       objectives=['Extender el clasificador a K clases con softmax y entropía cruzada',
                   'Derivar el gradiente de softmax y compararlo con perceptrón y SVM multiclase',
                   'Evitar desbordamientos numéricos y controlar la temperatura',
                   'Explicar por qué un kernel curva la frontera en x y es lineal en φ(x)'],
       prereq='los videos 1 y 2: pérdida logística y descenso de gradiente',
       reading='Bishop, cap. 4 (regresión logística multiclase) y cap. 6 (métodos de kernel); Hastie et al., cap. 12; notas de Stanford CS231n sobre softmax.',
       chapters=[(101,'Portada y objetivos'),(103,'Más variables y regiones de decisión'),(107,'Más de dos clases'),
                 (109,'Softmax y entropía cruzada'),(115,'Perceptrón y SVM multiclase'),
                 (121,'Estabilidad numérica y temperatura'),(125,'Kernels: fronteras curvas'),
                 (137,'Comparación de métodos y ejercicio'),(142,'Cierre')]),
]
assert VIDEOS[0]['a'] == 1 and VIDEOS[-1]['b'] == N
for u, v in zip(VIDEOS, VIDEOS[1:]):
    assert u['b'] + 1 == v['a']
series_src = (ROOT / 'sections/part_series.py').read_text()
for v in VIDEOS:
    assert v['short'] in series_src, v['short']
    for o in v['objectives']:                      # el verbo y el resto viven en part_series
        assert o.split(' ', 1)[0] in series_src, o
    assert v['chapters'][0][0] == v['a'] and v['chapters'][-1][0] <= v['b']

def mmss(t):
    t = round(t)
    return f'{t // 60}:{t % 60:02}'

anim = {}                       # duración de animación por estado (MP4 sin voz)
for i, slide in enumerate(manifest['slides'], 1):
    f = Path(slide['file']); f = f if f.is_absolute() else ROOT / f
    anim[i] = duration(f)
WPS = 2.0                       # 120 palabras/min
est = {i: max(anim[i], len(entries[f'{i:02}']['narration'].split()) / WPS + 2.0) for i in anim}
def clock(video, state):        # inicio estimado del estado dentro del video narrado
    return sum(est[i] for i in range(video['a'], state))

words = sum(len(e['narration'].split()) for e in entries.values())
total = {v['n']: sum(est[i] for i in range(v['a'], v['b'] + 1)) for v in VIDEOS}

text = f"""# Guion de grabación · {SERIES}

Serie de **tres videos** para YouTube y para clase · Diego Villalba · Facultad de Ciencias, UNAM.

**{N} estados**, con narración completa y notas generadas desde `narracion.json`.
El orden se verifica contra `slides/ClasificadoresLineales.json`. Las notas del
HTML contienen este mismo texto y las indicaciones del presentador. Los títulos,
objetivos y preguntas guía de cada video viven en `sections/part_series.py`.

| Video | Título de YouTube | Estados | Duración estimada |
|---|---|---|---|
"""
for v in VIDEOS:
    text += f"| {v['n']}/3 | **{SERIES} ({v['n']}/3): {v['short']}** | {v['a']:02}–{v['b']:02} | {mmss(total[v['n']])} |\n"
text += f"""
Cada video se puede ver por separado: abre con portada y objetivos, y cierra
con un resumen que enlaza con el siguiente (el video 3 cierra con las cinco ideas
y el ejercicio). El texto hablado completo contiene {words} palabras.

**Tiempos estimados**: cada estado dura lo mayor entre su animación y su narración
a 120 palabras por minuto (más dos segundos de transición). Son una guía para el
ensayo y para armar los capítulos; **reemplázalos por los reales tras grabar**.

## Preparar la grabación

- Abrir el HTML, usar `S` para notas y grabar únicamente la presentación.
- Grabar cada video por separado: empezar en el estado indicado (portada) y terminar en su resumen.
- Avanzar al estado indicado, dejar que termine la construcción y explicar
  su fotograma estable. Durante los giros, acompañar el objeto que cambia.
- Las invitaciones a pausar (estados «Predice» y las de cada bloque) dejan 3–20 segundos; no insertar minutos de silencio.
- Si se usa el MP4 en un editor, prolongar sus fotogramas estables hasta cubrir
  la narración. El archivo sólo contiene animaciones, sin pista de voz ni música.
- Mantener libres los gráficos y la columna derecha al colocar cámara o subtítulos.

"""
for v in VIDEOS:
    title = f"{SERIES} ({v['n']}/3): {v['short']}"
    text += f"## Video {v['n']}/3 · {title}\n\n"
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
    text += f"\nLecturas: {v['reading']}\n\nAlmacenes y Minería de Datos · Facultad de Ciencias, UNAM.\n```\n\n"
text += "## Narración por estado\n\n"
for v in VIDEOS:
    text += f"### Video {v['n']}/3\n\n"
    for i in range(v['a'], v['b'] + 1):
        key = f'{i:02}'
        e = entries[key]
        slide = manifest['slides'][i - 1]
        assert slide['notes'].startswith(f'E{key} · {e["title"]}'), (i, slide['notes'][:70])
        assert e['narration'] in slide['notes'] and e['presenter'] in slide['notes']
        text += (f'#### E{key} · {e["title"]}\n\n'
                 f'**Inicio estimado:** {mmss(clock(v, i))} del video {v["n"]}. '
                 f'**Animación (MP4 sin voz):** {anim[i]:.1f} s. **Pausa del HTML:** {i}.\n\n'
                 f'{e["narration"]}\n\n'
                 f'**Presentador:** {e["presenter"]}\n\n')
text += '''## Supuestos y fuentes para preparar respuestas

La [revisión editorial](revision-youtube.md) recoge los supuestos de rango,
separación, Fisher/LDA, regularización y kernels, con referencias a los capítulos
del libro y fuentes técnicas. `validar_calculos.py` contrasta los ejemplos con
SVD y un optimizador independiente de Newton. No se deduce capacidad de
generalización de los aciertos de entrenamiento mostrados.
'''
(ROOT/'guion-youtube.md').write_text(text)
print(f'Guion sincronizado: {N} estados, {words} palabras; duración estimada ' + ', '.join(f'v{k}: {mmss(t)}' for k, t in total.items()) + '.')
