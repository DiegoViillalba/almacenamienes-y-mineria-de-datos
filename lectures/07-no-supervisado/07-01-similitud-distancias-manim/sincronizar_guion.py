"""Genera el guion de YouTube desde la narración y el manifiesto final."""
from pathlib import Path
import json
import subprocess

ROOT = Path(__file__).resolve().parent
entries = json.loads((ROOT / 'narracion.json').read_text())
manifest = json.loads((ROOT / 'slides/AprendizajeNoSupervisado.json').read_text())
KEYS = list(entries)
N = len(entries)
assert N == len(manifest['slides']), 'No usar un render parcial.'
IDX = {k: i for i, k in enumerate(KEYS, 1)}


def duration(file):
    return float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries',
                                          'format=duration', '-of', 'default=nw=1:nk=1',
                                          str(file)], text=True))


# Títulos y objetivos: mismos textos que sections/part_series.py (se comprueba abajo).
SERIES = 'Aprendizaje no supervisado'
VIDEOS = [
    dict(n=1, a='v1-portada', b='v1-resumen', short='Similitud y distancias',
         question='Sin etiquetas, ¿qué significa que dos casos se parezcan?',
         objectives=['Distinguir aprendizaje supervisado y no supervisado, y sus dos tareas',
                     'Enunciar los cuatro axiomas de métrica y la regla rota que motiva cada uno',
                     'Separar medida, distancia, similitud y desempeño',
                     'Explicar cómo la escala, la correlación y la dirección cambian quién es vecino'],
         prereq='vectores, normas y estadística descriptiva',
         reading='James, Witten, Hastie y Tibshirani, An Introduction to Statistical Learning, cap. 12 (aprendizaje no supervisado); Aggarwal, Data Mining: The Textbook, cap. 3 (similitud y distancias); capítulo «Similitud y distancias» del libro del curso.',
         chapters=[('v1-portada', 'Portada y objetivos'),
                   ('intro-01', 'Supervisado contra no supervisado'),
                   ('intro-03', 'Dos tareas: agrupar y reducir'),
                   ('ana-02', '¿Quién se parece más a Ana?'),
                   ('medir-01', 'Qué significa medir'),
                   ('medir-03', 'Tres reglas rotas'),
                   ('medir-06', 'Los cuatro axiomas de una métrica'),
                   ('conc-01', 'Para qué sirven los axiomas'),
                   ('conc-03', 'Medida, distancia, similitud y desempeño'),
                   ('geo-01', 'Minkowski y la bola unitaria'),
                   ('geo-05', 'Escala y Mahalanobis'),
                   ('v3d-01', 'Coseno en 3D'),
                   ('v3d-04', 'Proyectar crea vecinos falsos'),
                   ('cierre-01', 'Gower y el reto'),
                   ('v1-resumen', 'Resumen')]),
    dict(n=2, a='v2-portada', b='v2-resumen', short='Agrupamiento: k-medias y jerárquico',
         question='¿Cómo encontrar grupos que nadie etiquetó, y cuántos hay?',
         objectives=['Formular k-medias como minimizar la variación dentro de los grupos',
                     'Ejecutar el algoritmo de Lloyd a mano y explicar por qué converge',
                     'Construir y cortar un dendrograma con distintos enlaces',
                     'Elegir entre k-medias, jerárquico y mezclas según la forma de los datos'],
         prereq='el video 1: distancia euclidiana y escala',
         reading='James et al., An Introduction to Statistical Learning, sec. 12.4 (k-medias y jerárquico); Hastie, Tibshirani y Friedman, The Elements of Statistical Learning, sec. 14.3; Arthur y Vassilvitskii (2007), k-means++.',
         chapters=[('v2-portada', 'Portada y objetivos'),
                   ('km-01', 'Qué hace bueno a un agrupamiento'),
                   ('km-02', 'La variación dentro de un grupo'),
                   ('km-04', 'Por qué no se prueban todas las particiones'),
                   ('km-05', 'Algoritmo de Lloyd'),
                   ('km-08', 'Por qué converge'),
                   ('km-09', 'Mínimos locales y k-means++'),
                   ('km-11', 'Cuántos grupos: el codo'),
                   ('km-12', 'k-medias en 3D'),
                   ('km-13', 'Supuestos: escala y forma'),
                   ('km-15', 'Agrupamiento suave: mezclas gaussianas'),
                   ('hier-01', 'Agrupamiento jerárquico'),
                   ('hier-04', 'Leer y cortar un dendrograma'),
                   ('hier-06', 'Tipos de enlace'),
                   ('hier-08', 'Comparación'),
                   ('v2-resumen', 'Resumen')]),
    dict(n=3, a='v3-portada', b='cierre-06', short='Reducción de dimensión: PCA y UMAP',
         question='Con cientos de variables, ¿cómo ver los datos sin perder lo importante?',
         objectives=['Explicar por qué las distancias se concentran en alta dimensión',
                     'Derivar la primera componente principal como la dirección de máxima varianza',
                     'Leer cargas, puntajes y el gráfico de sedimentación (SVD)',
                     'Contrastar PCA (lineal, global) con UMAP (vecindarios locales)'],
         prereq='los videos 1 y 2: distancias y k-medias',
         reading='James et al., An Introduction to Statistical Learning, sec. 12.2 (PCA); Beyer et al. (1999), When is «nearest neighbor» meaningful?; McInnes, Healy y Melville (2018), UMAP; capítulo «t-SNE y UMAP» del libro del curso.',
         chapters=[('v3-portada', 'Portada y objetivos'),
                   ('dim-01', 'La maldición de la dimensión'),
                   ('dim-05', 'Las distancias se concentran'),
                   ('pca-01', 'PCA: la sombra más extendida'),
                   ('pca-03', 'Máxima varianza, mínimo error'),
                   ('pca-04', 'Formalización: vectores propios'),
                   ('pca-06', 'PCA en 3D'),
                   ('pca-08', 'SVD'),
                   ('pca-09', 'Cargas y gráfico de sedimentación'),
                   ('pca-11', 'Escalar antes de PCA'),
                   ('pca-12', 'El límite lineal de PCA'),
                   ('umap-01', 'UMAP: vecindarios locales'),
                   ('umap-05', 'El grafo difuso y el dibujo'),
                   ('cierre-05', 'Mapa de la unidad y ticket')]),
]
for v in VIDEOS:
    v['ia'], v['ib'] = IDX[v['a']], IDX[v['b']]
assert VIDEOS[0]['ia'] == 1 and VIDEOS[-1]['ib'] == N
for u, v in zip(VIDEOS, VIDEOS[1:]):
    assert u['ib'] + 1 == v['ia']
series_src = (ROOT / 'sections/part_series.py').read_text()
for v in VIDEOS:
    assert v['short'] in series_src, v['short']
    for o in v['objectives']:
        assert o.split(' ', 1)[0] in series_src, o
    assert v['chapters'][0][0] == v['a']


def mmss(t):
    t = round(t)
    return f'{t // 60}:{t % 60:02}'


anim = {}
for i, slide in enumerate(manifest['slides'], 1):
    f = Path(slide['file'])
    f = f if f.is_absolute() else ROOT / f
    anim[i] = duration(f)
WPS = 2.0                       # 120 palabras por minuto
est = {i: max(anim[i], len(entries[KEYS[i - 1]]['narration'].split()) / WPS + 2.0) for i in anim}


def clock(video, state):
    return sum(est[i] for i in range(video['ia'], state))


words = sum(len(e['narration'].split()) for e in entries.values())
total = {v['n']: sum(est[i] for i in range(v['ia'], v['ib'] + 1)) for v in VIDEOS}

text = f"""# Guion de grabación · {SERIES}

Serie de **tres videos** para YouTube y para clase · Diego Villalba · Facultad de Ciencias, UNAM.

**{N} estados**, con narración completa y notas generadas desde `narracion.json`.
El orden se verifica contra `slides/AprendizajeNoSupervisado.json`. Las notas del
HTML contienen este mismo texto y las indicaciones del presentador. Los títulos,
objetivos y preguntas guía de cada video viven en `sections/part_series.py`.

| Video | Título de YouTube | Estados | Duración estimada |
|---|---|---|---|
"""
for v in VIDEOS:
    text += (f"| {v['n']}/3 | **{SERIES} ({v['n']}/3): {v['short']}** | "
             f"{v['ia']:02}–{v['ib']:02} | {mmss(total[v['n']])} |\n")
text += f"""
Cada video se puede ver por separado: abre con portada y objetivos, y cierra
con un resumen que enlaza con el siguiente (el video 3 cierra con el mapa de la
unidad y el ticket de salida). El texto hablado completo contiene {words} palabras.

**Tiempos estimados**: cada estado dura lo mayor entre su animación y su narración
a 120 palabras por minuto (más dos segundos de transición). Son una guía para el
ensayo y para armar los capítulos; **reemplázalos por los reales tras grabar**.

## Preparar la grabación

- Abrir el HTML, usar `S` para notas y grabar únicamente la presentación.
- Grabar cada video por separado: empezar en su portada y terminar en su resumen.
- Avanzar al estado indicado, dejar que termine la construcción y explicar su
  fotograma estable. Durante los giros 3D (estados en bucle), acompañar el objeto
  que cambia y avanzar cuando se haya visto.
- Las invitaciones a pausar («pausa y escribe…», «predice…») dejan 3–20 segundos;
  no insertar minutos de silencio.
- Si se usa el MP4 en un editor, prolongar sus fotogramas estables hasta cubrir
  la narración. El archivo sólo contiene animaciones, sin pista de voz ni música.

"""
for v in VIDEOS:
    title = f"{SERIES} ({v['n']}/3): {v['short']}"
    text += f"## Video {v['n']}/3 · {title}\n\n"
    text += f"**Pregunta guía:** {v['question']}\n\n"
    text += f"**Estados:** {v['ia']:02}–{v['ib']:02} · **duración estimada:** {mmss(total[v['n']])}\n\n"
    text += "### Capítulos (estimados; pegar en la descripción tras grabar)\n\n```text\n"
    for key, name in v['chapters']:
        text += f"{mmss(clock(v, IDX[key]))} {name}\n"
    text += "```\n\n"
    text += "### Descripción de YouTube (borrador)\n\n```text\n" + title + "\n\n"
    text += "Qué aprenderás en este video:\n" + "".join(f"• {o}\n" for o in v['objectives'])
    text += f"\nPregunta guía: {v['question']}\n\nNecesitas: {v['prereq']}.\n\n"
    text += "Capítulos:\n" + "".join(f"{mmss(clock(v, IDX[k]))} {name}\n" for k, name in v['chapters'])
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
        loop = ' **Estado en bucle (giro).**' if slide.get('loop') else ''
        text += (f'#### E{i:02} · {e["title"]}\n\n'
                 f'**Inicio estimado:** {mmss(clock(v, i))} del video {v["n"]}. '
                 f'**Animación (MP4 sin voz):** {anim[i]:.1f} s. **Pausa del HTML:** {i}.{loop}\n\n'
                 f'{e["narration"]}\n\n'
                 f'**Presentador:** {e["presenter"]}\n\n')
text += '''## Supuestos y fuentes para preparar respuestas

Los números de los ejemplos salen de `sections/data.py` (video 1, mismos valores
que el capítulo del libro) y `sections/data_cluster.py` (videos 2 y 3), con
semillas fijas. `validar_calculos.py` los contrasta con SciPy: k-medias contra
`kmeans2` con k-means++, alturas y cortes del dendrograma contra `linkage` y
`fcluster`, y valores propios contra la SVD. El desenrollado de UMAP muestra el
objetivo ideal, no una corrida concreta de `umap-learn`.
'''
(ROOT / 'guion-youtube.md').write_text(text)
print(f'Guion sincronizado: {N} estados, {words} palabras; duración estimada '
      + ', '.join(f'v{k}: {mmss(t)}' for k, t in total.items()) + '.')
