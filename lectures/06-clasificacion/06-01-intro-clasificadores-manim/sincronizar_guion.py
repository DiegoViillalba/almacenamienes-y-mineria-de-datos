"""Genera guion-youtube.md desde la misma narración que las notas y el manifiesto final."""
from pathlib import Path
import json
import subprocess

ROOT = Path(__file__).resolve().parent
entries = json.loads((ROOT / 'narracion.json').read_text())
keys = [k for k, e in entries.items() if not e.get('solo_aula')]
manifest = json.loads((ROOT / 'slides/IntroClasificadores.json').read_text())
N = len(keys)
assert N == len(manifest['slides']), 'No usar un render parcial (CLS_PARTS).'

TITLE = 'Introducción a los clasificadores'
SHORT = '¿Pagará el préstamo? k vecinos, regresión logística y matriz de confusión'
QUESTION = 'Un modelo acierta el 97 %: ¿basta para confiar en él? ¿Cómo se equivoca?'
OBJECTIVES = [
    'Distinguir atributos, etiqueta, predicción y frontera de decisión',
    'Leer una matriz de confusión: exactitud, precisión y sensibilidad',
    'Clasificar a mano con k vecinos y explicar el efecto de k y de las unidades',
    'Interpretar una regresión logística: puntaje, sigmoide, umbral y pesos',
]
PREREQ = 'tablas, coordenadas y el teorema de Pitágoras'
READING = ('capítulo 6 del libro del curso (introducción a la clasificación, k vecinos y métricas); '
           'James, Witten, Hastie y Tibshirani, An Introduction to Statistical Learning, caps. 2 y 4.')
CHAPTERS = [
    ('portada', 'Portada y objetivos'), ('gancho', '¿Basta un 97 % de aciertos?'),
    ('tabla', 'Atributos, etiqueta y predicción'), ('referencia', 'Primeras reglas y frontera de decisión'),
    ('dos-errores', 'Matriz de confusión'), ('exactitud', 'Exactitud, precisión y sensibilidad'),
    ('corte-375', 'Mover el corte'), ('knn-b', 'k vecinos más cercanos'),
    ('cono', 'La distancia como un cono (3D)'), ('regiones-1', 'Regiones de decisión y elección de k'),
    ('unidades', 'Unidades y estandarización'), ('turno-c', 'Tu turno, entrenamiento y prueba'),
    ('recta', 'Regresión logística: la recta y el puntaje'), ('sigmoide', 'La sigmoide'),
    ('puntaje-3d', 'Puntaje y sigmoide en 3D'), ('entrenar', 'Entrenar: log-loss y descenso de gradiente'),
    ('prueba-tabla', 'Comparar en clientes nuevos'), ('umbral', 'Mover el umbral'),
    ('ejercicio', 'Ejercicio'), ('cierre', 'Resumen'),
]
frame_src = (ROOT / 'sections/part00_frame.py').read_text()
assert SHORT in frame_src and TITLE in frame_src
for verb in ('Distinguir', 'Leer', 'Clasificar', 'Interpretar'):
    assert verb in frame_src


def duration(file):
    return float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                                          '-of', 'default=nw=1:nk=1', str(file)], text=True))


def mmss(t):
    t = round(t)
    return f'{t // 60}:{t % 60:02}'


anim = {}
for i, slide in enumerate(manifest['slides'], 1):
    f = Path(slide['file'])
    anim[i] = duration(f if f.is_absolute() else ROOT / f)
WPS = 2.0                                   # 120 palabras por minuto
est = {i: max(anim[i], len(entries[k]['narration'].split()) / WPS + 2.0)
       for i, k in enumerate(keys, 1)}


def clock(state):
    return sum(est[i] for i in range(1, state))


words = sum(len(entries[k]['narration'].split()) for k in keys)
total = sum(est.values())
full = f'{TITLE}: {SHORT}'

text = f"""# Guion de grabación · {TITLE}

Un video para YouTube y para clase · Diego Villalba · Facultad de Ciencias, UNAM.

**{N} estados** con narración completa y notas generadas desde `narracion.json`.
El orden se verifica contra `slides/IntroClasificadores.json`. Las notas del HTML
contienen este mismo texto y las indicaciones del presentador. Portada, objetivos
y resumen viven en `sections/part00_frame.py`.

| Título de YouTube | Estados | Duración estimada | Palabras |
|---|---|---|---|
| **{full}** | 01–{N:02} | {mmss(total)} | {words} |

**Tiempos estimados**: cada estado dura lo mayor entre su animación y su narración
a 120 palabras por minuto (más dos segundos de transición). Son una guía para el
ensayo y para armar los capítulos; **reemplázalos por los reales tras grabar**.

## Preparar la grabación

- Abrir el HTML, usar `S` para notas y grabar únicamente la presentación.
- Avanzar al estado indicado, dejar que termine la construcción y explicar su
  fotograma estable. Durante los giros de cámara 3D, acompañar el objeto que cambia
  (el cono, el plano del puntaje, la lámina sigmoide y el cuenco de la log-loss).
- Las invitaciones a pausar dejan 3–20 segundos; no insertar minutos de silencio.
- Si se usa el MP4 en un editor, prolongar sus fotogramas estables hasta cubrir
  la narración. El archivo sólo contiene animaciones, sin pista de voz ni música.
- Mantener libres los gráficos y la columna derecha al colocar cámara o subtítulos.

**Pregunta guía:** {QUESTION}

### Capítulos (estimados; pegar en la descripción tras grabar)

```text
"""
for k, name in CHAPTERS:
    text += f'{mmss(clock(keys.index(k) + 1))} {name}\n'
text += '```\n\n### Descripción de YouTube (borrador)\n\n```text\n' + full + '\n\n'
text += 'Qué aprenderás en este video:\n' + ''.join(f'• {o}\n' for o in OBJECTIVES)
text += f'\nPregunta guía: {QUESTION}\n\nNecesitas: {PREREQ}.\n\nCapítulos:\n'
text += ''.join(f'{mmss(clock(keys.index(k) + 1))} {name}\n' for k, name in CHAPTERS)
text += (f'\nLecturas: {READING}\n\nSiguiente clase: árboles de decisión.\n\n'
         'Almacenes y Minería de Datos · Facultad de Ciencias, UNAM.\n```\n\n')
text += '## Narración por estado\n\n'
for i, k in enumerate(keys, 1):
    e = entries[k]
    slide = manifest['slides'][i - 1]
    assert slide['notes'].startswith(f'E{i:02} · {e["title"]}'), (i, slide['notes'][:70])
    assert e['narration'] in slide['notes'] and e['presenter'] in slide['notes']
    text += (f'#### E{i:02} · {e["title"]}\n\n'
             f'**Inicio estimado:** {mmss(clock(i))}. '
             f'**Animación (MP4 sin voz):** {anim[i]:.1f} s. **Pausa del HTML:** {i}.\n\n'
             f'{e["narration"]}\n\n'
             f'**Presentador:** {e["presenter"]}\n\n')
text += '''## Supuestos para preparar respuestas

- Todos los aciertos de entrenamiento son eso: de entrenamiento. Los cinco clientes
  de prueba ilustran cálculos; un solo cliente mueve la exactitud 20 puntos.
- El cono, el plano del puntaje y la lámina sigmoide están dibujados sobre el mismo
  plano ingreso × deuda, con la misma escala en ambos ejes.
- El paisaje de la log-loss fija el intercepto (estandarizado) en su valor óptimo para
  poder dibujarse en 3D; el descenso se hace sobre los dos pesos.
- El umbral 0.2 ilustra el efecto de moverlo; no es un umbral óptimo elegido con prueba.
- El modelo del ejercicio es otro, con pesos sencillos; no es el ajuste de la clase.

`validar_calculos.py` rehace las cifras con SciPy (distancias, BFGS) y comprueba
la trayectoria del paisaje.
'''
(ROOT / 'guion-youtube.md').write_text(text)
print(f'Guion sincronizado: {N} estados, {words} palabras; duración estimada {mmss(total)}.')
