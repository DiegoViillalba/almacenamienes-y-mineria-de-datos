"""Genera guion-youtube.md desde narracion.json y el manifiesto del render final.

Tiempos: el de la animación de cada estado (MP4 sin voz) y una estimación de
voz a 150 palabras por minuto. El orden de los estados se comprueba contra las
notas del manifiesto.
"""
from pathlib import Path
import json
import subprocess

ROOT = Path(__file__).resolve().parent
SCENE = 'DeteccionAnomalias'
entries = json.loads((ROOT / 'narracion.json').read_text())
manifest = json.loads((ROOT / f'slides/{SCENE}.json').read_text())
N = len(entries)
assert N == len(manifest['slides']), 'No usar un render parcial.'

CHAPTERS = [(1, 'Portada y objetivos'), (3, 'Qué es una anomalía y aplicaciones'),
            (7, 'Tipos y escenarios'), (10, 'Por qué es difícil'),
            (11, 'Una variable a la vez'), (13, 'Densidad gaussiana y modelo de producto'),
            (16, 'Gaussiana multivariada'), (19, 'Mahalanobis y enmascaramiento'),
            (22, 'Covarianza robusta (MCD)'), (23, 'Evaluar con pocas etiquetas'),
            (25, 'Elegir rasgos'), (26, 'Vecinos y LOF'), (32, 'Isolation Forest'),
            (35, 'Series de tiempo'), (41, 'Guía, ejercicio y cierre')]


def duration(file):
    return float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries',
                                          'format=duration', '-of', 'default=nw=1:nk=1', str(file)],
                                         text=True))


def mmss(t):
    t = round(t)
    return f'{t // 60}:{t % 60:02}'


rows, t_voice, t_anim = [], 0.0, 0.0
starts = {}
for i, slide in enumerate(manifest['slides'], 1):
    key = f'{i:02}'
    e = entries[key]
    assert slide['notes'].startswith(f'E{key} · {e["title"]}'), key
    file = Path(slide['file'])
    file = file if file.is_absolute() else ROOT / file
    anim = duration(file)
    voice = len(e['narration'].split()) / 150 * 60
    starts[i] = t_voice
    rows.append((key, e, anim, voice))
    t_voice += max(anim, voice)
    t_anim += anim

out = ['# Guion de grabación · Detección de anomalías', '',
       'Generado por `sincronizar_guion.py` desde `narracion.json` y el manifiesto del render final.',
       f'Estados: {N}. Animación sin voz: {mmss(t_anim)}. Duración estimada con voz '
       f'(150 palabras/min, cada estado dura lo que dure lo más largo): **{mmss(t_voice)}**.', '',
       '## Capítulos (estimados)', '']
for s, name in CHAPTERS:
    out.append(f'- {mmss(starts[s])} {name}')
out += ['', '## Estados', '']
for key, e, anim, voice in rows:
    out += [f'### E{key} · {e["title"]}', '',
            f'*Animación: {anim:.1f} s · voz estimada: {voice:.0f} s*', '',
            f'**Narración.** {e["narration"]}', '',
            f'**Presentador.** {e["presenter"]}', '']
(ROOT / 'guion-youtube.md').write_text('\n'.join(out))
print(f'{N} estados · animación {mmss(t_anim)} · estimado con voz {mmss(t_voice)}')
