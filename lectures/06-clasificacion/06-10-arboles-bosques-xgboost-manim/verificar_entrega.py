"""Verifica la entrega Full HD: manifiesto, notas, videos incrustados y autonomía del HTML."""
from pathlib import Path
from html import unescape
import base64
import hashlib
from fractions import Fraction
import json
import re
import subprocess
from datetime import date

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
HTML = REPO / 'docs/lectures/_output/06-clasificacion/06-10-arboles-bosques-xgboost-manim/index.html'


def probe(file):
    return json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams',
                                               '-show_format', '-of', 'json', str(file)], text=True))


m = json.loads((ROOT / 'slides/ArbolesBosques.json').read_text())
entries = json.loads((ROOT / 'narracion.json').read_text())
assert m['resolution'] == [1920, 1080], m['resolution']
N = len(entries)
S = len(m['slides'])
raw = HTML.read_text()
embedded = re.findall(r'data-background-video="data:video/mp4;base64,([A-Za-z0-9+/=]+)"', raw)
assert len(embedded) == S, f'Videos incrustados: {len(embedded)} de {S}'
assert not re.search(r'(?:src|href)\s*=\s*["\'](?:https?:)?//', raw), 'Recurso HTML remoto'
assert not re.search(r'url\(\s*["\']?(?:https?:)?//', raw), 'Recurso CSS remoto'
assert 'cdn.jsdelivr.net' not in raw and 'cdnjs.cloudflare.com' not in raw
notes_html = unescape(raw)
seconds = 0.0
states = set()
for slide, video in zip(m['slides'], embedded):
    key = slide['notes'][1:3]
    states.add(key)
    entry = entries[key]
    if '(continuación)' not in slide['notes'].split('\n')[0]:
        assert slide['notes'].startswith(f'E{key} · {entry["title"]}')
        assert entry['narration'] in slide['notes'] and entry['narration'] in notes_html
    file = Path(slide['file'])
    file = file if file.is_absolute() else ROOT / file
    assert hashlib.sha256(base64.b64decode(video)).digest() == hashlib.sha256(file.read_bytes()).digest()
    info = probe(file)
    st = info['streams']
    assert len(st) == 1
    assert (st[0]['codec_name'], st[0]['width'], st[0]['height'], st[0]['r_frame_rate']) == \
        ('h264', 1920, 1080, '30/1')
    seconds += float(info['format']['duration'])
assert states == set(entries), 'Faltan estados'
mp4 = ROOT / 'media/videos/presentacion/1080p30/ArbolesBosques.mp4'
info = probe(mp4)
assert len(info['streams']) == 1, 'El MP4 debe ser sólo animaciones, sin audio'
s = info['streams'][0]
assert (s['width'], s['height'], s['r_frame_rate']) == (1920, 1080, '30/1')
assert abs(float(info['format']['duration']) - seconds) < 0.3
report = {'fecha': date.today().isoformat(), 'estados': N, 'cortes': S, 'notas': S,
          'videos_incrustados': S, 'resolucion': [1920, 1080], 'fps_nominal': 30,
          'codec': 'h264', 'audio': False,
          'duracion_mp4_segundos': round(float(info['format']['duration']), 2),
          'html_bytes': HTML.stat().st_size,
          'html_sha256': hashlib.sha256(HTML.read_bytes()).hexdigest(),
          'recursos_remotos_html_css': False, 'videos_identicos_al_render': True}
(ROOT / 'verificacion.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
print(json.dumps(report, indent=2, ensure_ascii=False))
