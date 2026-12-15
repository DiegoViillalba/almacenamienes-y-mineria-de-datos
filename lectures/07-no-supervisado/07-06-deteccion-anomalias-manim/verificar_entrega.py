"""Verifica la entrega Full HD, sus notas y los bytes de sus videos incrustados."""
from pathlib import Path
from html import unescape
import base64
import datetime
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
HTML = REPO / 'docs/lectures/_output/07-no-supervisado/07-06-deteccion-anomalias-manim/index.html'
SCENE = 'DeteccionAnomalias'


def probe(file):
    return json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams',
                                               '-show_format', '-of', 'json', str(file)], text=True))


m = json.loads((ROOT / f'slides/{SCENE}.json').read_text())
entries = json.loads((ROOT / 'narracion.json').read_text())
assert m['resolution'] == [1920, 1080], m['resolution']
N = len(entries)
assert len(m['slides']) == N, (len(m['slides']), N)
raw = HTML.read_text()
embedded = re.findall(r'data-background-video="data:video/mp4;base64,([A-Za-z0-9+/=]+)"', raw)
assert len(embedded) == N, f'Videos incrustados: {len(embedded)}'
assert not re.search(r'(?:src|href)\s*=\s*["\'](?:https?:)?//', raw), 'Recurso HTML remoto'
assert not re.search(r'url\(\s*["\']?(?:https?:)?//', raw), 'Recurso CSS remoto'
assert 'cdn.jsdelivr.net' not in raw and 'cdnjs.cloudflare.com' not in raw
notes_html = unescape(raw)
seconds = 0.0
for i, (slide, video) in enumerate(zip(m['slides'], embedded), 1):
    entry = entries[f'{i:02}']
    assert slide['notes'].startswith(f'E{i:02} · {entry["title"]}'), i
    assert entry['narration'] in slide['notes'] and entry['narration'] in notes_html, i
    file = Path(slide['file'])
    if not file.is_absolute():
        file = ROOT / file
    assert hashlib.sha256(base64.b64decode(video)).digest() == hashlib.sha256(file.read_bytes()).digest()
    info = probe(file)
    (stream,) = info['streams']
    assert (stream['codec_name'], stream['width'], stream['height'], stream['r_frame_rate']) == \
        ('h264', 1920, 1080, '30/1'), stream
    seconds += float(info['format']['duration'])
report = {'fecha': datetime.date.today().isoformat(), 'estados': N, 'notas': N,
          'videos_incrustados': N, 'resolucion': [1920, 1080], 'fps_nominal': 30, 'codec': 'h264',
          'duracion_animaciones_segundos': round(seconds, 2), 'html_bytes': HTML.stat().st_size,
          'html_sha256': hashlib.sha256(HTML.read_bytes()).hexdigest(),
          'recursos_remotos_html_css': False, 'videos_identicos_al_render': True}
(ROOT / 'verificacion.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
print(json.dumps(report, indent=2, ensure_ascii=False))
