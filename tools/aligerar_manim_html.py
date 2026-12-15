#!/usr/bin/env python3
"""Aligera una presentación de Manim Slides exportada con ``--one-file``.

``manim-slides convert --one-file`` incrusta cada segmento de video como
``data:video/mp4;base64,...``. El resultado es cómodo pero pesa decenas de
megabytes: el navegador debe descargar la clase completa antes de mostrar la
primera diapositiva y cada re-render agrega ese peso al historial de Git.

Este script:

1. extrae cada video incrustado a ``<carpeta>/videos/NNN.mp4``;
2. lo recodifica con H.264 (``-crf 28 -tune animation``, misma resolución);
   si el resultado no es más ligero, conserva el original;
3. reemplaza el ``data:`` URI por la ruta relativa ``videos/NNN.mp4``;
4. borra de ``videos/`` los archivos que ya no se referencian.

Reveal.js solo descarga el video de la diapositiva actual y las cercanas, así
que la clase abre de inmediato. El HTML sigue sin depender de internet: solo
necesita su carpeta ``videos/`` al lado.

Uso::

    # Una clase recién convertida con --one-file
    python3 tools/aligerar_manim_html.py \
        docs/lectures/_output/<unidad>/<carpeta>/index.html

    # Todas las clases Manim publicadas que aún tengan videos incrustados
    python3 tools/aligerar_manim_html.py --todas

Requiere ``ffmpeg`` en el PATH (salvo con ``--sin-comprimir``).
"""

from __future__ import annotations

import argparse
import base64
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "docs" / "lectures" / "_output"
PATRON = re.compile(r'data-background-video="data:video/mp4;base64,([^"]+)"')
CARPETA_VIDEOS = "videos"


def recodificar(origen: Path, destino: Path, crf: int) -> None:
    """Recodifica ``origen`` en ``destino``; conserva el original si no mejora."""
    tmp = destino.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-i", str(origen),
        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
        "-tune", "animation", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-an", str(tmp),
    ]
    subprocess.run(cmd, check=True)
    if tmp.stat().st_size < origen.stat().st_size:
        tmp.replace(destino)
    else:
        tmp.unlink()
        shutil.copyfile(origen, destino)


def aligerar(html: Path, crf: int, comprimir: bool, trabajos: int) -> None:
    texto = html.read_text(encoding="utf-8")
    datos = PATRON.findall(texto)
    if not datos:
        print(f"· {html.relative_to(RAIZ)}: sin videos incrustados, se omite")
        return

    carpeta = html.parent / CARPETA_VIDEOS
    if carpeta.exists():
        shutil.rmtree(carpeta)
    carpeta.mkdir()

    # Segmentos idénticos comparten un solo archivo.
    nombres: dict[str, str] = {}
    tareas: list[tuple[bytes, Path]] = []
    for b64 in datos:
        if b64 in nombres:
            continue
        nombre = f"{len(nombres):03d}.mp4"
        nombres[b64] = nombre
        tareas.append((base64.b64decode(b64), carpeta / nombre))

    with tempfile.TemporaryDirectory() as tmpdir:
        def procesar(tarea: tuple[bytes, Path]) -> None:
            crudo, destino = tarea
            if not comprimir:
                destino.write_bytes(crudo)
                return
            origen = Path(tmpdir) / destino.name
            origen.write_bytes(crudo)
            recodificar(origen, destino, crf)

        with ThreadPoolExecutor(max_workers=trabajos) as pool:
            list(pool.map(procesar, tareas))

    nuevo = PATRON.sub(
        lambda m: f'data-background-video="{CARPETA_VIDEOS}/{nombres[m.group(1)]}"',
        texto,
    )
    antes = html.stat().st_size
    html.write_text(nuevo, encoding="utf-8")
    videos = sum(p.stat().st_size for p in carpeta.iterdir())
    print(
        f"✓ {html.relative_to(RAIZ)}: {antes / 1e6:.1f} MB → "
        f"HTML {html.stat().st_size / 1e3:.0f} KB + {len(tareas)} videos "
        f"{videos / 1e6:.1f} MB"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("html", nargs="*", type=Path, help="index.html a aligerar")
    ap.add_argument("--todas", action="store_true",
                    help="procesa docs/lectures/_output/**/*-manim/index.html")
    ap.add_argument("--crf", type=int, default=28,
                    help="calidad H.264; menor = mejor y más pesado (28)")
    ap.add_argument("--sin-comprimir", action="store_true",
                    help="solo extrae los videos, sin recodificar")
    ap.add_argument("-j", "--trabajos", type=int, default=4,
                    help="videos recodificados en paralelo (4)")
    args = ap.parse_args()

    rutas = [p.resolve() for p in args.html]
    if args.todas:
        rutas += sorted(SALIDA.glob("**/*-manim/index.html"))
    if not rutas:
        ap.error("indica uno o más index.html, o usa --todas")
    if not args.sin_comprimir and shutil.which("ffmpeg") is None:
        print("ffmpeg no está en el PATH", file=sys.stderr)
        return 1

    for html in rutas:
        aligerar(html, args.crf, not args.sin_comprimir, args.trabajos)
    return 0


if __name__ == "__main__":
    sys.exit(main())
